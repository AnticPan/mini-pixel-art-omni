"""Single-GPU training script for mini-pixel-art-omni.

Examples:
    # Full unified model (150k steps, ~1 hour on a single NVIDIA RTX PRO 6000)
    python -m training.train --data data --out outputs/omni-s0 --mode unified --seed 0 --compile

    # Baselines / negative control
    python -m training.train --data data --out outputs/t2i-s0 --mode t2i_only --seed 0 --compile
    python -m training.train --data data --out outputs/i2t-s0 --mode i2t_only --seed 0 --compile
    python -m training.train --data data --out outputs/shuf-s0 --mode shuffled_control --seed 0 --compile
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from mini_pixel_art_omni import text
from mini_pixel_art_omni.model import PixelArtOmni
from training.config import TrainConfig, preset_config
from training.data import PixelArtDataset
from training.losses import (
    build_i2t_grad_scales,
    build_optimizer,
    drop_caption,
    flow_matching_loss,
    i2t_ce_loss_sum,
    sample_t,
)


def lr_at_step(step: int, total_steps: int, warmup: int, base_lr: float) -> float:
    if step <= warmup:
        return base_lr * (step / max(1, warmup))
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def update_ema(ema_model: PixelArtOmni, online_model: PixelArtOmni, decay: float) -> None:
    for pe, pm in zip(ema_model.parameters(), online_model.parameters()):
        pe.mul_(decay).add_(pm, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_quick(
    ema_model: PixelArtOmni,
    dataset: PixelArtDataset,
    *,
    has_t2i: bool,
    has_i2t: bool,
    device: str,
    t_min: float,
    limit: int = 512,
) -> dict:
    ema_model.eval()
    idx = dataset.val_idx[: min(limit, len(dataset.val_idx))]
    x = dataset.images(idx)
    out: dict = {}

    if has_t2i:
        cap = dataset.cap_ids[idx].long()
        gen = torch.Generator(device=device).manual_seed(12345)
        eps = torch.randn(x.shape, device=device, generator=gen)
        losses = []
        for t_val in (0.1, 0.3, 0.5, 0.7, 0.9):
            t = torch.full((len(idx),), t_val, device=device)
            losses.append(float(flow_matching_loss(ema_model.forward_t2i, x, cap, t, eps, t_min=t_min).mean().item()))
        out["val_t2i_loss"] = round(sum(losses) / len(losses), 5)

    if has_i2t:
        ar_in = dataset.ar_in[idx].long()
        ar_tgt = dataset.ar_tgt[idx].long()
        valid = float((ar_tgt != text.IGNORE_INDEX).sum().item())
        nll_real = float(i2t_ce_loss_sum(ema_model.forward_i2t, x, ar_in, ar_tgt).item()) / max(1.0, valid)
        x_shuf = torch.roll(x, shifts=1, dims=0)
        nll_shuf = float(i2t_ce_loss_sum(ema_model.forward_i2t, x_shuf, ar_in, ar_tgt).item()) / max(1.0, valid)
        out["val_i2t_nll"] = round(nll_real, 5)
        out["val_i2t_delta_nll"] = round(nll_shuf - nll_real, 5)

    return out


def save_checkpoint(
    path: Path,
    model: PixelArtOmni,
    ema_model: PixelArtOmni,
    opt: torch.optim.Optimizer,
    step: int,
    cfg: TrainConfig,
    n_vocab: int,
    seed: int,
) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "step": step,
            "seed": seed,
            "n_vocab": n_vocab,
            "cfg": cfg.to_dict(),
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "opt": opt.state_dict(),
        },
        tmp,
    )
    tmp.rename(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="directory produced by training.prep_data")
    ap.add_argument("--out", required=True, help="output directory for checkpoints and logs")
    ap.add_argument("--mode", default="unified", choices=["unified", "t2i_only", "i2t_only", "shuffled_control"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=None, help="override total training steps (default 150000)")
    ap.add_argument("--batch-t2i", type=int, default=None, help="override T2I batch size (default 384)")
    ap.add_argument("--batch-i2t", type=int, default=None, help="override I2T batch size (default 128)")
    ap.add_argument("--micro-t2i", type=int, default=None, help="micro-batch size for T2I accumulation")
    ap.add_argument("--micro-i2t", type=int, default=None, help="micro-batch size for I2T accumulation")
    ap.add_argument("--compile", action="store_true", help="enable torch.compile (recommended on CUDA)")
    ap.add_argument("--resume", default=None, help="resume from a saved checkpoint .pt path")
    args = ap.parse_args()

    cfg = preset_config(args.mode)
    if args.steps is not None:
        cfg.steps = args.steps
    if args.batch_t2i is not None:
        cfg.batch_t2i = args.batch_t2i
    if args.batch_i2t is not None:
        cfg.batch_i2t = args.batch_i2t

    micro_t2i = cfg.batch_t2i if args.micro_t2i is None else args.micro_t2i
    micro_i2t = cfg.batch_i2t if args.micro_i2t is None else args.micro_i2t
    if cfg.batch_t2i % micro_t2i != 0 or cfg.batch_i2t % micro_i2t != 0:
        raise SystemExit("batch sizes must be divisible by micro-batch sizes.")

    dev = args.device
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if dev.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
        if hasattr(torch._inductor.config, "backward_pass_autocast"):
            torch._inductor.config.backward_pass_autocast = "off"

    dataset = PixelArtDataset(args.data, device=dev)
    model = PixelArtOmni(
        n_vocab=dataset.n_vocab,
        width=cfg.width,
        depth=cfg.depth,
        heads=cfg.heads,
        patch=cfg.patch,
        mlp_ratio=cfg.mlp_ratio,
        gate_init=cfg.gate_init,
        tie_lm_head=cfg.tie_lm_head,
        decoupled_text=cfg.decoupled_text,
        i2t_text_dropout=cfg.i2t_text_dropout,
    ).to(dev)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(cfg.beta1, cfg.beta2))

    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=True)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        print(f"Resumed from {args.resume} at step {start_step}", flush=True)

    has_t2i = cfg.mode in ("unified", "t2i_only", "shuffled_control")
    has_i2t = cfg.mode in ("unified", "i2t_only", "shuffled_control")
    shuffle_i2t = cfg.mode == "shuffled_control"

    # Task-private gradient scaling for joint modes
    i2t_grad_scales = build_i2t_grad_scales(model, cfg.lambda_ce) if (has_t2i and has_i2t) else None

    fwd_t2i = torch.compile(model.forward_t2i) if (args.compile and has_t2i) else model.forward_t2i
    fwd_i2t = torch.compile(model.forward_i2t) if (args.compile and has_i2t) else model.forward_i2t

    use_bf16 = dev.startswith("cuda") and torch.cuda.is_bf16_supported()
    amp_ctx = dict(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16) if dev.startswith("cuda") else dict(device_type="cpu", enabled=False)

    # Separate deterministic RNG streams for data sampling, dropout, and flow noise
    g_data = torch.Generator(device=dev).manual_seed(args.seed * 1009 + 1)
    g_drop = torch.Generator(device=dev).manual_seed(args.seed * 1009 + 2)
    g_time = torch.Generator(device=dev).manual_seed(args.seed * 1009 + 3)
    g_eps = torch.Generator(device=dev).manual_seed(args.seed * 1009 + 4)
    u_data = torch.Generator(device=dev).manual_seed(args.seed * 1009 + 5)
    u_shuf = torch.Generator(device=dev).manual_seed(args.seed * 1009 + 6)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training mode={cfg.mode} seed={args.seed} params={n_params:,} steps={start_step}->{cfg.steps} device={dev} bf16={use_bf16}", flush=True)

    log_path = out_dir / "log.jsonl"
    t0 = time.time()
    sum_lg, sum_lu, n_log = 0.0, 0.0, 0

    for step in range(start_step + 1, cfg.steps + 1):
        model.train()
        lr = lr_at_step(step, cfg.steps, cfg.warmup_steps, cfg.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)

        step_lu, step_lg = 0.0, 0.0

        # 1. Backward I2T first so coordinate-level task-private scaling can be applied in-place
        if has_i2t:
            xu_all, ar_in_all, ar_tgt_all = dataset.sample_i2t_batch(
                cfg.batch_i2t, u_data, shuffle_pairs=shuffle_i2t, shuf_gen=u_shuf
            )
            total_valid = float((ar_tgt_all != text.IGNORE_INDEX).sum().item())
            for s in range(0, cfg.batch_i2t, micro_i2t):
                e = s + micro_i2t
                with torch.autocast(**amp_ctx):
                    lu = i2t_ce_loss_sum(fwd_i2t, xu_all[s:e], ar_in_all[s:e], ar_tgt_all[s:e]) / total_valid
                lu.backward()
                step_lu += float(lu.item())

            if i2t_grad_scales is not None:
                with torch.no_grad():
                    for p, sc in i2t_grad_scales.items():
                        if p.grad is None:
                            continue
                        if isinstance(sc, float):
                            if sc == 0.0:
                                p.grad = None
                            elif sc != 1.0:
                                p.grad.mul_(sc)
                        else:
                            p.grad.mul_(sc)

        # 2. Accumulate T2I flow matching gradients
        if has_t2i:
            xg_all, cap_all = dataset.sample_t2i_batch(cfg.batch_t2i, g_data)
            cap_all = drop_caption(cap_all, cfg.cap_drop, g_drop)
            t_all = sample_t(cfg.batch_t2i, dev, g_time)
            eps_all = torch.randn(xg_all.shape, device=dev, generator=g_eps)
            for s in range(0, cfg.batch_t2i, micro_t2i):
                e = s + micro_t2i
                with torch.autocast(**amp_ctx):
                    lg = flow_matching_loss(
                        fwd_t2i, xg_all[s:e], cap_all[s:e], t_all[s:e], eps_all[s:e], t_min=cfg.t_min
                    ).sum() / float(cfg.batch_t2i)
                lg.backward()
                step_lg += float(lg.item())

        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        update_ema(ema_model, model, cfg.ema_decay)

        sum_lg += step_lg
        sum_lu += step_lu
        n_log += 1

        if step % cfg.log_every == 0 or step == cfg.steps:
            elapsed = max(1e-6, time.time() - t0)
            rec = {
                "step": step,
                "lr": round(lr, 7),
                "it_per_s": round((step - start_step) / elapsed, 2),
            }
            if has_t2i:
                rec["loss_t2i"] = round(sum_lg / n_log, 5)
            if has_i2t:
                rec["loss_i2t"] = round(sum_lu / n_log, 5)
            if step % cfg.val_every == 0 or step == cfg.steps:
                rec.update(
                    evaluate_quick(ema_model, dataset, has_t2i=has_t2i, has_i2t=has_i2t, device=dev, t_min=cfg.t_min)
                )
            line = json.dumps(rec)
            print(line, flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            sum_lg, sum_lu, n_log = 0.0, 0.0, 0

        if cfg.ckpt_every > 0 and step % cfg.ckpt_every == 0 and step < cfg.steps:
            save_checkpoint(out_dir / f"ckpt-{step:07d}.pt", model, ema_model, opt, step, cfg, dataset.n_vocab, args.seed)

    save_checkpoint(out_dir / "final.pt", model, ema_model, opt, cfg.steps, cfg, dataset.n_vocab, args.seed)
    print(f"Done in {(time.time() - t0) / 60.0:.2f} min -> {out_dir / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
