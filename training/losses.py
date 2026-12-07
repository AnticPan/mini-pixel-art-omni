"""Losses, task-private gradient scaling, and optimizer utilities for mini-pixel-art-omni."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_pixel_art_omni import text
from mini_pixel_art_omni.model import TASK_I2T, TASK_T2I, PixelArtOmni

NO_DECAY_KEYS = ("text_emb", "txt_pos", "task_emb", "lm_bias", "lm_head", "norm", "q_norm", "k_norm")


def drop_caption(cap_ids: torch.Tensor, p: float, gen: torch.Generator) -> torch.Tensor:
    if p <= 0.0:
        return cap_ids
    null = torch.full_like(cap_ids[:1], text.PAD)
    null[:, 0] = text.NULL
    mask = torch.rand(cap_ids.shape[0], device=cap_ids.device, generator=gen) < p
    return torch.where(mask.view(-1, 1), null, cap_ids)


def sample_t(batch_size: int, device: str | torch.device, gen: torch.Generator) -> torch.Tensor:
    """Logit-normal timestep sampling t = sigmoid(N(0, 1))."""
    return torch.sigmoid(torch.randn(batch_size, device=device, generator=gen))


def flow_matching_loss(
    forward_t2i_fn,
    x: torch.Tensor,
    cap_ids: torch.Tensor,
    t: torch.Tensor,
    eps: torch.Tensor,
    t_min: float = 0.05,
) -> torch.Tensor:
    """Per-sample x-prediction flow matching velocity loss: ||x_hat - x||^2 / max(t, t_min)^2."""
    tb = t.view(-1, 1, 1, 1)
    z = (1.0 - tb) * x + tb * eps
    x_hat = forward_t2i_fn(z, t, cap_ids).float()
    return ((x_hat - x) ** 2).mean((1, 2, 3)) / t.clamp(min=t_min) ** 2


def i2t_ce_loss_sum(forward_i2t_fn, x: torch.Tensor, ar_in: torch.Tensor, ar_tgt: torch.Tensor) -> torch.Tensor:
    """Summed causal cross-entropy loss over valid caption target tokens (including <eos>)."""
    logits = forward_i2t_fn(x, ar_in).float()
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        ar_tgt.reshape(-1),
        ignore_index=text.IGNORE_INDEX,
        reduction="sum",
    )


def build_optimizer(
    model: PixelArtOmni,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.99),
) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.ndim >= 2 and not any(k in name for k in NO_DECAY_KEYS):
            decay.append(param)
        else:
            no_decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
    )


def build_i2t_grad_scales(model: PixelArtOmni, lambda_ce: float) -> dict[nn.Parameter, float | torch.Tensor]:
    """Coordinate-level gradient scaling for task-private normalization in joint training.

    - I2T-private parameters keep unscaled gradients (scale = 1.0), matching standalone I2T AdamW dynamics.
    - T2I-private parameters receive zero I2T gradient (scale = 0.0).
    - Shared parameters (shared visual backbone) receive I2T gradients scaled by lambda_ce (default 0.02).
    """
    if model.tie_lm_head:
        raise ValueError("Task-private gradient scaling requires tie_lm_head=False.")

    last_idx = model.depth - 1
    w = model.width
    half = w // 2
    scales: dict[nn.Parameter, float | torch.Tensor] = {}

    for name, p in model.named_parameters():
        if name in ("text_emb_i2t.weight", "txt_pos_i2t") or name.startswith(("norm_txt_out.", "lm_head.")):
            scales[p] = 1.0
        elif ".i2t_text." in name:
            scales[p] = 1.0
        elif name in ("text_emb.weight", "txt_pos"):
            if model.decoupled_text:
                scales[p] = 0.0
            elif name == "text_emb.weight":
                s = torch.full(p.shape, float(lambda_ce), dtype=torch.float32, device=p.device)
                s[text.PAD] = 0.0
                s[text.NULL] = 0.0
                s[text.BOS] = 1.0
                s[text.EOS] = 1.0
                scales[p] = s
            else:
                s = torch.full(p.shape, float(lambda_ce), dtype=torch.float32, device=p.device)
                s[text.T2I_TEXT_LEN :] = 1.0
                scales[p] = s
        elif name == "task_emb.weight":
            s = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
            s[TASK_T2I] = 0.0
            s[TASK_I2T] = 1.0
            scales[p] = s
        elif name == "time_mlp.0.weight":
            # In I2T, t=0 makes sin(0)=0 on the first w//2 features (T2I-private); cos(0)=1 on the second half (shared)
            s = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
            s[:, half:] = float(lambda_ce)
            scales[p] = s
        elif name.startswith(("pix_in.", "time_mlp.")):
            scales[p] = float(lambda_ce)
        elif name.startswith(("ada_pix_out.", "pix_out.")):
            scales[p] = 0.0
        elif name.startswith("blocks."):
            parts = name.split(".", 2)
            blk_idx = int(parts[1])
            sub = parts[2]
            if blk_idx == last_idx:
                if sub in ("ada_i.1.weight", "ada_i.1.bias"):
                    s = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
                    s[: 2 * w] = float(lambda_ce)
                    scales[p] = s
                elif sub in ("qkv_i.weight", "qkv_i.bias"):
                    s = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
                    s[w:] = float(lambda_ce)
                    scales[p] = s
                elif sub.startswith("k_norm_i."):
                    scales[p] = float(lambda_ce)
                elif sub.startswith(("q_norm_i.", "proj_i.", "fc1_i.", "fc2_i.")):
                    scales[p] = 0.0
                elif model.decoupled_text:
                    scales[p] = 0.0
                elif sub in ("qkv_t.weight", "qkv_t.bias"):
                    s = torch.full(p.shape, float(lambda_ce), dtype=torch.float32, device=p.device)
                    s[:w] = 1.0
                    scales[p] = s
                elif sub.startswith(("norm_t1.", "k_norm_t.")):
                    scales[p] = float(lambda_ce)
                else:
                    scales[p] = 1.0
            else:
                if "_t" in sub:
                    scales[p] = 0.0 if model.decoupled_text else float(lambda_ce)
                else:
                    scales[p] = float(lambda_ce)
        else:
            raise RuntimeError(f"Unclassified parameter in build_i2t_grad_scales: {name}")

    return scales
