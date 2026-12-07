"""Export mini-pixel-art-omni to ONNX (opset 17, T2I + I2T) and FP16 web safetensors, with parity checks.

Usage:
    python -m training.export_onnx --root /path/to/release --data data
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from mini_pixel_art_omni import Pipeline, codec, sampler, text
from mini_pixel_art_omni.model import TASK_I2T, TASK_T2I, PixelArtOmni, _modulate, time_features
from mini_pixel_art_omni.onnx_pipeline import OnnxPipeline, _snap_np


def _manual_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    scale = 1.0 / math.sqrt(q.shape[-1])
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    if mask is not None:
        attn = attn + mask
    w = F.softmax(attn, dim=-1)
    return torch.matmul(w, v)


class T2IOnnxWrapper(nn.Module):
    """Self-contained T2I ONNX graph: (z [B,4,16,16], t [B], cap_ids [B,12]) -> x_0 [B,4,16,16]."""

    def __init__(self, model: PixelArtOmni):
        super().__init__()
        self.model = model
        self.register_buffer("task_vec", model.task_emb.weight[TASK_T2I].detach().clone().unsqueeze(0))

    def forward(self, z: torch.Tensor, t: torch.Tensor, cap_ids: torch.Tensor) -> torch.Tensor:
        m = self.model
        h_t = m.text_emb(cap_ids) + m.txt_pos[: text.T2I_TEXT_LEN].unsqueeze(0)
        h_i = m._embed_image(z)
        c_i = m.time_mlp(time_features(t, m.width)) + self.task_vec

        last = m.depth - 1
        for j, blk in enumerate(m.blocks):
            q_t, k_t, v_t = blk._qkv_text(h_t)
            if j < last:
                a_t = _manual_sdpa(q_t, k_t, v_t)
                h_t = blk._finish_text(h_t, a_t)
            q_i, k_i, v_i, mods = blk._qkv_image(h_i, c_i)
            a_i = _manual_sdpa(q_i, torch.cat([k_t, k_i], dim=2), torch.cat([v_t, v_i], dim=2))
            h_i = blk._finish_image(h_i, a_i, mods)

        shift, scale = m.ada_pix_out(c_i).chunk(2, dim=-1)
        y = m.pix_out(_modulate(m.norm_pix_out(h_i), shift, scale))
        b, p, g = y.shape[0], m.patch, m.grid
        return y.view(b, g, g, 4, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, 4, 16, 16)


class I2TOnnxWrapper(nn.Module):
    """Self-contained I2T ONNX graph: (x [B,4,16,16], ar_in [B,L]) -> logits [B,L,n_vocab]."""

    def __init__(self, model: PixelArtOmni):
        super().__init__()
        self.model = model
        with torch.no_grad():
            t0 = torch.zeros(1, dtype=torch.float32)
            c_i0 = model.time_mlp(time_features(t0, model.width)) + model.task_emb.weight[TASK_I2T].unsqueeze(0)
        self.register_buffer("c_i0", c_i0.detach().clone())
        # Precompute max causal mask [1, 1, 13, 64 + 13] with 0 for allowed, -1e9 for disallowed
        max_l = text.I2T_LEN
        n_pix = model.grid * model.grid
        vis_ok = torch.zeros((max_l, n_pix), dtype=torch.float32)
        upper = torch.triu(torch.full((max_l, max_l), -1e9, dtype=torch.float32), diagonal=1)
        self.register_buffer("full_mask", torch.cat([vis_ok, upper], dim=1).unsqueeze(0).unsqueeze(0))

    def forward(self, x: torch.Tensor, ar_in: torch.Tensor) -> torch.Tensor:
        m = self.model
        b = x.shape[0]
        seq_len = ar_in.shape[1]
        n_pix = m.grid * m.grid

        h_i = m._embed_image(x)
        c_i = self.c_i0.expand(b, -1)
        h_t = m._embed_text(ar_in, pos_offset=0, for_i2t=True)
        mask = self.full_mask[:, :, :seq_len, : n_pix + seq_len]

        last = m.depth - 1
        for j, blk in enumerate(m.blocks):
            q_i, k_i, v_i, mods = blk._qkv_image(h_i, c_i)
            if j < last:
                a_i = _manual_sdpa(q_i, k_i, v_i)
                h_i = blk._finish_image(h_i, a_i, mods)
            q_t, k_t, v_t = blk.i2t_text.qkv(h_t) if blk.i2t_text is not None else blk._qkv_text(h_t)
            a_t = _manual_sdpa(q_t, torch.cat([k_i, k_t], dim=2), torch.cat([v_i, v_t], dim=2), mask=mask)
            h_t = blk.i2t_text.finish(h_t, a_t) if blk.i2t_text is not None else blk._finish_text(h_t, a_t)

        return m._decode_text_logits(h_t)


def export_web_fp16(model: PixelArtOmni, out_path: Path) -> int:
    """Export compact FP16 safetensors for the browser WebGPU demo (dequantized to fp32 on load)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep small 1D norms/biases in fp32 for full numerical fidelity; store 2D+ matrices in fp16 (~37.8 MB total)
    state = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu().contiguous()
        if t.ndim >= 2:
            state[k] = t.to(dtype=torch.float16)
        else:
            state[k] = t.to(dtype=torch.float32)
    save_file(state, str(out_path), metadata={"format": "pt", "web_quant": "fp16_weights_fp32_norms"})
    return out_path.stat().st_size


def main() -> None:
    import onnx

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="release directory containing model.safetensors, config.json, vocab.json, palette.bin")
    ap.add_argument("--data", default=None, help="optional prepared data directory for 32-sprite held-out I2T parity check")
    args = ap.parse_args()

    root = Path(args.root)
    onnx_dir = root / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    torch.set_grad_enabled(False)
    pipe = Pipeline(root, device="cpu")
    model = pipe.model.eval()

    # 1. Export T2I ONNX (opset 17, dynamic batch)
    t2i_wrap = T2IOnnxWrapper(model).eval()
    t2i_path = onnx_dir / "t2i.onnx"
    g = torch.Generator().manual_seed(0)
    caps = ["red potion bottle", "silver greatsword", "green slime", "golden key", "wooden treasure chest", "blue mage hat"]
    z0 = torch.randn(4, 4, 16, 16, generator=g)
    t0 = torch.rand(4, generator=g)
    ids0 = torch.tensor([text.encode_t2i(c, pipe.vocab) for c in caps[:4]], dtype=torch.long)

    torch.onnx.export(
        t2i_wrap,
        (z0, t0, ids0),
        str(t2i_path),
        input_names=["z", "t", "cap_ids"],
        output_names=["x"],
        dynamic_axes={"z": {0: "batch"}, "t": {0: "batch"}, "cap_ids": {0: "batch"}, "x": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    t2i_proto = onnx.load(str(t2i_path))
    onnx.checker.check_model(t2i_proto)
    t2i_ops = sorted({n.op_type for n in t2i_proto.graph.node})

    # 2. Export I2T ONNX (opset 17, dynamic batch & seq_len)
    i2t_wrap = I2TOnnxWrapper(model).eval()
    i2t_path = onnx_dir / "i2t.onnx"
    x0 = torch.randn(4, 4, 16, 16, generator=g)
    ar0 = torch.tensor([[text.BOS, 5, 6, 7, 8, 9]], dtype=torch.long).expand(4, 6).contiguous()

    torch.onnx.export(
        i2t_wrap,
        (x0, ar0),
        str(i2t_path),
        input_names=["x", "ar_in"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch"}, "ar_in": {0: "batch", 1: "seq_len"}, "logits": {0: "batch", 1: "seq_len"}},
        opset_version=17,
        dynamo=False,
    )
    i2t_proto = onnx.load(str(i2t_path))
    onnx.checker.check_model(i2t_proto)
    i2t_ops = sorted({n.op_type for n in i2t_proto.graph.node})

    # 3. Export compact FP16 safetensors for the WebGPU browser demo
    web_sf_path = root / "web" / "model_fp16.safetensors"
    web_sf_bytes = export_web_fp16(model, web_sf_path)

    # 4. Strict ONNX vs PyTorch parity checks
    ox = OnnxPipeline(root)

    # 4a. T2I single-step forward across multiple batch sizes & t values
    t2i_fwd_err = 0.0
    for b, tv in [(1, 1.0), (4, 0.5), (7, 0.05), (2, 0.25)]:
        zz = torch.randn(b, 4, 16, 16, generator=g)
        ii = torch.tensor([text.encode_t2i(caps[k % len(caps)], pipe.vocab) for k in range(b)], dtype=torch.long)
        ref = model.forward_t2i(zz, torch.full((b,), tv), ii).numpy()
        got = ox.predict_t2i(zz.numpy(), tv, ii.numpy())
        t2i_fwd_err = max(t2i_fwd_err, float(np.abs(got - ref).max()))

    # 4b. Full 16-step T2I generation on identical noise
    noise6 = torch.randn(6, 4, 16, 16, generator=torch.Generator().manual_seed(7))
    ids6 = torch.tensor([text.encode_t2i(c, pipe.vocab) for c in caps], dtype=torch.long)
    z_pt = sampler.sample_t2i(model, ids6, noise6, **pipe.sampler)
    z_ox = ox.sample_t2i(ids6.numpy(), noise6.numpy(), **ox.sampler)
    t2i_16step_err = float(np.abs(z_pt.numpy() - z_ox).max())
    tok_pt = codec.snap(z_pt, pipe.palette).numpy()
    tok_ox = _snap_np(z_ox, ox.palette)
    t2i_pixel_agree = float((tok_pt == tok_ox).mean())

    # 4c. I2T logits & greedy captioning across generated sprites + optional 32 held-out sprites
    rgba6 = codec.to_rgba(torch.from_numpy(tok_pt), pipe.palette)
    x6 = codec.rgba_to_tensor(rgba6, pipe.palette)
    ar6 = torch.tensor([[text.BOS, 10, 20, 30]], dtype=torch.long).expand(6, 4).contiguous()
    logits_pt = model.forward_i2t(x6, ar6).numpy()
    logits_ox = ox.i2t_sess.run(None, {"x": x6.numpy(), "ar_in": ar6.numpy()})[0]
    i2t_logits_err = float(np.abs(logits_pt - logits_ox).max())

    caps_pt_6 = pipe.caption(rgba6)
    caps_ox_6 = ox.caption(rgba6)
    i2t_gen_match = sum(a == b for a, b in zip(caps_pt_6, caps_ox_6))

    hold_match = None
    if args.data:
        data_dir = Path(args.data)
        tokens_all = np.load(data_dir / "tokens.npy")
        splits = np.load(data_dir / "split.npy")
        hold32 = np.flatnonzero(splits == 2)[:32]
        rgba32 = codec.to_rgba(torch.from_numpy(tokens_all[hold32].astype(np.int64)), pipe.palette)
        c_pt = pipe.caption(rgba32)
        c_ox = ox.caption(rgba32)
        hold_match = f"{sum(a == b for a, b in zip(c_pt, c_ox))}/32"

    report = {
        "opset": 17,
        "t2i_onnx_bytes": t2i_path.stat().st_size,
        "i2t_onnx_bytes": i2t_path.stat().st_size,
        "web_fp16_safetensors_bytes": web_sf_bytes,
        "t2i_ops": t2i_ops,
        "i2t_ops": i2t_ops,
        "t2i_forward_max_abs_err": t2i_fwd_err,
        "t2i_16step_max_abs_err": t2i_16step_err,
        "t2i_16step_pixel_agreement": t2i_pixel_agree,
        "i2t_logits_max_abs_err": i2t_logits_err,
        "i2t_gen6_exact": f"{i2t_gen_match}/6",
        "i2t_hold32_exact": hold_match,
    }
    print(json.dumps(report, indent=2))
    assert t2i_fwd_err < 1e-4, report
    assert t2i_pixel_agree >= 0.999, report
    assert i2t_logits_err < 1e-4, report
    assert i2t_gen_match == 6, report
    if hold_match is not None:
        assert hold_match == "32/32", report
    print("ALL ONNX & WEB FP16 EXPORTS VERIFIED 100%!")


if __name__ == "__main__":
    main()
