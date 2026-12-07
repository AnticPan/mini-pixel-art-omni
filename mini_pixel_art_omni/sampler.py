"""Flow matching sampler with static per-layer text KV cache for T2I generation."""
from __future__ import annotations

import math

import torch

from .model import PixelArtOmni
from .text import NULL, PAD


@torch.no_grad()
def sample_t2i(
    model: PixelArtOmni,
    cap_ids: torch.Tensor,
    noise: torch.Tensor,
    steps: int = 16,
    cfg: float = 1.5,
    cfg_alpha: float | None = 1.5,
    t_stop: float = 0.05,
    heun: bool = False,
) -> torch.Tensor:
    """Integrate z_t = (1-t)x + t*eps from t=1 to t=0 using x-prediction with CFG.

    Keep t_stop = 0.05: the model was trained with max(t, 0.05) in the velocity loss,
    so the final Euler step jumps directly from t_stop to 0.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps}")
    if not (0.0 <= t_stop < 1.0):
        raise ValueError(f"t_stop must satisfy 0 <= t_stop < 1, got {t_stop}")
    cfg_alpha = cfg if cfg_alpha is None else cfg_alpha
    if not (math.isfinite(cfg) and math.isfinite(cfg_alpha)):
        raise ValueError(f"cfg and cfg_alpha must be finite, got {cfg}, {cfg_alpha}")

    use_cfg = not (cfg == 1.0 and cfg_alpha == 1.0)
    scale = torch.tensor([cfg, cfg, cfg, cfg_alpha], device=noise.device, dtype=torch.float32).view(1, 4, 1, 1)

    if use_cfg:
        null = torch.full_like(cap_ids, PAD)
        null[:, 0] = NULL
        both_kv = model.encode_text_kv(torch.cat([cap_ids, null], dim=0))
    else:
        cond_kv = model.encode_text_kv(cap_ids)

    def x_pred(z: torch.Tensor, t_val: float) -> torch.Tensor:
        if not use_cfg:
            tt = torch.full((z.shape[0],), t_val, device=z.device)
            out = model.forward_image_given_text_kv(z, tt, cond_kv).float()
        else:
            zz = torch.cat([z, z], dim=0)
            tt = torch.full((zz.shape[0],), t_val, device=z.device)
            xc, xu = model.forward_image_given_text_kv(zz, tt, both_kv).float().chunk(2, dim=0)
            out = xu + scale * (xc - xu)
        if not torch.isfinite(out).all():
            raise ValueError(f"Non-finite prediction at t={t_val}")
        return out

    z = noise.clone().float()
    if t_stop > 0.0:
        ts = torch.linspace(1.0, t_stop, steps).tolist() + [0.0] if steps > 1 else [1.0, 0.0]
    else:
        ts = torch.linspace(1.0, 0.0, steps + 1).tolist()

    for t_cur, t_next in zip(ts[:-1], ts[1:]):
        x0 = x_pred(z, t_cur)
        if not heun or t_next == 0.0:
            z = (t_next / t_cur) * z + (1.0 - t_next / t_cur) * x0
        else:
            v1 = (z - x0) / t_cur
            z1 = z + (t_next - t_cur) * v1
            v2 = (z1 - x_pred(z1, t_next)) / t_next
            z = z + (t_next - t_cur) * 0.5 * (v1 + v2)
    return z
