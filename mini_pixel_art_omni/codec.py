"""Palette codec: continuous [-1, 1] RGBA <-> 4,097-entry palette indices <-> uint8 RGBA."""
from __future__ import annotations

import numpy as np
import torch


def encode_tokens(tokens: torch.Tensor, palette: torch.Tensor) -> torch.Tensor:
    """[B, 256] palette indices -> [B, 4, 16, 16] continuous RGBA in [-1, 1]."""
    tok = tokens.long()
    opaque = (tok != 0).unsqueeze(-1)
    rgb = palette.to(tok.device)[tok].float() / 127.5 - 1.0
    rgb = torch.where(opaque, rgb, torch.zeros_like(rgb))
    alpha = opaque.float() * 2.0 - 1.0
    return torch.cat([rgb, alpha], -1).view(-1, 16, 16, 4).permute(0, 3, 1, 2).contiguous()


def snap(x: torch.Tensor, palette: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    """[B, 4, 16, 16] in [-1, 1] -> [B, 256] palette indices (0 = transparent when alpha < 0)."""
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite pixel values received in codec.snap.")
    px = x.float().permute(0, 2, 3, 1).reshape(-1, 4)
    pal = palette.to(x.device)[1:].float() / 127.5 - 1.0
    pal_sq = (pal * pal).sum(-1)
    out = torch.empty(px.shape[0], dtype=torch.long, device=x.device)
    for s in range(0, px.shape[0], chunk):
        c = px[s : s + chunk, :3]
        d = (c * c).sum(-1, keepdim=True) - 2.0 * c @ pal.T + pal_sq
        out[s : s + chunk] = d.argmin(-1) + 1
    out[px[:, 3] < 0] = 0
    return out.view(-1, 256)


def to_rgba(tokens: torch.Tensor, palette: torch.Tensor) -> np.ndarray:
    """[B, 256] -> [B, 16, 16, 4] uint8 RGBA."""
    tok = tokens.long().cpu()
    rgb = palette.cpu()[tok]
    a = ((tok != 0).to(torch.uint8) * 255).unsqueeze(-1)
    return torch.cat([rgb, a], -1).view(-1, 16, 16, 4).numpy()


def rgba_to_tensor(rgba: np.ndarray, palette: torch.Tensor, snap_to_palette: bool = True) -> torch.Tensor:
    """uint8 [B, 16, 16, 4] RGBA -> [B, 4, 16, 16] model input tensor in [-1, 1]."""
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.shape[1:] != (16, 16, 4):
        raise ValueError(f"Expected RGBA shape [B, 16, 16, 4], got {arr.shape}")
    t = torch.from_numpy(arr.copy()).to(palette.device).float()
    opaque = t[..., 3:4] >= 128.0
    rgb = torch.where(opaque, t[..., :3] / 127.5 - 1.0, torch.zeros_like(t[..., :3]))
    alpha = opaque.float() * 2.0 - 1.0
    x = torch.cat([rgb, alpha], dim=-1).permute(0, 3, 1, 2).contiguous()
    if snap_to_palette:
        return encode_tokens(snap(x, palette), palette)
    return x
