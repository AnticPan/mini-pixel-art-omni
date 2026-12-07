"""In-memory dataset loader for paired T2I, paired I2T, and shuffled-caption control training."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from mini_pixel_art_omni import codec, text


class PixelArtDataset:
    """Keeps the compact palette-indexed sprite arrays in memory (~0.8 GB)."""

    def __init__(self, root: str | Path, device: str = "cpu"):
        root = Path(root)
        self.root = root
        self.device = device
        self.palette = torch.from_numpy(np.load(root / "palette.npy")).to(device)
        self.tokens = torch.from_numpy(np.load(root / "tokens.npy").astype(np.int16)).to(device)
        self.cap_ids = torch.from_numpy(np.load(root / "cap_ids.npy")).to(device)
        self.ar_in = torch.from_numpy(np.load(root / "ar_in.npy")).to(device)
        self.ar_tgt = torch.from_numpy(np.load(root / "ar_tgt.npy")).to(device)
        split = torch.from_numpy(np.load(root / "split.npy")).to(device)

        self.train_idx = torch.nonzero(split == 0).squeeze(1)
        self.val_idx = torch.nonzero(split == 1).squeeze(1)
        self.hold_idx = torch.nonzero(split == 2).squeeze(1)
        self.vocab: dict[str, int] = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
        self.inv_vocab = text.build_inv_vocab(self.vocab)
        self.n_vocab = len(self.vocab) + text.N_SPECIAL

    def images(self, idx: torch.Tensor) -> torch.Tensor:
        return codec.encode_tokens(self.tokens[idx], self.palette)

    def sample_t2i_batch(self, batch_size: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self.train_idx[torch.randint(len(self.train_idx), (batch_size,), device=self.device, generator=gen)]
        return self.images(idx), self.cap_ids[idx].long()

    def sample_i2t_batch(
        self,
        batch_size: int,
        gen: torch.Generator,
        *,
        shuffle_pairs: bool = False,
        shuf_gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx_img = self.train_idx[torch.randint(len(self.train_idx), (batch_size,), device=self.device, generator=gen)]
        if shuffle_pairs and batch_size > 1:
            sg = gen if shuf_gen is None else shuf_gen
            arange = torch.arange(batch_size, device=self.device)
            perm = None
            for _ in range(32):
                cand = torch.randperm(batch_size, device=self.device, generator=sg)
                if not (cand == arange).any():
                    perm = cand
                    break
            if perm is None:
                shift = int(torch.randint(1, batch_size, (1,), device=self.device, generator=sg).item())
                perm = torch.roll(arange, shifts=shift)
            idx_txt = idx_img[perm]
        else:
            idx_txt = idx_img
        return self.images(idx_img), self.ar_in[idx_txt].long(), self.ar_tgt[idx_txt].long()
