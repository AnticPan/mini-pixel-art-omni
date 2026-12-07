"""High-level Pipeline for loading and running mini-pixel-art-omni (T2I and I2T)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .codec import rgba_to_tensor, snap, to_rgba
from .model import PixelArtOmni
from .sampler import sample_t2i
from .text import T2I_TEXT_LEN, build_inv_vocab, decode_tokens, encode_t2i, words

DEFAULT_REPO_ID = "AnticPan/mini-pixel-art-omni"
REQUIRED_FILES = ("config.json", "model.safetensors", "vocab.json", "palette.bin")


class Pipeline:
    """Unified Text-to-Image and Image-to-Text inference pipeline."""

    def __init__(
        self,
        root: str | Path,
        device: str = "cpu",
        *,
        _files: dict[str, Path] | None = None,
    ):
        from safetensors.torch import load_file

        if _files is None:
            root = Path(root)
            _files = {name: root / name for name in REQUIRED_FILES}

        cfg = json.loads(_files["config.json"].read_text(encoding="utf-8"))
        self.config = cfg
        self.vocab: dict[str, int] = json.loads(_files["vocab.json"].read_text(encoding="utf-8"))
        self.inv_vocab = build_inv_vocab(self.vocab)
        pal_np = np.frombuffer(_files["palette.bin"].read_bytes(), dtype=np.uint8).reshape(-1, 3).copy()
        self.palette = torch.from_numpy(pal_np).to(device)
        self.model = PixelArtOmni(**cfg["model"]).to(device).eval()
        state = load_file(str(_files["model.safetensors"]), device=str(device))
        self.model.load_state_dict(state, strict=True)
        self.sampler = dict(cfg["sampler"])
        self.captioner = dict(cfg.get("captioner", {"max_words": T2I_TEXT_LEN, "temperature": 0.0}))
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str | Path = DEFAULT_REPO_ID,
        device: str = "cpu",
        revision: str | None = None,
    ) -> "Pipeline":
        """Load from a local directory or download directly from the Hugging Face Hub."""
        local = Path(repo_id_or_dir)
        if local.is_dir() and all((local / f).exists() for f in REQUIRED_FILES):
            return cls(local, device=device)

        from huggingface_hub import hf_hub_download

        files = {
            fname: Path(hf_hub_download(str(repo_id_or_dir), fname, revision=revision))
            for fname in REQUIRED_FILES
        }
        return cls(files["config.json"].parent, device=device, _files=files)

    def unknown_words(self, captions: list[str] | str) -> list[str]:
        if isinstance(captions, str):
            captions = [captions]
        return [w for c in captions for w in words(c) if w not in self.vocab]

    def generate(self, captions: list[str] | str, seed: int = 0, **kw) -> np.ndarray:
        """Text-to-Image: returns uint8 RGBA array [len(captions), 16, 16, 4]."""
        if isinstance(captions, str):
            captions = [captions]
        ids = torch.tensor([encode_t2i(c, self.vocab) for c in captions], dtype=torch.long, device=self.device)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(len(captions), 4, 16, 16, generator=gen).to(self.device)
        z = sample_t2i(self.model, ids, noise, **{**self.sampler, **kw})
        return to_rgba(snap(z, self.palette), self.palette)

    __call__ = generate

    def caption(
        self,
        images,
        max_words: int | None = None,
        temperature: float | None = None,
        seed: int = 0,
        snap_to_palette: bool = True,
    ) -> list[str]:
        """Image-to-Text: accepts file path(s), PIL Image(s), or uint8 [B, 16, 16, 4] RGBA array."""
        from PIL import Image

        if isinstance(images, np.ndarray):
            arr = images[None, ...] if images.ndim == 3 else images
        else:
            items = images if isinstance(images, (list, tuple)) else [images]
            rgba_list = []
            for item in items:
                if isinstance(item, (str, Path)):
                    im = Image.open(item).convert("RGBA")
                elif isinstance(item, Image.Image):
                    im = item.convert("RGBA")
                elif isinstance(item, np.ndarray):
                    im = Image.fromarray(item.astype(np.uint8), "RGBA")
                else:
                    raise TypeError(f"Unsupported image input type: {type(item)}")
                if im.size != (16, 16):
                    im = im.resize((16, 16), Image.NEAREST)
                rgba_list.append(np.asarray(im, dtype=np.uint8))
            arr = np.stack(rgba_list, axis=0)

        x = rgba_to_tensor(arr, self.palette, snap_to_palette=snap_to_palette)
        mw = self.captioner["max_words"] if max_words is None else max_words
        temp = self.captioner["temperature"] if temperature is None else temperature
        gen = torch.Generator(device=self.device).manual_seed(seed) if temp > 0.0 else None
        toks = self.model.generate_caption(x, max_words=mw, temperature=temp, gen=gen)
        return [" ".join(decode_tokens(row.tolist(), self.inv_vocab)) for row in toks]
