"""Pure-NumPy / ONNX Runtime inference pipeline for mini-pixel-art-omni (no PyTorch required).

Depends only on numpy, onnxruntime and Pillow (plus huggingface_hub when loading from HF Hub).

Examples:
    from mini_pixel_art_omni.onnx_pipeline import OnnxPipeline

    pipe = OnnxPipeline.from_pretrained("AnticPan/mini-pixel-art-omni")
    sprites = pipe.generate(["red potion bottle", "silver greatsword"], seed=0)
    print(pipe.caption(sprites))
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .text import BOS, EOS, NULL, PAD, T2I_TEXT_LEN, build_inv_vocab, decode_tokens, encode_t2i, words

DEFAULT_REPO_ID = "AnticPan/mini-pixel-art-omni"
BASE_FILES = ("config.json", "vocab.json", "palette.bin")
ONNX_FILES = ("onnx/t2i.onnx", "onnx/i2t.onnx")


def _encode_tokens_np(tokens: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """[B, 256] palette indices -> [B, 4, 16, 16] float32 RGBA in [-1, 1]."""
    tok = tokens.astype(np.int64)
    opaque = (tok != 0)[..., None]
    rgb = palette[tok].astype(np.float32) / 127.5 - 1.0
    rgb = np.where(opaque, rgb, 0.0).astype(np.float32)
    alpha = (opaque.astype(np.float32) * 2.0 - 1.0).astype(np.float32)
    return np.concatenate([rgb, alpha], axis=-1).reshape(-1, 16, 16, 4).transpose(0, 3, 1, 2).copy()


def _snap_np(x: np.ndarray, palette: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """[B, 4, 16, 16] float32 -> [B, 256] int64 palette indices (0 = transparent when alpha < 0)."""
    px = np.ascontiguousarray(x.astype(np.float32).transpose(0, 2, 3, 1).reshape(-1, 4))
    pal = np.ascontiguousarray(palette[1:].astype(np.float32) / 127.5 - 1.0)
    pal_t = np.ascontiguousarray(pal.T)
    pal_sq = (pal * pal).sum(axis=-1)
    out = np.empty(px.shape[0], dtype=np.int64)
    for s in range(0, px.shape[0], chunk):
        c = np.ascontiguousarray(px[s : s + chunk, :3])
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            dot = c @ pal_t
        d = (c * c).sum(axis=-1, keepdims=True) - 2.0 * dot + pal_sq
        out[s : s + chunk] = np.argmin(d, axis=-1) + 1
    out[px[:, 3] < 0.0] = 0
    return out.reshape(-1, 256)


def _to_rgba_np(tokens: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """[B, 256] -> [B, 16, 16, 4] uint8 RGBA."""
    tok = tokens.astype(np.int64)
    rgb = palette[tok]
    a = ((tok != 0).astype(np.uint8) * 255)[..., None]
    return np.concatenate([rgb, a], axis=-1).reshape(-1, 16, 16, 4)


def _rgba_to_tensor_np(rgba: np.ndarray, palette: np.ndarray, snap_to_palette: bool = True) -> np.ndarray:
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.shape[1:] != (16, 16, 4):
        raise ValueError(f"Expected RGBA shape [B, 16, 16, 4], got {arr.shape}")
    t = arr.astype(np.float32)
    opaque = t[..., 3:4] >= 128.0
    rgb = np.where(opaque, t[..., :3] / 127.5 - 1.0, 0.0).astype(np.float32)
    alpha = (opaque.astype(np.float32) * 2.0 - 1.0).astype(np.float32)
    x = np.concatenate([rgb, alpha], axis=-1).transpose(0, 3, 1, 2).copy()
    if snap_to_palette:
        return _encode_tokens_np(_snap_np(x, palette), palette)
    return x


class OnnxPipeline:
    """Standalone ONNX Runtime pipeline for both T2I and I2T (zero PyTorch dependency)."""

    def __init__(
        self,
        root: str | Path,
        providers: list[str] | None = None,
        *,
        _files: dict[str, Path] | None = None,
    ):
        import onnxruntime as ort

        if _files is None:
            root = Path(root)
            _files = {name: root / name for name in BASE_FILES + ONNX_FILES}

        cfg = json.loads(_files["config.json"].read_text(encoding="utf-8"))
        self.config = cfg
        self.vocab: dict[str, int] = json.loads(_files["vocab.json"].read_text(encoding="utf-8"))
        self.inv_vocab = build_inv_vocab(self.vocab)
        self.palette = np.frombuffer(_files["palette.bin"].read_bytes(), dtype=np.uint8).reshape(-1, 3).copy()
        self.sampler = dict(cfg["sampler"])
        self.captioner = dict(cfg.get("captioner", {"max_words": T2I_TEXT_LEN, "temperature": 0.0}))

        prov = providers or ["CPUExecutionProvider"]
        self.t2i_sess = ort.InferenceSession(str(_files["onnx/t2i.onnx"]), providers=prov)
        self.i2t_sess = ort.InferenceSession(str(_files["onnx/i2t.onnx"]), providers=prov)

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str | Path = DEFAULT_REPO_ID,
        providers: list[str] | None = None,
        revision: str | None = None,
    ) -> "OnnxPipeline":
        local = Path(repo_id_or_dir)
        if local.is_dir() and all((local / f).exists() for f in BASE_FILES + ONNX_FILES):
            return cls(local, providers=providers)

        from huggingface_hub import hf_hub_download

        files = {
            fname: Path(hf_hub_download(str(repo_id_or_dir), fname, revision=revision))
            for fname in BASE_FILES + ONNX_FILES
        }
        return cls(files["config.json"].parent, providers=providers, _files=files)

    def unknown_words(self, captions: list[str] | str) -> list[str]:
        if isinstance(captions, str):
            captions = [captions]
        return [w for c in captions for w in words(c) if w not in self.vocab]

    def predict_t2i(self, z: np.ndarray, t_val: float, cap_ids: np.ndarray) -> np.ndarray:
        t_arr = np.full((z.shape[0],), float(t_val), dtype=np.float32)
        return self.t2i_sess.run(None, {"z": z.astype(np.float32), "t": t_arr, "cap_ids": cap_ids.astype(np.int64)})[0]

    def sample_t2i(
        self,
        cap_ids: np.ndarray,
        noise: np.ndarray,
        steps: int = 16,
        cfg: float = 1.5,
        cfg_alpha: float = 1.5,
        t_stop: float = 0.05,
        heun: bool = False,
    ) -> np.ndarray:
        use_cfg = not (cfg == 1.0 and cfg_alpha == 1.0)
        scale = np.array([cfg, cfg, cfg, cfg_alpha], dtype=np.float32).reshape(1, 4, 1, 1)
        if use_cfg:
            null = np.full_like(cap_ids, PAD)
            null[:, 0] = NULL
            both_ids = np.concatenate([cap_ids, null], axis=0)

        def x_pred(z: np.ndarray, t_val: float) -> np.ndarray:
            if not use_cfg:
                return self.predict_t2i(z, t_val, cap_ids)
            out = self.predict_t2i(np.concatenate([z, z], axis=0), t_val, both_ids)
            xc, xu = np.split(out, 2, axis=0)
            return xu + scale * (xc - xu)

        z = noise.astype(np.float32).copy()
        if t_stop > 0.0:
            ts = np.linspace(1.0, t_stop, steps).tolist() + [0.0] if steps > 1 else [1.0, 0.0]
        else:
            ts = np.linspace(1.0, 0.0, steps + 1).tolist()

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

    def generate(self, captions: list[str] | str, seed: int = 0, **kw) -> np.ndarray:
        """Text-to-Image: returns uint8 RGBA array [len(captions), 16, 16, 4]."""
        if isinstance(captions, str):
            captions = [captions]
        ids = np.array([encode_t2i(c, self.vocab) for c in captions], dtype=np.int64)
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((len(captions), 4, 16, 16)).astype(np.float32)
        z = self.sample_t2i(ids, noise, **{**self.sampler, **kw})
        return _to_rgba_np(_snap_np(z, self.palette), self.palette)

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

        x = _rgba_to_tensor_np(arr, self.palette, snap_to_palette=snap_to_palette)
        b = x.shape[0]
        mw = self.captioner["max_words"] if max_words is None else max_words
        temp = self.captioner["temperature"] if temperature is None else temperature
        rng = np.random.default_rng(seed)

        seq = np.full((b, 1), BOS, dtype=np.int64)
        finished = np.zeros(b, dtype=bool)
        generated = []
        for pos in range(mw):
            logits = self.i2t_sess.run(None, {"x": x, "ar_in": seq})[0][:, -1, :].copy()
            logits[:, PAD] = -1e9
            logits[:, NULL] = -1e9
            logits[:, BOS] = -1e9
            if temp <= 0.0:
                nxt = np.argmax(logits, axis=-1).astype(np.int64)
            else:
                z = logits / float(temp)
                z -= z.max(axis=-1, keepdims=True)
                probs = np.exp(z)
                probs /= probs.sum(axis=-1, keepdims=True)
                nxt = np.array([rng.choice(probs.shape[-1], p=probs[i]) for i in range(b)], dtype=np.int64)
            nxt = np.where(finished, PAD, nxt)
            generated.append(nxt)
            finished |= nxt == EOS
            if finished.all():
                break
            seq = np.concatenate([seq, nxt[:, None]], axis=1)

        toks = np.stack(generated, axis=1) if generated else np.zeros((b, 0), dtype=np.int64)
        return [" ".join(decode_tokens(row.tolist(), self.inv_vocab)) for row in toks]
