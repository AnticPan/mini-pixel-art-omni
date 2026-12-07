"""Export a trained checkpoint's EMA weights to Hugging Face release format (model.safetensors + config.json).

Usage:
    python -m training.export_safetensors --ckpt outputs/omni-s0/final.pt --data data --out release_out
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from mini_pixel_art_omni import text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="path to trained checkpoint (e.g. final.pt)")
    ap.add_argument("--data", default="data", help="prepared data directory containing vocab.json and palette.npy")
    ap.add_argument("--out", required=True, help="output directory for release files")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    ema = {k: v.detach().to(dtype=torch.float32).contiguous().cpu() for k, v in ck["ema"].items()}
    for k, v in ema.items():
        if not torch.isfinite(v).all():
            raise ValueError(f"Non-finite parameter in exported EMA state: {k}")

    sf_path = out / "model.safetensors"
    save_file(ema, str(sf_path), metadata={"format": "pt"})

    raw_cfg = ck["cfg"]
    mc = raw_cfg["model"] if "model" in raw_cfg else raw_cfg
    config = {
        "model_type": "mini-pixel-art-omni",
        "architectures": ["PixelArtOmni"],
        "model": {
            "n_vocab": int(ck["n_vocab"]),
            "width": int(mc["width"]),
            "depth": int(mc["depth"]),
            "heads": int(mc["heads"]),
            "patch": int(mc["patch"]),
            "mlp_ratio": int(mc["mlp_ratio"]),
            "tie_lm_head": bool(mc["tie_lm_head"]),
            "decoupled_text": bool(mc["decoupled_text"]),
        },
        "text": {
            "pad_id": text.PAD,
            "unk_id": text.UNK,
            "null_id": text.NULL,
            "bos_id": text.BOS,
            "eos_id": text.EOS,
            "t2i_max_words": text.T2I_TEXT_LEN,
            "i2t_max_words": text.T2I_TEXT_LEN,
        },
        "sampler": {
            "steps": 16,
            "cfg": 1.5,
            "cfg_alpha": 1.5,
            "t_stop": 0.05,
            "heun": False,
        },
        "captioner": {
            "max_words": text.T2I_TEXT_LEN,
            "temperature": 0.0,
        },
        "palette_size": 4097,
        "image_size": 16,
        "dtype": "float32",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (out / "vocab.json").write_bytes((data_dir / "vocab.json").read_bytes())
    pal = np.load(data_dir / "palette.npy").astype(np.uint8)
    assert pal.shape == (4097, 3)
    (out / "palette.bin").write_bytes(pal.tobytes())

    n_params = sum(v.numel() for v in ema.values())
    print(f"Exported {sf_path} ({sf_path.stat().st_size:,} bytes, {n_params:,} params) + config.json + vocab.json + palette.bin")


if __name__ == "__main__":
    main()
