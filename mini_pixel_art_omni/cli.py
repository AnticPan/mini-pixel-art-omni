"""Command-line interface for mini-pixel-art-omni (T2I and I2T)."""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import DEFAULT_REPO_ID, REQUIRED_FILES, Pipeline


def _default_source() -> str:
    # Package lives in <repo_root>/mini_pixel_art_omni/; check <repo_root> first
    repo_root = Path(__file__).resolve().parents[1]
    if all((repo_root / f).exists() for f in REQUIRED_FILES):
        return str(repo_root)
    return DEFAULT_REPO_ID


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="python -m mini_pixel_art_omni",
        description="Unified 16x16 pixel-art Text-to-Image and Image-to-Text inference CLI.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_t2i = sub.add_parser("t2i", help="generate 16x16 sprites from text captions")
    p_t2i.add_argument("captions", nargs="+", help="one or more short English captions")
    p_t2i.add_argument("--model", default=_default_source(), help="local directory or Hugging Face repo id")
    p_t2i.add_argument("--out", default="sheet.png", help="output sprite-sheet PNG path")
    p_t2i.add_argument("--n", type=int, default=8, help="sprites per caption")
    p_t2i.add_argument("--steps", type=int, default=None, help="override Euler sampling steps (default 16)")
    p_t2i.add_argument("--cfg", type=float, default=None, help="override RGB classifier-free guidance (default 1.5)")
    p_t2i.add_argument("--cfg-alpha", type=float, default=None, help="override alpha CFG (default 1.5)")
    p_t2i.add_argument("--seed", type=int, default=0, help="random seed for initial noise")
    p_t2i.add_argument("--scale", type=int, default=8, help="nearest-neighbour upscale factor")
    p_t2i.add_argument("--device", default="cpu", help="cpu | cuda | mps")

    p_i2t = sub.add_parser("i2t", help="caption one or more 16x16 pixel-art images")
    p_i2t.add_argument("images", nargs="+", help="input image file paths")
    p_i2t.add_argument("--model", default=_default_source(), help="local directory or Hugging Face repo id")
    p_i2t.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy decoding")
    p_i2t.add_argument("--seed", type=int, default=0, help="random seed when temperature > 0")
    p_i2t.add_argument("--device", default="cpu", help="cpu | cuda | mps")

    args = ap.parse_args()
    pipe = Pipeline.from_pretrained(args.model, device=args.device)

    if args.cmd == "t2i":
        from PIL import Image

        unk = pipe.unknown_words(args.captions)
        if unk:
            print("out-of-vocabulary words (mapped to <unk>):", unk)
        kw = {}
        if args.steps is not None:
            kw["steps"] = args.steps
        if args.cfg is not None:
            kw["cfg"] = args.cfg
        if args.cfg_alpha is not None:
            kw["cfg_alpha"] = args.cfg_alpha
        expanded = [c for c in args.captions for _ in range(args.n)]
        imgs = pipe.generate(expanded, seed=args.seed, **kw)
        s = args.scale
        sheet = Image.new("RGBA", (args.n * 16 * s, len(args.captions) * 16 * s), (0, 0, 0, 0))
        for k, im in enumerate(imgs):
            tile = Image.fromarray(im, "RGBA").resize((16 * s, 16 * s), Image.NEAREST)
            sheet.alpha_composite(tile, ((k % args.n) * 16 * s, (k // args.n) * 16 * s))
        sheet.save(args.out)
        print("saved", args.out)
    else:
        caps = pipe.caption(args.images, temperature=args.temperature, seed=args.seed)
        for path, cap in zip(args.images, caps):
            print(f"{path}: {cap}")
