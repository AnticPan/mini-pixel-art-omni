"""Prepare Angais/pixel-art-atlas-1.4m for training and evaluation.

Usage:
    python -m training.prep_data --out data
    python -m training.prep_data --zip /path/to/pixel-art-16x16-1.4m.zip --out data
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from mini_pixel_art_omni import text

HF_REPO_ID = "Angais/pixel-art-atlas-1.4m"
HF_FILENAME = "pixel-art-16x16-1.4m.zip"
HF_REVISION = "bf78f8c8cbafa6d07718111a94d41e2dd79ddaa7"
HOLD_SPLIT_SEED = 20261116


def resolve_zip(zip_path: str | None, revision: str, cache_dir: str) -> Path:
    if zip_path:
        return Path(zip_path)
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        repo_type="dataset",
        revision=revision,
        local_dir=cache_dir,
    )
    return Path(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", default=None, help="local path to pixel-art-16x16-1.4m.zip (otherwise downloaded from HF)")
    ap.add_argument("--hf-revision", default=HF_REVISION, help="pinned Hugging Face dataset commit SHA")
    ap.add_argument("--hf-cache", default="data/raw", help="local download cache directory")
    ap.add_argument("--out", default="data", help="output directory for prepared numpy arrays")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = resolve_zip(args.zip, args.hf_revision, args.hf_cache)

    with zipfile.ZipFile(zip_path) as z:
        names = {n.split("/")[-1]: n for n in z.namelist()}
        load = lambda n: np.load(io.BytesIO(z.read(names[n])), allow_pickle=False)
        tokens = load("tokens.npy")
        palette = load("palette.npy")
        split = load("split.npy")
        captions = json.loads(z.read(names["captions.json"]))

    n = len(captions)
    assert tokens.shape == (n, 256) and palette.shape == (4097, 3)

    # Hold out 4,096 random rows from the official training split (split=2) using a fixed seed
    split = split.astype(np.int8).copy()
    train_pool = np.flatnonzero(split == 0)
    n_hold = min(4096, len(train_pool) // 2) if len(train_pool) < 8192 else 4096
    hold_idx = np.random.default_rng(HOLD_SPLIT_SEED).choice(train_pool, n_hold, replace=False)
    split[hold_idx] = 2

    # Build word vocabulary strictly from split=0 training captions (ids start at N_SPECIAL = 5)
    freq = collections.Counter(w for c, s in zip(captions, split) if s == 0 for w in text.words(c))
    vocab = {w: i + text.N_SPECIAL for i, (w, _) in enumerate(freq.most_common())}

    cap_ids = np.array([text.encode_t2i(c, vocab) for c in captions], dtype=np.int16)
    ar_in = np.empty((n, text.I2T_LEN), dtype=np.int16)
    ar_tgt = np.empty((n, text.I2T_LEN), dtype=np.int16)
    for i, c in enumerate(captions):
        ai, at = text.encode_i2t(c, vocab)
        ar_in[i] = ai
        ar_tgt[i] = at

    np.save(out / "tokens.npy", tokens.astype(np.int16))
    np.save(out / "palette.npy", palette.astype(np.uint8))
    np.save(out / "split.npy", split)
    np.save(out / "cap_ids.npy", cap_ids)
    np.save(out / "ar_in.npy", ar_in)
    np.save(out / "ar_tgt.npy", ar_tgt)
    (out / "vocab.json").write_text(json.dumps(vocab, indent=1) + "\n", encoding="utf-8")

    val_caps = [captions[i] for i in np.flatnonzero(split == 1)]
    hold_caps = [captions[i] for i in np.flatnonzero(split == 2)]
    (out / "captions_val.json").write_text(json.dumps(val_caps, indent=1) + "\n", encoding="utf-8")
    (out / "captions_hold.json").write_text(json.dumps(hold_caps, indent=1) + "\n", encoding="utf-8")

    summary = {
        "n_total": n,
        "n_train": int((split == 0).sum()),
        "n_val": int((split == 1).sum()),
        "n_hold": int((split == 2).sum()),
        "vocab_words": len(vocab),
        "n_vocab_total": len(vocab) + text.N_SPECIAL,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
