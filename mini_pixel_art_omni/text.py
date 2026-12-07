"""Word-level tokenization and vocabulary utilities for mini-pixel-art-omni."""
from __future__ import annotations

import re

PAD, UNK, NULL, BOS, EOS = 0, 1, 2, 3, 4
N_SPECIAL = 5
T2I_TEXT_LEN = 12
I2T_LEN = 13
IGNORE_INDEX = -100

_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def words(caption: str) -> list[str]:
    return _WORD.findall(caption.lower())


def encode_t2i(caption: str, vocab: dict[str, int]) -> list[int]:
    """Encode caption for T2I conditioning (fixed length 12, right-padded with PAD)."""
    ids = [vocab.get(w, UNK) for w in words(caption)][:T2I_TEXT_LEN]
    return ids + [PAD] * (T2I_TEXT_LEN - len(ids))


def encode_i2t(caption: str, vocab: dict[str, int]) -> tuple[list[int], list[int]]:
    """Encode caption for causal I2T teacher forcing: returns (ar_in[13], ar_tgt[13]).

    Full sequence is [BOS, w_1, ..., w_k, EOS] with k <= 12 (length 2..14).
    ar_in  = seq[:-1] padded with PAD to 13.
    ar_tgt = seq[1:]  padded with IGNORE_INDEX (-100) to 13.
    """
    w_ids = [vocab.get(w, UNK) for w in words(caption)][:T2I_TEXT_LEN]
    seq = [BOS] + w_ids + [EOS]
    ar_in = seq[:-1]
    ar_tgt = seq[1:]
    pad_n = I2T_LEN - len(ar_in)
    return ar_in + [PAD] * pad_n, ar_tgt + [IGNORE_INDEX] * pad_n


def build_inv_vocab(vocab: dict[str, int]) -> dict[int, str]:
    inv = {PAD: "<pad>", UNK: "<unk>", NULL: "<null>", BOS: "<bos>", EOS: "<eos>"}
    for w, idx in vocab.items():
        inv[int(idx)] = w
    return inv


def decode_tokens(ids: list[int], inv_vocab: dict[int, str]) -> list[str]:
    out = []
    for i in ids:
        i = int(i)
        if i in (EOS, PAD):
            break
        if i in (BOS, NULL):
            continue
        out.append(inv_vocab.get(i, "<unk>"))
    return out
