"""Training configuration and mode presets for mini-pixel-art-omni."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class TrainConfig:
    # Mode: "unified" (T2I + I2T), "t2i_only", "i2t_only", or "shuffled_control"
    mode: str = "unified"

    # Architecture (matches released 18.9M model)
    width: int = 192
    depth: int = 8
    heads: int = 4
    patch: int = 2
    mlp_ratio: int = 4
    gate_init: float = 0.1
    tie_lm_head: bool = False
    decoupled_text: bool = True
    i2t_text_dropout: float = 0.10

    # Schedule & optimization (150k steps: 57.6M T2I views, 19.2M I2T views)
    steps: int = 150_000
    warmup_steps: int = 2_500
    lr: float = 1e-3
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.99
    ema_decay: float = 0.999
    grad_clip: float = 0.0

    # Batch sizes & objective weights
    batch_t2i: int = 384
    batch_i2t: int = 128
    cap_drop: float = 0.10
    lambda_ce: float = 0.02
    t_min: float = 0.05

    # Logging & checkpointing
    log_every: int = 200
    val_every: int = 5_000
    ckpt_every: int = 25_000

    def to_dict(self) -> dict:
        return asdict(self)


def preset_config(mode: str) -> TrainConfig:
    if mode == "unified":
        return TrainConfig(mode="unified", decoupled_text=True, i2t_text_dropout=0.10)
    if mode == "shuffled_control":
        return TrainConfig(mode="shuffled_control", decoupled_text=True, i2t_text_dropout=0.10)
    if mode == "t2i_only":
        return TrainConfig(mode="t2i_only", decoupled_text=False, i2t_text_dropout=0.0)
    if mode == "i2t_only":
        return TrainConfig(mode="i2t_only", decoupled_text=False, i2t_text_dropout=0.10)
    raise ValueError(f"Unsupported mode: {mode}. Choose from unified, t2i_only, i2t_only, shuffled_control.")
