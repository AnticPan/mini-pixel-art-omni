"""mini-pixel-art-omni: unified 16x16 pixel-art T2I + I2T inference package."""
from __future__ import annotations

DEFAULT_REPO_ID = "AnticPan/mini-pixel-art-omni"

__all__ = ["DEFAULT_REPO_ID", "OnnxPipeline", "Pipeline", "PixelArtOmni", "sample_t2i"]


def __getattr__(name: str):
    if name == "OnnxPipeline":
        from .onnx_pipeline import OnnxPipeline

        return OnnxPipeline
    if name == "Pipeline":
        from .pipeline import Pipeline

        return Pipeline
    if name == "PixelArtOmni":
        from .model import PixelArtOmni

        return PixelArtOmni
    if name == "sample_t2i":
        from .sampler import sample_t2i

        return sample_t2i
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
