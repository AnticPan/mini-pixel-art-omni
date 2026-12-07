# mini-pixel-art-omni

A tiny unified multimodal model (18.9M total parameters) for 16×16 pixel-art sprites that performs both **text-to-image generation (T2I)** and **image-to-text captioning (I2T)** in a single pixel-space network—with no VAE, no pretrained vision backbone, and no pretrained text encoder.

![Text-to-Image samples from mini-pixel-art-omni: 8 seeds for each of 6 captions](assets/sample-t2i.png)

*Text-to-image, 16 Euler steps, CFG 1.5, consecutive seeds 0–7 (not cherry-picked across seeds).*

![Image-to-Text predictions on the first 16 held-out sprites](assets/sample-i2t.png)

*Image-to-text greedy captioning on the first 16 held-out sprites (never seen during training). Not cherry-picked.*

**[Try it in your browser (WebGPU Demo) →](https://anticpan.github.io/mini-pixel-art-omni/)** · Weights: [huggingface.co/AnticPan/mini-pixel-art-omni](https://huggingface.co/AnticPan/mini-pixel-art-omni) · Technical Report: [report.md](report.md) · Predecessor (T2I-only): [github.com/AnticPan/mini-pixel-art](https://github.com/AnticPan/mini-pixel-art)

## Quick Start

```bash
git clone https://github.com/AnticPan/mini-pixel-art-omni.git
cd mini-pixel-art-omni
pip install -r requirements.txt
```

Model weights (`model.safetensors`, 75.7 MB) are hosted on Hugging Face and downloaded automatically on first run.

### Python API

```python
from PIL import Image
from mini_pixel_art_omni import Pipeline

# Automatically downloads config.json, model.safetensors, vocab.json, and palette.bin from Hugging Face
pipe = Pipeline.from_pretrained("AnticPan/mini-pixel-art-omni", device="cpu")  # or "cuda" / "mps"

# 1. Text-to-Image -> uint8 RGBA array [B, 16, 16, 4]
sprites = pipe.generate(["red potion bottle", "golden key", "green slime"], seed=0)
Image.fromarray(sprites[0], "RGBA").save("potion.png")

# 2. Image-to-Text -> list[str] (accepts file paths, PIL Images, or uint8 RGBA arrays)
print(pipe.caption("potion.png"))
print(pipe.caption(sprites))
```

### Command Line

```bash
# Text-to-image: generate 8 seeds per caption and save an 8× upscaled sprite sheet
python -m mini_pixel_art_omni t2i "red potion bottle" "silver greatsword" --n 8 --out sheet.png

# Image-to-text: caption one or more 16×16 pixel-art PNGs
python -m mini_pixel_art_omni i2t sprite1.png sprite2.png
```

### ONNX Runtime (no PyTorch required)

Pre-exported opset-17 ONNX models for both T2I (`onnx/t2i.onnx`, 43.5 MB) and I2T (`onnx/i2t.onnx`, 51.4 MB) are hosted alongside the PyTorch weights on Hugging Face and run with pure NumPy + ONNX Runtime:

```bash
pip install onnxruntime numpy Pillow huggingface_hub
```

```python
from PIL import Image
from mini_pixel_art_omni import OnnxPipeline

pipe = OnnxPipeline.from_pretrained("AnticPan/mini-pixel-art-omni")

# Text-to-Image -> uint8 RGBA array [B, 16, 16, 4]
sprites = pipe.generate(["red potion bottle", "golden key"], seed=0)
Image.fromarray(sprites[0], "RGBA").save("potion.png")

# Image-to-Text -> list[str]
print(pipe.caption(sprites))
```

Verified against PyTorch fp32: `onnx/t2i.onnx` has `1.21e-5` forward max error and **99.94%** 16-step pixel agreement; `onnx/i2t.onnx` has `2.53e-5` logit max error and **32/32** exact caption agreement on held-out sprites.

### Browser Demo (WebGPU)

Open the **[interactive WebGPU demo](https://anticpan.github.io/mini-pixel-art-omni/)** (`docs/index.html`) to run both **Text → Image** generation and **Image → Text** captioning (with an interactive 16×16 pixel-art editor and 8 held-out test sprites) 100% locally in your browser via custom WGSL compute shaders and automatic CPU fallback. The page streams compact fp16 weights (`web/model_fp16.safetensors`, 38.0 MB; 100% exact I2T match and 0.058/255 mean RGB L1 vs. fp32) directly from Hugging Face and caches them in the browser.

### Inference Notes

- **Default T2I sampler** (stored in `config.json` on Hugging Face): 16 Euler steps, classifier-free guidance `1.5` on RGB and `1.5` on alpha, stopping the schedule at **`t_stop = 0.05`** with the final step jumping directly to the clean prediction. **Keep `t_stop = 0.05`.** The model was trained with `max(t, 0.05)` in the velocity loss, so predictions below `t = 0.05` are biased.
- **Default I2T decoder**: greedy autoregressive decoding (`temperature = 0.0`), up to 12 words, using a per-layer static visual KV cache plus incremental text KV cache.
- **Closed English vocabulary**: captions work best as short English noun phrases matching the training style, optionally starting with a view tag (`front-view`, `three-quarter-view`, `top-down`, `side-view`). Unknown words are mapped to `<unk>` and printed by the CLI.

## Architecture

![mini-pixel-art-omni architecture diagram](assets/architecture.png)

`mini-pixel-art-omni` is an 8-layer **Mixture-of-Transformers (MoT)** operating directly in pixel space (`width = 192`, `depth = 8`, `heads = 4`, `mlp_ratio = 4`, per-head QK RMSNorm). For the full design rationale, ablation tables, and experimental findings, see [report.md](report.md).

- **Lossless 2×2 pixel patching**: a `16×16×4` continuous RGBA image in `[-1, 1]` is reshaped directly into `8×8 = 64` visual tokens of dimension `16` (no VAE). At generation time, predicted pixels with `alpha < 0` become transparent and opaque pixels are snapped to the nearest colour in the dataset's 4,096-colour palette.
- **100% shared visual backbone & cross-modal attention**: both tasks share the image projection, image expert projections/FFNs, AdaLN time/task conditioning (`t` + `task_id` applied strictly to the image branch), and cross-modal attention computation.
- **Decoupled text pathways**: sharing one text pathway between bidirectional T2I conditioning and causal I2T next-token prediction caused severe gradient interference that degraded both tasks. Decoupling the T2I text encoder and I2T causal text decoder (separate word embeddings, positional embeddings, block-level text experts, and untied output head) eliminates this conflict while keeping the visual representation fully unified.
- **Joint training stabilization**: T2I uses x-prediction flow matching with velocity loss (`max(t, 0.05)`, logit-normal `t`, 10% caption dropout) and I2T uses causal cross-entropy (`lambda_ce = 0.02`) with `0.10` text-pathway dropout and task-private gradient normalization so neither task's gradient scale distorts the other.

### Parameter Breakdown

| Component | Parameters | Share | Notes |
|---|---:|---:|---|
| Shared image expert blocks | 3,553,536 | 18.8% | Shared across T2I & I2T |
| Image AdaLN & time/task conditioning | 1,927,296 | 10.2% | Modulates image branch only |
| T2I + I2T text expert blocks | 7,119,360 | 37.6% | Decoupled per task |
| Word embeddings + untied LM head | 6,317,573 | 33.4% | 10,949 tokens (`10,944` words + 5 special) |
| Input/output projections & norms | 11,728 | 0.1% | — |
| **Total stored (`model.safetensors`, fp32)** | **18,929,493** | **100%** | **75.7 MB on Hugging Face** |
| Active during T2I inference | 10,780,960 | 57.0% | Uses static text KV cache |
| Active during I2T inference | 12,651,029 | 66.8% | Uses static visual KV cache |

## Evaluation

All metrics below are measured on the same **4,096 held-out sprites** randomly split from the official training set and never used in training, running in **strict IEEE fp32** (CUDA TF32 disabled) at `step = 150,000` (`EMA = 0.999`), 16 Euler steps (`CFG = 1.5`, `t_stop = 0.05`), lossless nearest-palette snapping, and greedy I2T decoding (`temperature = 0.0`).

The released weights on Hugging Face are **seed 0**. An independent **seed 1** full four-way replication (unified model, T2I-only baseline, I2T-only baseline, and shuffled-caption negative control) is disclosed alongside it below. Full ablations and analysis are in [report.md](report.md).

### Text-to-Image (4,096 held-out captions)

| Model | Seed | Subject hit ↑ *(real 0.724)* | Feature Fréchet ↓ | Real/fake AUC ↓ *(0.5 = ideal)* | Colour-word acc ↑ *(real 0.886)* | Colours / image *(real 22.3)* | Exact train copies |
|---|---:|---:|---:|---:|---:|---:|---:|
| **mini-pixel-art-omni (released)** | **0** | **0.736** | **5.25** | **0.548** | **0.915** | **69.1** | **0** |
| T2I-only baseline | 0 | 0.738 | 5.25 | 0.542 | 0.921 | 68.6 | 0 |
| Unified replication | 1 | 0.748 | 5.33 | 0.551 | 0.910 | 70.0 | 0 |
| T2I-only baseline | 1 | 0.747 | 5.36 | 0.537 | 0.922 | 69.4 | 0 |
| Shuffled-caption control | 1 | 0.745 | 5.26 | 0.547 | 0.921 | 69.6 | 0 |

### Image-to-Text (4,096 held-out sprites, greedy decoding)

| Model | Seed | NLL ↓ | ΔNLL vs. mismatched ↑ | Subject hit ↑ | Token F1 ↑ | Visual colour F1 ↑ *(ref 0.202)* | Exact match ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **mini-pixel-art-omni (released)** | **0** | **0.838** | **4.185** | **0.694** | **0.598** | **0.201** | **0.100** |
| I2T-only baseline | 0 | 0.834 | 4.327 | 0.697 | 0.607 | 0.205 | 0.105 |
| Unified replication | 1 | 0.834 | 4.214 | 0.689 | 0.599 | 0.204 | 0.100 |
| I2T-only baseline | 1 | 0.830 | 4.355 | 0.688 | 0.608 | 0.209 | 0.105 |
| Shuffled-caption control *(leakage check)* | 1 | 2.223 | 0.0001 | 0.001 | 0.165 | 0.089 | 0.000 |

**Summary:** Across both seeds, the unified model matches the T2I-only baseline closely and tracks the I2T-only baseline within `+0.003–0.004` NLL and `-0.009` token F1, while the shuffled-caption control confirms zero label leakage (`ΔNLL = 0.00008`, `Subject hit = 0.001`). We do **not** observe cross-modal positive transfer over single-task baselines; the benefit is unifying both modalities in one shared-visual-backbone network with negligible penalty.

### Inference Speed

Measured locally with PyTorch fp32 (CPU, 4 threads, batch size 1, Apple-silicon Mac):

| Task | Settings | Latency |
|---|---|---:|
| **Text-to-Image** | 16 Euler steps, CFG 1.5, static text KV cache | **~83 ms / image** |
| **Image-to-Text** | Greedy decoding (≤12 words), static visual KV cache | **~16 ms / image** |

## Training from Scratch

The `training/` package provides a clean, minimal reproduction of the exact training recipe (~1 hour for 150k steps on a single **NVIDIA RTX PRO 6000**):

```bash
# 1. Download and prepare Angais/pixel-art-atlas-1.4m (pinned commit, deterministic splits)
python -m training.prep_data --out data

# 2. Train the unified model (150k steps, batch 384 T2I + 128 I2T, EMA 0.999)
python -m training.train --data data --out outputs/omni-s0 --mode unified --seed 0 --compile

# Optional baselines & negative control:
#   --mode t2i_only | i2t_only | shuffled_control
# For smaller GPUs, use micro-batch accumulation:
#   --micro-t2i 128 --micro-i2t 64

# 3. Export EMA weights to Hugging Face release format (model.safetensors + config.json)
python -m training.export_safetensors --ckpt outputs/omni-s0/final.pt --data data --out exported_release

# 4. (Optional) Export ONNX models (onnx/t2i.onnx, onnx/i2t.onnx) & WebGPU fp16 weights (web/model_fp16.safetensors)
python -m training.export_onnx --release exported_release
```

## Limitations

- **Near-duplicate colour noise (~69 colours/image vs. 22.3 in real sprites)**: continuous pixel-space flow matching snapped to a 4,096-colour palette splits flat areas into several nearby shades. Post-hoc RGB L1 colour merging lowers colour count at the expense of fine 1–2 pixel sprite details and edges (see [report.md](report.md)), so default inference uses lossless nearest-palette snapping.
- **Closed English vocabulary (10,944 words)**: only words and subjects present in the training captions are known.
- **Fixed 16×16 resolution and weak viewpoint control**: inputs and outputs are strictly `16×16` RGBA sprites; viewpoint accuracy on prompts with explicit view tags is low (~11% vs. ~16% for real sprites under the classifier).
- **Limited seed count**: this release ships seed 0 (which participated in architecture selection) alongside one independent replication on seed 1—consistent candidate-level evidence, not a formal multi-seed statistical non-inferiority proof.

## Repository Files

```text
mini_pixel_art_omni/        standalone modular inference package (zero training dependencies)
  __init__.py               lazy public exports (Pipeline, OnnxPipeline, PixelArtOmni, sample_t2i)
  text.py                   word-level tokenizer & T2I/I2T caption encode/decode
  codec.py                  palette encoding, nearest-colour snapping & RGBA conversion
  model.py                  PixelArtOmni MoT architecture with static KV caches
  sampler.py                flow matching Euler/Heun sampler with CFG & t_stop=0.05
  pipeline.py               PyTorch Pipeline (Hugging Face Hub & local loader, generate, caption)
  onnx_pipeline.py          zero-PyTorch OnnxPipeline (ONNX Runtime + NumPy, generate & caption)
  cli.py                    CLI entrypoint (`python -m mini_pixel_art_omni t2i|i2t`)
  __main__.py               module runner
training/                   clean, reproducible training & export pipeline
  config.py                 hyperparameter presets (unified, t2i_only, i2t_only, shuffled_control)
  prep_data.py              pinned dataset download, split generation & tokenization
  data.py                   in-memory paired & shuffled-caption dataset loader
  losses.py                 flow matching velocity loss, causal AR CE & task-private grad scaling
  train.py                  single-GPU training loop with bf16, torch.compile & EMA
  export_safetensors.py     export EMA checkpoint -> model.safetensors + config.json
  export_onnx.py            export opset-17 onnx/t2i.onnx, onnx/i2t.onnx & web/model_fp16.safetensors
docs/
  index.html                standalone WebGPU + CPU browser demo for GitHub Pages (T2I + I2T Studio)
assets/                     architecture diagram and T2I / I2T showcase sheets
report.md                   technical report (design choices, ablations, replication & analysis)
requirements.txt            minimal runtime dependencies
LICENSE                     MIT License
NOTICE                      dataset and upstream licence notice
```

*Pretrained weights (`model.safetensors`, `config.json`, `vocab.json`, `palette.bin`) are hosted on [Hugging Face](https://huggingface.co/AnticPan/mini-pixel-art-omni) and fetched automatically by `Pipeline.from_pretrained`.*

## License

Code and weights: [MIT](LICENSE).

The weights were trained from scratch and contain no part of any other model's weights. The only training data was [Angais/pixel-art-atlas-1.4m](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m), released under CC0 1.0. According to its dataset card, its sprites were generated with Krea 2 Turbo and a pixel-art LoRA, and its CC0 dedication does not override the [Krea 2 Community License](https://www.krea.ai/krea-2-licensing) or the [Krea Acceptable Use Policy](https://www.krea.ai/krea-2-use-policy). See [NOTICE](NOTICE). This project is not affiliated with or endorsed by Krea or the dataset author.
