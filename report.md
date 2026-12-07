# mini-pixel-art-omni: Technical Report

**Unifying Pixel-Space Text-to-Image Flow Matching and Image-to-Text Captioning in an 18.9M-Parameter Network**

Code: [github.com/AnticPan/mini-pixel-art-omni](https://github.com/AnticPan/mini-pixel-art-omni) · Weights (seed 0): [huggingface.co/AnticPan/mini-pixel-art-omni](https://huggingface.co/AnticPan/mini-pixel-art-omni) · Predecessor (T2I-only): [github.com/AnticPan/mini-pixel-art](https://github.com/AnticPan/mini-pixel-art)

---

## Executive Summary

`mini-pixel-art-omni` is a compact, from-scratch unified multimodal model (**18.93M** total parameters; **10.78M** active for generation, **12.65M** active for captioning) that performs both **text-to-image generation (T2I)** and **image-to-text captioning (I2T)** directly on `16×16` RGBA pixel-art sprites—with no VAE, no pretrained vision encoder, and no pretrained language model.

This report documents the full architectural rationale, controlled ablations, negative results, and engineering trade-offs behind the released checkpoint:

1. **Shared text pathways fail catastrophically when unifying bidirectional T2I and causal I2T from scratch.** Our initial 11.2M Mixture-of-Transformers (MoT) with tied word embeddings and shared text blocks suffered a `-31.5 pp` drop in T2I subject accuracy (`0.558 → 0.243`) and a `+6.90` jump in Feature Fréchet distance (`7.67 → 14.57`). Diagnostics traced this to massive AdamW second-moment inflation (`22.3×` on the vocabulary table, `10.5×` on shared text blocks) driven by high-magnitude I2T gradients.
2. **Architectural text-pathway decoupling beats optimizer-level remedies.** Lowering the I2T loss weight ($\lambda_{\mathrm{CE}} = 0.02$) and untying the output language-modeling head recovered most of the T2I collapse, but left an unresolved T2I–I2T Pareto trade-off. Controlled tests of task-private gradient scaling, dual-task AdamW (with both shared and split second moments), and one-way stop-gradients failed to close both gaps simultaneously. Decoupling the bidirectional T2I text encoder from the causal I2T text decoder—while keeping **100% of the 8-layer visual backbone and cross-modal attention shared**—eliminated the conflict at zero extra per-task inference cost.
3. **Late-stage I2T overfitting is solved by `0.10` I2T text-pathway dropout, not by freezing the decoder.** Without regularization, I2T validation NLL peaked around 90k–95k steps while T2I continued improving through 150k steps. Freezing the I2T decoder at 95k while continuing T2I caused I2T to collapse (`+0.087` held-out NLL, `-5.7 pp` subject hit) due to representation drift in the shared visual backbone. Adding `0.10` dropout strictly to the I2T text pathway stabilized captioning monotonically through 150k steps, improving held-out unified NLL by `-0.061` (`0.899 → 0.838`) and shrinking the unified-vs-specialist NLL gap by ~78% on a single fixed checkpoint.
4. **Honest final result across two seeds (seed 0 released + independent seed 1 four-way replication).** On 4,096 unseen held-out sprites in strict IEEE fp32, `mini-pixel-art-omni` matches standalone T2I-only baselines on subject accuracy (`-0.002` on seed 0, `+0.001` on seed 1) and Feature Fréchet (`+0.004` / `-0.030`), and tracks standalone I2T-only baselines within `+0.003–0.004` NLL and `-0.009` token F1. A matched shuffled-caption control confirms zero label leakage (`ΔNLL = 0.00008`, subject hit `0.001`) while matching unified T2I quality—showing **near-zero-penalty unification rather than cross-modal positive transfer**.

---

## 1. Problem Statement & Architectural Design Choices

### 1.1 Dataset & Domain Constraints

All experiments use [`Angais/pixel-art-atlas-1.4m`](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m) (`1,409,404` RGBA sprites at `16×16` resolution, pinned to commit `bf78f8c8cbafa6d07718111a94d41e2dd79ddaa7`). Following the split convention of our T2I-only predecessor [`mini-pixel-art`](https://huggingface.co/AnticPan/mini-pixel-art), we partition the dataset deterministically into three disjoint sets:

- **Training split**: `1,401,212` sprites (used to build the closed vocabulary and train all models).
- **Official validation split**: `4,096` sprites from the dataset's official validation partition, used exclusively for development, hyperparameter sweeps, and architecture selection. (Because this split omits viewpoint tags and has slightly shorter captions than the training distribution, it is not used as our primary test benchmark.)
- **Held-out split**: `4,096` sprites randomly sampled once from the official training split using fixed seed `20261116` and never seen during training.

Four empirical properties of `16×16` pixel art dictate the model architecture:

1. **No usable pretrained vision backbone.** Pretrained natural-image encoders are blind to `16×16` sprite structure—for example, CLIP ViT-B/32 assigns nearly indistinguishable scores to real and generated sprites (`25.68` vs. `25.74`). Visual representations must be learned from scratch.
2. **Dense irregular palette.** Each pixel takes index `0` (transparent) or one of `4,096` opaque RGB colours whose median nearest-neighbour RGB distance is only `7.3` (on a `0–255` scale). Real held-out sprites average `22.31` opaque colours and `39.05%` transparent pixels.
3. **Strong information asymmetry (`1`-to-many generation, noisy captioning).** A `16×16` sprite carries roughly `403–675` bits of visual information, whereas its caption averages `6.8` words (max `12` words, `10,944`-word English vocabulary across `6,194` distinct subjects)—only `~46` bits. Over 90% of visual detail is unspecified by text. Furthermore, the captions originated as generation prompts rather than human post-hoc descriptions, so some attributes (especially explicit viewpoint tags like `top-down` or `side-view`) are barely distinguishable at `16×16`: a dedicated evaluation CNN trained on real sprites achieves `72.41%` top-1 accuracy across the `6,194` subjects, but only `15.54%` accuracy on the four viewpoint classes (below the `25%` uniform baseline).
4. **Every pixel is semantic—making a VAE counterproductive.** Unlike `1024×1024` photographs filled with high-frequency sensor noise, a `16×16` sprite has only 256 pixels where a single 1-pixel highlight or outline is simultaneously low-level geometry and high-level semantics. Eliminating the VAE avoids reconstruction blur and keeps generation and understanding in the exact same pixel-patch space.

### 1.2 Why a Single-Stage Pixel-Space `2×2` Mixture-of-Transformers (MoT)

During initial design exploration, we considered two-stage architectures—such as an autoregressive language model outputting learnable latent queries or coarse `8×8` Haar-wavelet drafts to condition a separate pixel-space DiT, optionally with recurrent latent refinement loops. For `16×16` sprites, however, two-stage pipelines introduce cascading error, separate noise schedules, and redundant capacity without solving any sequence-length bottleneck.

Instead, we adopted a **single-stage, VAE-free Mixture-of-Transformers (`PixelArtOmni`)** operating directly on lossless `2×2` pixel patches:

![mini-pixel-art-omni architecture diagram](assets/architecture.png)

- **Lossless `2×2` RGBA patching (`64` visual tokens).** Each palette-indexed sprite is converted into continuous RGBA values in $[-1, 1]^{4 \times 16 \times 16}$ (transparent pixels have RGB set to `0` and `alpha = -1`; opaque pixels have `alpha = +1`), then reshaped without loss into `8×8 = 64` visual tokens of dimension `2×2×4 = 16`. A single linear projection `Linear(16 → 192)` plus fixed 2D sinusoidal positional embeddings feeds directly into the transformer (`0` round-trip pixel error verified across `58,192` sprites).
  - *Why `2×2` over `1×1` or `4×4`?* A `1×1` patch creates `256` visual tokens (`269` tokens in I2T), inflating I2T attention cost by over an order of magnitude; a `4×4` patch packs `64` dimensions into just `16` coarse blocks that cut across 1-pixel outlines. `2×2` patching (`64` tokens) balances spatial locality and fast bidirectional/autoregressive sequence lengths.
- **Backbone dimensions.** `depth = 8`, `width = 192`, `heads = 4` (`head_dim = 48`), `mlp_ratio = 4` (`768` GELU FFN hidden width), and per-head **QK RMSNorm** (`RMSNorm(48)`) on both text and image branches to stabilize joint attention.
- **Image-only AdaLN conditioning.** Timestep and task identity are combined as:
  $$c_I = \operatorname{TimeMLP}(t) + \operatorname{TaskEmb}(\text{task\_id}) \in \mathbb{R}^{192}$$
  with $\text{task\_id} = 0, t \in (0, 1]$ for T2I and $\text{task\_id} = 1, t = 0$ for I2T. This vector modulates **only** the image branch in each block via six AdaLN parameters $(\text{shift}_1, \text{scale}_1, \text{gate}_1, \text{shift}_2, \text{scale}_2, \text{gate}_2)$ and never enters the text branch. To ensure non-zero gradients into `TimeMLP` at step 0 while maintaining stable residual streams, AdaLN linear weights are initialized with $\mathcal{N}(0, 10^{-3})$ and residual gate biases with `0.1` (LayerScale style); the output pixel AdaLN is zero-initialized and `pix_out` uses $\mathcal{N}(0, 0.02)$.
- **Asymmetric block attention masks & per-layer static KV caches.** Within every MoT block, text and image tokens use separate pre-norms, QKV projections, QK-Norms, output projections, and FFNs, and interact exclusively through shared scaled dot-product attention with task-specific visibility masks:
  - **T2I** over sequence $[\text{Text}(12),\, \text{Image}(64)]$:
    $$M_{\mathrm{T2I}} = \begin{bmatrix} \mathbf{1}_{12\times 12} & \mathbf{0}_{12\times 64} \\ \mathbf{1}_{64\times 12} & \mathbf{1}_{64\times 64} \end{bmatrix}$$
    Text tokens attend bidirectionally to each other (so modifiers like `"red"` see `"potion bottle"`) and **never** see image tokens or timestep $t$. At inference, the 8-layer post-QK-Norm text KV cache $\mathcal{C}_T = \{(K_T^{(j)}, V_T^{(j)})\}_{j=1}^8$ is computed **once** for the prompt and once for the `<null>` unconditional prompt, then reused across all 16 denoising steps.
  - **I2T** over sequence $[\text{Image}(64),\, \text{Text}(L)]$, $L \le 13$:
    $$M_{\mathrm{I2T}} = \begin{bmatrix} \mathbf{1}_{64\times 64} & \mathbf{0}_{64\times L} \\ \mathbf{1}_{L\times 64} & \operatorname{tril}(\mathbf{1}_{L\times L}) \end{bmatrix}$$
    Clean image tokens ($t = 0$) attend bidirectionally to each other and **never** see caption tokens (preventing label leakage by construction). Text tokens attend to all 64 visual tokens and causally to earlier text tokens. At inference, the 8-layer visual KV cache $\mathcal{C}_I = \{(K_I^{(j)}, V_I^{(j)})\}_{j=1}^8$ is prefilled **once** and reused throughout incremental greedy caption decoding.
  - Teacher-forcing inputs and targets use length `13` (`[<bos>, w_1, ..., w_k]` predicting `[w_1, ..., w_k, <eos>]`, right-padded with `<pad>` and `IGNORE_INDEX = -100`) so maximum-length 12-word captions never truncate their final token or `<eos>`.
  - Automated fp32 equivalence tests verify that cached forward passes match full masked forward passes within $\le 10^{-5}$ max absolute error, and that perturbing $z_t$ or $t$ leaves $\mathcal{C}_T$ bitwise unchanged while perturbing caption tokens leaves $\mathcal{C}_I$ bitwise unchanged.

### 1.3 Training Objectives & 4-Way Controlled Protocol

- **T2I objective (x-prediction Flow Matching with velocity loss).** Given a clean sprite $x_0$, Gaussian noise $\varepsilon \sim \mathcal{N}(0, I)$, and logit-normal timestep $t = \sigma(\mathcal{N}(0, 1))$, we form $z_t = (1-t)x_0 + t\varepsilon$. The network directly predicts clean pixels $\hat{x}_0$ and minimizes the clamped velocity-equivalent loss with `10%` caption dropout (replaced by `[<null>, <pad>, ..., <pad>]`):
  $$\mathcal{L}_{\mathrm{T2I}} = \frac{1}{1024} \sum_{p} \frac{(\hat{x}_{0,p} - x_{0,p})^2}{\max(t, 0.05)^2}$$
  Because the denominator clamps at `0.05`, inference uses 16 Euler steps with CFG `1.5` on both RGB and alpha stopping at **`t_stop = 0.05`**, where the final step jumps directly to $\hat{x}_0$.
- **I2T objective (causal cross-entropy).** Clean sprites ($t = 0, \text{task\_id} = 1$) never enter any $1/t$ scaling; causal next-token cross-entropy is summed over all valid target tokens (including `<eos>`) and divided by the exact total valid token count in the full batch:
  $$\mathcal{L}_{\mathrm{I2T}} = \frac{1}{N_{\text{valid}}} \sum_{i \in \text{valid}} -\log p(w_i \mid x_0, w_{<i})$$
- **Fixed `3 : 1` joint task ratio.** Every unified optimizer step combines gradients from `384` T2I sprites and `128` I2T sprites (`512` total). Over `150,000` steps, this equals `57.6M` T2I views (`41.1` epochs) and `19.2M` I2T views (`13.7` epochs).
- **4-way controlled experimental design.** To evaluate unification honestly—separating genuine visual cross-modal transfer from optimizer-step confounds or generic vocabulary regularization—we compare four configurations under matched per-task sample exposure, batch size, and update count:
  1. **T2I-only baseline**: `batch_t2i = 384`, identical step count and schedule.
  2. **I2T-only baseline**: `batch_i2t = 128`, identical step count and schedule.
  3. **Unified model**: `batch_t2i = 384` + `batch_i2t = 128` per step.
  4. **Shuffled-caption negative control**: identical unified architecture, hyperparameters, and T2I stream, except image–caption pairs in each I2T batch are randomly deranged (no fixed points). If the model leaks caption information into the visual branch, I2T beats chance; if unified T2I beats the T2I-only baseline only because I2T acts as a regularizer, the shuffled control will match unified T2I.
- **Evaluation suite (strict IEEE fp32).** All metrics are computed in strict fp32 with CUDA matmul and cuDNN TF32 explicitly disabled (`allow_tf32 = False`, `float32_matmul_precision = "highest"`):
  - *T2I*: Subject top-1 accuracy (`subj_acc`) and Feature Fréchet Distance (`FD`) from a frozen 40k-step evaluation CNN trained on real sprites (which scores `0.7241` top-1 on real held-out sprites); Real/Fake AUC from a fresh independent discriminator CNN trained on 20k real vs. 20k generated sprites per model (`0.50` = indistinguishable); HSV rule-based colour-word accuracy (`0.8861` on real captions); opaque colour count (`22.31` real); nearest-neighbour training-set copy check (`exact_copies`).
  - *I2T*: Token-weighted NLL; $\Delta\mathrm{NLL} = \mathrm{NLL}_{\text{mismatched}} - \mathrm{NLL}_{\text{real}}$ using a fixed global derangement of held-out images (measuring visual grounding beyond the language prior); greedy-decoded subject-word subset hit rate (`subj_hit`), token F1, exact string match, and pixel-grounded visual colour-word F1 (`0.2019` on ground-truth captions).

---

## 2. Initial Joint Training & The Shared-Text Conflict

### 2.1 First Joint Run: Severe T2I Collapse Under Step-0 Gradient Calibration

Our first prototype (`11.16M` parameters) followed standard MoT practice: separate image and text experts inside each block, a **single shared text pathway** across both tasks, and a **tied** `10,949 × 192` word embedding / LM output head. Rather than guessing the cross-entropy weight $\lambda_{\mathrm{CE}}$, we calibrated it across 8 step-0 batches so that $\lambda_{\mathrm{CE}}\|\nabla_{\text{shared}}\mathcal{L}_{\mathrm{I2T}}\| = 0.25\|\nabla_{\text{shared}}\mathcal{L}_{\mathrm{T2I}}\|$, giving $\lambda_{\mathrm{CE}} = 0.4182$.

We ran an initial screening comparison matched by total per-task sample exposure (`10.24M` T2I views, `3.41M` I2T views): a `19,998 × 512` T2I-only baseline, a `6,666 × 512` I2T-only baseline, and `26,664 × (384 + 128)` unified and shuffled-caption models (`seed = 0`, `EMA = 0.999`).

The unified model suffered severe T2I degradation on the 4,096 held-out split (`CFG = 1.5`, 16 Euler steps):

- **T2I subject accuracy** collapsed from **`0.5576`** (T2I-only) to **`0.2427`** (unified, `-0.3149`) and **`0.2046`** (shuffled-caption control).
- **Feature Fréchet** jumped from **`7.67`** to **`14.57`** (`+6.90`), and **Real/Fake AUC** worsened from **`0.5890`** to **`0.7827`** (`+0.1938`).
- Visual inspection showed sharp local pixels, but badly broken global silhouettes and semantics (e.g., a ship's wheel degenerated into spiky noise; pickup trucks flattened into shapeless blobs).
- On I2T, the unified model initially beat the `6,666`-step I2T-only baseline (`NLL 0.9617` vs. `1.0449`, `subj_hit 0.6130` vs. `0.5283`), but that comparison was confounded by `4×` more AdamW updates (`26,664 × 128` vs. `6,666 × 512`).

Crucially, two diagnostic clues pointed directly to the **shared text pathway** rather than the visual backbone:

1. In the shuffled-caption control, scaled I2T image-block gradients (`~0.033`) were *smaller* than T2I image-block gradients (`~0.050`), yet T2I still collapsed (`subj_acc 0.2046`, `FD 11.59`).
2. Across shared parameters, T2I and I2T gradients were nearly **orthogonal** (cosine similarity stayed near zero, spanning `[-0.064, +0.136]` across follow-up sweeps) rather than directly opposing. Instead, by mid-training the scaled I2T text gradient grew to **~10×** the T2I text gradient, inflating AdamW's second-moment accumulator $v_t$ and crushing T2I's effective step size.

### 2.2 Calibrating $\lambda_{\mathrm{CE}}$ and Untying the LM Head

To isolate the mechanism cleanly, we first introduced **step-matched single-task baselines** (`26,664 × 384` T2I-only and `26,664 × 128` I2T-only, matching exact batch size, update count, and schedule). Aligning update steps immediately explained ~65% of the apparent early I2T gain (`held-out NLL 1.0449 → 1.0111`, `subj_hit 0.5283 → 0.5828`).

Next, we ran a controlled `2 × 2` calibration sweep (`seed = 0`, `26,664` steps) across $\lambda_{\mathrm{CE}} \in \{0.05, 0.02\}$ and **tied vs. untied `lm_head`** (initializing the untied `lm_head.weight` as an exact copy of `text_emb.weight` with zero bias so all 223 shared tensors and step-0 logits matched bitwise). Measuring the final checkpoint AdamW second-moment RMS $\sqrt{\overline{v}}$ relative to the step-matched T2I-only baseline directly exposed the interference:

| Model (`26,664` steps, `seed = 0`) | Tied head | $\lambda_{\mathrm{CE}}$ | $\sqrt{\overline{v}}$ ratio vs. T2I-only (`vocab / pos / txt blk / img blk`) | Held-out T2I `subj_acc` ↑ | Held-out T2I `FD` ↓ | Held-out T2I `AUC` ↓ | Held-out I2T `NLL` ↓ | Held-out I2T `subj_hit` ↑ |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| T2I-only baseline (step-matched) | Yes | 0 | `1.00× / 1.00× / 1.00× / 1.00×` | **0.5735** | **7.517** | **0.5920** | — | — |
| I2T-only baseline (step-matched, tied) | Yes | 1.0 | — | — | — | — | 1.0111 | 0.5828 |
| I2T-only baseline (step-matched, untied) | No | 1.0 | — | — | — | — | 1.0008 | 0.5808 |
| Initial unified (step-0 calibration) | Yes | 0.4182 | **`22.29× / 8.40× / 10.47× / 4.53×`** | 0.2427 | 14.573 | 0.7827 | **0.9617** | **0.6130** |
| Unified (tied, $\lambda = 0.05$) | Yes | 0.05 | `2.96× / 1.73× / 1.90× / 1.33×` | 0.4785 | 8.607 | 0.6140 | 0.9849 | 0.5942 |
| Unified (untied, $\lambda = 0.05$) | No | 0.05 | `1.38× / 1.38× / 1.78× / 1.30×` | 0.4961 | 8.544 | 0.6137 | 0.9887 | 0.6030 |
| Unified (tied, $\lambda = 0.02$) | Yes | 0.02 | `1.61× / 1.27× / 1.39× / 1.12×` | 0.5500 | 7.584 | 0.5941 | 1.0321 | 0.5728 |
| Unified (untied, $\lambda = 0.02$) | No | 0.02 | **`1.17× / 1.16× / 1.31× / 1.11×`** | 0.5593 | 7.826 | 0.5984 | 1.0354 | 0.5896 |
| Shuffled-caption control (untied, $\lambda = 0.02$) | No | 0.02 | `1.17× / 1.15× / 1.24× / 1.05×` | 0.5479 | 7.676 | 0.6031 | 2.2724 | 0.0010 |

Three concrete insights emerged from this sweep:

1. **Lowering $\lambda_{\mathrm{CE}}$ and untying `lm_head` recovered 95.7% of the T2I collapse.** Held-out T2I subject accuracy climbed monotonically from `0.2427` → `0.4785` → `0.4961` → `0.5500` → `0.5593` (closing nearly all of the gap to `0.5735`), while AdamW $\sqrt{\overline{v}}$ inflation dropped from `22.29×` to `1.17×` on embeddings and `10.47×` to `1.31×` on text blocks.
2. **Untying `lm_head` cut vocabulary pollution directly.** Under tied embeddings, the input-lookup gradient accounted for only `~39–41%` of the vocabulary gradient norm; the full `10,949`-way softmax pushed gradients into every vocabulary row on every I2T step. Untying consistently improved T2I at high noise levels (`t = 0.5–0.9`, where text semantics dominate) and raised I2T subject hit and token F1 at both $\lambda$ values, even though untying on standalone I2T alone did not improve `subj_hit` (`0.5808` vs. `0.5828`).
3. **A stubborn Pareto bottleneck remained inside shared text blocks.** Even after untying at $\lambda_{\mathrm{CE}} = 0.02$, the shared text blocks (layers 0–6) still carried the highest $\sqrt{\overline{v}}$ inflation (`1.31×`) and a `1.24–1.59×` preconditioned I2T/T2I gradient ratio. Worse, using a single global scalar $\lambda_{\mathrm{CE}}$ trapped the model on a Pareto frontier: at $\lambda_{\mathrm{CE}} = 0.05$, I2T was strong (`0.9887` NLL) but T2I trailed by `-7.74 pp`; at $\lambda_{\mathrm{CE}} = 0.02$, T2I nearly caught up (`-1.42 pp`) but I2T NLL slipped (`1.0354` vs. `1.0008`). Detailed inspection of optimizer states showed that this I2T slowdown came mainly from **shared-layer representation competition** (`3.26×` / `5.88×` effective $\sqrt{\bar{v}}/\lambda$ suppression in shared text and image blocks) plus a secondary AdamW $\epsilon / \lambda$ damping effect on rare tail vocabulary rows (effective update RMS damped to `73.4%` on `4,944` rare words and `69.9%` on `lm_head.bias`).

---

## 3. Optimizer Remedies vs. Architectural Decoupling

Could smarter optimization break the shared-text Pareto frontier without adding parameters, or was architectural decoupling necessary?

To answer this cleanly, we ran a controlled 10-configuration comparison at `26,664` steps using our full `150,000`-step cosine schedule (`warmup = 2,500`, `lr = 1e-3`, `tie_lm_head = false`, `seed = 0`), evaluated strictly on the **4,096 official validation split** in IEEE fp32.

First, we checked two potential confounds on standalone I2T:
- **Gradient clipping confound**: Standalone I2T at $\lambda = 1.0$ had triggered `clip_grad_norm_(1.0)` on `74.1%` of steps (median clip factor `0.977`), whereas joint runs never clipped after step 5,000. Disabling gradient clipping (`grad_clip = 0.0`) improved standalone I2T validation NLL mildly from `0.7639` to `0.7607` (`-0.0032`). All subsequent runs disabled global gradient clipping cleanly.
- **Private $\epsilon / \lambda$ damping counterfactual**: Running standalone I2T with private `eps = 5e-7` (mirroring `1e-8 / 0.02`) cost `+0.0045` NLL (`0.7607 → 0.7652`), confirming that $\epsilon / \lambda$ damping is real but accounts for only a small fraction of the `+0.0415` NLL deficit of shared-text joint training (`0.8022` vs. `0.7607`).

We then tested six multi-task remedies head-to-head:

| Variant (`26,664` steps, official validation split, `seed = 0`) | Total Params | T2I `subj_acc` ↑ | T2I `FD` ↓ | I2T `NLL` ↓ | I2T `subj_hit` ↑ | I2T `token_f1` ↑ | I2T `vis_col F1` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| T2I-only baseline (`clip = 0`) | 13.27M | 0.6206 | 6.781 | — | — | — | — |
| I2T-only baseline (`clip = 0`) | 13.27M | — | — | **0.7607** | 0.6406 | **0.6300** | **0.2635** |
| Shared-text joint reference ($\lambda = 0.02$, `clip = 0`) | 13.27M | 0.6008 | 7.038 | 0.8022 | 0.6389 | 0.6140 | 0.2612 |
| Task-private gradient scaling (private `1.0`, shared `0.02`) | 13.27M | 0.5964 | 7.089 | 0.7950 | 0.6389 | 0.6144 | 0.2567 |
| Dual-task AdamW (shared $v$, norm-capped `0.50 / 0.35`) | 13.27M | 0.6001 | 7.004 | 0.8504 | 0.6323 | 0.5976 | 0.2578 |
| Dual-task AdamW (split $v_{\mathrm{T2I}} / v_{\mathrm{I2T}}$, capped `0.50 / 0.35`) | 13.27M | 0.6208 | 6.950 | 0.8674 | 0.6030 | 0.5826 | 0.2597 |
| One-way stop-gradient (block I2T → shared text) | 13.27M | 0.6111 | 6.990 | 1.1063 | 0.5752 | 0.5650 | 0.2638 |
| **Full text-pathway decoupling + task-private scaling** | **18.93M** | **0.6255** | **6.699** | **0.7763** | **0.6501** | **0.6196** | **0.2631** |

### Why Optimizer Remedies Fell Short

1. **Task-private gradient scaling** kept all I2T-private parameters (`lm_head`, output norm, final-layer text slices) at scale `1.0` while scaling strictly shared coordinates by `0.02`. It recovered `-0.0072` NLL (`0.8022 → 0.7950`) by eliminating $\epsilon / \lambda$ damping, yet left `+0.0343` NLL and `-2.42 pp` T2I subject accuracy unresolved.
2. **One-way stop-gradient** partially rescued T2I (`0.6111`), but because shared text weights drifted continuously under T2I without I2T feedback, I2T collapsed (`NLL 1.1063`, `subj_hit 0.5752`).
3. **Dual-task AdamW with norm capping** revealed a subtle failure mode that we dissected via fixed-checkpoint counterfactual gradient replay (reconstructing optimizer states over `32` warmup batches and measuring descent inner products $\langle g, u_{\text{eff}} \rangle$ over `16` shared batches at identical parameter checkpoints):
   - *Refuting our first guess*: Sparse vocabulary rows with zero T2I gradient did **not** explode under shared $v$—their effective update magnitude was actually `0.80×–0.84×` that of task-private scaling.
   - *The actual failure mode*: Because the uncapped I2T/T2I update norm ratio on shared text blocks was `~59.3×`, the `0.50` group-level norm cap saturated on every single logged window. Under shared $v$, that saturation forced the effective text-block I2T scaling down to **`0.0071–0.0099`** (below `0.02`), cutting the I2T descent inner product $\langle g_{\mathrm{I2T}}, u_{\text{eff}}\rangle$ on text blocks by **`-50.7%` to `-65.1%`** (`58.05 → 24.29` at the main reference checkpoint).
   - Under **split $v_{\mathrm{T2I}} / v_{\mathrm{I2T}}$**, decoupling the second moments boosted the T2I descent inner product on text blocks by **`+24.4%` to `+41.8%`** (`1.283 → 1.597`)—fully restoring T2I subject accuracy to `0.6208`—but the same `0.50` cap still suppressed I2T descent inner products by **`-21.1%` to `-35.7%`**, dragging I2T NLL to `0.8674`.
   - *(Caveat: local counterfactual replays diagnose why our capped dual-task schedule underperformed without ruling out every possible uncapped multi-task optimizer.)*
4. **Full text-pathway decoupling won decisively.** Giving T2I and I2T separate word embeddings, positional embeddings, and 8-layer text experts—while keeping **all 8 layers of the image expert, `pix_in`, `time_mlp`, and cross-modal attention 100% shared**—eliminated text-pathway interference completely. At `26,664` steps it slightly exceeded the T2I-only baseline (`0.6255` vs. `0.6206`, `FD 6.699` vs. `6.781`) and beat every other joint variant on I2T (`NLL 0.7763`, `subj_hit 0.6501`) with **identical active per-task FLOPs**.

### Scaling Full Text Decoupling to 150k Steps (Before Dropout)

Training full text-pathway decoupling through the complete `150,000`-step schedule (`seed = 0`, `57.6M` T2I / `19.2M` I2T views) produced a dramatic leap in T2I quality on the 4,096 held-out split (`CFG = 1.5`):

- **Unified (150k, no dropout)**: T2I `subj_acc 0.7432`, `FD 5.307`, `AUC 0.5417`
- **T2I-only baseline (150k)**: T2I `subj_acc 0.7375`, `FD 5.250`, `AUC 0.5421`
- **Shuffled-caption control (150k)**: T2I `subj_acc 0.7427`, `FD 5.159`, `AUC 0.5380`

However, the 150k trajectory exposed **two unresolved engineering issues** that motivated the next round of targeted ablations:
1. **Late-stage I2T overfitting**: Validation NLL bottomed out around **90k steps** (`0.6577` for I2T-only, `0.6828` for unified) and climbed back up through 150k (`0.6933` for both; on the held-out split, I2T-only degraded from `0.8803` at 100k to `0.9260` at 150k, while unified went from `0.8867` to `0.9033`).
2. **Stubborn colour fragmentation**: Even after 41 epochs, sprites still averaged `~69` opaque colours vs. `22.3` in real sprites (horizontal adjacent same-colour rate `~0.135` vs. `0.344` in real sprites).

---

## 4. Dissecting Decoupling, Fixing I2T Overfitting, and Colour Post-Processing

### 4.1 Fine-Grained Text-Decoupling Ablations (`26,664` steps)

Full text decoupling added `+5.66M` total parameters (`13.27M → 18.93M`, `+42.7%` stored weights, `0%` extra active per-task FLOPs). Was every decoupled component necessary, or could a smaller partial decoupling—or simply wider shared text FFNs—achieve the same result?

We ran a controlled dissection at `26,664` steps (same 150k cosine schedule, `clip = 0`, task-private gradient scaling, `seed = 0`) evaluated in strict fp32 on the **4,096 official validation split**:

| Architecture Variant (`26,664` steps) | Total Params | Active T2I / I2T | T2I `subj_acc` ↑ | T2I `FD` ↓ | I2T `NLL` ↓ | I2T `subj_hit` ↑ | I2T `token_f1` ↑ | I2T `vis_col F1` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *T2I-only / I2T-only baselines* | *13.27M* | *10.78M / 12.65M* | *0.6206* | *6.781* | *0.7607* | *0.6406* | *0.6300* | *0.2635* |
| Shared text baseline | 13,265,109 | 10.78M / 12.65M | 0.5964 | 7.089 | 0.7950 | 0.6389 | 0.6144 | 0.2567 |
| Embedding-only decoupling (`emb + pos`) | 15,369,813 | 10.78M / 12.65M | 0.6152 | 6.815 | 0.7852 | 0.6443 | 0.6170 | 0.2615 |
| Block-only decoupling (all 8 text blocks) | 16,824,789 | 10.78M / 12.65M | 0.6165 | 6.797 | 0.7805 | 0.6477 | 0.6225 | 0.2558 |
| Top-4 text blocks decoupled (layers 4–7) | 15,044,949 | 10.78M / 12.65M | 0.6174 | 6.873 | 0.8002 | 0.6362 | 0.6132 | 0.2582 |
| I2T LoRA adapters (`r = 32, α = 32`) on shared text | 14,057,685 | 10.78M / 13.44M | 0.5996 | 7.008 | 0.7956 | 0.6382 | 0.6188 | 0.2577 |
| Wide `10×` shared text FFN (`mlp_ratio = 10`) | 16,813,269 | **13.89M / 16.20M** | 0.6201 | 6.790 | **0.7644** | **0.6609** | **0.6305** | 0.2576 |
| **Full text decoupling (`emb + all 8 blocks`)** | **18,929,493** | **10.78M / 12.65M** | **0.6255** | **6.699** | 0.7763 | 0.6501 | 0.6196 | **0.2631** |

Four findings stand out from this table:

1. **Both embedding decoupling and block decoupling contribute meaningfully.** In the `2 × 2` factorial subset (`Shared`, `Embedding-only`, `Block-only`, `Full`), embedding decoupling and block decoupling deliver nearly equal positive main effects on T2I (`+1.39 pp` and `+1.51 pp` subject accuracy; `-0.186` and `-0.204` FD) and complementary gains on I2T (`-0.0070` and `-0.0117` NLL), with sub-additive interaction when combined. Neither half alone matched full decoupling.
2. **Partial top-half decoupling and LoRA adapters failed.** Decoupling only the top 4 text blocks (`layers 4–7`) actually *worsened* I2T NLL relative to the shared baseline (`0.8002` vs. `0.7950`) and produced a sharp residual-ratio discontinuity at the layer 3→4 transition (`0.096 → 0.247` in T2I, `0.414 → 0.509` in I2T). Adding rank-32 LoRA adapters to the I2T text path left both tasks stuck near the shared baseline (`T2I 0.5996`, `I2T NLL 0.7956`) while slowing batched GPU I2T inference by `+29.3%`. Interestingly, inspecting the trained EMA LoRA weights showed the largest relative updates concentrated in the **bottom layers (layers 0–1)** (`qkv` relative norm `0.726 / 0.672` vs. `0.124–0.192` in upper-layer FFNs)—an exploratory hint that bidirectional-vs-causal divergence happens early in the stack.
3. **An honest surprise: the strength of Wide `10×` Shared Text FFN.** Included as a total-parameter-matched capacity control (`16.81M`) for block-only decoupling (`16.82M`), widening the shared text FFN from `4×` to `10×` beat block-only decoupling on every single metric and even outperformed full text decoupling on I2T NLL (`0.7644` vs. `0.7763`), subject hit (`0.6609` vs. `0.6501`), and token F1 (`0.6305` vs. `0.6196`), with only `+0.9%` higher combined T2I + I2T GPU latency (`216.4` vs. `214.4 ms` at batch 256).
4. **Why we still selected full text decoupling for the release.** First, full decoupling still achieved the strongest T2I (`0.6255` vs. `0.6201`, `FD 6.699` vs. `6.790`) and stronger I2T visual colour F1 (`0.2631` vs. `0.2576`) while keeping active per-task parameters (`10.78M / 12.65M`) and text linear MACs at `1×` (whereas `10×` FFN doubles text linear MACs and raises active parameters to `13.89M / 16.20M`, directly increasing CPU latency). Second, evaluating wide shared FFNs fairly requires matched-width `10×` T2I-only and I2T-only baselines, which were outside the scope of this release. Third, full decoupling guarantees zero text-pathway gradient interference by construction. Wide shared text FFNs (or sparse text MoE) remain a compelling direction for future investigation.

### 4.2 Diagnosing Late-Stage I2T Overfitting & The `0.10` Dropout Fix

Next, we solved the convergence-horizon mismatch between T2I (still improving strongly from 95k to 150k steps) and I2T (overfitting after ~90k–95k steps). Crucially, a genuine unified model must serve both tasks from **one single fixed checkpoint**, not stitch together a 95k I2T checkpoint and a 150k T2I checkpoint.

#### Dense Early-Stopping Grid & Why Freezing the I2T Decoder Fails

Evaluating every 5k steps between 80k and 100k on the official validation split confirmed genuine interior minima without dropout: standalone I2T peaked at **90k steps** (`val NLL 0.6581`, `held-out NLL 0.8687`), while the unified model peaked at **95k steps** (`val NLL 0.6777`, `held-out NLL 0.8863`).

An intuitive workaround was to **freeze all `7,778,117` I2T-private parameters at step 95,000** (verified bit-exact zero drift across online, EMA, and shadow EMA weights) and continue training only T2I on the shared visual backbone to `150,000`. That experiment failed decisively:

- Within just `5,000` steps of freezing (`95k → 100k`), validation I2T NLL jumped `+0.0199` (`0.6777 → 0.6976`).
- By `150,000` steps, **I2T collapsed**: held-out NLL surged by **`+0.0874`** (`0.8863 → 0.9737`), subject hit plunged **`-5.69 pp`** (`0.6531 → 0.5962`), and token F1 dropped **`-4.76 pp`** (`0.5760 → 0.5284`). Visual inspection showed obvious drift-induced hallucinations (*wind gust* → *happy beluga whale*, *goblet* → *tall idol statuette*, *apothecary jar* → *old jar of teeth*).
- A `2 × 2` parameter-snapshot swap confirmed that **100%** of the collapse came from feature drift in the shared 8-layer image backbone (`EMA L2 drift = 46.31`, `max_abs = 0.205`). Because the frozen I2T decoder reads static visual KV tensors produced by the shared backbone, continuing T2I shifts the visual coordinate system out from under it.

#### The Fix: `0.10` Dropout Strictly on the I2T Text Pathway

Rather than stopping I2T updates early, we kept joint training active through 150k steps and added **`i2t_text_dropout = 0.10`** exclusively to the I2T text pathway across **17 sites** (once after I2T token + positional embedding addition, and twice per block after attention projection `proj_t` and FFN output `fc2_t` across all 8 layers), leaving the shared image backbone and T2I path completely dropout-free.

The effect was immediate and dramatic. On the official validation split, the unified model's I2T NLL improved **monotonically across every 5k checkpoint from 80k through 150k** (`0.6741 → 0.6661 → 0.6561 → 0.6433 → 0.6372`), and standalone I2T improved through 150k as well (`0.6474 → 0.6290`).

On the **4,096 held-out split** (`seed = 0`, strict IEEE fp32, `EMA = 0.999`), comparing 150k runs without and with `0.10` I2T text dropout:

| Model & Checkpoint (`seed = 0`, held-out split) | T2I `subj_acc` ↑ | T2I `FD` ↓ | T2I `AUC` ↓ | I2T `NLL` ↓ | I2T `ΔNLL` ↑ | I2T `subj_hit` ↑ | I2T `token_f1` ↑ | I2T `exact` ↑ | I2T `vis_col F1` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I2T-only @ 90k (no dropout, early-stopped) | — | — | — | 0.8687 | 4.593 | 0.6592 | 0.5837 | 0.0957 | 0.2090 |
| I2T-only @ 150k (no dropout) | — | — | — | 0.9260 | 4.890 | 0.6565 | 0.5775 | 0.0830 | 0.2067 |
| **I2T-only @ 150k (`0.10` dropout)** | — | — | — | **0.8341** | 4.327 | **0.6965** | **0.6069** | **0.1045** | 0.2052 |
| Unified @ 95k (no dropout, early-stopped) | 0.7241 | 5.533 | 0.5413 | 0.8863 | 4.569 | 0.6531 | 0.5760 | 0.0850 | 0.2075 |
| Unified @ 150k (no dropout, matched trajectory) | 0.7375 | 5.249 | 0.5343 | 0.8995 | 4.774 | 0.6519 | 0.5783 | 0.0881 | 0.2097 |
| Unified @ 150k (frozen I2T at 95k — failed) | 0.7358 | 5.198 | 0.5300 | 0.9737 | 4.303 | 0.5962 | 0.5284 | 0.0625 | 0.1902 |
| **Unified @ 150k (`0.10` dropout, released)** | **0.7358** | **5.254** | 0.5483 | **0.8380** | 4.185 | **0.6941** | **0.5979** | **0.1003** | 0.2009 |

- **Massive I2T improvement at 150k**: Adding `0.10` dropout improved held-out NLL by **`-0.0919`** on I2T-only (`0.9260 → 0.8341`; `-0.0346` better than even the 90k early-stopped model) and **`-0.0615`** on the unified model (`0.8995 → 0.8380`, or `-0.0653` vs. our earlier 150k no-dropout run at `0.9033`), while lifting subject hit by **`+4.00 pp`** (I2T-only) and **`+4.22 pp`** (unified) and exact match to `10.0%–10.5%`.
- **78% narrower unified-vs-specialist gap**: Under fair early stopping without dropout (`95k` vs. `90k`), unified lagged I2T-only by `+0.0176` NLL. With matched `0.10` dropout on a single `150k` checkpoint, the gap shrank to just **`+0.0039` NLL** (`0.8380` vs. `0.8341`) and `-0.24 pp` subject hit (`0.6941` vs. `0.6965`).
- **Disclosed trade-offs**: Dropout is not purely free. Relative to the unregularized 150k unified checkpoint, calibrated probabilities lowered `ΔNLL` (`4.774 → 4.185`, as fewer overconfident log-probabilities blow up on mismatched images), trimmed visual colour F1 (`0.2097 → 0.2009`), nudged held-out T2I AUC from `0.5343` to `0.5483`, and reduced official-validation T2I subject hit by `-1.46 pp` (`0.7749 → 0.7603`, while held-out T2I `subj_acc 0.7358` and `FD 5.254` stayed virtually identical to the `0.7375 / 5.250` T2I-only baseline). Over steps 50k–150k, the preconditioned I2T/T2I gradient ratio on strictly shared image parameters also rose by `+5.49%` (`0.391 → 0.413`). Overall, the large captioning gains and single-checkpoint convergence clearly justify the trade-off.

### 4.3 Continuous Pixel Snapping & Colour Post-Processing Study

Even after 150k steps, generated sprites averaged `~69` opaque colours compared to `22.3` in real sprites. We audited three hypotheses on the 150k models (`official validation split`) to identify the exact cause:

1. **Not ODE discretization error**: Increasing solver evaluations from Euler 16 (`16` NFE) to Euler 64 (`64` NFE) or Heun 32 (`63` NFE) reduced colour count by only `1.6` colours (`68.79 → 67.20`).
2. **Not low-noise under-weighting or alpha boundary blur**: Doubling the loss weight on $t < 0.15$ for `25,000` fine-tuning steps (forked from 75k → 100k) only reduced colour count by `1.6` colours (`71.25 → 69.65`). Auditing `1,048,576` continuous fp32 free-generation pixels per model (`4,096` sprites) revealed **`0` pixels** with $|\alpha| < 0.20$ and only `2`–`6` pixels with $|\alpha| < 0.50$—alpha separation is clean.
3. **Actual root cause — dense 4,096-colour palette fragmentation**: Evaluating continuous RGB prediction error on real sprites at low fixed noise (`t = 0.02` and `t = 0.05`) showed tiny continuous errors of just **`1.35` and `2.34` RGB L1 (out of 255)**, with **`0.0000`** alpha sign error. Yet because the 4,096-colour palette has a median nearest-neighbour spacing of only `7.3`, those 1–2 unit continuous fluctuations caused **`42.5%` and `65.6%`** of opaque pixels to snap to neighbouring palette shades, inflating colour count to `47.7` and `57.5` even on lightly noised real images.

We therefore tested four post-hoc RGB L1 colour-merging strategies directly on cached continuous fp32 outputs (`official validation split`, `n = 4,096`) against strict pre-defined detail-preservation criteria: `2D colour-edge preservation ≥ 0.88` and `1–2 pixel small-detail exact preservation ≥ 0.98`:

| Model & Post-Processing | T2I `subj_acc` ↑ | `FD` ↓ | `col_word` ↑ | Colours / img *(real 23.22)* | 2D Edge Pres. *(≥ 0.88)* | Small-Detail Exact *(≥ 0.98)* | Real/Fake `AUC` ↓ | Gate Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **T2I-only — nearest-palette (no merge)** | 0.7712 | 5.001 | 0.8517 | 69.45 | **1.0000** | **1.0000** | **0.5407** | **Pass (default)** |
| T2I-only — RGB L1 merge (threshold 8) | 0.7725 | 4.987 | 0.8517 | 50.91 | 0.8867 | 0.8484 | 0.5540 | Fail (`detail`, `AUC`) |
| T2I-only — RGB L1 merge (threshold 16) | 0.7715 | 4.942 | 0.8503 | 34.02 | 0.8276 | 0.6839 | 0.5469 | Fail (`edge`, `detail`, `AUC`) |
| T2I-only — semantic-guarded merge (16) | 0.7712 | 4.946 | 0.8517 | 36.51 | 0.8361 | 0.7101 | — | Fail (`edge`, `detail`) |
| T2I-only — edge-protected merge | 0.7732 | 4.971 | 0.8524 | 48.62 | 0.8523 | 0.8636 | — | Fail (`edge`, `detail`) |
| **Unified — nearest-palette (no merge)** | **0.7725** | 5.070 | 0.8413 | 69.81 | **1.0000** | **1.0000** | 0.5467 | **Pass (default)** |
| Unified — RGB L1 merge (threshold 8) | 0.7722 | 5.063 | 0.8413 | 51.17 | 0.8860 | 0.8466 | 0.5471 | Fail (`detail`, `AUC`) |
| Unified — RGB L1 merge (threshold 16) | 0.7688 | 5.003 | 0.8364 | 34.17 | 0.8269 | 0.6815 | 0.5425 | Fail (`edge`, `detail`, `subj`, `col`) |
| Unified — semantic-guarded merge (16) | 0.7688 | 5.011 | 0.8413 | 36.68 | 0.8353 | 0.7073 | — | Fail (`edge`, `detail`, `subj`) |
| Unified — edge-protected merge | 0.7700 | 5.040 | 0.8420 | 48.96 | 0.8518 | 0.8620 | — | Fail (`edge`, `detail`, `subj`) |

**Why we shipped lossless nearest-palette snapping by default:** Although RGB L1 merging at threshold 16 cut colour count roughly in half (`69.8 → 34.2`) and slightly improved Feature Fréchet, **every merging algorithm violated fine-detail preservation**—modifying `14%–32%` of 1–2 pixel highlights/accents and flattening `11%–17%` of 2D colour edges. Threshold-16 merging also hurt unified subject accuracy (`-0.37 pp`, 29 wins vs. 44 losses) and colour-word accuracy (`-0.49 pp`), while even threshold-8 merging degraded T2I-only real/fake AUC (`0.5407 → 0.5540`). Blind visual review confirmed that threshold-16 merging subtly flattened soft highlight gradients while the unmerged shade jitter was barely noticeable at native `1×` sprite scale. Lossless nearest-palette snapping therefore remains the default.

### 4.4 Subtle Engineering Details That Mattered

Four lower-level implementation choices had measurable impact on correctness and stability:

1. **Disabling `backward_pass_autocast` under `torch.compile` on PyTorch 2.x CUDA.** Under PyTorch `2.14.1+cu130` with bf16 mixed precision, `torch.compile` nearly doubled training throughput (`20.6 → 40.7+ it/s`) while lowering peak VRAM (`3.9 → 3.1 GiB`). However, leaving `backward_pass_autocast` at its default (`"same_as_forward"`) silently changes backward precision behavior. Explicitly setting `backward_pass_autocast = "off"` and running full-scale (`192 × 8 × 4, V = 10,949`) CUDA preflight checks verified compiled-vs-eager relative gradient L2 errors of **`0.228%`** on T2I and **`0.76%–0.92%`** on I2T across all architecture variants (strictly below our `2%` gate, with zero dynamo recompile fallbacks). Even with `< 1%` single-step gradient error, ~`0.08%–0.16%` of parameter coordinates differed by `> 1e-3` after one optimizer step—a reminder that compiled and eager trajectories are numerically close, not bit-identical, and can produce small run-to-run variance on the same seed.
2. **EMA decay `0.999` vs. `0.9999`.** We maintained a shadow EMA at `0.9999` (~10k-step horizon) alongside the primary `0.999` EMA (~1k-step horizon). On the final 150k dropout-regularized unified model (held-out split), `EMA 0.9999` nudged I2T NLL slightly lower (`0.8367` vs. `0.8380`) but slightly reduced I2T subject hit (`0.6919` vs. `0.6941`) and token F1 (`0.5973` vs. `0.5979`), and on earlier 150k checkpoints trailed `0.999` slightly on T2I subject hit (`0.7705` vs. `0.7725`). With cosine learning-rate annealing down to zero over 150k steps, `EMA = 0.999` stays tightly aligned with the final basin without trailing behind late-stage refinement, so we kept `0.999` as the single release EMA.
3. **Strict IEEE fp32 evaluation (TF32 disabled).** All evaluation runs explicitly disable CUDA matmul and cuDNN TF32 so quantization and metric comparisons are reproducible. When cross-checking CUDA vs. CPU fp32 nearest-palette snapping across `1,048,576` pixels, `105–140` pixels (`~0.01%`) fell on near-exact equidistant boundaries between two palette colours (squared RGB distance difference `< 6.3e-7`) and broke ties differently across hardware; all reported benchmark numbers come from strict IEEE fp32 CUDA evaluation.
4. **Classifier-Free Guidance sweet spot (`CFG = 1.5`).** Raising `CFG` from `1.5` to `2.0` pushed held-out T2I subject accuracy from `0.738` to `0.778`, but noticeably oversaturated sprites and worsened both Feature Fréchet (`5.25 → 5.43`) and Real/Fake AUC (`0.542 → 0.600–0.612`). `CFG = 1.5` on both RGB and alpha remains the best fidelity/diversity balance.

---

## 5. Final 150k-Step Controlled Evaluation & Independent Replication (`seed 0` & `seed 1`)

### 5.1 Final Architecture & Training Configuration

The released `mini-pixel-art-omni` checkpoint uses the frozen configuration selected above:

| Component | Parameters | Share | Notes |
|---|---:|---:|---|
| Shared image expert blocks (8 layers) | 3,553,536 | 18.8% | 100% shared across T2I & I2T |
| Image AdaLN & time/task conditioning | 1,927,296 | 10.2% | Modulates image branch only |
| T2I + I2T text expert blocks (8 + 8 layers) | 7,119,360 | 37.6% | Decoupled per task |
| Word embeddings (T2I + I2T) & untied LM head | 6,317,573 | 33.4% | `10,949` tokens (`10,944` words + 5 special) |
| Input/output projections & final norms | 11,728 | 0.1% | — |
| **Total stored (`model.safetensors`, fp32)** | **18,929,493** | **100%** | **75.7 MB on Hugging Face** |
| Active during T2I inference | 10,780,960 | 57.0% | Static 8-layer text KV cache |
| Active during I2T inference | 12,651,029 | 66.8% | Static 8-layer visual KV cache |

Training schedule: `150,000` steps of AdamW (`lr = 1e-3`, `2,500`-step linear warmup, cosine decay, `betas = (0.9, 0.99)`, `weight_decay = 0.01`, `grad_clip = 0.0`, `EMA = 0.999`), `batch_t2i = 384`, `batch_i2t = 128`, `lambda_ce = 0.02` with coordinate-level task-private gradient scaling, `cap_drop = 0.10`, and `i2t_text_dropout = 0.10`.

Because **seed 0** participated in architecture and regularization selection, we trained a completely independent **seed 1 four-way replication** (Unified model, T2I-only baseline, I2T-only baseline, and Shuffled-caption negative control) under the frozen codebase and exact same `150,000`-step budget.

### 5.2 Held-Out Evaluation Results (`n = 4,096`, Strict IEEE fp32)

#### Text-to-Image (16 Euler steps, `CFG = 1.5`, `t_stop = 0.05`, lossless nearest-palette snapping)

| Model | Seed | Role | Subject hit ↑ *(real 0.7241)* | Feature Fréchet ↓ | Real/Fake AUC ↓ *(0.5 = ideal)* | Colour-word acc ↑ *(real 0.8861)* | Colours / image *(real 22.31)* | Exact train copies |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **mini-pixel-art-omni (released)** | **0** | Development / release | **0.7358** | **5.2536** | **0.5483** | **0.9154** | **69.08** | **0** |
| T2I-only baseline | 0 | Single-task baseline | 0.7375 | 5.2495 | 0.5421 | 0.9206 | 68.64 | 0 |
| Unified replication | 1 | Independent replication | 0.7480 | 5.3307 | 0.5507 | 0.9101 | 69.95 | 0 |
| T2I-only baseline | 1 | Independent baseline | 0.7468 | 5.3606 | 0.5373 | 0.9216 | 69.39 | 0 |
| Shuffled-caption control | 1 | Negative control | 0.7451 | 5.2649 | 0.5465 | 0.9206 | 69.63 | 0 |

#### Image-to-Text (Greedy Decoding, `temperature = 0.0`, static visual KV cache)

| Model | Seed | Role | NLL ↓ | ΔNLL vs. mismatched ↑ | Subject hit ↑ | Token F1 ↑ | Visual colour F1 ↑ *(ref 0.2019)* | Exact match ↑ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **mini-pixel-art-omni (released)** | **0** | Development / release | **0.8380** | **4.1850** | **0.6941** | **0.5979** | **0.2009** | **0.1003** |
| I2T-only baseline | 0 | Single-task baseline | 0.8341 | 4.3272 | 0.6965 | 0.6069 | 0.2052 | 0.1045 |
| Unified replication | 1 | Independent replication | 0.8335 | 4.2143 | 0.6887 | 0.5985 | 0.2045 | 0.0999 |
| I2T-only baseline | 1 | Independent baseline | 0.8304 | 4.3547 | 0.6880 | 0.6076 | 0.2093 | 0.1050 |
| Shuffled-caption control | 1 | Leakage check | 2.2226 | 0.0001 | 0.0010 | 0.1645 | 0.0891 | 0.0000 |

#### Paired Deltas (`Unified − Single-Task Baseline`) Across Both Seeds

| Comparison & Metric | Seed 0 (Released) | Seed 1 (Independent Replication) | Interpretation |
|---|---:|---:|---|
| **T2I** `Δsubj_acc` (Unified − T2I-only) | `-0.0017` | `+0.0012` | Matches specialist within noise |
| **T2I** `ΔFD` (Unified − T2I-only) | `+0.0041` | `-0.0299` | Matches specialist within noise |
| **T2I** Δ\|AUC − 0.5\| (Unified − T2I-only) | `+0.0062` | `+0.0135` | Small authenticity penalty |
| **T2I** `Δcolour_word` (Unified − T2I-only) | `-0.0052` | `-0.0115` | Small colour-adherence penalty |
| **I2T** `ΔNLL` (Unified − I2T-only) | `+0.0039` | `+0.0031` | Tight, consistent `+0.003–0.004` gap |
| **I2T** `Δsubj_hit` (Unified − I2T-only) | `-0.0024` | `+0.0007` | Matches specialist within noise |
| **I2T** `Δtoken_f1` (Unified − I2T-only) | `-0.0090` | `-0.0092` | Small, consistent `-0.9 pp` F1 gap |
| **I2T** `Δvis_col_f1` (Unified − I2T-only) | `-0.0043` | `-0.0049` | Small, consistent `-0.4–0.5 pp` gap |
| **I2T** `Δexact_match` (Unified − I2T-only) | `-0.0042` | `-0.0051` | Small, consistent `-0.4–0.5 pp` gap |

On the **official validation split** (`seed = 1`), the same pattern held closely: Unified achieved T2I `subj_acc 0.7673 / FD 5.182` (vs. T2I-only `0.7773 / 5.170` and shuffled control `0.7612 / 5.212`) and I2T `NLL 0.6322 / subj_hit 0.7222 / token_f1 0.6897` (vs. I2T-only `0.6273 / 0.7334 / 0.7028` and shuffled control `NLL 2.3467 / ΔNLL -0.00004 / subj_hit 0.0007`).

### 5.3 Visual Inspection & Release Parity Verification

![Text-to-Image samples from mini-pixel-art-omni: 8 seeds for each of 6 captions](assets/sample-t2i.png)

*Text-to-image outputs from the released seed 0 weights: 16 Euler steps, `CFG = 1.5`, `t_stop = 0.05`, consecutive seeds 0–7 (not cherry-picked across seeds).*

![Image-to-Text predictions on the first 16 held-out sprites](assets/sample-i2t.png)

*Greedy image-to-text predictions (`temperature = 0.0`) from the released seed 0 weights on the first 16 unseen held-out sprites (not cherry-picked).*

Direct inspection of held-out T2I sprite sheets and 32-sprite I2T grids across both seeds confirms:
- **T2I**: Crisp `16×16` silhouettes, faithful subject geometry and palettes across diverse items (potions, weapons, gems, armour, creatures, props), zero alpha-channel collapse, and zero exact memorization copies (`median nearest-neighbour pixel mismatch = 143–144` pixels vs. `128` for real held-out sprites). Hard compositional or abstract prompts (such as *angry wind gust* or *broken column*) remain the main failure modes.
- **I2T**: Accurate fine-grained subject identification and modifier grounding (e.g., *shiny bird egg in a straw nest*, *sleepy black yak with a bell collar*, *goblet with green emeralds*) with zero repetition loops. Errors occur primarily on ambiguous 16×16 outlines where visually similar classes overlap.
- **Zero-discrepancy release export**: Comparing the exported standalone `mini_pixel_art_omni` inference package (`model.safetensors`, `75,749,460` bytes) against our training code on CPU verified `0.000e+00` maximum error on T2I single-step forward passes, `0.000e+00` maximum error across 16-step CFG sampling with 100% pixel-identical uint8 RGBA outputs, `0.000e+00` error on I2T logits, and `32/32` identical greedy captions on unseen held-out sprites.

### 5.4 Honest Empirical Conclusions

1. **Near-zero-penalty unification replicated across both seeds.** Putting T2I and I2T into a single shared-visual-backbone network incurs negligible T2I subject/FD loss, a small `~0.006–0.014` real/fake AUC cost, and a small, highly consistent `+0.003–0.004` NLL / `-0.009` token F1 gap on I2T.
2. **Zero label leakage.** The seed 1 shuffled-caption negative control achieved `|ΔNLL| = 8.26e-5` and `subj_hit = 0.001` on I2T, collapsing cleanly to a fixed language prior and confirming strict isolation between visual and text pathways.
3. **No cross-modal positive transfer observed.** Because the shuffled-caption control matched unified T2I quality (`subj_acc 0.7451`, `FD 5.265` vs. unified `0.7480`, `FD 5.331`), we make **no claim** that joint captioning improved image generation (or vice versa). The win here is clean architectural unification without significant cross-task degradation.
4. **Statistical scope.** Seed 0 participated in model selection and seed 1 is one independent four-way replication; additionally, the 4,096 held-out split was evaluated across multiple development iterations. Two seeds show strong, consistent candidate-level replication, but do not constitute a formal multi-seed statistical non-inferiority proof.

---

## 6. Cross-Project Reference, Efficiency, Limitations & Reproducibility

### 6.1 Reference Comparison vs. `mini-pixel-art` (T2I-Only Predecessor)

| Model | Params (active T2I) | Patch | Capabilities | Subject hit ↑ | Feature Fréchet ↓ | Real/Fake AUC ↓ | Colours / image |
|---|---:|---|---|---:|---:|---:|---:|
| `mini-pixel-art` (`m-p1`) | 4.35M | `1×1` | T2I only | 0.692 *(real 0.733)* | 5.41 | 0.533 | 50.7 |
| `mini-pixel-art` (`m-p2`) | 4.36M | `2×2` | T2I only | 0.684 *(real 0.733)* | 5.84 | 0.536 | 66.7 |
| `mini-pixel-art` (`l-p1`) | 8.75M | `1×1` | T2I only | 0.714 *(real 0.733)* | 4.96 | 0.528 | 47.9 |
| **`mini-pixel-art-omni` (seed 0)** | **18.93M (10.78M)** | **`2×2`** | **T2I + I2T** | **0.736 *(real 0.724)*** | **5.25** | **0.548** | **69.1** |

*Treat this table as a rough external reference only: `mini-pixel-art` models were trained for 300k steps at batch 512, scored with an earlier evaluation CNN checkpoint (`0.733` real accuracy vs. `0.724`), and the `m-p1` / `l-p1` rows used int8 quantized weights. `mini-pixel-art-omni` trained for 150k steps (`384` T2I + `128` I2T) and evaluated in strict fp32.*

Relative to the `2×2`-patch predecessor (`m-p2`), `mini-pixel-art-omni` substantially improves subject accuracy and Feature Fréchet while adding full I2T captioning, and narrows much of the gap to the `1×1`-patch `l-p1` model—though `1×1` patching still retains an edge on real/fake AUC and colour compactness (`47.9` vs. `69.1` colours/image).

### 6.2 Runtime & Compute Efficiency

- **Training (`NVIDIA RTX PRO 6000` Blackwell, bf16 + `torch.compile`)**:
  - Unified (`18.93M`, `batch 384 + 128`): `~35.6–43.9 it/s`, `~3.24 GiB` peak VRAM, **~1 hour** (`~70 min` wall-clock including periodic validations) for a full `150,000`-step run from scratch.
  - T2I-only (`65.0 it/s`): ~44 min for `150,000` steps.
  - I2T-only (`99.4 it/s`): ~32 min for `150,000` steps.
- **Inference latency**:

| Hardware & Precision | Task & Settings | Batch | Latency / Throughput |
|---|---|---:|---:|
| **Apple-silicon Mac (CPU, 4 threads, fp32)** | T2I (16 Euler steps, `CFG 1.5`, static text KV) | 1 | **~82.6 ms / image** |
| **Apple-silicon Mac (CPU, 4 threads, fp32)** | I2T (greedy ≤12 words, static visual KV) | 1 | **~15.6 ms / image** |
| **NVIDIA RTX PRO 6000 (strict fp32)** | T2I (16 Euler steps, `CFG 1.5`, static text KV) | 256 | ~186 ms / batch (~1,360 img/s) |
| **NVIDIA RTX PRO 6000 (strict fp32)** | I2T (greedy ≤12 words, static visual KV) | 256 | ~28 ms / batch (~9,100 img/s) |

### 6.3 Limitations & Future Directions

- **Near-duplicate colour noise (~69 vs. 22.3 colours/image):** Continuous pixel-space flow matching snapped to a dense 4,096-colour palette splits flat surfaces into adjacent shades. As shown in Section 4.3, post-hoc RGB L1 merging trades away fine 1–2 pixel details and edges; solving this cleanly likely requires discrete/palette-aware output heads, `1×1` patching, or colour-compactness regularization during training.
- **Closed English vocabulary (`10,944` words):** Captions are restricted to words and subjects seen in `Angais/pixel-art-atlas-1.4m`. Unknown words map to `<unk>`.
- **Fixed `16×16` resolution and weak viewpoint control:** Both inputs and outputs are strictly `16×16` RGBA sprites, and viewpoint accuracy on prompts with explicit view tags remains low (`~11–12%` vs. `15.5%` for real sprites under the evaluation CNN).
- **Two-seed evidence:** Consistent replication across seeds 0 and 1 supports engineering reliability, not a formal multi-seed statistical non-inferiority proof.
- **Promising follow-ups:** Investigating wide shared text FFNs (`10×`) or sparse text MoE against matched-width baselines, testing bottom-layer-only text decoupling (motivated by the layer 0–1 LoRA concentration), and exploring `1×1` pixel patching for crisper flat regions.

### 6.4 Reproducibility

The repository's [`training/`](training/) package reproduces the full data pipeline, all four controlled training modes, and Hugging Face weight export on a single GPU:

```bash
# 1. Download and prepare Angais/pixel-art-atlas-1.4m (pinned commit, deterministic splits)
python -m training.prep_data --out data

# 2. Train the unified model (150k steps, ~1 hour on a single NVIDIA RTX PRO 6000)
python -m training.train --data data --out outputs/omni-s0 --mode unified --seed 0 --compile

# Optional single-task baselines and negative control:
python -m training.train --data data --out outputs/t2i-s0 --mode t2i_only --seed 0 --compile
python -m training.train --data data --out outputs/i2t-s0 --mode i2t_only --seed 0 --compile
python -m training.train --data data --out outputs/shuf-s0 --mode shuffled_control --seed 0 --compile

# On smaller GPUs, use exact micro-batch gradient accumulation:
python -m training.train --data data --out outputs/omni-s0 --mode unified --seed 0 \
  --micro-t2i 128 --micro-i2t 64 --compile

# 3. Export EMA weights to Hugging Face release format (model.safetensors + config.json)
python -m training.export_safetensors --ckpt outputs/omni-s0/final.pt --data data --out exported_release
```

Code and model weights are released under the [MIT License](LICENSE). Training used solely [`Angais/pixel-art-atlas-1.4m`](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m) (CC0 1.0; see [NOTICE](NOTICE) regarding upstream Krea 2 terms).
