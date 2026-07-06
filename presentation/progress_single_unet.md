---
marp: true
theme: default
paginate: true
size: 16:9
math: katex
style: |
  section { font-size: 23px; }
  h1 { color: #1565c0; }
  h2 { color: #1565c0; }
  h3 { color: #1565c0; }
  img { display:block; margin: 0 auto; }
  .small { font-size: 18px; color:#555; }
  .good { color:#2e7d32; font-weight:bold; }
  .bad  { color:#c62828; font-weight:bold; }
  table { font-size: 19px; }
---

<!--
Progress report: dual-U-Net baseline -> single-U-Net (concat_U) upgrade sprint.
Render: marp presentation/progress_single_unet.md --pdf   (or VS Code Marp extension)
Figures: figs/arch_dual_vs_single.png ; results in ../eval_viz/*single128_256k.png (single)
and ../eval_viz/*_DDIMU3.png etc. (dual baseline).
-->

# SeisFusion Upgrade — Single-U-Net vs Dual

### Progress report

Replacing the two-network conditioning with a single U-Net,
plus a modernized training recipe. **What changed, what we got, and why.**

**\<your name\>** · \<date\>

<!-- Speaker notes: "Last time I showed the working dual-U-Net baseline. This sprint I tried to make it more efficient — one U-Net instead of two — and modernized the training. I'll show every change, the results vs the baseline, and an honest analysis of why it's currently a bit behind." -->

---

## The goal

- The baseline **SeisFusion** conditions with **two full 3D U-Nets** → ~2× memory (the authors needed 2 GPUs).
- **Question:** can we condition with **one** U-Net — cheaper, single-GPU-friendly — without losing quality?
- Plus: adopt a **modern training recipe** (fp16, higher LR + warmup, min-SNR loss, augmentation) to train faster.

<!-- Speaker notes: Two threads — an architecture change (dual->single) and a training-recipe upgrade. Efficiency is the motivation. -->

---

## The core change: dual → single U-Net

![h:390](figs/arch_dual_vs_single.png)

- **Dual:** a whole network **dedicated** to reading the known traces, then blended in.
- **Single (concat_U):** stack `[xₜ, observed, mask]` on the channel axis → **one** U-Net does everything.

<!-- Speaker notes: This is the heart of it. The dual model spends an entire U-Net encoding the condition. The single model just concatenates the condition as extra input channels and lets one network handle both denoising and conditioning. Half the params at matched width. -->

---

## Every change vs the old dual run

| # | Aspect | Old (dual) | New (single-128) |
|---|---|---|---|
| 1 | **Conditioning** | two U-Nets, blended | **one** U-Net, **concat** `[xₜ,obs,mask]` |
| 2 | **Params** | 228M (64ch) | 456M (128ch) · *114M @64ch = half* |
| 3 | **Precision** | fp32 | **fp16** (~5× faster, ~16 GB) |
| 4 | **Learning rate** | 1e-5 | **1e-4 + 1000-step warmup** |
| 5 | **Loss** | MSE + VB | **+ min-SNR-γ (γ=5)** on MSE |
| 6 | **Augmentation** | crossline flip | **+ inline flip + polarity flip** |

<span class="small">All changes are flag-gated; with flags off the old recipe reproduces **bit-for-bit** (verified). 8-bit Adam was attempted but bitsandbytes is incompatible with this cu13/triton-3.7 env → plain AdamW.</span>

<!-- Speaker notes: Six differences. #1 is the architecture; #3-6 are the training recipe. Everything is behind a flag so the old baseline still reproduces exactly. -->

---

## Training worked — the recipe is stable

- **fp16:** stable (loss-scale steady/rising, no NaNs) → **~5× faster** than fp32, **~16 GB** (fits one 24 GB GPU with headroom).
- **lr 1e-4 + warmup:** validated on control pilots — **no grad spike** at warmup end, **~2× faster** convergence than 1e-5.
- Single-128 trained fresh to **220k**, then a short **recipe-off** fine-tune to **256k**.

<!-- Speaker notes: Before the big run I ran two short pilots to prove fp16 is stable and lr 1e-4 doesn't diverge. Both passed. Then trained the single-128 model. -->

---

## Results — every method (Dual vs Single-128)

| Pattern | Method | Dual-64 @256k | Single-128 @256k |
|---|---|---|---|
| **consec_w8** | DDPM | 9.96 / 0.970 | 7.98 / 0.955 |
| | DDIM | 10.16 / 0.971 | 8.12 / 0.958 |
| | **DDIMU3** | **10.16 / 0.970** | **9.02 / 0.967** |
| **random_50** | DDPM | 11.39 / 0.966 | 9.60 / 0.948 |
| | DDIM | 10.58 / 0.919 | 12.34 / 0.948 |
| | **DDIMU3** | **12.00 / 0.970** | **11.42 / 0.967** |
| **random_80** | DDPM | 10.38 / 0.932 | 8.32 / 0.895 |
| | DDIM | 7.74 / **0.312** | 10.63 / 0.915 |
| | **DDIMU3** | **10.76 / 0.935** | **9.86 / 0.921** |

<span class="small">SNR (dB) / SSIM · error on missing region · known-region err = **0** both · **DDIMU3** = best-balanced.</span>

- On **DDIMU3**: single ~0.5–1 dB behind, **SSIM within ~0.005** (near-parity). · Single **DDIM even beats dual on random_50** SNR (12.34 vs 12.00).

<!-- Speaker notes: Full picture, all three samplers. Read the bold DDIMU3 rows as the headline — single is ~1 dB behind but SSIM basically matches. Two things to point at: single DDIM beats the dual on random_50 SNR; and the dual's DDIM cratering on random_80 (0.312) which the single avoids (next slide). -->

---

## A nuance: the single model is more sampler-robust

| random_80 | DDPM (250,U10) | **DDIM (20,U1)** | DDIMU3 (20,U3) |
|---|---|---|---|
| Dual-64 | 10.38 / 0.932 | 7.74 / **0.312** ⚠ | 10.76 / 0.935 |
| Single-128 | 8.32 / 0.895 | 10.63 / **0.915** | 9.86 / 0.921 |

- The dual model **collapses** with cheap DDIM (SSIM 0.31) → needs resampling.
- The single model's **plain DDIM stays strong** (0.915) — a small **robustness** win.

<!-- Speaker notes: One genuine plus for the single model: on the hardest case, plain 20-step DDIM (no resampling) already works well (0.915 SSIM), whereas the dual needed resampling to avoid collapse. So the single model is cheaper AND more robust to the fast sampler — it just tops out ~1 dB lower. -->

---

## Single-128 visual results — consecutive slab (all samplers)

![h:150](../eval_viz/consec_w8_patch_00000_DDPM_single128_256k.png)
![h:150](../eval_viz/consec_w8_patch_00000_DDIM_single128_256k.png)
![h:150](../eval_viz/consec_w8_patch_00000_DDIMU3_single128_256k.png)

<span class="small">Top→bottom: **DDPM · DDIM · DDIMU3**. Each row: **GT · Input · Reconstruction · Residual** (method + metrics printed on each figure).</span>

<!-- Speaker notes: The slab gap filled coherently across all three samplers; residual faint, known region exact. DDIMU3 (bottom) is the crispest. -->

---

## Single-128 visual results — 50% random (all samplers)

![h:150](../eval_viz/random_50_patch_00000_DDPM_single128_256k.png)
![h:150](../eval_viz/random_50_patch_00000_DDIM_single128_256k.png)
![h:150](../eval_viz/random_50_patch_00000_DDIMU3_single128_256k.png)

<span class="small">Top→bottom: **DDPM · DDIM · DDIMU3**. DDIM (middle) is sharpest here (SNR 12.34 — beats the dual).</span>

<!-- Speaker notes: Half the traces gone, rebuilt cleanly. DDIM's SNR here actually beats the dual baseline. -->

---

## Single-128 visual results — 80% random (all samplers)

![h:150](../eval_viz/random_80_patch_00000_DDPM_single128_256k.png)
![h:150](../eval_viz/random_80_patch_00000_DDIM_single128_256k.png)
![h:150](../eval_viz/random_80_patch_00000_DDIMU3_single128_256k.png)

<span class="small">Top→bottom: **DDPM · DDIM · DDIMU3**. Even at 80% missing, plain DDIM (middle) stays clean — where the dual collapses.</span>

<!-- Speaker notes: The hardest case. All three stay coherent; the single model does NOT collapse on cheap DDIM (unlike the dual). -->

---

## The one dual-vs-single comparison (random_80, DDIMU3)

![h:215](../eval_viz/random_80_patch_00000_DDIMU3.png)
![h:215](../eval_viz/random_80_patch_00000_DDIMU3_single128_256k.png)

<span class="small">Top: **dual-64** (10.76 dB / 0.935). Bottom: **single-128** (9.86 dB / 0.921). Structurally very close; the dual's residual is slightly fainter (~1 dB edge).</span>

<!-- Speaker notes: Side by side on the hardest pattern. The reconstructions are hard to tell apart; the dual's residual is a touch fainter, matching its ~1 dB SNR edge. -->

---

## Why is it (slightly) behind?

1. **Weaker conditioning — the main reason.** The dual model spends an **entire U-Net** encoding the known traces; the single model only **concatenates** them as extra channels, so *one* network must denoise **and** interpret the condition. A dedicated branch has more representational power.
2. **Not a capacity problem.** The single-128 has **2× the params** (456M vs 228M) and is *still* behind → it's *how* the condition is injected, not model size.
3. **random_80 is the clearest gap (~1 dB)** — sparse known data needs the most processing, exactly where a dedicated branch wins.
4. **The recipe cost a little SNR on easy cases:** turning off augment + min-SNR recovered **+0.55 dB** (consec) / **+0.17** (random_50) — but did **not** fix random_80 (structural, not recipe).

<!-- Speaker notes: This is the honest analysis. The finding is: dedicated-branch conditioning > concatenation, most on sparse/hard gaps. That's a real, defensible result. -->

---

## What we learned (this is real progress)

- ✅ **fp16 training is stable** → ~5× faster, half the memory.
- ✅ **lr 1e-4 + warmup** → ~2× faster convergence, no instability.
- ✅ **Single-U-Net is viable** — near-parity SSIM, and **more robust to cheap DDIM** than the dual.
- ✅ **Clear diagnosis:** dedicated-branch conditioning beats concatenation, mostly on sparse missing — a well-motivated (negative) result.
- 💡 The single-U-Net's real edge is **efficiency**: at matched 64ch it's **half** the dual's params/memory.

<!-- Speaker notes: Frame as progress, not failure. We learned something specific about conditioning, and we validated a much faster training recipe. -->

---

## Next steps

- **Robust eval:** confirm the gap on **24 patches** (all numbers here are 1 patch — a 0.5 dB gap could be patch-noise).
- **Efficiency test:** train **single-64** (half the params) — *"near-parity at half the cost"* is the compelling result.
- **Close the gap:** replace naive concat with **stronger conditioning** (FiLM / cross-attention) — directly targets the random_80 weakness.

# Thank you — questions?

<!-- Speaker notes: Three concrete directions. The single-64 efficiency run is the one most likely to give a positive headline; the FiLM/cross-attention idea is the research direction to actually beat the dual. -->
