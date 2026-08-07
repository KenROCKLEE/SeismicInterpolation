# Tempered Resampling — 3D Seismic Trace Interpolation with Diffusion Models

Reconstructing the **missing traces** in a 3-D post-stack seismic volume with a conditional diffusion
model and **hard data-consistency**. This repo **reproduces [SeisFusion](https://github.com/WAL-l/SeisFusion)
on a single GPU** and **extends it** with **Tempered Resampling** — a one-line change
to the RePaint resampling step that recovers DDPM-level quality at a third of the cost, for free.

**Headline result.** Scaling RePaint's resampling re-noise by a single constant `τ < 1` ("tempering") lifts
reconstruction SNR by **up to +2.1 dB (synthetic C3) / +1.04 dB (real F3)** over plain RePaint at **zero
extra network evaluations**, and matches or beats the 2500-NFE DDPM at **750 NFE (3.3× cheaper)** on 5 of 6
missing-patterns — while recorded traces stay **exact (`known-error = 0`)**. No retraining. Datasets: **F3**
(real North Sea field) and **SEG C3** (synthetic).

---

## Method in one paragraph

A 3-D denoising diffusion model fills the gaps; a **dual U-Net** conditions generation on the observed
traces; **RePaint** pins the known region to the measured data every reverse step and **resamples** `U`
times to harmonize the seam, so the known region is exact by construction. The tempered jump scales that
resampling re-noise:

```
x  ←  sqrt(1 − β_t·τ)·x  +  sqrt(β_t·τ)·ε        # τ=1 = plain RePaint;  τ<1 = a partial jump
```

Only the **average** re-noise matters (a distance-adaptive variant and a shuffled control collapse onto the
same curve), so a **constant τ ≈ 0.25** is both simplest and best.

## Repository layout (code only)

```
data_prep/        SEG-Y → cube → patches → masks → eval sets; evaluation & figure scripts
SeisFusion/       the diffusion model (fork of WAL-l/SeisFusion, modified)
  guided_diffusion/   training-side model, UNet (condition_U dual U-Net), diffusion, training loop
  reconstruct/        sampling-side: RePaint + DDIM + the tempered resampling jump
  train.py            training entry point
  reconstruction.py   reconstruction / guided-sampling entry point
  confs/              YAML configs
README.md  .gitignore
```

> Data, model checkpoints, evaluation outputs, the paper, and the slide decks are **not** tracked (they are
> large and regenerable / deliverables) — see `.gitignore`. The pipeline below regenerates everything from a
> source SEG-Y file.

## Setup

```bash
conda activate seisfusion            # Python 3, torch 2.1.2+cu118
pip install -r SeisFusion/requirements.txt
pip install segyio                   # SEG-Y I/O
```

Single **NVIDIA RTX 3090 Ti (24 GB)**; the dual U-Net is run at `num_channels 64` to fit one card.

## Pipeline

```bash
# 1. SEG-Y -> 3-D cube (inline, crossline, time), then 16x32x128 patches + per-patch normalization
python data_prep/segy_to_npy.py                 # F3   (segy_to_npy_c3.py for SEG C3)
python data_prep/make_patches.py                # writes datasets3d/... + *_meta.json (de-norm scales)

# 2. Masks (1 = known, 0 = missing) and the paired evaluation set
python data_prep/make_masks.py
python data_prep/make_eval_set.py

# 3. Train (single-GPU, dual U-Net, run as shipped)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python SeisFusion/train.py \
    --data_dir datasets3d/iso --num_channels 64 --num_res_blocks 3 \
    --diffusion_steps 1000 --noise_schedule cosine --lr 1e-5 --batch_size 4 --use_checkpoint True

# 4. Reconstruct — plain RePaint vs. Tempered Resampling (τ = 0.25), DDIM sampler
python SeisFusion/reconstruction.py --use_ddim True                                   # plain
python SeisFusion/reconstruction.py --use_ddim True --obs_resample_mode const --obs_resample_const 0.25  # tempered

# 5. Evaluate (metrics on the MISSING region; asserts known-region error = 0)
python data_prep/run_eval.py         # sampler / τ presets (DDIM250_USCALE0.25 = tempered, etc.)
python data_prep/eval_metrics.py --pattern random_50
```

**Conventions (important):** axis order is `(inline, crossline, time)` everywhere; the mask is **1 = known**
(the code blends `gt*mask + sample*(1-mask)`); patches are normalized **once** at creation and de-normalized
before metrics. Reconstruction is conditioned on the **masked observation only** (never the full ground
truth) — evaluation is leak-free and `known-error = 0` by construction.

## Paper

The Tempered Resampling result is written up as a short conference paper (IEEE, 2 datasets, full rigor pass:
NFE-matched no-resampling baseline, paired-bootstrap significance, mean-matched fair control). The manuscript
and figures live outside this code repo.

## Acknowledgements

Built on **SeisFusion** (Wang et al., *Constrained diffusion model with input guidance for 3D seismic
interpolation*, arXiv:2403.11482) and **RePaint** (Lugmayr et al., CVPR 2022). Internship project, Yuan Ze
University (Electrical Engineering), 2026.
