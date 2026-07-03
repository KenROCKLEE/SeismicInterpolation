# CLAUDE.md — SeisFusion Reproduction on F3 (from scratch) → Novel 2.5D Method

Operational context for Claude Code. **Read fully before running anything.** This guides a from-zero reproduction of SeisFusion on F3 starting from a single SEG-Y file, then sketches the roadmap to a novel method.

> Place this file as `CLAUDE.md` inside the cloned `SeisFusion/` repo so Claude Code auto-loads it.

## Project layout

```
Seismic_Interpolation/
├── Seismic_data.sgy        # the source volume (full-amplitude post-stack F3)
├── data_prep/              # conversion + patching + mask scripts (create these)
├── datasets3d/iso/         # OUTPUT: 16×32×128 .npy patches (train/val/test)
├── masks/                  # OUTPUT: mask .npy files (1 = known)
└── SeisFusion/             # fresh clone of github.com/WAL-l/SeisFusion (this file lives here)
```

Use the **SEG-Y**, not the TIFF inline/crossline slices. SEG-Y is one file with correct geometry in its headers; reassembling a cube from hundreds of 2D TIFFs risks slice-ordering bugs (lexical sort: `inline_100, inline_1000, inline_101…`) and per-file dtype ambiguity. Skip the TIFFs.

---

## Environment (non-negotiable — do not suggest anything that doesn't fit)

- **GPU:** single **NVIDIA RTX 3090 Ti (24 GB)**. (SeisFusion's authors used **two** — we have one, so memory tuning is required.)
- **OS / env:** Ubuntu lab PC, conda env **`seisfusion`**.
- **Dev:** authored in VSCode / Claude Code, synced to the lab PC via GitHub.
- **No cloud, no GPU rental.** Run training/eval on the lab PC; read tracebacks directly.

## Division of labor (important)

**Claude Code prepares; the user runs.** Claude Code should write and edit the scripts, configs, and data-prep code, and hand the user the exact terminal commands to run — but **must NOT execute training or reconstruction runs itself.** The user runs all `train.py` / `reconstruction.py` commands manually on the lab PC (to watch VRAM/OOM behavior live and stay in control of long jobs) and reports results back. Claude Code may run quick, read-only checks when asked (e.g. print a batch's shape/min-max, inspect a file, read code) — but launching training/sampling is the user's call.

---

## ⚠️ FOUR FOOTGUNS (found by reading the repo against the paper — handle all of them)

1. **Mask convention is INVERTED vs the paper.** Code/README use **mask = 1 for KNOWN, 0 for missing** (blend is `gt*mask + sample*(1-mask)`). The paper's Eq. 11 `m` is the opposite. **Follow the code: 1 = known.** The mask generator below already does this.
2. **Normalization happens at patch-creation, so do NOT double-normalize.** Our patches are written already abs-max normalized to [-1, 1] (Step 1.2). Separately, the training loader (`guided_diffusion/datasets.py`) appears to compute a per-patch scale (`guiyi`) without applying it to the returned array — but VERIFY this rather than trusting it: read the full `__getitem__` to confirm whether `arr` is divided anywhere between load and return, and whether `guiyi` is consumed downstream. The decisive check is empirical: **load one training batch and print min/max — if it's already [-1, 1], the data is normalized and you must not normalize again.** (Note: the *reconstruction* path does use `guiyi` for de-normalization — `reconstruction.py` reads `batch['guiyi']` — so this concern is about the training loader only.)
3. **Patch shape is HARDCODED in two places**, not read from config: `guided_diffusion/train_util.py:162` (`torch.full((1,1,16,32,128),1)`) and `reconstruction.py:132` (`(batch_size,1,16,32,128)`). **If you change patch size, edit BOTH.** The `data_size` flag is inherited cruft and does not set patch dims.
4. **No tiling at inference.** Reconstruction runs per-patch at the hardcoded shape — there is no sliding window. A test patch's spatial extent must be **≥ the gap width** tested. (Small gaps: 16×32×128. Large continuous gaps like 100 traces: use 16×128×128 and edit both hardcoded shapes.)

---

# PHASE 1 — Reproduce SeisFusion on F3 (working baseline)

**Goal:** a clearly-working 3D reconstruction on F3 with sensible dB/SSIM on both missing patterns. **Not** matching their published tables (they used SEG C3 + Mobil AVO, not F3) — the bar is a credible baseline to beat in Phase 2.

## Step 1.0 — Clone & install

```bash
cd SeisFusion
conda activate seisfusion
pip install -r requirements.txt      # torch==2.1.2+cu118
pip install segyio                   # for SEG-Y conversion
```

## Step 1.1 — Convert SEG-Y → numpy cube (`data_prep/segy_to_npy.py`)

**Do NOT denoise/filter — the full volume is the ground truth.**

```python
import segyio, numpy as np
with segyio.open("../Seismic_data.sgy", "r") as f:
    cube = segyio.tools.cube(f)          # (inlines, crosslines, samples)
print("shape:", cube.shape, "dtype:", cube.dtype,
      "min/max:", float(cube.min()), float(cube.max()))
np.save("../f3_cube.npy", cube.astype(np.float32))
```

**VERIFY before continuing:** shape ≈ **(651, 951, ~462)**, dtype `float32`, continuous amplitudes (signed floats — NOT 0–255). If it's uint8/0–255, it's the wrong file (segmentation tiles) — stop.

## Step 1.2 — Cut into patches + per-patch normalize (`data_prep/make_patches.py`)

Axis order is **(inline, crossline, time)** everywhere. The loader does NOT patch — **each `.npy` must be one 3D patch**. This step also handles footgun #2 by normalizing here.

```python
import numpy as np, os, json
cube = np.load("../f3_cube.npy")                 # (IL, XL, T)
PD, PH, PW = 16, 32, 128                          # (inline, crossline, time)
SD, SH, SW = 16, 32, 128                          # strides (non-overlapping; reduce for overlap)
out = "../datasets3d/iso"; os.makedirs(out, exist_ok=True)
meta = {}; idx = 0
IL, XL, T = cube.shape
for i in range(0, IL-PD+1, SD):
    for j in range(0, XL-PH+1, SH):
        for k in range(0, T-PW+1, SW):
            p = cube[i:i+PD, j:j+PH, k:k+PW].astype(np.float32)
            amax = np.abs(p).max()
            if amax == 0:                          # skip dead/all-zero patches
                continue
            p = p / amax                           # per-patch abs-max → [-1, 1]
            name = f"patch_{idx:05d}"
            np.save(os.path.join(out, name + ".npy"), p)
            meta[name] = float(amax)               # store scale for de-normalization
            idx += 1
json.dump(meta, open("../datasets3d/iso_meta.json", "w"))
print("wrote", idx, "patches")
```

**Split** the patches into train/val/test (≈ 3/5, 1/5, 1/5) — move files into subfolders the loader reads. **Keep `iso_meta.json`** — you need the per-patch scales to de-normalize before honest metrics.

## Step 1.3 — Generate masks (`data_prep/make_masks.py`) — the piece the repo is MISSING

The repo ships only a mask *folder structure*, not a generator. **Mask = 1 for known, 0 for missing** (footgun #1). A "trace" is a full time-column at one (inline, crossline); masks broadcast across the time axis.

```python
import numpy as np, os

PD, PH, PW = 16, 32, 128          # (inline, crossline, time) — match patches

def consecutive_mask(width, start=None):
    """A contiguous band of `width` crosslines missing (the 'slab' in the paper figs)."""
    m = np.ones((PD, PH, PW), dtype=np.float32)   # 1 = known
    if start is None:
        start = np.random.randint(0, PH - width + 1)
    m[:, start:start+width, :] = 0.0              # 0 = missing, across all inline & time
    return m

def random_mask(missing_frac):
    """Random trace dropout: zero `missing_frac` of (inline,crossline) positions."""
    m = np.ones((PD, PH, PW), dtype=np.float32)
    face = (np.random.rand(PD, PH) > missing_frac).astype(np.float32)  # 1 keep, 0 drop
    m[:] = face[:, :, None]                        # broadcast across time
    return m

out = "../masks"; os.makedirs(out, exist_ok=True)
# consecutive: remove 8 crosslines (= 8*16 = 128 traces). For 16×32 patches width≤32;
# for larger continuous gaps switch to 16×128×128 patches.
np.save(os.path.join(out, "consec_w8_00000.npy"),  consecutive_mask(width=8))
np.save(os.path.join(out, "random_50_00000.npy"),  random_mask(missing_frac=0.50))
np.save(os.path.join(out, "random_80_00000.npy"),  random_mask(missing_frac=0.80))
```

Generate one mask per test patch (or a reusable set). Masks must be the **same 3D shape as the patches**; the reconstruct loader adds the channel axis (`arr_mask[np.newaxis, :]`).

> Reminder (footgun #4): for **100-trace continuous** gaps, 16×32×128 is too narrow — switch patches AND masks to **16×128×128**, and edit the two hardcoded `16,32,128` lines.

## Step 1.4 — Sanity gates BEFORE any full training run

1. **Batch check:** load one batch; confirm shape `(N,1,16,32,128)` and values in [-1, 1].
2. **Overfit one batch:** loss should crater toward ~0. Catches mask/normalization/conditioning bugs in minutes. **Do not launch full training until this passes.**

## Step 1.5 — Train (single-GPU, OOM-aware)

**Run the code as shipped** (cosine schedule, `learn_sigma: true`, `gama: 0.5`) — the code is canonical for reproduction; do not "fix" it to match the paper text.

**Memory reality:** the model is a **dual-UNet** (`condition_U` = two full 3D UNets, ~2× memory). Authors ran batch 1 on two GPUs. **Verify `--use_checkpoint True` actually propagates into BOTH sub-UNets (`model1` and `model2`) of `condition_U`** — if it only wraps one, you lose half the memory saving and OOM at high channels.

**Start at num_channels 128 (try first), fall back to 64 if it OOMs:**

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train.py --data_dir ../datasets3d/iso \
  --num_channels 128 --num_res_blocks 3 \
  --diffusion_steps 1000 --noise_schedule cosine \
  --lr 1e-5 --batch_size 1 --use_checkpoint True --save_interval 5000
```

**OOM escalation ladder** (apply in order until it fits):
1. Ensure `--batch_size 1` and `--use_checkpoint True` (and checkpoint reaches both UNet branches).
2. Enable **fp16** (`use_fp16: true`) — ~halves activation memory, near-free.
3. Keep patches at **16×32×128** (the 128-wide spatial axis is the memory hog; 16×128×128 is ~4× heavier).
4. Drop **`--num_channels 64`** — a fully legitimate, documented single-GPU baseline.
5. Gradient accumulation to recover effective batch size at batch-1 memory (add a flag if absent).

If 128 won't fit even with checkpointing + fp16 + 16×32×128, **use 64 and document it** ("baseline trained at num_channels 64 due to single-GPU memory"). A consistent 64-channel comparison across Phase 1 and Phase 2 is completely fair — don't burn days forcing 128.

**Don't blindly train to 500k.** Monitor the val curve; early-stop on plateau (~120–250k). The repo's provided checkpoint `ema_0.9999_120000.pt` is a 120k EMA model — a starting point, not the published 500k.

## Step 1.6 — Reconstruct & evaluate

- **Sampling: set `use_ddim: true`, ~20–50 steps** (default config has it false). Free speedup; consistent with the DDIM-wins finding. Resampling = `schedule_jump_params` with `jump_n_sample: 10` (the paper's "U=10").
- **De-normalize outputs** using `iso_meta.json` scales before metrics.
- **Metrics:** MSE, SNR/PSNR, SSIM on both consecutive-gap and random-missing. Confirm **known-region error ≈ 0** (the mask blend should preserve known traces exactly).

## ✅ Phase 1 done when

Clean reconstructions, sensible dB/SSIM, works on both patterns. **Save these numbers — the baseline Phase 2 must beat.**

---

# PHASE 2 — Roadmap: novel 2.5D latent method (condensed)

**Method:** a 2.5D factorized latent diffusion transformer with **hard data-consistency guidance** — SeisFusion's hard consistency moved into an efficient latent transformer, in 3D.

**The gap / novelty:** SeisFusion (this baseline) = 3D + hard consistency but expensive pixel-space dual-UNet (needs 2 GPUs). SeisRDT = latent + transformer + efficient but 2D + *soft* consistency. **Ours = all four, on one 24 GB GPU.** Hard consistency is trivial in pixel space (Eq. 11 overwrite) but hard in latent space because the VAE ≠ identity — which is exactly why SeisRDT settled for soft. **Resolving that is the contribution.**

**Reference papers** (PDFs in `/papers`): SeisRDT (backbone), SeisFusion (guidance — this baseline), SeisDDIMCR (DDIM + coherence/resampling recipe).

**Build order — de-risk first:**
1. Reuse the Phase-1 F3 data pipeline (convert, patch, normalize, masks) — already done.
2. **2D VAE — GO/NO-GO #1** (reconstruction quality; sets the ceiling).
3. **⭐ Latent-consistency probe — GO/NO-GO #2** (the critical gate). In 2D, decode→replace→encode: does known-region error stay ≈0 after re-encoding, or does the VAE perturb pinned traces? Decide before building the 3D pipeline.
4. Factorized transformer (within-slice + inline-axis attention; add crossline axis for "real 3D").
5. Diffusion training (overfit one batch first).
6. Full 3D latent DDIM + hard guidance.
7. Evaluate vs the Phase-1 baseline on the same F3 patches/masks.

**The crux:** naive decode→replace→encode breaks 4 ways — re-encode corrupts pinned traces (VAE-error floor), mask boundary smears, off-manifold composite, cost compounds. **Fix:** gradient guidance through the trajectory + a **final-step pixel projection** (overwrite known traces in pixel space as the LAST op, never re-encoded) → exact known-trace fidelity.

**Why Phase 1 matters for Phase 2:** gives (a) a baseline to beat, (b) the reusable F3 pipeline, (c) a reference hard-consistency implementation (Eq. 11 + resampling) to port into latent space.

---

## Engineering discipline (both phases)

- **Mask = 1 for known.** Same in Phase 2.
- **Normalize patches at creation, invertibly.** De-normalize before metrics. Never double-normalize.
- **One config** for all architecture params / patch sizes — no scattered magic numbers (and remember the 2 hardcoded shape lines).
- **Commit after each working component** via GitHub.
- **Overfit one batch before any full run.**
- **Watch VRAM** — Phase 1: the dual-UNet; Phase 2: cross-slice attention. Both are the single-GPU pressure points.
- **Axis order = (inline, crossline, time) everywhere.** A mismatch between patching, masks, training, and inference is the silent killer.
