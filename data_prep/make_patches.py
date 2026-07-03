"""
Step 1.2 — Cut the F3 cube into 3D patches, per-patch abs-max normalize to
[-1, 1], and split into train/val/test.

Axis order is (inline, crossline, time) == (IL, XL, T) everywhere.
The SeisFusion loader does NOT patch and does NOT normalize (verified:
guided_diffusion/datasets.py __getitem__ computes guiyi but never applies it),
so each .npy must already be one normalized 3D patch.

COMPLETE-ONLY policy: F3 has a ~3% irregular footprint stored as zero traces.
We keep only patches whose every (inline, crossline) trace is present (nonzero),
so the model never sees artificial zero amplitudes.

Layout written (splits as subfolders so the recursive loader can target one):
    datasets3d/iso/train/patch_XXXXX.npy
    datasets3d/iso/val/patch_XXXXX.npy
    datasets3d/iso/test/patch_XXXXX.npy
    datasets3d/iso_meta.json   # name -> {scale, il, xl, t, split} for de-norm/eval

Train on  --data_dir ../datasets3d/iso/train  (NOT ../datasets3d/iso, which
would recurse into val/test).

Run (inside seisfusion env):
    conda run -n seisfusion python data_prep/make_patches.py
"""
import os
import json
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
CUBE = os.path.join(ROOT, "f3_cube.npy")
OUT  = os.path.join(ROOT, "datasets3d", "iso")
META = os.path.join(ROOT, "datasets3d", "iso_meta.json")

PD, PH, PW = 16, 32, 128          # patch (inline, crossline, time)
SD, SH, SW = 16, 32, 128          # strides (non-overlapping)
SPLITS = (("train", 0.6), ("val", 0.2), ("test", 0.2))
SEED = 0


def main():
    cube = np.load(CUBE)          # (IL, XL, T) float32
    IL, XL, T = cube.shape
    for name, _ in SPLITS:
        os.makedirs(os.path.join(OUT, name), exist_ok=True)

    # ---- enumerate accepted patches (complete-only) ----
    cand = []                     # (i, j, k, amax)
    n_total = n_incomplete = n_dead = 0
    for i in range(0, IL - PD + 1, SD):
        for j in range(0, XL - PH + 1, SH):
            for k in range(0, T - PW + 1, SW):
                n_total += 1
                p = cube[i:i+PD, j:j+PH, k:k+PW]
                present = np.abs(p).max(axis=2) > 0          # (PD, PH) trace presence
                if not present.all():                       # any missing trace -> drop
                    n_incomplete += 1
                    continue
                amax = float(np.abs(p).max())
                if amax == 0:                               # fully dead (redundant guard)
                    n_dead += 1
                    continue
                cand.append((i, j, k, amax))

    # ---- deterministic split ----
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(cand))
    n = len(cand)
    n_train = int(round(SPLITS[0][1] * n))
    n_val = int(round(SPLITS[1][1] * n))
    split_of = {}
    for rank, idx in enumerate(order):
        if rank < n_train:
            split_of[idx] = "train"
        elif rank < n_train + n_val:
            split_of[idx] = "val"
        else:
            split_of[idx] = "test"

    # ---- write patches + meta ----
    meta = {}
    counts = {"train": 0, "val": 0, "test": 0}
    for idx, (i, j, k, amax) in enumerate(cand):
        split = split_of[idx]
        p = (cube[i:i+PD, j:j+PH, k:k+PW].astype(np.float32)) / amax   # -> [-1, 1]
        name = f"patch_{idx:05d}"
        np.save(os.path.join(OUT, split, name + ".npy"), p)
        meta[name] = {"scale": amax, "il": i, "xl": j, "t": k, "split": split}
        counts[split] += 1

    with open(META, "w") as f:
        json.dump(meta, f)

    print(f"cube              : {cube.shape}")
    print(f"candidate patches : {n_total}")
    print(f"  dropped (incomplete footprint): {n_incomplete}")
    print(f"  dropped (fully dead)          : {n_dead}")
    print(f"kept (complete)   : {n}")
    print(f"  train/val/test  : {counts['train']} / {counts['val']} / {counts['test']}")
    print(f"meta              : {META}")
    print(f"out               : {OUT}/<split>/")


if __name__ == "__main__":
    main()
