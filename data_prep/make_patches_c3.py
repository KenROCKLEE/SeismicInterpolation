"""
Step C3.2 — Cut the 45 SEG C3 shot cubes into 3D patches, per-patch abs-max
normalize to [-1, 1], and split into train/val/test. SEG C3 analog of
make_patches.py.

Axis order (inline, crossline, time) == (receiver_X, receiver_Y, time), matching
segy_to_npy_c3.py. Patch size 16x32x128 — identical to F3 and to SeisFusion's
main experiments, so the loader / model / masks are unchanged.

KEY DIFFERENCE vs F3: the split is **BY SHOT** (27 train / 9 val / 9 test shots,
deterministic), so no patch in test comes from a shot seen in training — no
spatial leakage. (F3 split individual patches; here whole shots are held out.)

Non-overlapping strides give 12x6x4 = 288 patches per shot -> ~12,960 total
(minus any dropped empty/pre-first-arrival patches). Complete-only + non-dead
guards mirror make_patches.py.

Layout written:
    datasets3d/c3_iso/train/patch_XXXXX.npy
    datasets3d/c3_iso/val/patch_XXXXX.npy
    datasets3d/c3_iso/test/patch_XXXXX.npy
    datasets3d/c3_iso_meta.json   # name -> {scale, shot, i, j, k, split}

Train on  --data_dir ../datasets3d/c3_iso/train.

Run (inside seisfusion env):
    conda run -n seisfusion python data_prep/make_patches_c3.py
"""
import os
import glob
import json
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
CUBES = os.path.join(ROOT, "c3_cubes")
OUT = os.path.join(ROOT, "datasets3d", "c3_iso")
META = os.path.join(ROOT, "datasets3d", "c3_iso_meta.json")

PD, PH, PW = 16, 32, 128          # patch (inline, crossline, time)
SD, SH, SW = 16, 32, 128          # strides (non-overlapping)
N_TRAIN, N_VAL, N_TEST = 27, 9, 9  # split BY SHOT (of 45)
SEED = 0


def main():
    cube_files = sorted(glob.glob(os.path.join(CUBES, "shot_*.npy")))
    if len(cube_files) != N_TRAIN + N_VAL + N_TEST:
        raise RuntimeError(f"expected {N_TRAIN+N_VAL+N_TEST} cubes, found {len(cube_files)} in {CUBES}")
    for name in ("train", "val", "test"):
        os.makedirs(os.path.join(OUT, name), exist_ok=True)

    # ---- deterministic split BY SHOT ----
    rng = np.random.default_rng(SEED)
    shot_order = rng.permutation(len(cube_files))
    split_of_shot = {}
    for rank, s in enumerate(shot_order):
        if rank < N_TRAIN:
            split_of_shot[s] = "train"
        elif rank < N_TRAIN + N_VAL:
            split_of_shot[s] = "val"
        else:
            split_of_shot[s] = "test"

    meta = {}
    counts = {"train": 0, "val": 0, "test": 0}
    n_total = n_incomplete = n_dead = 0
    idx = 0
    for s, cf in enumerate(cube_files):
        cube = np.load(cf)                     # (201, 201, 625) float32
        IL, XL, T = cube.shape
        split = split_of_shot[s]
        for i in range(0, IL - PD + 1, SD):
            for j in range(0, XL - PH + 1, SH):
                for k in range(0, T - PW + 1, SW):
                    n_total += 1
                    p = cube[i:i+PD, j:j+PH, k:k+PW]
                    present = np.abs(p).max(axis=2) > 0        # (PD, PH) trace presence
                    if not present.all():                      # any dead trace -> drop
                        n_incomplete += 1
                        continue
                    amax = float(np.abs(p).max())
                    if amax == 0:                              # fully dead (redundant guard)
                        n_dead += 1
                        continue
                    pn = (p.astype(np.float32)) / amax         # -> [-1, 1]
                    name = f"patch_{idx:05d}"
                    np.save(os.path.join(OUT, split, name + ".npy"), pn)
                    meta[name] = {"scale": amax, "shot": s,
                                  "il": i, "xl": j, "t": k, "split": split}
                    counts[split] += 1
                    idx += 1

    with open(META, "w") as f:
        json.dump(meta, f)

    train_shots = sorted(s for s, sp in split_of_shot.items() if sp == "train")
    val_shots = sorted(s for s, sp in split_of_shot.items() if sp == "val")
    test_shots = sorted(s for s, sp in split_of_shot.items() if sp == "test")

    print(f"cubes             : {len(cube_files)}  ({CUBES})")
    print(f"candidate patches : {n_total}")
    print(f"  dropped (incomplete / dead traces): {n_incomplete}")
    print(f"  dropped (fully dead)              : {n_dead}")
    print(f"kept patches      : {idx}")
    print(f"  train/val/test  : {counts['train']} / {counts['val']} / {counts['test']}")
    print(f"split BY SHOT (disjoint):")
    print(f"  train shots ({len(train_shots)}): {train_shots}")
    print(f"  val   shots ({len(val_shots)}): {val_shots}")
    print(f"  test  shots ({len(test_shots)}): {test_shots}")
    print(f"meta              : {META}")
    print(f"out               : {OUT}/<split>/")


if __name__ == "__main__":
    main()
