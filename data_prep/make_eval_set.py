"""
Step 1.6 prep — build paired (masked-observation, mask) eval folders.

IMPORTANT (avoids GT leakage): reconstruction feeds gt_path[i] into the
condition branch (model2). Per the SeisFusion paper (Fig. 2, Sec. III-B),
that branch must see ONLY the KNOWN traces, never the missing-region GT. So
gt/ holds the MASKED OBSERVATION (full_gt * keep_mask, missing traces zeroed),
NOT the full ground truth. The full GT used for metrics is read separately
from datasets3d/iso/test/ by eval_metrics.py.

The reconstruct loader (reconstruct/datasets.py) pairs gt_path[i] with
mask_path[i] by SORTED filename and asserts equal counts, so each file gets
the same name in both folders:

    eval/<pattern>/gt/patch_XXXXX.npy      (MASKED observation = gt*keep_mask)
    eval/<pattern>/mask/patch_XXXXX.npy    (keep mask; 1=known, 0=missing)

Patterns (mask = 1 known, 0 missing; broadcast over time):
    consec_w8   : centered 8-crossline slab missing (deterministic)
    random_50   : ~50% random trace dropout (distinct per patch, seeded)
    random_80   : ~80% random trace dropout (distinct per patch, seeded)

Run (inside seisfusion env):
    conda run -n seisfusion python data_prep/make_eval_set.py --num 24
"""
import os
import glob
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
TEST = os.path.join(ROOT, "datasets3d", "iso", "test")

PD, PH, PW = 16, 32, 128          # (inline, crossline, time) — must match patches


def consec_mask(width=8):
    """Centered contiguous band of `width` crosslines missing (deterministic)."""
    m = np.ones((PD, PH, PW), dtype=np.float32)
    start = (PH - width) // 2
    m[:, start:start + width, :] = 0.0
    return m


def random_mask(missing_frac, rng):
    """Random trace dropout: zero `missing_frac` of (inline, crossline) positions."""
    m = np.ones((PD, PH, PW), dtype=np.float32)
    face = (rng.random((PD, PH)) > missing_frac).astype(np.float32)
    m[:] = face[:, :, None]
    return m


def build(pattern, gt_files, eval_root):
    gt_dir = os.path.join(eval_root, pattern, "gt")
    mask_dir = os.path.join(eval_root, pattern, "mask")
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    for i, f in enumerate(gt_files):
        name = os.path.basename(f)
        gt = np.load(f).astype(np.float32)                # full (normalized) test patch
        # distinct seed per (pattern, patch) for reproducible random masks
        rng = np.random.default_rng(abs(hash((pattern, name))) % (2**32))
        if pattern == "consec_w8":
            m = consec_mask(width=8)
        elif pattern == "consec_w16":
            m = consec_mask(width=16)
        elif pattern == "random_50":
            m = random_mask(0.50, rng)
        elif pattern == "random_80":
            m = random_mask(0.80, rng)
        else:
            raise ValueError(pattern)
        np.save(os.path.join(gt_dir, name), gt * m)       # MASKED observation (missing=0)
        np.save(os.path.join(mask_dir, name), m)          # keep mask (1=known)

    miss = np.mean([1.0 - np.load(os.path.join(mask_dir, os.path.basename(f))).mean()
                    for f in gt_files])
    print(f"{pattern:12s}: {len(gt_files)} patches  mean missing={miss*100:5.1f}%  -> {gt_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=24, help="test patches per pattern (ignored if --manifest)")
    ap.add_argument("--manifest", default=None,
                    help="JSON from select_patches.py; use exactly its patches (paired dev set)")
    ap.add_argument("--out_root", default="eval",
                    help="output root under repo (default 'eval'; use 'eval6' for the 6-patch dev set)")
    ap.add_argument("--test_dir", default=TEST,
                    help="source full-patch test dir (default F3 iso/test; "
                         "use datasets3d/c3_iso/test for SEG C3)")
    ap.add_argument("--patterns", nargs="+",
                    default=["consec_w8", "random_50", "random_80"])
    args = ap.parse_args()

    eval_root = os.path.join(ROOT, args.out_root)
    if args.manifest:
        man = json.load(open(args.manifest))
        names = [p["name"] for p in man["patches"]]
        gt_files = [os.path.join(args.test_dir, n + ".npy") for n in names]
        missing = [f for f in gt_files if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(f"manifest patch(es) not in test set: {missing[:3]}")
        print(f"using {len(gt_files)} patches from manifest {args.manifest} -> {eval_root}")
    else:
        gt_files = sorted(glob.glob(os.path.join(args.test_dir, "*.npy")))[:args.num]
        if not gt_files:
            raise FileNotFoundError(f"no test patches in {args.test_dir}")
        print(f"using {len(gt_files)} test patches (of "
              f"{len(glob.glob(os.path.join(args.test_dir, '*.npy')))}) -> {eval_root}")
    for p in args.patterns:
        build(p, gt_files, eval_root)
    print("set --max_len in the conf to <= patches per pattern")


if __name__ == "__main__":
    main()
