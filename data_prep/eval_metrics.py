"""
Step 1.6 — evaluate reconstructions against ground truth.

The reconstruction is conditioned on the MASKED observation (eval/<p>/gt), so
the metrics reference here is the FULL ground-truth patch from
datasets3d/iso/test/ (NOT eval/<p>/gt, which has the missing traces zeroed).

reconstruction.py saves the blended output (gt*mask + sample*(1-mask)) in the
normalized [-1,1] space to SeisFusion/log/<patch>.npy. This script:
  - de-normalizes GT and reconstruction with the per-patch scale in iso_meta.json
    (honest, real-amplitude metrics),
  - reports MSE / SNR / PSNR / SSIM on the MISSING region (where mask==0) — the
    only region the model actually predicts,
  - confirms KNOWN-region error ≈ 0 (the hard-consistency blend must preserve
    known traces exactly).

Run (inside seisfusion env):
    conda run -n seisfusion python data_prep/eval_metrics.py --pattern consec_w8
"""
import os
import glob
import json
import argparse
import numpy as np
from skimage.metrics import structural_similarity as ssim

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
META = os.path.join(ROOT, "datasets3d", "iso_meta.json")
TEST = os.path.join(ROOT, "datasets3d", "iso", "test")   # full GT reference (NOT the masked eval/gt)
DEFAULT_LOG = os.path.join(ROOT, "SeisFusion", "log")


def metrics_one(gt_r, rec_r, mask):
    miss = mask == 0
    known = mask == 1
    out = {}
    diff = rec_r - gt_r

    # missing-region (the meaningful numbers)
    mse = float(np.mean(diff[miss] ** 2))
    sig = float(np.sum(gt_r[miss] ** 2))
    err = float(np.sum(diff[miss] ** 2))
    out["mse"] = mse
    out["snr_db"] = 10.0 * np.log10(sig / (err + 1e-12))
    drange = float(gt_r.max() - gt_r.min())
    out["psnr_db"] = 10.0 * np.log10(drange ** 2 / (mse + 1e-12))
    # SSIM over the full volume (known region is exact, so this is conservative-high)
    out["ssim"] = float(ssim(gt_r, rec_r, data_range=drange))
    # known-region fidelity check (should be ~0)
    out["known_max_abs_err"] = float(np.max(np.abs(diff[known]))) if known.any() else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="consec_w8")
    ap.add_argument("--log_dir", default=DEFAULT_LOG)
    args = ap.parse_args()

    meta = json.load(open(META))
    mask_dir = os.path.join(ROOT, "eval", args.pattern, "mask")
    recs = sorted(glob.glob(os.path.join(args.log_dir, "*.npy")))
    if not recs:
        raise FileNotFoundError(f"no reconstructions in {args.log_dir} "
                                f"(run reconstruction.py first; it writes to SeisFusion/log/)")

    rows = []
    for r in recs:
        name = os.path.basename(r)
        key = name[:-4]
        if key not in meta:
            print(f"skip {name}: not in iso_meta.json")
            continue
        scale = meta[key]["scale"]
        rec = np.load(r).astype(np.float32)
        gt = np.load(os.path.join(TEST, name)).astype(np.float32)   # FULL GT reference
        mask = np.load(os.path.join(mask_dir, name)).astype(np.float32)
        rows.append(metrics_one(gt * scale, rec * scale, mask))

    if not rows:
        print("no matched patches"); return

    keys = ["mse", "snr_db", "psnr_db", "ssim", "known_max_abs_err"]
    agg = {k: np.array([row[k] for row in rows]) for k in keys}
    print(f"\npattern: {args.pattern}   patches: {len(rows)}   (metrics on MISSING region)")
    print("-" * 52)
    for k in keys:
        print(f"  {k:18s}: {agg[k].mean():12.5g}  +/- {agg[k].std():.3g}")
    kmax = agg['known_max_abs_err'].max()
    print("-" * 52)
    print(f"  known-region fidelity: max|err| over all patches = {kmax:.3g} "
          f"({'OK (~0)' if kmax < 1e-3 * (1 + abs(kmax)) else 'WARN: not ~0'})")


if __name__ == "__main__":
    main()
