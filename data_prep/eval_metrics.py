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
import csv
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
    # full-patch SNR (SeisDDIMCR Eq. 27 style, over ALL voxels): the pinned known
    # region is ~exact so this is inflated -> directly comparable to their table.
    out["snr_full"] = 10.0 * np.log10(float(np.sum(gt_r ** 2)) / (float(np.sum(diff ** 2)) + 1e-12))
    drange = float(gt_r.max() - gt_r.min())
    out["psnr_db"] = 10.0 * np.log10(drange ** 2 / (mse + 1e-12))
    # SSIM: full-volume scalar (kept, conservative-high) + missing-region-only mean.
    # ssim_miss averages the per-voxel SSIM map over the missing region only, so the
    # exact (pinned) known region can't inflate it -> patterns become comparable.
    mssim, smap = ssim(gt_r, rec_r, data_range=drange, full=True)
    out["ssim"] = float(mssim)
    out["ssim_miss"] = float(smap[miss].mean()) if miss.any() else float(mssim)
    # known-region fidelity check (should be ~0)
    out["known_max_abs_err"] = float(np.max(np.abs(diff[known]))) if known.any() else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="consec_w8")
    ap.add_argument("--log_dir", default=DEFAULT_LOG)
    ap.add_argument("--eval_root", default="eval",
                    help="root holding <pattern>/mask (default 'eval'; use 'eval6' for the dev set)")
    ap.add_argument("--csv", default=None,
                    help="if set, write one row per patch to this CSV (for paired analysis)")
    ap.add_argument("--meta", default=META,
                    help="patch meta json for de-norm scales (default F3 iso_meta.json; "
                         "use datasets3d/c3_iso_meta.json for SEG C3)")
    ap.add_argument("--test_dir", default=TEST,
                    help="full-GT reference patches (default F3 iso/test; "
                         "use datasets3d/c3_iso/test for SEG C3)")
    args = ap.parse_args()

    meta = json.load(open(args.meta))
    mask_dir = os.path.join(ROOT, args.eval_root, args.pattern, "mask")
    recs = sorted(glob.glob(os.path.join(args.log_dir, "*.npy")))
    if not recs:
        raise FileNotFoundError(f"no reconstructions in {args.log_dir} "
                                f"(run reconstruction.py first; it writes to SeisFusion/log/)")

    rows = []
    names = []
    gt_absmax = 0.0
    for r in recs:
        name = os.path.basename(r)
        key = name[:-4]
        if key not in meta:
            print(f"skip {name}: not in iso_meta.json")
            continue
        scale = meta[key]["scale"]
        rec = np.load(r).astype(np.float32)
        gt = np.load(os.path.join(args.test_dir, name)).astype(np.float32)   # FULL GT reference
        mask = np.load(os.path.join(mask_dir, name)).astype(np.float32)
        gt_r, rec_r = gt * scale, rec * scale
        rows.append(metrics_one(gt_r, rec_r, mask))
        gt_absmax = max(gt_absmax, float(np.max(np.abs(gt_r))))
        names.append(key)

    if not rows:
        print("no matched patches"); return

    keys = ["mse", "snr_db", "snr_full", "psnr_db", "ssim", "ssim_miss", "known_max_abs_err"]
    agg = {k: np.array([row[k] for row in rows]) for k in keys}
    print(f"\npattern: {args.pattern}   patches: {len(rows)}   (metrics on MISSING region)")
    print("-" * 52)
    for k in keys:
        print(f"  {k:18s}: {agg[k].mean():12.5g}  +/- {agg[k].std():.3g}")
    kmax = agg['known_max_abs_err'].max()
    print("-" * 52)
    # HARD data-consistency gate: the final projection (reconstruction.py:166,
    # gt*mask + sample*(1-mask)) must preserve recorded traces EXACTLY. kmax should be ~0;
    # anything above float noise means the projection is broken -> fail loudly, refuse metrics.
    tol = 1e-6 * gt_absmax + 1e-9
    if kmax > tol:
        worst = names[int(np.argmax(agg['known_max_abs_err']))]
        raise RuntimeError(
            f"HARD-CONSISTENCY VIOLATION on '{args.pattern}': known-region max|err|={kmax:.3g} "
            f"> tol={tol:.3g} (worst patch {worst}). Recorded traces are not preserved exactly; "
            f"refusing to report metrics.")
    print(f"  known-region fidelity: max|err| = {kmax:.3g}  (tol {tol:.1g})  OK — recorded traces exact")

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pattern", "patch"] + keys)
            for nm, row in zip(names, rows):
                w.writerow([args.pattern, nm] + [row[k] for k in keys])
        print(f"  wrote per-patch CSV -> {args.csv}")


if __name__ == "__main__":
    main()
