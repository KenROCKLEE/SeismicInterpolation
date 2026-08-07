"""
oar_field_stats.py -- how much does the OAR observability weight actually VARY in space?

For each dataset/pattern it loads the real 24-patch eval masks, recomputes the OAR weight
w(i,j) = wmin + (1-wmin)*clip(d/dref,0,1)**gamma over MISSING voxels (mirrors
reconstruct/gaussian_diffusion._observability_weight), and reports mean/std + a histogram.
This is the read-only evidence for the "is OAR spatial or just a uniform re-noise cut?"
question: if w is ~constant on a pattern, OAR there == uniform_scaled(c = mean_w).

Read-only. Run:  conda run -n seisfusion python data_prep/oar_field_stats.py
Output: a printed table + eval_viz/oar_field_stats.png
"""
import os
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
DS = [("C3", "c3eval"), ("F3", "eval")]
PATTERNS = ["random_50", "random_80", "consec_w8"]


def wfield(mask, wmin, gamma, dref):
    """w over the (D,H) trace face + the missing-face bool. mask (D,H,W), time=axis 2, 1=known."""
    face = (mask > 0.5).any(axis=2)                       # (D,H) known-anywhere-in-time
    d = distance_transform_edt(~face).astype(np.float32)  # 0 at known, grows into the gap
    wn = np.clip(d / max(dref, 1e-6), 0.0, 1.0) ** gamma
    return wmin + (1 - wmin) * wn, ~face


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wmin", type=float, default=0.0)    # headline (most aggressive) config
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--dref", type=float, default=4.0)
    args = ap.parse_args()

    print(f"\nOAR observability weight over MISSING voxels  "
          f"(wmin={args.wmin}, gamma={args.gamma}, dref={args.dref})")
    print(f"{'ds':3s} {'pattern':10s} {'miss%':>6} {'mean_w':>7} {'std_w':>6} {'min':>5} {'max':>5} "
          f"{'%@floor':>8}   (std~0 => OAR == uniform_scaled here)")
    fig, axes = plt.subplots(len(DS), len(PATTERNS), figsize=(11, 6), sharex=True)
    for r, (ds, er) in enumerate(DS):
        for c, pat in enumerate(PATTERNS):
            vals, missf = [], []
            for mp in sorted(glob.glob(os.path.join(ROOT, er, pat, "mask", "*.npy"))):
                w, miss = wfield(np.load(mp), args.wmin, args.gamma, args.dref)
                vals.append(w[miss]); missf.append(float(miss.mean()))
            v = np.concatenate(vals)
            floor = 100.0 * np.mean(np.isclose(v, v.min()))
            print(f"{ds:3s} {pat:10s} {100*np.mean(missf):>6.1f} {v.mean():>7.3f} {v.std():>6.3f} "
                  f"{v.min():>5.2f} {v.max():>5.2f} {floor:>7.0f}%")
            ax = axes[r, c]
            ax.hist(v, bins=np.linspace(args.wmin, 1.0, 26), color="#3667a6")
            ax.set_title(f"{ds} {pat}\nmean={v.mean():.2f}  std={v.std():.2f}", fontsize=9)
            ax.set_yticks([])
            if r == len(DS) - 1:
                ax.set_xlabel("w (re-noise fraction)")
    fig.suptitle(f"OAR observability weight over missing voxels "
                 f"(wmin={args.wmin}, dref={args.dref})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(ROOT, "eval_viz", "oar_field_stats.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"\nsaved histogram -> {out}")


if __name__ == "__main__":
    main()
