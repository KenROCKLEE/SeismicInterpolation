"""
Plot the SEG C3 (dual-64, best-6) sampler NFE-vs-quality frontier from the
eval_results/c3_dual64_best6_*.csv files: DPM-Solver++ (order 1 & 2, lambda-uniform
step sweep) vs the DDIM / DDIMU3 / DDPM reference samplers, on SNR_miss and
ssim_miss, per missing pattern. Read-only over the CSVs; writes one PNG.

Run:
    conda run -n seisfusion python data_prep/plot_sampler_frontier.py
"""
import os
import csv
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "eval_results")
OUT = os.path.join(ROOT, "presentation", "figs", "sampler_frontier_c3.png")

# actual NFE (DPM-Solver++ lambda grid collides at the flat high-noise end -> < label)
NFE = {"DDPM": 2500, "DDIM": 20, "DDIMU3": 60,
       "DPMPP1_10L": 9, "DPMPP1_20L": 16, "DPMPP1_30L": 24, "DPMPP1_50L": 38, "DPMPP1_100L": 69,
       "DPMPP2_10L": 9, "DPMPP2_20L": 16, "DPMPP2_30L": 24, "DPMPP2_50L": 38, "DPMPP2_100L": 69}
DPMPP1 = ["DPMPP1_10L", "DPMPP1_20L", "DPMPP1_30L", "DPMPP1_50L", "DPMPP1_100L"]
DPMPP2 = ["DPMPP2_10L", "DPMPP2_20L", "DPMPP2_30L", "DPMPP2_50L", "DPMPP2_100L"]
REFS = ["DDIM", "DDIMU3", "DDPM"]
PATS = ["consec_w8", "random_50", "random_80"]
TITLES = {"consec_w8": "Consecutive (25%)", "random_50": "Random 50%", "random_80": "Random 80%"}


def load(m):
    f = os.path.join(RES, f"c3_dual64_best6_{m}.csv")
    rows = list(csv.DictReader(open(f)))
    byp = collections.defaultdict(list)
    for r in rows:
        byp[r["pattern"]].append(r)
    return {p: (np.mean([float(r["snr_db"]) for r in byp[p]]),
                np.mean([float(r["ssim_miss"]) for r in byp[p]])) for p in PATS}


def main():
    data = {m: load(m) for m in DPMPP1 + DPMPP2 + REFS}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for j, p in enumerate(PATS):
        for i, mi in enumerate((0, 1)):     # 0=SNR_miss, 1=ssim_miss
            ax = axes[i, j]
            ax.plot([NFE[m] for m in DPMPP1], [data[m][p][mi] for m in DPMPP1],
                    "o-", color="C0", label="DPM-Solver++ ord-1")
            ax.plot([NFE[m] for m in DPMPP2], [data[m][p][mi] for m in DPMPP2],
                    "s-", color="C1", label="DPM-Solver++ ord-2")
            for rf, mk, c in zip(REFS, ["*", "D", "^"], ["C2", "C3", "C4"]):
                ax.scatter([NFE[rf]], [data[rf][p][mi]], marker=mk, s=95, color=c,
                           zorder=5, label=rf)
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(TITLES[p])
            if j == 0:
                ax.set_ylabel("SNR_miss (dB)" if mi == 0 else "ssim_miss")
            if i == 1:
                ax.set_xlabel("NFE (log scale)")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.suptitle("SEG C3 (dual-64, best-6): sampler NFE vs quality under hard consistency "
                 "(known-region err = 0 for all)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=130)
    print("saved", OUT)


if __name__ == "__main__":
    main()
