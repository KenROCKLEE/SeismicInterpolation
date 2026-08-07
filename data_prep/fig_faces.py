"""
fig_faces.py -- publication qualitative figure for Tempered Resampling.

C3 patch_11467, 50% random missing (seed 0). Columns: GT | observed | DDPM | DDIM-250 (tau=1) |
tempered (tau=0.25), as crossline sections; residual row under the three reconstructions. Tempered
gives the highest SNR and the faintest residual, beating even the 2500-NFE DDPM reference.

No GPU (reads eval_viz/npy). Run: conda run -n seisfusion python data_prep/fig_faces.py
Output: paper/figures/fig_faces.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT = "/media/motto/databox/jojo/Seismic_Interpolation"
PATCH, PAT = "patch_11467", "random_50"
gt = np.load(f"{ROOT}/datasets3d/c3_iso/test/{PATCH}.npy")
obs = np.load(f"{ROOT}/c3eval/{PAT}/gt/{PATCH}.npy")
mask = np.load(f"{ROOT}/c3eval/{PAT}/mask/{PATCH}.npy")
rec = lambda m: np.load(f"{ROOT}/eval_viz/npy/c3_{PATCH}_{PAT}_{m}.npy")
face = lambda v: v[v.shape[0] - 1, :, :].T


def snr(r):
    mm = mask < 0.5
    return 10 * np.log10(np.sum(gt[mm] ** 2) / np.sum((gt[mm] - r[mm]) ** 2))


ddpm, ddim, temp = rec("DDPM"), rec("DDIM250U3"), rec("DDIM250_USCALE0.25")
A = float(np.percentile(np.abs(gt), 99)); norm = Normalize(-A, A)

top = [("(a) ground truth", gt), ("(b) observed", obs),
       (f"(c) DDPM  ({snr(ddpm):.1f} dB)", ddpm),
       (f"(d) DDIM-250  ({snr(ddim):.1f} dB)", ddim),
       (f"(e) tempered  ({snr(temp):.1f} dB)", temp)]
resid = [("(f)", ddpm), ("(g)", ddim), ("(h)", temp)]     # residuals under cols 2,3,4

fig, axes = plt.subplots(2, 5, figsize=(13.6, 5.4),
                         gridspec_kw=dict(height_ratios=[1, 1], hspace=0.18, wspace=0.06))
for j, (t, vol) in enumerate(top):
    ax = axes[0, j]
    ax.imshow(face(vol), cmap="seismic", norm=norm, aspect="auto", interpolation="bilinear")
    ax.set_title(t, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("crossline", fontsize=8)
axes[0, 0].set_ylabel("time", fontsize=10)
axes[1, 0].axis("off"); axes[1, 1].axis("off")
for k, (cap, vol) in enumerate(resid):
    ax = axes[1, k + 2]
    ax.imshow(face(gt) - face(vol), cmap="seismic", norm=norm, aspect="auto", interpolation="bilinear")
    ax.set_title(cap + " residual", fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("crossline", fontsize=8)
axes[1, 2].set_ylabel("time", fontsize=10)
fig.savefig(f"{ROOT}/paper/figures/fig_faces.png", dpi=200, bbox_inches="tight")
print("saved fig_faces.png | DDPM %.2f  DDIM %.2f  tempered %.2f" % (snr(ddpm), snr(ddim), snr(temp)))
