"""
oar_schematic.py -- method schematic (Fig. 1) for the OAR paper.

Renders the Observability-Adaptive Resampling weight construction on an illustrative trace
mask, faithful to SeisFusion/reconstruct/gaussian_diffusion.py::_observability_weight:

    d(x)          = Euclidean distance to the nearest OBSERVED (known) trace  (EDT of the gap)
    w(x)          = wmin + (1 - wmin) * clip(d/dref, 0, 1)**gamma      in [wmin, 1]
    resample jump : beta_eff = beta * w    (per-voxel re-noise magnitude in RePaint's _undo)

Panels: (a) trace mask, (b) distance field d, (c) weight w, (d) the beta_eff/beta = w profile
across the gap (uniform RePaint vs OAR at two wmin).

No GPU. Run:  conda run -n seisfusion python data_prep/oar_schematic.py
Output:       paper/figures/fig_oar_schematic.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize, ListedColormap
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
FIGDIR = os.path.join(ROOT, "paper", "figures")

D, H = 16, 32                 # (inline, crossline) trace face -- matches the 16x32x128 patch
GAP = slice(12, 20)           # a consecutive gap of 8 missing crosslines (clearest gradient)
WMIN, GAMMA, DREF = 0.5, 1.0, 4.0


def observability(face, wmin, gamma, dref):
    """Mirror of _observability_weight on a 2D (D,H) known-trace face (True = known)."""
    d = distance_transform_edt(~face).astype(np.float32)      # 0 at known, grows into the gap
    wn = np.clip(d / max(dref, 1e-6), 0.0, 1.0) ** gamma
    return d, wmin + (1.0 - wmin) * wn


def main():
    face = np.ones((D, H), dtype=bool)      # True = known / observed
    face[:, GAP] = False                    # a consecutive missing band
    d, w = observability(face, WMIN, GAMMA, DREF)

    fig = plt.figure(figsize=(13.6, 3.5))
    gs = fig.add_gridspec(1, 4, wspace=0.42, left=0.035, right=0.985, bottom=0.17, top=0.86)

    # (a) trace mask -------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    cmap_mask = ListedColormap(["#c62828", "#e8e8e8"])        # 0 = missing (red), 1 = known (grey)
    ax.imshow(face.astype(int), cmap=cmap_mask, vmin=0, vmax=1, aspect="auto",
              interpolation="nearest")
    ax.set_title("(a) trace mask", fontsize=11)
    ax.set_xlabel("crossline"); ax.set_ylabel("inline")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(handles=[mpatches.Patch(color="#e8e8e8", label="observed"),
                       mpatches.Patch(color="#c62828", label="missing")],
              fontsize=7.5, loc="upper right", framealpha=0.95, handlelength=1.1)

    # (b) distance-to-observed field --------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(d, cmap="viridis", aspect="auto", interpolation="nearest")
    ax.set_title(r"(b) distance to observed $d(x)$", fontsize=11)
    ax.set_xlabel("crossline"); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (c) observability weight --------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(w, cmap="magma", norm=Normalize(WMIN, 1.0), aspect="auto",
                   interpolation="nearest")
    ax.set_title(r"(c) resample weight $w(x)$", fontsize=11)
    ax.set_xlabel("crossline"); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (d) re-noise profile beta_eff/beta = w across the gap ---------------------------
    ax = fig.add_subplot(gs[0, 3])
    xline = np.arange(H)
    ax.axvspan(GAP.start - 0.5, GAP.stop - 0.5, color="0.9", label="missing gap")
    ax.axhline(1.0, ls="--", color="k", lw=1.3, label="uniform (RePaint)")
    for wmin, col in [(0.5, "C0"), (0.0, "C1")]:
        _, ww = observability(face, wmin, GAMMA, DREF)
        ax.plot(xline, ww[D // 2], color=col, lw=2.0, label=fr"OAR $w_{{\min}}={wmin}$")
    ax.set_title(r"(d) re-noise $\beta_{\mathrm{eff}}/\beta = w$", fontsize=11)
    ax.set_xlabel("crossline"); ax.set_ylabel(r"$\beta_{\mathrm{eff}}/\beta$")
    ax.set_ylim(-0.05, 1.18); ax.set_xlim(0, H - 1)
    ax.legend(fontsize=7.3, loc="lower center", framealpha=0.95, ncol=1)

    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "fig_oar_schematic.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved %s | w in [%.3f, %.3f], d_max = %.1f" %
          (out, float(w.min()), float(w.max()), float(d.max())))


if __name__ == "__main__":
    main()
