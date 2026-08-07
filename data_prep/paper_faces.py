"""
paper_faces.py — publication-style comparison figure (SeisDDIMCR-like) for the paper.

Reads the reconstructions saved by viz_faces.py (--mode recon) in eval_viz/npy/ and renders a
clean 4-row comparison into paper/figures/. Columns: Ground truth | Observed | DDPM | DDIM-250 |
DDIM+OAR | tempered. Rows:
  row 1  3-D cube
  row 2  crossline section (green box = the zoom window)
  row 3  zoomed detail of the box  (the professor's "see the difference without the residual")
  row 4  residual (pure/x1), under the method columns

Run (no GPU): conda run -n seisfusion python data_prep/paper_faces.py            # all 6
             conda run -n seisfusion python data_prep/paper_faces.py --only c3 random_50
"""
import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Ellipse

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
NPYDIR = os.path.join(ROOT, "eval_viz", "npy")
FIGDIR = os.path.join(ROOT, "paper", "figures")
sys.path.insert(0, HERE)
from plot3d import plot_cube

DS = {
    "c3": dict(eval_root="c3eval", test_dir="datasets3d/c3_iso/test", meta="datasets3d/c3_iso_meta.json"),
    "f3": dict(eval_root="eval", test_dir="datasets3d/iso/test", meta="datasets3d/iso_meta.json"),
}
METHODS = ["DDPM", "DDIM250U3", "DDIM250U3_OAR_w0.0", "DDIM250_USCALE0.25"]
MLABEL = {"DDPM": "DDPM", "DDIM250U3": "DDIM-250", "DDIM250U3_OAR_w0.0": "DDIM+OAR",
          "DDIM250_USCALE0.25": "tempered"}
PATTERNS = ["random_50", "random_80", "consec_w8"]
COLHDR = ["Ground truth", "Observed"] + [MLABEL[m] for m in METHODS]   # 6 column headers
ROWLBL = ["3-D cube", "section", "zoom", "residual"]
RES_AMP = 2.0                                                          # residual display gain (2 = amplified 2x for visibility)
BOXC = "#00d000"                                                        # zoom-box colour
RINGC = "#ffd400"                                                       # highlight-ring colour (where tempering wins)
RZOOM = (2.2, 8.5)                                                      # ring half-axes (crossline, time) on the zoom row
RRES = (3.2, 13.0)                                                      # ring half-axes on the residual row (full face)


def _cross_face(vol, idx):
    """Cube front-visible crossline section (crossline x time), displayed time-down."""
    return vol[idx, :, :].T


def _clean3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_ticklabels([])
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")


def _box_smooth(a, k=3):
    """Simple k x k box smoothing (numpy, no scipy) so the peak is a robust region, not one pixel."""
    if k <= 1:
        return a
    ap = np.pad(a, k // 2, mode="edge")
    out = np.zeros_like(a)
    for i in range(k):
        for j in range(k):
            out += ap[i:i + a.shape[0], j:j + a.shape[1]]
    return out / (k * k)


def _focus_window(gt, base, temp, mface, ht=64, wx=16, mt=14, mx=4, k=5):
    """Locate where turning tempering ON removes the most error vs the plain baseline, then return a
    zoom box centred there. Score = k-smoothed regional net improvement |GT-base| - |GT-temp|, but the
    chosen centre is required to be a genuine per-pixel win in the MISSING region and off the panel
    edges (margins mt, mx) so the ring is never clipped. Returns (t0, t1, x0, x1, tc, xc)."""
    rb, rt, miss = np.abs(gt - base), np.abs(gt - temp), (mface == 0)
    dsig = _box_smooth(rb, k) - _box_smooth(rt, k)              # regional net improvement (temp - base)
    H, W = gt.shape
    edge = np.zeros((H, W), bool); edge[mt:H - mt, mx:W - mx] = True
    cand = ((rb - rt) > 0) & miss & edge                       # centre must itself be a win, off the edges
    score = np.where(cand if cand.any() else (miss & edge), dsig, -np.inf)
    tc, xc = np.unravel_index(int(np.argmax(score)), score.shape)
    t0 = min(max(tc - ht // 2, 0), H - ht)
    x0 = min(max(xc - wx // 2, 0), W - wx)
    return t0, t0 + ht, x0, x0 + wx, tc, xc


def _ring(ax, cx, cy, rx, ry):
    """Open highlight ring (dark halo + gold) at data coords (cx, cy); axes 'upper' origin so cy = time."""
    ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, fill=False, edgecolor="black", lw=3.4, alpha=0.5, zorder=4))
    ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, fill=False, edgecolor=RINGC, lw=2.0, zorder=5))


def build(ds, patch, pattern):
    d = DS[ds]
    scale = json.load(open(os.path.join(ROOT, d["meta"])))[patch]["scale"]
    full = np.load(os.path.join(ROOT, d["test_dir"], patch + ".npy")) * scale
    obs = np.load(os.path.join(ROOT, d["eval_root"], pattern, "gt", patch + ".npy")) * scale
    mask = np.load(os.path.join(ROOT, d["eval_root"], pattern, "mask", patch + ".npy"))
    idx = full.shape[0] - 1                               # cube front face
    recons = {m: np.load(os.path.join(NPYDIR, f"{ds}_{patch}_{pattern}_{m}.npy")) * scale for m in METHODS}

    A = float(np.percentile(np.abs(full), 98))
    norm = Normalize(-A, A)                               # data + zoom scale
    rnorm = Normalize(-A / RES_AMP, A / RES_AMP)          # residual amplified for visibility

    cols = [full, obs] + [recons[m] for m in METHODS]    # 6 columns
    faces = [_cross_face(v, idx) for v in cols]
    mface = _cross_face(mask, idx)
    # zoom box + ring both centred where turning tempering ON removes the most error vs plain RePaint (tau=1)
    bi = 2 + METHODS.index("DDIM250U3")
    tj = 2 + METHODS.index("DDIM250_USCALE0.25")
    t0, t1, x0, x1, tc, xc = _focus_window(faces[0], faces[bi], faces[tj], mface)

    ncol = len(cols)
    xs = [0.050 + i * 0.157 for i in range(ncol)]
    w = 0.146
    Y = {"cube": 0.775, "face": 0.560, "zoom": 0.320, "res": 0.080}
    H = {"cube": 0.175, "face": 0.185, "zoom": 0.185, "res": 0.185}
    fig = plt.figure(figsize=(17.5, 13.2))

    # column headers (top) + row labels (left)
    for i, hdr in enumerate(COLHDR):
        fig.text(xs[i] + w / 2, 0.962, hdr, ha="center", va="bottom", fontsize=14)
    for lbl, k in zip(ROWLBL, ("cube", "face", "zoom", "res")):
        fig.text(0.014, Y[k] + H[k] / 2, lbl, ha="center", va="center", rotation=90,
                 fontsize=12.5, color="0.30")

    def _img(ax, arr, nrm=norm):
        ax.imshow(arr, cmap="seismic", norm=nrm, interpolation="bilinear", aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])

    # row 1: 3-D cubes (all 6)
    for i, vol in enumerate(cols):
        ax = fig.add_axes([xs[i], Y["cube"], w, H["cube"]], projection="3d")
        plot_cube(ax, vol, norm); _clean3d(ax)

    # row 2: crossline sections (all 6) + the zoom box
    for i, fc in enumerate(faces):
        ax = fig.add_axes([xs[i], Y["face"], w, H["face"]]); _img(ax, fc)
        ax.add_patch(plt.Rectangle((x0 - 0.5, t0 - 0.5), x1 - x0, t1 - t0,
                                   fill=False, edgecolor=BOXC, lw=1.8))

    # row 3: zoomed detail of the box (all 6) — coloured border ties it to the box; ring = the difference
    for i, fc in enumerate(faces):
        ax = fig.add_axes([xs[i], Y["zoom"], w, H["zoom"]]); _img(ax, fc[t0:t1, x0:x1])
        for s in ax.spines.values():
            s.set_color(BOXC); s.set_linewidth(2.0)
        _ring(ax, xc - x0, tc - t0, *RZOOM)

    # row 4: residual (amplified) under the method columns; same ring marks where tempering wins
    for j, m in enumerate(METHODS):
        i = j + 2
        ax = fig.add_axes([xs[i], Y["res"], w, H["res"]]); _img(ax, faces[0] - faces[i], rnorm)
        _ring(ax, xc, tc, *RRES)

    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, f"faces_{ds}_{pattern}.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs=2, metavar=("DS", "PATTERN"), default=None,
                    help="render just one, e.g. --only c3 random_50")
    args = ap.parse_args()
    patches = {"c3": "patch_11467", "f3": "patch_00003"}
    todo = [tuple(args.only)] if args.only else [(ds, p) for ds in DS for p in PATTERNS]
    for ds, pat in todo:
        build(ds, patches[ds], pat)


if __name__ == "__main__":
    main()
