"""
Step-1 detail figure: how the SEG-Y file becomes a 3D numpy cube.
Standalone (does NOT touch the Codex-made concept_*.png).
Run:  python presentation/make_segy_fig.py   ->  presentation/figs/concept_segy.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.realpath(__file__))
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
BLUE, GREEN, GRAY, RED = "#1565c0", "#2e7d32", "#9e9e9e", "#c62828"


def arrow(ax, p, q, color="#333", lw=2.2, style="-|>", mut=18):
    ax.annotate("", xy=q, xytext=p,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, mutation_scale=mut,
                                shrinkA=0, shrinkB=0))


def card(ax, cx, cy, w, h, fc, ec):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                 boxstyle="round,pad=0.0,rounding_size=0.08", fc=fc, ec=ec, lw=1.6, zorder=3))


fig, ax = plt.subplots(figsize=(12, 5.4))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")
ax.set_title("Step 1 — from the SEG-Y file to a 3D array (scatter traces by their inline/crossline headers)",
             fontsize=13.5, color=BLUE, fontweight="bold", pad=10)

# ---------------- LEFT: list of traces ----------------
ax.text(2.0, 5.55, "SEG-Y = a list of traces\n(not a cube)", ha="center", va="center",
        fontsize=12, color=BLUE, fontweight="bold")
rows = [("100", "300"), ("100", "301"), ("101", "300")]
for k, (i, j) in enumerate(rows):
    y = 4.35 - k * 0.92
    card(ax, 2.0, y, 3.2, 0.74, "#e3f2fd", BLUE)
    ax.text(2.0, y + 0.12, f"trace  •  inline={i}, crossline={j}", ha="center", va="center", fontsize=10)
    ax.text(2.0, y - 0.18, "462 time samples (int16)", ha="center", va="center", fontsize=8.5, color="#555")
ax.text(2.0, 4.35 - 3 * 0.92 + 0.05, "…  (600,515 traces)", ha="center", va="center", fontsize=10, color="#555")

# ---------------- MIDDLE: scatter arrow ----------------
arrow(ax, (3.75, 3.0), (5.35, 3.0), color="#333", lw=2.6)
ax.text(4.55, 3.45, "scatter to cell\n[inline, crossline]", ha="center", va="bottom",
        fontsize=10.5, color="#333")

# ---------------- RIGHT: inline x crossline grid ----------------
gx0, gy0, cell, ncol, nrow = 5.7, 1.7, 0.46, 7, 5
rng = np.random.default_rng(3)
empty = {(0, 6), (3, 0), (4, 5)}                 # a few "never recorded" cells
for r in range(nrow):
    for c in range(ncol):
        miss = (r, c) in empty
        ax.add_patch(Rectangle((gx0 + c * cell, gy0 + r * cell), cell * 0.92, cell * 0.92,
                     fc=("white" if miss else "#90caf9"),
                     ec=(RED if miss else "#1565c0"), lw=(1.6 if miss else 0.8), zorder=2))
gxw = ncol * cell
ax.text(gx0 + gxw / 2, gy0 + nrow * cell + 0.32, "inline × crossline grid\n651 × 951 cells",
        ha="center", va="bottom", fontsize=11, color=BLUE, fontweight="bold")
ax.text(gx0 + gxw / 2, gy0 - 0.30, "white = ≈3% never recorded → left 0", ha="center", va="top",
        fontsize=9.5, color=RED)

# one cell -> time column
hr, hc = 2, 3
ax.add_patch(Rectangle((gx0 + hc * cell, gy0 + hr * cell), cell * 0.92, cell * 0.92,
             fc="#ffcc80", ec="#ef6c00", lw=2, zorder=4))
cxp = gx0 + hc * cell + cell / 2
arrow(ax, (gx0 + gxw + 0.05, gy0 + hr * cell + cell / 2), (10.9, gy0 + hr * cell + cell / 2),
      color="#ef6c00", lw=2)
# time bar
tb_x, tb_y, tb_w, tb_h = 11.1, 1.2, 0.55, 3.2
ax.add_patch(Rectangle((tb_x, tb_y), tb_w, tb_h, fc="#ffe0b2", ec="#ef6c00", lw=1.6, zorder=3))
ax.text(tb_x + tb_w / 2, tb_y + tb_h + 0.12, "each cell =\na full time column",
        ha="center", va="bottom", fontsize=9.5, color="#ef6c00")
ax.text(tb_x + tb_w / 2, tb_y - 0.18, "time\n(462)", ha="center", va="top", fontsize=9, color="#ef6c00")

# ---------------- bottom caption ----------------
ax.text(6.5, 0.35,
        "int16 → float32 (signed amplitudes)   •   no filtering / denoising (this raw volume is the ground truth)"
        "   •   result: f3_cube.npy  (inline, crossline, time) = (651, 951, 462)",
        ha="center", va="center", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", fc="#f5f5f5", ec=GRAY, lw=1))

fig.savefig(os.path.join(OUT, "concept_segy.png"), dpi=200, bbox_inches="tight")
print("saved", os.path.join(OUT, "concept_segy.png"))
