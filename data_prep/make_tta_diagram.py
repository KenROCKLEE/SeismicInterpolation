"""Conceptual diagram: Full supervision (normal) vs Test-Time Adaptation (ours).
Renders presentation/figs/tta_vs_normal.png (drop-in for the Marp deck, blue house style)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, DARK, GRAY = "#1565c0", "#263238", "#b0bec5"
RED, GREEN, LBLUE, AMBER = "#c62828", "#2e7d32", "#e3f2fd", "#f9a825"

fig, ax = plt.subplots(figsize=(13.4, 7.0))
ax.set_xlim(0, 13.4); ax.set_ylim(0, 7.0); ax.axis("off")


def seis(cx, cy, w, h, present, hidden=None):
    hidden = hidden or []
    ax.add_patch(mp.Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec=DARK, lw=1.4, zorder=2))
    xs = np.linspace(cx - w / 2 + 0.05, cx + w / 2 - 0.05, len(present))
    for i, (x, p) in enumerate(zip(xs, present)):
        y0, y1 = cy - h / 2 + 0.05, cy + h / 2 - 0.05
        if i in hidden:
            ax.plot([x, x], [y0, y1], color=AMBER, lw=1.6, ls=(0, (1, 1)), zorder=3)
        elif p:
            ax.plot([x, x], [y0, y1], color=DARK, lw=1.3, zorder=3)
        else:
            ax.plot([x, x], [y0, y1], color=GRAY, lw=1.2, ls=(0, (1, 1.5)), alpha=0.6, zorder=3)


def box(cx, cy, w, h, text, fc=LBLUE, ec=BLUE, fs=9.5, bold=True, tc=DARK):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                 boxstyle="round,pad=0.02,rounding_size=0.10", fc=fc, ec=ec, lw=1.5, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", zorder=3)


def arrow(x1, y1, x2, y2, color=DARK, lw=1.7):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=14, lw=lw, color=color, zorder=1))


def cap(cx, cy, text):
    ax.text(cx, cy, text, ha="center", va="center", fontsize=8.4, color=DARK)


ax.plot([6.7, 6.7], [0.35, 6.25], color=GRAY, lw=1, ls="--")
ax.text(3.35, 6.72, "Full supervision  (normal training)", ha="center", fontsize=12.5, color=BLUE, fontweight="bold")
ax.text(10.05, 6.72, "Test-time adaptation  (ours)", ha="center", fontsize=12.5, color=BLUE, fontweight="bold")

# ---------- LEFT: full supervision ----------
cap(3.35, 6.18, "Complete training patch  (every trace's value known)")
seis(3.35, 5.35, 2.3, 0.85, [1] * 14)
arrow(3.35, 4.9, 3.35, 4.48)
box(3.35, 4.1, 2.6, 0.62, "Diffusion model")
arrow(3.35, 3.77, 3.35, 3.4)
cap(3.35, 2.95, "learns to predict every trace —\nneeds the TRUE values of the missing ones")
box(3.35, 1.35, 4.7, 0.85, "✗  Impossible on a real survey\nmissing traces were never recorded",
    fc="#ffebee", ec=RED, fs=9.5)

# ---------- RIGHT: TTA ----------
obs = [1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1]
cap(10.05, 6.18, "New survey — recorded traces only  (gaps = missing; positions known)")
seis(10.05, 5.35, 2.3, 0.85, obs)
arrow(10.05, 4.9, 10.05, 4.62)

# container: the self-supervised adaptation step
ax.add_patch(FancyBboxPatch((7.55, 2.95), 5.0, 1.62, boxstyle="round,pad=0.02,rounding_size=0.10",
             fc="#f6f8f9", ec=GRAY, lw=1.3, zorder=1))
ax.text(10.05, 4.35, "Self-supervised adaptation  —  no labels", ha="center",
        fontsize=9.2, color=GREEN, fontweight="bold", zorder=3)
seis(8.7, 3.55, 1.5, 0.62, obs, hidden=[1, 5, 10])
cap(8.7, 3.06, "hide some\nrecorded traces")
arrow(9.5, 3.55, 10.2, 3.55, color=GREEN)
box(11.35, 3.55, 1.9, 0.55, "Diffusion model", fs=8.8)
# self-loop: predict the hidden traces
ax.annotate("", xy=(10.78, 3.9), xytext=(11.55, 3.9),
            arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.9", color=GREEN, lw=1.5))
ax.text(11.15, 3.12, "predict the hidden ones", ha="center", fontsize=7.6, color=GREEN, style="italic")

arrow(10.05, 2.95, 10.05, 2.6)
box(10.05, 2.25, 3.5, 0.6, "reconstruct the gaps\n(recorded traces kept exact)", fs=9)
box(10.05, 1.15, 4.7, 0.8, "✓  Deployable on any real survey\nuses only recorded traces — no labels",
    fc="#e8f5e9", ec=GREEN, fs=9.5)

os.makedirs("presentation/figs", exist_ok=True)
plt.savefig("presentation/figs/tta_vs_normal.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved presentation/figs/tta_vs_normal.png")
