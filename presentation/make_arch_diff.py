"""Dual (condition_U) vs Single (concat_U) architecture diagram for the progress deck.
Standalone -> presentation/figs/arch_dual_vs_single.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.realpath(__file__))
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
BLUE, GREEN, ORANGE, GRAY, RED = "#1565c0", "#2e7d32", "#ef6c00", "#9e9e9e", "#c62828"


def arrow(ax, p, q, c="#333", lw=2.0):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=16))


def box(ax, cx, cy, w, h, fc, ec, text, fs=11, bold=False):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                 boxstyle="round,pad=0.0,rounding_size=0.08", fc=fc, ec=ec, lw=1.8, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            fontweight=("bold" if bold else "normal"), zorder=4)


fig, ax = plt.subplots(figsize=(12, 5.6))
ax.set_xlim(0, 12.6); ax.set_ylim(0, 6.4); ax.axis("off")

# divider
ax.plot([6.3, 6.3], [0.2, 6.0], color=GRAY, lw=1.2, ls=(0, (4, 4)))

# ---------------- LEFT: DUAL ----------------
ax.text(3.0, 6.05, "DUAL — condition_U  (baseline)", ha="center", fontsize=13,
        color=BLUE, fontweight="bold")
box(ax, 0.95, 4.5, 1.7, 0.7, "#e3f2fd", BLUE, "noisy  $x_t$", 10)
box(ax, 0.95, 2.5, 1.7, 0.7, "#e8f5e9", GREEN, "condition\n(observed)", 9)
box(ax, 3.1, 4.5, 1.7, 0.9, "#bbdefb", BLUE, "U-Net ①", 12, bold=True)
box(ax, 3.1, 2.5, 1.7, 0.9, "#c8e6c9", GREEN, "U-Net ②", 12, bold=True)
arrow(ax, (1.8, 4.5), (2.25, 4.5), BLUE)
arrow(ax, (1.8, 2.5), (2.25, 2.5), GREEN)
box(ax, 5.1, 3.5, 1.2, 0.85, "#ffe0b2", ORANGE, "blend\n$\\gamma·①{+}(1{-}\\gamma)·②$", 8.5)
arrow(ax, (3.95, 4.5), (4.5, 3.75), BLUE)
arrow(ax, (3.95, 2.5), (4.5, 3.25), GREEN)
arrow(ax, (5.7, 3.5), (6.05, 3.5), "#333")
ax.text(6.02, 3.5, "$\\epsilon$", ha="left", va="center", fontsize=13, fontweight="bold")
ax.text(3.0, 1.35, "TWO full 3D U-Nets", ha="center", fontsize=11, color=BLUE, fontweight="bold")
ax.text(3.0, 0.85, "228M params (64ch)  ·  ~2× memory", ha="center", fontsize=10, color="#555")

# ---------------- RIGHT: SINGLE ----------------
ax.text(9.5, 6.05, "SINGLE — concat_U  (new)", ha="center", fontsize=13,
        color=RED, fontweight="bold")
box(ax, 7.35, 5.05, 1.5, 0.55, "#e3f2fd", BLUE, "$x_t$", 10)
box(ax, 7.35, 4.35, 1.5, 0.55, "#e8f5e9", GREEN, "observed", 9)
box(ax, 7.35, 3.65, 1.5, 0.55, "#f3e5f5", "#6a1b9a", "mask", 9)
box(ax, 9.15, 4.35, 1.15, 1.9, "#eeeeee", "#616161", "concat\n(3 ch)", 10)
for yy in (5.05, 4.35, 3.65):
    arrow(ax, (8.1, yy), (8.6, 4.35 + (yy - 4.35) * 0.35), "#777", 1.6)
box(ax, 11.0, 4.35, 1.4, 1.15, "#ffcdd2", RED, "ONE\nU-Net", 12, bold=True)
arrow(ax, (9.73, 4.35), (10.3, 4.35), "#333")
arrow(ax, (11.7, 4.35), (12.15, 4.35), "#333")
ax.text(12.12, 4.35, "$\\epsilon$", ha="left", va="center", fontsize=13, fontweight="bold")
ax.text(9.5, 1.35, "ONE 3D U-Net, conditioning by concatenation",
        ha="center", fontsize=11, color=RED, fontweight="bold")
ax.text(9.5, 0.85, "114M (64ch = HALF)  /  456M (128ch, this run)", ha="center", fontsize=10, color="#555")

fig.suptitle("The core change: a dedicated conditioning U-Net  →  concatenate the condition into one U-Net",
             fontsize=12.5, y=0.99, color="#333")
fig.savefig(os.path.join(OUT, "arch_dual_vs_single.png"), dpi=200, bbox_inches="tight")
print("saved", os.path.join(OUT, "arch_dual_vs_single.png"))
