"""
fig_method.py -- method schematic for Tempered Resampling (effective-timestep / partial-jump view).

The RePaint resampling jump re-noises the current estimate: x <- sqrt(1-beta*tau)*x + sqrt(beta*tau)*eps.
RePaint uses tau=1 -- a full one-step jump, landing at timestep t. Tempering (tau<1) makes a PARTIAL jump,
landing at an effective timestep s with alphabar_s = alphabar_{t-1} (1 - beta_t*tau). A shorter jump
perturbs the already-good conditional estimate less. Clean vector schematic (no GPU; no seismic static --
a single jump is tiny, so image-based illustration is misleading).

Run: conda run -n seisfusion python data_prep/fig_method.py   ->  paper/figures/fig_method.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = "/media/motto/databox/jojo/Seismic_Interpolation"
GREEN, GREY, INK = "#2e7d32", "#9aa0a6", "#202124"

fig, ax = plt.subplots(figsize=(8.2, 3.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")

# noise-level axis
ax.annotate("", xy=(9.7, 1.0), xytext=(0.5, 1.0),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
ax.text(9.68, 0.66, "noise level", ha="right", va="top", fontsize=9.5, color=INK)

# schematic positions (not to scale): t-1 (estimate), s (tempered landing), t (full-jump landing)
x_tm1, x_t = 1.8, 8.2
x_s = x_tm1 + 0.25 * (x_t - x_tm1)
for x, lab, col in [(x_tm1, r"$t\!-\!1$", INK), (x_s, r"$s$", GREEN), (x_t, r"$t$", GREY)]:
    ax.plot([x, x], [0.88, 1.12], color=col, lw=1.5)
    ax.text(x, 0.74, lab, ha="center", va="top", fontsize=11, color=col)

# the two jumps (both start at the estimate x_{t-1}); tempered is a shorter jump
ax.add_patch(FancyArrowPatch((x_tm1, 1.0), (x_t, 1.0), connectionstyle="arc3,rad=-0.34",
             arrowstyle="-|>", mutation_scale=15, lw=1.8, color=GREY, zorder=3))
ax.add_patch(FancyArrowPatch((x_tm1, 1.0), (x_s, 1.0), connectionstyle="arc3,rad=-0.5",
             arrowstyle="-|>", mutation_scale=17, lw=2.6, color=GREEN, zorder=4))
ax.text((x_tm1 + x_t) / 2 + 0.3, 2.62, r"RePaint  $\tau{=}1$  (full jump)",
        ha="center", va="bottom", color=GREY, fontsize=10.5)
ax.text((x_tm1 + x_s) / 2, 1.78, r"tempered  $\tau{=}0.25$",
        ha="center", va="bottom", color=GREEN, fontsize=10.5, fontweight="bold")

# estimate node (drawn last so it sits on top of the arrow tails)
ax.plot(x_tm1, 1.0, "o", ms=12, color="white", mec=INK, mew=1.8, zorder=5)
ax.text(x_tm1 - 0.15, 1.5, r"$\hat{\mathbf{x}}_{t-1}$", ha="right", va="center", fontsize=13, color=INK)
ax.text(x_tm1 - 0.15, 0.95, "conditional\nestimate", ha="right", va="center", fontsize=8.3, color=INK)

# formula (top) + takeaway (bottom)
ax.text(5.0, 3.66,
        r"resampling jump: $\;\mathbf{x}\leftarrow\sqrt{1-\beta_t\tau}\,\mathbf{x}+\sqrt{\beta_t\tau}\,"
        r"\boldsymbol{\epsilon}\;\;\Rightarrow\;\;\bar\alpha_s=\bar\alpha_{t-1}\,(1-\beta_t\tau)$",
        ha="center", va="center", fontsize=11.5, color=INK)
ax.text(5.0, 0.10,
        r"$\tau$ scales the jump length: tempering re-noises the confident estimate less, so it stays "
        r"near the model's prediction.",
        ha="center", va="bottom", fontsize=9, color=INK, style="italic")

fig.tight_layout()
out = ROOT + "/paper/figures/fig_method.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
