"""
Concept figures for the presentation (matplotlib, no data needed).
  1) concept_unet.png            U-Net intuition (encoder/decoder/skips)
  2) concept_resampling.png      RePaint resampling sawtooth (jump schedule)
  3) concept_training_loop.png   one diffusion training step (cycle)
  4) concept_unet_concrete.png   our 3D U-Net with real channel numbers

Run:  python presentation/make_concept_figs.py
Out:  presentation/figs/concept_*.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.realpath(__file__))
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

BLUE, GREEN, ORANGE, GRAY = "#1565c0", "#2e7d32", "#ef6c00", "#9e9e9e"
ENC, DEC, BOT = "#bbdefb", "#c8e6c9", "#ffe0b2"


def arrow(ax, p, q, color="#333", lw=2.0, style="-|>", ls="-", mut=16):
    ax.annotate("", xy=q, xytext=p,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                linestyle=ls, mutation_scale=mut,
                                shrinkA=0, shrinkB=0))


def box(ax, cx, cy, w, h, fc, ec=None, lw=1.5, r=0.06):
    ec = ec or "#444"
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle=f"round,pad=0.0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, zorder=3)
    ax.add_patch(p)


def cube(ax, cx, cy, s=0.42, fc="#cfd8dc"):
    """Small isometric cube icon."""
    d = s * 0.42
    # front
    ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fc=fc, ec="#37474f", lw=1.4, zorder=4))
    # top
    ax.add_patch(Polygon([(cx - s / 2, cy + s / 2), (cx - s / 2 + d, cy + s / 2 + d),
                          (cx + s / 2 + d, cy + s / 2 + d), (cx + s / 2, cy + s / 2)],
                         fc="#eceff1", ec="#37474f", lw=1.4, zorder=4))
    # side
    ax.add_patch(Polygon([(cx + s / 2, cy - s / 2), (cx + s / 2 + d, cy - s / 2 + d),
                          (cx + s / 2 + d, cy + s / 2 + d), (cx + s / 2, cy + s / 2)],
                         fc="#b0bec5", ec="#37474f", lw=1.4, zorder=4))


# ---------------------------------------------------------------- shared U-Net
def draw_unet(ax, n_levels, channels=None, attn_from=None,
              in_label="noisy volume $x_t$", out_label=r"predicted noise $\epsilon_\theta$",
              title=""):
    xe, xd = 3.2, 8.8                       # encoder / decoder columns
    ytop, dy = 6.4, 1.05
    ys = [ytop - L * dy for L in range(n_levels)]
    hs = [1.30 - L * (0.84 / max(1, n_levels - 1)) for L in range(n_levels)]   # spatial shrinks
    ws = [0.55 + L * (0.85 / max(1, n_levels - 1)) for L in range(n_levels)]   # channels grow

    # input cube -> enc[0]
    cube(ax, xe - 2.0, ys[0])
    ax.text(xe - 2.0, ys[0] - 0.62, in_label, ha="center", va="top", fontsize=11)
    arrow(ax, (xe - 1.65, ys[0]), (xe - ws[0] / 2 - 0.05, ys[0]), color=BLUE)

    # encoder column (down) + decoder column (up)
    for L in range(n_levels):
        # encoder bottom = bottleneck (orange); decoder mirrors ALL levels (output_blocks
        # span every resolution level in the code), so both columns have n_levels boxes.
        box(ax, xe, ys[L], ws[L], hs[L], BOT if L == n_levels - 1 else ENC)
        box(ax, xd, ys[L], ws[L], hs[L], DEC)
        if channels is not None:
            ax.text(xe - ws[L] / 2 - 0.18, ys[L], f"{channels[L]}", ha="right", va="center",
                    fontsize=10, color=BLUE, fontweight="bold")
            ax.text(xd + ws[L] / 2 + 0.18, ys[L], f"{channels[L]}", ha="left", va="center",
                    fontsize=10, color=GREEN, fontweight="bold")
        if attn_from is not None and L >= attn_from:
            for xx in (xe, xd):
                ax.text(xx, ys[L], "A", ha="center", va="center", fontsize=9,
                        color="white", fontweight="bold",
                        bbox=dict(boxstyle="circle,pad=0.12", fc="#6a1b9a", ec="none"))

    # down arrows (encoder) and up arrows (decoder)
    for L in range(n_levels - 1):
        arrow(ax, (xe, ys[L] - hs[L] / 2 - 0.02), (xe, ys[L + 1] + hs[L + 1] / 2 + 0.02), color=BLUE)
        arrow(ax, (xd, ys[L + 1] + hs[L + 1] / 2 + 0.02), (xd, ys[L] - hs[L] / 2 - 0.02), color=GREEN)

    # bottleneck across
    arrow(ax, (xe + ws[-1] / 2 + 0.02, ys[-1]), (xd - ws[-1] / 2 - 0.02, ys[-1]), color=ORANGE, lw=2.4)
    ax.text((xe + xd) / 2, ys[-1] - 0.42, "bottleneck", ha="center", va="top", fontsize=10, color=ORANGE)

    # skip connections
    for L in range(n_levels - 1):
        arrow(ax, (xe + ws[L] / 2 + 0.02, ys[L]), (xd - ws[L] / 2 - 0.02, ys[L]),
              color=GRAY, lw=1.8, ls=(0, (4, 3)), mut=13)

    # decoder out -> output cube
    arrow(ax, (xd + ws[0] / 2 + 0.05, ys[0]), (xd + 1.65, ys[0]), color=GREEN)
    cube(ax, xd + 2.0, ys[0])
    ax.text(xd + 2.0, ys[0] - 0.62, out_label, ha="center", va="top", fontsize=11)

    # side captions
    ax.text(xe, ys[0] + hs[0] / 2 + 0.55, "Encoder — downsample\n(large-scale structure)",
            ha="center", va="bottom", fontsize=11, color=BLUE, fontweight="bold")
    ax.text(xd, ys[0] + hs[0] / 2 + 0.55, "Decoder — upsample\n(restore fine detail)",
            ha="center", va="bottom", fontsize=11, color=GREEN, fontweight="bold")
    ax.text((xe + xd) / 2, ys[0] + 0.05, "skip connections\n(keep fine detail)",
            ha="center", va="center", fontsize=9.5, color="#616161",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fafafa", ec=GRAY, lw=1))
    if title:
        ax.set_title(title, fontsize=14, color=BLUE, fontweight="bold", pad=12)
    ax.set_xlim(0, 12); ax.set_ylim(ys[-1] - 1.1, ys[0] + hs[0] / 2 + 1.5)
    ax.axis("off")


def fig_unet():
    fig, ax = plt.subplots(figsize=(11, 6.2))
    draw_unet(ax, n_levels=5,
              title="The U-Net: encoder → bottleneck → decoder, with skip connections")
    fig.savefig(os.path.join(OUT, "concept_unet.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved concept_unet.png")


def fig_unet_concrete():
    fig, ax = plt.subplots(figsize=(11, 6.4))
    draw_unet(ax, n_levels=6,
              channels=[64, 64, 128, 128, 256, 256], attn_from=3,
              in_label="input: 1 ch\n(amplitude)",
              out_label="output: 2 ch\n(noise + variance)",
              title="Our 3D U-Net (one branch of the dual-U-Net)")
    ax.text(6.0, ax.get_ylim()[0] + 0.30,
            "3D convolutions   •   ResBlocks ×3 per level   •   "
            "purple A = self-attention (3 coarsest levels)   •   "
            "time-step $t$ injected into every block (FiLM)",
            ha="center", va="bottom", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="#f3e5f5", ec="#6a1b9a", lw=1))
    ax.text(6.0, ax.get_ylim()[1] - 0.05,
            "base width 64  (paper: 128 on two GPUs)", ha="center", va="top",
            fontsize=10, color="#555", style="italic")
    fig.savefig(os.path.join(OUT, "concept_unet_concrete.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved concept_unet_concrete.png")


# ---------------------------------------------------------------- resampling
def fig_resampling():
    T, jump, U = 12, 3, 3
    seq = [T]; t = T
    while t > 0:
        t -= 1; seq.append(t)
        if t % jump == 0 and t > 0:
            for _ in range(U - 1):
                for _ in range(jump):
                    t += 1; seq.append(t)
                for _ in range(jump):
                    t -= 1; seq.append(t)
    x = np.arange(len(seq))
    seq = np.array(seq)

    fig, ax = plt.subplots(figsize=(11, 5.6))
    # color up vs down segments
    for i in range(len(seq) - 1):
        up = seq[i + 1] > seq[i]
        ax.plot(x[i:i + 2], seq[i:i + 2], color=(ORANGE if up else BLUE), lw=2.6,
                solid_capstyle="round", zorder=2)
    ax.plot(x, seq, "o", ms=4, color="#37474f", zorder=3)

    # highlight one resampling cluster (first excursion block)
    # find first up index
    iu = next(i for i in range(len(seq) - 1) if seq[i + 1] > seq[i])
    ax.axvspan(x[iu] - 0.5, x[iu] + 2 * jump * (U - 1) - 0.5, color="#fff3e0", zorder=0)
    ax.annotate("U resampling loops\n(re-noise ↑ then denoise ↓,\nhere U = 3)",
                xy=(x[iu] + jump, seq[iu] + jump * 0.5),
                xytext=(x[iu] + 6.5, T - 1.2), fontsize=11, color=ORANGE, fontweight="bold",
                ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))

    # legend arrows
    ax.plot([], [], color=BLUE, lw=3, label="denoise  (reverse step, $t \\downarrow$)")
    ax.plot([], [], color=ORANGE, lw=3, label="re-noise  (jump back up, $t \\uparrow$)")
    ax.legend(loc="lower left", fontsize=11, frameon=True)

    ax.set_xlabel("computation  (network evaluations)  →", fontsize=12)
    ax.set_ylabel("noise level  $t$", fontsize=12)
    ax.set_yticks([0, T]); ax.set_yticklabels(["0\nclean data", f"T\npure noise"], fontsize=10)
    ax.set_xticks([])
    ax.set_title("Resampling (RePaint): go back up and down to harmonize the gap "
                 "with the known data", fontsize=13, color=BLUE, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.margins(x=0.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "concept_resampling.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved concept_resampling.png")


# ---------------------------------------------------------------- training loop
def fig_training_loop():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = 3.4
    nodes = [
        (1.6, y, ENC,  "Clean patch\n$x_0$"),
        (4.6, y, ENC,  "Noisy patch\n$x_t$"),
        (7.6, y, "#e3f2fd", "U-Net predicts\nnoise  $\\hat\\epsilon=\\epsilon_\\theta(x_t,t)$"),
        (10.4, y, BOT, "Loss\n$\\|\\epsilon-\\hat\\epsilon\\|^2$"),
    ]
    w, h = 1.9, 1.25
    for cx, cy, fc, txt in nodes:
        box(ax, cx, cy, w, h, fc)
        ax.text(cx, cy, txt, ha="center", va="center", fontsize=11)

    arrow(ax, (nodes[0][0] + w / 2, y), (nodes[1][0] - w / 2, y), color=BLUE)
    ax.text((nodes[0][0] + nodes[1][0]) / 2, y + 0.55, "add known\nnoise  $\\epsilon$ (level $t$)",
            ha="center", va="bottom", fontsize=10, color=BLUE)
    arrow(ax, (nodes[1][0] + w / 2, y), (nodes[2][0] - w / 2, y), color="#333")
    arrow(ax, (nodes[2][0] + w / 2, y), (nodes[3][0] - w / 2, y), color="#333")
    ax.text((nodes[2][0] + nodes[3][0]) / 2, y + 0.5, "compare", ha="center", va="bottom",
            fontsize=10, color="#333")

    # epsilon target node feeding into both add-noise and loss
    ey = y + 1.7
    box(ax, 4.6, ey, 1.7, 0.8, "#f1f8e9")
    ax.text(4.6, ey, "noise $\\epsilon$\n(the target)", ha="center", va="center", fontsize=10)
    arrow(ax, (4.6, ey - 0.4), (4.6, y + h / 2 + 0.02), color=GREEN, ls=(0, (3, 2)), lw=1.8, mut=13)
    arrow(ax, (5.45, ey), (10.4, ey), color=GREEN, ls=(0, (3, 2)), lw=1.8, mut=13)
    arrow(ax, (10.4, ey), (10.4, y + h / 2 + 0.02), color=GREEN, ls=(0, (3, 2)), lw=1.8, mut=13)

    # update / backprop loop
    by = y - 1.55
    arrow(ax, (nodes[3][0], y - h / 2 - 0.02), (nodes[3][0], by), color="#c62828", lw=2)
    arrow(ax, (nodes[3][0], by), (nodes[2][0], by), color="#c62828", lw=2)
    arrow(ax, (nodes[2][0], by), (nodes[2][0], y - h / 2 - 0.02), color="#c62828", lw=2)
    ax.text((nodes[2][0] + nodes[3][0]) / 2, by - 0.05, "update weights (backprop)",
            ha="center", va="top", fontsize=10, color="#c62828")

    ax.text(6.0, ey + 0.95, "Repeated over millions of (patch, level $t$, noise) draws  —  "
            "self-supervised: we make our own targets",
            ha="center", va="bottom", fontsize=9.5, color="#555", style="italic")

    ax.set_xlim(0, 12); ax.set_ylim(by - 0.7, ey + 1.5)
    ax.axis("off")
    ax.set_title("Training objective: teach the network to predict the noise it was given",
                 fontsize=13, color=BLUE, fontweight="bold")
    fig.savefig(os.path.join(OUT, "concept_training_loop.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved concept_training_loop.png")


if __name__ == "__main__":
    fig_unet()
    fig_unet_concrete()
    fig_resampling()
    fig_training_loop()
    print("done ->", OUT)
