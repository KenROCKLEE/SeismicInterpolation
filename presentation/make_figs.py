"""
Generate conceptual figures for the presentation -> presentation/figs/.
Mix of schematics (flowchart, sampling loop, leak diagram, architecture) and
data-driven illustrations (labeled cube, diffusion noising strip, RePaint blend,
DDIM ablation curve). Run:  conda run -n seisfusion python presentation/make_figs.py
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import Normalize

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "data_prep"))
from plot3d import plot_cube  # 6-face cube renderer

FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)
META = json.load(open(os.path.join(ROOT, "datasets3d", "iso_meta.json")))
TEST = os.path.join(ROOT, "datasets3d", "iso", "test")
SEIS = "seismic"
GREEN, BLUE, RED, GREY = "#2e7d32", "#1565c0", "#c62828", "#616161"


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def gt_norm(name="patch_00000"):
    return np.load(os.path.join(TEST, name + ".npy")).astype(np.float32)  # [-1,1]


def gt_amp(name="patch_00000"):
    return gt_norm(name) * META[name]["scale"]


def box(ax, x, y, w, h, text, fc="#e9f2fb", ec=BLUE, fs=11, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                fc=fc, ec=ec, lw=1.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, weight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, color=GREY, style="-|>"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, lw=2.0, color=color))


# ---------- 1. pipeline flowchart ----------
def fig_pipeline():
    steps = ["F3 data\n(3D array)", "Cut into patches\n+ normalize",
             "Build masks\n(known / missing)", "Train diffusion\nmodel",
             "Reconstruct\n(guided sampling)", "Evaluate\n(SNR / SSIM)"]
    fig, ax = plt.subplots(figsize=(15, 2.6))
    ax.set_xlim(0, len(steps) * 2.4); ax.set_ylim(0, 2); ax.axis("off")
    for i, s in enumerate(steps):
        x = i * 2.4 + 0.15
        box(ax, x, 0.5, 1.9, 1.0, s, fc="#e9f2fb", fs=11)
        if i < len(steps) - 1:
            arrow(ax, x + 1.9, 1.0, x + 2.4 + 0.15, 1.0)
    ax.set_title("End-to-end pipeline", fontsize=14, weight="bold")
    save(fig, "01_pipeline.png")


# ---------- 2. labeled cube ----------
def fig_cube():
    vol = gt_amp()
    A = float(np.percentile(np.abs(vol), 98)); norm = Normalize(-A, A)
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")
    plot_cube(ax, vol, norm)
    ax.set_title("A 3-D seismic patch (16 inline x 32 crossline x 128 time)", fontsize=12)
    fig.text(0.5, 0.02,
             "Each voxel = a reflection amplitude.  A 'trace' = one vertical column "
             "through time at a single (inline, crossline) point.",
             ha="center", fontsize=10)
    save(fig, "02_cube_labeled.png")


# ---------- 3. diffusion forward/reverse strip ----------
def fig_diffusion():
    sl = gt_norm()[8, :, :].T  # (time, crossline), normalized [-1,1]
    acps = [1.0, 0.7, 0.4, 0.15, 0.0]
    labels = ["x0 (clean)", "", "", "", "xT (pure noise)"]
    rng = np.random.default_rng(0); noise = rng.standard_normal(sl.shape)
    fig, axs = plt.subplots(1, 5, figsize=(15, 4.2))
    for ax, a, lab in zip(axs, acps, labels):
        xt = np.sqrt(a) * sl + np.sqrt(1 - a) * noise
        ax.imshow(xt, cmap=SEIS, vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(lab, fontsize=11)
    fig.text(0.5, 0.94, "Forward: gradually add noise  -->", ha="center", color=RED, fontsize=12, weight="bold")
    fig.text(0.5, 0.02, "<--  Reverse: a neural network removes noise step by step (this is how it generates / reconstructs)",
             ha="center", color=GREEN, fontsize=12, weight="bold")
    save(fig, "03_diffusion_strip.png")


# ---------- 4. RePaint keep-known / fill-gap ----------
def fig_repaint():
    vol = gt_amp(); sl = vol[8, :, :].T  # (time, crossline)
    A = float(np.percentile(np.abs(vol), 98))
    cmap = plt.get_cmap(SEIS).copy(); cmap.set_bad("white")
    g0, g1 = 12, 20  # missing crossline band
    obs = sl.copy(); obs[:, g0:g1] = np.nan
    genonly = np.full_like(sl, np.nan); genonly[:, g0:g1] = sl[:, g0:g1]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, img, t in zip(axs, [obs, genonly, sl],
                          ["Observed (known traces;\ngap = unknown)",
                           "Diffusion fills ONLY the gap",
                           "Result = known + generated"]):
        ax.imshow(img, cmap=cmap, vmin=-A, vmax=A, aspect="auto")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=11)
    fig.text(0.345, 0.5, "+", fontsize=26, ha="center", va="center")
    fig.text(0.655, 0.5, "=", fontsize=26, ha="center", va="center")
    fig.suptitle("Hard data-consistency: keep the known traces exactly, generate only the missing ones",
                 fontsize=12, weight="bold")
    save(fig, "04_repaint_blend.png")


# ---------- 5. sampling loop schematic ----------
def fig_sampling():
    fig, ax = plt.subplots(figsize=(13, 3.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 3); ax.axis("off")
    box(ax, 0.2, 1.1, 1.8, 0.9, "Pure noise\nx_T", fc="#f3e9fb", ec="#6a1b9a")
    box(ax, 3.0, 1.1, 2.3, 0.9, "Denoise\none step", fc="#e9f2fb")
    box(ax, 6.0, 1.1, 2.6, 0.9, "Pin KNOWN traces\n(from the data)", fc="#e8f5e9", ec=GREEN)
    box(ax, 10.8, 1.1, 2.0, 0.9, "x_0\nreconstruction", fc="#fdeaea", ec=RED)
    arrow(ax, 2.0, 1.55, 3.0, 1.55)
    arrow(ax, 5.3, 1.55, 6.0, 1.55)
    arrow(ax, 8.6, 1.55, 10.8, 1.55)
    # loop-back (resample) arrow
    ax.annotate("", xy=(3.0, 0.95), xytext=(8.6, 0.95),
                arrowprops=dict(arrowstyle="-|>", lw=2, color=BLUE,
                                connectionstyle="arc3,rad=0.4"))
    ax.text(5.8, 0.15, "repeat for T steps  (+ resampling 'U' for consistency)",
            color=BLUE, fontsize=10, ha="center")
    ax.set_title("Guided sampling loop", fontsize=14, weight="bold")
    save(fig, "05_sampling_loop.png")


# ---------- 6. leak vs no-leak ----------
def fig_leak():
    fig, ax = plt.subplots(figsize=(13, 4.6)); ax.set_xlim(0, 13); ax.set_ylim(0, 5); ax.axis("off")
    # wrong row
    box(ax, 0.2, 3.3, 3.6, 1.1, "Condition = FULL\nground truth", fc="#fdeaea", ec=RED)
    box(ax, 5.2, 3.3, 3.0, 1.1, "Model", fc="#eeeeee", ec=GREY)
    box(ax, 9.2, 3.3, 3.6, 1.1, "sees the answer\n-> 'cheats' (leak)", fc="#fdeaea", ec=RED)
    arrow(ax, 3.8, 3.85, 5.2, 3.85); arrow(ax, 8.2, 3.85, 9.2, 3.85)
    ax.text(6.5, 4.6, "WRONG", color=RED, fontsize=13, weight="bold", ha="center")
    # correct row
    box(ax, 0.2, 0.6, 3.6, 1.1, "Condition = observed\ntraces only (gaps = 0)", fc="#e8f5e9", ec=GREEN)
    box(ax, 5.2, 0.6, 3.0, 1.1, "Model", fc="#eeeeee", ec=GREY)
    box(ax, 9.2, 0.6, 3.6, 1.1, "must INFER the gaps\n-> honest metric", fc="#e8f5e9", ec=GREEN)
    arrow(ax, 3.8, 1.15, 5.2, 1.15); arrow(ax, 8.2, 1.15, 9.2, 1.15)
    ax.text(6.5, 1.95, "CORRECT (what we do)", color=GREEN, fontsize=13, weight="bold", ha="center")
    ax.set_title("Avoiding ground-truth leakage in evaluation", fontsize=14, weight="bold")
    save(fig, "06_leak.png")


# ---------- 7. DDIM ablation curve ----------
def fig_ablation():
    steps = [10, 20, 50, 100, 250]
    r50 = [10.59, 11.01, 11.02, 10.64, 10.59]
    cw8 = [8.55, 8.87, 8.55, 8.29, 8.28]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, r50, "o-", color=BLUE, lw=2, label="random 50% missing")
    ax.plot(steps, cw8, "s-", color=RED, lw=2, label="consecutive slab")
    ax.axvline(20, color=GREEN, ls="--", lw=1.5)
    ax.text(21, ax.get_ylim()[0] + 0.3, "knee = 20 steps\n(rest is wasted compute)", color=GREEN, fontsize=10)
    ax.set_xscale("log"); ax.set_xticks(steps); ax.set_xticklabels(steps)
    ax.set_xlabel("DDIM sampling steps (log)"); ax.set_ylabel("SNR (dB)")
    ax.set_title("DDIM step-count ablation: quality saturates by ~20 steps", fontsize=12, weight="bold")
    ax.grid(alpha=0.3); ax.legend()
    save(fig, "07_ddim_ablation.png")


# ---------- 8. dual-UNet architecture ----------
def fig_arch():
    fig, ax = plt.subplots(figsize=(12, 4.4)); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")
    box(ax, 0.2, 3.1, 3.4, 1.0, "noisy volume  x_t", fc="#f3e9fb", ec="#6a1b9a")
    box(ax, 0.2, 0.7, 3.4, 1.0, "observed traces\n(condition y)", fc="#e8f5e9", ec=GREEN)
    box(ax, 4.6, 3.1, 2.6, 1.0, "UNet 1", fc="#e9f2fb")
    box(ax, 4.6, 0.7, 2.6, 1.0, "UNet 2", fc="#e9f2fb")
    box(ax, 8.3, 1.9, 1.4, 1.0, "weighted\nsum", fc="#fff8e1", ec="#f9a825")
    box(ax, 10.2, 1.9, 1.6, 1.0, "noise\nestimate", fc="#fdeaea", ec=RED)
    arrow(ax, 3.6, 3.6, 4.6, 3.6); arrow(ax, 3.6, 1.2, 4.6, 1.2)
    arrow(ax, 7.2, 3.6, 8.3, 2.7); arrow(ax, 7.2, 1.2, 8.3, 2.1)
    arrow(ax, 9.7, 2.4, 10.2, 2.4)
    ax.set_title("SeisFusion network: two UNets (data + condition) combined", fontsize=13, weight="bold")
    save(fig, "08_architecture.png")


if __name__ == "__main__":
    fig_pipeline(); fig_cube(); fig_diffusion(); fig_repaint()
    fig_sampling(); fig_leak(); fig_ablation(); fig_arch()
    print("\nAll figures in", FIGS)
