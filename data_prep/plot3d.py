"""
3D visualization of one reconstruction: GT | masked input | reconstruction | residual.
Renders the 3 visible cube faces; axes are (inline, crossline, time) with time downward.
Uses the reconstruction currently in SeisFusion/log/ — so run reconstruction for the
chosen pattern first (or via run_eval), then point --pattern at it.

Run (seisfusion env):
    python data_prep/plot3d.py --pattern random_80 --patch patch_00000
    -> writes eval_viz/<pattern>_<patch>.png
"""
import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from skimage.metrics import structural_similarity as ssim_fn

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_META = os.path.join(ROOT, "datasets3d", "iso_meta.json")
DEFAULT_TEST = os.path.join(ROOT, "datasets3d", "iso", "test")
LOG = os.path.join(ROOT, "SeisFusion", "log")
OUT = os.path.join(ROOT, "eval_viz")


def plot_cube(ax, vol, norm, cmap="seismic"):
    """Draw all 6 faces -> a solid cube at TRUE proportions (no stretching)."""
    D, H, W = vol.shape
    cmap = plt.get_cmap(cmap)
    di, hi, wi = np.arange(D + 1), np.arange(H + 1), np.arange(W + 1)

    def surf(Xc, Yc, Zc, face2d):
        ax.plot_surface(Xc, Yc, Zc, facecolors=cmap(norm(face2d)),
                        rstride=1, cstride=1, shade=False, antialiased=False)

    # time faces (inline x crossline) at time=0 and time=W
    X, Y = np.meshgrid(di, hi, indexing="ij")
    surf(X, Y, np.zeros_like(X, float), vol[:, :, 0])
    surf(X, Y, np.full_like(X, W, float), vol[:, :, W - 1])
    # crossline faces (inline x time) at crossline=0 and crossline=H
    X, Z = np.meshgrid(di, wi, indexing="ij")
    surf(X, np.zeros_like(X, float), Z, vol[:, 0, :])
    surf(X, np.full_like(X, H, float), Z, vol[:, H - 1, :])
    # inline faces (crossline x time) at inline=0 and inline=D
    Y, Z = np.meshgrid(hi, wi, indexing="ij")
    surf(np.zeros_like(Y, float), Y, Z, vol[0, :, :])
    surf(np.full_like(Y, D, float), Y, Z, vol[D - 1, :, :])

    ax.set_zlim(W, 0)
    ax.set_xlabel("inline"); ax.set_ylabel("crossline"); ax.set_zlabel("time")
    ax.set_box_aspect((D, H, W * 0.45))   # compress the long time axis for readability
    ax.view_init(elev=20, azim=-60)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.set_pane_color((1, 1, 1, 0))   # hide the gray background walls
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="random_80")
    ap.add_argument("--patch", default="patch_00000")
    ap.add_argument("--clip", type=float, default=98.0,
                    help="percentile of |amp| for colormap saturation (seismic 'clip'); 100=use max")
    ap.add_argument("--suffix", default="", help="appended to filename, e.g. DDPM / DDIM / DDIMU3")
    ap.add_argument("--eval_root", default="eval",
                    help="root holding <pattern>/gt,mask (use 'eval6' for the dev set)")
    ap.add_argument("--meta", default=DEFAULT_META,
                    help="patch meta json for de-norm scale (default F3; c3_iso_meta.json for SEG C3)")
    ap.add_argument("--test_dir", default=DEFAULT_TEST,
                    help="full-GT patches dir (default F3 iso/test; c3_iso/test for SEG C3)")
    args = ap.parse_args()
    meta = json.load(open(args.meta))
    name = args.patch + ".npy"
    scale = meta[args.patch]["scale"]

    full = np.load(os.path.join(args.test_dir, name)) * scale
    obs = np.load(os.path.join(ROOT, args.eval_root, args.pattern, "gt", name)) * scale
    rec = np.load(os.path.join(LOG, name)) * scale
    mask = np.load(os.path.join(ROOT, args.eval_root, args.pattern, "mask", name))
    res = full - rec

    # --- metrics on the MISSING region (mask==0), matching eval_metrics.py ---
    miss = mask == 0
    d = res[miss]
    mae = float(np.mean(np.abs(d)))
    rmse = float(np.sqrt(np.mean(d ** 2)))
    snr = 10.0 * np.log10(float(np.sum(full[miss] ** 2)) / (float(np.sum(d ** 2)) + 1e-12))
    snr_full = 10.0 * np.log10(float(np.sum(full ** 2)) / (float(np.sum(res ** 2)) + 1e-12))  # all voxels
    drange = float(full.max() - full.min())
    ss = float(ssim_fn(full, rec, data_range=drange))      # full-volume SSIM (as in eval_metrics)
    misspct = 100.0 * float(miss.mean())
    # relative errors as % of the signal magnitude (easier to read than raw amplitude)
    rms_gt = float(np.sqrt(np.mean(full[miss] ** 2)))
    mean_abs_gt = float(np.mean(np.abs(full[miss])))
    rel_rmse = 100.0 * rmse / (rms_gt + 1e-12)             # = 10^(-SNR/20)*100
    rel_mae = 100.0 * mae / (mean_abs_gt + 1e-12)

    A = float(np.percentile(np.abs(full), args.clip))   # seismic 'clip' for contrast
    norm = Normalize(-A, A)
    panels = [("Ground truth", full),
              (f"Input ({misspct:.0f}% missing)", obs),
              (f"Reconstruction\nSNR_full {snr_full:.1f} / SNR_miss {snr:.1f} dB   SSIM {ss:.3f}", rec),
              (f"Residual (GT-recon)\nrel.RMSE {rel_rmse:.1f}%    rel.MAE {rel_mae:.1f}%", res)]

    fig = plt.figure(figsize=(20, 7.5))
    for i, (title, vol) in enumerate(panels):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        plot_cube(ax, vol, norm)
        ax.set_title(title, fontsize=10)
    tag = f"   [{args.suffix}]" if args.suffix else ""
    fig.suptitle(f"{args.pattern}   {args.patch}{tag}   |   SNR_full {snr_full:.2f} dB   "
                 f"SNR_miss {snr:.2f} dB   SSIM {ss:.3f}   rel.RMSE {rel_rmse:.1f}%   rel.MAE {rel_mae:.1f}%   "
                 f"(SNR_full over all voxels; SNR_miss / rel-err on missing region)",
                 fontsize=11)
    os.makedirs(OUT, exist_ok=True)
    sfx = f"_{args.suffix}" if args.suffix else ""
    p = os.path.join(OUT, f"{args.pattern}_{args.patch}{sfx}.png")
    plt.tight_layout()
    plt.savefig(p, dpi=110)
    print("saved", p)
    print(f"METRICS snr={snr:.3f} ssim={ss:.4f} rel_rmse={rel_rmse:.2f} rel_mae={rel_mae:.2f} snr_full={snr_full:.3f} miss={misspct:.1f}")


if __name__ == "__main__":
    main()
