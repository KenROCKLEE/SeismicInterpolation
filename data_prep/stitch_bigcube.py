"""
Big result cube — STEP 3 (stitch + render).  After reconstruction wrote per-patch
results to SeisFusion/log/, de-normalize each patch, stitch them back into one big
volume, and render GT | input | reconstruction | residual as large CRISP cubes
(same 6-face renderer as the cover) -> presentation/figs/result_big_<pattern>.png

Color scaling: every cube's faces are scaled by the GROUND TRUTH's per-face gain,
so GT / input / recon are directly comparable and the residual reads as FAINT when
the error is small (that's the takeaway: pale residual = good reconstruction).

Metrics (SNR / SSIM / rel.RMSE%) are on the MISSING region only, matching
eval_metrics.py / plot3d.py.

Run (seisfusion env):
    python data_prep/stitch_bigcube.py --pattern random_60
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
SEIS = os.path.join(ROOT, "SeisFusion")
LOG = os.path.join(SEIS, "log")
EVAL = os.path.join(ROOT, "eval")
CMAP = plt.get_cmap("seismic")


def faces(vol):
    """The 6 boundary faces of a (D,H,W) cube, in a fixed order."""
    D, H, W = vol.shape
    return [vol[:, :, 0], vol[:, :, W - 1],      # time (inline x crossline)
            vol[:, 0, :], vol[:, H - 1, :],      # crossline (inline x time)
            vol[0, :, :], vol[D - 1, :, :]]      # inline (crossline x time)


def gains(ref):
    """Per-face color amplitude (99th pct of |GT face|) used to scale every cube."""
    return [float(np.percentile(np.abs(f), 99)) or 1.0 for f in faces(ref)]


def draw_cube(ax, vol, g):
    """6 solid faces; face i colored by Normalize(-g[i], g[i])."""
    D, H, W = vol.shape
    di, hi, wi = np.arange(D + 1), np.arange(H + 1), np.arange(W + 1)
    fs = faces(vol)

    def surf(X, Y, Z, f, a):
        ax.plot_surface(X, Y, Z, facecolors=CMAP(Normalize(-a, a)(f)),
                        rstride=1, cstride=1, shade=False, antialiased=False)

    X, Y = np.meshgrid(di, hi, indexing="ij")
    surf(X, Y, np.zeros_like(X, float), fs[0], g[0])
    surf(X, Y, np.full_like(X, W, float), fs[1], g[1])
    X, Z = np.meshgrid(di, wi, indexing="ij")
    surf(X, np.zeros_like(X, float), Z, fs[2], g[2])
    surf(X, np.full_like(X, H, float), Z, fs[3], g[3])
    Y, Z = np.meshgrid(hi, wi, indexing="ij")
    surf(np.zeros_like(Y, float), Y, Z, fs[4], g[4])
    surf(np.full_like(Y, D, float), Y, Z, fs[5], g[5])

    ax.set_zlim(W, 0)
    ax.set_box_aspect((D, H, W))
    ax.view_init(elev=22, azim=-55)
    ax.set_axis_off()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="random_60")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(EVAL, f"big_{args.pattern}", "meta.json")))
    i0, j0, k0 = meta["region"]
    PD, PH, PW = meta["patch"]
    ni, nj = meta["grid"]
    Di, Hj, W = ni * PD, nj * PH, PW

    cube = np.load(os.path.join(ROOT, "f3_cube.npy"))
    gt = cube[i0:i0 + Di, j0:j0 + Hj, k0:k0 + W].astype(np.float32)   # real amplitudes
    recon = np.zeros_like(gt)
    keep = np.ones_like(gt)
    mask_dir = os.path.join(EVAL, f"big_{args.pattern}", "mask")

    missing = []
    for name, info in meta["patches"].items():
        a, b, scale = info["a"], info["b"], info["scale"]
        rp = os.path.join(LOG, name)
        if not os.path.exists(rp):
            missing.append(name)
            continue
        r = np.load(rp).astype(np.float32) * scale                   # de-normalize
        m = np.load(os.path.join(mask_dir, name)).astype(np.float32)
        sl = (slice(a * PD, (a + 1) * PD), slice(b * PH, (b + 1) * PH), slice(None))
        recon[sl] = r
        keep[sl] = m
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} patches not in {LOG} (e.g. {missing[:3]}). "
            f"Run reconstruction with confs/_bigcube.yml first.")

    inp = gt * keep                                                  # masked observation
    res = gt - recon

    miss = keep == 0
    d = res[miss]
    snr = 10.0 * np.log10(float(np.sum(gt[miss] ** 2)) / (float(np.sum(d ** 2)) + 1e-12))
    rel_rmse = 100.0 * float(np.sqrt(np.mean(d ** 2))) / (float(np.sqrt(np.mean(gt[miss] ** 2))) + 1e-12)
    ss = float(ssim_fn(gt, recon, data_range=float(gt.max() - gt.min())))
    known_err = float(np.abs(res[keep == 1]).max())
    misspct = 100.0 * float(miss.mean())

    g = gains(gt)
    panels = [("Ground truth", gt),
              (f"Input ({misspct:.0f}% missing)", inp),
              (f"Reconstruction\nSNR {snr:.2f} dB   SSIM {ss:.3f}", recon),
              (f"Residual (GT - recon)\nrel.RMSE {rel_rmse:.1f}%", res)]

    fig = plt.figure(figsize=(22, 6.5))
    for i, (title, vol) in enumerate(panels):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        draw_cube(ax, vol, g)
        ax.set_title(title, fontsize=13)
    fig.suptitle(f"F3 big-region reconstruction ({Di}x{Hj}x{W})   {args.pattern}   "
                 f"SNR {snr:.2f} dB   SSIM {ss:.3f}   rel.RMSE {rel_rmse:.1f}%   "
                 f"known-region max err {known_err:.2e}", fontsize=14)
    plt.tight_layout()
    out_dir = os.path.join(ROOT, "presentation", "figs")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"result_big_{args.pattern}.png")
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.1)
    print("saved", out)
    print(f"METRICS snr={snr:.3f} ssim={ss:.4f} rel_rmse={rel_rmse:.2f} "
          f"miss={misspct:.1f} known_max_err={known_err:.3e}")


if __name__ == "__main__":
    main()
