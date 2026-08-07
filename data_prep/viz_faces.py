"""
Paper comparison figure: 3D cube + 2D CROSSLINE FACE + residual, for
GT | Input | DDPM | DDIMU3 | DDIMU3+OAR on one showcase patch.

The professor's note: 3D-only panels are too busy and the method differences aren't legible
(everything already looks good, esp. synthetic). So each method also gets a flat 2D vertical
section (a "crossline face") cut through the gap, plus an amplified residual, where the
DDIM -> DDIM+OAR improvement is visible.

Two modes (so the figure can be restyled without re-running the GPU):
  --mode recon : (USER runs; calls reconstruction.py per method) reconstruct the patch with each
                 method and SAVE it to eval_viz/npy/<ds>_<patch>_<method>.npy (the eval path deletes
                 log/ otherwise). Reuses run_eval.METHODS + its sampler/OAR conf keys.
  --mode plot  : (no GPU) build the figure from the saved npys. Reuses plot3d.plot_cube + de-norm.

Run (seisfusion env):
  # 1) reconstruct — USER (C3 showcase):
  conda run --no-capture-output -n seisfusion python data_prep/viz_faces.py --mode recon \
      --dataset c3 --patch patch_11467 --pattern random_50
  # 2) plot — no GPU:
  conda run -n seisfusion python data_prep/viz_faces.py --mode plot \
      --dataset c3 --patch patch_11467 --pattern random_50
"""
import os
import sys
import json
import glob
import shutil
import argparse
import subprocess
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from skimage.metrics import structural_similarity as ssim_fn

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
SEIS = os.path.join(ROOT, "SeisFusion")
BASE_CONF = os.path.join(SEIS, "confs", "reconstruction_f3.yml")
TMP_CONF = os.path.join(SEIS, "confs", "_tmp_viz_faces.yml")
LOG = os.path.join(SEIS, "log")
NPYDIR = os.path.join(ROOT, "eval_viz", "npy")

sys.path.insert(0, HERE)
from plot3d import plot_cube                 # reuse the 3D cube renderer
from run_eval import METHODS                 # reuse the sampler + OAR presets

# dataset -> model + de-norm/eval paths (model rel. to SEIS; others rel. to ROOT)
DS = {
    "c3": dict(model="./mod3/c3_full_130k/ema_0.9999_386619.pt", eval_root="c3eval",
               test_dir="datasets3d/c3_iso/test", meta="datasets3d/c3_iso_meta.json"),
    "f3": dict(model="./mod3/iso/ema_0.9999_256619.pt", eval_root="eval",
               test_dir="datasets3d/iso/test", meta="datasets3d/iso_meta.json"),
}
DEFAULT_METHODS = ["DDPM", "DDIM250U3", "DDIM250U3_OAR_w0.0", "DDIM250_USCALE0.25"]
LABELS = {"DDPM": "DDPM", "DDIMU3": "DDIM (U=3)", "DDIMU3_OAR_w0.7": "DDIM + OAR",
          "DDIM250U3": "DDIM-250 (τ=1)", "DDIM250U3_OAR_w0.0": "DDIM-250 + OAR",
          "DDIMU3_OAR": "DDIM + OAR (w0.5)",
          "DDIM250_USCALE0.6": "tempered τ=0.6", "DDIM250_USCALE0.25": "tempered τ=0.25",
          "DDIM250_USCALE0.1": "tempered τ=0.1", "DDIM250_USCALE0.05": "tempered τ=0.05"}


def _apply_method(base, method):
    """Mirror run_eval.py's sampler + OAR conf application for one preset."""
    cfg = METHODS[method]
    base["use_ddim"] = cfg["use_ddim"]
    base["timestep_respacing"] = cfg["respacing"]
    base["schedule_jump_params"] = dict(t_T=cfg["t_T"], n_sample=1,
                                        jump_length=10, jump_n_sample=cfg["U"])
    base["sampler"] = cfg.get("sampler", "")
    base["x0_proj"] = cfg.get("x0_proj", False)
    if cfg.get("no_repaint"):
        base["inpa_inj_sched_prev"] = False
    base["lan_inner"] = cfg.get("lan_inner", 0)
    base["lan_lambda"] = cfg.get("lan_lambda", 0.0)
    base["lan_snr"] = cfg.get("lan_snr", 0.15)
    base["obs_resample"] = cfg.get("obs_resample", False)
    base["obs_resample_wmin"] = cfg.get("obs_resample_wmin", 0.5)
    base["obs_resample_gamma"] = cfg.get("obs_resample_gamma", 1.0)
    base["obs_resample_dref"] = cfg.get("obs_resample_dref", 4.0)
    base["obs_resample_mode"] = cfg.get("obs_resample_mode", "distance")   # const/permuted/inverted
    base["obs_resample_const"] = cfg.get("obs_resample_const", None)
    for k in ("dpm_order", "dpm_steps", "dpm_lambda_uniform", "dpm_resample_U", "dpm_jump_length"):
        if k in cfg:
            base[k] = cfg[k]
    return base


def do_recon(ds, patch, pattern, methods, seed=None):
    d = DS[ds]
    os.makedirs(NPYDIR, exist_ok=True)
    tmproot = os.path.join(ROOT, "_viz_tmp")                 # 1-patch temp eval set -> fast
    for sub in ("gt", "mask"):
        dd = os.path.join(tmproot, pattern, sub)
        os.makedirs(dd, exist_ok=True)
        shutil.copy(os.path.join(ROOT, d["eval_root"], pattern, sub, patch + ".npy"),
                    os.path.join(dd, patch + ".npy"))
    for method in methods:
        base = _apply_method(yaml.safe_load(open(BASE_CONF)), method)
        base["model_path"] = d["model"]
        base["seed"] = seed
        ev = base["data"]["eval"]["f3_eval"]
        ev["gt_path"] = os.path.relpath(os.path.join(tmproot, pattern, "gt"), SEIS)
        ev["mask_path"] = os.path.relpath(os.path.join(tmproot, pattern, "mask"), SEIS)
        ev["max_len"] = 1
        yaml.safe_dump(base, open(TMP_CONF, "w"))
        for f in glob.glob(os.path.join(LOG, "*.npy")):
            os.remove(f)
        print(f"\n===== reconstruct {ds} {patch} {pattern}  method={method} =====", flush=True)
        subprocess.run([sys.executable, "reconstruction.py", "--conf_path",
                        os.path.relpath(TMP_CONF, SEIS)], cwd=SEIS, check=True)
        dst = os.path.join(NPYDIR, f"{ds}_{patch}_{pattern}_{method}.npy")
        shutil.copy(os.path.join(LOG, patch + ".npy"), dst)
        print("saved", dst)
    shutil.rmtree(tmproot, ignore_errors=True)
    if os.path.exists(TMP_CONF):
        os.remove(TMP_CONF)


def _slice(vol, axis, idx):
    """2D face + (xlabel, ylabel). Displayed with time DOWNWARD for the vertical sections."""
    if axis == "inline":       # crossline x time  (the 'crossline section' through the gap)
        return vol[idx, :, :].T, "crossline", "time"
    if axis == "crossline":    # inline x time
        return vol[:, idx, :].T, "inline", "time"
    return vol[:, :, idx], "crossline", "inline"   # time map view (inline x crossline)


def _zoom_window(mface, method_faces, frac_t=0.55, wx=14):
    """Slide a fixed crop over the face and pick where the methods DISAGREE most inside the missing
    region (mirrors paper_faces._zoom_window) -- where the reconstruction difference is visible."""
    nt, nx = mface.shape
    ht, wx = int(nt * frac_t), min(wx, nx)
    if not method_faces:
        return (nt - ht) // 2, (nt - ht) // 2 + ht, (nx - wx) // 2, (nx - wx) // 2 + wx
    dis = np.stack(method_faces, 0).std(0) * (mface == 0)
    best, bt, bx = -1.0, (nt - ht) // 2, (nx - wx) // 2
    for t in range(0, nt - ht + 1, 4):
        for x in range(0, nx - wx + 1):
            s = float(dis[t:t + ht, x:x + wx].sum())
            if s > best:
                best, bt, bx = s, t, x
    return bt, bt + ht, bx, bx + wx


def _metrics(full, rec, mask):
    miss = mask == 0
    d = (full - rec)[miss]
    snr = 10.0 * np.log10(float(np.sum(full[miss] ** 2)) / (float(np.sum(d ** 2)) + 1e-12))
    ss = float(ssim_fn(full, rec, data_range=float(full.max() - full.min())))
    kerr = float(np.max(np.abs((full - rec)[mask == 1]))) if (mask == 1).any() else 0.0
    return snr, ss, kerr


def do_plot(ds, patch, pattern, methods, axis, idx, interp, residual, clip, resid_gain):
    d = DS[ds]
    meta = json.load(open(os.path.join(ROOT, d["meta"])))
    scale = meta[patch]["scale"]
    full = np.load(os.path.join(ROOT, d["test_dir"], patch + ".npy")) * scale
    obs = np.load(os.path.join(ROOT, d["eval_root"], pattern, "gt", patch + ".npy")) * scale
    mask = np.load(os.path.join(ROOT, d["eval_root"], pattern, "mask", patch + ".npy"))
    if idx is None:
        # For the inline section, default to the cube's FRONT-visible face (inline = D-1): the 2D
        # panel is then literally the 3D cube's front face, so they always agree. (An interior slice
        # can hit a chance run of missing traces that looks like a structured band absent in the 3D.)
        idx = full.shape[0] - 1 if axis == "inline" else (
            full.shape[1] // 2 if axis == "crossline" else full.shape[2] // 2)

    recons, mets = {}, {}
    for m in methods:
        p = os.path.join(NPYDIR, f"{ds}_{patch}_{pattern}_{m}.npy")
        if not os.path.exists(p):
            print(f"WARNING missing {p} (run --mode recon first); skipping {m}")
            continue
        recons[m] = np.load(p) * scale
        mets[m] = _metrics(full, recons[m], mask)

    # panels: (label, volume, method_key_or_None)
    panels = [("Ground truth", full, None),
              (f"Input ({100*np.mean(mask==0):.0f}% missing)", obs, None)]
    panels += [(LABELS.get(m, m), recons[m], m) for m in methods if m in recons]

    A = float(np.percentile(np.abs(full), clip))
    norm = Normalize(-A, A)
    # residual on the SAME color scale as the data (matches plot3d's clean/pale look). resid_gain>1
    # amplifies (data clip / gain) if a subtle difference must be made to pop. Shared across methods.
    res_faces = {m: _slice(full, axis, idx)[0] - _slice(recons[m], axis, idx)[0] for m in recons}
    rnorm = Normalize(-A / resid_gain, A / resid_gain)

    # zoom window: where the methods disagree most inside the missing region (on this face)
    mface = _slice(mask, axis, idx)[0]
    t0, t1, x0, x1 = _zoom_window(mface, [_slice(recons[m], axis, idx)[0] for m in recons])
    BOXC = "#00d000"

    ncol = len(panels)
    nrow = 4 if residual else 3     # cube, section(+box), zoom, [residual]
    fig = plt.figure(figsize=(3.3 * ncol, 3.15 * nrow))

    for c, (label, vol, key) in enumerate(panels):
        face, xl, yl = _slice(vol, axis, idx)
        # row 1: 3D cube
        ax = fig.add_subplot(nrow, ncol, c + 1, projection="3d")
        plot_cube(ax, vol, norm)
        sub = f"\nSNR {mets[key][0]:.1f} dB  SSIM {mets[key][1]:.3f}" if key else ""
        ax.set_title(label + sub, fontsize=10)

        # row 2: crossline face + zoom box
        ax2 = fig.add_subplot(nrow, ncol, ncol + c + 1)
        ax2.imshow(face, cmap="seismic", norm=norm, interpolation=interp, aspect="auto")
        ax2.add_patch(plt.Rectangle((x0 - 0.5, t0 - 0.5), x1 - x0, t1 - t0,
                                    fill=False, edgecolor=BOXC, lw=1.5))
        ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_ylabel(f"section (inline {idx})\n{yl}" if c == 0 else "", fontsize=8)

        # row 3: zoom of the box (coloured border ties it to the box)
        ax3 = fig.add_subplot(nrow, ncol, 2 * ncol + c + 1)
        ax3.imshow(face[t0:t1, x0:x1], cmap="seismic", norm=norm, interpolation=interp, aspect="auto")
        ax3.set_xticks([]); ax3.set_yticks([])
        for s in ax3.spines.values():
            s.set_color(BOXC); s.set_linewidth(1.6)
        if c == 0:
            ax3.set_ylabel("zoom", fontsize=8)

        # row 4: residual face (methods only)
        if residual:
            ax4 = fig.add_subplot(nrow, ncol, 3 * ncol + c + 1)
            if key is not None:
                ax4.imshow(res_faces[key], cmap="seismic", norm=rnorm,
                           interpolation=interp, aspect="auto")
                ax4.set_title(f"residual x{resid_gain:g}", fontsize=8)
            else:
                ax4.axis("off")
            ax4.set_xticks([]); ax4.set_yticks([])
            if c == 0:
                ax4.set_ylabel("residual\n(GT - recon)", fontsize=8)

    kerr = max((mets[m][2] for m in recons), default=0.0)
    fig.suptitle(f"{ds.upper()}  {patch}  {pattern}   |   crossline section (bilinear); "
                 f"residual; known_max_abs_err = {kerr:.1e}", fontsize=11)
    os.makedirs(os.path.join(ROOT, "eval_viz"), exist_ok=True)
    out = os.path.join(ROOT, "eval_viz", f"faces_{ds}_{patch}_{pattern}.png")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out, dpi=130)
    print("saved", out)
    for m in recons:
        print(f"  {LABELS.get(m,m):16s} SNR_miss {mets[m][0]:7.3f}  SSIM {mets[m][1]:.4f}  "
              f"known_err {mets[m][2]:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["recon", "plot"], required=True)
    ap.add_argument("--dataset", choices=list(DS), required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--pattern", default="random_50")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--slice_axis", choices=["inline", "crossline", "time"], default="inline",
                    help="inline -> crossline x time section (default 'crossline face')")
    ap.add_argument("--slice_idx", type=int, default=None, help="default: middle of the axis")
    ap.add_argument("--interp", default="bilinear", help="imshow interpolation for the 2D faces")
    ap.add_argument("--residual", type=lambda s: s.lower() not in ("0", "false", "no"), default=True)
    ap.add_argument("--clip", type=float, default=98.0, help="percentile of |amp| for color saturation")
    ap.add_argument("--resid_gain", type=float, default=1.0,
                    help="residual amplification: 1 = pure residual (same color scale as data, default); "
                         ">1 amplifies so subtle differences pop")
    ap.add_argument("--seed", type=int, default=None, help="seed the sampler for paired recons")
    args = ap.parse_args()

    if args.mode == "recon":
        do_recon(args.dataset, args.patch, args.pattern, args.methods, args.seed)
    else:
        do_plot(args.dataset, args.patch, args.pattern, args.methods,
                args.slice_axis, args.slice_idx, args.interp, args.residual, args.clip, args.resid_gain)


if __name__ == "__main__":
    main()
