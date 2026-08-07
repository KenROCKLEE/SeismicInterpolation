"""
DDPM vs DDIM vs DDIM(U=3) comparison.

For each pattern x method: reconstruct one patch, render a 3D viz, collect metrics,
then print a summary table. Auto-uses the latest EMA checkpoint. One command.

Outputs (in eval_viz/):  <pattern>_<patch>_<method>.png   e.g. random_50_patch_00000_DDIM.png

Methods (NFE/patch): DDPM = 250 steps, U=10 (~2410) ; DDIM = 20 steps, U=1 (~20) ;
                     DDIMU3 = 20 steps, U=3 (~40).  (20 steps = ablation knee.)

Run (seisfusion env, streaming output):
    conda run --no-capture-output -n seisfusion python data_prep/viz_compare.py
    # quick DDIM-only sanity first (~15s):
    conda run --no-capture-output -n seisfusion python data_prep/viz_compare.py --methods DDIM --patterns consec_w8
"""
import os
import re
import sys
import glob
import argparse
import subprocess
import yaml

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
SEIS = os.path.join(ROOT, "SeisFusion")
BASE_CONF = os.path.join(SEIS, "confs", "reconstruction_f3.yml")
TMP_CONF = os.path.join(SEIS, "confs", "_tmp_viz.yml")
LOG = os.path.join(SEIS, "log")

PATTERNS = ["consec_w8", "random_50", "random_80"]
METHODS = {
    "DDPM":      dict(use_ddim=False, respacing="250", t_T=250, U=10),
    "DDIM":      dict(use_ddim=True,  respacing="20",  t_T=20,  U=1),
    "DDIMU3":    dict(use_ddim=True,  respacing="20",  t_T=20,  U=3),
    "DDIM250U3": dict(use_ddim=True,  respacing="250", t_T=250, U=3),
}


def latest_ema():
    fs = glob.glob(os.path.join(SEIS, "mod3", "iso", "ema_0.9999_*.pt"))
    fs.sort(key=lambda p: int(re.search(r"_(\d+)\.pt$", p).group(1)))
    return "./mod3/iso/" + os.path.basename(fs[-1])


def _b(s):
    return str(s).lower() in ("true", "1", "yes", "y", "t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default="patch_00000")
    ap.add_argument("--patterns", nargs="+", default=PATTERNS)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--model", default=None, help="default: latest EMA in mod3/iso")
    ap.add_argument("--single_unet", type=_b, nargs="?", const=True, default=False,
                    help="evaluate a concat_U (single-UNet) checkpoint")
    ap.add_argument("--adapter_unet", type=_b, nargs="?", const=True, default=False,
                    help="evaluate an adapter_U (spatial condition encoder) checkpoint")
    ap.add_argument("--num_channels", type=int, default=None,
                    help="model width override (use 128 for the single_unet retrain)")
    ap.add_argument("--tag", default="",
                    help="suffix added to PNG/method names so single-run outputs "
                         "don't overwrite the dual-baseline PNGs, e.g. --tag single128")
    ap.add_argument("--eval_root", default="eval",
                    help="root holding <pattern>/gt,mask (use 'eval6' for the dev set)")
    ap.add_argument("--cfg_scale", type=float, default=None,
                    help="classifier-free guidance scale (1.0=off; needs a cond_dropout fine-tune)")
    ap.add_argument("--test_dir", default=None,
                    help="full-GT dir forwarded to plot3d (default F3; datasets3d/c3_iso/test for C3)")
    ap.add_argument("--meta", default=None,
                    help="meta json forwarded to plot3d (default F3; datasets3d/c3_iso_meta.json for C3)")
    args = ap.parse_args()

    model = args.model or latest_ema()
    ch = args.num_channels or (128 if (args.single_unet or args.adapter_unet) else None)
    arch = ("adapter_U " + f"{ch}ch" if args.adapter_unet else
            (f"single_unet(concat_U) {ch}ch" if args.single_unet else "dual(condition_U)"))
    print(f"model: {model}   arch: {arch}   patch: {args.patch}   tag: {args.tag or '-'}\n")

    results = {}
    for method in args.methods:
        cfg = METHODS[method]
        for pat in args.patterns:
            print(f"========== {pat}  {method}  (reconstruct {args.patch}) ==========", flush=True)
            base = yaml.safe_load(open(BASE_CONF))
            base["model_path"] = model
            if args.single_unet:
                base["single_unet"] = True
            if args.adapter_unet:
                base["adapter_unet"] = True
            if ch:
                base["num_channels"] = ch
            base["use_ddim"] = cfg["use_ddim"]
            base["timestep_respacing"] = cfg["respacing"]
            base["schedule_jump_params"] = dict(t_T=cfg["t_T"], n_sample=1,
                                                jump_length=10, jump_n_sample=cfg["U"])
            if args.cfg_scale is not None:
                base["cfg_scale"] = args.cfg_scale
            ev = base["data"]["eval"]["f3_eval"]
            ev["gt_path"] = f"../{args.eval_root}/{pat}/gt"
            ev["mask_path"] = f"../{args.eval_root}/{pat}/mask"
            ev["max_len"] = 1
            yaml.safe_dump(base, open(TMP_CONF, "w"))

            suffix = f"{method}_{args.tag}" if args.tag else method
            for f in glob.glob(os.path.join(LOG, "*.npy")):
                os.remove(f)
            subprocess.run([sys.executable, "reconstruction.py", "--conf_path", "confs/_tmp_viz.yml"],
                           cwd=SEIS, check=True)
            p3_cmd = [sys.executable, os.path.join(HERE, "plot3d.py"),
                      "--pattern", pat, "--patch", args.patch, "--suffix", suffix,
                      "--eval_root", args.eval_root]
            if args.test_dir:
                p3_cmd += ["--test_dir", args.test_dir]
            if args.meta:
                p3_cmd += ["--meta", args.meta]
            out = subprocess.run(p3_cmd, capture_output=True, text=True)
            print(out.stdout.strip())
            if out.returncode != 0:
                print(out.stderr[-800:])
            m = re.search(r"snr=(\S+) ssim=(\S+) rel_rmse=(\S+) rel_mae=(\S+) snr_full=(\S+)", out.stdout)
            results[(pat, method)] = tuple(float(x) for x in m.groups()) if m else (float("nan"),) * 5

    if os.path.exists(TMP_CONF):
        os.remove(TMP_CONF)

    print(f"\n===================== SUMMARY  (patch {args.patch}) =====================")
    print(f"{'pattern':11s} {'method':8s} {'SNR_full':>8} {'SNR_miss':>8} {'SSIM':>7} {'rel.RMSE%':>10} {'rel.MAE%':>9}")
    for pat in args.patterns:
        for method in args.methods:
            r = results[(pat, method)]
            print(f"{pat:11s} {method:8s} {r[4]:8.2f} {r[0]:8.2f} {r[1]:7.4f} {r[2]:10.1f} {r[3]:9.1f}")
    _sfx = f"_<method>_{args.tag}" if args.tag else "_<method>"
    print(f"\nmodel: {model}  ({arch})")
    print(f"PNGs in {os.path.join(ROOT, 'eval_viz')}/  named <pattern>_{args.patch}{_sfx}.png")


if __name__ == "__main__":
    main()
