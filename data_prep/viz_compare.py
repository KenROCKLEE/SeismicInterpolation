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
    "DDPM":   dict(use_ddim=False, respacing="250", t_T=250, U=10),
    "DDIM":   dict(use_ddim=True,  respacing="20",  t_T=20,  U=1),
    "DDIMU3": dict(use_ddim=True,  respacing="20",  t_T=20,  U=3),
}


def latest_ema():
    fs = glob.glob(os.path.join(SEIS, "mod3", "iso", "ema_0.9999_*.pt"))
    fs.sort(key=lambda p: int(re.search(r"_(\d+)\.pt$", p).group(1)))
    return "./mod3/iso/" + os.path.basename(fs[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default="patch_00000")
    ap.add_argument("--patterns", nargs="+", default=PATTERNS)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--model", default=None, help="default: latest EMA")
    args = ap.parse_args()

    model = args.model or latest_ema()
    print(f"model: {model}   patch: {args.patch}\n")

    results = {}
    for method in args.methods:
        cfg = METHODS[method]
        for pat in args.patterns:
            print(f"========== {pat}  {method}  (reconstruct {args.patch}) ==========", flush=True)
            base = yaml.safe_load(open(BASE_CONF))
            base["model_path"] = model
            base["use_ddim"] = cfg["use_ddim"]
            base["timestep_respacing"] = cfg["respacing"]
            base["schedule_jump_params"] = dict(t_T=cfg["t_T"], n_sample=1,
                                                jump_length=10, jump_n_sample=cfg["U"])
            ev = base["data"]["eval"]["f3_eval"]
            ev["gt_path"] = f"../eval/{pat}/gt"
            ev["mask_path"] = f"../eval/{pat}/mask"
            ev["max_len"] = 1
            yaml.safe_dump(base, open(TMP_CONF, "w"))

            for f in glob.glob(os.path.join(LOG, "*.npy")):
                os.remove(f)
            subprocess.run([sys.executable, "reconstruction.py", "--conf_path", "confs/_tmp_viz.yml"],
                           cwd=SEIS, check=True)
            out = subprocess.run([sys.executable, os.path.join(HERE, "plot3d.py"),
                                  "--pattern", pat, "--patch", args.patch, "--suffix", method],
                                 capture_output=True, text=True)
            print(out.stdout.strip())
            if out.returncode != 0:
                print(out.stderr[-800:])
            m = re.search(r"snr=(\S+) ssim=(\S+) rel_rmse=(\S+) rel_mae=(\S+)", out.stdout)
            results[(pat, method)] = tuple(float(x) for x in m.groups()) if m else (float("nan"),) * 4

    if os.path.exists(TMP_CONF):
        os.remove(TMP_CONF)

    print(f"\n===================== SUMMARY  (patch {args.patch}) =====================")
    print(f"{'pattern':11s} {'method':8s} {'SNR(dB)':>8} {'SSIM':>7} {'rel.RMSE%':>10} {'rel.MAE%':>9}")
    for pat in args.patterns:
        for method in args.methods:
            r = results[(pat, method)]
            print(f"{pat:11s} {method:8s} {r[0]:8.2f} {r[1]:7.4f} {r[2]:10.1f} {r[3]:9.1f}")
    print(f"\nPNGs in {os.path.join(ROOT, 'eval_viz')}/  named <pattern>_{args.patch}_<method>.png")


if __name__ == "__main__":
    main()
