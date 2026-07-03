"""
DDPM vs DDIM vs DDIM(U=3) — averaged metrics over N patches (numbers only, no viz).
Confirms the sampling study with stable averages and reports known_err (leak check).

DDIM/DDIMU3 are ~60-120x cheaper than DDPM, so use a large --max_len for them and a
smaller one for DDPM if time-limited (run separately with --methods).

Run (seisfusion env):
    python data_prep/metrics_compare.py --max_len 24 --methods DDIM DDIMU3
    python data_prep/metrics_compare.py --max_len 8  --methods DDPM
"""
import os
import re
import sys
import glob
import time
import argparse
import subprocess
import yaml

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
SEIS = os.path.join(ROOT, "SeisFusion")
BASE_CONF = os.path.join(SEIS, "confs", "reconstruction_f3.yml")
TMP_CONF = os.path.join(SEIS, "confs", "_tmp_mc.yml")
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


def grab(text, key):
    m = re.search(rf"^\s*{re.escape(key)}\s*:\s*([0-9.eE+-]+)", text, re.M)
    return float(m.group(1)) if m else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_len", type=int, default=24)
    ap.add_argument("--patterns", nargs="+", default=PATTERNS)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    model = args.model or latest_ema()
    print(f"model: {model}   patches: {args.max_len}\n")
    rows = []
    for method in args.methods:
        cfg = METHODS[method]
        for pat in args.patterns:
            base = yaml.safe_load(open(BASE_CONF))
            base["model_path"] = model
            base["use_ddim"] = cfg["use_ddim"]
            base["timestep_respacing"] = cfg["respacing"]
            base["schedule_jump_params"] = dict(t_T=cfg["t_T"], n_sample=1,
                                                jump_length=10, jump_n_sample=cfg["U"])
            ev = base["data"]["eval"]["f3_eval"]
            ev["gt_path"] = f"../eval/{pat}/gt"; ev["mask_path"] = f"../eval/{pat}/mask"
            ev["max_len"] = args.max_len
            yaml.safe_dump(base, open(TMP_CONF, "w"))
            for f in glob.glob(os.path.join(LOG, "*.npy")):
                os.remove(f)
            print(f"-- {pat} {method} ({args.max_len} patches) --", flush=True)
            t0 = time.time()
            subprocess.run([sys.executable, "reconstruction.py", "--conf_path", "confs/_tmp_mc.yml"],
                           cwd=SEIS, check=True)
            out = subprocess.run([sys.executable, os.path.join(HERE, "eval_metrics.py"), "--pattern", pat],
                                 capture_output=True, text=True)
            rows.append((pat, method, grab(out.stdout, "snr_db"), grab(out.stdout, "ssim"),
                         grab(out.stdout, "known_max_abs_err"), time.time() - t0))

    if os.path.exists(TMP_CONF):
        os.remove(TMP_CONF)

    print(f"\n========= AVERAGED METRICS  ({args.max_len} patches) =========")
    print(f"{'pattern':11s} {'method':8s} {'SNR(dB)':>8} {'SSIM':>7} {'known_err':>10} {'wall(s)':>8}")
    for pat in args.patterns:
        for method in args.methods:
            for r in rows:
                if r[0] == pat and r[1] == method:
                    print(f"{pat:11s} {method:8s} {r[2]:8.2f} {r[3]:7.4f} {r[4]:10.3g} {r[5]:8.0f}")


if __name__ == "__main__":
    main()
