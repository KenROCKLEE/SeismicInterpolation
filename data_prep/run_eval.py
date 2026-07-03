"""
Step 1.6 — one-shot evaluation across all missing patterns.

For each pattern (consec_w8, random_50, random_80) it: writes a temp config with
that pattern's gt/mask, clears log/, runs reconstruction.py, runs eval_metrics.py,
then prints a single summary table. Auto-picks the latest EMA checkpoint.
No manual config edits, check it once.

Run (in the seisfusion env, from anywhere):
    conda run -n seisfusion python data_prep/run_eval.py
    conda run -n seisfusion python data_prep/run_eval.py --max_len 24
    conda run -n seisfusion python data_prep/run_eval.py --model ./mod3/iso/ema_0.9999_165809.pt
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
TMP_CONF = os.path.join(SEIS, "confs", "_tmp_eval.yml")
LOG = os.path.join(SEIS, "log")
PATTERNS = ["consec_w8", "random_50", "random_80"]


def latest_ema():
    fs = glob.glob(os.path.join(SEIS, "mod3", "iso", "ema_0.9999_*.pt"))
    if not fs:
        return None
    fs.sort(key=lambda p: int(re.search(r"_(\d+)\.pt$", p).group(1)))
    return "./mod3/iso/" + os.path.basename(fs[-1])


def grab(text, key):
    m = re.search(rf"^\s*{re.escape(key)}\s*:\s*([0-9.eE+-]+)", text, re.M)
    return float(m.group(1)) if m else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="model_path (default: latest EMA)")
    ap.add_argument("--max_len", type=int, default=None, help="patches per pattern (default: config)")
    ap.add_argument("--patterns", nargs="+", default=PATTERNS)
    args = ap.parse_args()

    base = yaml.safe_load(open(BASE_CONF))
    model = args.model or latest_ema()
    if model is None:
        sys.exit("no EMA checkpoint found in mod3/iso")
    base["model_path"] = model
    if args.max_len is not None:
        base["data"]["eval"]["f3_eval"]["max_len"] = args.max_len
    mlen = base["data"]["eval"]["f3_eval"]["max_len"]
    print(f"model: {model}   max_len: {mlen}   patterns: {args.patterns}\n")

    results = {}
    for p in args.patterns:
        print(f"========== {p}: reconstructing ({mlen} patches) ==========", flush=True)
        base["data"]["eval"]["f3_eval"]["gt_path"] = f"../eval/{p}/gt"
        base["data"]["eval"]["f3_eval"]["mask_path"] = f"../eval/{p}/mask"
        yaml.safe_dump(base, open(TMP_CONF, "w"))
        for f in glob.glob(os.path.join(LOG, "*.npy")):
            os.remove(f)
        subprocess.run([sys.executable, "reconstruction.py", "--conf_path", "confs/_tmp_eval.yml"],
                       cwd=SEIS, check=True)
        out = subprocess.run([sys.executable, os.path.join(HERE, "eval_metrics.py"), "--pattern", p],
                             capture_output=True, text=True)
        print(out.stdout)
        results[p] = {k: grab(out.stdout, k) for k in
                      ["snr_db", "psnr_db", "ssim", "known_max_abs_err"]}

    if os.path.exists(TMP_CONF):
        os.remove(TMP_CONF)

    print("\n===================== SUMMARY =====================")
    print(f"model: {os.path.basename(model)}   max_len: {mlen}")
    print(f"{'pattern':12s} {'SNR(dB)':>9} {'PSNR(dB)':>9} {'SSIM':>8} {'known_err':>10}")
    for p in args.patterns:
        r = results[p]
        print(f"{p:12s} {r['snr_db']:9.3f} {r['psnr_db']:9.3f} {r['ssim']:8.4f} {r['known_max_abs_err']:10.3g}")


if __name__ == "__main__":
    main()
