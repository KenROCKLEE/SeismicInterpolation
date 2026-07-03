"""
DDIM respacing ablation: how few steps can DDIM use before quality drops?

Sweeps timestep_respacing (= t_T) at fixed U, reconstructs `max_len` patches of one
pattern per setting, and prints SNR / SSIM / NFE / wall-time. Find the knee of the
curve = the cheapest respacing that still matches the high-step quality.

Run (seisfusion env, streaming):
    conda run --no-capture-output -n seisfusion python data_prep/ddim_ablation.py --pattern random_50
    # options: --U 3 (with resampling), --respacings 10 20 50 100 250, --max_len 6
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
TMP_CONF = os.path.join(SEIS, "confs", "_tmp_abl.yml")
LOG = os.path.join(SEIS, "log")
sys.path.insert(0, SEIS)
from reconstruct.scheduler import get_schedule_jump   # noqa: E402


def latest_ema():
    fs = glob.glob(os.path.join(SEIS, "mod3", "iso", "ema_0.9999_*.pt"))
    fs.sort(key=lambda p: int(re.search(r"_(\d+)\.pt$", p).group(1)))
    return "./mod3/iso/" + os.path.basename(fs[-1])


def nfe(t_T, U, jl):
    s = get_schedule_jump(t_T=t_T, n_sample=1, jump_length=jl, jump_n_sample=U)
    return sum(1 for a, b in zip(s[:-1], s[1:]) if b < a)   # reverse steps = model calls


def grab(text, key):
    m = re.search(rf"^\s*{re.escape(key)}\s*:\s*([0-9.eE+-]+)", text, re.M)
    return float(m.group(1)) if m else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="random_50")
    ap.add_argument("--U", type=int, default=1, help="resampling count (1 = pure DDIM)")
    ap.add_argument("--respacings", nargs="+", type=int, default=[10, 20, 50, 100, 250])
    ap.add_argument("--max_len", type=int, default=6)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    model = args.model or latest_ema()
    print(f"model: {model}   pattern: {args.pattern}   U: {args.U}   patches: {args.max_len}\n")

    rows = []
    for R in args.respacings:
        jl = max(1, min(10, R // 2))
        base = yaml.safe_load(open(BASE_CONF))
        base["model_path"] = model
        base["use_ddim"] = True
        base["timestep_respacing"] = str(R)
        base["schedule_jump_params"] = dict(t_T=R, n_sample=1, jump_length=jl, jump_n_sample=args.U)
        ev = base["data"]["eval"]["f3_eval"]
        ev["gt_path"] = f"../eval/{args.pattern}/gt"
        ev["mask_path"] = f"../eval/{args.pattern}/mask"
        ev["max_len"] = args.max_len
        yaml.safe_dump(base, open(TMP_CONF, "w"))
        for f in glob.glob(os.path.join(LOG, "*.npy")):
            os.remove(f)

        n = nfe(R, args.U, jl)
        print(f"========== respacing {R}  (t_T={R}, U={args.U}, NFE={n}) ==========", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, "reconstruction.py", "--conf_path", "confs/_tmp_abl.yml"],
                       cwd=SEIS, check=True)
        wall = time.time() - t0
        out = subprocess.run([sys.executable, os.path.join(HERE, "eval_metrics.py"),
                              "--pattern", args.pattern], capture_output=True, text=True)
        snr, ssim = grab(out.stdout, "snr_db"), grab(out.stdout, "ssim")
        rows.append((R, n, wall, snr, ssim))
        print(f"   -> SNR {snr:.2f} dB   SSIM {ssim:.4f}   ({wall:.0f}s)\n")

    if os.path.exists(TMP_CONF):
        os.remove(TMP_CONF)

    print(f"=========== DDIM respacing ablation  ({args.pattern}, U={args.U}, {args.max_len} patches) ===========")
    print(f"{'respacing':>9} {'NFE':>6} {'wall(s)':>8} {'SNR(dB)':>8} {'SSIM':>7}")
    for R, n, wall, snr, ssim in rows:
        print(f"{R:>9} {n:>6} {wall:>8.0f} {snr:>8.2f} {ssim:>7.4f}")
    print("\nPick the smallest respacing whose SNR/SSIM is within ~0.3 dB of the largest.")


if __name__ == "__main__":
    main()
