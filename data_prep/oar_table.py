"""Aggregate an OAR (or any) run_eval sweep into one comparison table with PAIRED stats.

Reads eval_results/<tag>_<method>.csv (per-patch rows written by run_eval.py --tag), and for each
method reports mean SNR_miss per pattern plus the PAIRED per-patch delta vs a baseline method
(mean +/- SEM over the shared patches). Reconstruction is unseeded, so pairing by patch is what
tells you whether a gain is real signal or run-to-run sampling noise. ssim_miss and known_err shown.

Run (read-only):
    python data_prep/oar_table.py --tag c3_oar_smoke c3_oar250
    python data_prep/oar_table.py --tag c3_oar_smoke c3_oar250 --baseline DDIM250U3   # isolate OAR's stack
"""
import os
import csv
import glob
import math
import argparse
from collections import defaultdict

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "eval_results")
PATTERNS = ["consec_w8", "random_50", "random_80"]


def load(tags):
    """method -> pattern -> {"snr": {patch:val}, "ssim": {patch:val}, "kerr": float}, across tags.
    If a method appears under several tags, the earlier tag wins (no double-counting)."""
    per = defaultdict(lambda: defaultdict(lambda: {"snr": {}, "ssim": {}, "kerr": 0.0}))
    have = set()
    for tag in tags:
        for path in sorted(glob.glob(os.path.join(RESULTS, f"{tag}_*.csv"))):
            with open(path) as f:
                rows = list(csv.DictReader(f))
            if not rows or rows[0]["method"] in have:
                continue
            have.add(rows[0]["method"])
            for r in rows:
                m, p, pt = r["method"], r["pattern"], r["patch"]
                per[m][p]["snr"][pt] = float(r["snr_db"])
                per[m][p]["ssim"][pt] = float(r["ssim_miss"])
                per[m][p]["kerr"] = max(per[m][p]["kerr"], abs(float(r["known_max_abs_err"])))
    return per


def _mean(d):
    return sum(d.values()) / len(d) if d else float("nan")


def paired(mvals, bvals):
    """mean and SEM of per-patch (method - baseline) over shared patches."""
    common = sorted(set(mvals) & set(bvals))
    if not common:
        return float("nan"), float("nan"), 0
    ds = [mvals[k] - bvals[k] for k in common]
    mu = sum(ds) / len(ds)
    if len(ds) > 1:
        var = sum((x - mu) ** 2 for x in ds) / (len(ds) - 1)
        sem = math.sqrt(var / len(ds))
    else:
        sem = float("nan")
    return mu, sem, len(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", required=True,
                    help="one or more run_eval --tag prefixes; a method under several tags is taken "
                         "from the first")
    ap.add_argument("--baseline", default="DDIMU3", help="method to pair against")
    ap.add_argument("--patterns", nargs="+", default=PATTERNS)
    ap.add_argument("--sort", default="random_50", help="pattern to sort by (SNR_miss desc)")
    ap.add_argument("--tol", type=float, default=0.10, help="max allowed dB loss on other patterns")
    args = ap.parse_args()

    data = load(args.tag)
    if not data:
        raise SystemExit(f"no CSVs matched eval_results/{{{','.join(args.tag)}}}_*.csv")
    if args.baseline not in data:
        raise SystemExit(f"baseline {args.baseline} not found among: {sorted(data)}")
    base = data[args.baseline]

    def snr(m, p):
        return _mean(data[m][p]["snr"]) if p in data[m] else float("nan")

    def dpair(m, p):
        return paired(data[m].get(p, {}).get("snr", {}), base.get(p, {}).get("snr", {}))

    methods = [args.baseline] + sorted((m for m in data if m != args.baseline),
                                       key=lambda m: -snr(m, args.sort))

    print(f"\nOAR sweep — tags={'+'.join(args.tag)}, baseline={args.baseline}")
    print("SNR_miss dB; (Δ±SEM) = paired per-patch mean difference vs baseline. '**' = |Δ|>2·SEM.\n")
    w = 22
    hdr = f"{'method':<{w}}" + "".join(f"{p:>24}" for p in args.patterns) + f"{'r50ssim':>9}{'kerr':>7} win"
    print(hdr)
    print("-" * len(hdr))
    for m in methods:
        cells = ""
        for p in args.patterns:
            s = snr(m, p)
            if m == args.baseline:
                cells += f"{s:>24.3f}"
            else:
                mu, sem, _ = dpair(m, p)
                sig = "**" if (sem == sem and sem > 0 and abs(mu) > 2 * sem) else "  "
                cells += f"{s:>8.3f} ({mu:+.2f}±{sem:.2f}){sig}"
        r50s = _mean(data[m].get("random_50", {}).get("ssim", {}))
        kerr = max((data[m].get(p, {}).get("kerr", 0.0) for p in args.patterns), default=0.0)
        win = ""
        if m != args.baseline:
            others = [p for p in args.patterns if p != "random_50"]
            mu50, sem50, _ = dpair(m, "random_50")
            if mu50 > 2 * (sem50 or 0) and all(dpair(m, p)[0] >= -args.tol for p in others):
                win = " ✓"
        print(f"{m:<{w}}{cells}{r50s:>9.4f}{kerr:>7.0e}{win}")

    print("\nbest per pattern (SNR_miss):")
    for p in args.patterns:
        bm = max(data, key=lambda m: snr(m, p))
        print(f"  {p:12s} {bm:26s} {snr(bm,p):7.3f}  (baseline {snr(args.baseline,p):7.3f})")
    print("\n✓ = significant random_50 gain (>2·SEM) with ≤tol loss elsewhere. kerr must be 0.")


if __name__ == "__main__":
    main()
