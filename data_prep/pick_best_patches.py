"""
Rank patches from a per-patch eval CSV (eval_results/<tag>_<method>.csv) by their
MEAN metric across the missing patterns, and write a make_eval_set-compatible
manifest of the top-K (or bottom-K with --worst).

Use: build a small "best-N" subset for a fast sampler ablation (e.g. so DDPM runs
in ~20 min instead of ~4 h). NOTE: a best-N subset is a SELECTED subset — report
it as a showcase / sampler-comparison, NOT the honest headline (use the full-set
mean for that). Sampler DELTAS remain valid on any fixed subset.

Run:
    conda run -n seisfusion python data_prep/pick_best_patches.py \
        --csv eval_results/c3_dual64_DDIMU3.csv --k 6 --out c3eval6/best6_patches.json
"""
import os
import csv
import json
import argparse
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="per-patch eval CSV from run_eval (--tag)")
    ap.add_argument("--k", type=int, default=6, help="how many patches to pick")
    ap.add_argument("--rank_by", default="snr_db",
                    help="column ranked by its mean across patterns (default snr_db = missing SNR)")
    ap.add_argument("--tiebreak", default="ssim_miss", help="secondary sort column (mean)")
    ap.add_argument("--worst", action="store_true", help="pick the WORST K instead of the best")
    ap.add_argument("--out", required=True, help="output manifest json")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    if not rows:
        raise SystemExit(f"empty CSV: {args.csv}")
    by_patch = defaultdict(list)
    for r in rows:
        by_patch[r["patch"]].append(r)

    scored = []
    for name, rs in by_patch.items():
        prim = sum(float(r[args.rank_by]) for r in rs) / len(rs)
        tie = sum(float(r[args.tiebreak]) for r in rs) / len(rs)
        scored.append((name, prim, tie, len(rs)))
    # best = high primary then high tiebreak; --worst reverses
    scored.sort(key=lambda x: (x[1], x[2]), reverse=not args.worst)
    picks = scored[:args.k]
    n_patterns = len(next(iter(by_patch.values())))

    out = dict(source_csv=os.path.basename(args.csv), rank_by=args.rank_by,
               tiebreak=args.tiebreak, worst=args.worst, k=args.k,
               patches=[dict(name=n, mean_snr=round(p, 3), mean_ssim_miss=round(t, 4))
                        for n, p, t, _ in picks])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)

    tag = "WORST" if args.worst else "BEST"
    print(f"{tag} {len(picks)} of {len(by_patch)} patches by mean {args.rank_by} "
          f"(across {n_patterns} patterns) -> {args.out}")
    print(f"{'patch':14s} {'mean_'+args.rank_by:>14} {'mean_'+args.tiebreak:>16}")
    for n, p, t, _ in picks:
        print(f"{n:14s} {p:14.3f} {t:16.4f}")


if __name__ == "__main__":
    main()
