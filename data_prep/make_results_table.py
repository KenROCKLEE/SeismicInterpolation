"""
D1 — paired results table (CSV -> markdown).

Reads two per-run CSVs written by run_eval.py (--tag) and, per pattern, reports
each variant's SNR / ssim_miss (mean±std) plus the PAIRED difference (B-A)
computed patch-by-patch — the decision statistic for the dev eval, because
pairing on the same patches+masks cancels patch-to-patch variance
(ROADMAP Sec. 1).

The two CSVs must share pattern+patch rows (same eval set). This also serves as
the reusable results-table template for every later A/B in the sprint.

Run:
    python data_prep/make_results_table.py \
        --a eval_results/d1_dual64_DDIMU3.csv \
        --b eval_results/d1_single128_DDIMU3.csv \
        --out eval_results/d1_baseline_table.md
"""
import os
import csv
import argparse
import statistics as st

PATTERN_ORDER = ["consec_w8", "random_50", "random_80"]


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    variant = rows[0]["variant"] if rows else os.path.basename(path)
    method = rows[0]["method"] if rows else "?"
    by = {}
    for r in rows:
        by.setdefault(r["pattern"], {})[r["patch"]] = r
    return variant, method, by


def ms(vals):
    m = st.mean(vals)
    s = st.pstdev(vals) if len(vals) > 1 else 0.0
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline run CSV (e.g. dual-64)")
    ap.add_argument("--b", required=True, help="comparison run CSV (e.g. single-128)")
    ap.add_argument("--out", default=None, help="write markdown here (else print only)")
    args = ap.parse_args()

    va, ma, A = load(args.a)
    vb, mb, B = load(args.b)
    method = ma if ma == mb else f"{ma}/{mb}"
    patterns = [p for p in PATTERN_ORDER if p in A and p in B] or sorted(set(A) & set(B))

    L = []
    L.append(f"# D1 paired eval — {vb} vs {va}  (method: {method})\n")
    L.append(f"A = **{va}** (`{os.path.basename(args.a)}`)  ·  "
             f"B = **{vb}** (`{os.path.basename(args.b)}`)\n")
    L.append("| pattern | variant | SNR(dB) mean±std | ssim_miss mean±std | known_err |")
    L.append("|---|---|---|---|---|")
    diffs = {}
    for p in patterns:
        common = sorted(set(A[p]) & set(B[p]))
        for label, table in [(va, A), (vb, B)]:
            snr = [float(table[p][k]["snr_db"]) for k in common]
            sm = [float(table[p][k]["ssim_miss"]) for k in common]
            ke = max(float(table[p][k]["known_max_abs_err"]) for k in common)
            (sm_m, sm_s), (snr_m, snr_s) = ms(sm), ms(snr)
            L.append(f"| {p} | {label} | {snr_m:.2f} ± {snr_s:.2f} "
                     f"| {sm_m:.4f} ± {sm_s:.4f} | {ke:.2g} |")
        d_snr = [float(B[p][k]["snr_db"]) - float(A[p][k]["snr_db"]) for k in common]
        d_sm = [float(B[p][k]["ssim_miss"]) - float(A[p][k]["ssim_miss"]) for k in common]
        diffs[p] = (ms(d_snr), ms(d_sm), len(common))

    L.append("")
    L.append(f"## Paired difference  (B−A = {vb} − {va}, per patch)\n")
    L.append("| pattern | n | ΔSNR(dB) mean±std | Δssim_miss mean±std | verdict |")
    L.append("|---|---|---|---|---|")
    for p in patterns:
        (dsnr_m, dsnr_s), (dsm_m, dsm_s), n = diffs[p]
        verdict = "B better" if dsnr_m > 0 else ("A better" if dsnr_m < 0 else "tie")
        L.append(f"| {p} | {n} | {dsnr_m:+.2f} ± {dsnr_s:.2f} "
                 f"| {dsm_m:+.4f} ± {dsm_s:.4f} | {verdict} |")
    L.append("")
    L.append("<sub>Metrics on the missing region only. known_err must be 0.0 for every "
             "variant (hard-consistency pinning). Paired std reflects patch-to-patch "
             "spread of the gap; a gap smaller than its std is not yet significant at n patches.</sub>")

    text = "\n".join(L)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, "w").write(text + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
