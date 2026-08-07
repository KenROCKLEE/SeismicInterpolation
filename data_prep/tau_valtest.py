"""
tau_valtest.py -- honest val/test protocol for the tempering scalar tau.

The tau-sweep is tuned per pattern; reporting the best tau on the same patches it was chosen on is
test-set tuning. Here we split the 24 evaluation patches (deterministically, by patch id) into a VAL
half and a TEST half, pick tau* = argmax mean SNR_miss on VAL, and report TEST at tau*. Selection and
evaluation use DISJOINT patches (asserted). Pure re-analysis of the existing per-patch sweep CSVs -- no
GPU. We also report the a-priori fixed tau=0.25 (chosen before seeing any test data) as the safe default.

Run: conda run -n seisfusion python data_prep/tau_valtest.py
"""
import os, csv
import numpy as np

ROOT = "/media/motto/databox/jojo/Seismic_Interpolation"
RES = ROOT + "/eval_results"
PATS = ["random_50", "random_80", "consec_w8"]
TAUS = [0.02, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6, 1.0]     # 1.0 == plain RePaint (DDIM250U3)
# tag search order per dataset (first tag that has the (method,pattern) wins; all are seed-0, 24 patches)
TAGS = {"c3": ["csweep", "smoke", "smoke_c3consec"],
        "f3": ["f3sweep", "smoke_f3r50", "smoke_f3consec", "smoke_f3r80"]}


def _method(tau):
    return "DDIM250U3" if tau == 1.0 else f"DDIM250_USCALE{tau:g}"


def per_patch(ds, tau, pat):
    """{patch_id: SNR_miss} for one (tau, pattern), unioning the dataset's tags."""
    for tag in TAGS[ds]:
        f = f"{RES}/{tag}_{_method(tau)}.csv"
        if os.path.exists(f):
            d = {r["patch"]: float(r["snr_db"]) for r in csv.DictReader(open(f)) if r["pattern"] == pat}
            if d:
                return d
    return {}


def run(ds):
    rows, have = [], True
    for pat in PATS:
        data = {t: per_patch(ds, t, pat) for t in TAUS}
        common = sorted(set.intersection(*[set(d) for d in data.values()]) if all(data.values()) else set())
        if len(common) < 4:
            print(f"  [{ds} {pat}] insufficient sweep data ({len(common)} patches) -- skipped "
                  f"(run the {ds} tau-sweep first)")
            have = False
            continue
        val = [p for i, p in enumerate(common) if i % 2 == 0]     # deterministic interleaved split
        test = [p for i, p in enumerate(common) if i % 2 == 1]
        assert not (set(val) & set(test)), "val/test overlap!"
        vmean = {t: np.mean([data[t][p] for p in val]) for t in TAUS}
        tmean = {t: np.mean([data[t][p] for p in test]) for t in TAUS}
        tau_star = max(TAUS, key=lambda t: vmean[t])              # selected on VAL only
        rows.append((pat, len(val), len(test), tau_star,
                     tmean[tau_star], tmean[0.25], tmean[1.0]))
    return rows, have


print("Val/test protocol: tau* chosen on the VAL half, reported on the disjoint TEST half.")
print("(fixed tau=0.25 is a-priori; tau=1.0 is plain RePaint.)\n")
for ds in ("c3", "f3"):
    print(f"===== {ds.upper()} =====")
    rows, _ = run(ds)
    if rows:
        print(f"| pattern | n_val | n_test | tau* (on val) | TEST @tau* | TEST @0.25 | TEST @tau=1 | gain vs tau=1 |")
        print(f"|---|---|---|---|---|---|---|---|")
        for pat, nv, nt, ts, a, b, c in rows:
            print(f"| {pat} | {nv} | {nt} | {ts:g} | {a:.2f} | {b:.2f} | {c:.2f} | +{a-c:.2f} |")
    print()
