"""
fig_tau_sweep.py -- headline figure: SNR_miss vs the resampling re-noise fraction tau (seed 0, 750 NFE).

Top row  = SEG C3 (synthetic), with the OAR + permuted controls: constant / OAR (at its field mean) /
           permuted all fall on ONE curve -> only the average re-noise matters. The shaded band is the
           low-tau region OAR/permuted physically cannot reach.
Bottom row = F3 (real field), constant-tau sweep -> the effect replicates on real data.
Both: full-strength resampling (tau=1, circled) is suboptimal for every pattern; the optimum is
pattern-dependent.  No GPU.  ->  paper/figures/fig_tau_sweep.png
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/media/motto/databox/jojo/Seismic_Interpolation"
RES = ROOT + "/eval_results"
PATS = ["random_50", "random_80", "consec_w8"]
TITLE = {"random_50": "50% random missing", "random_80": "80% random missing", "consec_w8": "consecutive gap"}
MU = {"random_50": 0.259, "random_80": 0.333, "consec_w8": 0.625}     # C3 OAR field means (x-map for OAR/perm)
CTAU = [0.02, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6]                        # constant-tau sweep points (<1)
OARW = {0.0: "DDIM250U3_OAR_w0.0", 0.1: "DDIM250U3_OAR_w0.1", 0.3: "DDIM250U3_OAR_w0.3",
        0.5: "DDIM250U3_OAR_w0.5", 0.7: "DDIM250U3_OAR_w0.7"}
PERMW = {0.0: "DDIM250_OARPERM", 0.1: "DDIM250_OARPERM_w0.1", 0.3: "DDIM250_OARPERM_w0.3",
         0.5: "DDIM250_OARPERM_w0.5", 0.7: "DDIM250_OARPERM_w0.7"}
C3TAGS = ["csweep", "smoke", "smoke_c3consec"]
F3TAGS = ["f3sweep"]
GREEN, BLUE, RED = "#2e7d32", "#1565c0", "#c62828"


def load(method, tags):
    snr = {}
    for tag in tags:
        f = f"{RES}/{tag}_{method}.csv"
        if not os.path.exists(f):
            continue
        rows = {}
        for r in csv.DictReader(open(f)):
            rows.setdefault(r["pattern"], []).append(float(r["snr_db"]))
        for p, v in rows.items():
            snr.setdefault(p, float(np.mean(v)))
    return snr


def load_ppk(method, tags):
    """{pattern: {patch: snr_miss}} (first tag holding the pattern wins) -> for PAIRED CI bands."""
    out = {}
    for tag in tags:
        f = f"{RES}/{tag}_{method}.csv"
        if not os.path.exists(f):
            continue
        rows = {}
        for r in csv.DictReader(open(f)):
            rows.setdefault(r["pattern"], {})[r["patch"]] = float(r["snr_db"])
        for p, v in rows.items():
            out.setdefault(p, v)
    return out


def const_curve(tags):
    d = {t: load_ppk(f"DDIM250_USCALE{t:g}", tags) for t in CTAU}
    d[1.0] = load_ppk("DDIM250U3", tags)                            # tau=1 == plain RePaint
    return d


c3_const = const_curve(C3TAGS)
c3_oar = {w: load(m, C3TAGS) for w, m in OARW.items()}
c3_perm = {w: load(m, C3TAGS) for w, m in PERMW.items()}
f3_const = const_curve(F3TAGS)
f3_oar = {w: load(m, F3TAGS) for w, m in OARW.items()}
f3_perm = {w: load(m, F3TAGS) for w, m in PERMW.items()}

fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.3))


def plot_const(ax, const, p):
    """Mean curve + a 95% PAIRED bootstrap CI band: the uncertainty of the gain over $\tau{=}1$, anchored
    at the $\tau{=}1$ mean (zero width there). The absolute-mean CI is dominated by patch heterogeneity and
    would hide this paired effect, so we band the difference instead."""
    ref = const[1.0].get(p, {})
    ts = [t for t in sorted(const) if const.get(t, {}).get(p)]
    rng = np.random.default_rng(0)
    ys, lo, hi = [], [], []
    for t in ts:
        vt = const[t][p]
        common = [k for k in vt if k in ref]
        ys.append(float(np.mean([vt[k] for k in common])))
        anchor = float(np.mean([ref[k] for k in common]))
        d = np.array([vt[k] - ref[k] for k in common])
        bs = d[rng.integers(0, len(d), size=(2000, len(d)))].mean(axis=1)
        lo.append(anchor + np.percentile(bs, 2.5)); hi.append(anchor + np.percentile(bs, 97.5))
    ax.fill_between(ts, lo, hi, color=GREEN, alpha=0.18, lw=0, zorder=1)      # paired-gain CI band
    ax.plot(ts, ys, "o-", color=GREEN, lw=2.3, ms=6, zorder=3)
    ax.scatter([1.0], [ys[ts.index(1.0)]], s=80, facecolors="none", edgecolors="k", lw=1.5, zorder=6)
    sub = {t: ys[i] for i, t in enumerate(ts) if t < 1.0}
    bc = max(sub, key=sub.get)
    ax.annotate(f"best $\\tau{{=}}{bc:g}$", (bc, sub[bc]), textcoords="offset points",
                xytext=(9, -12), fontsize=8.5, color=GREEN)
    ax.grid(ls=":", alpha=0.5); ax.set_xlim(-0.03, 1.05)


def plot_controls(ax, oar, perm, p):
    """OAR (open squares) + permuted (diamonds) at their field mean, plus the unreachable-region shading.
    Skips gracefully when a dataset has no control runs yet (e.g. F3 before the sweep lands)."""
    ws = [w for w in sorted(oar) if p in oar[w]]
    pw = [w for w in sorted(perm) if p in perm[w]]
    if not ws and not pw:
        return
    ax.axvspan(-0.03, MU[p], color="0.90", zorder=0)
    ax.text(MU[p] / 2, 0.04, "OAR / permuted\ncannot reach", ha="center", va="bottom",
            transform=ax.get_xaxis_transform(), fontsize=7, color="0.45")
    if ws:
        ax.plot([w + (1 - w) * MU[p] for w in ws], [oar[w][p] for w in ws], "s", color=BLUE,
                ms=7.5, mfc="none", mew=1.7, zorder=4)
    if pw:
        ax.plot([w + (1 - w) * MU[p] for w in pw], [perm[w][p] for w in pw], "D", color=RED,
                ms=6, alpha=0.9, zorder=5)


# Row 0: C3 (with OAR/permuted controls)
for ax, p in zip(axes[0], PATS):
    plot_controls(ax, c3_oar, c3_perm, p)
    plot_const(ax, c3_const, p)
    ax.set_title(TITLE[p], fontsize=11)

# Row 1: F3 (controls appear once the F3 sweep lands; const curve always)
for ax, p in zip(axes[1], PATS):
    plot_controls(ax, f3_oar, f3_perm, p)
    plot_const(ax, f3_const, p)
    ax.set_xlabel("re-noise fraction  $\\tau$", fontsize=10)

axes[0][0].set_ylabel("SEG C3 (synthetic)\nSNR$_{\\mathrm{miss}}$ (dB)", fontsize=10)
axes[1][0].set_ylabel("F3 (real field)\nSNR$_{\\mathrm{miss}}$ (dB)", fontsize=10)

_h = [plt.Line2D([0], [0], color=GREEN, marker="o", lw=2.3, ms=6, label="constant $\\tau$"),
      plt.Line2D([0], [0], color=BLUE, marker="s", mfc="none", mew=1.7, ls="none", ms=7.5,
                 label="OAR (field mean)"),
      plt.Line2D([0], [0], color=RED, marker="D", ls="none", ms=6, label="permuted (field mean)"),
      plt.Line2D([0], [0], color="k", marker="o", mfc="none", mew=1.5, ls="none", ms=8,
                 label="full strength ($\\tau{=}1$)")]
axes[0][0].legend(handles=_h, fontsize=7.0, loc="lower left")

fig.tight_layout()
out = ROOT + "/paper/figures/fig_tau_sweep.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
