"""
fig_cost.py -- cost/quality frontier for Tempered Resampling, all three missing patterns.

SNR_miss vs NFE (= steps x U), per dataset (rows) x pattern (cols). The SHARED points (DDIM-250 tau=1 @750,
DDPM @2500, tempered @750) are read from paper/tables/cells.csv -- the SAME tidy CSV that generates Table I
(via make_table_tex.py) -- so the figure and table can never diverge. Only the low-NFE frontier extras
(60/150/300) are loaded here, from the sampler-ablation tags (they have no Table I equivalent).

Run make_table_tex.py FIRST (it writes cells.csv), then:
  conda run -n seisfusion python data_prep/fig_cost.py   ->  paper/figures/fig_cost.png
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/media/motto/databox/jojo/Seismic_Interpolation"
RES = ROOT + "/eval_results"
GREEN, GREY, INK = "#2e7d32", "#5f6368", "#202124"
PATS = [("random_50", "50% random"), ("random_80", "80% random"), ("consec_w8", "consecutive gap")]

# SHARED canonical cells (single source of truth = Table I)
CELLS = {(r["dataset"], r["pattern"], r["method"]): float(r["snr_miss"])
         for r in csv.DictReader(open(ROOT + "/paper/tables/cells.csv"))}


def cell(ds, pat, m):
    return CELLS.get((ds, pat, m))


# low-NFE frontier extras (Fig-4 only; not in Table I) from the sampler-ablation tags
EXTRA = {"c3": "c3_24_samp_oracle", "f3": "f3_24_samp"}


def extra(ds, method, pat):
    f = f"{RES}/{EXTRA[ds]}_{method}.csv"
    if not os.path.exists(f):
        return None
    v = [float(r["snr_db"]) for r in csv.DictReader(open(f)) if r["pattern"] == pat]
    return float(np.mean(v)) if v else None


DS = {"SEG C3 (synthetic)": dict(key="c3", ddim=[("DDIMU3", 60), ("DDIM50U3", 150), ("DDIM100U3", 300)]),
      "F3 (real field)":    dict(key="f3", ddim=[("DDIMU3", 60), ("DDIM100U3", 300)])}

fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.0))
for ri, (dtitle, d) in enumerate(DS.items()):
    ds = d["key"]
    for ci, (pat, ptitle) in enumerate(PATS):
        ax = axes[ri][ci]
        xs = [nfe for _, nfe in d["ddim"]] + [750]                 # extras + the shared 750 point
        ys = [extra(ds, m, pat) for m, _ in d["ddim"]] + [cell(ds, pat, "DDIM250U3")]
        ax.plot(xs, ys, "o-", color=GREY, lw=1.8, ms=5.5, label=r"DDIM resampling ($\tau{=}1$)", zorder=3)
        dy = cell(ds, pat, "DDPM")
        ax.plot(2500, dy, "s", color=INK, ms=8, label="DDPM (reference)", zorder=4)
        ax.axhline(dy, ls=":", color=INK, lw=1.0, alpha=0.55)
        ty = cell(ds, pat, "DDIM250_USCALE0.25")
        ax.plot(750, ty, "*", color=GREEN, ms=17, mec="white", mew=0.8,
                label=r"tempered ($\tau{=}0.25$)", zorder=5)
        ax.annotate("", xy=(750, ty), xytext=(750, dy), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.4))
        ax.text(880, (ty + dy) / 2, f"{ty - dy:+.1f} dB", color=GREEN, fontsize=8.3, va="center")
        ax.set_xscale("log")
        ax.set_xticks([60, 150, 300, 750, 2500]); ax.set_xticklabels(["60", "", "300", "750", "2500"], fontsize=8)
        ax.grid(ls=":", alpha=0.5); ax.margins(x=0.12)
        if ri == 0:
            ax.set_title(ptitle, fontsize=11)
        if ri == 1:
            ax.set_xlabel("NFE ($=$ steps $\\times$ $U$)", fontsize=9.5)
    axes[ri][0].set_ylabel(f"{dtitle}\nSNR$_{{\\mathrm{{miss}}}}$ (dB)", fontsize=9.5)
axes[0][0].legend(fontsize=7.6, loc="lower right")
fig.tight_layout()
out = ROOT + "/paper/figures/fig_cost.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
print("shared points (must equal Table I): DDIM@750 / DDPM@2500 / tempered@750")
for ds in ("c3", "f3"):
    for pat, _ in PATS:
        print(f"  {ds} {pat:10s} {cell(ds,pat,'DDIM250U3'):.2f} / {cell(ds,pat,'DDPM'):.2f} / "
              f"{cell(ds,pat,'DDIM250_USCALE0.25'):.2f}")
