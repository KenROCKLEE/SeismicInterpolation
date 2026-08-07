"""
Step 1.6 / D1 — one-shot evaluation across all missing patterns.

For each pattern (consec_w8, random_50, random_80) it: writes a temp config with
that pattern's gt/mask, clears log/, runs reconstruction.py, runs eval_metrics.py,
then prints a summary table. Auto-picks the latest EMA checkpoint (dual mod3/iso).

D1 additions (all default OFF -> old behavior preserved):
  --patches {6,24}  dev set (eval6/, 6 diverse patches) or paper set (eval/, 24).
  --method  DDIMU3|DDIM|DDPM   set the sampler (default: whatever the conf says).
  --single_unet True --num_channels 128   evaluate a concat_U checkpoint.
  --variant / --tag   labels that land in the per-patch CSV so runs never clash.
When --tag is given, writes eval_results/<tag>_<method>.csv (one row per patch,
all patterns) + a paired-analysis-ready markdown block.

Run (in the seisfusion env, from anywhere):
    conda run -n seisfusion python data_prep/run_eval.py
    conda run -n seisfusion python data_prep/run_eval.py --max_len 24
    # D1 6-patch dual baseline:
    conda run -n seisfusion python data_prep/run_eval.py --patches 6 --method DDIMU3 \
        --model ./mod3/iso/ema_0.9999_256619.pt --variant dual64 --tag d1_dual64
"""
import os
import re
import csv
import sys
import glob
import argparse
import subprocess
import numpy as np
import yaml

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
SEIS = os.path.join(ROOT, "SeisFusion")
BASE_CONF = os.path.join(SEIS, "confs", "reconstruction_f3.yml")
TMP_CONF = os.path.join(SEIS, "confs", "_tmp_eval.yml")
RESULTS = os.path.join(ROOT, "eval_results")
LOG = os.path.join(SEIS, "log")
PATTERNS = ["consec_w8", "random_50", "random_80"]

# sampler presets (mirror data_prep/viz_compare.py)
METHODS = {
    "DDPM":   dict(use_ddim=False, respacing="250", t_T=250, U=10),
    "DDIM":   dict(use_ddim=True,  respacing="20",  t_T=20,  U=1),
    "DDIMU3": dict(use_ddim=True,  respacing="20",  t_T=20,  U=3),
    # DPM-Solver++ (data-prediction, order-2 multistep). sampler='dpmpp' routes to
    # diffusion.dpmpp_sample_loop. no-resample (U=1) = fast frontier; U=3 = DDIMU3 analog.
    "DPMPP2_20": dict(use_ddim=False, respacing="20", t_T=20, U=1, sampler="dpmpp", dpm_order=2),
    "DPMPP2_10": dict(use_ddim=False, respacing="10", t_T=10, U=1, sampler="dpmpp", dpm_order=2),
    "DPMPP2_U3": dict(use_ddim=False, respacing="20", t_T=20, U=3, sampler="dpmpp", dpm_order=2),
}
# DDIM TIMESTEP ablation (is 20 steps too short?): vary denoising steps at fixed U=3. NFE=steps*U.
# Isolates step count from resampling -> tests whether more DDIM steps close the DDPM gap.
for _s in (20, 50, 100, 250):
    METHODS[f"DDIM{_s}U3"] = dict(use_ddim=True, respacing=str(_s), t_T=_s, U=3)
# 250-step resampling controls: does OAR's SPATIAL re-noise weighting beat simply using LESS uniform
# resampling? DDIM250U1 = no resampling (250 NFE), DDIM250U2 = light (500 NFE). If OAR (U3, spatially
# reduced) > these, the gain is the observability-adaptive SPATIAL pattern, not just less resampling.
for _u in (1, 2):
    METHODS[f"DDIM250U{_u}"] = dict(use_ddim=True, respacing="250", t_T=250, U=_u)
# PLMS (Pseudo Linear Multi-Step / PNDM): variable-order Adams-Bashforth on eps + DDIM transfer.
# Same class as DPM-Solver++; RePaint resampling via U (jump_n_sample). NFE ~ steps*U.
for _s, _u in ((20, 1), (20, 3), (50, 1)):
    METHODS[f"PLMS{_s}" + ("" if _u == 1 else f"U{_u}")] = dict(
        use_ddim=False, respacing=str(_s), t_T=_s, U=_u, sampler="plms")

# S0 frontier: RePaint resampling sweep at FIXED DDIM-20 steps. NFE ~ 20*U (U=1 -> 20, U=10 -> 200;
# DDPM is ~2500). Tests the harmonization hypothesis head-on: if quality is harmonization-limited,
# SNR_miss climbs with U. If DDIMU10 reaches DDPM, resampling (not step count) is the whole story.
# Note DDIMU1 == the DDIM preset and DDIMU3 == the DDIMU3 preset (identical settings).
for _u in range(1, 11):
    METHODS[f"DDIMU{_u}"] = dict(use_ddim=True, respacing="20", t_T=20, U=_u)

# R2b: lambda-uniform no-resample step sweep. DPMPP{order}_{steps}L, NFE = steps.
for _o in (1, 2):
    for _n in (10, 20, 30, 50, 100):
        METHODS[f"DPMPP{_o}_{_n}L"] = dict(
            use_ddim=False, respacing="1000", t_T=1000, U=1,
            sampler="dpmpp", dpm_order=_o, dpm_steps=_n, dpm_lambda_uniform=True)
# lambda-uniform + RePaint resampling U=3 (the ablation-best order-1, and order-2 for
# contrast). NFE ~ (#nodes) * 3; #nodes for base 20/30/50 = 16/24/38.
for _o in (1, 2):
    for _n in (20, 30, 50):
        METHODS[f"DPMPP{_o}_{_n}L_U3"] = dict(
            use_ddim=False, respacing="1000", t_T=1000, U=1,
            sampler="dpmpp", dpm_order=_o, dpm_steps=_n, dpm_lambda_uniform=True,
            dpm_resample_U=3, dpm_jump_length=10)
# S1: x0-space projection (DDNM) variants. Same samplers, but pin the CLEAN known traces in
# x0-space each step (conf x0_proj=True) instead of / on top of RePaint's x_t injection. Tests
# whether x0-projection beats RePaint at matched NFE, and whether it RESCUES DPM-Solver++.
for _base in ["DDIM", "DDIMU3", "DDPM", "DPMPP2_20", "DPMPP2_10"]:
    METHODS[f"{_base}_X0"] = dict(METHODS[_base], x0_proj=True)          # RePaint + x0-proj (both)
# _X0only = PURE DDNM: x0-projection with RePaint's x_t injection turned OFF (no_repaint). Isolates
# the mechanism, and gives DPM-Solver++ the clean (uncorrupted) trajectory = the rescue hypothesis.
for _base in ["DDIM", "DDIMU3", "DPMPP2_20"]:
    METHODS[f"{_base}_X0only"] = dict(METHODS[_base], x0_proj=True, no_repaint=True)
# S2: LanPaint-style Langevin/BiG corrector on the DDIM-20 base. lan_inner inner iters/step
# (NFE ~ 20*(1+lan_inner)); lan_lambda = BiG strength (0 = pull-to-observed only = RePaint-like
# sanity; >0 = bidirectional). RePaint x_t injection kept ON (= LanPaint's snap-back step).
_LAN = {"DDIM_LAN5_L0": (5, 0.0), "DDIM_LAN5_L05": (5, 0.5), "DDIM_LAN5_L1": (5, 1.0),
        "DDIM_LAN5_L2": (5, 2.0), "DDIM_LAN10_L1": (10, 1.0)}
for _nm, (_li, _ll) in _LAN.items():
    METHODS[_nm] = dict(METHODS["DDIM"], lan_inner=_li, lan_lambda=_ll)

# OAR: Observability-Adaptive Resampling. Per-voxel RePaint resample intensity scaled by distance
# to the nearest observed trace (obs_resample in reconstruct/gaussian_diffusion._undo). w in [wmin,1]
# ramps over ~dref traces (gamma shapes it): well-observed voxels get LESS re-noise on the resampling
# jump, wide-gap interiors keep full. off -> bit-identical DDIMU3; NFE = base; known_err stays 0.
# 24-patch smoke (C3 oracle): OAR lifts well-observed random_50 ~+0.8 dB SNR_miss; too-low wmin / large
# dref over-cuts sparse random_80 (needs the resampling) -> hence the wmin x dref frontier ablation.
def _oar(base, wmin=0.7, gamma=1.0, dref=4.0):
    return dict(METHODS[base], obs_resample=True, obs_resample_wmin=wmin,
                obs_resample_gamma=gamma, obs_resample_dref=dref)
# core: wmin x dref grid (gamma=1, U=3)
for _wm in (0.5, 0.7, 0.85, 0.95):
    for _dr in (2, 4, 8):
        METHODS[f"OAR_w{_wm}_d{_dr}"] = _oar("DDIMU3", wmin=_wm, dref=float(_dr))
# gamma (ramp shape) sweep at the (wmin0.7, dref4, U3) center
for _g in (0.5, 2.0):
    METHODS[f"OAR_w0.7_d4_g{_g}"] = _oar("DDIMU3", wmin=0.7, gamma=_g, dref=4.0)
# resample-budget (U) interaction at the center; OAR is inert at U=1 (no resampling jump to modulate)
for _u in (2, 5):
    METHODS[f"OAR_w0.7_d4_U{_u}"] = _oar(f"DDIMU{_u}", wmin=0.7, dref=4.0)
# step-count interaction: OAR on the 250-step DDIM base. RESULT: OAR STACKS (+1.0 dB random_50 on top
# of 250 steps) and the 20-step random_80 regression vanishes at 250 steps. wmin sweep maps the
# frontier: lower wmin = stronger effect = higher random_50 (wmin=1.0 == OAR off == plain DDIM250U3).
for _wm in (0.0, 0.1, 0.3, 0.5, 0.7):
    METHODS[f"DDIM250U3_OAR_w{_wm}"] = _oar("DDIM250U3", wmin=_wm, dref=4.0)
# dref (ramp width) sweep at the aggressive wmin=0 — random_50 was still climbing at wmin=0/dref=4,
# so a wider ramp (more voxels down-weighted) may push the ceiling. Larger dref = more aggressive.
for _dr in (8, 16, 32):
    METHODS[f"DDIM250U3_OAR_w0.0_d{_dr}"] = _oar("DDIM250U3", wmin=0.0, dref=float(_dr))
# aliases for the preset names already run in the first smoke (w0.5/w0.7 at dref4)
METHODS["DDIMU3_OAR"] = _oar("DDIMU3", wmin=0.5, dref=4.0)
METHODS["DDIMU3_OAR_w0.7"] = _oar("DDIMU3", wmin=0.7, dref=4.0)

# ---- Phase 2a decisive controls: is OAR's gain SPATIAL or just LESS uniform re-noise? ----
# All DDIM-250 / U=3 (750 NFE) so they compare at matched cost vs DDIM250U3 (uniform, w==1) and
# DDIM250U3_OAR_w0.0 (distance ramp). const = w==c everywhere (uniform_scaled, no spatial structure);
# permuted = OAR's w multiset shuffled over missing voxels (same total variance, structure destroyed);
# inverted = ramp flipped. The observability field is ~constant (~0.26) on random_50, so const=0.25 ~ the
# OAR average there -> if OAR ~ USCALE0.25 and ~ OARPERM, the gain is uniform variance reduction, not spatial.
def _oar_mode(base, mode, wmin=0.0, const=None, dref=4.0):
    d = _oar(base, wmin=wmin, dref=dref)
    d["obs_resample_mode"] = mode
    if const is not None:
        d["obs_resample_const"] = const
    return d
METHODS["DDIM250_USCALE0.25"] = _oar_mode("DDIM250U3", "const", const=0.25)   # ~mean w on random_50
METHODS["DDIM250_USCALE0.5"]  = _oar_mode("DDIM250U3", "const", const=0.5)
METHODS["DDIM250_USCALE0.625"] = _oar_mode("DDIM250U3", "const", const=0.625)  # ~mean w on consec_w8
# constant re-noise-fraction sweep: does the optimal c differ by missing pattern?
for _c in (0.02, 0.05, 0.1, 0.15, 0.4, 0.6):
    METHODS[f"DDIM250_USCALE{_c}"] = _oar_mode("DDIM250U3", "const", const=_c)
METHODS["DDIM250_OARPERM"]    = _oar_mode("DDIM250U3", "permuted", wmin=0.0)
METHODS["DDIM250_OARINV"]     = _oar_mode("DDIM250U3", "inverted", wmin=0.0)
# permuted at several wmin -> a full "permuted" CURVE for fig_tau_sweep (each shares the OAR wmin
# point's average re-noise, spatial structure shuffled). Shows permuted==OAR across the whole range,
# not just at one point. Same 750 NFE, known_err stays 0.
for _wm in (0.1, 0.3, 0.5, 0.7):
    METHODS[f"DDIM250_OARPERM_w{_wm}"] = _oar_mode("DDIM250U3", "permuted", wmin=_wm)
# fair-OAR test: OAR's distance STRUCTURE, but rescaled so its MEAN re-noise == 0.25 (the constant's).
# If it still only matches const(0.25), the spatial structure is inert even at a matched low mean.
METHODS["DDIM250_OARSCALED0.25"] = _oar_mode("DDIM250U3", "scaled", const=0.25)

# ---- Phase 1 (reviewer rigor): does resampling earn its NFE? ----
# 1A: NFE-matched NO-resampling baseline. 750 DDIM steps at U=1 (no jump) = 750 NFE, matched to the
# tempered DDIM250xU3 (750 NFE). If this wins, the paper's conclusion changes -- report it.
METHODS["DDIM750U1"] = dict(use_ddim=True, respacing="750", t_T=750, U=1)
# 1B: tau x U grid. tau is INERT at U=1 (no jump, == DDIM250U1); U=3 already exists as
# DDIM250_USCALE{tau}. Add the U=2 column (250 steps x U2 = 500 NFE) at tau in {0.02,0.25,0.6}.
for _c in (0.02, 0.25, 0.6):
    METHODS[f"DDIM250_USCALE{_c}_U2"] = _oar_mode("DDIM250U2", "const", const=_c)

CSV_KEYS = ["mse", "snr_db", "snr_full", "psnr_db", "ssim", "ssim_miss", "known_max_abs_err"]


def latest_ema():
    fs = glob.glob(os.path.join(SEIS, "mod3", "iso", "ema_0.9999_*.pt"))
    if not fs:
        return None
    fs.sort(key=lambda p: int(re.search(r"_(\d+)\.pt$", p).group(1)))
    return "./mod3/iso/" + os.path.basename(fs[-1])


def _b(s):
    return str(s).lower() in ("true", "1", "yes", "y", "t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="model_path (default: latest EMA in mod3/iso)")
    ap.add_argument("--patches", type=int, default=None,
                    help="N -> eval6/ dev set (max_len N, e.g. 7); 24 -> eval/ paper set (max_len 24)")
    ap.add_argument("--eval_root", default="eval", help="used only when --patches is omitted")
    ap.add_argument("--max_len", type=int, default=None, help="patches per pattern (default: config)")
    ap.add_argument("--method", choices=list(METHODS), default=None,
                    help="sampler preset (default: leave the conf as-is)")
    ap.add_argument("--single_unet", type=_b, nargs="?", const=True, default=False,
                    help="evaluate a concat_U (single-UNet) checkpoint")
    ap.add_argument("--adapter_unet", type=_b, nargs="?", const=True, default=False,
                    help="evaluate an adapter_U (spatial condition encoder) checkpoint")
    ap.add_argument("--num_channels", type=int, default=None,
                    help="model width override (use 128 for the single_unet retrain)")
    ap.add_argument("--variant", default=None, help="label for the model in the CSV/table")
    ap.add_argument("--tag", default="", help="suffix for the output CSV so runs never clash")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed all RNGs for reproducible/paired runs (default: unseeded, old behavior)")
    ap.add_argument("--patterns", nargs="+", default=PATTERNS)
    ap.add_argument("--cfg_scale", type=float, default=None,
                    help="classifier-free guidance scale (1.0=off; needs a cond_dropout fine-tune)")
    ap.add_argument("--meta", default=None,
                    help="patch meta json forwarded to eval_metrics (default F3; "
                         "use datasets3d/c3_iso_meta.json for SEG C3)")
    ap.add_argument("--test_dir", default=None,
                    help="full-GT test dir forwarded to eval_metrics (default F3; "
                         "use datasets3d/c3_iso/test for SEG C3)")
    args = ap.parse_args()

    base = yaml.safe_load(open(BASE_CONF))
    model = args.model or latest_ema()
    if model is None:
        sys.exit("no EMA checkpoint found in mod3/iso — pass --model")
    base["model_path"] = model
    base["seed"] = args.seed          # None -> unseeded (old behavior); int -> reproducible/paired
    if args.single_unet:
        base["single_unet"] = True
    if args.adapter_unet:
        base["adapter_unet"] = True
    ch = args.num_channels or (128 if (args.single_unet or args.adapter_unet) else None)
    if ch:
        base["num_channels"] = ch
    if args.method:
        cfg = METHODS[args.method]
        base["use_ddim"] = cfg["use_ddim"]
        base["timestep_respacing"] = cfg["respacing"]
        base["schedule_jump_params"] = dict(t_T=cfg["t_T"], n_sample=1,
                                             jump_length=10, jump_n_sample=cfg["U"])
        base["sampler"] = cfg.get("sampler", "")   # '' -> existing DDPM/DDIM path
        base["x0_proj"] = cfg.get("x0_proj", False)  # S1 DDNM projection (False -> RePaint only)
        if cfg.get("no_repaint"):
            base["inpa_inj_sched_prev"] = False       # PURE x0-proj: disable RePaint x_t injection
        base["lan_inner"] = cfg.get("lan_inner", 0)   # S2 Langevin corrector (0 -> off, bit-identical)
        base["lan_lambda"] = cfg.get("lan_lambda", 0.0)
        base["lan_snr"] = cfg.get("lan_snr", 0.15)
        base["obs_resample"] = cfg.get("obs_resample", False)      # OAR (False -> bit-identical)
        base["obs_resample_wmin"] = cfg.get("obs_resample_wmin", 0.5)
        base["obs_resample_gamma"] = cfg.get("obs_resample_gamma", 1.0)
        base["obs_resample_dref"] = cfg.get("obs_resample_dref", 4.0)
        base["obs_resample_mode"] = cfg.get("obs_resample_mode", "distance")   # const/permuted/inverted controls
        base["obs_resample_const"] = cfg.get("obs_resample_const", None)
        if "dpm_order" in cfg:
            base["dpm_order"] = cfg["dpm_order"]
        if "dpm_steps" in cfg:
            base["dpm_steps"] = cfg["dpm_steps"]
        if "dpm_lambda_uniform" in cfg:
            base["dpm_lambda_uniform"] = cfg["dpm_lambda_uniform"]
        if "dpm_resample_U" in cfg:
            base["dpm_resample_U"] = cfg["dpm_resample_U"]
        if "dpm_jump_length" in cfg:
            base["dpm_jump_length"] = cfg["dpm_jump_length"]
    if args.cfg_scale is not None:
        base["cfg_scale"] = args.cfg_scale

    # --patches selects the eval root + count; else fall back to --eval_root/--max_len/conf
    if args.patches is not None:
        eval_root = "eval" if args.patches == 24 else "eval6"
        max_len = args.patches
    else:
        eval_root = args.eval_root
        max_len = args.max_len
    if max_len is not None:
        base["data"]["eval"]["f3_eval"]["max_len"] = max_len
    mlen = base["data"]["eval"]["f3_eval"]["max_len"]

    method = args.method or "conf"
    variant = args.variant or (args.tag or os.path.basename(model))
    arch = f"single_unet(concat_U) {ch}ch" if args.single_unet else "dual(condition_U)"
    print(f"model: {model}  ({arch})   method: {method}   eval_root: {eval_root}   "
          f"max_len: {mlen}   variant: {variant}\n")

    all_rows = []   # accumulated per-patch rows across patterns
    summary = {}
    for p in args.patterns:
        print(f"========== {p}: reconstructing ({mlen} patches, {eval_root}) ==========", flush=True)
        base["data"]["eval"]["f3_eval"]["gt_path"] = f"../{eval_root}/{p}/gt"
        base["data"]["eval"]["f3_eval"]["mask_path"] = f"../{eval_root}/{p}/mask"
        yaml.safe_dump(base, open(TMP_CONF, "w"))
        for f in glob.glob(os.path.join(LOG, "*.npy")):
            os.remove(f)
        subprocess.run([sys.executable, "reconstruction.py", "--conf_path", "confs/_tmp_eval.yml"],
                       cwd=SEIS, check=True)

        os.makedirs(RESULTS, exist_ok=True)
        csv_p = os.path.join(RESULTS, f"_perpatch_{p}.csv")
        em_cmd = [sys.executable, os.path.join(HERE, "eval_metrics.py"),
                  "--pattern", p, "--eval_root", eval_root, "--csv", csv_p]
        if args.meta:
            em_cmd += ["--meta", args.meta]
        if args.test_dir:
            em_cmd += ["--test_dir", args.test_dir]
        out = subprocess.run(em_cmd, capture_output=True, text=True)
        print(out.stdout)
        if out.returncode != 0:
            print(out.stderr[-1200:]); sys.exit(f"eval_metrics failed on {p}")

        with open(csv_p) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["variant"], r["method"], r["seed"] = variant, method, args.seed
            all_rows.append(r)
        arr = {k: np.array([float(r[k]) for r in rows]) for k in CSV_KEYS}
        summary[p] = arr
        os.remove(csv_p)

    if os.path.exists(TMP_CONF):
        os.remove(TMP_CONF)

    # persistent per-run CSV (only when tagged, so we never overwrite blindly)
    if args.tag:
        out_csv = os.path.join(RESULTS, f"{args.tag}_{method}.csv")
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pattern", "patch", "variant", "method", "seed"] + CSV_KEYS)
            for r in all_rows:
                w.writerow([r["pattern"], r["patch"], r["variant"], r["method"], r["seed"]]
                           + [r[k] for k in CSV_KEYS])
        print(f"\nper-patch CSV -> {out_csv}")

    # ---- summary (plain) ----
    print("\n===================== SUMMARY =====================")
    print(f"model: {os.path.basename(model)}  method: {method}  max_len: {mlen}")
    print(f"{'pattern':12s} {'SNR_full':>9} {'SNR_miss':>9} {'ssim_miss':>10} {'SSIM_full':>10} {'known_err':>10}")
    for p in args.patterns:
        a = summary[p]
        print(f"{p:12s} {a['snr_full'].mean():9.3f} {a['snr_db'].mean():9.3f} {a['ssim_miss'].mean():10.4f} "
              f"{a['ssim'].mean():10.4f} {a['known_max_abs_err'].max():10.3g}")

    # ---- markdown block (D1 table row-set for this variant) ----
    print("\n----- markdown (D1 table rows) -----")
    print("| pattern | method | variant | SNR_full mean±std | SNR_miss mean±std | ssim_miss mean±std | known_err |")
    print("|---|---|---|---|---|---|---|")
    for p in args.patterns:
        a = summary[p]
        print(f"| {p} | {method} | {variant} | {a['snr_full'].mean():.2f} ± {a['snr_full'].std():.2f} "
              f"| {a['snr_db'].mean():.2f} ± {a['snr_db'].std():.2f} "
              f"| {a['ssim_miss'].mean():.4f} ± {a['ssim_miss'].std():.4f} "
              f"| {a['known_max_abs_err'].max():.2g} |")


if __name__ == "__main__":
    main()
