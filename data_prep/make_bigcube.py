"""
Big result cube — STEP 1 (prep).  Carve a large region of F3, tile it into the
model's 16x32x128 patches, mask it, and write an eval folder + a ready DDIM
config so the reconstruction produces a *large, crisp* before/after cube (like
presentation/figs/f3_cover.png) instead of one blocky 16x32 patch.

Pipeline:
    1) python data_prep/make_bigcube.py --pattern random_60     (this script)
    2) USER runs reconstruction over the 32 patches (command printed at the end)
    3) python data_prep/stitch_bigcube.py --pattern random_60   (de-norm+stitch+render)

Region (default) = cube[200:328, 400:528, 100:228] -> 128 x 128 x 128
  = 8 inline-tiles x 4 crossline-tiles x 1 time-tile = 32 patches.
box_aspect is then a true cube, so the render matches the cover.

Mask convention: 1 = known, 0 = missing (footgun #1).  Built ONCE over the whole
region then sliced per patch, so the gap is continuous across patch borders.
  random_<p>  : ~p% random trace dropout over the whole region face
  consec_w<W> : centered W-crossline slab missing across the whole region
Note (footgun #4 — no tiling at inference): a consec slab must stay narrow
enough that every patch it touches keeps known context. Centered slabs up to
~W=24 are safe on a 128-wide region (no patch loses all its crosslines).

Run (seisfusion env):
    conda run --no-capture-output -n seisfusion python data_prep/make_bigcube.py --pattern random_60
"""
import os
import re
import glob
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
SEIS = os.path.join(ROOT, "SeisFusion")
EVAL = os.path.join(ROOT, "eval")
BASE_CONF = os.path.join(SEIS, "confs", "reconstruction_f3.yml")

PD, PH, PW = 16, 32, 128          # (inline, crossline, time) — model patch (hardcoded shape)


def region_mask(pattern, Di, Hj, W, seed=0):
    """Whole-region keep mask (1=known), broadcast over time. Shape (Di, Hj, W)."""
    m = np.ones((Di, Hj, W), dtype=np.float32)
    rm = re.match(r"random_(\d+)$", pattern)
    cm = re.match(r"consec_w(\d+)$", pattern)
    if rm:
        frac = int(rm.group(1)) / 100.0
        rng = np.random.default_rng(seed)
        face = (rng.random((Di, Hj)) > frac).astype(np.float32)   # 1 keep, 0 drop
        m[:] = face[:, :, None]
    elif cm:
        width = int(cm.group(1))
        start = (Hj - width) // 2
        m[:, start:start + width, :] = 0.0
    else:
        raise ValueError(f"unknown pattern {pattern!r} (use random_<p> or consec_w<W>)")
    return m


def latest_ema():
    fs = glob.glob(os.path.join(SEIS, "mod3", "iso", "ema_0.9999_*.pt"))
    if not fs:
        return None
    fs.sort(key=lambda p: int(re.search(r"_(\d+)\.pt$", p).group(1)))
    return "./mod3/iso/" + os.path.basename(fs[-1])


def write_conf(pattern, npatch, model_path, u):
    import yaml
    base = yaml.safe_load(open(BASE_CONF))
    if model_path:
        base["model_path"] = model_path
    base["use_ddim"] = True
    base["timestep_respacing"] = "20"
    base["schedule_jump_params"] = dict(t_T=20, n_sample=1, jump_length=10, jump_n_sample=u)
    ev = base["data"]["eval"]["f3_eval"]
    ev["gt_path"] = f"../eval/big_{pattern}/gt"
    ev["mask_path"] = f"../eval/big_{pattern}/mask"
    ev["batch_size"] = 1
    ev["offset"] = 0
    ev["max_len"] = npatch
    out = os.path.join(SEIS, "confs", "_bigcube.yml")
    yaml.safe_dump(base, open(out, "w"), sort_keys=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="random_60",
                    help="random_<p> (e.g. random_60) or consec_w<W> (e.g. consec_w16)")
    ap.add_argument("--i0", type=int, default=200, help="inline origin")
    ap.add_argument("--j0", type=int, default=400, help="crossline origin")
    ap.add_argument("--k0", type=int, default=100, help="time origin")
    ap.add_argument("--ni", type=int, default=8, help="inline tiles (x16)")
    ap.add_argument("--nj", type=int, default=4, help="crossline tiles (x32)")
    ap.add_argument("--U", type=int, default=3, help="DDIM resampling jump_n_sample (1=fast, 3=robust)")
    args = ap.parse_args()

    cube = np.load(os.path.join(ROOT, "f3_cube.npy"))          # (IL, XL, T)
    Di, Hj, W = args.ni * PD, args.nj * PH, PW
    i0, j0, k0 = args.i0, args.j0, args.k0
    assert i0 + Di <= cube.shape[0] and j0 + Hj <= cube.shape[1] and k0 + W <= cube.shape[2], \
        f"region {(Di,Hj,W)} at {(i0,j0,k0)} exceeds cube {cube.shape}"
    region = cube[i0:i0 + Di, j0:j0 + Hj, k0:k0 + W].astype(np.float32)

    full_mask = region_mask(args.pattern, Di, Hj, W)
    miss = 100.0 * float((1.0 - full_mask).mean())

    gt_dir = os.path.join(EVAL, f"big_{args.pattern}", "gt")
    mask_dir = os.path.join(EVAL, f"big_{args.pattern}", "mask")
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    for f in glob.glob(os.path.join(gt_dir, "*.npy")) + glob.glob(os.path.join(mask_dir, "*.npy")):
        os.remove(f)

    meta = {"pattern": args.pattern, "region": [i0, j0, k0],
            "patch": [PD, PH, PW], "grid": [args.ni, args.nj], "patches": {}}
    idx = 0
    for a in range(args.ni):
        for b in range(args.nj):
            pf = region[a * PD:(a + 1) * PD, b * PH:(b + 1) * PH, :]
            pm = full_mask[a * PD:(a + 1) * PD, b * PH:(b + 1) * PH, :]
            amax = float(np.abs(pf).max()) or 1.0
            pn = pf / amax                                      # normalize to [-1,1]
            obs = (pn * pm).astype(np.float32)                 # masked observation (missing=0)
            name = f"patch_{idx:05d}.npy"
            np.save(os.path.join(gt_dir, name), obs)
            np.save(os.path.join(mask_dir, name), pm.astype(np.float32))
            meta["patches"][name] = {"scale": amax, "a": a, "b": b}
            idx += 1

    json.dump(meta, open(os.path.join(EVAL, f"big_{args.pattern}", "meta.json"), "w"), indent=2)
    conf = write_conf(args.pattern, idx, latest_ema(), args.U)

    print(f"region cube[{i0}:{i0+Di}, {j0}:{j0+Hj}, {k0}:{k0+W}]  ->  {Di}x{Hj}x{W}")
    print(f"pattern {args.pattern}   {idx} patches   mean missing={miss:.1f}%")
    print(f"wrote  {gt_dir}/  {mask_dir}/  meta.json")
    print(f"config {conf}  (DDIM 20 steps, U={args.U}, max_len={idx})")
    print("\nNEXT — reconstruct all patches (USER runs this):")
    print("  rm -f SeisFusion/log/*.npy")
    print("  cd SeisFusion && conda run --no-capture-output -n seisfusion \\")
    print("      python reconstruction.py --conf_path confs/_bigcube.yml")
    print("\nthen:  python data_prep/stitch_bigcube.py --pattern", args.pattern)


if __name__ == "__main__":
    main()
