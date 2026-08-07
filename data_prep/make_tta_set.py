"""
Build a DISJOINT observation-only adaptation pool for TTA.

The TTA de-risk adapted on the eval patches themselves (transductive). For an
unimpeachable "adapt here, test there" result, this builds an adaptation pool from
datasets3d/c3_iso/train (disjoint from the c3_iso/test eval set BY SHOT), masked to
the acquisition pattern with the gap zeroed -- i.e. the same observed-filled format
the eval `gt/` folders use (produced by make_eval_set.build). The `--tta` training
mode derives the acquisition mask from the all-zero trace columns, so only the gt/
folder is needed for adaptation; mask/ is written for the record.

This mirrors the full-fine-tune ceiling (mod3/c3_dual64 trained on c3_iso/train FULL
patches) so "observation-only vs full" is a clean ablation on the SAME pool.

Run (seisfusion env, from repo root or anywhere):
    conda run -n seisfusion python data_prep/make_tta_set.py --pattern random_50 --n 2000
    -> writes c3_tta_pool/random_50/{gt,mask}/  (adapt with --data_dir ../c3_tta_pool/random_50/gt)
"""
import os
import glob
import argparse
import numpy as np

from make_eval_set import build, ROOT, consec_mask, random_mask


def build_mixed(sel, eval_root, seed=0):
    """One general observation-only pool: each patch gets ONE randomly-chosen acquisition
    pattern (consec_w8 / random_50 / random_80). Each patch appears once, so no patch's full
    data ever leaks -> strictly observation-only, but the model sees all three gap types."""
    import numpy as np
    gt_dir = os.path.join(eval_root, "mixed", "gt")
    mask_dir = os.path.join(eval_root, "mixed", "mask")
    os.makedirs(gt_dir, exist_ok=True); os.makedirs(mask_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    counts = {"consec_w8": 0, "random_50": 0, "random_80": 0}
    for f in sel:
        name = os.path.basename(f)
        gt = np.load(f).astype(np.float32)
        pat = rng.choice(["consec_w8", "random_50", "random_80"])
        prng = np.random.default_rng(abs(hash((pat, name))) % (2**32))
        m = (consec_mask(8) if pat == "consec_w8"
             else random_mask(0.50 if pat == "random_50" else 0.80, prng))
        np.save(os.path.join(gt_dir, name), gt * m)      # observed-filled (gap=0)
        np.save(os.path.join(mask_dir, name), m)
        counts[str(pat)] += 1
    print(f"mixed       : {len(sel)} patches  per-pattern counts={counts}  -> {gt_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "datasets3d", "c3_iso", "train"),
                    help="source full-patch dir (disjoint from the eval set)")
    ap.add_argument("--num", type=int, default=2000, help="patches to sample into the pool")
    ap.add_argument("--out_root", default="c3_tta_pool", help="output root under repo")
    ap.add_argument("--patterns", nargs="+", default=["random_50"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default=None,
                    help="optional dir of patches to exclude by filename (e.g. an eval gt/ dir)")
    args = ap.parse_args()

    all_files = sorted(glob.glob(os.path.join(args.src, "*.npy")))
    if not all_files:
        raise FileNotFoundError(f"no patches in {args.src}")
    excl = set()
    if args.exclude:
        excl = {os.path.basename(f) for f in glob.glob(os.path.join(args.exclude, "*.npy"))}
    pool = [f for f in all_files if os.path.basename(f) not in excl]

    rng = np.random.default_rng(args.seed)
    k = min(args.num, len(pool))
    sel = [pool[i] for i in sorted(rng.choice(len(pool), size=k, replace=False))]

    eval_root = os.path.join(ROOT, args.out_root)
    print(f"TTA pool: {k} patches sampled from {args.src} "
          f"({len(pool)} available, {len(excl)} excluded) -> {eval_root}")
    for p in args.patterns:
        if p == "mixed":
            build_mixed(sel, eval_root, seed=args.seed)
        else:
            build(p, sel, eval_root)   # writes <out>/<pattern>/gt (observed-filled) + mask


if __name__ == "__main__":
    main()
