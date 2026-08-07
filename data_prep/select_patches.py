"""
D1 — spatially-diverse test-patch selector for the paired dev eval (ROADMAP Sec. 1).

Picks K test patches that are:
  - spatially diverse across the F3 volume (farthest-point sampling on the patch
    (il, xl, t) grid; no two within 1 grid cell -> "no two adjacent"),
  - guaranteed to include >=1 steep-dip / faulted patch (highest lateral roughness)
    and >=1 quiet / low-amplitude patch (lowest RMS energy).

Deterministic: no RNG. Ties broken by patch index. Writes a manifest the eval
builder consumes so the SAME patches (and, via make_eval_set's per-name seed, the
SAME masks) are used for every model/method being compared (paired design).

Metrics per patch (arrays are already abs-max normalized to [-1,1]):
  energy    = sqrt(mean(p**2))                      # RMS; quiet = low
  roughness = mean(|d/d il|) + mean(|d/d xl|)        # lateral discontinuity; faulted = high

Run (inside seisfusion env — read-only over the test set):
    conda run -n seisfusion python data_prep/select_patches.py --k 6
    # -> writes eval6/selected_patches.json
"""
import os
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
META = os.path.join(ROOT, "datasets3d", "iso_meta.json")
TEST = os.path.join(ROOT, "datasets3d", "iso", "test")

# patch strides (grid cell size) — must match make_patches.py
SD, SH, SW = 16, 32, 128


def patch_stats(name, test_dir):
    p = np.load(os.path.join(test_dir, name + ".npy")).astype(np.float32)
    energy = float(np.sqrt(np.mean(p ** 2)))
    rough = float(np.mean(np.abs(np.diff(p, axis=0))) + np.mean(np.abs(np.diff(p, axis=1))))
    return energy, rough


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6, help="diverse patches to select (FPS)")
    ap.add_argument("--min_sep", type=int, default=2,
                    help="min Chebyshev distance in grid cells between any two picks")
    ap.add_argument("--include", nargs="*", default=[],
                    help="force-include these patch names on top of the K diverse picks "
                         "(does not perturb the FPS selection; e.g. --include patch_00000)")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval6", "selected_patches.json"))
    ap.add_argument("--meta", default=META,
                    help="patch meta json (default F3; use datasets3d/c3_iso_meta.json for SEG C3)")
    ap.add_argument("--test_dir", default=TEST,
                    help="test patches dir (default F3; use datasets3d/c3_iso/test for SEG C3)")
    args = ap.parse_args()

    meta = json.load(open(args.meta))
    test = {n: m for n, m in meta.items() if m.get("split") == "test"}
    if not test:
        raise SystemExit("no test patches in iso_meta.json")
    names = sorted(test)  # deterministic order

    # per-patch coords (grid cells) + physical coords + stats
    info = {}
    for n in names:
        m = test[n]
        il, xl, t = m["il"], m["xl"], m["t"]
        e, r = patch_stats(n, args.test_dir)
        info[n] = dict(il=il, xl=xl, t=t, shot=m.get("shot", 0),
                       gi=il // SD, gj=xl // SH, gk=t // SW,
                       energy=e, roughness=r)

    # normalized coords for farthest-point sampling
    ils = np.array([info[n]["il"] for n in names], float)
    xls = np.array([info[n]["xl"] for n in names], float)
    ts = np.array([info[n]["t"] for n in names], float)
    shs = np.array([info[n]["shot"] for n in names], float)   # 0 for F3 (inert); shot id for C3
    def norm(a):
        span = a.max() - a.min()
        return (a - a.min()) / (span if span > 0 else 1.0)
    # 4th coord spreads picks across shots for C3; for F3 (all shot=0) it is a
    # constant column -> contributes 0 to distances -> selection unchanged.
    coords = np.stack([norm(ils), norm(xls), norm(ts), norm(shs)], axis=1)  # (N,4) in [0,1]
    idx = {n: i for i, n in enumerate(names)}

    def cheb_cells(a, b):
        return max(abs(info[a]["gi"] - info[b]["gi"]),
                   abs(info[a]["gj"] - info[b]["gj"]),
                   abs(info[a]["gk"] - info[b]["gk"]))

    # seed picks: quiet (min energy) + faulted (max roughness), deterministic
    quiet = min(names, key=lambda n: (info[n]["energy"], n))
    rough = max(names, key=lambda n: (info[n]["roughness"], -idx[n]))
    selected = []
    tags = {}
    for n, tag in [(quiet, "quiet"), (rough, "faulted")]:
        if n not in selected:
            selected.append(n); tags[n] = tag

    # fill the rest by farthest-point sampling, honoring min separation
    def far_pass(min_sep):
        while len(selected) < args.k:
            best, best_d = None, -1.0
            for n in names:
                if n in selected:
                    continue
                if any(cheb_cells(n, s) < min_sep for s in selected):
                    continue
                d = min(float(np.linalg.norm(coords[idx[n]] - coords[idx[s]])) for s in selected)
                if d > best_d or (d == best_d and (best is None or idx[n] < idx[best])):
                    best, best_d = n, d
            if best is None:
                return False
            selected.append(best); tags[best] = "fps"
        return True

    if not far_pass(args.min_sep):
        far_pass(1)  # relax if the volume is too small for the requested separation
    if len(selected) < args.k:
        raise SystemExit(f"could only select {len(selected)}/{args.k} patches")

    # force-include specific patches AFTER the FPS pass, so the diverse K stay identical
    for n in args.include:
        if n not in info:
            raise SystemExit(f"--include {n}: not a test patch")
        if n not in selected:
            selected.append(n); tags[n] = "forced"

    picks = sorted(selected, key=lambda n: idx[n])
    out = dict(k=args.k, min_sep=args.min_sep,
               patches=[dict(name=n, tag=tags[n], **info[n]) for n in picks])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)

    print(f"selected {len(picks)} of {len(names)} test patches  (min_sep={args.min_sep} cells)")
    print(f"{'name':13s} {'tag':8s} {'il':>4} {'xl':>4} {'t':>4}  {'energy':>8} {'roughness':>9}")
    for n in picks:
        d = info[n]
        print(f"{n:13s} {tags[n]:8s} {d['il']:4d} {d['xl']:4d} {d['t']:4d}  "
              f"{d['energy']:8.4f} {d['roughness']:9.4f}")
    # min pairwise separation (sanity: should be >= min_sep)
    mind = min(cheb_cells(a, b) for i, a in enumerate(picks) for b in picks[i + 1:])
    print(f"min pairwise grid separation = {mind} cells  -> wrote {args.out}")


if __name__ == "__main__":
    main()
