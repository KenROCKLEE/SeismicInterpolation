"""
Step 1.3 — Generate masks (the piece the repo is missing).

Convention (footgun #1, matches the code's blend gt*mask + sample*(1-mask)):
    mask == 1  -> KNOWN  (kept)
    mask == 0  -> MISSING (to be reconstructed)

A "trace" is a full time-column at one (inline, crossline); masks broadcast
across the time axis. Masks are the SAME 3D shape as the patches; the reconstruct
loader adds the channel axis itself (arr_mask[np.newaxis, :]).

Run (inside seisfusion env):
    conda run -n seisfusion python data_prep/make_masks.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
OUT  = os.path.join(ROOT, "masks")

PD, PH, PW = 16, 32, 128          # (inline, crossline, time) — must match patches


def consecutive_mask(width, start=None, rng=None):
    """A contiguous band of `width` crosslines missing (the 'slab' in paper figs)."""
    m = np.ones((PD, PH, PW), dtype=np.float32)        # 1 = known
    if start is None:
        rng = rng or np.random.default_rng()
        start = int(rng.integers(0, PH - width + 1))
    m[:, start:start + width, :] = 0.0                 # 0 = missing across all IL & T
    return m


def random_mask(missing_frac, rng=None):
    """Random trace dropout: zero `missing_frac` of (inline, crossline) positions."""
    rng = rng or np.random.default_rng()
    m = np.ones((PD, PH, PW), dtype=np.float32)
    face = (rng.random((PD, PH)) > missing_frac).astype(np.float32)   # 1 keep, 0 drop
    m[:] = face[:, :, None]                            # broadcast across time
    return m


def frac_missing(m):
    return float((m == 0).mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)

    masks = {
        # 8 crosslines removed = 8*16 = 128 traces missing (centered slab)
        "consec_w8_00000.npy": consecutive_mask(width=8, start=(PH - 8) // 2),
        "random_50_00000.npy": random_mask(missing_frac=0.50, rng=rng),
        "random_80_00000.npy": random_mask(missing_frac=0.80, rng=rng),
    }

    for name, m in masks.items():
        np.save(os.path.join(OUT, name), m)
        print(f"{name:22s} shape={m.shape} missing={frac_missing(m)*100:5.1f}%  (1=known)")

    print(f"out: {OUT}")


if __name__ == "__main__":
    main()
