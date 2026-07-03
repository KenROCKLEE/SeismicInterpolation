"""
Step 1.1 — Convert the source SEG-Y volume to a float32 numpy cube.

Output axis order is (inline, crossline, time) == (IL, XL, T), the order used
everywhere downstream (patches, masks, training, inference).

NOTE on geometry: this F3 SEG-Y is NOT a complete rectangular grid. It has
651 inlines x 951 crosslines = 619,101 grid positions but only 600,515 traces
(~3% missing — F3's irregular acquisition footprint). segyio.tools.cube()
requires a full grid and therefore fails, so we assemble the cube manually:
each trace is scattered to its (inline, crossline) cell via the INLINE_3D /
CROSSLINE_3D headers; missing cells stay 0.0.

Source samples are 2-byte signed integers (int16); we cast to float32. These
are signed full-amplitude values (NOT uint8 0-255). Per-patch abs-max
normalization to [-1, 1] happens later, in make_patches.py.

Do NOT denoise / filter / rescale here — the full-amplitude volume IS the
ground truth.

Run (from anywhere, inside the seisfusion env):
    conda run -n seisfusion python data_prep/segy_to_npy.py
"""
import os
import numpy as np
import segyio
from segyio import TraceField

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)                       # Seismic_Interpolation/
SEGY = os.path.join(ROOT, "Seismic_data.sgy")
OUT  = os.path.join(ROOT, "f3_cube.npy")


def main():
    if not os.path.exists(SEGY):
        raise FileNotFoundError(f"SEG-Y not found at {SEGY}")

    with segyio.open(SEGY, "r", ignore_geometry=True) as f:
        ntr = f.tracecount
        ns = len(f.samples)
        dt_ms = segyio.tools.dt(f) / 1000.0
        fmt = f.format

        il = np.fromiter((f.header[i][TraceField.INLINE_3D]    for i in range(ntr)),
                         dtype=np.int64, count=ntr)
        xl = np.fromiter((f.header[i][TraceField.CROSSLINE_3D] for i in range(ntr)),
                         dtype=np.int64, count=ntr)
        traces = f.trace.raw[:].astype(np.float32)        # (ntr, ns)

    uil = np.unique(il)
    uxl = np.unique(xl)
    nil, nxl = uil.size, uxl.size

    # Sanity: inline/crossline steps must be uniform (==1) for a regular index grid.
    assert np.all(np.diff(uil) == 1), "non-uniform inline step"
    assert np.all(np.diff(uxl) == 1), "non-uniform crossline step"

    i_idx = np.searchsorted(uil, il)                  # trace -> inline index
    j_idx = np.searchsorted(uxl, xl)                  # trace -> crossline index

    cube = np.zeros((nil, nxl, ns), dtype=np.float32)
    cube[i_idx, j_idx, :] = traces                    # scatter; gaps stay 0

    # ---- report the facts that decide whether this is the right file ----
    full = nil * nxl
    missing = full - ntr
    nonzero_traces = int(np.count_nonzero(np.abs(cube).sum(axis=2) > 0))
    print(f"source         : {SEGY}")
    print(f"segy format    : {fmt}  (signed -> float32)")
    print(f"inline  (IL)   : count={nil} range=[{uil.min()},{uil.max()}]")
    print(f"crossline (XL) : count={nxl} range=[{uxl.min()},{uxl.max()}]")
    print(f"time    (T)    : {ns} samples @ {dt_ms:.3f} ms")
    print(f"traces present : {ntr} / {full} grid  (missing {missing} = {100*missing/full:.2f}% footprint, filled 0)")
    print(f"nonzero traces : {nonzero_traces}")
    print(f"shape (IL,XL,T): {cube.shape}")
    print(f"dtype          : {cube.dtype}")
    print(f"min / max      : {float(cube.min()):.6g} / {float(cube.max()):.6g}")
    print(f"mean / std     : {float(cube.mean()):.6g} / {float(cube.std()):.6g}")
    looks_uint8 = cube.min() >= 0 and cube.max() <= 255
    print(f"looks like uint8 0-255 (WRONG file if True): {bool(looks_uint8)}")

    np.save(OUT, cube)
    print(f"saved          : {OUT}  ({cube.nbytes / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
