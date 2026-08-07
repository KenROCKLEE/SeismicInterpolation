"""
Step C3.1 — Convert the SEG C3 45-shot ARCO SEG-Y files into per-shot float32
cubes of shape (201, 201, 625) == (receiver_line, receiver_xline, time), the
(inline, crossline, time) axis order used everywhere downstream.

This is the SEG C3 analog of segy_to_npy.py. SEG C3 is NOT laid out like F3:
it is 45 pre-stack shot gathers spread over 5 files (9 shots each). Verified by
data_prep/inspect_segy.py:
  - shot identity      = FieldRecord   (9 unique per file, 40,401 traces each)
  - receiver order     = TraceNumber   (1..40,401 within each shot; == CDP_TRACE)
  - INLINE_3D/CROSSLINE_3D/CDP are 0 (unused), GroupX/Y overlap across shots,
    so TraceNumber (per shot) is the reliable reshape key.
  - 625 samples @ 8 ms, 4-byte IBM float (segyio decodes to float32), signed amps.

40,401 = 201*201, so each shot's traces (sorted by TraceNumber) reshape row-major
to (201, 201, 625). Shots are numbered globally 00..44 in file order (then by
sorted FieldRecord within a file). Amplitudes are saved RAW (signed float32);
per-patch abs-max normalization to [-1,1] happens later, in make_patches_c3.py.

Run (inside the seisfusion env):
    conda run -n seisfusion python data_prep/segy_to_npy_c3.py
"""
import os
import json
import numpy as np
import segyio
from segyio import TraceField

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)                       # Seismic_Interpolation/
RAW = os.path.join(ROOT, "seg_c3_raw")
OUT = os.path.join(ROOT, "c3_cubes")
META = os.path.join(ROOT, "c3_cubes_meta.json")

# The 5 files, in the order that fixes global shot numbering (00..44).
FILES = [
    "SEG_45Shot_shots1-9.sgy",
    "SEG_45Shot_shots10-18.sgy",
    "SEG_45Shot_shots19-27.sgy",
    "SEG_45Shot_shots28-36.sgy",
    "SEG_45Shot_shots37-45.sgy",
]

NL, NX, NT = 201, 201, 625          # receiver_line, receiver_xline, time
NTR_SHOT = NL * NX                   # 40,401 traces per shot


def convert_file(path, shot_base, meta, diag=False):
    """Convert the 9 shots in one file to cubes; return number of shots written."""
    with segyio.open(path, "r", ignore_geometry=True) as f:
        ntr = f.tracecount
        ns = len(f.samples)
        if ns != NT:
            raise ValueError(f"{path}: {ns} samples, expected {NT}")
        fr = np.asarray(f.attributes(TraceField.FieldRecord)[:], dtype=np.int64)
        tn = np.asarray(f.attributes(TraceField.TraceNumber)[:], dtype=np.int64)
        traces = np.asarray(f.trace.raw[:], dtype=np.float32)     # (ntr, ns), IBM->f32

        if diag:                     # one-time: which physical axis is fast?
            gx = np.asarray(f.attributes(TraceField.GroupX)[:], dtype=np.int64)
            gy = np.asarray(f.attributes(TraceField.GroupY)[:], dtype=np.int64)

    shots = np.unique(fr)            # sorted; 9 per file
    if shots.size != 9:
        raise ValueError(f"{path}: {shots.size} FieldRecord groups, expected 9")

    written = 0
    for local, s in enumerate(shots):
        idx = np.nonzero(fr == s)[0]
        if idx.size != NTR_SHOT:
            raise ValueError(f"{path} shot {s}: {idx.size} traces, expected {NTR_SHOT}")
        order = np.argsort(tn[idx], kind="stable")     # receiver order 1..40401
        sidx = idx[order]
        # sanity: TraceNumber must be exactly the full 1..40401 permutation
        if not np.array_equal(tn[sidx], np.arange(1, NTR_SHOT + 1)):
            raise ValueError(f"{path} shot {s}: TraceNumber is not a clean 1..{NTR_SHOT}")
        cube = traces[sidx].reshape(NL, NX, NT)        # (line, xline, time)

        gid = shot_base + local
        np.save(os.path.join(OUT, f"shot_{gid:02d}.npy"), cube)
        amax = float(np.abs(cube).max())
        meta[f"shot_{gid:02d}"] = {
            "file": os.path.basename(path), "fieldrecord": int(s),
            "shape": [NL, NX, NT], "amax": amax,
            "min": float(cube.min()), "max": float(cube.max()),
        }
        print(f"  shot_{gid:02d}  FieldRecord={int(s):<4d} shape={cube.shape} "
              f"min/max={cube.min():.4g}/{cube.max():.4g} amax={amax:.4g}")

        if diag and local == 0:      # print fast-axis diagnostic for the very first shot
            gxo, gyo = gx[sidx], gy[sidx]
            print(f"    [axis diag] first 4 receivers: "
                  f"GroupX={list(gxo[:4])} GroupY={list(gyo[:4])}")
            print(f"    [axis diag] step +1 (fast axis1): "
                  f"dGroupX={int(gxo[1]-gxo[0])} dGroupY={int(gyo[1]-gyo[0])}")
            print(f"    [axis diag] step +201 (slow axis0): "
                  f"dGroupX={int(gxo[NX]-gxo[0])} dGroupY={int(gyo[NX]-gyo[0])}")
        written += 1
    return written


def main():
    if not os.path.isdir(RAW):
        raise FileNotFoundError(f"raw dir not found: {RAW}")
    os.makedirs(OUT, exist_ok=True)
    meta = {}
    total = 0
    for fi, fname in enumerate(FILES):
        path = os.path.join(RAW, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing SEG-Y: {path}")
        print(f"[{fi+1}/5] {fname}")
        total += convert_file(path, shot_base=fi * 9, meta=meta, diag=(fi == 0))

    with open(META, "w") as f:
        json.dump(meta, f, indent=2)

    amaxes = [m["amax"] for m in meta.values()]
    lo = min(m["min"] for m in meta.values())
    hi = max(m["max"] for m in meta.values())
    print(f"\nshots written  : {total}  -> {OUT}/shot_XX.npy")
    print(f"global min/max : {lo:.6g} / {hi:.6g}")
    print(f"amax range     : {min(amaxes):.4g} .. {max(amaxes):.4g}")
    looks_uint8 = lo >= 0 and hi <= 255
    print(f"looks like uint8 0-255 (WRONG if True): {bool(looks_uint8)}")
    print(f"meta           : {META}")


if __name__ == "__main__":
    main()
