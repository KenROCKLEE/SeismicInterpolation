"""
Read-only inspector for an arbitrary SEG-Y (e.g. the SEG C3 45-shot file) to
reveal how its traces are organized BEFORE we write a converter. Prints trace
count, sample count, sample interval, format, the unique-count/range of every
header field that could encode shot / receiver geometry, and amplitude stats.

NOTHING is written. Safe to run any time.

We need this because SEG C3 is NOT laid out like F3. F3 is one post-stack
(inline, crossline, time) survey scattered by INLINE_3D / CROSSLINE_3D. SEG C3
"45-shot" is 45 shot gathers, each a 201x201 receiver grid x 625 time samples
(per SeisFusion & SeisDDIMCR). The shot index and the within-shot receiver
position may live in FieldRecord / GroupX-Y / CDP / INLINE-CROSSLINE — this
script tells us which, so segy_to_npy_c3.py can reshape correctly.

Run (inside the seisfusion env), pass the downloaded file:
    conda run -n seisfusion python data_prep/inspect_segy.py /path/to/seg_c3_45shot.sgy
"""
import os
import sys
import numpy as np
import segyio
from segyio import TraceField

# Header fields that plausibly encode shot id and/or receiver-grid position.
CANDIDATE_FIELDS = [
    "FieldRecord",           # usually the shot / field-record number
    "EnergySourcePoint",
    "ShotPoint",
    "TraceNumber",
    "TRACE_SEQUENCE_FILE",
    "TRACE_SEQUENCE_LINE",
    "offset",
    "CDP", "CDP_TRACE",
    "INLINE_3D", "CROSSLINE_3D",
    "SourceX", "SourceY",
    "GroupX", "GroupY",
    "CDP_X", "CDP_Y",
    "TraceIdentificationCode",
]

EXPECTED = "SEG C3 45-shot expected: 45 shots x 201x201 = 1,819,845 traces, 625 samples @ 8 ms."


def read_field(f, name, ntr):
    """Vectorized header read; returns ndarray or None if the field is absent."""
    tf = getattr(TraceField, name, None)
    if tf is None:
        return None
    try:
        return np.asarray(f.attributes(tf)[:], dtype=np.int64)
    except Exception as exc:                       # noqa: BLE001
        print(f"  {name:22s}: (read error: {exc})")
        return None


def main():
    if len(sys.argv) < 2:
        print("usage: inspect_segy.py <path-to-segy>")
        sys.exit(1)
    path = sys.argv[1]
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    print(f"file          : {path}  ({os.path.getsize(path) / 1e9:.3f} GB)")
    with segyio.open(path, "r", ignore_geometry=True) as f:
        ntr = f.tracecount
        ns = len(f.samples)
        dt_ms = segyio.tools.dt(f) / 1000.0
        print(f"segy format   : {f.format}  (1=IBM float,2=int32,3=int16,5=IEEE float,8=int8)")
        print(f"trace count   : {ntr:,}")
        print(f"samples/trace : {ns} @ {dt_ms:.4f} ms")
        print(f"note          : {EXPECTED}")

        print("\n-- header fields  (nuniq : [min,max] : first few uniques) --")
        fields = {}
        for name in CANDIDATE_FIELDS:
            vals = read_field(f, name, ntr)
            if vals is None:
                continue
            u = np.unique(vals)
            fields[name] = (vals, u)
            head = ", ".join(str(v) for v in u[:8])
            print(f"  {name:22s}: nuniq={u.size:>9,}  range=[{u.min()},{u.max()}]  e.g. [{head}]")

        # If FieldRecord looks like the shot key, show traces-per-shot (confirms 201x201).
        if "FieldRecord" in fields:
            vals, u = fields["FieldRecord"]
            if 1 <= u.size <= 200:                 # plausible # of shots
                uu, cc = np.unique(vals, return_counts=True)
                print(f"\n-- FieldRecord as shot key: {uu.size} groups, "
                      f"traces/group min={cc.min()} max={cc.max()} "
                      f"(201x201={201*201} expected) --")
                for s, c in list(zip(uu, cc))[:6]:
                    print(f"     shot {s}: {c} traces")

        # Amplitude stats on a subsample of traces (fast, representative).
        step = max(1, ntr // 2000)
        samp = np.asarray(f.trace.raw[::step], dtype=np.float32)
        print("\n-- amplitude (subsampled traces) --")
        print(f"  min / max  : {float(samp.min()):.6g} / {float(samp.max()):.6g}")
        print(f"  mean / std : {float(samp.mean()):.6g} / {float(samp.std()):.6g}")
        looks_uint8 = samp.min() >= 0 and samp.max() <= 255
        print(f"  looks like uint8 0-255 (WRONG file if True): {bool(looks_uint8)}")

    print("\nNext: paste this output back — I'll use the shot/receiver fields to "
          "write data_prep/segy_to_npy_c3.py (reshape 45 shots -> 201x201x625 cubes).")


if __name__ == "__main__":
    main()
