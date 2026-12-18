"""Phase 9.4: mdDSP FFT/RFFT time against NumPy (pocketfft) and SciPy for
power-of-two, mixed-radix, odd and prime lengths, one thread, float64.

Every implementation gets the same contiguous 8 x N input; medians of
interleaved rounds. The relative error against SciPy in float64 is recorded
so that a fast but wrong path cannot pass unnoticed.

Usage: python phase94_fft_lengths.py --out docs/performance/data/phase94_fft_lengths.json
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time

import numpy as np
import scipy
import scipy.fft

import mddsp as dsp

LENGTHS = {"pow2": 4096, "pow2_large": 65536, "mixed_48000": 48000, "mixed_160000": 160000,
           "odd_3^9": 19683, "prime_1009": 1009, "prime_65521": 65521}


def median_us(fns, rounds, inner):
    s = {k: [] for k in fns}
    for f in fns.values():
        f()
    for _ in range(rounds):
        for k, f in fns.items():
            t0 = time.perf_counter()
            for _ in range(inner):
                f()
            s[k].append((time.perf_counter() - t0) / inner * 1e6)
    return {k: statistics.median(v) for k, v in s.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=21)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for name, n in LENGTHS.items():
        x = rng.standard_normal((8, n))
        xc = x + 1j * rng.standard_normal((8, n))
        inner = max(1, 400000 // (8 * n))
        for kind, arr, od, onp, osp in (
            ("rfft", x, lambda: dsp.rfft(x, workers=1), lambda: np.fft.rfft(x), lambda: scipy.fft.rfft(x, workers=1)),
            ("fft", xc, lambda: dsp.fft(xc, workers=1), lambda: np.fft.fft(xc), lambda: scipy.fft.fft(xc, workers=1)),
        ):
            t = median_us({"mddsp": od, "numpy": onp, "scipy": osp}, a.rounds, inner)
            ref = osp()
            err = float(np.max(np.abs(od() - ref)) / np.max(np.abs(ref)))
            rows.append({"kind": kind, "case": name, "n": n, "batch": 8, "us": t,
                         "ratio_vs_scipy": t["mddsp"] / t["scipy"], "max_rel_err_vs_scipy": err})
            print(json.dumps(rows[-1]), flush=True)
    with open(a.out, "w") as fh:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M"), "python": sys.version.split()[0],
                   "numpy": np.__version__, "scipy": scipy.__version__, "machine": platform.processor(),
                   "threads": 1, "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
