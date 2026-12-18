"""Wall-clock comparison of complex FFTs called from Python.

Every candidate is called through Python with a NumPy array, so all of them pay
the interpreter and array-handling overhead; for small N that overhead
dominates. Candidates:

  numpy.fft.fft(x)                 NumPy (pocketfft), allocates the output
  scipy.fft.fft(x, workers=1)      SciPy (pocketfft C++), caches plans internally
  mddsp.fft(x)                   builds a plan on every call, allocates the output
  mddsp.FftPlan.forward(x, out)  plan built once, output preallocated

Each figure is the median (and minimum) over `--repeat` rounds of the per-call
time (inner loop length from timeit's autorange); within each round the
candidates are timed in alternation, so they share machine conditions.

Usage: python compare_fft.py [--min-log2 4] [--max-log2 20] [--repeat 15] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import platform
import statistics
import timeit

import numpy as np
import scipy
import scipy.fft

import mddsp as dsp


def time_interleaved(funcs: dict, repeat: int) -> dict:
    """Per-call times of several candidates, measured in alternation: each of
    the `repeat` rounds times every candidate once, so slow phases of the
    machine (other processes, clock changes) affect all candidates alike.
    Returns {name: (median, min)}."""
    timers = {name: timeit.Timer(f) for name, f in funcs.items()}
    numbers = {name: t.autorange()[0] for name, t in timers.items()}
    runs = {name: [] for name in funcs}
    for _ in range(repeat):
        for name, t in timers.items():
            runs[name].append(t.timeit(numbers[name]) / numbers[name])
    return {name: (statistics.median(v), min(v)) for name, v in runs.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-log2", type=int, default=4)
    parser.add_argument("--max-log2", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--csv", type=pathlib.Path)
    args = parser.parse_args()

    print(f"# python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
          f"mddsp {dsp.__version__}")
    print(f"# platform: {platform.platform()}, processor: {platform.processor()}, cpus: {os.cpu_count()}")
    rows = []
    for dtype in (np.complex64, np.complex128):
        for log2n in range(args.min_log2, args.max_log2 + 1):
            n = 1 << log2n
            rng = np.random.default_rng(log2n)
            x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dtype)
            out = np.empty_like(x)
            plan = dsp.FftPlan(n, dtype=dtype)
            candidates = {
                "numpy.fft.fft": lambda: np.fft.fft(x),
                "scipy.fft.fft": lambda: scipy.fft.fft(x, workers=1),
                "mddsp.fft": lambda: dsp.fft(x),
                "mddsp.FftPlan.forward(out=)": lambda: plan.forward(x, out=out),
            }
            for name, (median, best) in time_interleaved(candidates, args.repeat).items():
                rows.append({"dtype": np.dtype(dtype).name, "n": n, "candidate": name,
                             "median_us": median * 1e6, "min_us": best * 1e6})
                print(f"{np.dtype(dtype).name:<10} n={n:>8} {name:<30} median {median * 1e6:12.2f} us"
                      f"   min {best * 1e6:12.2f} us", flush=True)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
