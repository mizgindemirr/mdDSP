"""Forward-transform accuracy of mdDSP, NumPy and SciPy against an exact reference.

For each power-of-two size and several random inputs (uniform in [-1, 1)^2,
exactly representable in float32 so that one exact reference serves both
precisions), computes the normwise relative error
    ||y_computed - y_exact||_2 / ||y_exact||_2
with y_exact from a 113-bit mpmath FFT, and prints it in units of the unit
roundoff u of the working precision next to the a-priori bound.

Usage: python accuracy_study.py [--max-log2 16] [--dft-max-log2 12] [--trials 3] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import statistics
import sys

import numpy as np
import scipy
import scipy.fft

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tests" / "numerical"))
import mp_reference as ref  # noqa: E402

import mddsp as dsp  # noqa: E402


def implementations(dft_allowed: bool):
    yield "mddsp.fft", np.complex64, lambda x: dsp.fft(x)
    yield "mddsp.fft", np.complex128, lambda x: dsp.fft(x)
    yield "numpy.fft", np.complex64, lambda x: np.fft.fft(x)
    yield "numpy.fft", np.complex128, lambda x: np.fft.fft(x)
    yield "scipy.fft", np.complex64, lambda x: scipy.fft.fft(x)
    yield "scipy.fft", np.complex128, lambda x: scipy.fft.fft(x)
    if dft_allowed:
        yield "mddsp.dft", np.complex64, lambda x: dsp.dft(x)
        yield "mddsp.dft", np.complex128, lambda x: dsp.dft(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-log2", type=int, default=16)
    parser.add_argument("--dft-max-log2", type=int, default=12)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--csv", type=pathlib.Path)
    args = parser.parse_args()

    print(f"# numpy {np.__version__}, scipy {scipy.__version__}, mddsp {dsp.__version__}")
    rows = []
    for log2n in range(1, args.max_log2 + 1):
        n = 1 << log2n
        errors: dict[tuple[str, str], list[float]] = {}
        for trial in range(args.trials):
            rng = np.random.default_rng(1000 * log2n + trial)
            x = (rng.uniform(-1, 1, n) + 1j * rng.uniform(-1, 1, n)).astype(np.complex64)
            exact = ref.fft(x)
            for name, dtype, func in implementations(log2n <= args.dft_max_log2):
                y = func(x.astype(dtype))
                if y.dtype != dtype:
                    raise RuntimeError(f"{name} returned {y.dtype} for {np.dtype(dtype)} input")
                errors.setdefault((name, np.dtype(dtype).name), []).append(ref.relative_error(y, exact))
        for (name, dtype_name), errs in errors.items():
            u = float(np.finfo(np.complex64 if dtype_name == "complex64" else np.complex128).eps) / 2
            rows.append(
                {
                    "n": n,
                    "implementation": name,
                    "dtype": dtype_name,
                    "median_rel_error": statistics.median(errs),
                    "max_rel_error": max(errs),
                    "median_in_u": statistics.median(errs) / u,
                    "fft_bound_in_u": ref.fft_error_bound(n, dtype_name) / u,
                    "dft_bound_in_u": ref.dft_error_bound(n, dtype_name) / u,
                }
            )
        print(f"n=2^{log2n} done", file=sys.stderr)

    header = f"{'n':>7} {'implementation':<13} {'dtype':<10} {'median err':>11} {'max err':>11} {'median/u':>9} {'FFT bound/u':>12}"
    print(header)
    for r in rows:
        print(
            f"{r['n']:>7} {r['implementation']:<13} {r['dtype']:<10} {r['median_rel_error']:>11.3e} "
            f"{r['max_rel_error']:>11.3e} {r['median_in_u']:>9.2f} {r['fft_bound_in_u']:>12.1f}"
        )
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
