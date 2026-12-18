"""mdDSP against NumPy, SciPy and FFTW (pyFFTW) from Python, for the 0.9 audit.

Methodology (docs/performance/audit-report.md §8):
- same precision (complex64 with complex64, complex128 with complex128),
  same size, backward normalisation, one thread for every library unless a
  section says otherwise;
- every candidate is warmed up; candidates are interleaved within each round
  (so slow drifts and external load hit all of them alike); 15 rounds; the
  minimum and the median per call are reported;
- "preplanned": plan objects built before timing, output preallocated where
  the API allows (mdDSP plan.forward(x, out=), FFTW builder with fixed
  arrays; numpy/scipy have no such API and allocate their output);
- "unplanned": the plain function call, with whatever caching the library
  does by itself (numpy/scipy/mdDSP keep plan caches; pyFFTW's interfaces
  cache is disabled and FFTW_ESTIMATE planning is done per call);
- FFTW plans for "preplanned" use FFTW_MEASURE (planning time excluded).
FFTW is GPL; it is used here only as a measurement reference and is not part
of mdDSP. Apple Accelerate and cuFFT-from-Python are not available here.
"""

from __future__ import annotations

import os
import platform
import statistics
import subprocess
import sys
import timeit

import numpy as np
import pyfftw
import scipy
import scipy.fft
import scipy.signal

import mddsp as dsp

pyfftw.config.NUM_THREADS = 1
pyfftw.interfaces.cache.disable()
ROUNDS = 15


def load() -> str:
    if sys.platform == "win32":
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                           capture_output=True, text=True)
        return r.stdout.strip() + " %"
    return str(os.getloadavg()[0])


def per_call(fn, target=2e-3):
    n = 1
    while timeit.timeit(fn, number=n) < target:
        n *= 2
    return n


def race(cands: dict) -> dict:
    """Interleaved timing: {name: (min, median)} seconds per call."""
    for f in cands.values():
        f()
    reps = {k: per_call(f) for k, f in cands.items()}
    samples = {k: [] for k in cands}
    for _ in range(ROUNDS):
        for k, f in cands.items():
            samples[k].append(timeit.timeit(f, number=reps[k]) / reps[k])
    return {k: (min(v), statistics.median(v)) for k, v in samples.items()}


def row(label, res, ref):
    base = res[ref][0]
    cells = "  ".join(f"{k} {v[0] * 1e6:9.1f}us ({v[0] / base:4.2f})" for k, v in res.items())
    print(f"{label:28s} {cells}", flush=True)


def fft_section(dtype):
    print(f"\n## complex FFT, {np.dtype(dtype).name}, 1 thread: min time per call (ratio to FFTW preplanned)")
    rng = np.random.default_rng(0)
    for n in [256, 1024, 4096, 16384, 65536, 1 << 18, 1 << 20, 1000, 44100, 48000, 1009, 4099]:
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dtype)
        out = np.empty_like(x)
        plan = dsp.FftPlan(n, dtype=dtype)
        fa = pyfftw.empty_aligned(n, dtype=dtype)
        fb = pyfftw.empty_aligned(n, dtype=dtype)
        fa[:] = x
        fftw = pyfftw.FFTW(fa, fb, flags=("FFTW_MEASURE",), threads=1)
        fa[:] = x
        pre = race({"fftw": lambda: fftw(), "mddsp": lambda: plan.forward(x, out=out),
                    "scipy": lambda: scipy.fft.fft(x), "numpy": lambda: np.fft.fft(x)})
        row(f"n={n} preplanned", pre, "fftw")
        un = race({"fftw_estimate": lambda: pyfftw.interfaces.numpy_fft.fft(x, planner_effort="FFTW_ESTIMATE"),
                   "mddsp": lambda: dsp.fft(x), "scipy": lambda: scipy.fft.fft(x), "numpy": lambda: np.fft.fft(x)})
        row(f"n={n} unplanned", un, "fftw_estimate")


def batch_threads_section():
    print("\n## batch 256 x 4096 complex64, threads: min time per call (ratio to FFTW)")
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((256, 4096)) + 1j * rng.standard_normal((256, 4096))).astype(np.complex64)
    for w in (1, 4, os.cpu_count()):
        fa = pyfftw.empty_aligned(x.shape, dtype=np.complex64)
        fb = pyfftw.empty_aligned(x.shape, dtype=np.complex64)
        fa[:] = x
        fftw = pyfftw.FFTW(fa, fb, axes=(1,), flags=("FFTW_MEASURE",), threads=w)
        fa[:] = x
        res = race({"fftw": lambda: fftw(), "mddsp": lambda: dsp.fft(x, workers=w),
                    "scipy": lambda: scipy.fft.fft(x, workers=w)})
        row(f"threads={w}", res, "fftw")


def other_section():
    print("\n## other operations, float64, 1 thread: min time per call (ratio to SciPy)")
    rng = np.random.default_rng(2)
    x = rng.standard_normal(48000)
    cases = {
        "rfft n=65536": (lambda: dsp.rfft(x[:65536 // 2 * 2] if x.size >= 65536 else np.resize(x, 65536)),
                         lambda: scipy.fft.rfft(np.resize(x, 65536))),
        "dct-II n=48000": (lambda: dsp.dct(x), lambda: scipy.fft.dct(x)),
        "idct n=48000": (lambda: dsp.idct(x), lambda: scipy.fft.idct(x)),
        "hilbert n=48000": (lambda: dsp.hilbert(x), lambda: scipy.signal.hilbert(x)),
        "resample_poly 147/160": (lambda: dsp.audio.resample_poly(x, 147, 160),
                                  lambda: scipy.signal.resample_poly(x, 147, 160)),
        "resample_poly 2/1": (lambda: dsp.audio.resample_poly(x, 2, 1), lambda: scipy.signal.resample_poly(x, 2, 1)),
        "fft n=48000": (lambda: dsp.fft(x.astype(complex)), lambda: scipy.fft.fft(x.astype(complex))),
        "fft n=44100": (lambda: dsp.fft(x[:44100].astype(complex)), lambda: scipy.fft.fft(x[:44100].astype(complex))),
    }
    xr = np.resize(x, 65536)
    cases["rfft n=65536"] = (lambda: dsp.rfft(xr), lambda: scipy.fft.rfft(xr))
    for label, (a, b) in cases.items():
        res = race({"scipy": b, "mddsp": a})
        row(label, res, "scipy")


if __name__ == "__main__":
    print(f"# python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
          f"pyfftw {pyfftw.__version__}, mddsp {dsp.__version__}, cpus {os.cpu_count()}")
    print(f"# load before: {load()}")
    fft_section(np.complex128)
    fft_section(np.complex64)
    batch_threads_section()
    other_section()
    print(f"# load after: {load()}")
