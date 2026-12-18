"""Phase 3 operations against NumPy/SciPy, timed in alternation (see compare_phase2.py)."""

from __future__ import annotations

import os
import platform
import statistics
import timeit

import numpy as np
import scipy
import scipy.fft
import scipy.signal as ss

import mddsp as dsp


def time_pair(f, g, repeat=11):
    tf, tg = timeit.Timer(f), timeit.Timer(g)
    nf, ng = tf.autorange()[0], tg.autorange()[0]
    rf, rg = [], []
    for _ in range(repeat):
        rf.append(tf.timeit(nf) / nf)
        rg.append(tg.timeit(ng) / ng)
    return min(rf), min(rg), statistics.median(rf) / statistics.median(rg)


def case(name, ours, theirs):
    a, b = ours(), theirs()
    err = np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b))
    assert err < 1e-9, f"{name}: results differ ({err:.1e})"
    t_ours, t_theirs, med = time_pair(ours, theirs)
    print(f"{name:<46} mddsp {t_ours * 1e6:10.1f} us   reference {t_theirs * 1e6:10.1f} us   "
          f"ratio(min) {t_ours / t_theirs:5.2f}   ratio(median) {med:5.2f}", flush=True)


def main():
    print(f"# python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
          f"mddsp {dsp.__version__}, cpus {os.cpu_count()}")
    rng = np.random.default_rng(0)
    for n in (1000, 1009, 4097, 44100):
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        plan = dsp.FftPlan(n)
        out = np.empty(n, complex)
        case(f"fft n={n} ({plan.algorithm}), plan reused", lambda: plan.forward(x, out=out),
             lambda: scipy.fft.fft(x, workers=1))
    y = rng.standard_normal(48000)
    case("dct type 2 n=48000", lambda: dsp.dct(y), lambda: scipy.fft.dct(y, type=2))
    case("hilbert n=48000", lambda: dsp.hilbert(y), lambda: ss.hilbert(y))
    case("resample_poly 48000 -> 44100 (147/160)", lambda: dsp.audio.resample_poly(y, 147, 160),
         lambda: ss.resample_poly(y, 147, 160))
    case("resample_poly x2 up", lambda: dsp.audio.resample_poly(y, 2, 1), lambda: ss.resample_poly(y, 2, 1))
    case("autocorrelation n=48000", lambda: dsp.audio.autocorrelation(y),
         lambda: ss.correlate(y, y, "full", method="fft")[y.size - 1:])


if __name__ == "__main__":
    main()
