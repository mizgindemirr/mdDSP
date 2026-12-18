"""Wall-clock comparison of Phase 2 operations with NumPy/SciPy, called from Python.

Each line times the same computation in both libraries (same inputs, same
parameters, results checked to agree before timing), alternating the two in
each of `--repeat` rounds. Reported: minimum per-call times and the ratios of
minima and medians. SciPy FFTs use workers=1. Usage: python compare_phase2.py [--repeat 9]
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import timeit

import numpy as np
import scipy
import scipy.fft
import scipy.signal as ss

import mddsp as dsp


def time_pair(f, g, repeat):
    """Median and minimum per-call times of f and g, timed in alternation in
    each of `repeat` rounds so both see the same machine conditions."""
    tf, tg = timeit.Timer(f), timeit.Timer(g)
    nf, ng = tf.autorange()[0], tg.autorange()[0]
    rf, rg = [], []
    for _ in range(repeat):
        rf.append(tf.timeit(nf) / nf)
        rg.append(tg.timeit(ng) / ng)
    return (statistics.median(rf), min(rf)), (statistics.median(rg), min(rg))


def case(name, ours, theirs, repeat, check=True):
    if check:
        a, b = ours(), theirs()
        a = a[1] if isinstance(a, tuple) else a
        b = b[1] if isinstance(b, tuple) else b
        err = np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b))
        assert err < 1e-6, f"{name}: results differ ({err:.2e})"
    (m_ours, b_ours), (m_theirs, b_theirs) = time_pair(ours, theirs, repeat)
    print(f"{name:<52} mddsp {b_ours * 1e6:11.1f} us   reference {b_theirs * 1e6:11.1f} us   "
          f"ratio(min) {b_ours / b_theirs:5.2f}   ratio(median) {m_ours / m_theirs:5.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=9)
    r = parser.parse_args().repeat
    print(f"# python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
          f"mddsp {dsp.__version__}, cpus {os.cpu_count()}")
    print("# ratio < 1: mdDSP faster")
    rng = np.random.default_rng(0)

    for n in (1024, 65536, 1 << 20):
        x = rng.standard_normal(n)
        case(f"rfft n={n} float64 (numpy.fft.rfft)", lambda: dsp.rfft(x), lambda: np.fft.rfft(x), r)
        case(f"rfft n={n} float64 (scipy.fft.rfft)", lambda: dsp.rfft(x), lambda: scipy.fft.rfft(x, workers=1), r)
        plan = dsp.RealFftPlan(n)
        out = np.empty(n // 2 + 1, complex)
        case(f"rfft n={n} float64, preplanned (scipy.fft.rfft)", lambda: plan.forward(x, out=out),
             lambda: scipy.fft.rfft(x, workers=1), r)

    batch = rng.standard_normal((256, 512))
    case("fft batch 256 x 512 complex128 (scipy.fft.fft)", lambda: dsp.fft(batch.astype(complex)),
         lambda: scipy.fft.fft(batch.astype(complex), workers=1), r)

    for na, nb in ((1000, 32), (10000, 1000), (1 << 18, 4096)):
        a, b = rng.standard_normal(na), rng.standard_normal(nb)
        case(f"convolve {na} x {nb} (scipy.signal.convolve auto)", lambda: dsp.convolve(a, b),
             lambda: ss.convolve(a, b), r)

    x = rng.standard_normal(100000)
    sos = ss.ellip(8, 0.5, 70, 0.2, output="sos")
    case("sosfilt elliptic order 8, 1e5 samples", lambda: dsp.filter.sosfilt(sos, x), lambda: ss.sosfilt(sos, x), r)
    b, a = ss.butter(4, 0.2)
    case("lfilter butter order 4, 1e5 samples", lambda: dsp.filter.lfilter(b, a, x), lambda: ss.lfilter(b, a, x), r)
    taps = ss.firwin(64, 0.2)
    case("FIR 64 taps, 1e5 samples (scipy.signal.lfilter)", lambda: dsp.filter.fir_filter(taps, x),
         lambda: ss.lfilter(taps, [1.0], x), r)
    case("FIR 64 taps, 1e5 samples (scipy.signal.oaconvolve)", lambda: dsp.filter.fir_filter(taps, x),
         lambda: ss.oaconvolve(x, taps)[: x.size], r)

    case("design ellip order 10 band-pass, sos", lambda: dsp.filter.ellip(10, 0.5, 80, [0.2, 0.3], "bandpass"),
         lambda: ss.ellip(10, 0.5, 80, [0.2, 0.3], "bandpass", output="sos"), r, check=False)

    y = rng.standard_normal(1 << 20)
    case("welch 2^20 samples, nperseg 1024", lambda: dsp.spectral.welch(y, nperseg=1024),
         lambda: ss.welch(y, nperseg=1024), r)
    z = y + rng.standard_normal(1 << 20)
    case("coherence 2^20 samples, nperseg 1024", lambda: dsp.spectral.coherence(y, z, nperseg=1024),
         lambda: ss.coherence(y, z, nperseg=1024), r)

    w = ss.get_window("hann", 512)
    sft = ss.ShortTimeFFT(w, hop=128, fs=1.0, phase_shift=None)  # phase relative to frame start, as mddsp
    frames = 1 + (y.size - 512) // 128
    # ShortTimeFFT.stft pads the ends; restrict it to the same unpadded frames
    # (p0 = first frame fully inside the signal) and compare work per frame.
    p0 = sft.lower_border_end[1]
    case("stft 2^20 samples, 512/128 (ShortTimeFFT, same frames)",
         lambda: dsp.stft(y, w, 512, 128),
         lambda: sft.stft(y, p0=p0, p1=p0 + frames).T, r)


if __name__ == "__main__":
    main()
