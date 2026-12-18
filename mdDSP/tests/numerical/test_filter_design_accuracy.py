"""IIR designs against exact (50-digit) designs computed with mpmath.

The reference evaluates the classical closed forms independently of the
implementation under test: Butterworth and Chebyshev poles directly, and for
the elliptic filter the degree equation through the nome (q = q1^(1/N)) and the
Jacobi functions through mpmath's theta-function routines, instead of Landen
transformations.

Tolerance: each root passes through at most a few dozen floating-point
operations (about 10 Landen steps for elliptic filters, pre-warping and the
bilinear map), so a first-order error count bounds its relative error by about
100u = 1.1e-14; roots are required to be within 1e-13. The gain is a product of
up to 2N such factors and is required to be within 1e-12.
"""

import mpmath as mp
import numpy as np
import pytest

import mddsp as dsp

mp.mp.dps = 50


def _prototype(family, n, rp, rs):
    m_range = range(-n + 1, n, 2)
    zeros, poles = [], []
    if family == "butter":
        poles = [-mp.expjpi(mp.mpf(m) / (2 * n)) for m in m_range]
        gain = mp.mpf(1)
    elif family == "cheby1":
        eps = mp.sqrt(mp.mpf(10) ** (mp.mpf(rp) / 10) - 1)
        mu = mp.asinh(1 / eps) / n
        poles = [-mp.sinh(mu + 1j * mp.pi * m / (2 * n)) for m in m_range]
        gain = mp.re(mp.fprod([-p for p in poles]))
        if n % 2 == 0:
            gain /= mp.sqrt(1 + eps**2)
    elif family == "cheby2":
        de = 1 / mp.sqrt(mp.mpf(10) ** (mp.mpf(rs) / 10) - 1)
        mu = mp.asinh(1 / de) / n
        zeros = [-mp.conj(1j / mp.sin(m * mp.pi / (2 * n))) for m in m_range if m != 0]
        for m in m_range:
            p = -mp.expjpi(mp.mpf(m) / (2 * n))
            poles.append(1 / (mp.sinh(mu) * mp.re(p) + 1j * mp.cosh(mu) * mp.im(p)))
        gain = mp.re(mp.fprod([-p for p in poles]) / mp.fprod([-z for z in zeros]))
    else:  # elliptic
        ep = mp.sqrt(mp.mpf(10) ** (mp.mpf(rp) / 10) - 1)
        es = mp.sqrt(mp.mpf(10) ** (mp.mpf(rs) / 10) - 1)
        m1 = (ep / es) ** 2
        q = mp.qfrom(m=m1) ** (mp.mpf(1) / n)  # degree equation via the nome
        k = mp.kfrom(q=q)
        m = k**2
        big_k = mp.ellipk(m)
        v0 = mp.ellipf(mp.atan(1 / ep), 1 - m1) / mp.ellipk(m1) / n
        for i in range(1, n // 2 + 1):
            ui = mp.mpf(2 * i - 1) / n
            z = 1j / (k * mp.ellipfun("cd", ui * big_k, m=m))
            p = 1j * mp.ellipfun("cd", (ui - 1j * v0) * big_k, m=m)
            zeros += [z, mp.conj(z)]
            poles += [p, mp.conj(p)]
        if n % 2:
            poles.append(-mp.ellipfun("sc", v0 * big_k, m=1 - m))
        h0 = 1 if n % 2 else 1 / mp.sqrt(1 + ep**2)
        gain = h0 * mp.re(mp.fprod([-p for p in poles]) / mp.fprod([-z for z in zeros]))
    return zeros, poles, gain


def _digital_lowpass(family, n, wn, rp, rs, fs=2.0):
    zeros, poles, gain = _prototype(family, n, rp, rs)
    wo = 2 * fs * mp.tan(mp.pi * mp.mpf(wn) / fs)
    zeros = [z * wo for z in zeros]
    poles = [p * wo for p in poles]
    gain *= wo ** (len(poles) - len(zeros))
    f2 = 2 * fs
    ratio = mp.fprod([f2 - z for z in zeros]) / mp.fprod([f2 - p for p in poles])
    zd = [(f2 + z) / (f2 - z) for z in zeros] + [mp.mpf(-1)] * (len(poles) - len(zeros))
    pd = [(f2 + p) / (f2 - p) for p in poles]
    return zd, pd, gain * mp.re(ratio)


def _max_matched_error(computed, reference):
    remaining = list(np.asarray(computed, dtype=complex))
    assert len(remaining) == len(reference)
    worst = 0.0
    for r in (complex(v) for v in reference):
        i = int(np.argmin([abs(x - r) for x in remaining]))
        worst = max(worst, abs(remaining.pop(i) - r) / abs(r))
    return worst


CASES = [
    ("butter", 1, 0.3, 0, 0), ("butter", 8, 0.1, 0, 0), ("butter", 15, 0.45, 0, 0),
    ("cheby1", 3, 0.3, 1.0, 0), ("cheby1", 10, 0.2, 0.1, 0),
    ("cheby2", 5, 0.3, 0, 40), ("cheby2", 12, 0.25, 0, 100),
    ("ellip", 3, 0.3, 1.0, 40), ("ellip", 6, 0.2, 1.0, 60), ("ellip", 7, 0.45, 0.1, 80),
    ("ellip", 10, 0.3, 0.5, 90), ("ellip", 12, 0.25, 0.01, 120),
    # Very narrow transition bands: selectivity k' = 9e-5 and 6e-6.
    ("ellip", 16, 0.3, 3.0, 20), ("ellip", 20, 0.3, 3.0, 20),
]


@pytest.mark.parametrize("family, order, wn, rp, rs", CASES)
def test_lowpass_design_matches_exact_design(family, order, wn, rp, rs):
    designer = {
        "butter": lambda: dsp.filter.butter(order, wn, output="zpk"),
        "cheby1": lambda: dsp.filter.cheby1(order, rp, wn, output="zpk"),
        "cheby2": lambda: dsp.filter.cheby2(order, rs, wn, output="zpk"),
        "ellip": lambda: dsp.filter.ellip(order, rp, rs, wn, output="zpk"),
    }[family]
    z, p, k = designer()
    zr, pr, kr = _digital_lowpass(family, order, wn, rp, rs)
    assert _max_matched_error(p, pr) <= 1e-13
    assert _max_matched_error(z, zr) <= 1e-13
    assert abs(k - float(kr)) / abs(float(kr)) <= 1e-12
