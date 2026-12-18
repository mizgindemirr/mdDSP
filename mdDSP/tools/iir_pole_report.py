"""IIR pole/zero agreement with SciPy, at full precision (Phase 9.7, CI-016).

Prints the platform and library versions, then for every family and band type
of tests/python/test_phase2_api.py::test_iir_designs_match_scipy:

- the largest pole and zero error after np.sort_complex pairing (the old test)
  and after one-to-one matching (the current test);
- how many conjugate pairs have real parts that are not bit-identical, in
  mdDSP's and in SciPy's result: such a pair is what makes the sorted order
  of two equal root sets differ;
- for the case that failed on macOS arm64 (ellip bandpass), every pole of both
  libraries at full precision.

Run with mdDSP, NumPy and SciPy importable: python tools/iir_pole_report.py
"""
import platform
import sys

import numpy as np
import scipy
import scipy.signal as ss
from scipy.optimize import linear_sum_assignment

import mddsp as dsp

FAMILIES = {
    "butter": (lambda wn, bt: dsp.filter.butter(5, wn, bt, output="zpk"), lambda wn, bt: ss.butter(5, wn, bt, output="zpk")),
    "cheby1": (lambda wn, bt: dsp.filter.cheby1(5, 0.5, wn, bt, output="zpk"), lambda wn, bt: ss.cheby1(5, 0.5, wn, bt, output="zpk")),
    "cheby2": (lambda wn, bt: dsp.filter.cheby2(5, 50, wn, bt, output="zpk"), lambda wn, bt: ss.cheby2(5, 50, wn, bt, output="zpk")),
    "ellip": (lambda wn, bt: dsp.filter.ellip(5, 0.5, 60, wn, bt, output="zpk"), lambda wn, bt: ss.ellip(5, 0.5, 60, wn, bt, output="zpk")),
}
BANDS = {"lowpass": 0.3, "highpass": 0.3, "bandpass": [0.2, 0.5], "bandstop": [0.2, 0.5]}


def sorted_err(a, b):
    return float(np.max(np.abs(np.sort_complex(a) - np.sort_complex(b)))) if len(a) else 0.0


def matched(a, b):
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    if a.size == 0:
        return 0.0, a, b
    d = np.abs(a[:, None] - b[None, :])
    r, c = linear_sum_assignment(d)
    return float(d[r, c].max()), a[r], b[c]


def asymmetric_pairs(r):
    """Conjugate pairs (by nearest conjugate) whose real parts differ in any bit."""
    r = np.asarray(r, complex)
    cplx = [x for x in r if x.imag > 0]
    count = 0
    for x in cplx:
        partner = r[np.argmin(np.abs(r - np.conj(x)))]
        if partner.real != x.real or partner.imag != -x.imag:
            count += 1
    return count


def main():
    print(f"python {sys.version.split()[0]} on {platform.system()} {platform.machine()} ({platform.platform()})")
    print(f"numpy {np.__version__}, scipy {scipy.__version__}, mddsp {dsp.__version__}")
    print(f"{'case':<20}{'poles sorted':>14}{'poles matched':>15}{'zeros sorted':>14}{'zeros matched':>15}  asym ours/scipy")
    worst = 0.0
    for fam, (ours, theirs) in sorted(FAMILIES.items()):
        for bt, wn in sorted(BANDS.items()):
            z, p, _ = ours(wn, bt)
            zr, pr, _ = theirs(wn, bt)
            pm, _, _ = matched(p, pr)
            zm, _, _ = matched(z, zr)
            worst = max(worst, pm)
            print(f"{fam + ' ' + bt:<20}{sorted_err(p, pr):>14.3e}{pm:>15.3e}{sorted_err(z, zr):>14.3e}{zm:>15.3e}"
                  f"  {asymmetric_pairs(p)}+{asymmetric_pairs(z)} / {asymmetric_pairs(pr)}+{asymmetric_pairs(zr)}")
    _, p, _ = FAMILIES["ellip"][0](BANDS["bandpass"], "bandpass")
    _, pr, _ = FAMILIES["ellip"][1](BANDS["bandpass"], "bandpass")
    print("ellip bandpass poles, np.sort_complex order (ours | scipy):")
    for x, y in zip(np.sort_complex(p), np.sort_complex(pr)):
        print(f"  {x.real:+.17e} {x.imag:+.17e} | {y.real:+.17e} {y.imag:+.17e}  |diff| {abs(x - y):.3e}")
    err, a, b = matched(p, pr)
    print("ellip bandpass poles, matched (ours | scipy | ulp re/im):")
    for x, y in zip(a, b):
        ur = abs(x.real - y.real) / np.spacing(abs(y.real))
        ui = abs(x.imag - y.imag) / np.spacing(abs(y.imag))
        print(f"  {x.real:+.17e} {x.imag:+.17e} | {y.real:+.17e} {y.imag:+.17e}  {ur:.0f}/{ui:.0f}")
    print(f"largest matched pole error over all cases: {worst:.3e} (test tolerance 1e-12)")


if __name__ == "__main__":
    main()
