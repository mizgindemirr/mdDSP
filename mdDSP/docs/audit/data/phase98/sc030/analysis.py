"""SC-030: the libFuzzer input of CI run 50086836825 (filters-crash-0318e6ea...).

Compares the double-precision design (SciPy, OpenDSP) with a 60-digit
reference computed with mpmath along SciPy's own steps (cheb2ap, prewarp at
fs = 2, lp2lp, bilinear), for the decoded specification. Run with the OpenDSP
package on PYTHONPATH; prints the report recorded in analysis.txt.
"""
import mpmath as mp
import numpy as np
import scipy
from scipy import signal

FS = 21846.340442000001          # decoded from the 41-byte input
EDGE = 8468.2095601706933        # Chebyshev II: stopband edge, Hz
RS = 397.642                     # stopband attenuation, dB
RP = 1.3730724200000002          # decoded, not used by Chebyshev II
ORDER = 2

mp.mp.dps = 60


def reference_poles():
    """Digital poles of SciPy's cheby2(2, RS, EDGE, fs=FS), in 60 digits."""
    n = ORDER
    de = 1 / mp.sqrt(mp.power(10, RS / 10) - 1)
    mu = mp.asinh(1 / de) / n
    poles = []
    for m in range(-n + 1, n, 2):
        p = -mp.exp(1j * mp.pi * m / (2 * n))
        p = mp.sinh(mu) * mp.re(p) + 1j * mp.cosh(mu) * mp.im(p)
        poles.append(1 / p)
    wn = 2 * mp.mpf(EDGE) / mp.mpf(FS)            # normalised, Nyquist = 1
    warped = 2 * 2 * mp.tan(mp.pi * wn / 2)       # SciPy prewarps at fs = 2
    analog = [p * warped for p in poles]
    return [(4 + p) / (4 - p) for p in analog]    # bilinear, fs = 2


def triangle(a1, a2):
    """The test of analysis::is_stable for one section (a0 = 1)."""
    return abs(a2) < 1.0 and abs(a1) < 1.0 + a2


print(f"numpy {np.__version__}, scipy {scipy.__version__}, mpmath {mp.__version__}")
print(f"spec: Chebyshev II low-pass, order {ORDER}, fs {FS!r} Hz, stopband edge {EDGE!r} Hz "
      f"({2 * EDGE / FS:.6f} x Nyquist), rs {RS} dB (rp {RP} decoded, unused)")
print(f"double precision: u = 2^-53 = {2.0**-53:.3e}; 20 log10(u) = {20 * np.log10(2.0**-53):.1f} dB")

ref = reference_poles()
p = ref[0] if mp.im(ref[0]) > 0 else ref[1]
a1, a2 = -2 * mp.re(p), mp.re(p) ** 2 + mp.im(p) ** 2
print("\n60-digit reference")
print(f"  pole                {mp.nstr(mp.re(p), 25)} +/- {mp.nstr(mp.im(p), 6)} j")
print(f"  |p|                 {mp.nstr(abs(p), 25)}   (1 - |p| = {mp.nstr(1 - abs(p), 6)})")
print(f"  |1 - p|             {mp.nstr(abs(1 - p), 6)}")
print(f"  a1                  {mp.nstr(a1, 25)}")
print(f"  a2                  {mp.nstr(a2, 25)}")
print(f"  1 + a1 + a2         {mp.nstr(1 + a1 + a2, 6)}   (= |1 - p|^2; compare u = 1.1e-16)")
print(f"  pole shift from a coefficient error of u:  about {mp.nstr(mp.mpf(2)**-53 / abs(2 * mp.im(p)), 3)}"
      f" ({mp.nstr(mp.mpf(2)**-53 / abs(2 * mp.im(p)) / (1 - abs(p)), 3)} x the distance to the circle)")

sos = signal.cheby2(ORDER, RS, EDGE, btype="lowpass", fs=FS, output="sos")
s = sos[0]
sa1, sa2 = s[4] / s[3], s[5] / s[3]
print("\nSciPy (double)")
print(f"  sos                 {[float(v) for v in s]}")
print(f"  a1, a2              {sa1!r}, {sa2!r}")
print(f"  a1, a2 rel. error   {float(abs((sa1 - a1) / a1)):.2e}, {float(abs((sa2 - a2) / a2)):.2e}")
print(f"  1 + a1 + a2 (exact in mpmath from the stored doubles)  {mp.nstr(1 + mp.mpf(sa1) + mp.mpf(sa2), 6)}")
print(f"  roots               {np.roots([1.0, sa1, sa2])}")
print(f"  max |root|          {np.max(np.abs(np.roots([1.0, sa1, sa2])))!r}")
print(f"  stable as stored    {triangle(sa1, sa2)}")

try:
    import opendsp
    z, pz, k = opendsp.filter.cheby2(ORDER, RS, EDGE, fs=FS, output="zpk")
    pp = pz[np.argmax(np.imag(pz))]
    print("\nOpenDSP iir_zpk (double, this build)")
    print(f"  pole                {pp!r}  |p| = {abs(pp)!r}")
    print(f"  rel. error vs ref.  {float(abs((mp.mpc(pp.real, pp.imag) - p) / p)):.2e}")
    try:
        opendsp.filter.cheby2(ORDER, RS, EDGE, fs=FS, output="sos")
        print("  iir_sos: returned a design")
    except ValueError as e:
        print(f"  iir_sos: ValueError: {e}")
except ImportError as e:
    print(f"\nOpenDSP not importable: {e}")
