"""Arbitrary-precision reference transforms and a-priori error bounds.

The reference results are computed with mpmath at 113 bits (IEEE quadruple
precision). Inputs are float32/float64 values, which convert to mpmath exactly,
so the reference is the exact transform of the very same input up to a
relative error of order log2(N) * 2^-113, negligible against float64 rounding.
"""

from __future__ import annotations

import math

import mpmath
import numpy as np

PRECISION_BITS = 113


def _to_mp(x: np.ndarray) -> list:
    return [mpmath.mpc(float(z.real), float(z.imag)) for z in np.asarray(x, dtype=np.complex128)]


def fft(x: np.ndarray, inverse: bool = False) -> list:
    """Unnormalised radix-2 DFT of a power-of-two-length array, in mpmath."""
    n = len(x)
    if n & (n - 1):
        raise ValueError("length must be a power of two")
    sign = 1 if inverse else -1
    with mpmath.workprec(PRECISION_BITS):
        bits = n.bit_length() - 1
        data = _to_mp(x)
        data = [data[int(format(i, f"0{bits}b")[::-1], 2) if bits else 0] for i in range(n)]
        twiddles = [mpmath.expjpi(mpmath.mpf(2 * sign * k) / n) for k in range(n // 2)]
        half = 1
        while half < n:
            stride = n // (2 * half)
            for start in range(0, n, 2 * half):
                for k in range(half):
                    a = data[start + k]
                    b = data[start + k + half] * twiddles[k * stride]
                    data[start + k] = a + b
                    data[start + k + half] = a - b
            half *= 2
        return data


def fft_any(x: np.ndarray) -> list:
    """Unnormalised forward DFT of any length, in mpmath: recursive
    decimation in time by the smallest prime factor, direct summation for
    prime lengths. Exact to about 2^-113 relative."""
    with mpmath.workprec(PRECISION_BITS):
        return _fft_any(_to_mp(x))


def _fft_any(data: list) -> list:
    n = len(data)
    if n == 1:
        return data
    p = next(q for q in range(2, n + 1) if n % q == 0)
    if p == n:
        roots = [mpmath.expjpi(mpmath.mpf(-2 * j) / n) for j in range(n)]
        return [mpmath.fsum(data[j] * roots[(j * k) % n] for j in range(n)) for k in range(n)]
    m = n // p
    subs = [_fft_any(data[r::p]) for r in range(p)]
    roots = [mpmath.expjpi(mpmath.mpf(-2 * j) / n) for j in range(n)]
    return [mpmath.fsum(subs[r][k % m] * roots[(r * k) % n] for r in range(p)) for k in range(n)]


def dft(x: np.ndarray, inverse: bool = False) -> list:
    """Unnormalised DFT of any length by direct summation, in mpmath. O(N^2)."""
    n = len(x)
    sign = 1 if inverse else -1
    with mpmath.workprec(PRECISION_BITS):
        data = _to_mp(x)
        roots = [mpmath.expjpi(mpmath.mpf(2 * sign * j) / n) for j in range(n)]
        return [mpmath.fsum(data[j] * roots[(j * k) % n] for j in range(n)) for k in range(n)]


def relative_error(computed: np.ndarray, reference: list) -> float:
    """||computed - reference||_2 / ||reference||_2, evaluated in mpmath."""
    with mpmath.workprec(PRECISION_BITS):
        computed = _to_mp(computed)
        num = mpmath.fsum(abs(c - r) ** 2 for c, r in zip(computed, reference))
        den = mpmath.fsum(abs(r) ** 2 for r in reference)
        return float(mpmath.sqrt(num / den))


def _real_dtype(dtype) -> np.dtype:
    return np.dtype({np.dtype(np.complex64): np.float32, np.dtype(np.complex128): np.float64}[np.dtype(dtype)])


def twiddle_error_bound(dtype) -> float:
    """See tests/unit/test_support.hpp for the derivation."""
    u_double = np.finfo(np.float64).eps / 2
    if _real_dtype(dtype) == np.float64:
        return 5 * u_double
    return np.finfo(np.float32).eps / 2 + 5 * u_double


def gamma(k: float, u: float) -> float:
    return k * u / (1 - k * u)


def fft_error_bound(n: int, dtype) -> float:
    """Higham (2002), Theorem 24.2, for the radix-2 Cooley-Tukey FFT."""
    u = float(np.finfo(_real_dtype(dtype)).eps) / 2
    mu = twiddle_error_bound(dtype)
    eta = mu + gamma(4, u) * (math.sqrt(2) + mu)
    levels = math.log2(n) if n > 1 else 0.0
    return levels * eta / (1 - levels * eta)


def mixed_radix_error_bound(factors, dtype) -> float:
    """See tests/unit/test_support.hpp (mixed_radix_error_bound)."""
    u = float(np.finfo(_real_dtype(dtype)).eps) / 2
    mu = twiddle_error_bound(dtype)
    # gamma(r + 3): radix 3, 7, 11, 13 butterflies have r + 3 roundings on the
    # longest path (audit: twiddle product, multiplication by w_r, r - 1 sums).
    b = sum(math.sqrt(r) * (math.sqrt(2) * gamma(r + 3, u) + 2 * mu) for r in factors)
    return b / (1 - b)


def bluestein_error_bound(n: int, m: int, dtype) -> float:
    """See tests/unit/test_support.hpp (bluestein_error_bound)."""
    u = float(np.finfo(_real_dtype(dtype)).eps) / 2
    mu = twiddle_error_bound(dtype)
    b = fft_error_bound(m, dtype)
    beta = fft_error_bound(m, np.complex128) + u
    b2, b1, a1 = math.sqrt(2 * n - 1), 2 * n - 1, math.sqrt(n)
    conv = b * (b1 + a1 * b2) + (math.sqrt(2) * gamma(2, u) + b + beta) * a1 * b2
    return conv / math.sqrt(n) + 2 * (math.sqrt(2) * gamma(2, u) + mu)


def dft_error_bound(n: int, dtype) -> float:
    """Normwise bound for direct summation; see tests/unit/test_support.hpp."""
    u = float(np.finfo(_real_dtype(dtype)).eps) / 2
    mu = twiddle_error_bound(dtype)
    return math.sqrt(n) * math.sqrt(2) * (gamma(n + 1, u) + mu) * (1 + u)
