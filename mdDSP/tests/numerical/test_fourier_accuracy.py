"""Accuracy of the transforms against an exact (113-bit) reference.

Every tolerance is an a-priori error bound from the literature (see
mp_reference.py), not a fitted constant.
"""

import math

import numpy as np
import pytest

import mp_reference as ref
import mddsp as dsp

DTYPES = [np.complex64, np.complex128]


def random_signal(n, dtype, seed):
    rng = np.random.default_rng(seed)
    return (rng.uniform(-1, 1, n) + 1j * rng.uniform(-1, 1, n)).astype(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log2n", range(0, 13))
@pytest.mark.parametrize("traversal", ["iterative", "recursive"])
def test_fft_error_within_higham_bound(dtype, log2n, traversal):
    n = 1 << log2n
    x = random_signal(n, dtype, seed=log2n)
    exact = ref.fft(x)
    plan = dsp.FftPlan(n, dtype=dtype, traversal=traversal)
    assert ref.relative_error(plan.forward(x), exact) <= ref.fft_error_bound(n, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log2n", [1, 5, 10, 12])
def test_ifft_error_within_higham_bound(dtype, log2n):
    n = 1 << log2n
    x = random_signal(n, dtype, seed=100 + log2n)
    exact = ref.fft(x, inverse=True)
    # The inverse is scaled by 1/N (exact for powers of two); compare unscaled.
    computed = dsp.ifft(x, norm="forward")
    assert ref.relative_error(computed, exact) <= ref.fft_error_bound(n, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3, 5, 7, 12, 31, 64, 97, 100, 127])
def test_dft_error_within_summation_bound(dtype, n):
    x = random_signal(n, dtype, seed=n)
    exact = ref.dft(x)
    assert ref.relative_error(dsp.dft(x), exact) <= ref.dft_error_bound(n, dtype)


def _factors(n):
    """Radices in the order the library uses: 4s, then 2, 3, 5, 7, 11, 13."""
    f = []
    while n % 4 == 0:
        f.append(4)
        n //= 4
    for p in (2, 3, 5, 7, 11, 13):
        while n % p == 0:
            f.append(p)
            n //= p
    return f if n == 1 else None


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [3, 5, 6, 7, 11, 12, 13, 15, 45, 77, 100, 143, 360, 1000, 1001,
                               17, 19, 97, 101, 251, 257, 1009])
def test_any_length_fft_error_within_bound(dtype, n):
    x = random_signal(n, dtype, seed=n + 7)
    exact = ref.fft_any(x)
    plan = dsp.FftPlan(n, dtype=dtype)
    factors = _factors(n)
    if factors is not None:
        assert plan.algorithm == "mixed_radix"
        bound = ref.mixed_radix_error_bound(factors, dtype)
    else:
        assert plan.algorithm == "bluestein"
        bound = ref.bluestein_error_bound(n, 1 << (2 * n - 2).bit_length(), dtype)
    assert ref.relative_error(plan.forward(x), exact) <= bound


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [17, 97, 251, 1009])
def test_bluestein_error_is_close_to_typical(dtype, n):
    """Regression sensitivity, not a proof. The a-priori Bluestein bound above is
    10^4 times larger than the observed error, so it cannot detect an
    implementation that is 10^4 times worse (e.g. a chirp exp(-i pi n^2/N)
    evaluated with the angle rounded in double: 4e-13 at N = 1009, 1e-11 at
    N = 65537). Observed relative errors are at most 0.4 u log2(M) (M the inner
    FFT length); the limit 8 u log2(M) leaves a margin of 20 over the largest
    observed value and is still 20x below the naive-chirp error at N = 1009."""
    x = random_signal(n, dtype, seed=n + 7)
    exact = ref.fft_any(x)
    m = 1 << (2 * n - 2).bit_length()
    u = float(np.finfo(np.float32 if np.dtype(dtype) == np.complex64 else np.float64).eps) / 2
    plan = dsp.FftPlan(n, dtype=dtype)
    assert plan.algorithm == "bluestein"
    assert ref.relative_error(plan.forward(x), exact) <= 8 * u * math.log2(m)
