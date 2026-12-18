"""Phase 3 Python API against NumPy/SciPy (conventions; see test_phase2_api.py
for the reasoning behind the tolerances)."""

import numpy as np
import pytest
import scipy.fft
import scipy.signal as ss

import mddsp as dsp

TIGHT = 1e-12


def rel(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b)


def noise(n, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 12, 17, 100, 441, 1000, 1009])
def test_any_length_transforms_match_numpy(n):
    x = noise(n, n) + 1j * noise(n, n + 1)
    assert rel(dsp.fft(x), np.fft.fft(x)) < TIGHT
    assert rel(dsp.ifft(x), np.fft.ifft(x)) < TIGHT
    r = noise(n, n + 2)
    assert rel(dsp.rfft(r), np.fft.rfft(r)) < TIGHT
    assert rel(dsp.irfft(np.fft.rfft(r), n=n), r) < TIGHT


@pytest.mark.parametrize("n", [1, 2, 5, 8, 33, 100, 1000])
@pytest.mark.parametrize("norm", [None, "ortho"])
def test_dct_matches_scipy(n, norm):
    x = noise(n, 3)
    y = dsp.dct(x, norm=norm)
    assert rel(y, scipy.fft.dct(x, type=2, norm=norm)) < TIGHT
    assert rel(dsp.idct(y, norm=norm), x) < TIGHT


@pytest.mark.parametrize("n", [8, 99, 100, 1009])
def test_hilbert_matches_scipy(n):
    x = noise(n, 4)
    assert rel(dsp.hilbert(x), ss.hilbert(x)) < TIGHT


def test_goertzel_matches_fft_bin():
    x = noise(1000, 5)
    for k in (10, 123, 250, 400):
        assert abs(dsp.goertzel(x, k, 1000) - np.fft.fft(x)[k]) < 1e-9 * np.abs(x).sum()


def test_generators_match_scipy_definitions():
    fs, f = 8000.0, 50.0
    t = np.arange(800) / fs
    assert np.max(np.abs(dsp.generate.sine(f, fs, num_samples=800) - np.sin(2 * np.pi * f * t))) < 1e-12
    # Samples exactly on a discontinuity (phase = 0 or duty, up to rounding) may
    # fall on either side in either implementation; all others must agree.
    phase = np.mod(f * t, 1.0)
    on_edge = (np.abs(phase - 0.3) < 1e-9) | (phase < 1e-9) | (phase > 1 - 1e-9)
    differ = dsp.generate.square(f, fs, num_samples=800, duty=0.3) != ss.square(2 * np.pi * f * t, 0.3)
    assert not np.any(differ & ~on_edge)
    assert np.max(np.abs(dsp.generate.sawtooth(f, fs, num_samples=800, width=0.7) - ss.sawtooth(2 * np.pi * f * t, 0.7))) < 1e-12
    for method in ("linear", "quadratic", "logarithmic"):
        got = dsp.generate.chirp(100, 2000, 0.1, fs, num_samples=800, method=method)
        assert np.max(np.abs(got - ss.chirp(t, 100, 0.1, 2000, method=method))) < 1e-9
    s = dsp.generate.sine(frequency=1000, sample_rate=16000, duration=3.0)  # the brief's call
    assert s.shape == (48000,) and s.dtype == np.float64
    assert dsp.generate.sine(1000, 16000, 0.01, dtype=np.float32).dtype == np.float32


def test_noise_generators():
    a = dsp.generate.white_noise(num_samples=100000, seed=1, std=3.0)
    assert np.array_equal(a, dsp.generate.white_noise(num_samples=100000, seed=1, std=3.0))
    assert abs(a.std() - 3.0) < 5 * 3.0 / np.sqrt(2 * 100000)  # five standard errors of the std estimate
    p = dsp.generate.pink_noise(num_samples=4096, seed=2, std=0.5)
    assert abs(p.std() - 0.5) < 1e-12
    with pytest.raises(ValueError):
        dsp.generate.sine(1, 8000)


def test_workers_give_identical_results():
    x = np.random.default_rng(6).standard_normal((64, 1000)) + 0j
    np.testing.assert_array_equal(dsp.fft(x, workers=4), dsp.fft(x))
    np.testing.assert_array_equal(dsp.ifft(x, workers=-1), dsp.ifft(x))
    y = np.random.default_rng(7).standard_normal(1 << 16) + 0j
    np.testing.assert_array_equal(dsp.fft(y, workers=3), dsp.fft(y))
    with pytest.raises(ValueError):
        dsp.fft(y, workers=0)


def test_plan_cache_reuses_plans_and_keeps_results():
    from mddsp import transforms
    x = np.random.default_rng(8).standard_normal(4096) + 0j
    first = dsp.fft(x)
    info = transforms._complex_plan.cache_info()
    second = dsp.fft(x)
    assert transforms._complex_plan.cache_info().hits == info.hits + 1
    np.testing.assert_array_equal(first, second)
    assert transforms._complex_plan.cache_info().maxsize == transforms._PLAN_CACHE_SIZE


@pytest.mark.skipif("cuda" not in dsp.backends.available(), reason="no CUDA backend or device")
def test_cuda_backend_is_bit_identical_to_cpu():
    rng = np.random.default_rng(9)
    for dtype in (np.complex64, np.complex128):
        x = (rng.standard_normal((5, 4096)) + 1j * rng.standard_normal((5, 4096))).astype(dtype)
        for norm in ("backward", "ortho", "forward"):
            np.testing.assert_array_equal(dsp.fft(x, norm=norm, backend="cuda"), dsp.fft(x, norm=norm))
            np.testing.assert_array_equal(dsp.ifft(x, norm=norm, backend="cuda"), dsp.ifft(x, norm=norm))
    y = rng.standard_normal(1 << 20) + 0j
    np.testing.assert_array_equal(dsp.fft(y, backend="cuda"), dsp.fft(y))
    with pytest.raises(ValueError):
        dsp.fft(np.ones(1000, complex), backend="cuda")
    info = dsp.backends.cuda_device_info()
    assert info["multiprocessors"] > 0


def test_backend_argument_is_validated():
    with pytest.raises(ValueError):
        dsp.fft(np.ones(8, complex), backend="metal")
    assert dsp.backends.available()[0] == "cpu"


@pytest.mark.skipif("cuda" in dsp.backends.available(), reason="CUDA backend present")
def test_cuda_backend_missing_is_reported():
    with pytest.raises(RuntimeError):
        dsp.fft(np.ones(64, complex), backend="cuda")
    with pytest.raises(RuntimeError):
        dsp.backends.cuda_device_info()
