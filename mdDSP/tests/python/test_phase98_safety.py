"""Phase 9.8 safety and correctness audit: Python-boundary regression tests
(docs/audit/phase9.8-safety-correctness.md). Each test failed on the code
before its fix."""
import threading

import numpy as np
import pytest

import mddsp as dsp
from mddsp import _layout as L

try:
    import torch
    import mddsp.torch as dt
except ImportError:  # the NumPy-only tests below still run
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="could not import 'torch'")


# SC-001 / SC-002: C++ undefined behaviour reachable from Python.
def test_pitch_yin_rejects_a_lag_range_beyond_the_frame():
    y = np.full(4096, 0.25)
    with pytest.raises(ValueError):
        dsp.audio.pitch_yin(y, 48000, fmin=1e-16)
    with pytest.raises(ValueError):
        dsp.audio.pitch_yin(y, 48000, fmin=1e-300)


def test_levinson_rejects_an_order_whose_successor_wraps():
    with pytest.raises(ValueError):
        dsp.adaptive.levinson_durbin([2.0, 1.0, 0.5], 2**64 - 1)


# SC-020: complex input to real-only multichannel paths was truncated.
def test_multichannel_streaming_filter_rejects_complex_input():
    f = dsp.filter.SosFilter(dsp.filter.butter(2, 0.2), channels=2)
    with pytest.raises(TypeError):
        f.process(np.ones((2, 16)) * (1 + 1j))
    single = dsp.filter.SosFilter(dsp.filter.butter(2, 0.2))
    with pytest.raises(TypeError):  # the single-channel path already raised
        single.process(np.ones(16) * (1 + 1j))


@needs_torch
def test_torch_fir_filter_rejects_complex_signals_for_every_tap_shape():
    x = torch.randn(2, 3, 64, dtype=torch.complex64)
    with pytest.raises(TypeError):
        dt.fir_filter(torch.randn(3, 5), x)
    with pytest.raises(TypeError):
        dt.fir_filter(torch.randn(5), x)


# SC-021: misaligned buffers were passed to C++ as typed pointers.
def test_misaligned_arrays_are_copied_or_refused():
    raw = np.zeros(8 * 1001, dtype=np.uint8)
    x = np.frombuffer(raw, dtype=np.float64, count=1000, offset=1)
    assert not x.flags.aligned and x.flags.c_contiguous
    xs = np.sin(0.01 * np.arange(1000))
    raw[1:8001] = xs.view(np.uint8)
    expect = dsp.filter.fir_filter([0.5, 0.5], xs)
    assert np.array_equal(dsp.filter.fir_filter([0.5, 0.5], x), expect)
    assert np.array_equal(dsp.fft(x), dsp.fft(xs))
    out = np.frombuffer(bytearray(8 * 1001), dtype=np.float64, count=1000, offset=1)
    assert out.flags.writeable and not out.flags.aligned
    with pytest.raises(ValueError):
        dsp.filter.fir_filter([0.5, 0.5], xs, out=out)


# SC-022: complex coefficients and windows were truncated with a warning.
@pytest.mark.parametrize("call", [
    lambda: dsp.filter.freqz(np.array([1, 1j])),
    lambda: dsp.filter.freqz([1.0], np.array([1, 0.5j])),
    lambda: dsp.filter.roots(np.array([1, 1j, 2])),
    lambda: dsp.filter.is_stable(a=np.array([1, 0.5j])),
    lambda: dsp.windows.general_cosine(8, np.array([0.5, 0.5j])),
    lambda: dsp.filter.firwin(11, 0.3, window=np.ones(11) * (1 + 1j)),
])
def test_complex_coefficients_raise_instead_of_being_truncated(call):
    with pytest.raises(TypeError):
        call()


@needs_torch
def test_torch_complex_coefficients_and_windows_raise():
    x = torch.randn(64)
    with pytest.raises(TypeError):
        dt.sosfilt(torch.tensor([[1, 0, 0, 1, 0.5j, 0]], dtype=torch.complex128), x)
    with pytest.raises(TypeError):
        dt.fir_filter(torch.tensor([1, 1j]), x)
    with pytest.raises(TypeError):
        dt.convolve(x, np.array([1, 1j]))
    with pytest.raises(TypeError):
        dt.stft(x, nperseg=16, window=torch.ones(16, dtype=torch.complex64))


# SC-023: state changes racing with process() on another thread.
def test_graph_reset_is_guarded_against_concurrent_processing():
    g = dsp.graph.Graph(1 << 16, dtype=np.float64)
    n = g.input()
    g.output(g.fir(n, np.ones(255) / 255))
    g.compile()
    block = np.random.default_rng(0).standard_normal(1 << 16)
    errors, stop = [], threading.Event()

    def worker():
        while not stop.is_set():
            try:
                g.process(block)
            except RuntimeError as e:
                errors.append(e)

    import time
    t = threading.Thread(target=worker)
    t.start()
    raised = 0
    try:
        deadline = time.monotonic() + 5.0
        while raised == 0 and time.monotonic() < deadline:
            try:
                g.reset()
            except RuntimeError:
                raised += 1
    finally:
        stop.set()
        t.join()
    assert raised > 0  # some resets met a running process() and were refused


# SC-024: small validation gaps.
def test_irfft_validates_n_as_an_integer():
    z = dsp.rfft(np.ones(8))
    with pytest.raises(TypeError):
        dsp.irfft(z, n=True)
    with pytest.raises(TypeError):
        dsp.irfft(z, n=8.0)
    assert dsp.irfft(z, n=8).shape == (8,)


def test_axis_out_of_range_raises_value_error():
    with pytest.raises(ValueError):
        dsp.filter.fir_filter([1.0, 2.0], np.ones(8), axis=3)
    with pytest.raises(ValueError):
        dsp.spectral.periodogram(np.ones(8), axis=5)


def test_workers_rejects_bool():
    with pytest.raises(TypeError):
        L.workers(True)
    with pytest.raises(TypeError):
        dsp.fft(np.ones(8), workers=True)


# Concurrency: the native calls release the GIL; plan caches and pools are
# shared. Several Python threads run a mix of calls and compare with
# single-threaded results.
def test_concurrent_python_calls_match_serial_results():
    from concurrent.futures import ThreadPoolExecutor
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, 4096))
    sos = dsp.filter.butter(4, 0.2)
    jobs = [
        lambda: dsp.fft(x, workers=2),
        lambda: dsp.rfft(x[0, :1000]),
        lambda: dsp.filter.sosfilt(sos, x),
        lambda: dsp.filter.fir_filter(np.ones(31) / 31, x, workers=3),
        lambda: dsp.transforms.stft(x[1], nperseg=256)[2],
    ]
    expect = [j() for j in jobs]
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [(i % len(jobs), ex.submit(jobs[i % len(jobs)])) for i in range(200)]
        for k, f in futures:
            np.testing.assert_array_equal(f.result(), expect[k])


# SC-025 (found by fuzzing): high-order designs returned NaN coefficients.
@pytest.mark.parametrize("order", [30, 39, 50, 64])
def test_high_order_chebyshev_bandpass_matches_scipy(order):
    import scipy.signal as ss
    fs, edges = 61113.579404, [596.80465966976203, 22725.29839890531]
    sos = dsp.filter.cheby1(order, 0.68695985, edges, "bandpass", fs=fs)
    ref = ss.cheby1(order, 0.68695985, edges, "bandpass", fs=fs, output="sos")
    assert np.isfinite(sos).all()
    _, h = dsp.filter.sosfreqz(sos, 512, fs=fs)
    _, h_ref = ss.sosfreqz(ref, 512, fs=fs)
    assert np.max(np.abs(h - h_ref)) <= 1e-6 * np.max(np.abs(h_ref))
