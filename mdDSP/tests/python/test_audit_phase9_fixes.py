"""Regression tests for the crash-class and High defects of the Phase 9.1
audit (docs/audit/phase9-architecture-audit.md, fix plan steps 1-4). Each
test fails on the code before its fix; the crash cases killed the
interpreter instead of raising."""

import os
import sys
import warnings

import numpy as np
import pytest

import mddsp as dsp
from mddsp import _mddsp as _ext


# ------------------------------------------------------------------ H2

_SIGNAL = np.ones(100)


@pytest.mark.filterwarnings("ignore:(mel|linear)_filterbank")
@pytest.mark.parametrize("name", ["spectrogram", "mel_spectrogram", "mfcc", "lfcc"])
@pytest.mark.parametrize("n_fft, hop", [(16, 0), (0, 4)])
def test_spectrogram_family_rejects_zero_hop_and_zero_n_fft(name, n_fft, hop):
    # hop 0 was an integer division by zero in frame_count (exit code 127 on
    # Windows), reached before any validation.
    f = getattr(dsp.audio, name)
    kwargs = {"n_fft": n_fft, "hop_length": hop}
    if name != "spectrogram":
        kwargs["sample_rate"] = 8000
    with pytest.raises(ValueError):
        f(_SIGNAL, **kwargs)


@pytest.mark.filterwarnings("ignore:(mel|linear)_filterbank")
@pytest.mark.parametrize("name", ["spectrogram", "mel_spectrogram", "mfcc", "lfcc"])
def test_torch_spectrogram_family_rejects_zero_hop(name):
    torch = pytest.importorskip("torch")
    import mddsp.torch as tdsp
    f = getattr(tdsp, name)
    kwargs = {"n_fft": 16, "hop_length": 0}
    if name != "spectrogram":
        kwargs["sample_rate"] = 8000
    with pytest.raises((ValueError, RuntimeError)):
        f(torch.ones(100, dtype=torch.float64), **kwargs)


# ------------------------------------------------------------------ M5

@pytest.mark.parametrize("points", [0, 4, 5, 29, 64])
def test_calibrate_rejects_max_log2_points_outside_the_grid(points):
    # 4 gave empty tables: deserialize rejected the serialized model and
    # choose() read past an empty vector (segmentation fault).
    with pytest.raises(ValueError):
        dsp.tuning.calibrate(pool_sizes=(), include_cuda=False, max_log2_points=points)


def test_calibrate_at_the_smallest_grid_round_trips_and_chooses():
    m = dsp.tuning.calibrate(pool_sizes=(), include_cuda=False, max_log2_points=6)
    again = dsp.tuning.load_fft_cost_model(m.serialize())
    host = _ext.DataLocation.host
    assert m.choose(1024, 1, False, host)[:2] == again.choose(1024, 1, False, host)[:2]


# ------------------------------------------------------------------ M1, M2

def _native_threads():
    if sys.platform.startswith("linux"):
        return len(os.listdir("/proc/self/task"))
    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes as wt

        class Entry(ctypes.Structure):
            _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ThreadID", wt.DWORD),
                        ("th32OwnerProcessID", wt.DWORD), ("tpBasePri", wt.LONG), ("tpDeltaPri", wt.LONG),
                        ("dwFlags", wt.DWORD)]

        k = ctypes.windll.kernel32
        k.CreateToolhelp32Snapshot.restype = wt.HANDLE
        snap = k.CreateToolhelp32Snapshot(0x4, 0)  # TH32CS_SNAPTHREAD
        e = Entry()
        e.dwSize = ctypes.sizeof(e)
        pid, n = os.getpid(), 0
        ok = k.Thread32First(snap, ctypes.byref(e))
        while ok:
            n += e.th32OwnerProcessID == pid
            ok = k.Thread32Next(snap, ctypes.byref(e))
        k.CloseHandle(snap)
        return n
    pytest.skip("no native thread count on this platform")


def test_distinct_workers_values_do_not_accumulate_thread_pools():
    # Every distinct value used to keep a pool of its own for the life of the
    # process: workers = 2..16 added 135 threads (24 hardware threads).
    hardware = max(1, _ext.hardware_threads())
    x = np.random.default_rng(0).standard_normal((64, 4096)).astype(np.complex64)
    dsp.fft(x, workers=-1)
    start = _native_threads()
    for w in list(range(2, 17)) + [300]:
        dsp.fft(x, workers=w)
    assert _native_threads() <= start + 2 * hardware


def test_workers_beyond_the_hardware_threads_runs_and_matches_one_thread():
    # workers=4097 divided by zero in the threaded FFT (audit M2).
    x = np.random.default_rng(1).standard_normal(2 ** 15) + 0j
    np.testing.assert_array_equal(dsp.fft(x, workers=4097), dsp.fft(x, workers=1))


@pytest.mark.parametrize("value", [2.9, 1.0, "2"])
def test_workers_must_be_an_integer(value):
    # 2.9 was silently truncated to 2.
    with pytest.raises(TypeError):
        dsp.fft(np.ones(8, complex), workers=value)


def test_workers_accepts_numpy_integers_and_rejects_zero():
    np.testing.assert_array_equal(dsp.fft(np.ones(8, complex), workers=np.int64(2)), np.fft.fft(np.ones(8)))
    with pytest.raises(ValueError):
        dsp.fft(np.ones(8, complex), workers=0)


# ------------------------------------------------------------------ H1

_MARKER = 2 ** 32 - 1


@pytest.mark.parametrize("build", [
    lambda g, x: g.gain(_MARKER, 2.0),
    lambda g, x: g.sum(x, _MARKER),
    lambda g, x: g.product(_MARKER, x),
    lambda g, x: g.mix(x, 1.0, _MARKER, 1.0),
    lambda g, x: g.fir(_MARKER, np.ones(3)),
])
def test_graph_rejects_the_internal_marker_as_a_node_id(build):
    # gain(0xFFFFFFFF) wrote out of bounds in compile(); sum(x, 0xFFFFFFFF)
    # silently computed x + x.
    g = dsp.graph.Graph(8, dtype=np.float64)
    x = g.input()
    with pytest.raises(ValueError):
        build(g, x)


# ------------------------------------------------------------------ H4

def _cuda():
    torch = pytest.importorskip("torch")
    if not (torch.cuda.is_available() and "cuda" in dsp.backends.available()):
        pytest.skip("no CUDA device or mdDSP built without CUDA")
    return torch


@pytest.mark.parametrize("view", ["conj", "neg"])
@pytest.mark.parametrize("inverse", [False, True])
def test_cuda_fft_honours_lazy_conjugate_and_negative_views(view, inverse):
    # fft(z.conj()) computed fft(z): the raw device pointer ignored the
    # conjugate bit (relative error 1.42).
    torch = _cuda()
    import mddsp.torch as tdsp
    z = torch.randn(4, 256, dtype=torch.complex64, device="cuda")
    v = z.conj() if view == "conj" else torch._neg_view(z)
    assert v.is_conj() or v.is_neg()
    got = (tdsp.ifft if inverse else tdsp.fft)(v)
    want = (torch.fft.ifft if inverse else torch.fft.fft)(v.resolve_conj().resolve_neg())
    err = (got - want).abs().max() / want.abs().max()
    assert err < 1e-5


def test_cuda_rfft_and_irfft_of_negative_views():
    torch = _cuda()
    import mddsp.torch as tdsp
    x = torch.randn(3, 512, dtype=torch.float64, device="cuda")
    v = torch._neg_view(x)
    torch.testing.assert_close(tdsp.rfft(v), torch.fft.rfft(-x), rtol=1e-12, atol=1e-11)
    s = torch.fft.rfft(x)
    torch.testing.assert_close(tdsp.irfft(s.conj(), n=512), torch.fft.irfft(s.conj().resolve_conj(), n=512),
                               rtol=1e-12, atol=1e-12)


# ------------------------------------------------------------------ M12 (fix plan step 6)

def _torch():
    return pytest.importorskip("torch")


@pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:DeprecationWarning")  # inside PyTorch's make_dual
def test_jvp_raises_instead_of_returning_a_zero_tangent():
    # torch.func.jvp(dsp.fft, ...) returned a zero tangent (norm 0 against
    # 69.3): custom_op + register_autograd defines no forward-mode formula.
    torch = _torch()
    import mddsp.torch as tdsp
    x = torch.randn(64, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="forward-mode"):
        torch.func.jvp(tdsp.fft, (x,), (torch.randn(64, dtype=torch.float64),))


@pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:DeprecationWarning")  # inside PyTorch's make_dual
@pytest.mark.parametrize("call", [
    lambda t, x: t.fft(x),
    lambda t, x: t.rfft(x),
    lambda t, x: t.fir_filter(x.new_tensor([0.5, 0.5]), x),
    lambda t, x: t.lowpass(x, 1000.0, 8000.0),
])
def test_forward_ad_dual_tensors_raise(call):
    # With torch.autograd.forward_ad the tangent was None, silently.
    torch = _torch()
    import torch.autograd.forward_ad as fwAD
    import mddsp.torch as tdsp
    x = torch.randn(256, dtype=torch.float64)
    with fwAD.dual_level():
        dual = fwAD.make_dual(x, torch.randn_like(x))
        with pytest.raises(RuntimeError, match="forward-mode"):
            call(tdsp, dual)


def test_reverse_mode_and_vmap_still_work():
    torch = _torch()
    import mddsp.torch as tdsp
    x = torch.randn(64, dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad(tdsp.fft(x).abs().pow(2).sum(), x)
    torch.testing.assert_close(g, 2 * 64 * x.detach())   # Parseval: sum |X|^2 = n sum x^2
    xb = torch.randn(3, 64, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # PyTorch's "no batching rule" performance warning
        yb = torch.func.vmap(tdsp.fft)(xb)
    torch.testing.assert_close(yb, torch.fft.fft(xb))


# ------------------------------------------------------------------ M13

def test_a_torch_function_mode_sees_the_operator():
    # The eager fast path bypassed active TorchFunctionModes.
    torch = _torch()
    from torch.overrides import TorchFunctionMode
    import mddsp.torch as tdsp

    class Log(TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.names = []

        def __torch_function__(self, func, types, args=(), kwargs=None):
            self.names.append(str(func))
            return func(*args, **(kwargs or {}))

    x = torch.randn(32, dtype=torch.float64)
    with Log() as log:
        y = tdsp.fft(x)
    assert any("mddsp" in n and "fft" in n for n in log.names)
    torch.testing.assert_close(y, torch.fft.fft(x))


def test_cpu_operators_under_a_cuda_default_device():
    # With torch.set_default_device("cuda"), fft/fir_filter/sosfilt/lowpass
    # of a CPU tensor raised "expected a CPU tensor, got one on cuda:0".
    torch = _cuda()
    import mddsp.torch as tdsp
    x = torch.randn(2, 512, dtype=torch.float64, device="cpu")
    want = {
        "fft": tdsp.fft(x), "fir": tdsp.fir_filter(torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64), x),
        "low": tdsp.lowpass(x, 1000.0, 8000.0), "welch": tdsp.welch(x, 8000.0, nperseg=64),
    }
    with torch.device("cuda"):
        got = {
            "fft": tdsp.fft(x),
            "fir": tdsp.fir_filter(torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64, device="cpu"), x),
            "low": tdsp.lowpass(x, 1000.0, 8000.0), "welch": tdsp.welch(x, 8000.0, nperseg=64),
        }
    for k in ("fft", "fir", "low"):
        assert got[k].device.type == "cpu"
        torch.testing.assert_close(got[k], want[k], rtol=0, atol=0)
    for a, b in zip(got["welch"], want["welch"]):
        assert a.device.type == "cpu"
        torch.testing.assert_close(a, b, rtol=0, atol=0)


# ------------------------------------------------------------------ M14

@pytest.mark.parametrize("name", ["welch", "csd", "coherence"])
def test_spectral_estimates_do_not_detach_a_window_that_requires_grad(name):
    # The window was detached silently (output grad_fn None, no error).
    torch = _torch()
    import mddsp.torch as tdsp
    x = torch.randn(1024, dtype=torch.float64)
    w = torch.hann_window(64, dtype=torch.float64).requires_grad_()
    args = (x,) if name == "welch" else (x, x.flip(0))
    with pytest.raises(RuntimeError, match="not differentiable"):
        getattr(tdsp, name)(*args, window=w, nperseg=64)
    with torch.no_grad():
        f, p = getattr(tdsp, name)(*args, window=w, nperseg=64)
    assert p.grad_fn is None


@pytest.mark.parametrize("name", ["welch", "csd", "coherence"])
def test_spectral_estimates_reject_a_cuda_window(name):
    # A CUDA window was copied to the host silently.
    torch = _cuda()
    import mddsp.torch as tdsp
    x = torch.randn(1024, dtype=torch.float64)
    w = torch.hann_window(64, dtype=torch.float64, device="cuda")
    args = (x,) if name == "welch" else (x, x.flip(0))
    with pytest.raises(NotImplementedError):
        getattr(tdsp, name)(*args, window=w, nperseg=64)


# ------------------------------------------------------------------ M9 (fix plan step 7)

class _GpuArray:
    """Mock of a GPU-resident array: a CUDA DLPack device, and an
    ``__array__`` that counts implicit host copies."""

    copies = 0

    def __init__(self, data):
        self._data = np.asarray(data)

    def __dlpack_device__(self):
        return (2, 0)  # kDLCUDA, device 0

    def __dlpack__(self, **kwargs):
        raise BufferError("mock: no device buffer")

    def __array__(self, dtype=None, copy=None):
        type(self).copies += 1
        return self._data if dtype is None else self._data.astype(dtype)


def _gpu_entry_points():
    sig = np.random.default_rng(5).standard_normal(64)
    g = _GpuArray
    graph = dsp.graph.Graph(64, dtype=np.float64)
    graph.output(graph.gain(graph.input(), 2.0))
    graph.compile()
    return {
        "irfft": lambda: dsp.irfft(g(np.fft.rfft(sig))),
        "dft": lambda: dsp.transforms.dft(g(sig + 0j)),
        "idft": lambda: dsp.transforms.idft(g(sig + 0j)),
        "FftPlan": lambda: dsp.transforms.FftPlan(64).forward(g(sig + 0j)),
        "dct": lambda: dsp.transforms.dct(g(sig)),
        "idct": lambda: dsp.transforms.idct(g(sig)),
        "hilbert": lambda: dsp.transforms.hilbert(g(sig)),
        "FirFilter": lambda: dsp.filter.FirFilter([0.5, 0.5]).process(g(sig)),
        "convolve kernel": lambda: dsp.convolve(sig, g(np.ones(4))),
        "lpc": lambda: dsp.adaptive.lpc(g(sig), 4),
        "LmsFilter": lambda: dsp.adaptive.LmsFilter(4, 0.01).process(g(sig), sig),
        "Graph.process": lambda: graph.process(g(sig)),
        "Graph.process_into": lambda: graph.process_into([g(sig)], [np.empty(64)]),
    }


@pytest.mark.parametrize("name", list(_gpu_entry_points()))
def test_gpu_resident_inputs_are_never_copied_to_the_host(name):
    # These entry points used np.asarray directly, which copies a GPU array
    # through __array__ although docs/guide/arrays.md says it never happens.
    call = _gpu_entry_points()[name]
    _GpuArray.copies = 0
    with pytest.raises(TypeError, match="non-CPU device"):
        call()
    assert _GpuArray.copies == 0


# ------------------------------------------------------------------ M10

@pytest.mark.parametrize("out", [
    lambda: np.full(8, -1, ">f4"),            # byte-swapped
    lambda: np.full(8, -1, np.float64),       # other dtype
    lambda: [-1.0] * 8,                       # a list
    lambda: np.full(16, -1, np.float32)[::2],  # strided
])
def test_graph_process_into_rejects_outputs_it_cannot_write(out):
    # The binding converted such outputs into a temporary and wrote there:
    # the call returned and the caller's array stayed -1.
    g = dsp.graph.Graph(8, dtype=np.float32)
    g.output(g.gain(g.input(), 2.0))
    g.compile()
    o = out()
    with pytest.raises((TypeError, ValueError)):
        g.process_into([np.ones(8, np.float32)], [o])


def test_graph_process_into_writes_a_valid_output():
    g = dsp.graph.Graph(8, dtype=np.float32)
    g.output(g.gain(g.input(), 2.0))
    g.compile()
    o = np.full(8, -1, np.float32)
    g.process_into([np.ones(8, np.float32)], [o])
    np.testing.assert_array_equal(o, 2.0)


# ------------------------------------------------------------------ M15

def _hammer(obj_call, threads=4, rounds=20):
    import threading
    errors, barrier = [], threading.Barrier(threads)

    def run():
        barrier.wait()
        for _ in range(rounds):
            try:
                obj_call()
            except RuntimeError as e:
                errors.append(str(e))

    ts = [threading.Thread(target=run) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return errors


def test_concurrent_use_of_one_rls_filter_raises_instead_of_corrupting_it():
    # Two threads in one RlsFilter(64) gave NaN weights in 3 of 3 trials.
    rng = np.random.default_rng(6)
    x = rng.standard_normal(4000)
    d = np.convolve(x, rng.standard_normal(64))[:4000]
    f = dsp.adaptive.RlsFilter(64, forgetting=0.999)
    errors = _hammer(lambda: f.process(x, d))
    assert np.all(np.isfinite(f.weights))
    assert all("another thread" in e for e in errors)


@pytest.mark.parametrize("make", [
    lambda: (lambda f, x: f.process(x), dsp.filter.FirFilter(np.ones(256) / 256)),
    lambda: (lambda f, x: f.process(x), dsp.filter.SosFilter(dsp.filter.butter(4, 0.2))),
    lambda: (lambda f, x: f.process(np.stack([x, x])), dsp.filter.SosFilter(dsp.filter.butter(4, 0.2), channels=2)),
])
def test_concurrent_use_of_one_streaming_filter_is_detected(make):
    call, f = make()
    x = np.random.default_rng(7).standard_normal(50_000)
    errors = _hammer(lambda: call(f, x))
    assert all("another thread" in e for e in errors)


def test_one_filter_per_thread_is_unaffected():
    x = np.random.default_rng(8).standard_normal(20_000)
    want = dsp.filter.FirFilter(np.ones(64) / 64).process(x)
    filters = [dsp.filter.FirFilter(np.ones(64) / 64) for _ in range(4)]
    import threading
    results = [None] * 4

    def run(i):
        results[i] = filters[i].process(x)

    ts = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for r in results:
        np.testing.assert_array_equal(r, want)


# ------------------------------------------------------------------ M16, M17

def test_kalman_element_assignment_is_not_lost_silently():
    # kf.x[0] = 5 changed a temporary copy only.
    kf = dsp.adaptive.KalmanFilter(2, 1)
    with pytest.raises(ValueError):
        kf.x[0] = 5.0
    with pytest.raises(ValueError):
        kf.F[0, 1] = 5.0
    x = kf.x.copy()
    x[0] = 5.0
    kf.x = x
    assert kf.x[0] == 5.0


def test_kalman_rejects_wrongly_sized_matrices_from_the_extension():
    # The C++ members are assigned without a size check through the raw
    # binding; predict() then read past the end (ASan container-overflow).
    k = _ext.KalmanFilter(3, 1)
    k.F = [1.0]
    with pytest.raises(ValueError):
        k.predict()


# ------------------------------------------------------------------ M6 (fix plan step 8)

def test_istft_of_a_perturbed_stft_is_bounded_at_the_edges():
    # Edge samples were divided by w^2 down to 1e-11: a 0.1 % perturbation of
    # the STFT gave errors of 123 at the signal ends (interior 2e-3). Now:
    # samples whose window energy is at most 1e-10 of the largest are 0, and
    # elsewhere the error obeys the Cauchy-Schwarz bound of the weighted
    # overlap-add, |x^ - x| <= sqrt(sum_t dy_t^2) / sqrt(sum_t w^2).
    rng = np.random.default_rng(9)
    n, hop = 2048, 512
    x = rng.standard_normal(8 * n)
    s = dsp.stft(x, "hann", n, hop)
    ds = 1e-3 * np.abs(s) * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape))
    y = dsp.istft(s + ds, "hann", hop)
    w = dsp.windows.get_window("hann", n)
    frames = s.shape[0]
    den = np.zeros(y.size)
    dy2 = np.zeros(y.size)
    dy = np.fft.irfft(ds, n, axis=-1)            # validation only
    for t in range(frames):
        den[t * hop:t * hop + n] += w * w
        dy2[t * hop:t * hop + n] += dy[t] ** 2
    recoverable = den > 1e-10 * den.max()
    assert np.all(y[~recoverable] == 0.0)
    err = np.abs(y - x[:y.size])[recoverable]
    bound = np.sqrt(dy2[recoverable] / den[recoverable])
    assert np.all(err <= 1.001 * bound + 1e-8)
    assert err.max() < 100                       # was 123 at a sample with w^2 ~ 1e-11


def test_istft_of_an_unmodified_stft_is_exact_where_recoverable():
    x = np.random.default_rng(10).standard_normal(4096)
    y = dsp.istft(dsp.stft(x, "hann", 256, 64), "hann", 64)
    np.testing.assert_allclose(y[3:-3], x[3:y.size - 3], rtol=0, atol=1e-12)


def test_istft_warns_when_nola_fails():
    w = np.array([1.0, 0.0, 0.0, 0.0])
    s = dsp.stft(np.ones(16), w, 4, 2)
    with pytest.warns(RuntimeWarning, match="NOLA"):
        dsp.istft(s, w, 2)


# ------------------------------------------------------------------ M7

def test_istft_rejects_a_window_of_another_length():
    # 5 bins with a 2-point window came back as 10 frames of 2 bins, 11
    # samples, no error.
    with pytest.raises(ValueError, match="window has 2 samples"):
        dsp.istft(np.zeros((4, 5), complex), window=np.ones(2), hop=1)


def test_torch_istft_rejects_a_window_of_another_length():
    torch = _torch()
    import mddsp.torch as tdsp
    with pytest.raises(ValueError, match="window has 2 samples"):
        tdsp.istft(torch.zeros(4, 5, dtype=torch.complex128), hop=1, window=torch.ones(2, dtype=torch.float64))


# ------------------------------------------------------------------ M8

@pytest.mark.parametrize("exponent", [-50, -40, 40, 50])
def test_float32_coherence_does_not_depend_on_the_scale(exponent):
    # Products of float spectra underflowed (error 0.86 at 1e-12) or
    # overflowed (129 of 129 bins NaN at 1e12). Scaling by a power of two is
    # exact through the FFT, so the result must be bit-identical.
    rng = np.random.default_rng(11)
    x = rng.standard_normal(8192).astype(np.float32)
    y = (x + 0.5 * rng.standard_normal(8192)).astype(np.float32)
    a = np.float32(2.0 ** exponent)
    _, ref = dsp.spectral.coherence(x, y, nperseg=256)
    _, got = dsp.spectral.coherence(x * a, y * a, nperseg=256)
    assert np.all(np.isfinite(got))
    np.testing.assert_array_equal(got, ref)
    _, c64 = dsp.spectral.coherence(x.astype(np.float64), y.astype(np.float64), nperseg=256)
    np.testing.assert_allclose(ref, c64, rtol=0, atol=1e-5)


# ------------------------------------------------------------------ M11

def _default_pool_threshold():
    """Release threshold of device 0's default memory pool, read through the
    CUDA runtime DLL on PATH (validation only)."""
    import ctypes
    import glob
    names = ["cudart64_13.dll", "cudart64_12.dll", "libcudart.so"]
    dirs = os.environ.get("PATH", "").split(os.pathsep) + glob.glob("/usr/local/cuda*/lib64")
    for name in names:
        hits = [h for d in dirs if d for h in glob.glob(os.path.join(d, name + "*"))]
        path = hits[0] if hits else None
        if path:
            rt = ctypes.CDLL(path)
            pool = ctypes.c_void_p()
            if rt.cudaDeviceGetDefaultMemPool(ctypes.byref(pool), 0) != 0:
                pytest.skip("cudaDeviceGetDefaultMemPool failed")
            value = ctypes.c_uint64()
            assert rt.cudaMemPoolGetAttribute(pool, 4, ctypes.byref(value)) == 0  # cudaMemPoolAttrReleaseThreshold
            return value.value
    pytest.skip("CUDA runtime library not found on PATH")


def test_cuda_host_path_memory_is_bounded_and_releasable():
    # A large backend="cuda" transform kept 368 MiB of device memory for the
    # life of the process, and the default pool was set to keep everything.
    if "cuda" not in dsp.backends.available():
        pytest.skip("no CUDA backend")
    x = np.ones((8, 2 ** 20), np.complex128)              # 128 MiB in, 128 MiB out
    dsp.fft(x[:, :1024].copy(), backend="cuda")           # warm-up
    dsp.fft(x, backend="cuda")
    assert dsp.backends.cuda_cached_memory() <= 64 << 20
    dsp.backends.cuda_release_memory()
    assert dsp.backends.cuda_cached_memory() == 0
    assert _default_pool_threshold() == 0                  # CUDA's default, untouched
