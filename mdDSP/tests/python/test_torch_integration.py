"""Phase 8: PyTorch integration (mddsp.torch), DLPack interoperability.

Exactness: every CPU operator runs the same compiled kernels as the NumPy
API on the same memory, so results are compared bit for bit with the NumPy
API (whose numerical accuracy is validated elsewhere). CUDA results are
compared bit for bit with the CPU FFT (the GPU kernels are bit-identical by
design, ADR-0014). Comparisons with torch.fft / torch.stft / conv1d /
torchaudio use tolerances derived in test_torch_numerics.py.
"""

import gc
import threading
import tracemalloc
import weakref

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import mddsp as npdsp  # noqa: E402
import mddsp.torch as dsp  # noqa: E402
from mddsp.torch.interoperability import from_numpy, to_numpy  # noqa: E402

CUDA = torch.cuda.is_available() and "cuda" in npdsp.backends.available()
cuda_only = pytest.mark.skipif(not CUDA, reason="no CUDA device or mdDSP built without CUDA")
SOS = npdsp.filter.butter(4, 0.2)
GEN = torch.Generator().manual_seed(1234)


def randn(*shape, dtype=torch.float32):
    return torch.randn(*shape, generator=GEN, dtype=torch.float64).to(dtype)


def crandn(*shape, dtype=torch.complex64):
    return torch.complex(randn(*shape, dtype=torch.float64), randn(*shape, dtype=torch.float64)).to(dtype)


def same(t: torch.Tensor, a: np.ndarray) -> bool:
    return t.dtype == torch.from_numpy(np.empty(0, a.dtype)).dtype and np.array_equal(t.numpy(), a)


# ------------------------------------------------------------------ bridge and zero copy


class TestBridge:
    def test_to_numpy_and_from_numpy_share_memory(self):
        t = randn(4, 100)
        a = to_numpy(t)
        assert a.ctypes.data == t.data_ptr() and np.shares_memory(a, t.numpy())
        back = from_numpy(a)
        assert back.data_ptr() == t.data_ptr()
        nc = randn(8, 50).t()[:, ::2]                       # strided view
        assert to_numpy(nc).ctypes.data == nc.data_ptr() and to_numpy(nc).strides == tuple(
            s * nc.element_size() for s in nc.stride())

    def test_lifetimes(self):
        t = randn(1000)
        a = to_numpy(t)
        expected = a.copy()
        del t
        gc.collect()
        np.testing.assert_array_equal(a, expected)          # the view keeps the storage alive
        arr = np.arange(10.0)
        r = from_numpy(arr)
        ref = weakref.ref(arr)
        del arr
        gc.collect()
        assert ref() is not None                            # the tensor keeps the NumPy owner alive
        assert r.sum().item() == 45.0

    def test_inputs_are_not_copied_and_outputs_come_from_pytorch(self):
        x = randn(64, 48000)                                 # 12.3 MB float32, contiguous
        dsp.sosfilt(SOS, x[:2, :100])                        # first call: one-time operator setup
        dsp.sosfilt(SOS, x[:2, :100].t().contiguous().t(), dim=0)
        nbytes = x.numel() * x.element_size()
        tracemalloc.start()                                  # traces NumPy buffers, not PyTorch's allocator
        y = dsp.sosfilt(SOS, x)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 0.01 * nbytes                          # no input copy, no NumPy output
        assert y.untyped_storage().nbytes() == nbytes        # the output is a PyTorch allocation
        x0 = randn(48000, 64)                                # signal axis strided: exactly one input copy
        tracemalloc.start()
        dsp.sosfilt(SOS, x0, dim=0)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert 0.99 * nbytes < peak < 1.05 * nbytes

    def test_overlapping_read_only_windows_are_read_in_place(self):
        x = randn(10000)
        win = x.unfold(0, 256, 64)                           # overlapping rows, no copy
        assert win.data_ptr() == x.data_ptr()
        y = dsp.sosfilt(SOS, win)
        np.testing.assert_array_equal(y.numpy(), npdsp.filter.sosfilt(SOS, np.ascontiguousarray(win.numpy())))

    def test_dtype_rules(self):
        assert dsp.sosfilt(SOS, randn(2, 64, dtype=torch.float16)).dtype == torch.float32
        assert dsp.sosfilt(SOS, randn(2, 64, dtype=torch.float64)).dtype == torch.float64
        assert dsp.sosfilt(SOS, torch.ones(2, 64, dtype=torch.int16)).dtype == torch.float64
        with pytest.raises(TypeError, match="bfloat16"):
            dsp.sosfilt(SOS, randn(2, 64, dtype=torch.bfloat16))
        z = crandn(3, 64)
        np.testing.assert_array_equal(dsp.fft(z.conj()).numpy(), npdsp.fft(np.conj(z.numpy())))   # lazy conj bit
        with pytest.raises(TypeError):
            dsp.sosfilt(SOS, z)


# ------------------------------------------------------------------ CPU operators == NumPy API


X3 = randn(3, 4, 2000)

CPU_CASES = {
    "sosfilt": (lambda x, **k: dsp.sosfilt(SOS, x, **k), lambda a, **k: npdsp.filter.sosfilt(SOS, a, **k)),
    "lfilter": (lambda x, **k: dsp.lfilter([0.2, 0.3], [1.0, -0.5], x, **k),
                lambda a, **k: npdsp.filter.lfilter([0.2, 0.3], [1.0, -0.5], a, **k)),
    "fir": (lambda x, **k: dsp.fir_filter(np.hanning(31), x, **k), lambda a, **k: npdsp.filter.fir_filter(np.hanning(31), a, **k)),
    "lowpass": (lambda x, **k: dsp.lowpass(x, 3000, 16000, **k), lambda a, **k: npdsp.filter.lowpass(a, 3000, 16000, **k)),
    "convolve": (lambda x, **k: dsp.convolve(x, np.hanning(65), **k), lambda a, **k: npdsp.convolve(a, np.hanning(65), **k)),
    "correlate_same": (lambda x, **k: dsp.correlate(x, np.hanning(65), mode="same", **k),
                       lambda a, **k: npdsp.correlate(a, np.hanning(65), mode="same", **k)),
    "resample": (lambda x, **k: dsp.resample_poly(x, 3, 2, **k), lambda a, **k: npdsp.audio.resample_poly(a, 3, 2, **k)),
    "welch": (lambda x, **k: dsp.welch(x, 16000, nperseg=256, **k)[1],
              lambda a, **k: npdsp.spectral.welch(a, 16000, nperseg=256, **k)[1]),
    "fft": (lambda x, **k: dsp.fft(x, **k), lambda a, **k: npdsp.fft(a, **k)),
    "rfft": (lambda x, **k: dsp.rfft(x, **k), lambda a, **k: npdsp.rfft(a, **k)),
    "normalize_rms": (lambda x, **k: dsp.normalize_rms(x, **k), lambda a, **k: npdsp.audio.normalize_rms(a, **k)),
}


def _np_kwargs(k):
    return {("axis" if key == "dim" else key): v for key, v in k.items()}


@pytest.mark.parametrize("name", sorted(CPU_CASES))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dim", [-1, 0, 1])
def test_cpu_operator_equals_numpy_api(name, dtype, dim):
    f, g = CPU_CASES[name]
    x = X3.to(dtype)
    if name == "welch" and x.shape[dim] < 256:          # shorter than one segment: both APIs refuse
        with pytest.raises(ValueError):
            g(x.numpy(), **_np_kwargs({"dim": dim}))
        with pytest.raises(ValueError):
            f(x, dim=dim)
        return
    y = f(x, dim=dim)
    np.testing.assert_array_equal(y.numpy(), np.asarray(g(x.numpy(), **_np_kwargs({"dim": dim}))))


@pytest.mark.parametrize("name", ["stft", "spectrogram", "mel", "mfcc", "lfcc"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_frame_operators_equal_numpy_api(name, dtype):
    x = X3.to(dtype)
    f = {
        "stft": (lambda t: dsp.stft(t, nperseg=256, hop=64), lambda a: npdsp.stft(a, nperseg=256, hop=64)),
        "spectrogram": (lambda t: dsp.spectrogram(t, n_fft=256, hop_length=128),
                        lambda a: npdsp.audio.spectrogram(a, n_fft=256, hop_length=128)),
        "mel": (lambda t: dsp.mel_spectrogram(t, 16000, n_fft=256, hop_length=128, n_mels=40),
                lambda a: npdsp.audio.mel_spectrogram(a, 16000, n_fft=256, hop_length=128, n_mels=40)),
        "mfcc": (lambda t: dsp.mfcc(t, 16000, n_mfcc=13, n_fft=256, hop_length=128, n_mels=40),
                 lambda a: npdsp.audio.mfcc(a, 16000, n_mfcc=13, n_fft=256, hop_length=128, n_mels=40)),
        "lfcc": (lambda t: dsp.lfcc(t, 16000, n_lfcc=13, n_fft=256, hop_length=128, n_filters=40),
                 lambda a: npdsp.audio.lfcc(a, 16000, n_lfcc=13, n_fft=256, hop_length=128, n_filters=40)),
    }[name]
    y = f[0](x)
    assert y.dtype == (torch.complex64 if name == "stft" and dtype == torch.float32 else
                       torch.complex128 if name == "stft" else dtype)
    np.testing.assert_array_equal(y.numpy(), f[1](x.numpy()))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_fft_four_dtypes_and_round_trip(dtype):
    x = crandn(5, 6, 96, dtype=dtype) if dtype.is_complex else randn(5, 6, 96, dtype=dtype)
    y = dsp.fft(x, dim=1)
    np.testing.assert_array_equal(y.numpy(), npdsp.fft(x.numpy(), axis=1))
    back = dsp.ifft(y, dim=1)
    tol = 1e-5 if dtype in (torch.float32, torch.complex64) else 1e-13
    np.testing.assert_allclose(back.numpy(), x.numpy().astype(back.numpy().dtype), atol=tol * 10, rtol=0)
    if not dtype.is_complex:
        r = dsp.rfft(x, dim=-1)
        np.testing.assert_allclose(dsp.irfft(r, n=96).numpy(), x.numpy(), atol=tol * 10, rtol=0)


def test_istft_and_cross_spectra():
    x = randn(2, 3, 4000, dtype=torch.float64)
    s = dsp.stft(x, nperseg=256, hop=64)
    np.testing.assert_array_equal(dsp.istft(s, hop=64).numpy(), npdsp.istft(s.numpy(), hop=64))
    y = randn(2, 3, 4000)
    _, p = dsp.csd(x.float(), y, 16000, nperseg=256)
    _, cxy = dsp.coherence(x.float(), y, 16000, nperseg=256)
    np.testing.assert_array_equal(p.numpy(), npdsp.spectral.csd(x.float().numpy(), y.numpy(), 16000, nperseg=256)[1])
    np.testing.assert_array_equal(cxy.numpy(), npdsp.spectral.coherence(x.float().numpy(), y.numpy(), 16000, nperseg=256)[1])
    f, pg = dsp.periodogram(x, 16000)
    np.testing.assert_array_equal(pg.numpy(), npdsp.spectral.periodogram(x.numpy(), 16000)[1])
    assert f.dtype == torch.float64


def test_empty_large_and_invalid():
    assert dsp.sosfilt(SOS, torch.zeros(0, 50)).shape == (0, 50)
    with pytest.raises(ValueError):
        dsp.sosfilt(SOS, torch.zeros(3, 0))
    with pytest.raises(ValueError):
        dsp.convolve(randn(3, 10), randn(2, 3))
    with pytest.raises(ValueError):
        dsp.stft(randn(2, 10), nperseg=64)
    with pytest.raises(ValueError):
        dsp.fft(randn(4, 8), dim=3)
    big = randn(256, 48000)
    y = dsp.lowpass(big, 3000, 16000, workers=-1)
    np.testing.assert_array_equal(y[200].numpy(), npdsp.filter.lowpass(big[200].numpy(), 3000, 16000))


def test_concurrent_calls_from_threads():
    x = randn(16, 8000)
    expected = dsp.mfcc(x, 16000, n_mfcc=20, n_fft=512, hop_length=256)
    results, errors = [], []

    def work(w):
        try:
            results.append(dsp.mfcc(x, 16000, n_mfcc=20, n_fft=512, hop_length=256, workers=w))
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work, args=(w,)) for w in (1, 2, 1, 3, 4, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(results) == 6
    for r in results:
        assert torch.equal(r, expected)


# ------------------------------------------------------------------ gradients


class TestGradients:
    def test_requires_grad_is_an_error_not_a_silent_detach(self):
        x = randn(4, 1000).requires_grad_()
        with pytest.raises(RuntimeError, match="not differentiable"):
            dsp.sosfilt(SOS, x)
        with pytest.raises(RuntimeError, match="not differentiable"):
            dsp.mel_spectrogram(x, 16000, n_fft=256, hop_length=128, n_mels=20)
        with torch.no_grad():
            dsp.sosfilt(SOS, x)
        with torch.inference_mode():
            dsp.mel_spectrogram(x, 16000, n_fft=256, hop_length=128, n_mels=20)
        dsp.sosfilt(SOS, x.detach())

    def test_direct_operator_call_keeps_the_graph_and_backward_raises(self):
        x = randn(2, 64).requires_grad_()
        y = torch.ops.mddsp.sosfilt(torch.from_numpy(SOS), x, -1, 1)   # sosfilt has no backward (Phase 9 scope)
        assert y.requires_grad and y.grad_fn is not None
        with pytest.raises(RuntimeError, match="no backward pass"):
            y.abs().sum().backward()


# ------------------------------------------------------------------ DLPack


class TestDLPack:
    def test_torch_to_numpy_and_back_through_dlpack(self):
        t = randn(6, 40)[:, 5:]                              # non-zero offset, strided rows
        a = np.from_dlpack(t)
        assert a.ctypes.data == t.data_ptr() and a.strides == (40 * 4, 4)
        np.testing.assert_array_equal(a, t.numpy())
        r = npdsp.filter.sosfilt(SOS, t)                     # NumPy API on a DLPack producer: no copy needed
        assert not npdsp.would_copy(t)
        u = torch.from_dlpack(r)
        assert u.data_ptr() == r.ctypes.data

    def test_producer_freed_after_import(self):
        t = randn(5000)
        a = np.from_dlpack(t)
        expected = a.copy()
        del t
        gc.collect()
        _ = torch.zeros(5000)                                # would reuse the memory if it had been freed
        np.testing.assert_array_equal(a, expected)

    def test_capsule_rules(self):
        t = randn(16)
        cap = torch.utils.dlpack.to_dlpack(t)
        with pytest.raises(TypeError, match="capsule"):
            npdsp.filter.sosfilt(SOS, cap)
        torch.utils.dlpack.from_dlpack(cap)                  # consumed once
        with pytest.raises(Exception):
            torch.utils.dlpack.from_dlpack(cap)              # second consumption is refused by the consumer

    def test_requires_grad_producer_is_refused(self):
        with pytest.raises(TypeError, match="DLPack"):          # BufferError before Phase 9.6 (B1)
            npdsp.filter.sosfilt(SOS, randn(2, 64).requires_grad_())

    @cuda_only
    def test_gpu_producer_is_not_copied_to_host_silently(self):
        with pytest.raises(TypeError, match="non-CPU"):
            npdsp.filter.sosfilt(SOS, torch.randn(2, 64, device="cuda"))

    def test_jax_arrays(self):
        jax = pytest.importorskip("jax")
        jnp = jax.numpy
        j = jnp.asarray(np.random.default_rng(0).standard_normal((4, 256)).astype(np.float32))
        a = np.from_dlpack(j)
        assert not a.flags.writeable                         # JAX buffers are immutable: imported read-only
        assert a.ctypes.data == j.unsafe_buffer_pointer()   # zero copy
        y = npdsp.filter.sosfilt(SOS, j)
        np.testing.assert_array_equal(y, npdsp.filter.sosfilt(SOS, np.asarray(j)))
        with pytest.raises(ValueError):
            npdsp.filter.sosfilt(SOS, a, out=a)              # read-only memory is never written
        back = jnp.from_dlpack(y)                            # JAX consumes an mdDSP result
        np.testing.assert_array_equal(np.asarray(back), y)


# ------------------------------------------------------------------ CUDA


@cuda_only
class TestCuda:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
    def test_fft_on_device_is_bit_identical_to_cpu(self, dtype):
        x = (crandn(8, 6, 4096, dtype=dtype) if dtype.is_complex else randn(8, 6, 4096, dtype=dtype)).cuda()
        y = dsp.fft(x)
        assert y.device == x.device
        np.testing.assert_array_equal(y.cpu().numpy(), npdsp.fft(x.cpu().numpy()))
        np.testing.assert_array_equal(dsp.ifft(y).cpu().numpy(), npdsp.ifft(y.cpu().numpy()))

    def test_layouts_and_rfft(self):
        x = randn(2048, 12, dtype=torch.float32).cuda()                  # transform along dim 0 (strided)
        y = dsp.fft(x, dim=0)
        np.testing.assert_array_equal(y.cpu().numpy(), npdsp.fft(x.cpu().numpy(), axis=0))
        r = dsp.rfft(x, dim=0)
        assert r.shape == (1025, 12)
        np.testing.assert_array_equal(r.cpu().numpy(), npdsp.fft(x.cpu().numpy().astype(np.complex64), axis=0)[:1025])
        np.testing.assert_allclose(r.cpu().numpy(), npdsp.rfft(x.cpu().numpy(), axis=0), rtol=0,
                                   atol=4e-6 * float(np.abs(r.cpu().numpy()).max()))

    def test_unsupported_cuda_requests_fail_explicitly(self):
        with pytest.raises(ValueError, match="power-of-two"):
            dsp.rfft(torch.randn(128, 48000, device="cuda"))
        with pytest.raises(NotImplementedError, match="no implementation for cuda"):
            dsp.mel_spectrogram(torch.randn(2, 16000, device="cuda"), 16000)
        with pytest.raises(NotImplementedError):
            dsp.sosfilt(SOS, torch.randn(2, 100, device="cuda"))
        # float16 on CUDA follows the CPU rule since Phase 9.6 (B8): computed in
        # complex64 instead of raising TypeError (test_phase96_api.py).
        h = torch.randn(4, 64, device="cuda", dtype=torch.float16)
        assert dsp.fft(h).dtype == dsp.fft(h.cpu()).dtype == torch.complex64

    def test_runs_asynchronously_on_the_current_stream(self):
        x = crandn(32, 1 << 20).cuda()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        # The call must not synchronise the host with the GPU. A long GPU spin
        # queued first keeps the stream busy regardless of how fast the FFT
        # is (the plain query was timing-dependent; Phase 9.5 test audit).
        with torch.cuda.stream(s):
            torch.cuda._sleep(200_000_000)                      # ~0.1 s of GPU cycles
            y = dsp.fft(x)
            still_running = not s.query()                       # no host synchronisation inside the call
            z = y * 2                                           # ordered after the FFT on the same stream
        s.synchronize()
        assert still_running
        np.testing.assert_array_equal((z / 2).cpu().numpy(), npdsp.fft(x.cpu().numpy()))

    def test_two_streams_concurrently(self):
        a, b = crandn(16, 8192).cuda(), crandn(16, 8192).cuda()
        torch.cuda.synchronize()
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(s1):
            ya = dsp.fft(a)
        with torch.cuda.stream(s2):
            yb = dsp.fft(b)
        torch.cuda.synchronize()
        np.testing.assert_array_equal(ya.cpu().numpy(), npdsp.fft(a.cpu().numpy()))
        np.testing.assert_array_equal(yb.cpu().numpy(), npdsp.fft(b.cpu().numpy()))

    def test_input_freed_before_kernels_finish(self):
        x = crandn(64, 1 << 16).cuda()
        expected = npdsp.fft(x.cpu().numpy())
        torch.cuda.synchronize()
        y = dsp.fft(x)
        del x                                                    # memory returns to PyTorch's cache...
        junk = torch.full((64, 1 << 16), 7.0, dtype=torch.complex64, device="cuda")   # ...and is reused,
        torch.cuda.synchronize()                                 # but ordered after the FFT on the stream
        np.testing.assert_array_equal(y.cpu().numpy(), expected)
        del junk

    def test_concurrent_host_threads(self):
        xs = [crandn(8, 4096).cuda() for _ in range(6)]
        expected = [npdsp.fft(x.cpu().numpy()) for x in xs]
        out = [None] * 6

        def work(i):
            out[i] = dsp.fft(xs[i])

        threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        torch.cuda.synchronize()
        for o, e in zip(out, expected):
            np.testing.assert_array_equal(o.cpu().numpy(), e)

    def test_empty_and_device_mismatch(self):
        assert dsp.fft(torch.zeros(0, 64, dtype=torch.complex64, device="cuda")).shape == (0, 64)
        from mddsp import _mddsp as E
        plan = E.CudaFftPlanC64(64, 0)
        assert plan.device == 0
        with pytest.raises(ValueError):
            E.CudaFftPlanC64(64, torch.cuda.device_count())          # no such device

    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
    def test_second_device(self):  # pragma: no cover - single-GPU development machine
        x = crandn(4, 1024).to("cuda:1")
        y = dsp.fft(x)
        assert y.device == x.device
        np.testing.assert_array_equal(y.cpu().numpy(), npdsp.fft(x.cpu().numpy()))


# ------------------------------------------------------------------ torch.library registration, compile


class TestRegistration:
    @pytest.mark.parametrize("call", [
        lambda: (torch.ops.mddsp.fft.default, (randn(4, 64), -1, "backward", False, 1)),
        lambda: (torch.ops.mddsp.sosfilt.default, (torch.from_numpy(SOS), randn(3, 200), -1, 1)),
        lambda: (torch.ops.mddsp.convolve.default, (randn(3, 200), randn(17), "same", "auto", False, -1, 1)),
        lambda: (torch.ops.mddsp.audio_features.default,
                 (randn(2, 4000), 2, 16000.0, 256, 128, 40, 13, 0.0, 8000.0, False, True, True, 2.0, 80.0, -1, 1)),
        lambda: (torch.ops.mddsp.stft.default, (randn(2, 4000), torch.hann_window(256), 64, -1, 1)),
        # The remaining 11 operators (5 of 16 were covered; Phase 9.1 audit T16).
        lambda: (torch.ops.mddsp.rfft.default, (randn(4, 64), -1, "backward", 1)),
        lambda: (torch.ops.mddsp.irfft.default, (crandn(4, 33), 64, -1, "ortho", 1)),
        lambda: (torch.ops.mddsp.fir_filter.default, (randn(17), randn(3, 200), -1, 1)),
        lambda: (torch.ops.mddsp.fir_tap_grad.default, (randn(3, 200), randn(3, 200), 17, 1)),
        lambda: (torch.ops.mddsp.lfilter.default, (torch.tensor([0.2, 0.3], dtype=torch.float64),
                                                    torch.tensor([1.0, -0.5], dtype=torch.float64), randn(3, 200), -1, 1)),
        lambda: (torch.ops.mddsp.istft.default, (crandn(2, 30, 129), torch.hann_window(256), 64, 1)),
        lambda: (torch.ops.mddsp.welch.default, (randn(2, 4000), torch.hann_window(256), 1000.0, 128, "constant",
                                                  "density", -1, 1)),
        lambda: (torch.ops.mddsp.cross_spectrum.default, (randn(2, 4000), randn(2, 4000), torch.hann_window(256),
                                                           1000.0, 128, "constant", "density", True, -1, 1)),
        lambda: (torch.ops.mddsp.normalize.default, (randn(3, 500), True, -20.0, -1, 1)),
        lambda: (torch.ops.mddsp.power_to_db.default, (randn(3, 500).abs(), 1.0, 1e-10, 80.0)),
        lambda: (torch.ops.mddsp.resample_poly.default, (randn(2, 900), 3, 2, 5.0, -1, 1)),
    ])
    def test_opcheck(self, call):
        op, args = call()
        torch.library.opcheck(op, args, test_utils=("test_schema", "test_faketensor", "test_autograd_registration"))

    def test_torch_compile_fullgraph_aot_eager(self):
        sos = torch.from_numpy(SOS)

        def pipeline(x):
            y = dsp.sosfilt(sos, x)
            m = dsp.mfcc(y, 16000, n_mfcc=13, n_fft=256, hop_length=128, n_mels=40)
            return m.mean(dim=-2), dsp.fft(x).abs()

        x = randn(4, 4000)
        compiled = torch.compile(pipeline, backend="aot_eager", fullgraph=True)
        a, b = compiled(x)
        ea, eb = pipeline(x)
        assert torch.equal(a, ea) and torch.equal(b, eb)


def test_eager_fast_path_equals_dispatcher_and_is_skipped_when_tracing():
    from mddsp.torch import _ops
    x = randn(3, 500)
    sos = torch.from_numpy(SOS)
    assert _ops._plain_eager((sos, x, -1, 1))
    assert torch.equal(dsp.sosfilt(sos, x), torch.ops.mddsp.sosfilt(sos, x, -1, 1))
    assert not _ops._plain_eager((sos, x.requires_grad_(), -1, 1))
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():                                   # fake tensors must reach the fake kernel
        fx = torch.empty(3, 500)
        fs = torch.empty(2, 6, dtype=torch.float64)
        assert not _ops._plain_eager((fs, fx, -1, 1))
        y = dsp.sosfilt(fs, fx)
        assert y.shape == (3, 500) and y.dtype == torch.float32
