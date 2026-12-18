"""Phase 9.6: API-consistency fixes between the NumPy API, mddsp.torch and
the C++ objects (docs/audit/phase9-research-validation.md is the research
part; the API audit items B1-B10 are listed in docs/phase9-final-validation.md).
"""

import numpy as np
import pytest
import scipy.signal as ss

import mddsp as dsp
from mddsp.graph import Graph

try:
    import torch
    import mddsp.torch as tdsp
except ImportError:          # the NumPy-only tests (B2, B4) still run
    torch = tdsp = None
needs_torch = pytest.mark.skipif(torch is None, reason="could not import 'torch'")


# ---- B1: lazily negated / conjugated tensors through the NumPy API

@needs_torch
def test_numpy_api_honours_the_lazy_negative_bit_of_a_tensor():
    z = torch.randn(4, 64, dtype=torch.complex128, generator=torch.Generator().manual_seed(0))
    v = z.conj().imag                     # a view with the negative bit set
    assert v.is_neg()
    expected = -z.imag.numpy()
    np.testing.assert_allclose(dsp.rfft(v), np.fft.rfft(expected), rtol=0, atol=1e-12)
    sos = ss.butter(4, 0.2, output="sos")
    np.testing.assert_array_equal(dsp.filter.sosfilt(sos, v), dsp.filter.sosfilt(sos, expected))


@needs_torch
def test_numpy_api_honours_the_lazy_conjugate_bit_of_a_tensor():
    z = torch.randn(3, 32, dtype=torch.complex128, generator=torch.Generator().manual_seed(1))
    assert z.conj().is_conj()
    np.testing.assert_allclose(dsp.fft(z.conj()), np.fft.fft(np.conj(z.numpy())), rtol=0, atol=1e-12)


@needs_torch
def test_numpy_api_rejects_a_tensor_that_requires_grad_with_type_error():
    with pytest.raises(TypeError, match="DLPack"):
        dsp.rfft(torch.randn(8, requires_grad=True))


# ---- B3/B4: sizes are integers, as in the NumPy API

@needs_torch
@pytest.mark.parametrize("call", [
    lambda: tdsp.irfft(torch.randn(2, 5, dtype=torch.complex128), n=7.9),
    lambda: tdsp.resample_poly(torch.randn(64), 2.7, 1),
    lambda: tdsp.stft(torch.randn(1000), nperseg=256.0),
    lambda: tdsp.istft(torch.randn(1, 5, 129, dtype=torch.complex128), hop=64.5),
    lambda: tdsp.spectrogram(torch.randn(1000), n_fft=256.5),
])
def test_torch_api_rejects_non_integer_sizes(call):
    with pytest.raises(TypeError, match="integer"):
        call()


@needs_torch
def test_torch_irfft_rejects_a_non_positive_length_with_value_error():
    for n in (0, -4):
        with pytest.raises(ValueError, match="positive"):
            tdsp.irfft(torch.randn(2, 5, dtype=torch.complex128), n=n)
        with pytest.raises(ValueError, match="positive"):
            dsp.irfft(np.zeros((2, 5), complex), n=n)


# ---- B5: convolve/correlate "valid" with a kernel longer than the signal

@needs_torch
@pytest.mark.parametrize("name", ["convolve", "correlate"])
def test_torch_valid_mode_with_a_long_kernel_matches_the_numpy_api(name):
    gen = torch.Generator().manual_seed(2)
    a = torch.randn(3, 10, dtype=torch.float64, generator=gen, requires_grad=True)
    b = torch.randn(25, dtype=torch.float64, generator=gen, requires_grad=True)
    y = getattr(tdsp, name)(a, b, mode="valid")
    ref = getattr(dsp, name)(a.detach().numpy(), b.detach().numpy(), mode="valid")
    assert y.shape == (3, 16)
    np.testing.assert_array_equal(y.detach().numpy(), ref)
    assert torch.autograd.gradcheck(lambda p, q: getattr(tdsp, name)(p, q, mode="valid"), (a, b))


# ---- B10: non-tensor input to mddsp.torch

@needs_torch
@pytest.mark.parametrize("bad", [np.zeros(16), [1.0, 2.0, 3.0]])
@pytest.mark.parametrize("fn", ["fft", "rfft", "stft", "welch", "mel_spectrogram", "fir_filter", "convolve"])
def test_torch_api_rejects_non_tensors_with_type_error(fn, bad):
    f = getattr(tdsp, fn)
    args = {"fft": (bad,), "rfft": (bad,), "stft": (bad,), "welch": (bad,),
            "mel_spectrogram": (bad, 16000), "fir_filter": (np.ones(3), bad), "convolve": (bad, np.ones(3))}[fn]
    with pytest.raises(TypeError, match="torch.Tensor"):
        f(*args)


# ---- B8: CUDA dtype rule equals the CPU rule

@pytest.mark.skipif(torch is None or not torch.cuda.is_available() or not dsp._mddsp.cuda_built(), reason="no CUDA")
@pytest.mark.parametrize("dtype_name", ["float16", "int16", "float32", "float64"])
def test_cuda_fft_accepts_the_dtypes_the_cpu_accepts(dtype_name):
    dtype = getattr(torch, dtype_name)
    x = (torch.randn(4, 64) * 4).to(dtype)
    cpu = tdsp.fft(x)
    gpu = tdsp.fft(x.cuda())
    assert gpu.dtype == cpu.dtype
    tol = 1e-4 if cpu.dtype == torch.complex64 else 1e-11
    torch.testing.assert_close(gpu.cpu(), cpu, rtol=tol, atol=tol * 64)


# ---- B2: float32 graph and C++ SosFilter<float> filter in double

def _graph_sos(sos, x, block):
    g = Graph(block, np.float32)
    i = g.input()
    g.output(g.sos(i, sos))
    g.compile()
    return np.concatenate([g.process(x[k:k + block]) for k in range(0, x.size, block)])


@pytest.mark.parametrize("design", [
    lambda: ss.butter(4, 1e-4, output="sos"),
    lambda: ss.butter(8, 0.2, output="sos"),
    lambda: ss.ellip(12, 0.5, 60, 0.3, output="sos"),   # 6 sections: two groups of up to 4
])
def test_float32_graph_sos_equals_sosfilt_bit_for_bit(design):
    sos = design()
    x = np.random.default_rng(3).standard_normal(40_000).astype(np.float32)
    np.testing.assert_array_equal(_graph_sos(sos, x, 1000), dsp.filter.sosfilt(sos, x))


def test_float32_graph_keeps_the_dc_gain_of_a_narrow_band_lowpass():
    # Rounded to float32, butter(4, 1e-4) settled at 0.50 (Phase 9.2/9.6).
    sos = ss.butter(4, 1e-4, output="sos")
    y = _graph_sos(sos, np.ones(300_000, np.float32), 1000)
    assert abs(float(y[-1]) - 1.0) < 1e-4


# ---- Q10 (Phase 9.1 audit): no dispatcher detour under no_grad

@needs_torch
def test_no_grad_calls_with_parameters_take_the_direct_kernel_and_match():
    from mddsp.torch import _ops
    h = torch.randn(31, dtype=torch.float64, requires_grad=True)
    x = torch.randn(2, 500, dtype=torch.float64)
    with torch.no_grad():
        assert _ops._plain_eager((h, x))
        y = tdsp.fir_filter(h, x)
    assert y.grad_fn is None and not y.requires_grad
    with torch.inference_mode():
        y2 = tdsp.fir_filter(h, x)
    assert not _ops._plain_eager((h, x))          # grad enabled: the dispatcher records the node
    y3 = tdsp.fir_filter(h, x)
    assert y3.grad_fn is not None
    np.testing.assert_array_equal(y.numpy(), y3.detach().numpy())
    np.testing.assert_array_equal(y2.numpy(), y3.detach().numpy())
