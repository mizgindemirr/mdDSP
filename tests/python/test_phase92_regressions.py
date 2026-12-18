"""Regression tests for Phase 9.2 (docs/audit/phase9-numerical-validation.md):
numerical defects found by the independent validation, and the Low and
Medium items of the Phase 9.1 audit (docs/audit/phase9-architecture-audit.md)
fixed in this phase. Each test fails on the code before its fix."""

import warnings

import numpy as np
import pytest
import scipy.signal as ss

import mddsp as dsp
from mddsp import _mddsp as _ext


def _torch():
    return pytest.importorskip("torch")


def _cuda_torch():
    torch = _torch()
    if not (torch.cuda.is_available() and "cuda" in dsp.backends.available()):
        pytest.skip("no CUDA device or mdDSP built without CUDA")
    return torch


# ====================================================================== filters

@pytest.mark.parametrize("order, wn, n", [(4, 1e-4, 200_000), (2, 1e-5, 2_000_000)])
def test_float32_narrow_band_iir_keeps_unit_dc_gain(order, wn, n):
    # Rounding the sections and the state to float32 moved the poles by about
    # u32 / (2 sin theta), as much as 1 - r: the step response settled at
    # 0.50 (order 4) and 0.008 (order 2) instead of 1. A Butterworth low-pass
    # has H(1) = 1 exactly; the float64 recursion reaches it to ~1e-9 here.
    sos = dsp.filter.butter(order, wn)
    x = np.ones(n, np.float32)
    y = dsp.filter.sosfilt(sos, x)
    assert y.dtype == np.float32
    assert abs(float(y[-1]) - 1.0) < 1e-6
    np.testing.assert_allclose(y, ss.sosfilt(sos, x.astype(np.float64)).astype(np.float32), rtol=0, atol=2e-7)


def test_float32_lfilter_and_streaming_compute_in_double():
    b, a = ss.butter(2, 1e-3)
    x = np.ones(100_000, np.float32)
    assert abs(float(dsp.filter.lfilter(b, a, x)[-1]) - 1.0) < 1e-6           # was 0.994
    sos = dsp.filter.butter(4, 1e-4)
    f = dsp.filter.SosFilter(sos, dtype=np.float32)
    y = np.concatenate([f.process(x[:777]), f.process(x[777:])])
    np.testing.assert_array_equal(y, dsp.filter.sosfilt(sos, x))
    bank = dsp.filter.SosFilter(sos, dtype=np.float32, channels=2)
    yy = bank.process(np.stack([x, 2 * x]))
    assert yy.dtype == np.float32 and abs(float(yy[1, -1]) - 2.0) < 2e-6


def test_tiny_leading_denominator_coefficient_is_rejected():
    # 1 / 1e-310 overflowed after the finiteness check: [inf nan nan nan] (L28).
    with pytest.raises(ValueError, match="finite"):
        dsp.filter.lfilter([1.0], [1e-310, 0.5], np.ones(4))
    with pytest.raises(ValueError, match="finite"):
        dsp.filter.sosfilt(np.array([[1.0, 0, 0, 1e-310, 0.5, 0]]), np.ones(4))


@pytest.mark.parametrize("sos", [np.ones((3, 4)), np.ones((6, 2)), np.ones(6)])
def test_sos_must_have_shape_n_by_6(sos):
    # Only the size was checked: (3, 4) and transposed arrays were read as sections (L29).
    with pytest.raises(ValueError, match="n_sections, 6"):
        dsp.filter.sosfilt(sos, np.ones(8))


def test_filter_order_must_be_an_integer():
    with pytest.raises(TypeError):        # 4.7 was truncated to 4 (L30)
        dsp.filter.butter(4.7, 0.2)


@pytest.mark.parametrize("fs", [np.inf, np.nan])
def test_sample_rate_must_be_finite(fs):
    # fs = inf gave NaN taps, poles and frequencies (L27).
    with pytest.raises(ValueError):
        dsp.filter.firwin(11, 0.2, fs=fs)
    with pytest.raises(ValueError):
        dsp.filter.butter(4, 0.2, fs=fs)
    with pytest.raises(ValueError):
        dsp.spectral.welch(np.ones(512), fs=fs)
    with pytest.raises(ValueError):
        dsp.audio.mel_spectrogram(np.ones(4096), sample_rate=fs)


@pytest.mark.parametrize("p", [[1.0, 1e155, 1.0], [1e-160, 1.0, 1.0], [1.0, np.nan, 1.0], [1.0, np.inf]])
def test_roots_never_returns_nan_silently(p):
    # Horner overflowed for coefficient ranges beyond sqrt(DBL_MAX), and
    # non-finite coefficients went in; both returned NaN roots silently.
    with pytest.raises((ValueError, RuntimeError)):
        dsp.filter.roots(p)


def test_fir_filter_auto_uses_the_fft_for_long_filters_within_its_bound():
    # Python FIR filtering was always direct form (M21). The FFT result must
    # satisfy the normwise bound of docs/mathematics/convolution.md §3.
    rng = np.random.default_rng(1)
    h, x = rng.standard_normal(4097), rng.standard_normal(100_000)
    assert dsp.choose_convolution_method(x.size, h.size) == "fft"
    auto = dsp.filter.fir_filter(h, x)
    direct = dsp.filter.fir_filter(h, x, method="direct")
    u, lg = np.finfo(float).eps / 2, np.log2(2 ** int(np.ceil(np.log2(x.size + h.size - 1))))
    a1, a2, b1, b2 = np.abs(x).sum(), np.linalg.norm(x), np.abs(h).sum(), np.linalg.norm(h)
    bound = np.sqrt(2) * (3 * u * lg * (a2 * b1 + a1 * b2) + 4 * u * a1 * b2)
    assert np.linalg.norm(auto - direct) <= bound
    with pytest.raises(ValueError):
        dsp.filter.fir_filter(h, x, method="overlap")


def test_convolution_componentwise_bound_holds_for_direct_and_fft_bound_for_auto():
    # M18: the componentwise bound 2 gamma_K (|a| * |b|) holds for "direct"
    # only; "auto" picks the FFT for these lengths and satisfies the normwise
    # bound instead.
    rng = np.random.default_rng(2)
    a = 1e-6 * rng.standard_normal(1000)
    a[500] = 1e6
    b = 1e-6 * rng.standard_normal(1000)
    exact = np.convolve(a.astype(np.longdouble), b.astype(np.longdouble)).astype(np.float64)
    u = np.finfo(float).eps / 2
    g = 2 * 1000 * u / (1 - 1000 * u)
    comp = g * np.convolve(np.abs(a), np.abs(b))
    assert np.all(np.abs(dsp.convolve(a, b, method="direct") - exact) <= comp + 1e-300)
    auto = dsp.convolve(a, b)
    lg = np.log2(2048)
    a1, a2, b1, b2 = np.abs(a).sum(), np.linalg.norm(a), np.abs(b).sum(), np.linalg.norm(b)
    assert np.linalg.norm(auto - exact) <= np.sqrt(2) * (3 * u * lg * (a2 * b1 + a1 * b2) + 4 * u * a1 * b2)


def test_valid_mode_with_the_longer_kernel_follows_scipy():
    a, b = np.arange(1.0, 4.0), np.arange(1.0, 8.0)
    np.testing.assert_allclose(dsp.convolve(a, b, mode="valid"), ss.convolve(a, b, mode="valid"), rtol=1e-15)


# ====================================================================== spectral

@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_coherence_propagates_non_finite_input(bad):
    # A NaN or Inf gave coherence 0 in every bin, silently (welch, csd and
    # SciPy give NaN).
    x = np.random.default_rng(3).standard_normal(1024)
    y = x + 0.1
    x[100] = float(bad)
    _, c = dsp.spectral.coherence(x, y, nperseg=64)
    assert np.all(np.isnan(c))


def test_coherence_of_a_bin_without_power_is_nan():
    # 0/0 returned 0, which reads as "uncorrelated"; SciPy returns NaN.
    x = np.zeros(1024)
    _, c = dsp.spectral.coherence(x, np.random.default_rng(4).standard_normal(1024), nperseg=64)
    assert np.all(np.isnan(c))


def test_window_array_and_nperseg_must_agree():
    # A window array silently overrode nperseg (L30); SciPy raises.
    with pytest.raises(ValueError):
        dsp.spectral.welch(np.ones(1024), window=np.hanning(64), nperseg=128)
    with pytest.raises(ValueError):
        dsp.stft(np.ones(1024), window=np.hanning(64), nperseg=128)
    f, p = dsp.spectral.welch(np.ones(1024), window=np.hanning(64))     # nperseg from the window
    assert p.shape == (33,)


@pytest.mark.parametrize("noverlap", [-1, 64, 100])
def test_noverlap_must_be_in_range(noverlap):
    with pytest.raises(ValueError, match="noverlap"):
        dsp.spectral.welch(np.ones(1024), nperseg=64, noverlap=noverlap)


def test_istft_of_zero_frames_is_empty():
    # A reshape error (L5).
    assert dsp.istft(np.zeros((0, 5), complex)).shape == (0,)


def test_stft_rejects_a_non_finite_window():
    # A NaN window value was skipped by max_element: istft zeroed the samples
    # it covers and satisfies_nola reported True.
    w = np.hanning(16)
    w[5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        dsp.stft(np.ones(64), window=w, hop=4)
    assert not _ext.satisfies_nola_f64(w, 4)


# ====================================================================== transforms

def test_goertzel_float32_near_dc_is_accurate():
    # 2 cos w rounded to exactly 2 in float for w < 2^-12, so the recursion
    # ran at w = 0: relative error 6 for N = 1e5, f/fs = 1e-5. The recursion
    # now runs in double; the error is then the float32 rounding of the input,
    # far below 1e-6 relative here.
    n, f = 100_000, 1e-5
    x = np.cos(2 * np.pi * f * np.arange(n)).astype(np.float32)
    ref = np.sum(x.astype(np.float64) * np.exp(-2j * np.pi * f * np.arange(n)))
    assert abs(dsp.transforms.goertzel(x, f, 1.0) - ref) / abs(ref) < 1e-6
    with pytest.raises(ValueError):
        dsp.transforms.goertzel(x, np.nan, 1.0)


def test_fft_plan_reports_the_traversal_it_uses():
    # "recursive" was reported for sizes that ignore it (L9). (The SIMD level
    # of a plan, L10, is not exposed in Python; gtest FftPlan.ReportsWhatItRuns.)
    assert dsp.transforms.FftPlan(12, traversal="recursive").traversal == "iterative"
    assert dsp.transforms.FftPlan(16, traversal="recursive").traversal == "recursive"


def test_cost_model_rejects_tables_it_cannot_use():
    m = dsp.tuning.calibrate(pool_sizes=(), include_cuda=False, max_log2_points=6)
    text = m.serialize()
    head, rest = text.split("\n", 1)
    bad = head + "\ntable 1 0 0 0 1 1\n6 \n0 \n1000 \n"      # cpu_threads with 0 threads (L1)
    with pytest.raises(ValueError):
        dsp.tuning.load_fft_cost_model(bad)
    with pytest.raises(ValueError):
        dsp.tuning.load_fft_cost_model(head + "\ntable 0 1 0 0 2 1\n8 6 \n0 \n1000 2000 \n")  # decreasing axis


# ====================================================================== audio

def test_power_to_db_uses_the_magnitude_of_ref_and_rejects_nan():
    # max(amin, ref) turned ref = -2 into +100 dB instead of +3 dB (L16).
    np.testing.assert_allclose(dsp.audio.power_to_db(np.array([4.0]), ref=-2.0, top_db=None), [10 * np.log10(2)])
    with pytest.raises(ValueError):
        dsp.audio.power_to_db(np.array([4.0]), ref=np.nan)


def test_linear_filterbank_validates_norm_and_warns_about_empty_filters():
    with pytest.raises(ValueError):            # L18
        dsp.audio.linear_filterbank(16000, n_fft=512, n_filters=10, norm="bogus")
    with pytest.warns(UserWarning, match="empty"):
        dsp.audio.linear_filterbank(16000, n_fft=16, n_filters=40)


@pytest.mark.parametrize("n_fft, fs", [(0, 16000), (512, -1.0), (510, 16000)])
def test_spectral_centroid_and_rolloff_validate_their_arguments(n_fft, fs):
    s = np.ones((3, 257))                       # L19: n_fft = 0 gave NaN
    with pytest.raises(ValueError):
        dsp.audio.spectral_centroid(s, fs, n_fft)
    with pytest.raises(ValueError):
        dsp.audio.spectral_rolloff(s, fs, n_fft)


def test_yin_does_not_report_f0_outside_the_search_range():
    # The parabolic vertex beyond tau_min gave 1048.9 Hz for fmax = 1000 (L20).
    fs, f0 = 16000, 1046.0
    x = np.sin(2 * np.pi * f0 * np.arange(16000) / fs)
    est, _ = dsp.audio.pitch_yin(x, fs, fmin=60.0, fmax=1000.0)
    assert not np.any(est > 1000.0)


# ====================================================================== adaptive

def test_lms_and_nlms_need_finite_parameters():
    with pytest.raises(ValueError):            # L23
        dsp.adaptive.LmsFilter(4, np.inf)
    with pytest.raises(ValueError):
        dsp.adaptive.NlmsFilter(4, 0.5, np.inf)


@pytest.mark.parametrize("fn", [lambda x: dsp.adaptive.lpc(x, 4), lambda x: dsp.adaptive.wiener_fir(x, x, 4)])
def test_non_finite_input_is_named_as_such(fn):
    x = np.random.default_rng(5).standard_normal(256)
    x[10] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):       # L21: "r[0] must be positive"
        fn(x)


def test_kalman_validates_covariances_and_measurements_and_resets():
    kf = dsp.adaptive.KalmanFilter(1, 1)
    kf.H = [[1.0]]
    kf.R = [[-0.5]]                              # L22: gave P[0,0] = -1
    with pytest.raises(ValueError, match="R"):
        kf.update([1.0])
    kf.R = [[1.0]]
    with pytest.raises(ValueError):
        kf.update([np.nan])
    kf.Q = [[0.0]]
    kf.x = [3.0]
    kf.reset()
    assert kf.x[0] == 0.0 and kf.P[0, 0] == 1.0


def test_complex_input_to_real_only_functions_raises():
    z = np.ones(64, complex)
    for call in (lambda: dsp.adaptive.lpc(z, 4), lambda: dsp.adaptive.LmsFilter(4, 0.01).process(z, z.real),
                 lambda: dsp.filter.sosfilt(np.array([[1.0, 0, 0, 1, 0, 0]]) + 0j, np.ones(4))):
        with pytest.raises(TypeError):           # L15: truncated with a ComplexWarning
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                call()


def test_big_endian_float32_stays_single_precision():
    x = np.ones(64, ">f4")                       # L15: promoted to float64
    assert dsp.filter.fir_filter([0.5, 0.5], x).dtype == np.float32


# ====================================================================== graph and bindings

def test_graph_output_counter_is_unchanged_by_a_rejected_output():
    g = dsp.graph.Graph(8, dtype=np.float64)    # L4
    x = g.input()
    with pytest.raises(ValueError):
        g.output(999)
    g.output(g.gain(x, 2.0))
    g.compile()
    np.testing.assert_array_equal(g.process(np.ones(8)), 2.0)


def test_private_bindings_reject_strided_coefficients_and_bad_enums():
    x = np.ones((1, 16))
    y = np.empty((1, 16))
    taps = np.arange(8.0)[::-1]                  # L12: read as contiguous, out of bounds
    with pytest.raises(ValueError, match="contiguous"):
        _ext.rows_fir_f64(taps, x, y, 1)
    full = np.empty((1, 16 + 3 - 1))
    with pytest.raises(ValueError, match="invalid"):     # L13
        _ext.rows_convolve_f64(x, np.ones(3), full, 7, False, 1)


# ====================================================================== torch

def test_torch_istft_backward_masks_the_samples_the_forward_zeroes():
    # Forward: D <= 1e-10 max(D) gives 0. Backward used D > 0 and returned
    # gradients up to 9e15 for those samples.
    torch = _torch()
    import mddsp.torch as tdsp
    w = torch.tensor([1e-6, 1.0, 1.0, 1e-6], dtype=torch.float64)
    z = torch.randn(1, 3, 3, dtype=torch.complex128, requires_grad=True)
    out = tdsp.istft(z, hop=2, nperseg=4, window=w)
    assert float(out.detach()[0, 0]) == 0.0
    (g,) = torch.autograd.grad(out[0, 0], z)
    assert torch.count_nonzero(g) == 0
    assert torch.autograd.gradcheck(lambda t: tdsp.istft(t, hop=2, nperseg=4, window=w), (z,), fast_mode=False)


def test_torch_istft_hann_2048_gradient_matches_finite_differences():
    torch = _torch()
    import mddsp.torch as tdsp
    n, hop = 2048, 512
    z = torch.randn(6, n // 2 + 1, dtype=torch.complex128, requires_grad=True)
    loss = tdsp.istft(z, hop=hop, nperseg=n).sum()
    (g,) = torch.autograd.grad(loss, z)
    e = torch.zeros_like(z)
    e[0, 1] = 1e-6
    fd = (tdsp.istft(z.detach() + e, hop=hop, nperseg=n).sum() - tdsp.istft(z.detach() - e, hop=hop, nperseg=n).sum()) / 2e-6
    assert abs(float(g[0, 1].real) - float(fd)) <= 1e-6 * max(1.0, abs(float(fd)))


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_cuda_irfft_and_rfft_gradient_at_n_equal_one(norm):
    # Bin 0 was taken as DC and Nyquist: shape (2, 2) and an rfft gradient of
    # 2 instead of 1 (L31).
    torch = _cuda_torch()
    import mddsp.torch as tdsp
    zc = torch.tensor([[2.0 + 1j], [3.0 - 1j]], dtype=torch.complex128)
    got = tdsp.irfft(zc.cuda(), n=1, norm=norm)
    torch.testing.assert_close(got.cpu(), torch.fft.irfft(zc, n=1, norm=norm))
    x = torch.randn(3, 1, dtype=torch.float64, device="cuda", requires_grad=True)
    (g,) = torch.autograd.grad(tdsp.rfft(x, norm=norm).real.sum(), x)
    (gr,) = torch.autograd.grad(torch.fft.rfft(x, norm=norm).real.sum(), x)
    torch.testing.assert_close(g, gr)


def test_torch_top_db_must_not_be_negative():
    torch = _torch()
    import mddsp.torch as tdsp
    with pytest.raises(ValueError):              # L17: -1 silently disabled the floor
        tdsp.mfcc(torch.randn(4096, dtype=torch.float64), sample_rate=16000, top_db=-1.0)


def test_learnable_fir_symmetric_even_impulse_has_unit_dc_gain():
    torch = _torch()
    import mddsp.torch as tdsp
    taps = tdsp.nn.LearnableFIR(32, symmetric=True).taps().detach()   # L32: two unit taps
    assert float(taps.sum()) == 1.0 and float(taps[15]) == 0.5 and float(taps[16]) == 0.5


def test_learnable_layer_state_records_the_sample_rate():
    torch = _torch()
    import mddsp.torch as tdsp
    a = tdsp.nn.LearnableBandpass(33, 8000, center=1000.0, bandwidth=600.0)
    b = tdsp.nn.LearnableBandpass(33, 16000, center=1000.0, bandwidth=600.0)
    with pytest.raises(ValueError, match="sample_rate"):   # moved 1 kHz to 2 kHz silently
        b.load_state_dict(a.state_dict())
    c = tdsp.nn.LearnableBandpass(33, 8000, center=1500.0, bandwidth=600.0)
    c.load_state_dict(a.state_dict())
    assert abs(float(c.center.detach()) - 1000.0) < 1e-3


def test_torch_window_and_nperseg_must_agree():
    torch = _torch()
    import mddsp.torch as tdsp
    x = torch.randn(1024, dtype=torch.float64)
    w = torch.hann_window(64, dtype=torch.float64)
    with pytest.raises(ValueError):
        tdsp.stft(x, nperseg=128, window=w)
    with pytest.raises(ValueError):
        tdsp.welch(x, window=w, nperseg=128)
    assert tdsp.stft(x, window=w).shape[-1] == 33


def test_filter_bank_forward_does_not_copy_its_input_per_filter():
    # M20: the broadcast input was copied F times (12.3 MB for a 0.77 MB input).
    torch = _torch()
    import tracemalloc
    import mddsp.torch as tdsp
    bank = tdsp.nn.LearnableFilterBank(16, 65, 16000)
    x = torch.randn(4, 48000)
    with torch.no_grad():
        bank(x[:, :256])
        tracemalloc.start()
        y = bank(x)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert peak < 0.5 * x.numel() * 4 * 16       # well below F copies of the input
    ref = torch.stack([tdsp.fir_filter(bank.taps()[f].detach(), x) for f in range(16)], dim=-2)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)


def test_fir_tap_grad_backward_shape_when_x_is_longer():
    torch = _torch()
    from mddsp.torch.filters import _tap_grad_op
    g = torch.randn(2, 10, dtype=torch.float64, requires_grad=True)
    x = torch.randn(2, 14, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: _tap_grad_op(a, b, 3, 1), (g, x))   # L33


# ====================================================================== edge cases (Phase 9.2 edge-case probe)

_BASE = np.random.default_rng(12).standard_normal(64)


@pytest.mark.parametrize("scale", [1e-170, 1e-150, 1e150, 1e160, 1e300])
def test_normalize_rms_is_scale_invariant(scale):
    # The sum of squares overflowed (zeros out for 1e160) or underflowed
    # (1e-170 returned unscaled). The result is the same for every scale.
    ref = dsp.audio.normalize_rms(_BASE, rms_db=-20.0)
    got = dsp.audio.normalize_rms(_BASE * scale, rms_db=-20.0)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0)


@pytest.mark.parametrize("peak, dtype", [(5e-324, np.float64), (2.3e-310, np.float64), (2.3e-40, np.float32)])
def test_normalize_peak_of_subnormal_signals(peak, dtype):
    # The factor peak/m overflowed to inf: 64 of 64 outputs inf.
    x = (_BASE / np.abs(_BASE).max() * peak).astype(dtype)
    y = dsp.audio.normalize_peak(x)
    assert np.all(np.isfinite(y)) and np.max(np.abs(y)) == 1.0


def test_normalize_float32_tiny_rms():
    x = (_BASE * 1e-40).astype(np.float32)          # all 64 outputs were inf
    y = dsp.audio.normalize_rms(x, rms_db=-20.0)
    assert np.all(np.isfinite(y))
    assert abs(np.sqrt(np.mean(y.astype(np.float64) ** 2)) - 0.1) < 1e-3   # subnormal input: few bits


def test_normalize_marks_non_finite_signals_and_rejects_bad_levels():
    x = _BASE.copy()
    x[3] = np.inf                                   # zeros plus one NaN before
    assert np.all(np.isnan(dsp.audio.normalize_rms(x)))
    with pytest.raises(ValueError):
        dsp.audio.normalize_peak(_BASE, peak=-1.0)  # flipped the sign


def test_torch_normalize_at_extreme_scale():
    torch = _torch()
    import mddsp.torch as tdsp
    y = tdsp.normalize_rms(torch.from_numpy(_BASE * 1e300))     # max|y| was 0
    np.testing.assert_allclose(y.numpy(), dsp.audio.normalize_rms(_BASE), rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-100, 1e-80, 1e80, 1e100])
def test_float64_coherence_is_scale_invariant(scale):
    # Pxx * Pyy underflowed or overflowed outside about 1e-77 .. 1e77.
    rng = np.random.default_rng(13)
    x = rng.standard_normal(4096)
    y = x + rng.standard_normal(4096)
    _, ref = dsp.spectral.coherence(x, y, nperseg=128)
    _, got = dsp.spectral.coherence(x * scale, y * scale, nperseg=128)
    np.testing.assert_allclose(got, ref, rtol=1e-12)


def test_spectral_features_propagate_nan_and_are_scale_invariant():
    mag = np.abs(np.random.default_rng(14).standard_normal((4, 257)))
    bad = mag.copy()
    bad[2, 10] = np.nan
    for name, args in [("spectral_centroid", (16000, 512)), ("spectral_rolloff", (16000, 512)),
                       ("spectral_entropy", ()), ("spectral_flatness", ())]:
        f = getattr(dsp.audio, name)
        assert np.isnan(f(bad, *args)[2]), name              # was a finite value
    assert np.isnan(dsp.audio.spectral_flux(bad)[2])
    for scale in (1e-170, 1e160):                            # entropy 0, flatness NaN before
        np.testing.assert_allclose(dsp.audio.spectral_entropy(mag * scale), dsp.audio.spectral_entropy(mag),
                                   rtol=1e-12)
    np.testing.assert_allclose(dsp.audio.spectral_flatness(mag * 1e160), dsp.audio.spectral_flatness(mag), rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-170, 1e155])
def test_yin_is_scale_invariant(scale):
    s = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    ref, _ = dsp.audio.pitch_yin(s, 16000)
    got, _ = dsp.audio.pitch_yin(s * scale, 16000)              # 0 of 7 voiced before
    # s * scale is itself rounded (scale is not a power of two): agreement to
    # a few ulps, not bitwise.
    np.testing.assert_allclose(got, ref, rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_lpc_and_wiener_are_scale_invariant(scale):
    x = np.random.default_rng(15).standard_normal(512)
    d = np.convolve(x, [1.0, 0.5])[:512]
    a0, _, _ = dsp.adaptive.lpc(x, 4)
    a, _, _ = dsp.adaptive.lpc(x * scale, 4)                 # "r[0] must be positive" before
    np.testing.assert_allclose(a, a0, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(dsp.adaptive.wiener_fir(x * scale, d * scale, 2), dsp.adaptive.wiener_fir(x, d, 2),
                               rtol=1e-12)


@pytest.mark.parametrize("call", [
    lambda x: dsp.filter.lfilter(np.ones((2, 2)), [1.0], x),
    lambda x: dsp.filter.lfilter([1.0], [[1.0, -0.5]], x),
    lambda x: dsp.filter.fir_filter(np.ones((2, 3)), x),
])
def test_multidimensional_coefficients_are_rejected(call):
    with pytest.raises(ValueError, match="1-D"):              # flattened silently before
        call(np.ones(16))


@pytest.mark.parametrize("call", [
    lambda: dsp.transforms.FftPlan(64.9), lambda: dsp.windows.hann(8.7), lambda: dsp.stft(np.ones(64), hop=7.9),
    lambda: dsp.filter.firwin(11.9, 0.2), lambda: dsp.audio.resample_poly(np.ones(8), 3.5, 2),
    lambda: dsp.adaptive.LmsFilter(4.5, 0.01), lambda: dsp.generate.white_noise(num_samples=5.7),
])
def test_non_integer_sizes_are_rejected(call):
    with pytest.raises(TypeError, match="integer"):          # truncated silently before
        call()


@pytest.mark.parametrize("call", [
    lambda: dsp.rfftfreq(0), lambda: dsp.rfftfreq(8, d=0.0),
    lambda: dsp.generate.white_noise(num_samples=4, std=-1.0),
    lambda: dsp.audio.pitch_yin(np.ones(4096), 16000, threshold=float("nan")),
    lambda: dsp.audio.voice_activity(np.ones(4096), threshold_db=float("nan")),
    lambda: dsp.stft(np.ones(64), nperseg=0),
    lambda: dsp.istft(np.zeros((3, 1), complex)),
])
def test_invalid_parameters_raise(call):
    with pytest.raises(ValueError):
        call()


def test_identity_resampler_and_empty_mel_conversion():
    x = np.random.default_rng(16).standard_normal(5)
    np.testing.assert_array_equal(dsp.audio.Resampler(1, 1).process(x), x)   # raised before
    assert dsp.audio.hz_to_mel(np.array([])).shape == (0,)                   # np.vectorize error before


def test_torch_irfft_of_float16():
    torch = _torch()
    import mddsp.torch as tdsp
    assert tdsp.irfft(torch.randn(9, dtype=torch.float16)).dtype == torch.float32   # raised before
