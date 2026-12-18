"""Phase 7: batch / multichannel processing along an axis (ADR-0018).

Exactness: every batch function runs the 1-D kernel on each signal in C++, so
the batch result must equal the per-signal call *bit for bit*, for every
axis, memory layout and thread count. Comparisons with SciPy reuse the
tolerances that the 1-D tests derive (tests/python/test_phase2_api.py etc.):
a batch only adds a loop, not arithmetic.
"""

from __future__ import annotations

import concurrent.futures as cf
import math

import numpy as np
import pytest

import mddsp as dsp

scipy_signal = pytest.importorskip("scipy.signal")

RNG = np.random.default_rng(1234)
FS = 16000


def signals(shape, dtype=np.float32):
    return RNG.standard_normal(shape).astype(dtype)


def per_signal(f, x, axis=-1):
    """Apply a 1-D function to every signal along `axis`; stack along the leading axes."""
    moved = np.moveaxis(x, axis, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    outs = [f(np.ascontiguousarray(r)) for r in flat]
    return np.stack(outs).reshape(moved.shape[:-1] + outs[0].shape)


SOS = dsp.filter.butter(4, 3000, fs=FS)


# ------------------------------------------------------------------ layout


class TestLayout:
    def test_would_copy_rules(self):
        x = signals((4, 3, 100))
        assert not dsp.would_copy(x)                     # contiguous rows
        assert not dsp.would_copy(x[:, :, :50])          # strided rows, contiguous samples
        assert not dsp.would_copy(x.reshape(12, 100)[::2])   # every other row: uniform row stride
        assert dsp.would_copy(x[::2])                    # (2, 3) rows with strides 2400, 400 bytes: not uniform
        assert dsp.would_copy(x[:, :, ::2])              # samples not contiguous
        assert dsp.would_copy(x, axis=0)                 # axis not last in memory
        assert dsp.would_copy(x[:, ::-1])                # negative row stride
        assert dsp.would_copy(x[:, 1:, :50])             # leading axes cannot be collapsed
        assert dsp.would_copy(x.astype(np.int16))        # dtype conversion
        assert dsp.would_copy(x.astype(np.float16))      # float16 is computed in float32
        assert not dsp.would_copy(x.astype(np.float64))

    def test_no_copy_means_the_kernel_reads_the_callers_memory(self):
        from mddsp import _layout as L
        x = signals((4, 3, 120))[:, :, 10:110]
        rows, lead, n = L.as_rows(x, -1, np.dtype(np.float32))
        assert np.shares_memory(rows, x) and lead == (4, 3) and n == 100

    @pytest.mark.parametrize("view", [
        lambda x: x, lambda x: x[:, :, 5:-5], lambda x: x[::-1], lambda x: x[:, :, ::2],
        lambda x: np.asfortranarray(x), lambda x: x.transpose(1, 0, 2),
    ])
    def test_every_layout_gives_the_per_signal_result(self, view):
        x = view(signals((5, 3, 400)))
        y = dsp.filter.sosfilt(SOS, x)
        np.testing.assert_array_equal(y, per_signal(lambda r: dsp.filter.sosfilt(SOS, r), x))

    @pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
    def test_axis_variants(self, axis):
        x = signals((40, 30, 50))
        y = dsp.filter.sosfilt(SOS, x, axis=axis)
        assert y.shape == x.shape and y.dtype == np.float32
        np.testing.assert_array_equal(np.moveaxis(y, axis, -1),
                                      per_signal(lambda r: dsp.filter.sosfilt(SOS, r), x, axis))

    def test_bad_axis_and_scalar(self):
        with pytest.raises(ValueError):
            dsp.filter.sosfilt(SOS, signals((3, 10)), axis=2)
        with pytest.raises(ValueError):
            dsp.filter.sosfilt(SOS, np.float32(1.0))

    def test_dlpack_producer_without_array_interface(self):
        base = signals((3, 64))

        class Producer:                                   # only the DLPack protocol
            def __dlpack__(self, **kw):
                return base.__dlpack__(**kw)

            def __dlpack_device__(self):
                return base.__dlpack_device__()

        assert not dsp.would_copy(Producer())
        np.testing.assert_array_equal(dsp.filter.sosfilt(SOS, Producer()), dsp.filter.sosfilt(SOS, base))


# ------------------------------------------------------------------ out= and aliasing


class TestOut:
    def test_in_place(self):
        x = signals((6, 500))
        expected = dsp.filter.sosfilt(SOS, x)
        r = dsp.filter.sosfilt(SOS, x, out=x)
        assert r is x
        np.testing.assert_array_equal(x, expected)

    def test_in_place_on_a_non_last_axis_view(self):
        x = signals((500, 6))
        expected = dsp.filter.sosfilt(SOS, x, axis=0)
        # Axis 0 is strided, so `out` cannot be written row-wise: refused, never silently copied.
        with pytest.raises(ValueError, match="cannot be written in place"):
            dsp.filter.sosfilt(SOS, x, axis=0, out=x)
        xt = np.ascontiguousarray(x.T).T                  # axis 0 contiguous in memory
        r = dsp.filter.sosfilt(SOS, xt, axis=0, out=xt)
        assert r is xt
        np.testing.assert_array_equal(xt, expected)

    def test_out_validation(self):
        x = signals((2, 100))
        with pytest.raises(TypeError):
            dsp.filter.sosfilt(SOS, x, out=np.empty((2, 100), np.float64))
        with pytest.raises(ValueError):
            dsp.filter.sosfilt(SOS, x, out=np.empty((2, 99), np.float32))
        ro = np.empty((2, 100), np.float32)
        ro.flags.writeable = False
        with pytest.raises(ValueError):
            dsp.filter.sosfilt(SOS, x, out=ro)

    def test_partial_overlap_is_rejected(self):
        buf = signals((3, 200))
        with pytest.raises(ValueError, match="overlap"):
            dsp.filter.fir_filter([0.5, 0.5], buf[:, :150], out=buf[:, 50:])


# ------------------------------------------------------------------ dtypes


class TestDtypes:
    @pytest.mark.parametrize("dtype,out", [(np.float32, np.float32), (np.float64, np.float64),
                                           (np.int16, np.float64), (np.float16, np.float32)])
    def test_real_promotion(self, dtype, out):
        x = (signals((2, 256), np.float64) * 100).astype(dtype)
        assert dsp.filter.sosfilt(SOS, x).dtype == out
        assert dsp.filter.fir_filter([1, 2, 1], x).dtype == out
        # Convolution operands are symmetric: single precision only if both are.
        assert dsp.convolve(x, np.ones(5, dtype=x.dtype)).dtype == out
        assert dsp.convolve(x, np.ones(5)).dtype == np.float64
        assert dsp.audio.resample_poly(x, 2, 3).dtype == out
        assert dsp.spectral.welch(x, nperseg=64)[1].dtype == out
        assert dsp.audio.mel_spectrogram(x, FS, n_fft=128, hop_length=64, n_mels=16).dtype == out
        assert dsp.audio.normalize_rms(x).dtype == out
        assert dsp.stft(x, nperseg=64).dtype == (np.complex64 if out == np.float32 else np.complex128)

    def test_complex_input_is_rejected_by_real_functions(self):
        with pytest.raises(TypeError):
            dsp.filter.sosfilt(SOS, np.ones((2, 10), np.complex64))

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
    def test_fft_all_four_dtypes_batch_equals_per_signal(self, dtype):
        x = signals((3, 4, 96), np.float64).astype(dtype)
        if np.iscomplexobj(x):
            x = x + 1j * signals((3, 4, 96), np.float64).astype(x.real.dtype)
        y = dsp.fft(x, axis=1)
        assert y.dtype == (np.complex64 if dtype in (np.float32, np.complex64) else np.complex128)
        np.testing.assert_array_equal(np.moveaxis(y, 1, -1), per_signal(dsp.fft, x, axis=1))

    def test_float32_features_stay_float32(self):
        mag = np.abs(signals((20, 65)))
        for f in (dsp.audio.spectral_flux, dsp.audio.spectral_entropy, dsp.audio.spectral_flatness):
            assert f(mag).dtype == np.float32
        assert dsp.audio.spectral_centroid(mag, FS, 128).dtype == np.float32
        assert dsp.audio.power_to_db(mag).dtype == np.float32
        assert dsp.audio.autocorrelation(signals(100)).dtype == np.float32
        r = dsp.audio.Resampler(2, 3, dtype=np.float32)
        assert r.process(signals(300)).dtype == np.float32


# ------------------------------------------------------------------ batch == per-signal for every function


BATCH = signals((3, 4, 2000))

CASES = {
    "sosfilt": lambda x, **k: dsp.filter.sosfilt(SOS, x, **k),
    "lfilter": lambda x, **k: dsp.filter.lfilter([0.2, 0.3], [1.0, -0.5], x, **k),
    "fir_filter": lambda x, **k: dsp.filter.fir_filter(np.hanning(31), x, **k),
    "lowpass": lambda x, **k: dsp.filter.lowpass(x, 3000, FS, **k),
    "bandpass": lambda x, **k: dsp.filter.bandpass(x, 300, 3000, FS, **k),
    "convolve": lambda x, **k: dsp.convolve(x, np.hanning(65), **k),
    "correlate_same": lambda x, **k: dsp.correlate(x, np.hanning(65), mode="same", **k),
    "convolve_fft": lambda x, **k: dsp.convolve(x, np.hanning(300), method="fft", **k),
    "resample_poly": lambda x, **k: dsp.audio.resample_poly(x, 147, 160, **k),
    "welch": lambda x, **k: dsp.spectral.welch(x, FS, nperseg=256, **k)[1],
    "periodogram": lambda x, **k: dsp.spectral.periodogram(x, FS, **k)[1],
    "stft": lambda x, **k: dsp.stft(x, nperseg=256, **k),
    "spectrogram": lambda x, **k: dsp.audio.spectrogram(x, n_fft=256, hop_length=128, **k),
    "mel": lambda x, **k: dsp.audio.mel_spectrogram(x, FS, n_fft=256, hop_length=128, n_mels=40, **k),
    "mfcc": lambda x, **k: dsp.audio.mfcc(x, FS, n_mfcc=13, n_fft=256, hop_length=128, n_mels=40, **k),
    "lfcc": lambda x, **k: dsp.audio.lfcc(x, FS, n_lfcc=13, n_fft=256, hop_length=128, n_filters=40, **k),
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batch_equals_per_signal_exactly(name, dtype):
    f = CASES[name]
    x = BATCH.astype(dtype)
    y = f(x)
    assert y.dtype.kind in "fc" and y.dtype.itemsize in ((4, 8) if dtype == np.float32 else (8, 16))
    np.testing.assert_array_equal(y, per_signal(f, x))


@pytest.mark.parametrize("name", sorted(CASES))
def test_threads_and_axis_do_not_change_results(name):
    f = CASES[name]
    y = f(BATCH)
    np.testing.assert_array_equal(f(BATCH, workers=3), y)
    # The same signals along axis 0 of a transposed array (a copy is made).
    moved = np.moveaxis(BATCH, -1, 0)
    z = f(moved, axis=0)
    if name in ("stft", "spectrogram", "mel", "mfcc", "lfcc"):
        np.testing.assert_array_equal(z, y)          # trailing (frames, bins) axes
    else:
        np.testing.assert_array_equal(np.moveaxis(z, 0, -1), y)


def test_cross_spectra_batch():
    x, y = BATCH, signals(BATCH.shape)
    f, p = dsp.spectral.csd(x, y, FS, nperseg=256)
    _, cxy = dsp.spectral.coherence(x, y, FS, nperseg=256)
    assert p.dtype == np.complex64 and cxy.dtype == np.float32
    np.testing.assert_array_equal(p[1, 2], dsp.spectral.csd(x[1, 2], y[1, 2], FS, nperseg=256)[1])
    np.testing.assert_array_equal(cxy[2, 3], dsp.spectral.coherence(x[2, 3], y[2, 3], FS, nperseg=256)[1])
    with pytest.raises(ValueError):
        dsp.spectral.csd(x, y[:, :2], FS)


def test_istft_batch_roundtrip():
    x = BATCH.astype(np.float64)
    s = dsp.stft(x, nperseg=256, hop=64)
    r = dsp.istft(s, hop=64, workers=2)
    assert r.shape[:-1] == x.shape[:-1]
    np.testing.assert_array_equal(r[2, 1], dsp.istft(s[2, 1], hop=64))
    n = r.shape[-1]
    # Reconstruction in the interior, as the 1-D test (test_phase2_api): the
    # edge samples are covered by one window tip only (w^2 ~ 1e-8 or 0).
    np.testing.assert_allclose(r[..., 256:n - 256], x[..., 256:n - 256], rtol=0, atol=1e-12)


def test_normalization_per_signal():
    x = BATCH.copy()
    x[1, 2] = 0.0
    p = dsp.audio.normalize_peak(x, peak=0.5)
    assert p.dtype == np.float32
    np.testing.assert_allclose(np.max(np.abs(p), axis=-1)[np.arange(3) != 1], 0.5, rtol=1e-6)
    np.testing.assert_array_equal(p[1, 2], 0.0)
    r = dsp.audio.normalize_rms(x, rms_db=-20, axis=-1)
    rms = np.sqrt(np.mean(r.astype(np.float64) ** 2, axis=-1))
    np.testing.assert_allclose(rms[0], 0.1, rtol=1e-6)    # float32 rounding of the scaled samples
    r0 = dsp.audio.normalize_rms(x, axis=0)
    np.testing.assert_allclose(np.sqrt(np.mean(r0.astype(np.float64) ** 2, axis=0))[0], 0.1, rtol=1e-6)


# ------------------------------------------------------------------ against SciPy


class TestAgainstScipy:
    def test_sosfilt_axis(self):
        x = signals((6, 3000, 4), np.float64)
        np.testing.assert_allclose(dsp.filter.sosfilt(SOS, x, axis=1),
                                   scipy_signal.sosfilt(SOS, x, axis=1), rtol=0, atol=1e-12)

    def test_lfilter_batch(self):
        b, a = [0.2, 0.3], [1.0, -0.5]
        x = signals((5, 1000), np.float64)
        np.testing.assert_allclose(dsp.filter.lfilter(b, a, x), scipy_signal.lfilter(b, a, x), rtol=0, atol=1e-13)

    def test_welch_axis0(self):
        x = signals((4096, 3), np.float64)
        f1, p1 = dsp.spectral.welch(x, FS, nperseg=512, axis=0)
        f2, p2 = scipy_signal.welch(x, FS, nperseg=512, axis=0)
        np.testing.assert_allclose(f1, f2)
        np.testing.assert_allclose(p1, p2, rtol=1e-10, atol=0)

    def test_resample_poly_batch(self):
        x = signals((3, 2, 1000), np.float64)
        np.testing.assert_allclose(dsp.audio.resample_poly(x, 3, 2), scipy_signal.resample_poly(x, 3, 2, axis=-1),
                                   rtol=0, atol=1e-12)

    def test_convolve_batch(self):
        x = signals((4, 1000), np.float64)
        k = np.hanning(33)
        ref = np.stack([np.convolve(r, k) for r in x])
        np.testing.assert_allclose(dsp.convolve(x, k), ref, rtol=0, atol=1e-12)


# ------------------------------------------------------------------ multichannel streaming filters


class TestMultichannelStreaming:
    @pytest.mark.parametrize("make", [
        lambda dt, ch: dsp.filter.SosFilter(SOS, dt, channels=ch),
        lambda dt, ch: dsp.filter.FirFilter(np.hanning(17), dt, channels=ch),
        lambda dt, ch: dsp.filter.IirFilter([0.2, 0.3], [1.0, -0.5], dt, channels=ch),
    ])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_blocks_equal_whole_signal_per_channel(self, make, dtype):
        x = signals((6, 3001), dtype)
        f = make(dtype, 6)
        whole = make(dtype, None)
        out = np.concatenate([f.process(x[:, a:b]) for a, b in ((0, 1), (1, 640), (640, 2000), (2000, 3001))],
                             axis=1)
        for ch in range(6):
            whole.reset()
            np.testing.assert_array_equal(out[ch], whole.process(x[ch]))

    def test_channels_axis_first_and_reset(self):
        x = signals((1000, 9))                        # (samples, channels), robot-style
        f = dsp.filter.SosFilter(SOS, np.float32, channels=9)
        a = f.process(x, axis=0)
        f.reset()
        b = f.process(x, axis=0)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:, 4], dsp.filter.sosfilt(SOS, x[:, 4]))

    def test_channel_count_mismatch(self):
        f = dsp.filter.SosFilter(SOS, np.float32, channels=4)
        with pytest.raises(ValueError, match="channels"):
            f.process(signals((3, 100)))
        with pytest.raises(ValueError):
            dsp.filter.SosFilter(SOS, channels=0)

    def test_batch_by_channel_state(self):
        x = signals((8, 6, 500))                     # 48 independent states
        f = dsp.filter.SosFilter(SOS, np.float32, channels=48)
        y = np.concatenate([f.process(x[..., :200]), f.process(x[..., 200:], workers=4)], axis=-1)
        np.testing.assert_array_equal(y, dsp.filter.sosfilt(SOS, x))


# ------------------------------------------------------------------ edge cases, threads, GPU


def test_empty_and_degenerate_inputs():
    assert dsp.filter.sosfilt(SOS, np.zeros((0, 50), np.float32)).shape == (0, 50)
    with pytest.raises(ValueError):
        dsp.filter.sosfilt(SOS, np.zeros((3, 0), np.float32))
    with pytest.raises(ValueError):
        dsp.convolve(np.zeros((3, 0)), np.ones(3))
    with pytest.raises(ValueError):
        dsp.convolve(np.ones((3, 10)), np.ones((2, 3)))      # kernel must be 1-D
    with pytest.raises(ValueError):
        dsp.stft(np.ones((2, 10)), nperseg=64)                 # shorter than a frame
    with pytest.raises(ValueError):
        dsp.filter.sosfilt(SOS, np.ones((2, 10)), workers=0)
    y = dsp.filter.sosfilt(SOS, np.ones((1, 1), np.float32))
    assert y.shape == (1, 1)


def test_nan_stays_in_its_row():
    x = signals((3, 400))
    x[1, 10] = np.nan
    y = dsp.filter.sosfilt(SOS, x)
    assert np.isnan(y[1, 10:]).all() and np.isfinite(y[[0, 2]]).all()


def test_large_batch():
    x = signals((128, 48000))
    y = dsp.filter.lowpass(x, 3000, FS, workers=-1)
    np.testing.assert_array_equal(y[77], dsp.filter.lowpass(x[77], 3000, FS))


def test_concurrent_calls_from_python_threads():
    x = signals((16, 8000))
    expected = dsp.audio.mfcc(x, FS, n_mfcc=20, n_fft=512, hop_length=256)
    with cf.ThreadPoolExecutor(6) as ex:
        results = list(ex.map(lambda w: dsp.audio.mfcc(x, FS, n_mfcc=20, n_fft=512, hop_length=256, workers=w),
                              [1, 2, 1, 3, 1, 2, 4, 1]))
    for r in results:
        np.testing.assert_array_equal(r, expected)


def test_target_usage_from_the_phase7_brief():
    x = signals((4, 6, 16000))                         # smaller batch than (32, 6, 16000), same path
    filtered = dsp.filter.lowpass(x, cutoff=3000, sample_rate=16000, axis=-1)
    m = dsp.audio.mfcc(filtered, sample_rate=16000, n_mfcc=40, axis=-1)
    assert filtered.dtype == np.float32 and m.dtype == np.float32
    assert m.shape == (4, 6, 1 + 16000 // 512, 40)
    spec = dsp.fft(x, axis=-1)
    assert spec.shape == x.shape and spec.dtype == np.complex64


@pytest.mark.skipif("cuda" not in dsp.backends.available(), reason="no CUDA device")
def test_batch_fft_cpu_and_cuda_bit_identical():
    x = signals((8, 6, 4096)) + 1j * signals((8, 6, 4096))
    np.testing.assert_array_equal(dsp.fft(x, axis=-1, backend="cuda"), dsp.fft(x, axis=-1, backend="cpu"))


def test_resample_poly_length_rule():
    for n, up, down in ((1000, 147, 160), (999, 3, 2), (7, 1, 5)):
        assert dsp.audio.resample_poly(np.ones((2, n)), up, down).shape == (2, math.ceil(n * up / down))


class TestFftOut:
    def test_out_in_place_and_axis(self):
        z = (signals((6, 256)) + 1j * signals((6, 256))).astype(np.complex64)
        ref = dsp.fft(z)
        out = np.empty_like(z)
        assert dsp.fft(z, out=out) is out
        np.testing.assert_array_equal(out, ref)
        w = z.copy()
        dsp.fft(w, out=w)
        np.testing.assert_array_equal(w, ref)
        o = np.empty((6, 256), np.complex64).T                  # axis 0 contiguous
        np.testing.assert_array_equal(dsp.fft(z.T, axis=0, out=o), ref.T)
        np.testing.assert_array_equal(dsp.ifft(ref, out=np.empty_like(z)), dsp.ifft(ref))

    def test_out_validation(self):
        z = np.ones((4, 64), np.complex64)
        with pytest.raises(TypeError):
            dsp.fft(z, out=np.empty((4, 64), np.complex128))
        with pytest.raises(ValueError):
            dsp.fft(z, out=np.empty((4, 63), np.complex64))
        with pytest.raises(ValueError, match="contiguous"):
            dsp.fft(z, out=np.empty((4, 128), np.complex64)[:, ::2])
        ro = np.empty((4, 64), np.complex64)
        ro.flags.writeable = False
        with pytest.raises(ValueError):
            dsp.fft(z, out=ro)


class TestMemorySafety:
    def test_sliding_windows_are_read_without_copy(self):
        x = signals(1000)
        win = np.lib.stride_tricks.sliding_window_view(x, 128)[::32]      # overlapping read-only rows
        assert not dsp.would_copy(win)
        y = dsp.filter.sosfilt(SOS, win)
        np.testing.assert_array_equal(y, per_signal(lambda r: dsp.filter.sosfilt(SOS, r), win))

    def test_overlapping_out_rows_are_rejected(self):
        buf = np.zeros(1000, np.float32)
        out = np.lib.stride_tricks.as_strided(buf, shape=(28, 128), strides=(32 * 4, 4))
        with pytest.raises(ValueError, match="in place"):
            dsp.filter.sosfilt(SOS, signals((28, 128)), out=out)

    def test_compiled_functions_never_convert_out_or_accept_overlap(self):
        from mddsp import _mddsp as E
        sos = SOS.astype(np.float32).ravel()
        x = signals((2, 300))
        with pytest.raises(TypeError):                       # float64 out for a float32 kernel: no hidden temporary
            E.rows_sosfilt_f32(sos, x, np.zeros((2, 300)), 1)
        w = np.hanning(64).astype(np.float32)
        out = x[:, :33]                                      # output aliasing the input
        with pytest.raises(ValueError, match="overlap"):
            E.rows_welch_f32(x, w, 32, 1.0, E.Detrend.constant, E.Scaling.density, out, 1)
        with pytest.raises(ValueError):
            E.rows_sosfilt_f32(sos, x[:, :200], x[:, 50:250], 1)   # partial overlap

    def test_rows_view_is_released_with_its_owner(self):
        import gc
        import weakref
        x = signals((4, 512))
        ref = weakref.ref(x)
        y = dsp.filter.sosfilt(SOS, x)
        del x
        gc.collect()
        assert ref() is None                                 # no hidden reference kept by the call
        assert np.isfinite(y).all()


def test_fft_axis_out_of_bounds_is_a_value_error():
    for f in (dsp.fft, dsp.ifft, dsp.rfft):
        with pytest.raises(ValueError, match="out of bounds"):
            f(np.ones((4, 8)), axis=3)
