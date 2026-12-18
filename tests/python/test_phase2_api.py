"""Phase 2 Python API against NumPy and SciPy.

These tests check conventions and semantics (scaling, segmentation, band
definitions, output shapes, dtypes) by comparing with the reference libraries.
Two implementations of the same formula in double precision differ by
rounding only; observed differences are below 1e-13 relative except where
noted, so a convention mismatch (an O(1) difference) cannot hide below the
tolerances used here. Accuracy against exact references is tested in
tests/numerical and in the C++ suite.
"""

import numpy as np
import pytest
import scipy.fft
import scipy.signal as ss

import mddsp as dsp

TIGHT = 1e-12


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def assert_roots_match(a, b, atol, rtol=0.0, what="roots"):
    """Compares two sets of polynomial roots one to one, independent of order.

    np.sort_complex orders by real part first, so two arrays holding the same
    conjugate pairs can come out in different orders when the real parts of a
    pair differ in the last bit on one side (x+iy is then compared with x-iy).
    The pairing here minimises the total distance (scipy.optimize.
    linear_sum_assignment); each pair must satisfy |a - b| <= atol + rtol*|b|,
    as np.allclose(sorted a, sorted b, rtol, atol) did for a correct order
    (Phase 9.7, CI-016). On failure the message lists every pair at full
    precision with its absolute error and its distance in units in the last
    place.
    """
    from scipy.optimize import linear_sum_assignment

    a = np.asarray(a, dtype=complex).ravel()
    b = np.asarray(b, dtype=complex).ravel()
    assert a.size == b.size, f"{what}: {a.size} vs {b.size} values"
    if a.size == 0:
        return
    dist = np.abs(a[:, None] - b[None, :])
    rows, cols = linear_sum_assignment(dist)
    am, bm = a[rows], b[cols]
    err = np.abs(am - bm)
    ok = err <= atol + rtol * np.abs(bm)
    if not ok.all():
        ulp_re = np.abs(am.real - bm.real) / np.spacing(np.maximum(np.abs(bm.real), np.finfo(float).tiny))
        ulp_im = np.abs(am.imag - bm.imag) / np.spacing(np.maximum(np.abs(bm.imag), np.finfo(float).tiny))
        lines = [f"{what} differ (atol={atol:g}, rtol={rtol:g}); matched pairs, ours | reference:"]
        for x, y, e, ur, ui, good in zip(am, bm, err, ulp_re, ulp_im, ok):
            lines.append(f"  {x.real:+.17e}{x.imag:+.17e}j | {y.real:+.17e}{y.imag:+.17e}j"
                         f"  abs {e:.3e}  rel {e / max(abs(y), 1e-300):.3e}  ulp re/im {ur:.0f}/{ui:.0f}"
                         f"{'' if good else '  <-- exceeds'}")
        raise AssertionError("\n".join(lines))


def noise(n, seed=0, dtype=np.float64):
    return np.random.default_rng(seed).standard_normal(n).astype(dtype)


# ---------------------------------------------------------------- transforms


@pytest.mark.parametrize("n", [1, 2, 8, 1024])
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_rfft_irfft_match_numpy(n, norm):
    x = noise(n)
    y = dsp.rfft(x, norm=norm)
    assert y.dtype == np.complex128 and y.shape == (n // 2 + 1,)
    assert rel(y, np.fft.rfft(x, norm=norm)) < TIGHT
    if n >= 2:
        assert rel(dsp.irfft(y, norm=norm), x) < TIGHT


def test_rfft_float32_and_axis():
    x = noise(6 * 64, 1, np.float32).reshape(6, 64)
    y = dsp.rfft(x)
    assert y.dtype == np.complex64 and y.shape == (6, 33)
    assert rel(y, np.fft.rfft(x.astype(np.float64))) < 1e-5
    z = dsp.rfft(noise(8 * 16).reshape(8, 16), axis=0)
    assert rel(z, np.fft.rfft(noise(8 * 16).reshape(8, 16), axis=0)) < TIGHT


def test_irfft_crops_and_pads_like_numpy():
    x = noise(64)
    spec = np.fft.rfft(x)
    for n in (16, 64, 128):
        assert rel(dsp.irfft(spec, n=n), np.fft.irfft(spec, n=n)) < TIGHT
    for n in (60, 63):
        assert rel(dsp.irfft(spec, n=n), np.fft.irfft(spec, n=n)) < TIGHT


def test_rfft_rejects_complex_input():
    with pytest.raises(TypeError, match="real"):
        dsp.rfft(np.ones(8, dtype=complex))


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_fft_along_any_axis(axis):
    x = np.random.default_rng(2).standard_normal((16, 32, 8)) + 1j
    assert rel(dsp.fft(x, axis=axis), np.fft.fft(x, axis=axis)) < TIGHT
    assert rel(dsp.ifft(x, axis=axis), np.fft.ifft(x, axis=axis)) < TIGHT


def test_plans_transform_every_row():
    x = np.random.default_rng(3).standard_normal((5, 128)).astype(np.complex64)
    out = np.empty_like(x)
    plan = dsp.FftPlan(128, dtype=np.complex64)
    assert plan.forward(x, out=out) is out
    assert rel(out, np.fft.fft(x.astype(np.complex128))) < 1e-5
    rplan = dsp.RealFftPlan(128)
    r = noise(3 * 128).reshape(3, 128)
    assert rel(rplan.inverse(rplan.forward(r)), r) < TIGHT


# ---------------------------------------------------------------- windows


@pytest.mark.parametrize("n", [1, 2, 7, 64, 255])
@pytest.mark.parametrize("sym", [True, False])
def test_windows_match_scipy(n, sym):
    w = ss.windows
    # scipy evaluates cos(2 pi k / L) without exact argument reduction; the
    # two agree to a few ulp of 1.
    assert np.max(np.abs(dsp.windows.hann(n, sym) - w.hann(n, sym))) < 1e-14
    assert np.max(np.abs(dsp.windows.hamming(n, sym) - w.hamming(n, sym))) < 1e-14
    assert np.max(np.abs(dsp.windows.blackman(n, sym) - w.blackman(n, sym))) < 1e-14
    assert np.max(np.abs(dsp.windows.kaiser(n, 8.6, sym) - w.kaiser(n, 8.6, sym))) < 1e-14
    a = [0.3635819, 0.4891775, 0.1365995, 0.0106411]
    assert np.max(np.abs(dsp.windows.general_cosine(n, a, sym) - w.general_cosine(n, a, sym))) < 1e-14


def test_get_window_matches_scipy():
    for spec in ["hann", "hamming", "blackman", "boxcar", ("kaiser", 5.0)]:
        for fftbins in (True, False):
            assert np.allclose(dsp.windows.get_window(spec, 33, fftbins), ss.get_window(spec, 33, fftbins),
                               rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        dsp.windows.get_window("kaiser", 8)
    with pytest.raises(ValueError):
        dsp.windows.get_window("tukey", 8)


# ---------------------------------------------------------------- convolution


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("method", ["direct", "fft", "auto"])
@pytest.mark.parametrize("na, nb", [(1, 1), (50, 7), (1000, 300), (64, 64)])
def test_convolve_and_correlate_match_scipy(mode, method, na, nb):
    a, b = noise(na, 4), noise(nb, 5)
    assert rel(dsp.convolve(a, b, mode, method), ss.convolve(a, b, mode, method="direct")) < TIGHT
    assert rel(dsp.correlate(a, b, mode, method), ss.correlate(a, b, mode, method="direct")) < TIGHT


def test_circular_convolution_matches_fft_product():
    a, b = noise(100, 6), noise(100, 7)
    expected = np.real(np.fft.ifft(np.fft.fft(a) * np.fft.fft(b)))
    for method in ("direct", "fft"):
        assert rel(dsp.circular_convolve(a, b, method), expected) < TIGHT


def test_convolution_dtype_and_validation():
    assert dsp.convolve(np.ones(4, np.float32), np.ones(3, np.float32)).dtype == np.float32
    assert dsp.convolve(np.ones(4, np.float32), np.ones(3)).dtype == np.float64
    assert dsp.choose_convolution_method(8, 8) == "direct"
    with pytest.raises(TypeError):
        dsp.convolve(np.ones(4, complex), np.ones(2))
    with pytest.raises(ValueError):
        dsp.convolve(np.ones(4), np.ones(2), mode="middle")
    # 'valid' with the kernel longer than the signal: as SciPy (which swaps
    # the inputs), the |na - nb| + 1 fully overlapping samples. This raised
    # before the Phase 9.1 audit (L30).
    a, b = np.arange(1.0, 3.0), np.arange(1.0, 5.0)
    np.testing.assert_allclose(dsp.convolve(a, b, mode="valid"), ss.convolve(a, b, mode="valid"), rtol=1e-15)
    np.testing.assert_allclose(dsp.correlate(a, b, mode="valid"), ss.correlate(a, b, mode="valid"), rtol=1e-15)


# ---------------------------------------------------------------- STFT


def test_stft_rows_are_rffts_of_windowed_frames():
    x = noise(2000, 8)
    s = dsp.stft(x, "hann", nperseg=256, hop=100)
    w = ss.get_window("hann", 256)
    frames = 1 + (2000 - 256) // 100
    assert s.shape == (frames, 129)
    expected = np.array([np.fft.rfft(w * x[t * 100 : t * 100 + 256]) for t in range(frames)])
    assert rel(s, expected) < TIGHT


@pytest.mark.parametrize("hop", [64, 128, 100])
def test_istft_reconstructs_interior(hop):
    x = noise(5000, 9)
    y = dsp.istft(dsp.stft(x, nperseg=256, hop=hop), hop=hop)
    assert rel(y[256:-256], x[256 : y.size - 256]) < TIGHT


def test_stft_validation():
    with pytest.raises(ValueError, match="shorter"):
        dsp.stft(noise(100), nperseg=256)
    s = dsp.stft(noise(1000), nperseg=200, hop=50)
    assert s.shape == (1 + (1000 - 200) // 50, 101)


# ---------------------------------------------------------------- filters

FAMILIES = {
    "butter": (lambda wn, bt, out: dsp.filter.butter(5, wn, bt, output=out),
               lambda wn, bt, out: ss.butter(5, wn, bt, output=out)),
    "cheby1": (lambda wn, bt, out: dsp.filter.cheby1(5, 0.5, wn, bt, output=out),
               lambda wn, bt, out: ss.cheby1(5, 0.5, wn, bt, output=out)),
    "cheby2": (lambda wn, bt, out: dsp.filter.cheby2(5, 50, wn, bt, output=out),
               lambda wn, bt, out: ss.cheby2(5, 50, wn, bt, output=out)),
    "ellip": (lambda wn, bt, out: dsp.filter.ellip(5, 0.5, 60, wn, bt, output=out),
              lambda wn, bt, out: ss.ellip(5, 0.5, 60, wn, bt, output=out)),
}
BANDS = {"lowpass": 0.3, "highpass": 0.3, "bandpass": [0.2, 0.5], "bandstop": [0.2, 0.5]}


@pytest.mark.parametrize("family", sorted(FAMILIES))
@pytest.mark.parametrize("btype", sorted(BANDS))
def test_iir_designs_match_scipy(family, btype):
    ours, theirs = FAMILIES[family]
    sos = ours(BANDS[btype], btype, "sos")
    ref = theirs(BANDS[btype], btype, "sos")
    assert dsp.filter.is_stable(sos=sos)
    _, h = dsp.filter.sosfreqz(sos, 1024)
    _, h_ref = ss.sosfreqz(ref, 1024, fs=2.0)
    assert rel(h, h_ref) < 1e-11  # section pairing differs from scipy's; responses agree
    x = noise(3000, 10)
    assert rel(dsp.filter.sosfilt(sos, x), ss.sosfilt(ref, x)) < 1e-10
    z, p, k = ours(BANDS[btype], btype, "zpk")
    zr, pr, kr = theirs(BANDS[btype], btype, "zpk")
    assert_roots_match(p, pr, atol=1e-12, what=f"{family} {btype} poles")
    # The zeros were computed but never compared (Phase 9.5 test audit).
    assert z.size == zr.size
    assert_roots_match(z, zr, atol=1e-9, what=f"{family} {btype} zeros")
    assert abs(k - kr) <= 1e-12 * abs(kr)



def test_root_matching_is_independent_of_order_and_still_strict():
    """The pole comparison must not depend on how np.sort_complex orders
    near-tied real parts (CI-016), and must still reject a real error."""
    p = np.array([0.4227614982655642 + 0.693328948784372j, 0.4227614982655642 - 0.693328948784372j,
                  0.7899151586547537 + 0.5684414393049669j, 0.7899151586547537 - 0.5684414393049669j])
    q = p.copy()
    q[1] = complex(np.nextafter(q[1].real, 1.0), q[1].imag)  # one bit off in one conjugate partner
    # sort_complex now orders the pair differently: x+iy is set against x-iy.
    assert not np.allclose(np.sort_complex(p), np.sort_complex(q), rtol=0, atol=1e-12)
    assert_roots_match(p, q, atol=1e-12)
    assert_roots_match(p[::-1], q, atol=1e-12)
    with pytest.raises(AssertionError, match="exceeds"):
        assert_roots_match(p, q + np.array([0, 0, 1e-9, 0]), atol=1e-12)
    with pytest.raises(AssertionError):
        assert_roots_match(p, q[:3], atol=1e-12)

@pytest.mark.parametrize("numtaps, cutoff, btype, window", [
    (51, 0.3, "lowpass", "hamming"), (51, 0.3, "highpass", "hann"), (64, [0.2, 0.4], "bandpass", "blackman"),
    (65, [0.2, 0.4], "bandstop", ("kaiser", 6.0)), (31, 100.0, "lowpass", "hamming"),
])
def test_firwin_matches_scipy(numtaps, cutoff, btype, window):
    fs = 1000.0 if np.ndim(cutoff) == 0 and cutoff > 1 else 2.0
    pass_zero = {"lowpass": True, "highpass": False, "bandpass": False, "bandstop": True}[btype]
    h = dsp.filter.firwin(numtaps, cutoff, window=window, btype=btype, fs=fs)
    ref = ss.firwin(numtaps, cutoff, window=window, pass_zero=pass_zero, fs=fs)
    assert rel(h, ref) < TIGHT


def test_filter_application_matches_scipy_and_streams_exactly():
    x = noise(10000, 11)
    b, a = ss.butter(4, 0.2)
    assert rel(dsp.filter.lfilter(b, a, x), ss.lfilter(b, a, x)) < TIGHT
    taps = ss.firwin(63, 0.25)
    assert rel(dsp.filter.fir_filter(taps, x), ss.lfilter(taps, [1.0], x)) < TIGHT
    sos = dsp.filter.ellip(8, 0.5, 70, [0.1, 0.3], "bandpass")
    whole = dsp.filter.SosFilter(sos).process(x)
    streaming = dsp.filter.SosFilter(sos)
    pieces = np.concatenate([streaming.process(chunk) for chunk in np.array_split(x, [7, 300, 301, 5000])])
    np.testing.assert_array_equal(pieces, whole)
    assert dsp.filter.sosfilt(sos, x.astype(np.float32)).dtype == np.float32


def test_convenience_filters():
    x = noise(4000, 12)
    fs = 16000
    assert rel(dsp.filter.lowpass(x, 3000, fs), ss.sosfilt(ss.butter(4, 3000, fs=fs, output="sos"), x)) < 1e-10
    assert rel(dsp.filter.bandstop(x, 1000, 2000, fs, order=3),
               ss.sosfilt(ss.butter(3, [1000, 2000], "bandstop", fs=fs, output="sos"), x)) < 1e-10


def test_freqz_roots_stability():
    b, a = ss.cheby1(6, 1, 0.3)
    f, h = dsp.filter.freqz(b, a, 256)
    w, h_ref = ss.freqz(b, a, 256)
    assert rel(f, w / np.pi) < TIGHT and rel(h, h_ref) < 1e-10
    p = [1.0, -3.2, 0.5, 4.1, -2.2]
    assert_roots_match(dsp.filter.roots(p), np.roots(p), atol=1e-12, rtol=1e-5)  # np.allclose's default rtol
    assert dsp.filter.is_stable(a)
    assert not dsp.filter.is_stable([1.0, -2.5, 1.0])
    z, pz, k = dsp.filter.sos2zpk(dsp.filter.butter(3, 0.4))
    zr, pr, kr = ss.sos2zpk(ss.butter(3, 0.4, output="sos"))
    assert_roots_match(pz, pr, atol=1e-12, rtol=1e-5)  # np.allclose's default rtol
    assert abs(k - kr) < 1e-12


# ---------------------------------------------------------------- spectral


@pytest.mark.parametrize("nperseg, noverlap, detrend, scaling, window", [
    (256, None, "constant", "density", "hann"), (128, 0, False, "spectrum", "hamming"),
    (512, 400, "constant", "spectrum", ("kaiser", 8.0)), (64, 63, False, "density", "boxcar"),
])
def test_spectral_estimates_match_scipy(nperseg, noverlap, detrend, scaling, window):
    x, y = noise(5000, 13), noise(5000, 14)
    y = 0.5 * x + y
    kw = dict(fs=8000.0, window=window, nperseg=nperseg, noverlap=noverlap, detrend=detrend)
    f, p = dsp.spectral.welch(x, scaling=scaling, **kw)
    fr, pr = ss.welch(x, scaling=scaling, **kw)
    assert rel(f, fr) < TIGHT and rel(p, pr) < TIGHT
    _, c = dsp.spectral.csd(x, y, scaling=scaling, **kw)
    _, cr = ss.csd(x, y, scaling=scaling, **kw)
    assert rel(c, cr) < TIGHT
    _, coh = dsp.spectral.coherence(x, y, **kw)
    _, coh_r = ss.coherence(x, y, **kw)
    assert rel(coh, coh_r) < 1e-11


def test_periodogram_matches_scipy():
    x = noise(1024, 15)
    for window in ("boxcar", "hann"):
        f, p = dsp.spectral.periodogram(x, fs=100.0, window=window)
        fr, pr = ss.periodogram(x, fs=100.0, window=window)
        assert rel(p, pr) < TIGHT and rel(f, fr) < TIGHT


def test_spectral_validation():
    f, p = dsp.spectral.welch(noise(1000), nperseg=200)
    fr, pr = ss.welch(noise(1000), nperseg=200)
    assert rel(p, pr) < TIGHT
    with pytest.raises(ValueError, match="shorter"):
        dsp.spectral.welch(noise(100), nperseg=256)
    with pytest.raises(ValueError):
        dsp.spectral.welch(noise(1000), detrend="linear")
