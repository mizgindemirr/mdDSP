"""Regression tests for defects found in the 0.9 technical audit
(docs/performance/audit-report.md). Each test fails on the code before the fix."""

import warnings

import numpy as np
import pytest
import scipy.signal as ss

import mddsp as dsp


def _harmonic(f0, fs, n, rng):
    t = np.arange(n) / fs
    x = sum(np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 2 * np.pi)) / k for k in range(1, 6))
    return x


@pytest.mark.parametrize("f0", [995.0, 990.0, 970.0, 60.2, 61.0, 500.0])
def test_yin_interpolates_at_both_ends_of_the_search_range(f0):
    # Before the fix the estimate locked to fs/tau_min = 1000 Hz for periods
    # between tau_min and tau_min + 1 (0.5-3 % error), and tau_max was never
    # interpolated. Parabolic interpolation over a lag grid of ~16 samples has
    # its own bias: measured up to 0.30 % for lags below 18 samples (f0 > 900
    # Hz at 16 kHz), 0.12 % at 800 Hz, 0.001 % near 60 Hz for this signal
    # (docs/mathematics/audio-features.md), which bounds what the test can demand.
    fs = 16000
    rng = np.random.default_rng(int(f0))
    x = _harmonic(f0, fs, 16000, rng)
    est, _ = dsp.audio.pitch_yin(x, fs, fmin=60.0, fmax=1000.0)
    est = est[np.isfinite(est)]
    assert est.size > 10
    tol = 4e-3 if f0 > 900 else 1e-3
    assert abs(np.median(est) / f0 - 1) < tol
    assert np.all(est != 1000.0)


def test_rls_survives_silence_and_pure_tones():
    # lambda < 1 divides P by lambda on every sample; without excitation P grew
    # until it overflowed and the filter stayed NaN for good (estimator windup).
    rng = np.random.default_rng(1)
    h = rng.standard_normal(16) * 0.3
    noise = rng.standard_normal(2000)
    silence = np.zeros(16000 * 10)
    x = np.concatenate([noise, silence, rng.standard_normal(4000)])
    d = ss.lfilter(h, 1.0, x)
    f = dsp.adaptive.RlsFilter(16, forgetting=0.99, delta=1e-2)
    y, e = f.process(x, d)
    assert np.all(np.isfinite(y)) and np.all(np.isfinite(f.weights))
    np.testing.assert_allclose(f.weights, h, atol=1e-8)          # re-converged after the silence
    tone = np.sin(2 * np.pi * 0.01 * np.arange(1_000_000))
    g = dsp.adaptive.RlsFilter(8, forgetting=0.999, delta=1e-2)
    y, e = g.process(tone, 0.5 * tone)
    assert np.all(np.isfinite(e)) and np.max(np.abs(e[-1000:])) < 1e-6


def _rls_reference(x, d, k, lam, delta):
    """Textbook RLS without any bound, with the same summation order as the
    C++ loop (src/adaptive/adaptive.cpp), so the comparison is exact."""
    w = [0.0] * k
    P = [[(1.0 / delta if i == j else 0.0) for j in range(k)] for i in range(k)]
    line = [0.0] * k
    ref_e = np.empty_like(x)
    for n in range(x.size):
        line = [float(x[n])] + line[:-1]          # line[i] = x[n - i]
        denom = lam
        pi = [0.0] * k
        for i in range(k):
            acc = 0.0
            for j in range(k):
                acc += P[i][j] * line[j]
            pi[i] = acc
            denom += line[i] * acc
        out = 0.0
        for i in range(k):
            out += w[i] * line[i]
        err = float(d[n]) - out
        g = [pi[i] / denom for i in range(k)]
        for i in range(k):
            w[i] += g[i] * err
        for i in range(k):
            for j in range(i, k):
                v = (P[i][j] - g[i] * pi[j]) / lam
                P[i][j] = v
                P[j][i] = v
        ref_e[n] = err
    return ref_e, np.array(w)


def test_rls_is_unchanged_under_persistent_excitation():
    # The trace bound must not act while the input excites every direction:
    # compare against the textbook recursion without the bound.
    rng = np.random.default_rng(2)
    k, lam, delta = 6, 0.98, 1e-2
    x = rng.standard_normal(3000)
    d = ss.lfilter(rng.standard_normal(k), 1.0, x) + 0.01 * rng.standard_normal(3000)
    f = dsp.adaptive.RlsFilter(k, forgetting=lam, delta=delta)
    y, e = f.process(x, d)
    ref_e, _ = _rls_reference(x, d, k, lam, delta)
    np.testing.assert_array_equal(e, ref_e)


@pytest.mark.parametrize("rms", [1e-6, 1e-8])
@pytest.mark.parametrize("lam, delta", [(0.98, 1e-2), (0.99, 1.0)])
def test_rls_is_unchanged_under_persistent_excitation_at_low_level(rms, lam, delta):
    # Phase 9.1 audit H3: the bound was 1e6 * K / delta, absolute, while the
    # steady-state trace of P is about K (1 - lambda) / rms^2. Below an input
    # RMS of about sqrt((1 - lambda) delta / 1e6) the bound acted on every
    # sample and the filter stopped converging (-4 dB misalignment instead of
    # -305 dB at RMS 1e-6). The bound must not act on a stationary input of
    # any level.
    rng = np.random.default_rng(3)
    k = 6
    h = rng.standard_normal(k)
    x = rms * rng.standard_normal(3000)
    d = ss.lfilter(h, 1.0, x)
    f = dsp.adaptive.RlsFilter(k, forgetting=lam, delta=delta)
    y, e = f.process(x, d)
    ref_e, ref_w = _rls_reference(x, d, k, lam, delta)
    np.testing.assert_array_equal(e, ref_e)
    np.testing.assert_array_equal(f.weights, ref_w)
    # The initialisation P = I/delta biases the textbook weights by about
    # delta lambda^n / E, E = rms^2 / (1 - lambda); check convergence only
    # where that bias is negligible (with delta = 1 and lambda = 0.99 it is
    # ~1e-3 after 3000 samples, for the reference as well).
    if delta * lam ** x.size * (1 - lam) / rms ** 2 < 1e-12:
        assert np.linalg.norm(f.weights - h) / np.linalg.norm(h) < 1e-10


def test_rls_survives_silence_after_a_quiet_input():
    # The bound still has to stop windup when a quiet input stops.
    rng = np.random.default_rng(4)
    h = rng.standard_normal(8) * 0.3
    rms = 1e-6
    x = np.concatenate([rms * rng.standard_normal(2000), np.zeros(200_000), rms * rng.standard_normal(4000)])
    d = ss.lfilter(h, 1.0, x)
    f = dsp.adaptive.RlsFilter(8, forgetting=0.99, delta=1e-2)
    y, e = f.process(x, d)
    assert np.all(np.isfinite(e)) and np.all(np.isfinite(f.weights))
    np.testing.assert_allclose(f.weights, h, atol=1e-8)


def test_power_to_db_keeps_nan_and_follows_librosa_top_db():
    out = dsp.audio.power_to_db(np.array([np.nan, 1.0, 0.5]))
    assert np.isnan(out[0]) and out[1] == 0.0
    np.testing.assert_array_equal(dsp.audio.power_to_db(np.array([1.0, 0.1, 1e-4]), top_db=0.0), [0.0, 0.0, 0.0])
    assert dsp.audio.power_to_db(np.array([1.0, 1e-30]), top_db=None)[1] == -100.0  # amin, no top_db floor
    with pytest.raises(ValueError):
        dsp.audio.power_to_db(np.array([1.0]), top_db=-1.0)


def test_mel_filterbank_warns_about_empty_filters():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        dsp.audio.mel_filterbank(16000, n_fft=256, n_mels=128)
        assert any("empty" in str(m.message) for m in w)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dsp.audio.mel_filterbank(16000, n_fft=2048, n_mels=80)


def test_voice_activity_rejects_non_finite_input():
    x = np.random.default_rng(3).standard_normal(4000)
    x[100] = np.nan
    with pytest.raises(ValueError):
        dsp.audio.voice_activity(x)


def test_fft_rejects_input_and_output_overlapping_by_whole_rows():
    # Each row was checked on its own, so an offset of one row passed and the
    # result was silently wrong (differed from numpy.fft by up to 138).
    buf = np.random.default_rng(4).standard_normal(40) + 0j
    plan = dsp.FftPlan(8)
    with pytest.raises(ValueError, match="overlap"):
        plan.forward(buf[:32].reshape(4, 8), out=buf[8:40].reshape(4, 8))
    same = buf[:32].copy().reshape(4, 8)
    expected = np.fft.fft(same)
    plan.forward(same, out=same)                      # in place stays allowed
    np.testing.assert_allclose(same, expected, atol=1e-12)


def test_welch_float32_with_dc_offset_and_many_segments():
    # Float32 running sums of the segment mean and of the periodograms gave the
    # DC bin 1.16x (nperseg 4096) to 8.7e5x (nperseg 65536) too large, and an
    # error growing linearly with the number of segments.
    rng = np.random.default_rng(5)
    x = (1e4 + rng.standard_normal(1 << 18)).astype(np.float32)
    for nperseg in (4096, 65536):
        _, p32 = dsp.spectral.welch(x, nperseg=nperseg)
        _, p64 = dsp.spectral.welch(x.astype(np.float64), nperseg=nperseg)
        # Remaining difference: float32 FFT of a segment whose mean was removed
        # (rounding of the samples themselves, ~1e4 * 2^-24 relative to unit noise).
        assert np.max(np.abs(p32[:4] / p64[:4] - 1)) < 0.05
    y = rng.standard_normal(64 * 200_000).astype(np.float32)
    _, q32 = dsp.spectral.welch(y, nperseg=64)
    _, q64 = dsp.spectral.welch(y.astype(np.float64), nperseg=64)
    assert np.max(np.abs(q32 / q64 - 1)) < 1e-5     # was 6e-5 and growing with the segment count


def test_order_cap():
    # Order 80 is rejected by the order cap (64), before any stability check.
    # (This test used to claim to guard the stability check; Phase 9.1 audit M19.)
    with pytest.raises(ValueError, match="order"):
        dsp.filter.ellip(80, 1, 60, 0.3, output="sos")


@pytest.mark.parametrize("output", ["sos", "zpk"])
@pytest.mark.parametrize("args", [(64, 1, 40, 0.3), (64, 1, 60, 0.3), (48, 0.5, 20, 0.95)])
def test_designs_too_close_to_the_unit_circle_are_rejected(args, output):
    # Poles within 2^-40 of the unit circle: the realised response deviates by
    # about u/(1 - r) from the design. ellip(64, 1, 60, 0.3) has max |p| =
    # 1 - 4e-16 and peaked at +0.66 dB; ellip(48, 0.5, 20, 0.95) at |H| = 1.8e5.
    # The zpk output had no check at all (Phase 9.2). This fails if the margin
    # check in design.cpp is removed.
    with pytest.raises(ValueError, match="unit circle"):
        dsp.filter.ellip(*args, output=output)


def test_accepted_designs_stay_within_the_margin_and_their_specification():
    sos = dsp.filter.ellip(10, 1, 60, 0.3, output="sos")
    assert dsp.filter.is_stable(sos=sos)
    _, poles, _ = dsp.filter.ellip(10, 1, 60, 0.3, output="zpk")
    assert np.max(np.abs(poles)) < 1 - 2.0 ** -40
    _, h = ss.sosfreqz(sos, worN=8192)
    assert np.max(np.abs(h)) <= 1 + 1e-9      # elliptic design: maximum gain 1
