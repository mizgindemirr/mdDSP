"""Audio, resampling and adaptive APIs against SciPy/NumPy and against
independent NumPy implementations of the documented (librosa) definitions."""

import numpy as np
import pytest
import scipy.fft
import scipy.linalg
import scipy.signal as ss

import mddsp as dsp

TIGHT = 1e-12


def rel(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b)


def noise(n, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


# Independent implementation of librosa.filters.mel as documented.
def ref_mel_bank(sr, n_fft, n_mels, fmin, fmax, htk, norm):
    def hz2mel(f):
        f = np.asarray(f, dtype=float)
        if htk:
            return 2595.0 * np.log10(1.0 + f / 700.0)
        return np.where(f < 1000, f / (200 / 3), 15 + np.log(np.maximum(f, 1e-300) / 1000) / (np.log(6.4) / 27))

    def mel2hz(m):
        m = np.asarray(m, dtype=float)
        if htk:
            return 700.0 * (10 ** (m / 2595.0) - 1)
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp(np.log(6.4) / 27 * (m - 15)))

    fft_f = np.arange(n_fft // 2 + 1) * sr / n_fft
    mel_f = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_f[None, :]
    w = np.zeros((n_mels, fft_f.size))
    for i in range(n_mels):
        w[i] = np.maximum(0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    if norm:
        w *= (2.0 / (mel_f[2:] - mel_f[:-2]))[:, None]
    return w


@pytest.mark.parametrize("htk", [False, True])
@pytest.mark.parametrize("norm", ["slaney", None])
def test_mel_filterbank_matches_definition(htk, norm):
    got = dsp.audio.mel_filterbank(22050, 2048, 80, 30.0, 8000.0, htk=htk, norm=norm)
    assert rel(got, ref_mel_bank(22050, 2048, 80, 30.0, 8000.0, htk, norm)) < TIGHT


def ref_mel_spectrogram(y, sr, n_fft, hop, n_mels):
    pad = np.pad(y, n_fft // 2)
    frames = 1 + (pad.size - n_fft) // hop
    w = ss.get_window("hann", n_fft)
    s = np.array([np.abs(np.fft.rfft(w * pad[t * hop : t * hop + n_fft])) ** 2 for t in range(frames)])
    return s @ ref_mel_bank(sr, n_fft, n_mels, 0.0, sr / 2, False, True).T


def test_mel_spectrogram_mfcc_and_lfcc_match_definitions():
    sr = 16000
    y = noise(sr, 1)
    mel = dsp.audio.mel_spectrogram(y, sr, n_fft=512, hop_length=160, n_mels=40)
    ref = ref_mel_spectrogram(y, sr, 512, 160, 40)
    assert mel.shape == ref.shape and rel(mel, ref) < TIGHT
    db = 10 * np.log10(np.maximum(1e-10, ref))
    db = np.maximum(db, db.max() - 80)
    ref_mfcc = scipy.fft.dct(db, type=2, norm="ortho", axis=1)[:, :13]
    assert rel(dsp.audio.mfcc(y, sr, n_mfcc=13, n_fft=512, hop_length=160, n_mels=40), ref_mfcc) < TIGHT
    f = dsp.audio.mfcc(dsp.filter.lowpass(y, 3000, sr), sample_rate=16000, n_mfcc=40)  # the brief's call
    assert f.shape[1] == 40 and np.all(np.isfinite(f))
    assert dsp.audio.lfcc(y, sr, n_lfcc=20, n_fft=512, hop_length=160, n_filters=40).shape[1] == 20


def test_spectral_features_match_formulas():
    sr, n_fft = 16000, 512
    s = np.sqrt(dsp.audio.spectrogram(noise(8000, 2) + np.sin(np.arange(8000) * 0.3), n_fft, 256))
    f = np.arange(s.shape[1]) * sr / n_fft
    assert rel(dsp.audio.spectral_centroid(s, sr, n_fft), (s * f).sum(1) / s.sum(1)) < TIGHT
    cum = np.cumsum(s, axis=1)
    idx = np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)
    assert np.array_equal(dsp.audio.spectral_rolloff(s, sr, n_fft), f[idx])
    flux = np.concatenate([[0.0], np.maximum(0, np.diff(s, axis=0)).sum(1)])
    assert rel(dsp.audio.spectral_flux(s), flux) < TIGHT
    p = s**2 / (s**2).sum(1, keepdims=True)
    assert rel(dsp.audio.spectral_entropy(s), -(p * np.log(np.where(p > 0, p, 1))).sum(1) / np.log(s.shape[1])) < TIGHT
    pw = np.maximum(1e-10, s**2)
    assert rel(dsp.audio.spectral_flatness(s), np.exp(np.log(pw).mean(1)) / pw.mean(1)) < TIGHT


@pytest.mark.parametrize("n", [1, 7, 100, 1001])
def test_autocorrelation_matches_numpy(n):
    x = noise(n, n)
    full = np.correlate(x, x, "full")[n - 1 :]
    assert rel(dsp.audio.autocorrelation(x), full) < TIGHT
    assert rel(dsp.audio.autocorrelation(x, "unbiased"), full / (n - np.arange(n))) < TIGHT


@pytest.mark.parametrize("up, down", [(1, 2), (2, 1), (3, 2), (160, 147), (147, 160), (1, 7)])
@pytest.mark.parametrize("n", [1, 10, 1001])
def test_resample_poly_matches_scipy(up, down, n):
    x = noise(n, up + down)
    got = dsp.audio.resample_poly(x, up, down)
    ref = ss.resample_poly(x, up, down)
    assert got.shape == ref.shape
    assert np.max(np.abs(got - ref)) < 1e-12 * max(1.0, np.max(np.abs(ref)))


def test_streaming_resampler_matches_upfirdn():
    x = noise(5000, 9)
    r = dsp.audio.Resampler(3, 2)
    out = np.concatenate([r.process(chunk) for chunk in np.array_split(x, [13, 700, 701, 4000])])
    ref = ss.upfirdn(r.filter, x, 3, 2)[: out.size]
    assert out.size == (x.size * 3) // 2 or out.size == (x.size * 3) // 2 + 1
    assert rel(out, ref) < TIGHT


def test_pitch_vad_and_level_helpers():
    sr = 16000
    t = np.arange(sr) / sr
    y = sum(np.sin(2 * np.pi * 196.0 * k * t) / k for k in range(1, 8))
    f0, ap = dsp.audio.pitch_yin(y, sr, frame_length=1024, hop_length=512)
    assert np.all(np.abs(f0 - 196.0) < 0.2) and np.all(ap < 0.1)
    assert dsp.audio.voice_activity(np.concatenate([1e-3 * noise(8000), y[:8000]])).sum() > 0
    x = noise(1000, 3)
    assert rel(dsp.audio.de_emphasis(dsp.audio.pre_emphasis(x)), x) < 1e-12
    assert np.isclose(np.max(np.abs(dsp.audio.normalize_peak(x, 0.5))), 0.5)
    assert np.isclose(20 * np.log10(np.sqrt(np.mean(dsp.audio.normalize_rms(x, -12) ** 2))), -12)


def test_adaptive_filters_and_echo_cancellation():
    rng = np.random.default_rng(4)
    path = rng.standard_normal(64) * np.exp(-np.arange(64) / 15)
    x = rng.standard_normal(30000)
    echo = ss.lfilter(path, [1.0], x)
    y, e = dsp.adaptive.NlmsFilter(64, 0.5).process(x, echo)
    erle = 10 * np.log10(np.sum(echo[-10000:] ** 2) / np.sum(e[-10000:] ** 2))
    assert erle > 30
    rls = dsp.adaptive.RlsFilter(64, 1.0, 1e-3)
    rls.process(x[:1000], echo[:1000])
    # RLS initialised with P = I/delta minimises sum e^2 + delta ||w||^2: after n
    # samples of unit-power input the weights carry a bias of about delta/n = 1e-6.
    assert rel(rls.weights, path) < 1e-5
    # Streaming: two halves equal one call.
    a, b = dsp.adaptive.LmsFilter(8, 0.01), dsp.adaptive.LmsFilter(8, 0.01)
    ya, ea = a.process(x[:2000], echo[:2000])
    yb1, _ = b.process(x[:777], echo[:777])
    yb2, _ = b.process(x[777:2000], echo[777:2000])
    np.testing.assert_array_equal(ya, np.concatenate([yb1, yb2]))


def test_wiener_lpc_levinson_against_scipy():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(5000)
    d = ss.lfilter([0.3, -0.2, 0.1], [1.0], x) + 0.01 * rng.standard_normal(5000)
    n = x.size
    r = np.array([x[k:] @ x[: n - k] / n for k in range(6)])
    p = np.array([d[k:] @ x[: n - k] / n for k in range(6)])
    assert rel(dsp.adaptive.wiener_fir(x, d, 6), scipy.linalg.solve_toeplitz(r, p)) < 1e-12
    a, k, err = dsp.adaptive.levinson_durbin(r, 5)
    assert rel(a[1:], scipy.linalg.solve_toeplitz(r[:5], -r[1:6])) < 1e-12
    a2, _, _ = dsp.adaptive.lpc(x, 5)
    assert rel(a2, a) < 1e-12


def test_kalman_filter_api():
    kf = dsp.adaptive.KalmanFilter(2, 1)
    kf.F = [[1, 0.1], [0, 1]]
    kf.H = [[1, 0]]
    kf.Q = np.eye(2) * 1e-4
    kf.R = [[0.1]]
    for z in np.arange(50) * 0.2:
        kf.predict()
        kf.update([z])
    assert abs(kf.x[1] - 2.0) < 0.05 and kf.P.shape == (2, 2)
    with pytest.raises(ValueError):
        kf.F = np.eye(3)
