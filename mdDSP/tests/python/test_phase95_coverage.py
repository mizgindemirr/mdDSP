"""Phase 9.5 test-quality audit: public functions that no test called, and
values that were computed but never checked. Each test compares with an
independent reference (SciPy, a closed form or a direct NumPy evaluation of
the documented definition)."""

import numpy as np
import pytest
import scipy.fft
import scipy.signal as ss

import mddsp as dsp


def rel(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b)


def noise(n, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


# ---- LFCC values (only the shape was checked)

def ref_linear_bank(sr, n_fft, n_filters, fmin, fmax):
    """Triangles equally spaced in Hz, Slaney area normalisation (as the mel
    bank, without the mel warping)."""
    fft_f = np.arange(n_fft // 2 + 1) * sr / n_fft
    f = np.linspace(fmin, fmax, n_filters + 2)
    fdiff = np.diff(f)
    ramps = f[:, None] - fft_f[None, :]
    w = np.zeros((n_filters, fft_f.size))
    for i in range(n_filters):
        w[i] = np.maximum(0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    return w * (2.0 / (f[2:] - f[:-2]))[:, None]


def test_lfcc_matches_its_definition():
    sr, n_fft, hop, n_filters, n_lfcc = 16000, 512, 160, 40, 20
    y = noise(sr, 1)
    bank = ref_linear_bank(sr, n_fft, n_filters, 0.0, sr / 2)
    assert rel(dsp.audio.linear_filterbank(sr, n_fft, n_filters), bank) < 1e-12
    pad = np.pad(y, n_fft // 2)
    frames = 1 + (pad.size - n_fft) // hop
    w = ss.get_window("hann", n_fft, fftbins=True)
    power = np.array([np.abs(np.fft.rfft(w * pad[t * hop: t * hop + n_fft])) ** 2 for t in range(frames)])
    db = 10 * np.log10(np.maximum(1e-10, power @ bank.T))
    db = np.maximum(db, db.max() - 80)
    ref = scipy.fft.dct(db, type=2, norm="ortho", axis=1)[:, :n_lfcc]
    got = dsp.audio.lfcc(y, sr, n_lfcc=n_lfcc, n_fft=n_fft, hop_length=hop, n_filters=n_filters)
    assert got.shape == ref.shape and rel(got, ref) < 1e-12


# ---- Levinson-Durbin: reflection coefficients and error were discarded

def test_levinson_reflection_coefficients_and_prediction_error():
    x = noise(5000, 5)
    n = x.size
    r = np.array([x[k:] @ x[: n - k] / n for k in range(7)])
    a, k, err = dsp.adaptive.levinson_durbin(r, 6)
    for m in range(1, 7):
        am, _, em = dsp.adaptive.levinson_durbin(r, m)
        assert abs(k[m - 1] - am[m]) <= 1e-13 * max(1.0, abs(am[m]))   # k_m is the last coefficient of order m
        assert abs(em - r[0] * np.prod(1 - k[:m] ** 2)) <= 1e-12 * r[0]
    assert abs(err - (r[0] + a[1:] @ r[1:7])) <= 1e-12 * r[0]          # error = r0 + sum a_i r_i


# ---- voice activity: only "something is active" was checked

def test_voice_activity_separates_noise_from_tone():
    sr = 16000
    y = np.concatenate([1e-3 * noise(sr // 2, 1), np.sin(2 * np.pi * 196 * np.arange(sr // 2) / sr)])
    v = dsp.audio.voice_activity(y)
    frames_in_noise = (sr // 2 - 400) // 160
    assert not v[: frames_in_noise - 1].any()
    assert v[-(frames_in_noise - 8):].all()     # hangover of 4 frames at the boundary


# ---- level helpers never called

def test_peak_and_rms_scale_are_the_normalisation_factors():
    x = np.stack([noise(1000, 2), 3 * noise(1000, 3), np.zeros(1000)])
    np.testing.assert_allclose(x * dsp.audio.peak_scale(x, 0.5), dsp.audio.normalize_peak(x, 0.5), rtol=1e-15, atol=0)
    np.testing.assert_allclose(x * dsp.audio.rms_scale(x, -12.0), dsp.audio.normalize_rms(x, -12.0), rtol=1e-15, atol=0)
    s = dsp.audio.peak_scale(x[:2], 0.5)
    np.testing.assert_allclose(s[:, 0], 0.5 / np.abs(x[:2]).max(axis=1), rtol=1e-15)
    s = dsp.audio.rms_scale(x[:2], -12.0)
    np.testing.assert_allclose(s[:, 0], 10 ** (-12 / 20) / np.sqrt(np.mean(x[:2] ** 2, axis=1)), rtol=1e-12)


# ---- small functions never called

def test_mel_to_hz_inverts_hz_to_mel_and_matches_the_slaney_formula():
    hz = np.array([0.0, 200.0, 999.0, 1000.0, 4000.0, 8000.0])
    for htk in (False, True):
        np.testing.assert_allclose(dsp.audio.mel_to_hz(dsp.audio.hz_to_mel(hz, htk=htk), htk=htk), hz,
                                   rtol=1e-13, atol=1e-10)
    np.testing.assert_allclose(dsp.audio.mel_to_hz(np.array([15.0, 30.0])), [1000.0, 1000 * np.exp(np.log(6.4) / 27 * 15)],
                               rtol=1e-14)


def test_bessel_i0_impulse_and_triangle():
    v = np.array([0.0, 0.5, 1.0, 5.0, 20.0])
    np.testing.assert_allclose([dsp.windows.bessel_i0(t) for t in v], np.i0(v), rtol=1e-14)
    np.testing.assert_array_equal(dsp.generate.impulse(16, 3), np.eye(16)[3])
    t = np.arange(1000) / 8000
    np.testing.assert_allclose(dsp.generate.triangle(50.0, 8000, num_samples=1000),
                               ss.sawtooth(2 * np.pi * 50.0 * t, 0.5), rtol=0, atol=1e-12)


# ---- NumPy highpass helper never called

@pytest.mark.parametrize("name, cut, btype", [("highpass", 500.0, "highpass"),
                                               ("bandpass", (300.0, 3000.0), "bandpass"),
                                               ("bandstop", (300.0, 3000.0), "bandstop")])
def test_butterworth_helpers_match_scipy(name, cut, btype):
    sr = 16000
    x = noise(4000, 6)
    args = (cut,) if np.isscalar(cut) else cut
    got = getattr(dsp.filter, name)(x, *args, sr, order=4)
    ref = ss.sosfilt(ss.butter(4, cut, btype, fs=sr, output="sos"), x)
    assert rel(got, ref) < 1e-10


# ---- torch functions never called (skipped without PyTorch; the NumPy
# tests above still run)

try:
    import torch
    import mddsp.torch as tdsp
except ImportError:
    torch = tdsp = None
needs_torch = pytest.mark.skipif(torch is None, reason="could not import 'torch'")


@needs_torch
@pytest.mark.parametrize("name, cut, btype", [("highpass", 500.0, "highpass"),
                                               ("bandpass", (300.0, 3000.0), "bandpass"),
                                               ("bandstop", (300.0, 3000.0), "bandstop")])
def test_torch_butterworth_helpers_match_scipy(name, cut, btype):
    sr = 16000
    x = torch.from_numpy(np.stack([noise(4000, 7), noise(4000, 8)]))
    args = (cut,) if np.isscalar(cut) else cut
    got = getattr(tdsp, name)(x, *args, sr, order=4)
    np.testing.assert_array_equal(got.numpy(), getattr(dsp.filter, name)(x.numpy(), *args, sr, order=4))
    ref = ss.sosfilt(ss.butter(4, cut, btype, fs=sr, output="sos"), x.numpy())
    assert rel(got.numpy(), ref) < 1e-10


@needs_torch
@pytest.mark.parametrize("top_db", [80.0, None])
def test_torch_power_to_db_matches_the_numpy_api_and_the_formula(top_db):
    s = torch.from_numpy(np.abs(noise(2000, 9)).reshape(4, 500) ** 4 * 1e-3)
    got = tdsp.power_to_db(s, ref=2.0, amin=1e-10, top_db=top_db)
    np.testing.assert_array_equal(got.numpy(), dsp.audio.power_to_db(s.numpy(), 2.0, 1e-10, top_db))
    ref = 10 * np.log10(np.maximum(1e-10, s.numpy())) - 10 * np.log10(2.0)
    if top_db is not None:
        ref = np.maximum(ref, ref.max() - top_db)
    np.testing.assert_allclose(got.numpy(), ref, rtol=1e-13, atol=1e-12)
    with pytest.raises(ValueError):
        tdsp.power_to_db(s, top_db=-1.0)


@needs_torch
def test_torch_normalize_peak_matches_the_numpy_api():
    x = torch.from_numpy(np.stack([noise(1000, 10), np.zeros(1000)]))
    got = tdsp.normalize_peak(x, 0.25)
    np.testing.assert_array_equal(got.numpy(), dsp.audio.normalize_peak(x.numpy(), 0.25))
    assert float(got[0].abs().max()) == pytest.approx(0.25, rel=1e-15) and not got[1].any()


# ---- backend="auto" choosing the CUDA executor (never executed)

@pytest.fixture
def restore_fft_model():
    from mddsp import tuning
    saved = tuning._model
    yield
    tuning.set_fft_cost_model(saved)


@pytest.mark.skipif(not dsp._mddsp.cuda_built() or "cuda" not in dsp.backends.available(), reason="no CUDA")
def test_auto_backend_with_a_cuda_capable_model_gives_the_cpu_result(restore_fft_model):
    from mddsp import tuning
    model = tuning.calibrate(pool_sizes=(0,), include_cuda=True, max_log2_points=16)
    tuning.set_fft_cost_model(model)
    rng = np.random.default_rng(11)
    for n, rows in ((1000, 64), (4096, 64), (4096, 1), (1 << 14, 4)):
        x = rng.standard_normal((rows, n)) + 1j * rng.standard_normal((rows, n))
        # Every executor (serial, threads, CUDA for powers of two) is
        # bit-identical (ADR-0012); a non-power-of-two size must never be
        # sent to CUDA (it raised ValueError there).
        np.testing.assert_array_equal(dsp.fft(x, backend="auto"), dsp.fft(x))
