"""The code shown in docs/guide runs as written (keeps the guides honest)."""

import numpy as np
import pytest

import mddsp as dsp


def test_quickstart():
    fs = 48_000
    x = dsp.generate.sine(frequency=1000, sample_rate=fs, duration=1.0)
    X = dsp.fft(x.astype(complex))
    assert np.argmax(np.abs(X[: fs // 2])) == 1000
    P = np.abs(dsp.rfft(x)) ** 2
    assert np.argmax(P) == 1000
    f, psd = dsp.spectral.welch(x, fs=fs, nperseg=1024)
    assert abs(f[np.argmax(psd)] - 1000) <= fs / 1024
    sos = dsp.filter.butter(4, 2000, btype="low", fs=fs, output="sos")
    y = dsp.filter.sosfilt(sos, x)
    assert y.shape == x.shape
    mfcc = dsp.audio.mfcc(x, sample_rate=fs, n_mfcc=40)
    assert mfcc.shape[1] == 40  # (frames, coefficients)
    plan = dsp.FftPlan(4096, dtype=np.complex64)
    batch = np.ones((8, 4096), np.complex64)
    np.testing.assert_array_equal(dsp.fft(batch, workers=-1), dsp.fft(batch))
    assert plan.size == 4096


def test_graph_guide():
    rng = np.random.default_rng(0)
    taps = rng.standard_normal(64) / 8
    sos = dsp.filter.butter(2, 0.2, output="sos")
    envelope_sos = dsp.filter.butter(1, 0.01, output="sos")
    g = dsp.graph.Graph(256, np.float32)
    x = g.input()
    wet = g.clip(g.gain(g.sos(g.fir(x, taps), sos), 0.8), -1.0, 1.0)
    env = g.offset(g.sos(g.square(g.abs(x)), envelope_sos), 1e-6)
    g.output(g.mix(g.product(wet, env), 0.7, x, 0.3))
    g.compile()
    assert "product" in g.describe()
    y = g.process(rng.standard_normal(256).astype(np.float32))
    assert y.shape == (256,) and np.all(np.isfinite(y))


@pytest.mark.skipif("cuda" not in dsp.backends.available(), reason="no CUDA backend or device")
def test_backends_guide_cuda():
    big = np.ones(1 << 16, complex)
    np.testing.assert_array_equal(dsp.fft(big, backend="cuda"), dsp.fft(big))


def test_every_public_python_name_is_documented():
    import inspect

    missing = []
    modules = [dsp.transforms, dsp.windows, dsp.convolution, dsp.filter, dsp.spectral, dsp.generate, dsp.audio,
               dsp.adaptive, dsp.graph, dsp.backends, dsp.tuning]
    for mod in modules:
        names = getattr(mod, "__all__", [n for n in dir(mod) if not n.startswith("_")])
        for name in names:
            obj = getattr(mod, name)
            if (inspect.isfunction(obj) or inspect.isclass(obj)) and obj.__module__ == mod.__name__:
                if not (obj.__doc__ or "").strip():
                    missing.append(f"{mod.__name__}.{name}")
    assert not missing, missing


def test_readme_example():
    signal = dsp.generate.sine(frequency=1000, sample_rate=16000, duration=3.0)
    spectrum = dsp.fft(signal)
    filtered = dsp.filter.lowpass(signal, cutoff=3000, sample_rate=16000)
    features = dsp.audio.mfcc(filtered, sample_rate=16000, n_mfcc=40)
    assert spectrum.shape == signal.shape and features.shape[1] == 40


def test_arrays_guide():
    signals = np.random.default_rng(0).standard_normal((32, 6, 16000)).astype(np.float32)
    spectra = dsp.fft(signals, axis=-1)
    filtered = dsp.filter.lowpass(signals, cutoff=3000, sample_rate=16000, axis=-1)
    mfcc = dsp.audio.mfcc(filtered, sample_rate=16000, n_mfcc=40, axis=-1)
    assert spectra.shape == (32, 6, 16000) and spectra.dtype == np.complex64
    assert filtered.dtype == np.float32
    assert mfcc.shape[:2] == (32, 6) and mfcc.shape[-1] == 40 and mfcc.dtype == np.float32
    # would_copy table
    x = signals
    n = x.shape[-1]
    assert not dsp.would_copy(x)
    assert not dsp.would_copy(x[:, :, 10:-10])
    assert not dsp.would_copy(x.reshape(-1, n)[::2])
    assert dsp.would_copy(x[::2])
    assert dsp.would_copy(x[..., ::2])
    assert dsp.would_copy(x, axis=0)
    assert dsp.would_copy(x[::-1])
    # multichannel streaming
    sos = dsp.filter.butter(4, 50, fs=1000)
    f = dsp.filter.SosFilter(sos, np.float32, channels=9)
    blocks_of_shape_9_by_10 = np.split(np.ones((9, 100), np.float32), 10, axis=1)
    for block in blocks_of_shape_9_by_10:
        y = f.process(block)
    assert y.shape == (9, 10)
    assert f.process(np.ones((10, 9), np.float32), axis=0).shape == (10, 9)
