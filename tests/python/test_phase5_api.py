"""Phase 5 Python API: processing graph and the FFT cost model."""

import numpy as np
import pytest
import scipy.signal as ss

import mddsp as dsp


def _sos():
    return np.array([[0.0675, 0.135, 0.0675, 1.0, -1.1429, 0.4128],
                     [0.25, -0.1, 0.05, 2.0, -0.6, 0.3]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_graph_matches_scipy_chain(dtype):
    rng = np.random.default_rng(1)
    taps = rng.standard_normal(33)
    block, blocks = 128, 6
    x = rng.standard_normal(block * blocks)
    g = dsp.graph.Graph(block, dtype)
    v = g.fir(g.input(), taps, method="direct")
    v = g.clip(g.offset(g.gain(v, 0.5), 0.1), -0.8, 0.9)
    g.output(g.sos(v, _sos()))
    g.compile()
    assert g.buffer_count == 1
    got = np.concatenate([g.process(x[i * block:(i + 1) * block]) for i in range(blocks)])
    ref = ss.lfilter(taps, 1.0, x) * 0.5 + 0.1
    sos = _sos()
    ref = ss.sosfilt(sos / sos[:, 3:4], np.clip(ref, -0.8, 0.9))  # scipy needs a0 = 1
    tol = 1e-4 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(got, ref, atol=tol * np.max(np.abs(ref)), rtol=0)


def test_graph_two_inputs_outputs_profile_and_errors():
    g = dsp.graph.Graph(64, np.float64)
    a, b = g.input(), g.input()
    g.output(g.mix(a, 2.0, b, -1.0))
    g.output(g.product(a, b))
    with pytest.raises(ValueError):
        g.fir(a, [1.0], method="fast")
    g.compile()
    g.set_profiling(True)
    x, y = np.arange(64.0), np.ones(64) * 3
    m, p = g.process(x, y)
    np.testing.assert_array_equal(m, 2 * x - y)
    np.testing.assert_array_equal(p, x * y)
    prof = g.profile()
    assert [s[1] for s in prof] == [1, 1]
    with pytest.raises(ValueError):
        g.process(np.zeros(10), np.zeros(10))
    assert dsp.graph.choose_fir_method(4096, 16) == "direct"
    assert dsp.graph.choose_fir_method(4096, 1024) == "overlap_save"


@pytest.fixture
def _restore_fft_model():
    saved = dsp.tuning._model          # set_fft_cost_model below is process-wide
    yield
    dsp.tuning.set_fft_cost_model(saved)


def test_cost_model_roundtrip_and_auto_backend(_restore_fft_model):
    model = dsp.tuning.calibrate(pool_sizes=(2,), include_cuda=False, max_log2_points=14)
    assert model.executors == "cpu, threads(2)"
    text = model.serialize()
    again = dsp.tuning.load_fft_cost_model(text)
    for n, b in [(64, 1), (1024, 16), (4096, 2)]:
        assert again.choose(n, b, False, dsp._mddsp.DataLocation.host)[:2] == \
            model.choose(n, b, False, dsp._mddsp.DataLocation.host)[:2]
    with pytest.raises(ValueError):
        dsp.tuning.load_fft_cost_model("not a model")
    dsp.tuning.set_fft_cost_model(model)
    x = np.random.default_rng(2).standard_normal((32, 1024)) + 0j
    np.testing.assert_array_equal(dsp.fft(x, backend="auto"), dsp.fft(x))
    np.testing.assert_array_equal(dsp.ifft(x[0, :1000], backend="auto"), dsp.ifft(x[0, :1000]))


def test_fir_cost_model_builtin_custom_and_calibrated():
    builtin = dsp.tuning.fir_cost_model("float32")
    assert builtin.direct_per_tap > 0 and builtin.os_per_point > 0
    # A custom model: direct 1 + 0.1 K ns, overlap-save 2 + 0.01 L log2 L / B ns.
    model = dsp._mddsp.FirCostModel(1.0, 0.1, 2.0, 0.01)
    assert str(model.choose(4, 64)).endswith("direct")
    assert str(model.choose(4000, 64)).endswith("overlap_save")
    measured = dsp.tuning.calibrate_fir_cost_model("float64", blocks=(64, 512), max_taps=256)
    assert measured.direct_per_tap > 0
    g = dsp.graph.Graph(64, np.float64)
    g.set_fir_cost_model(model)
    g.output(g.fir(g.input(), np.ones(2000) / 2000))
    g.compile()
    assert "overlap-save" in g.describe()
