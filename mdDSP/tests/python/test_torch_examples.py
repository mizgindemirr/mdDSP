"""The PyTorch pipeline examples run end to end (small scale) and learn
something; `import mddsp` stays independent of PyTorch."""

import importlib.util
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_import_mddsp_does_not_import_torch():
    code = "import sys, mddsp; mddsp.fft([1, 2, 3]); print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


torch = pytest.importorskip("torch")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / "python" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_audio_classification_example():
    r = _load("torch_audio_classification").main(scale=0.2, epochs=6, verbose=False)
    assert r["accuracy"] > 0.6 and r["feature_shape"][1:] == (21, 97)


def test_imu_classification_example():
    r = _load("torch_imu_classification").main(scale=0.34, epochs=60, verbose=False)
    assert r["accuracy"] > 0.6 and r["stream_accuracy"] > 0.6


def test_vibration_anomaly_example():
    r = _load("torch_vibration_anomaly").main(scale=0.3, epochs=200, verbose=False)
    assert r["auc"] > 0.7
