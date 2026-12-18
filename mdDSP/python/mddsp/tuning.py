"""Measured cost model for choosing where FFTs run (ADR-0016).

``fft(..., backend="auto")`` asks the process-wide model which executor
(one CPU thread, a thread pool, or CUDA) is fastest for the size, batch and
precision. The model is calibrated on first use (a few seconds) unless one
is installed with :func:`set_fft_cost_model`; :func:`calibrate` and
``model.serialize()`` / :func:`load_fft_cost_model` allow caching it between
processes. All executors give bit-identical results.
"""

from __future__ import annotations

import threading

from . import _common as c
from . import _mddsp as _ext

__all__ = ["calibrate", "calibrate_fir_cost_model", "fft_cost_model", "fir_cost_model", "load_fft_cost_model",
           "set_fft_cost_model"]

_lock = threading.Lock()
_model = None


def calibrate(pool_sizes=(4, 0), include_cuda: bool = True, max_log2_points: int = 22):
    """Measures this machine and returns a new ``FftCostModel``.

    ``pool_sizes``: thread-pool sizes to consider (0 = all hardware threads).
    ``max_log2_points``: log2 of the largest N * batch measured, 6 to 28
    (``ValueError`` otherwise).
    """
    return _ext.FftCostModel.calibrate(list(pool_sizes), bool(include_cuda), int(max_log2_points))


def fft_cost_model():
    """The process-wide model, calibrated on first use."""
    global _model
    with _lock:
        if _model is None:
            _model = calibrate()
        return _model


def set_fft_cost_model(model) -> None:
    """Installs ``model`` (an ``FftCostModel``) as the process-wide model."""
    global _model
    with _lock:
        _model = model


def load_fft_cost_model(text: str):
    """Rebuilds a model from ``model.serialize()`` output."""
    return _ext.FftCostModel.deserialize(text)


def fir_cost_model(dtype="float32"):
    """The built-in FIR method cost model (fitted on the reference machine):
    ``direct_ns(taps)``, ``overlap_save_ns(taps, block)``, ``choose(taps, block)``."""
    import numpy as np
    return _ext.builtin_fir_cost_model(np.dtype(dtype) == np.float64)


def calibrate_fir_cost_model(dtype="float32", blocks=(16, 64, 256, 1024, 4096), max_taps=4096):
    """Measures direct form and overlap-save on this machine (1-3 s) and fits
    the model, for :meth:`mddsp.graph.Graph.set_fir_cost_model`. Opt-in: a
    graph using it may produce different last bits on different machines."""
    import numpy as np
    return _ext.calibrate_fir_cost_model(np.dtype(dtype) == np.float64, [int(b) for b in blocks], c.integer(max_taps, "max_taps"))
