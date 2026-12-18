"""Adaptive filters (LMS, NLMS, RLS), Kalman filtering, Wiener and linear prediction.

LMS/NLMS/RLS objects keep their weights and delay line between ``process``
calls, so a stream can be processed in blocks. ``process(x, d)`` returns
``(y, e)``: the filter output and the error d - y. Adaptive noise cancellation
(reference noise as x, primary as d: e is the cleaned signal) and acoustic echo
cancellation (far-end signal as x, microphone as d: e is the echo-free signal)
are configurations of these filters (docs/mathematics/adaptive-filters.md).
All computations are in double precision.
"""

from __future__ import annotations

import numpy as np

from . import _common as c
from . import _layout as L
from . import _mddsp as _ext

__all__ = ["KalmanFilter", "LmsFilter", "NlmsFilter", "RlsFilter", "levinson_durbin", "lpc", "wiener_fir"]


class _Adaptive:
    """One thread at a time per object: a concurrent ``process`` raises
    RuntimeError (the state is updated without the GIL)."""

    def process(self, x, d):
        xs, ds = L.real_array(x, np.float64, "x"), L.real_array(d, np.float64, "d")
        with self._busy:
            return self._f.process(xs, ds)

    @property
    def weights(self) -> np.ndarray:
        with self._busy:  # copied while process() updated them (Phase 9.8, SC-023)
            return self._f.weights

    def reset(self):
        with self._busy:
            self._f.reset()


class LmsFilter(_Adaptive):
    """w += mu e x_n; converges in the mean for 0 < mu < 2/(taps * input power)."""

    def __init__(self, taps: int, mu: float):
        self._f = _ext.make_lms(c.integer(taps, "taps"), float(mu))
        self._busy = L.Exclusive(type(self).__name__)


class NlmsFilter(_Adaptive):
    """w += mu e x_n / (eps + ||x_n||^2); stable for 0 < mu < 2."""

    def __init__(self, taps: int, mu: float = 0.5, eps: float = 1e-6):
        self._f = _ext.make_nlms(c.integer(taps, "taps"), float(mu), float(eps))
        self._busy = L.Exclusive(type(self).__name__)


class RlsFilter(_Adaptive):
    """Exponentially weighted recursive least squares; O(taps^2) per sample."""

    def __init__(self, taps: int, forgetting: float = 0.999, delta: float = 1e-2):
        self._f = _ext.make_rls(c.integer(taps, "taps"), float(forgetting), float(delta))
        self._busy = L.Exclusive(type(self).__name__)


class KalmanFilter:
    """Linear Kalman filter. Set ``F, H, Q, R`` (2-D arrays) and the initial
    ``x, P``; then call :meth:`predict` and :meth:`update` alternately.
    The covariance update uses the Joseph form."""

    def __init__(self, states: int, measurements: int):
        self._k = _ext.KalmanFilter(c.integer(states, "states"), c.integer(measurements, "measurements"))
        self._n, self._m = c.integer(states, "states"), c.integer(measurements, "measurements")

    def _get(self, name, shape):
        # A copy of the C++ state, made read-only: element assignment such as
        # ``kf.x[0] = 1`` used to change only this copy and was lost silently
        # (Phase 9.1 audit, M17). Assign whole matrices (``kf.x = ...``).
        a = np.array(getattr(self._k, name)).reshape(shape)
        a.flags.writeable = False
        return a

    def _set(self, name, value, shape):
        v = L.real_array(value, np.float64, name)
        if v.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {v.shape}")
        setattr(self._k, name, v.ravel().tolist())

    F = property(lambda s: s._get("F", (s._n, s._n)), lambda s, v: s._set("F", v, (s._n, s._n)))
    H = property(lambda s: s._get("H", (s._m, s._n)), lambda s, v: s._set("H", v, (s._m, s._n)))
    Q = property(lambda s: s._get("Q", (s._n, s._n)), lambda s, v: s._set("Q", v, (s._n, s._n)))
    R = property(lambda s: s._get("R", (s._m, s._m)), lambda s, v: s._set("R", v, (s._m, s._m)))
    x = property(lambda s: s._get("x", (s._n,)), lambda s, v: s._set("x", v, (s._n,)))
    P = property(lambda s: s._get("P", (s._n, s._n)), lambda s, v: s._set("P", v, (s._n, s._n)))

    def predict(self):
        self._k.predict()

    def reset(self):
        """State of a new filter: x = 0, P = I (F, H, Q, R are kept)."""
        self._k.reset()

    def update(self, z) -> np.ndarray:
        """Applies measurement ``z``; returns the innovation z - H x (before the update)."""
        return self._k.update(L.real_array(z, np.float64, "z").ravel())


def levinson_durbin(r, order: int):
    """Prediction-error filter a (a[0] = 1), reflection coefficients and final
    error power from autocorrelation r[0..order]."""
    return _ext.levinson_durbin(L.real_array(r, np.float64, "r"), c.integer(order, "order"))


def lpc(x, order: int):
    """Linear prediction (autocorrelation method): (a, reflection, error)."""
    return _ext.lpc(L.real_array(x, np.float64, "x"), c.integer(order, "order"))


def wiener_fir(x, d, taps: int) -> np.ndarray:
    """FIR Wiener filter estimating d from x (Toeplitz normal equations with
    biased correlation estimates, solved by the Levinson recursion)."""
    return _ext.wiener_fir(L.real_array(x, np.float64, "x"), L.real_array(d, np.float64, "d"), c.integer(taps, "taps"))
