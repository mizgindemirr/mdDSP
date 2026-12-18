"""Spectral estimation: periodogram, Welch, cross-spectral density, coherence.

Signatures and defaults follow :mod:`scipy.signal` (``window="hann"``,
``nperseg`` 256 for a named window and the window's length for an array,
``noverlap=nperseg//2``, ``detrend="constant"``,
``scaling="density"``, one-sided output, mean averaging). Differences:
``nperseg`` must not exceed the signal length (SciPy silently shortens it),
only ``"constant"`` and ``False`` detrending are
available, and complex input is rejected. All functions return
``(frequencies, estimate)``.
"""

from __future__ import annotations

import numpy as np

from . import _common as c
from . import _layout as L
from . import _mddsp as _ext
from .windows import get_window

__all__ = ["coherence", "csd", "periodogram", "welch"]

_SCALING = {"density": _ext.Scaling.density, "spectrum": _ext.Scaling.spectrum}


def _detrend(value):
    if value in (False, None, "none"):
        return _ext.Detrend.none
    if value == "constant":
        return _ext.Detrend.constant
    raise ValueError(f"detrend must be 'constant' or False, got {value!r}")


def _scaling(value):
    try:
        return _SCALING[value]
    except KeyError:
        raise ValueError(f"scaling must be 'density' or 'spectrum', got {value!r}") from None


def _window(window, nperseg, dtype):
    """As SciPy: ``nperseg`` defaults to 256 for a named window and to the
    length of an array window; an explicit ``nperseg`` that differs from an
    array window's length raises (it was silently ignored, Phase 9.1 audit
    L30)."""
    if isinstance(window, (str, tuple)):
        w = get_window(window, 256 if nperseg is None else c.integer(nperseg, "nperseg"))
    else:
        w = L.real_array(window, np.float64, "window")
        if w.ndim != 1:
            raise ValueError("window must be 1-D")
        if nperseg is not None and c.integer(nperseg, "nperseg") != w.size:
            raise ValueError(f"nperseg ({nperseg}) differs from the length of the window ({w.size})")
    if w.size < 1:
        raise ValueError("nperseg must be positive")
    return L.ascontiguousarray(w, dtype=dtype)


def _overlap(noverlap, n) -> int:
    """0 <= noverlap < nperseg; a negative value gave a TypeError from the
    binding (Phase 9.1 audit, L30)."""
    ov = n // 2 if noverlap is None else c.integer(noverlap, "noverlap")
    if not 0 <= ov < n:
        raise ValueError(f"noverlap must be in [0, nperseg) = [0, {n}), got {ov}")
    return ov


def _freqs(n, fs):
    return np.arange(n // 2 + 1) * (fs / n)


def _rows_inputs(arrays, axis):
    arrs = [L.as_array(a) for a in arrays]
    dtype = c.real_dtype(*(a.dtype for a in arrs))
    if len(arrs) == 2 and arrs[0].shape != arrs[1].shape:
        raise ValueError("x and y must have the same shape")
    out = [L.as_rows(a, axis, dtype) for a in arrs]
    return out, dtype


def welch(x, fs: float = 1.0, window="hann", nperseg: int | None = None, noverlap: int | None = None,
          detrend="constant", scaling: str = "density", axis: int = -1, workers: int | None = None):
    """Power spectral density by Welch's method of averaged modified periodograms,
    for every signal along ``axis``. Returns (frequencies, Pxx) with the
    frequency axis in place of ``axis``. float32 input gives float32 output
    (segment sums accumulated in double)."""
    ((rows, lead, n),), dtype = _rows_inputs([x], axis)
    w = _window(window, nperseg, dtype)
    ov = _overlap(noverlap, w.size)
    out_rows, result = L.output_rows(lead, w.size // 2 + 1, dtype, None, axis)
    getattr(_ext, f"rows_welch_{c.suffix(dtype)}")(rows, w, ov, float(fs), _detrend(detrend), _scaling(scaling),
                                                   out_rows, L.workers(workers))
    return _freqs(w.size, fs), L.restore(result, axis)


def csd(x, y, fs: float = 1.0, window="hann", nperseg: int | None = None, noverlap: int | None = None,
        detrend="constant", scaling: str = "density", axis: int = -1, workers: int | None = None):
    """Cross-spectral density conj(X) Y averaged over Welch segments, for every
    pair of signals along ``axis``."""
    ((xr, lead, n), (yr, _, _)), dtype = _rows_inputs([x, y], axis)
    w = _window(window, nperseg, dtype)
    ov = _overlap(noverlap, w.size)
    out_rows, result = L.output_rows(lead, w.size // 2 + 1, c.complex_dtype(dtype), None, axis)
    getattr(_ext, f"rows_csd_{c.suffix(dtype)}")(xr, yr, w, ov, float(fs), _detrend(detrend), _scaling(scaling),
                                                 out_rows, L.workers(workers))
    return _freqs(w.size, fs), L.restore(result, axis)


def coherence(x, y, fs: float = 1.0, window="hann", nperseg: int | None = None, noverlap: int | None = None,
              detrend="constant", axis: int = -1, workers: int | None = None):
    """Magnitude-squared coherence ``|Pxy|^2 / (Pxx Pyy)`` in [0, 1] for every
    pair of signals along ``axis``; NaN where it is undefined (a bin without
    power in x or y, or non-finite input), as SciPy."""
    ((xr, lead, n), (yr, _, _)), dtype = _rows_inputs([x, y], axis)
    w = _window(window, nperseg, dtype)
    ov = _overlap(noverlap, w.size)
    out_rows, result = L.output_rows(lead, w.size // 2 + 1, dtype, None, axis)
    getattr(_ext, f"rows_coherence_{c.suffix(dtype)}")(xr, yr, w, ov, float(fs), _detrend(detrend), out_rows,
                                                       L.workers(workers))
    return _freqs(w.size, fs), L.restore(result, axis)


def periodogram(x, fs: float = 1.0, window="boxcar", detrend="constant", scaling: str = "density",
                axis: int = -1, workers: int | None = None):
    """Single-segment estimate over the whole signal, for every signal along ``axis``."""
    a = L.as_array(x)
    if a.ndim == 0:
        raise ValueError("expected an array with at least one dimension")
    return welch(a, fs=fs, window=window, nperseg=L.axis_length(a, axis), noverlap=0, detrend=detrend, scaling=scaling,
                 axis=axis, workers=workers)
