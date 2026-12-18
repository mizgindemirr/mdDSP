"""Linear and circular convolution and cross-correlation of real 1-D signals.

``mode`` follows :func:`scipy.signal.convolve`: ``"full"`` (length
Na + Nb - 1), ``"same"`` (centred, length Na) or ``"valid"`` (only fully
overlapping positions). ``method`` is ``"auto"``, ``"direct"`` or ``"fft"``;
``"auto"`` uses a cost model calibrated by measurement
(:func:`choose_method` reports its decision).
"""

from __future__ import annotations

import numpy as np

from . import _common as c
from . import _layout as L
from . import _mddsp as _ext

__all__ = ["choose_method", "circular_convolve", "convolve", "correlate"]

_METHODS = {
    "auto": _ext.ConvolutionMethod.automatic,
    "direct": _ext.ConvolutionMethod.direct,
    "fft": _ext.ConvolutionMethod.fft,
}


def _method(method: str):
    try:
        return _METHODS[method]
    except KeyError:
        raise ValueError(f"method must be one of {sorted(_METHODS)}, got {method!r}") from None


def _inputs(a, b):
    a = L.asarray(a)
    b = L.asarray(b)
    dtype = c.real_dtype(a.dtype, b.dtype)
    a = c.real_1d(a, "a", dtype)
    b = c.real_1d(b, "b", dtype)
    if a.size == 0 or b.size == 0:
        raise ValueError("inputs must not be empty")
    return a, b, c.suffix(dtype)


def _crop(full: np.ndarray, na: int, nb: int, mode: str) -> np.ndarray:
    """Crops the last axis of the full result (a contiguous copy for 'same'
    and 'valid', so the full buffer is not kept alive)."""
    if mode == "full":
        return full
    if mode == "same":
        start = (nb - 1) // 2
        return L.ascontiguousarray(full[..., start : start + na])
    if mode == "valid":
        # The samples computed without zero padding, |na - nb| + 1 of them,
        # whichever input is longer (SciPy swaps the inputs; this used to
        # raise for na < nb, Phase 9.1 audit L30).
        return L.ascontiguousarray(full[..., min(na, nb) - 1 : max(na, nb)])
    raise ValueError(f"mode must be 'full', 'same' or 'valid', got {mode!r}")


def _rows_conv(a, b, mode, method, axis, workers, correlate_):
    if mode not in ("full", "same", "valid"):
        raise ValueError(f"mode must be 'full', 'same' or 'valid', got {mode!r}")
    arr = L.as_array(a)
    kernel = L.asarray(b)
    if kernel.ndim != 1:
        raise ValueError("b must be a 1-D kernel (it is applied to every signal of a along axis)")
    dtype = c.real_dtype(arr.dtype, kernel.dtype)
    rows, lead, na = L.as_rows(arr, axis, dtype, "a")
    kernel = c.real_1d(kernel, "b", dtype)
    if na == 0 or kernel.size == 0:
        raise ValueError("inputs must not be empty")
    full_rows, full = L.output_rows(lead, na + kernel.size - 1, dtype, None, axis)
    getattr(_ext, f"rows_convolve_{c.suffix(dtype)}")(rows, kernel, full_rows, _method(method), correlate_,
                                                      L.workers(workers))
    return L.restore(_crop(full, na, kernel.size, mode), axis)


def convolve(a, b, mode: str = "full", method: str = "auto", axis: int = -1, workers: int | None = None) -> np.ndarray:
    """Linear convolution (a * b)[k] = sum_i a[i] b[k - i] of every signal of
    ``a`` along ``axis`` with the 1-D kernel ``b``. float32 inputs stay float32."""
    return _rows_conv(a, b, mode, method, axis, workers, False)


def correlate(a, b, mode: str = "full", method: str = "auto", axis: int = -1, workers: int | None = None) -> np.ndarray:
    """Cross-correlation as :func:`scipy.signal.correlate` of every signal of
    ``a`` along ``axis`` with the 1-D sequence ``b``:
    z[k] = sum_n a[n + k - (Nb - 1)] b[n]; zero lag at index Nb - 1 in "full" mode.
    """
    return _rows_conv(a, b, mode, method, axis, workers, True)


def circular_convolve(a, b, method: str = "auto") -> np.ndarray:
    """Circular convolution of two sequences of equal length N."""
    a, b, s = _inputs(a, b)
    if a.size != b.size:
        raise ValueError("circular convolution needs inputs of equal length")
    return getattr(_ext, f"circular_convolve_{s}")(a, b, _method(method))


def choose_method(na: int, nb: int) -> str:
    """The method ``"auto"`` selects for inputs of these lengths."""
    m = _ext.choose_convolution_method(c.integer(na, "na"), c.integer(nb, "nb"))
    return "fft" if m == _ext.ConvolutionMethod.fft else "direct"
