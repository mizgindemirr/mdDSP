"""Spectral estimation on CPU tensors: welch, periodogram, csd, coherence.

Same definitions as :mod:`mddsp.spectral` (and :func:`scipy.signal.welch`):
each returns ``(frequencies, estimate)`` with the frequency axis in place of
``dim``. No CUDA implementation.
"""

from typing import Optional, Tuple

import numpy as np
import torch

from .. import spectral as _np_spectral
from .. import _common as _c
from .. import _layout as _L
from ..windows import get_window
from . import _ops
from .interoperability import from_numpy, no_gradient, to_numpy

__all__ = ["coherence", "csd", "periodogram", "welch"]


def _w(workers):
    return _L.workers(workers)


def _window(name, window, nperseg):
    # nperseg as in mddsp.spectral: 256 for a named window, else the
    # window's length; a differing explicit value raises (Phase 9.1 audit).
    if isinstance(window, (str, tuple)):
        w = get_window(window, 256 if nperseg is None else _c.integer(nperseg, "nperseg"))
    elif isinstance(window, torch.Tensor):
        # The estimates are not differentiable, in the window either: a window
        # that requires grad was detached silently, and a CUDA window copied
        # to the host silently (Phase 9.1 audit, M14).
        no_gradient(name, window)
        _ops.require_cpu(name, window)
        w = _L.real_array(to_numpy(window), np.float64, "window")
    else:
        w = _L.real_array(window, np.float64, "window")  # complex was truncated with a ComplexWarning (Phase 9.8, SC-022)
    if w.ndim != 1 or w.size < 1:
        raise ValueError("window must be a non-empty 1-D array")
    if not isinstance(window, (str, tuple)) and nperseg is not None and _c.integer(nperseg, "nperseg") != w.size:
        raise ValueError(f"nperseg ({nperseg}) differs from the length of the window ({w.size})")
    return torch.from_numpy(np.ascontiguousarray(w))


def _single(*dtypes):
    return all(d in (torch.float32, torch.float16) for d in dtypes)


def _estimate_fake(x, window, dim, complex_out, single):
    bins = window.shape[0] // 2 + 1
    shape = list(x.shape)
    shape[dim] = bins
    d = dim % x.dim()
    moved = shape[:d] + shape[d + 1:] + [bins]
    dtype = (torch.complex64 if single else torch.complex128) if complex_out else (torch.float32 if single else torch.float64)
    return x.new_empty(moved, dtype=dtype).movedim(-1, d)


def _welch_cpu(x: torch.Tensor, window: torch.Tensor, fs: float, noverlap: int, detrend: str, scaling: str,
               dim: int, workers: int) -> torch.Tensor:
    _, p = _np_spectral.welch(to_numpy(x), fs, to_numpy(window), nperseg=window.shape[0], noverlap=noverlap,
                              detrend=None if detrend == "none" else detrend, scaling=scaling, axis=dim, workers=workers)
    return from_numpy(np.asarray(p))


def _welch_fake(x, window, fs, noverlap, detrend, scaling, dim, workers):
    return _estimate_fake(x, window, dim, False, _single(x.dtype))


_welch_op = _ops.define("welch", _welch_cpu, _welch_fake)


def _cross_cpu(x: torch.Tensor, y: torch.Tensor, window: torch.Tensor, fs: float, noverlap: int, detrend: str,
               scaling: str, coherence: bool, dim: int, workers: int) -> torch.Tensor:
    d = None if detrend == "none" else detrend
    if coherence:
        _, p = _np_spectral.coherence(to_numpy(x), to_numpy(y), fs, to_numpy(window), nperseg=window.shape[0],
                                      noverlap=noverlap, detrend=d, axis=dim, workers=workers)
    else:
        _, p = _np_spectral.csd(to_numpy(x), to_numpy(y), fs, to_numpy(window), nperseg=window.shape[0],
                                noverlap=noverlap, detrend=d, scaling=scaling, axis=dim, workers=workers)
    return from_numpy(np.asarray(p))


def _cross_fake(x, y, window, fs, noverlap, detrend, scaling, coherence, dim, workers):
    return _estimate_fake(x, window, dim, not coherence, _single(x.dtype, y.dtype))


_cross_op = _ops.define("cross_spectrum", _cross_cpu, _cross_fake)


def _prep(name, x, window, nperseg, noverlap, detrend, *others):
    no_gradient(name, x, *others)
    _ops.require_cpu(name, x, *others)
    if x.is_complex():
        raise TypeError(f"{name} needs real input")
    w = _window(name, window, nperseg)
    ov = w.shape[0] // 2 if noverlap is None else _c.integer(noverlap, "noverlap")
    det = "none" if detrend in (False, None, "none") else detrend
    if det not in ("none", "constant"):
        raise ValueError(f"detrend must be 'constant' or False, got {detrend!r}")
    return w, ov, det


def _freqs(n, fs, dtype):
    # Same values as the NumPy API (float64), whatever the estimate's dtype.
    return torch.arange(n // 2 + 1, dtype=torch.float64, device="cpu") * (fs / n)


@_ops.tensor_args('x')
def welch(x: torch.Tensor, fs: float = 1.0, window="hann", nperseg: Optional[int] = None, noverlap: Optional[int] = None,
          detrend="constant", scaling: str = "density", dim: int = -1,
          workers: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Welch power spectral density of every signal along ``dim``."""
    w, ov, det = _prep("welch", x, window, nperseg, noverlap, detrend)
    if scaling not in ("density", "spectrum"):
        raise ValueError(f"scaling must be 'density' or 'spectrum', got {scaling!r}")
    return _freqs(w.shape[0], fs, x.dtype), _welch_op(x, w, float(fs), ov, det, scaling, dim, _w(workers))


@_ops.tensor_args('x')
def periodogram(x: torch.Tensor, fs: float = 1.0, window="boxcar", detrend="constant", scaling: str = "density",
                dim: int = -1, workers: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-segment estimate over the whole signal along ``dim``."""
    return welch(x, fs, window, nperseg=x.shape[dim], noverlap=0, detrend=detrend, scaling=scaling, dim=dim,
                 workers=workers)


@_ops.tensor_args('x', 'y')
def csd(x: torch.Tensor, y: torch.Tensor, fs: float = 1.0, window="hann", nperseg: Optional[int] = None,
        noverlap: Optional[int] = None, detrend="constant", scaling: str = "density", dim: int = -1,
        workers: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cross-spectral density of every pair of signals along ``dim`` (complex)."""
    w, ov, det = _prep("csd", x, window, nperseg, noverlap, detrend, y)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    return _freqs(w.shape[0], fs, x.dtype), _cross_op(x, y, w, float(fs), ov, det, scaling, False, dim, _w(workers))


@_ops.tensor_args('x', 'y')
def coherence(x: torch.Tensor, y: torch.Tensor, fs: float = 1.0, window="hann", nperseg: Optional[int] = None,
              noverlap: Optional[int] = None, detrend="constant", dim: int = -1,
              workers: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Magnitude-squared coherence of every pair of signals along ``dim``."""
    w, ov, det = _prep("coherence", x, window, nperseg, noverlap, detrend, y)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    return _freqs(w.shape[0], fs, x.dtype), _cross_op(x, y, w, float(fs), ov, det, "density", True, dim, _w(workers))
