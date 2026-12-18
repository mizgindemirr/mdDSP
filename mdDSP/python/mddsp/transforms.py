"""Fourier transforms and the short-time Fourier transform.

Conventions match :mod:`numpy.fft`: the forward transform uses
``exp(-2j*pi*n*k/N)`` and ``norm`` selects the scaling ("backward": inverse
scaled by 1/N; "ortho": both by 1/sqrt(N); "forward": forward by 1/N).

Any length is supported: powers of two use radix 2, lengths whose prime
factors are at most 13 a mixed-radix algorithm, and all other lengths
Bluestein's algorithm (which allocates a workspace per call).

Precision follows the input: float16/float32/complex64 input is transformed in
single precision; other numeric input in double precision. ``fft``, ``ifft``,
``rfft`` and ``irfft`` transform along one axis of an N-D array (the last by
default), all rows with one plan; C-contiguous inputs of the working dtype are
not copied when transforming along the last axis.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np

from . import _common as c
from . import _layout as L
from . import _mddsp as _ext
from .windows import get_window

__all__ = ["FftPlan", "RealFftPlan", "dct", "dft", "fft", "goertzel", "hilbert", "idct", "idft", "ifft", "irfft",
           "istft", "rfft", "rfftfreq", "stft"]

_TRAVERSALS = {
    "iterative": _ext.FftTraversal.iterative,
    "recursive": _ext.FftTraversal.recursive,
}


# Plans are immutable and thread-safe, so they can be shared. Like SciPy's
# pocketfft plan cache, the most recently used plans are kept (building one
# costs about as much as a few transforms of the same size).
_PLAN_CACHE_SIZE = 16


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _complex_plan(n: int, dtype: np.dtype, traversal=_ext.FftTraversal.iterative):
    return (_ext.FftPlanC64 if dtype == c.SINGLE_COMPLEX else _ext.FftPlanC128)(n, traversal)


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _real_plan(n: int, dtype: np.dtype):
    # Cached like the complex plans (Phase 9: a 48000-point plan costs 0.43 ms,
    # 5 % of a 32-row transform, and was rebuilt on every call).
    return (_ext.RealFftPlanF32 if dtype == np.float32 else _ext.RealFftPlanF64)(n)


def _last_axis(a: np.ndarray, axis: int) -> bool:
    return axis == -1 or axis == a.ndim - 1


def _prepare(a: np.ndarray, axis: int, dtype: np.dtype) -> np.ndarray:
    """Contiguous array of `dtype` with the transform axis last."""
    if a.ndim == 0:
        raise ValueError("expected an array with at least one dimension")
    if not -a.ndim <= axis < a.ndim:
        raise ValueError(f"axis {axis} is out of bounds for an array of dimension {a.ndim}")
    if a.shape[axis] == 0:
        raise ValueError("input is empty along the transform axis")
    if not _last_axis(a, axis):
        a = np.moveaxis(a, axis, -1)
    elif a.dtype is dtype and a.flags.c_contiguous:
        return a
    return L.ascontiguousarray(a, dtype=dtype)


def _restore(out: np.ndarray, axis: int) -> np.ndarray:
    return out if _last_axis(out, axis) else np.moveaxis(out, -1, axis)


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _cuda_plan(n: int, dtype: np.dtype):
    return (_ext.CudaFftPlanC64 if dtype == c.SINGLE_COMPLEX else _ext.CudaFftPlanC128)(n)


_BACKENDS = ("cpu", "cuda", "auto")


def _backend(backend) -> str:
    b = "cpu" if backend is None else str(backend).lower()
    if b not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
    if b == "cuda" and not _ext.cuda_available():
        raise RuntimeError("backend='cuda': " + ("no usable CUDA device" if _ext.cuda_built()
                                                 else "mdDSP was built without the CUDA backend"))
    return b


def _workers(workers) -> int:
    return L.workers(workers)


# Below this many samples per call, waking the thread pool costs more than it
# saves: measured on the development machine, dispatching to 24 threads adds
# ~35 us, and rfft of 8 x 4096 float32 samples takes 50 us on one thread
# (Phase 9 report, section on the RFFT). Smaller calls run on the calling
# thread whatever `workers` says; results do not depend on it.
_PARALLEL_MIN_SAMPLES = 32768


def _row_workers(workers, rows: int, n: int) -> int:
    w = _workers(workers)
    return 1 if w == 1 or rows < 2 or rows * n < _PARALLEL_MIN_SAMPLES else w


def _user_out(out, shape_last, dtype, axis):
    """The caller's `out` with the transform axis last, written in place:
    it must have the result's shape and dtype and be C-contiguous along the
    moved axes (never replaced by a copy)."""
    if not isinstance(out, np.ndarray) or out.dtype != dtype:
        raise TypeError(f"out must be a numpy array of dtype {np.dtype(dtype).name}")
    if not out.flags.writeable:
        raise ValueError("out is read-only")
    o = out if _last_axis(out, axis) else np.moveaxis(out, axis, -1)
    if o.shape != shape_last:
        expected = shape_last if _last_axis(out, axis) else L._moved_back(shape_last, axis)
        raise ValueError(f"out must have shape {expected}, got {out.shape}")
    if not o.flags.c_contiguous:
        raise ValueError("out must be contiguous along the transform axis and the other axes in C order "
                         "(it cannot be written in place otherwise)")
    return o


def _complex_transform(x, norm, axis, direction, workers, backend, out=None) -> np.ndarray:
    a = L.as_array(x)
    dtype = c.complex_dtype(a.dtype)
    a = _prepare(a, axis, dtype)
    n = a.shape[-1]
    user_out = out
    out = np.empty_like(a) if user_out is None else _user_out(user_out, a.shape, dtype, axis)
    b = _backend(backend)
    if b == "auto" and a.size == 0:
        b = "cpu"
    if b == "auto":
        from .tuning import fft_cost_model
        rows = a.size // n if n else 0
        executor, threads, _ = fft_cost_model().choose(n, max(rows, 1), dtype == np.complex128,
                                                       _ext.DataLocation.host)
        if executor == _ext.FftExecutor.cuda:
            b = "cuda"
        else:
            b = "cpu"
            workers = threads if executor == _ext.FftExecutor.cpu_threads else 1
    if b == "cuda":
        if n == 0 or n & (n - 1):
            raise ValueError(f"backend='cuda' supports power-of-two lengths only, got {n}")
        if out.size:
            _cuda_plan(n, dtype).execute(a, out, direction, c.norm(norm))
        return user_out if user_out is not None else _restore(out, axis)
    # Same cache key as FftPlan(n) (positional and default traversal were two
    # keys, so the same plan was built twice; Phase 9.1 audit).
    _complex_plan(n, dtype, _ext.FftTraversal.iterative).execute(a, out, direction, c.norm(norm), _workers(workers))
    return user_out if user_out is not None else _restore(out, axis)


def fft(x, norm: str | None = "backward", axis: int = -1, workers: int | None = None,
        backend: str | None = None, out: np.ndarray | None = None) -> np.ndarray:
    """Discrete Fourier transform along ``axis`` (any length, O(N log N)).

    ``workers`` (default 1; -1 for all hardware threads) splits batches of
    rows between threads, or a single large power-of-two transform (N >= 2^15)
    into parallel parts. ``backend`` is ``"cpu"`` (default) or ``"cuda"``
    (power-of-two lengths; data is copied to the GPU and back on every call)
    or ``"auto"``: the executor (CPU thread count or CUDA) predicted fastest by
    the measured cost model of :mod:`mddsp.tuning` (overrides ``workers``).
    Results are bit-identical for any number of workers and either backend.
    The 16 most recently used plans are cached. ``out`` (result shape,
    complex64/complex128, contiguous along ``axis``) is written and returned
    instead of a new array; ``out`` may be ``x`` itself when ``x`` already has
    the result dtype.
    """
    return _complex_transform(x, norm, axis, _ext.Direction.forward, workers, backend, out)


def ifft(x, norm: str | None = "backward", axis: int = -1, workers: int | None = None,
         backend: str | None = None, out: np.ndarray | None = None) -> np.ndarray:
    """Inverse of :func:`fft` (same ``out`` rules)."""
    return _complex_transform(x, norm, axis, _ext.Direction.inverse, workers, backend, out)


def rfft(x, norm: str | None = "backward", axis: int = -1, workers: int | None = None,
         out: np.ndarray | None = None) -> np.ndarray:
    """FFT of real input: bins 0..N//2 along ``axis`` (any length).

    Even lengths use a half-length complex FFT, about half the work of :func:`fft`.
    Complex input is rejected rather than silently discarding imaginary parts.
    ``workers`` splits the rows between threads (results do not depend on
    it); ``out`` (result shape, complex, contiguous along ``axis``) is
    written and returned instead of a new array.
    """
    a = L.as_array(x)
    dtype = c.real_dtype(a.dtype)
    a = _prepare(a, axis, dtype)
    n = a.shape[-1]
    plan = _real_plan(n, np.dtype(dtype))
    ctype = c.SINGLE_COMPLEX if dtype == np.float32 else c.DOUBLE_COMPLEX
    shape = a.shape[:-1] + (n // 2 + 1,)
    dst = np.empty(shape, dtype=ctype) if out is None else _user_out(out, shape, ctype, axis)
    rows = a.reshape(-1, n)
    getattr(_ext, f"rows_rfft_{c.suffix(dtype)}")(plan, rows, dst.reshape(-1, n // 2 + 1), c.norm(norm),
                                                   _row_workers(workers, rows.shape[0], n))
    return out if out is not None else _restore(dst, axis)


def irfft(x, n: int | None = None, norm: str | None = "backward", axis: int = -1, workers: int | None = None,
          out: np.ndarray | None = None) -> np.ndarray:
    """Inverse of :func:`rfft`: real signal of length ``n`` (default 2*(m-1)
    for m input bins). As in :func:`numpy.fft.irfft`, the input is cropped or
    zero-padded to n//2 + 1 bins, and the imaginary parts of bin 0 (and of bin
    n/2 for even n) are ignored.
    """
    a = L.asarray(x)
    dtype = c.complex_dtype(a.dtype)
    if a.ndim == 0:
        raise ValueError("expected an array with at least one dimension")
    if not _last_axis(a, axis):
        a = np.moveaxis(a, axis, -1)
    m = a.shape[-1]
    if n is None:
        n = 2 * (m - 1)
    else:
        n = c.integer(n, "n")  # True was taken as 1, 8.0 failed in pybind (Phase 9.8, SC-024)
    if n < 1:
        raise ValueError(f"output length must be positive, got {n}")
    bins = n // 2 + 1
    if m != bins:
        resized = np.zeros(a.shape[:-1] + (bins,), dtype=dtype)
        resized[..., : min(m, bins)] = a[..., : min(m, bins)]
        a = resized
    a = L.ascontiguousarray(a, dtype=dtype)
    real = np.dtype(np.float32) if dtype == c.SINGLE_COMPLEX else np.dtype(np.float64)
    plan = _real_plan(n, real)
    dst = np.empty(a.shape[:-1] + (n,), dtype=real) if out is None else _user_out(out, a.shape[:-1] + (n,), real, axis)
    rows = a.reshape(-1, bins)
    getattr(_ext, f"rows_irfft_{c.suffix(real)}")(plan, rows, dst.reshape(-1, n), c.norm(norm),
                                                   _row_workers(workers, rows.shape[0], n))
    return out if out is not None else _restore(dst, axis)


def rfftfreq(n: int, d: float = 1.0) -> np.ndarray:
    """Frequencies of the :func:`rfft` bins for sample spacing ``d``."""
    n = c.integer(n, "n")
    d = float(d)
    if n < 1 or not (np.isfinite(d) and d != 0):   # n = 0 gave [nan], d = 0 inf (Phase 9.2)
        raise ValueError("rfftfreq needs n >= 1 and a finite, non-zero d")
    return np.arange(n // 2 + 1) / (n * d)


def dft(x, norm: str | None = "backward") -> np.ndarray:
    """Discrete Fourier transform of a 1-D array by direct summation.

    Any length; O(N^2). A reference implementation, not a fast path.
    """
    a = L.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"expected a 1-D array, got {a.ndim} dimensions")
    if a.size == 0:
        raise ValueError("input is empty")
    dtype = c.complex_dtype(a.dtype)
    f = _ext.dft_c64 if dtype == c.SINGLE_COMPLEX else _ext.dft_c128
    return f(L.ascontiguousarray(a, dtype=dtype), _ext.Direction.forward, c.norm(norm))


def idft(x, norm: str | None = "backward") -> np.ndarray:
    """Inverse of :func:`dft`."""
    a = L.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"expected a 1-D array, got {a.ndim} dimensions")
    if a.size == 0:
        raise ValueError("input is empty")
    dtype = c.complex_dtype(a.dtype)
    f = _ext.dft_c64 if dtype == c.SINGLE_COMPLEX else _ext.dft_c128
    return f(L.ascontiguousarray(a, dtype=dtype), _ext.Direction.inverse, c.norm(norm))


class FftPlan:
    """Reusable FFT of a fixed size (any length).

    Parameters
    ----------
    size:
        Transform length.
    dtype:
        ``numpy.complex64`` or ``numpy.complex128`` (default).
    traversal:
        ``"iterative"`` (default) or ``"recursive"`` (power-of-two sizes only).
        Both give bit-identical results and differ only in memory access order.

    Notes
    -----
    ``forward``/``inverse`` accept arrays whose last axis has length ``size``
    and transform every row. Execution releases the GIL and, when ``out`` is
    given and :attr:`algorithm` is not ``"bluestein"``, allocates nothing, so
    one plan can be shared between threads.
    """

    def __init__(self, size: int, dtype=np.complex128, traversal: str = "iterative"):
        dtype = np.dtype(dtype)
        if dtype not in (c.SINGLE_COMPLEX, c.DOUBLE_COMPLEX):
            raise TypeError(f"dtype must be complex64 or complex128, got {dtype}")
        if traversal not in _TRAVERSALS:
            raise ValueError(f"traversal must be one of {sorted(_TRAVERSALS)}, got {traversal!r}")
        self._plan = _complex_plan(c.integer(size, "size"), dtype, _TRAVERSALS[traversal])
        self._dtype = dtype
        self._traversal = traversal

    @property
    def size(self) -> int:
        return self._plan.size

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def algorithm(self) -> str:
        """``"radix2"``, ``"mixed_radix"`` or ``"bluestein"``."""
        return self._plan.algorithm.name

    @property
    def traversal(self) -> str:
        """The traversal in use: "recursive" only for power-of-two sizes; other
        sizes report "iterative" (they reported the requested value without
        using it, Phase 9.1 audit L9)."""
        return self._plan.traversal.name

    def __repr__(self) -> str:
        return f"FftPlan(size={self.size}, dtype={self._dtype.name}, traversal={self.traversal!r})"

    def forward(self, x, out: np.ndarray | None = None, norm: str | None = "backward") -> np.ndarray:
        """Forward transform of every row of ``x``; writes into ``out`` if given."""
        return self._execute(x, out, norm, _ext.Direction.forward)

    def inverse(self, x, out: np.ndarray | None = None, norm: str | None = "backward") -> np.ndarray:
        """Inverse transform of every row of ``x``; writes into ``out`` if given."""
        return self._execute(x, out, norm, _ext.Direction.inverse)

    def _execute(self, x, out, norm, direction) -> np.ndarray:
        a = L.asarray(x)
        if a.dtype != self._dtype and not np.can_cast(a.dtype, self._dtype, casting="safe"):
            raise TypeError(f"cannot transform {a.dtype} input with a {self._dtype.name} plan without losing precision")
        if a.ndim == 0 or a.shape[-1] != self.size:
            raise ValueError(f"the last axis must have length {self.size}, got shape {a.shape}")
        a = L.ascontiguousarray(a, dtype=self._dtype)
        if out is None:
            out = np.empty_like(a)
        elif out.dtype != self._dtype:
            raise TypeError(f"out must have dtype {self._dtype.name}, got {out.dtype}")
        elif out.shape != a.shape:
            raise ValueError(f"out must have shape {a.shape}, got {out.shape}")
        self._plan.execute(a, out, direction, c.norm(norm))
        return out


class RealFftPlan:
    """Reusable real-input FFT of a fixed size (see :func:`rfft`).

    ``forward`` maps rows of ``size`` real samples to rows of ``size//2 + 1``
    bins; ``inverse`` does the reverse. ``dtype`` is ``float32`` or ``float64``.
    """

    def __init__(self, size: int, dtype=np.float64):
        dtype = np.dtype(dtype)
        if dtype not in (np.float32, np.float64):
            raise TypeError(f"dtype must be float32 or float64, got {dtype}")
        self._plan = _real_plan(c.integer(size, "size"), dtype)
        self._dtype = dtype
        self._complex = c.SINGLE_COMPLEX if dtype == np.float32 else c.DOUBLE_COMPLEX

    @property
    def size(self) -> int:
        return self._plan.size

    def __repr__(self) -> str:
        return f"RealFftPlan(size={self.size}, dtype={self._dtype.name})"

    def forward(self, x, out: np.ndarray | None = None, norm: str | None = "backward") -> np.ndarray:
        a = L.asarray(x)
        if not np.can_cast(a.dtype, self._dtype, casting="safe"):
            raise TypeError(f"cannot transform {a.dtype} input with a {self._dtype.name} plan without losing precision")
        if a.ndim == 0 or a.shape[-1] != self.size:
            raise ValueError(f"the last axis must have length {self.size}, got shape {a.shape}")
        a = L.ascontiguousarray(a, dtype=self._dtype)
        shape = a.shape[:-1] + (self.size // 2 + 1,)
        if out is None:
            out = np.empty(shape, dtype=self._complex)
        elif out.dtype != self._complex or out.shape != shape:
            raise ValueError(f"out must have dtype {self._complex.name} and shape {shape}")
        self._plan.forward(a, out, c.norm(norm))
        return out

    def inverse(self, x, out: np.ndarray | None = None, norm: str | None = "backward") -> np.ndarray:
        a = L.asarray(x)
        bins = self.size // 2 + 1
        if a.ndim == 0 or a.shape[-1] != bins:
            raise ValueError(f"the last axis must have length {bins}, got shape {a.shape}")
        if not np.can_cast(a.dtype, self._complex, casting="safe"):
            raise TypeError(f"cannot transform {a.dtype} input with a {self._dtype.name} plan without losing precision")
        a = L.ascontiguousarray(a, dtype=self._complex)
        shape = a.shape[:-1] + (self.size,)
        if out is None:
            out = np.empty(shape, dtype=self._dtype)
        elif out.dtype != self._dtype or out.shape != shape:
            raise ValueError(f"out must have dtype {self._dtype.name} and shape {shape}")
        self._plan.inverse(a, out, c.norm(norm))
        return out


def _stft_object(window, nperseg, hop, dtype):
    w = get_window(window, nperseg) if isinstance(window, (str, tuple)) else L.asarray(window, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError("window must be 1-D")
    if hop is None:
        hop = w.size // 2
    cls = _ext.StftF32 if dtype == np.float32 else _ext.StftF64
    return cls(L.ascontiguousarray(w, dtype=dtype), c.integer(hop, "hop"))


def _window_hop(window, nperseg, hop, dtype):
    if isinstance(window, (str, tuple)):
        w = get_window(window, 256 if nperseg is None else c.integer(nperseg, "nperseg"))
    else:
        w = L.real_array(window, np.float64, "window")
        # An explicit nperseg that differs from an array window was ignored
        # (Phase 9.1 audit, L30).
        if w.ndim == 1 and nperseg is not None and c.integer(nperseg, "nperseg") != w.size:
            raise ValueError(f"window has {w.size} samples, but nperseg is {nperseg}")
    if w.ndim != 1:
        raise ValueError("window must be 1-D")
    if w.size < 1:   # reported as "hop must be positive" before (Phase 9.2)
        raise ValueError("the window (nperseg) must have at least one sample")
    return L.ascontiguousarray(w, dtype=dtype), (w.size // 2 if hop is None else c.integer(hop, "hop"))


def stft(x, window="hann", nperseg: int | None = None, hop: int | None = None, axis: int = -1,
         workers: int | None = None) -> np.ndarray:
    """Short-time Fourier transform of every real signal along ``axis``.

    Frame t covers samples ``[t*hop, t*hop + N)`` with N = ``nperseg`` (also
    the FFT size; default 256 for a named window, the window's length for an
    array), multiplied by the window. No padding is
    applied: there are ``1 + (len(x) - N) // hop`` frames. ``window`` is a name
    or tuple for :func:`mddsp.windows.get_window` (periodic variant) or an
    array of length N. ``hop`` defaults to N // 2.

    Returns a complex array of shape ``(..., frames, N // 2 + 1)``: the signal
    axis is replaced by trailing frame and bin axes (a 1-D signal gives
    ``(frames, bins)``). float32 input gives complex64.
    """
    a = L.as_array(x)
    dtype = c.real_dtype(a.dtype)
    rows, lead, length = L.as_rows(a, axis, dtype)
    w, h = _window_hop(window, nperseg, hop, dtype)
    if length < w.size:
        raise ValueError(f"signal ({length} samples) is shorter than one frame ({w.size})")
    if h < 1:
        raise ValueError("hop must be positive")
    frames = 1 + (length - w.size) // h
    bins = w.size // 2 + 1
    out = np.empty(tuple(lead) + (frames * bins,), dtype=c.complex_dtype(dtype))
    out_rows = out.reshape(-1, frames * bins)
    getattr(_ext, f"rows_stft_{c.suffix(dtype)}")(rows, w, h, out_rows, L.workers(workers))
    return out_rows.reshape(tuple(lead) + (frames, bins))


def istft(spectra, window="hann", hop: int | None = None, nperseg: int | None = None,
          workers: int | None = None) -> np.ndarray:
    """Least-squares inverse of :func:`stft` (Griffin & Lim weighted
    overlap-add) for spectra of shape ``(..., frames, bins)``; returns
    ``(..., samples)``. The frame length is ``nperseg`` (default 2*(m-1) for
    m bins). Samples whose window-energy denominator is at most 1e-10 times
    its largest value (e.g. the first sample with a periodic Hann window)
    cannot be recovered usefully and are returned as 0. A window of another
    length than the frames raises ``ValueError``; a window/hop pair that
    fails NOLA warns.
    """
    s = L.as_array(spectra)
    if s.ndim < 2:
        raise ValueError("spectra must have shape (..., frames, bins)")
    dtype = c.complex_dtype(s.dtype)
    real = np.dtype(np.float32) if dtype == c.SINGLE_COMPLEX else np.dtype(np.float64)
    frames, bins = s.shape[-2], s.shape[-1]
    n = 2 * (bins - 1) if nperseg is None else c.integer(nperseg, "nperseg")
    if n < 1:
        raise ValueError("istft: one bin implies a frame of 0 samples; pass nperseg (1 for one-sample frames)")
    if n // 2 + 1 != bins:
        raise ValueError(f"{bins} bins do not match a frame length of {n}")
    w, h = _window_hop(window, n, hop, real)
    if w.size != n:
        # A window of another length reinterpreted the rows: 5 bins with a
        # 2-point window came back as 10 frames of 2 bins (Phase 9.1 audit, M7).
        raise ValueError(f"window has {w.size} samples, but the spectra have frames of {n} samples")
    if not 1 <= h <= n:
        raise ValueError(f"hop must be in [1, {n}], got {h}")
    if not getattr(_ext, f"satisfies_nola_{c.suffix(real)}")(w, h):
        warnings.warn(f"the window and hop {h} fail NOLA: samples inside the signal have (almost) no window "
                      "energy and are returned as 0", RuntimeWarning, stacklevel=2)
    lead = s.shape[:-2]
    if frames == 0:
        # No frames, no samples (a reshape to (-1, 0) failed, Phase 9.1 audit L5).
        return np.zeros(tuple(lead) + (0,), dtype=real)
    rows = L.ascontiguousarray(s, dtype=dtype).reshape(-1, frames * bins)
    length = n + (frames - 1) * h
    out = np.empty(tuple(lead) + (length,), dtype=real)
    getattr(_ext, f"rows_istft_{c.suffix(real)}")(rows, w, h, out.reshape(-1, length), L.workers(workers))
    return out


def _real_input(x) -> tuple[np.ndarray, str]:
    a = L.asarray(x)
    dtype = c.real_dtype(a.dtype)
    return c.real_1d(a, "x", dtype), c.suffix(dtype)


def dct(x, norm: str | None = "backward") -> np.ndarray:
    """DCT of type II, as :func:`scipy.fft.dct` (``type=2``): 2 sum x[n] cos(pi k (2n+1)/2N).
    ``norm`` is ``"backward"`` (default) or ``"ortho"``. Any length."""
    if norm == "forward":
        raise ValueError("norm must be 'backward' or 'ortho'")
    a, s = _real_input(x)
    return getattr(_ext, f"dct_{s}")(a, c.norm(norm))


def idct(x, norm: str | None = "backward") -> np.ndarray:
    """Inverse of :func:`dct` (DCT type III, as :func:`scipy.fft.idct` with ``type=2``)."""
    if norm == "forward":
        raise ValueError("norm must be 'backward' or 'ortho'")
    a, s = _real_input(x)
    return getattr(_ext, f"idct_{s}")(a, c.norm(norm))


def hilbert(x) -> np.ndarray:
    """Analytic signal x + i H{x} of a real 1-D signal, as :func:`scipy.signal.hilbert`."""
    a, s = _real_input(x)
    return getattr(_ext, f"analytic_{s}")(a)


def goertzel(x, frequency: float, sample_rate: float = 1.0) -> complex:
    """DFT of ``x`` at one frequency, sum x[n] exp(-2 pi i f n / fs), by the
    Goertzel recursion. Loses accuracy near 0 and fs/2 (error ~ N u / sin^2 w)."""
    a, s = _real_input(x)
    return getattr(_ext, f"goertzel_{s}")(a, float(frequency), float(sample_rate))
