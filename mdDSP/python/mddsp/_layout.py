"""Array layout for batch processing (ADR-0018).

Every batch-capable function processes the signals along one axis of an
N-dimensional array. The axis is moved last (a view) and the other axes are
collapsed into rows. The C++ core reads rows directly from the caller's
memory when the samples along the axis are contiguous and the rows have a
uniform, non-negative stride; otherwise one contiguous copy is made.

:func:`would_copy` says in advance whether a batch function will copy, and the
rules are documented in docs/guide/arrays.md. It does not model every entry
point: ``fft``/``rfft`` copy some strided inputs that it reports as copy-free
(Phase 9.1 audit). A copy is
also made when the dtype has to change (e.g. int16 input).
"""

from __future__ import annotations

import threading

import numpy as np

from . import _common as c

__all__ = ["would_copy"]


_KDL_CPU = 1   # DLPack device type of host memory (kDLCPU)
# np.exceptions exists from NumPy 1.25; the package supports >= 1.22.
_AxisError = getattr(getattr(np, "exceptions", np), "AxisError")


def as_array(x) -> np.ndarray:
    """NumPy view of `x` without copying when possible.

    - ndarrays are used as they are;
    - DLPack producers (``__dlpack__`` and ``__dlpack_device__``, e.g. PyTorch
      or JAX CPU arrays) on the CPU are imported with ``np.from_dlpack``
      (zero-copy; the producer is kept alive by the import; read-only
      producers give read-only arrays). A PyTorch tensor whose negation or
      conjugation is a lazy bit (``is_neg()``/``is_conj()``, e.g.
      ``z.conj().imag``) is materialised first (a copy): DLPack carries no
      such bit, and the data was read without the sign (Phase 9.6, B1). A
      tensor that requires grad raises TypeError (detach it first);
    - DLPack producers on another device raise TypeError: data is never moved
      to the host implicitly;
    - anything else goes through ``np.asarray`` (buffer protocol,
      ``__array__``, sequences).
    A raw DLPack capsule is rejected: a capsule may be consumed only once and
    carries no owner to keep alive, so the producer object must be passed.
    """
    if isinstance(x, np.ndarray):
        return x
    if type(x).__name__ == "PyCapsule":
        raise TypeError("pass the DLPack producer (the tensor or array), not a raw DLPack capsule")
    dev = getattr(x, "__dlpack_device__", None)
    if dev is not None and hasattr(x, "__dlpack__"):
        device_type = int(dev()[0])
        if device_type != _KDL_CPU:
            raise TypeError(f"input lives on a non-CPU device (DLPack device type {device_type}); "
                            "copy it to host memory explicitly")
        for flag, resolve in (("is_neg", "resolve_neg"), ("is_conj", "resolve_conj")):
            f = getattr(x, flag, None)
            if callable(f) and f():
                x = getattr(x, resolve)()
        try:
            return np.from_dlpack(x)
        except BufferError as e:   # e.g. a tensor that requires grad
            raise TypeError(f"cannot import {type(x).__name__} through DLPack: {e}") from None
    return np.asarray(x)


def asarray(x, dtype=None) -> np.ndarray:
    """``np.asarray`` after :func:`as_array`: every public entry point uses
    this (or :func:`ascontiguousarray`), so GPU-resident DLPack producers
    raise instead of being copied to the host through ``__array__``
    (Phase 9.1 audit, M9)."""
    return np.asarray(as_array(x), dtype=dtype)


def ascontiguousarray(x, dtype=None) -> np.ndarray:
    """``np.ascontiguousarray`` after :func:`as_array` (see :func:`asarray`).
    A misaligned buffer (C-contiguous at an odd byte offset) is copied: C++
    reads it through typed pointers (Phase 9.8, SC-021)."""
    a = np.ascontiguousarray(as_array(x), dtype=dtype)
    return a if a.flags.aligned else a.copy()


def real_array(x, dtype, name: str = "input") -> np.ndarray:
    """C-contiguous real array of `dtype` from `x`. Complex and non-numeric
    input raises TypeError, as in the transforms; ``np.ascontiguousarray``
    alone dropped imaginary parts with only a ComplexWarning (Phase 9.1
    audit, L15)."""
    from . import _common as c
    a = as_array(x)
    if a.dtype.kind == "c":
        raise TypeError(f"{name}: expected real values; complex input is not supported by this function")
    c.check_numeric(a.dtype)
    a = np.ascontiguousarray(a, dtype=dtype)
    return a if a.flags.aligned else a.copy()


def real_vector(x, dtype, name: str = "coefficients") -> np.ndarray:
    """real_array that must be 1-D. Filter coefficients of shape (2, 3) were
    flattened to 6 taps silently (SciPy raises; in mddsp.torch a (C, M)
    array means one filter per channel; Phase 9.2)."""
    a = real_array(x, dtype, name)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {a.shape}")
    return a


def sos_array(sos, dtype) -> np.ndarray:
    """Second-order sections as a C-contiguous (n, 6) array. Only the total
    size was checked before, so (3, 4) arrays and transposed (6, n) arrays
    were accepted and read as sections (Phase 9.1 audit, L29)."""
    s = real_array(sos, dtype, "sos")
    if s.ndim != 2 or s.shape[1] != 6 or s.shape[0] < 1:
        raise ValueError(f"sos must have shape (n_sections, 6), got {s.shape}")
    return s


class Exclusive:
    """Guards a stateful object (filter state, graph buffers) against
    concurrent use: the compiled code releases the GIL and has no lock of its
    own, so two threads in one object corrupted its state (Phase 9.1 audit,
    M15). A second thread entering while the first is inside raises
    RuntimeError instead of waiting: concurrent calls on one stream are a
    bug (the sample order would be undefined), not a pattern to serialise."""

    __slots__ = ("_lock", "_what")

    def __init__(self, what: str):
        self._lock = threading.Lock()
        self._what = what

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError(f"{self._what} is being used by another thread; a stateful object must be used by "
                               "one thread at a time (use one object per thread, or a lock of your own)")
        return self

    def __exit__(self, *exc):
        self._lock.release()
        return False


def _is_last(axis, ndim) -> bool:
    return axis == -1 or axis == ndim - 1


def _rows_view(a: np.ndarray, axis: int, writable: bool = False):
    """(rows view, leading shape) without copying, or None if impossible.

    Read-only rows may overlap or repeat (row stride smaller than the row, or
    0: sliding windows, broadcast arrays): the kernels only read them.
    Writable rows (`writable=True`, for outputs) must not overlap.

    The common cases (axis already last; 1-D or 2-D input) avoid
    np.moveaxis and np.reshape, which cost ~2 us and ~0.6 us per call.
    """
    nd = a.ndim
    if nd == 0:
        raise ValueError("expected an array with at least one dimension")
    if _is_last(axis, nd):
        moved = a
    else:
        try:
            moved = np.moveaxis(a, axis, -1)
        except _AxisError as e:
            raise ValueError(str(e)) from None
    n = moved.shape[-1]
    lead = moved.shape[:-1]
    item = moved.itemsize
    if moved.size == 0:             # nothing is read or written: strides are irrelevant
        return np.empty((int(np.prod(lead, dtype=np.int64)), n), moved.dtype), lead, n
    if not moved.flags.aligned:
        # A misaligned buffer (np.frombuffer(..., offset=1)) is read through
        # typed pointers in C++, which is undefined behaviour: inputs are
        # copied, outputs refused (Phase 9.8, SC-021).
        return None, lead, n
    if n > 1 and moved.strides[-1] != item:
        return None, lead, n
    if nd == 1:
        return moved[np.newaxis], lead, n
    if nd == 2:
        view = moved
    else:
        shape = (-1, n) if n else (int(np.prod(lead, dtype=np.int64)), 0)
        try:
            view = np.reshape(moved, shape, copy=False)           # raises instead of copying (NumPy >= 2.1)
        except ValueError:
            return None, lead, n
        except TypeError:                                         # older NumPy: no copy= argument
            view = moved.view()
            try:
                view.shape = shape                                # never copies
            except (AttributeError, ValueError):
                return None, lead, n
    rs = view.strides[0]
    if view.shape[0] > 1 and (rs < 0 or rs % item or (writable and rs // item < n)):
        return None, lead, n
    return view, lead, n


def axis_length(a: np.ndarray, axis: int) -> int:
    """a.shape[axis], raising ValueError (as the other axis checks do)
    instead of IndexError for an axis out of range (Phase 9.8, SC-024)."""
    try:
        return a.shape[axis]
    except IndexError:
        raise ValueError(f"axis {axis} is out of range for an array of dimension {a.ndim}") from None


def would_copy(x, axis: int = -1, dtype=None) -> bool:
    """True if processing `x` along `axis` (as `dtype`, default its own
    floating type) needs a copy of the input."""
    a = as_array(x)
    target = np.dtype(dtype) if dtype is not None else c.real_dtype(a.dtype) if not np.iscomplexobj(a) \
        else c.complex_dtype(a.dtype)
    if a.dtype != target:
        return True
    view, _, _ = _rows_view(a, axis)
    return view is None


def as_rows(x, axis: int, dtype: np.dtype, name: str = "x"):
    """(rows 2-D array of `dtype`, leading shape, signal length)."""
    a = as_array(x)
    if a.dtype != dtype:
        c.check_numeric(a.dtype)
        # A complex array cast to a real dtype kept only its real part, with a
        # ComplexWarning (multichannel streaming filters and per-channel torch
        # FIR; Phase 9.8, SC-020).
        if a.dtype.kind == "c" and np.dtype(dtype).kind != "c":
            raise TypeError(f"{name}: expected real values; complex input is not supported by this function")
        a = a.astype(dtype)                       # explicit conversion copy
    view, lead, n = _rows_view(a, axis)
    if view is None:
        moved = a if _is_last(axis, a.ndim) else np.moveaxis(a, axis, -1)
        view = np.ascontiguousarray(moved).reshape(-1, n) if n else np.empty((0, 0), dtype)
    return view, lead, n


def _moved_back(shape_last, axis):
    """Shape of an array of shape `shape_last` after np.moveaxis(-1, axis),
    computed without allocating anything."""
    nd = len(shape_last)
    d = axis % nd
    lead = list(shape_last[:-1])
    return tuple(lead[:d] + [shape_last[-1]] + lead[d:])


def output_rows(lead, length: int, dtype, out, axis: int, name: str = "out"):
    """(rows 2-D array to write, array to return). With `out` given, its
    shape must be the result's shape (the signal axis at `axis`) and the rows
    must be writable in place: `out` is never replaced by a copy."""
    shape_last = tuple(lead) + (length,)
    if out is None:
        result = np.empty(shape_last, dtype=dtype)
        rows = result.reshape(-1, length) if length else result.reshape(int(np.prod(lead, dtype=np.int64)), 0)
        return rows, result
    if not isinstance(out, np.ndarray) or out.dtype != dtype:
        raise TypeError(f"{name} must be a numpy array of dtype {np.dtype(dtype).name}")
    if not out.flags.writeable:
        raise ValueError(f"{name} is read-only")
    expected = shape_last if not lead or _is_last(axis, len(shape_last)) else _moved_back(shape_last, axis)
    if out.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {out.shape}")
    view, _, _ = _rows_view(out, axis, writable=True)
    if view is None:
        raise ValueError(f"{name}: samples along the axis must be contiguous with uniformly strided rows "
                         "(a copy would be needed, so it cannot be written in place)")
    return view, out


def restore(result: np.ndarray, axis: int, out=None) -> np.ndarray:
    """Moves the last axis of a freshly allocated result back to `axis`."""
    if out is not None:
        return out
    if result.ndim <= 1 or _is_last(axis, result.ndim):
        return result
    return np.moveaxis(result, -1, axis)


def workers(value) -> int:
    """The ``workers`` argument of every mdDSP function, as a thread count.

    ``None`` -> 1; ``-1`` -> all hardware threads; ``n >= 1`` -> ``n``, capped
    at the hardware threads (more threads than that cannot run in parallel,
    and every distinct count used to start a pool of its own, audit M1).
    Non-integers (``2.9``) raise ``TypeError`` instead of being truncated.
    """
    import operator

    from . import _mddsp as _ext
    if value is None:
        return 1
    if isinstance(value, (bool, np.bool_)):       # True was accepted as 1 (Phase 9.8)
        raise TypeError(f"workers must be an integer, got {value!r}")
    try:
        w = operator.index(value)
    except TypeError:
        raise TypeError(f"workers must be an integer, got {value!r}") from None
    hardware = max(1, int(_ext.hardware_threads()))
    if w == -1:
        return hardware
    if w < 1:
        raise ValueError("workers must be a positive integer or -1 (all hardware threads)")
    return min(w, hardware)
