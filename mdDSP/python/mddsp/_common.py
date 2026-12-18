"""Argument handling shared by the public modules."""

from __future__ import annotations

import numpy as np

from . import _mddsp as _ext

NORMS = {
    "backward": _ext.Normalization.backward,
    "ortho": _ext.Normalization.ortho,
    "forward": _ext.Normalization.forward,
}

SINGLE_COMPLEX = np.dtype(np.complex64)
DOUBLE_COMPLEX = np.dtype(np.complex128)


def norm(value: str | None):
    key = "backward" if value is None else value
    try:
        return NORMS[key]
    except KeyError:
        raise ValueError(f"norm must be one of {sorted(NORMS)}, got {value!r}") from None


_SINGLE_DTYPES = frozenset(np.dtype(t) for t in (np.float16, np.float32, np.complex64))


def check_numeric(dtype: np.dtype) -> None:
    kind = dtype.kind
    if kind not in "biufc":
        raise TypeError(f"expected a numeric array, got dtype {dtype}")
    # Wider than float64/complex128: long double types with a longer mantissa.
    # (Where long double is just double, as on Windows, it is accepted.)
    if (kind == "f" and dtype.itemsize > 8) or (kind == "c" and dtype.itemsize > 16):
        raise TypeError(f"extended precision ({dtype}) is not supported")


def is_single(*dtypes: np.dtype) -> bool:
    """Single precision only if every input is float16/float32/complex64, in
    either byte order (big-endian float32 was promoted to float64; Phase 9.1
    audit, L15)."""
    return all(np.dtype(d).newbyteorder("=") in _SINGLE_DTYPES for d in dtypes)


_COMPLEX_FOR: dict = {}


def complex_dtype(*dtypes: np.dtype) -> np.dtype:
    if len(dtypes) == 1:
        # Memoised per input dtype: this runs on every transform call.
        result = _COMPLEX_FOR.get(dtypes[0])
        if result is not None:
            return result
    for d in dtypes:
        check_numeric(d)
    result = SINGLE_COMPLEX if is_single(*dtypes) else DOUBLE_COMPLEX
    if len(dtypes) == 1:
        _COMPLEX_FOR[dtypes[0]] = result
    return result


_REAL_FOR: dict = {}


def real_dtype(*dtypes: np.dtype) -> np.dtype:
    if len(dtypes) == 1:
        result = _REAL_FOR.get(dtypes[0])
        if result is not None:
            return result
        result = _real_dtype_uncached(dtypes)
        _REAL_FOR[dtypes[0]] = result
        return result
    return _real_dtype_uncached(dtypes)


def _real_dtype_uncached(dtypes) -> np.dtype:
    for d in dtypes:
        check_numeric(d)
        if d.kind == "c":
            raise TypeError("expected real input; complex values are not supported by this function")
    return np.dtype(np.float32) if is_single(*dtypes) else np.dtype(np.float64)


def suffix(dtype: np.dtype) -> str:
    return "f32" if dtype == np.float32 else "f64"


def integer(value, name: str = "argument") -> int:
    """An integer argument (size, length, count, seed). Python and NumPy
    integers are accepted; anything else raises TypeError. int() truncated
    64.9 to 64, 8.7 to 8 and so on silently (Phase 9.2)."""
    import operator
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None


def real_1d(x, name: str, dtype: np.dtype | None = None) -> np.ndarray:
    from ._layout import as_array  # _layout imports this module
    a = as_array(x)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got {a.ndim} dimensions")
    target = real_dtype(a.dtype) if dtype is None else dtype
    if dtype is not None:
        real_dtype(a.dtype)  # rejects complex and non-numeric input
    return np.ascontiguousarray(a, dtype=target)


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0
