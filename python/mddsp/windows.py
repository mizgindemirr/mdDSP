"""Window functions.

Windows are computed in double precision and returned as float64. ``sym=True``
gives the symmetric window used for filter design; ``sym=False`` the periodic
("DFT-even") window used for spectral analysis and the STFT, which is the
symmetric window of length N+1 without its last sample. The conventions and
coefficients are those of :mod:`scipy.signal.windows`.
"""

from __future__ import annotations

import numpy as np

from . import _common as c
from . import _layout as L
from . import _mddsp as _ext

__all__ = ["bessel_i0", "blackman", "boxcar", "general_cosine", "get_window", "hamming", "hann", "kaiser"]


def _length(n) -> int:
    n = c.integer(n, "n")
    if n < 0:
        raise ValueError("window length must be non-negative")
    return n


def hann(n: int, sym: bool = True) -> np.ndarray:
    """0.5 - 0.5 cos(2 pi k / L)."""
    return _ext.hann(_length(n), bool(sym))


def hamming(n: int, sym: bool = True) -> np.ndarray:
    """0.54 - 0.46 cos(2 pi k / L)."""
    return _ext.hamming(_length(n), bool(sym))


def blackman(n: int, sym: bool = True) -> np.ndarray:
    """0.42 - 0.5 cos(2 pi k / L) + 0.08 cos(4 pi k / L)."""
    return _ext.blackman(_length(n), bool(sym))


def kaiser(n: int, beta: float, sym: bool = True) -> np.ndarray:
    """I0(beta sqrt(1 - (2k/L - 1)^2)) / I0(beta), 0 <= beta <= 700."""
    return _ext.kaiser(_length(n), float(beta), bool(sym))


def general_cosine(n: int, a, sym: bool = True) -> np.ndarray:
    """sum_k (-1)^k a[k] cos(2 pi k n / L)."""
    return _ext.general_cosine(_length(n), L.real_array(a, np.float64, "a"), bool(sym))  # complex was truncated with a ComplexWarning (Phase 9.8, SC-022)


def boxcar(n: int, sym: bool = True) -> np.ndarray:
    """Rectangular window (all ones)."""
    return np.ones(_length(n))


def bessel_i0(x: float) -> float:
    """Modified Bessel function of the first kind, order 0 (``|x| <= 713``)."""
    return _ext.bessel_i0(float(x))


_BY_NAME = {
    "hann": hann,
    "hanning": hann,
    "hamming": hamming,
    "blackman": blackman,
    "boxcar": boxcar,
    "rectangular": boxcar,
    "rect": boxcar,
}


def get_window(window, n: int, fftbins: bool = True) -> np.ndarray:
    """Window by name, as :func:`scipy.signal.get_window`.

    ``window`` is a name (``"hann"``, ``"hamming"``, ``"blackman"``,
    ``"boxcar"``) or a tuple ``("kaiser", beta)``. ``fftbins=True`` (default)
    returns the periodic window.
    """
    sym = not fftbins
    if isinstance(window, tuple):
        if len(window) == 2 and window[0] == "kaiser":
            return kaiser(n, window[1], sym)
        raise ValueError(f"unsupported window specification {window!r}")
    try:
        return _BY_NAME[window](n, sym)
    except KeyError:
        if window == "kaiser":
            raise ValueError("the kaiser window needs a beta: use ('kaiser', beta)") from None
        raise ValueError(f"unknown window {window!r}; available: {sorted(_BY_NAME)} and ('kaiser', beta)") from None
