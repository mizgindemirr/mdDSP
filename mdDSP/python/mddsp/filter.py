"""Digital filter design, application and analysis.

Design (``butter``, ``cheby1``, ``cheby2``, ``ellip``, ``firwin``) is separate
from application (``sosfilt``, ``lfilter``, ``fir_filter`` and the streaming
classes). IIR designs return second-order sections by default (``output="sos"``,
an array of shape ``(n_sections, 6)`` with rows ``[b0, b1, b2, a0, a1, a2]``) or
``output="zpk"``. Polynomial ``(b, a)`` output is deliberately not offered:
expanding high-order filters into polynomials is ill-conditioned
(docs/mathematics/digital-filters.md).

Frequencies are in the units of ``fs``; the default ``fs=2.0`` makes 1.0 the
Nyquist frequency, as in :mod:`scipy.signal`.

The streaming classes keep their state between ``process`` calls: filtering a
signal block by block gives exactly the same output as filtering it at once.
"""

from __future__ import annotations

import numpy as np

from . import _common as c
from . import convolution as _conv
from . import _layout as L
from . import _mddsp as _ext
from .windows import get_window

__all__ = [
    "FirFilter", "IirFilter", "SosFilter", "bandpass", "bandstop", "butter", "cheby1", "cheby2", "ellip",
    "fir_filter", "firwin", "freqz", "highpass", "is_stable", "lfilter", "lowpass", "roots", "sos2zpk",
    "sosfilt", "sosfreqz",
]

_RESPONSES = {
    "lowpass": _ext.Response.lowpass,
    "highpass": _ext.Response.highpass,
    "bandpass": _ext.Response.bandpass,
    "bandstop": _ext.Response.bandstop,
}
_ALIASES = {"low": "lowpass", "high": "highpass", "band": "bandpass", "pass": "bandpass", "stop": "bandstop",
            "lp": "lowpass", "hp": "highpass", "bp": "bandpass", "bs": "bandstop"}


def _response(btype: str):
    key = _ALIASES.get(btype, btype)
    try:
        return _RESPONSES[key]
    except KeyError:
        raise ValueError(f"btype must be one of {sorted(_RESPONSES)}, got {btype!r}") from None


def _edges(wn) -> list[float]:
    return [float(v) for v in np.atleast_1d(L.real_array(wn, np.float64, "cutoff"))]


def _order(order) -> int:
    """Filter order as an integer; 4.7 was truncated to 4 (Phase 9.1 audit, L30)."""
    import operator
    try:
        return operator.index(order)
    except TypeError:
        raise TypeError(f"the filter order must be an integer, got {order!r}") from None


def _iir(family, order, wn, btype, fs, rp, rs, output):
    args = (family, _order(order), _response(btype), _edges(wn), float(fs), float(rp), float(rs))
    if output == "sos":
        return _ext.iir_sos(*args)
    if output == "zpk":
        return _ext.iir_zpk(*args)
    raise ValueError(f"output must be 'sos' or 'zpk' ('ba' is not offered: see the module docstring), got {output!r}")


def butter(N: int, Wn, btype: str = "lowpass", fs: float = 2.0, output: str = "sos"):
    """Butterworth filter: maximally flat passband, -3.01 dB at the edge(s) ``Wn``."""
    return _iir(_ext.IirFamily.butterworth, N, Wn, btype, fs, 1.0, 40.0, output)


def cheby1(N: int, rp: float, Wn, btype: str = "lowpass", fs: float = 2.0, output: str = "sos"):
    """Chebyshev type I: equiripple passband of ``rp`` dB peak-to-peak; ``Wn``
    are the frequencies where the gain first drops to -rp dB."""
    return _iir(_ext.IirFamily.chebyshev1, N, Wn, btype, fs, rp, 40.0, output)


def cheby2(N: int, rs: float, Wn, btype: str = "lowpass", fs: float = 2.0, output: str = "sos"):
    """Chebyshev type II: equiripple stopband at least ``rs`` dB down; ``Wn``
    are the stopband edges."""
    return _iir(_ext.IirFamily.chebyshev2, N, Wn, btype, fs, 1.0, rs, output)


def ellip(N: int, rp: float, rs: float, Wn, btype: str = "lowpass", fs: float = 2.0, output: str = "sos"):
    """Elliptic (Cauer): equiripple passband (``rp`` dB) and stopband
    (``rs`` dB); ``Wn`` are the passband edges."""
    return _iir(_ext.IirFamily.elliptic, N, Wn, btype, fs, rp, rs, output)


def firwin(numtaps: int, cutoff, window="hamming", btype: str = "lowpass", fs: float = 2.0) -> np.ndarray:
    """Linear-phase FIR filter by the window method (as :func:`scipy.signal.firwin`
    with ``scale=True``). ``window`` is a name/tuple (symmetric variant) or an
    array of ``numtaps`` values. High-pass and band-stop need odd ``numtaps``.
    """
    numtaps = c.integer(numtaps, "numtaps")
    if numtaps < 1:
        raise ValueError("numtaps must be at least 1")
    if isinstance(window, (str, tuple)):
        w = get_window(window, numtaps, fftbins=False)
    else:
        w = L.real_array(window, np.float64, "window")  # complex was truncated with a ComplexWarning (Phase 9.8, SC-022)
        if w.shape != (numtaps,):
            raise ValueError(f"window must have {numtaps} values")
    return _ext.fir_window(L.ascontiguousarray(w), _edges(cutoff), _response(btype), float(fs))


# ------------------------------------------------------------------ application


class _Streaming:
    _bank_maker = None
    # Arithmetic type: the signal type, except for recursive (IIR/SOS) filters
    # on float32 signals, which run in float64 (see _IIR_NOTE).
    _compute = None

    def _init_channels(self, channels, *coeffs):
        self._busy = L.Exclusive(type(self).__name__)
        if self._compute is None:
            self._compute = self._dtype
        self._channels = None if channels is None else c.integer(channels, "channels")
        if self._channels is not None:
            if self._channels < 1:
                raise ValueError("channels must be at least 1")
            make = getattr(_ext, f"{self._bank_maker}_{c.suffix(self._compute)}")
            self._f = make(*coeffs, self._channels)

    @property
    def channels(self):
        """Number of independent channel states, or None for a single-channel filter."""
        return self._channels

    def process(self, x, out: np.ndarray | None = None, axis: int = -1, workers: int | None = None) -> np.ndarray:
        """Filter the next block of samples, continuing from the current state.

        Single-channel filters take a 1-D block. Filters created with
        ``channels=C`` take an array whose samples run along ``axis`` and whose
        other axes hold exactly C signals (e.g. shape (C, n)); every channel
        keeps its own state. ``out`` may be ``x`` itself (in place).
        """
        widened = self._compute != self._dtype
        if self._channels is None:
            a = L.asarray(x)
            c.real_dtype(a.dtype)
            a = c.real_1d(a, "x", self._dtype)
            if out is None:
                out = np.empty_like(a)
            elif out.dtype != self._dtype or out.shape != a.shape:
                raise ValueError(f"out must have dtype {self._dtype.name} and shape {a.shape}")
            with self._busy:
                if widened:
                    y = np.empty(a.shape, self._compute)
                    self._f.process(a.astype(self._compute), y)
                    out[...] = y
                else:
                    self._f.process(a, out)
            return out
        rows, lead, n = L.as_rows(x, axis, self._compute)
        if rows.shape[0] != self._channels:
            raise ValueError(f"expected {self._channels} channels along the non-sample axes, got {rows.shape[0]}")
        out_rows, result = L.output_rows(lead, n, self._dtype, out, axis)
        with self._busy:
            if widened:
                y = np.empty(rows.shape, self._compute)
                self._f.process(np.ascontiguousarray(rows), y, L.workers(workers))
                out_rows[...] = y
            else:
                self._f.process(rows, out_rows, L.workers(workers))
        return L.restore(result, axis, out)

    def reset(self) -> None:
        """Return to the zero initial state (every channel)."""
        with self._busy:
            self._f.reset()


def _dtype_for(dtype) -> np.dtype:
    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise TypeError(f"dtype must be float32 or float64, got {dtype}")
    return dtype


class FirFilter(_Streaming):
    """Streaming FIR filter y[n] = sum_k taps[k] x[n-k]; ``channels=C`` keeps C
    independent states for multichannel blocks."""
    _bank_maker = "make_fir_bank"

    def __init__(self, taps, dtype=np.float64, channels: int | None = None):
        self._dtype = _dtype_for(dtype)
        t = c.real_1d(taps, "taps", self._dtype)
        cls = _ext.FirFilterF32 if self._dtype == np.float32 else _ext.FirFilterF64
        self._f = cls(t)
        self._init_channels(channels, t)


class SosFilter(_Streaming):
    """Streaming cascade of second-order sections (transposed direct form II);
    ``channels=C`` keeps C independent states for multichannel blocks."""
    _bank_maker = "make_sos_bank"

    def __init__(self, sos, dtype=np.float64, channels: int | None = None):
        self._dtype = _dtype_for(dtype)
        self._compute = np.dtype(np.float64)   # also for float32 signals (_IIR_NOTE)
        s = L.sos_array(sos, np.float64)
        self._f = _ext.SosFilterF64(s)
        self._init_channels(channels, s.ravel())


class IirFilter(_Streaming):
    """Streaming rational filter b(z)/a(z) (transposed direct form II), as
    :func:`scipy.signal.lfilter`. Prefer :class:`SosFilter` above order ~8.
    ``channels=C`` keeps C independent states."""
    _bank_maker = "make_iir_bank"

    def __init__(self, b, a, dtype=np.float64, channels: int | None = None):
        self._dtype = _dtype_for(dtype)
        self._compute = np.dtype(np.float64)   # also for float32 signals (_IIR_NOTE)
        bb, aa = c.real_1d(b, "b", np.float64), c.real_1d(a, "a", np.float64)
        self._f = _ext.IirFilterF64(bb, aa)
        self._init_channels(channels, bb, aa)


def _signal_dtype(x) -> np.dtype:
    return c.real_dtype(L.as_array(x).dtype)


_IIR_NOTE = """Recursive filters (sosfilt, lfilter, the Butterworth helpers,
SosFilter, IirFilter) run in float64 also for float32 signals, and only the
output is rounded to float32. Rounding the coefficients and the state to
float32 moved poles by about u32 / (2 sin theta): for narrow bands as large
as 1 - r itself. butter(4, 1e-4) then had a step response settling at 0.50
instead of 1, and butter(2, 1e-5) at 0.008 (Phase 9.2)."""

_IIR_KERNELS = ("rows_sosfilt", "rows_lfilter")


def _rows_filter(kernel, coeffs, x, axis, out, workers):
    dtype = _signal_dtype(x)
    if kernel in _IIR_KERNELS and dtype == np.float32:
        return _rows_filter_widened(kernel, coeffs, x, axis, out, workers)
    rows, lead, n = L.as_rows(x, axis, dtype)
    if n == 0:
        raise ValueError("input is empty along the filter axis")
    out_rows, result = L.output_rows(lead, n, dtype, out, axis)
    if kernel == "rows_sosfilt":
        cs = [L.sos_array(coeffs[0], dtype).ravel()]
    else:
        cs = [L.real_vector(v, dtype) for v in coeffs]
    getattr(_ext, f"{kernel}_{c.suffix(dtype)}")(*cs, rows, out_rows, L.workers(workers))
    return L.restore(result, axis, out)


def _rows_filter_widened(kernel, coeffs, x, axis, out, workers):
    """float32 signal, float64 arithmetic (_IIR_NOTE). The kernel widens the
    samples in small chunks, so the signal is not copied."""
    f64, f32 = np.dtype(np.float64), np.dtype(np.float32)
    rows, lead, n = L.as_rows(x, axis, f32)
    if n == 0:
        raise ValueError("input is empty along the filter axis")
    out_rows, result = L.output_rows(lead, n, f32, out, axis)
    if kernel == "rows_sosfilt":
        cs = [L.sos_array(coeffs[0], f64).ravel()]
    else:
        cs = [L.real_vector(v, f64) for v in coeffs]
    getattr(_ext, f"{kernel}_widened_f32")(*cs, rows, out_rows, L.workers(workers))
    return L.restore(result, axis, out)


def sosfilt(sos, x, axis: int = -1, out: np.ndarray | None = None, workers: int | None = None) -> np.ndarray:
    """Filter every signal along ``axis`` with second-order sections from zero
    initial state, in float64; float32 input gives float32 output (only the
    result is rounded: rounding narrow-band coefficients to float32 moved
    the poles far enough to halve a low-pass DC gain). ``out`` (same shape and dtype as
    the result) may be ``x`` itself; ``workers`` splits the signals between
    threads."""
    return _rows_filter("rows_sosfilt", [sos], x, axis, out, workers)


def lfilter(b, a, x, axis: int = -1, out: np.ndarray | None = None, workers: int | None = None) -> np.ndarray:
    """Filter every signal along ``axis`` with b(z)/a(z) from zero initial state
    (see :func:`sosfilt` for dtype, ``out`` and ``workers``)."""
    return _rows_filter("rows_lfilter", [b, a], x, axis, out, workers)


_FIR_FFT_MIN_TAPS = 640


def fir_filter(taps, x, axis: int = -1, out: np.ndarray | None = None, workers: int | None = None,
               method: str = "auto") -> np.ndarray:
    """FIR-filter every signal along ``axis`` from zero initial state; the
    output has the length of the input (see :func:`sosfilt` for ``out`` and
    ``workers``).

    ``method``: "direct" (direct form, SIMD kernels; componentwise error
    bound), "fft" (FFT convolution, cropped; normwise error bound, see
    docs/mathematics/convolution.md) or "auto": the FFT from
    ``_FIR_FFT_MIN_TAPS`` = 640 taps on, a fixed threshold, so the choice
    does not depend on the machine. The threshold is the measured crossover
    on the reference machine, 550-1250 taps over 1-64 signals of 4800-48000
    samples with 1 or 24 threads (docs/performance/data/phase94_fir_crossover.json).
    Phase 9.2 had used the convolution cost model here, which prices the
    generic direct method, not the SIMD FIR kernel: it chose the FFT from 127
    taps, up to 4.3x slower (Phase 9.4)."""
    if method not in ("auto", "direct", "fft"):
        raise ValueError(f"method must be 'auto', 'direct' or 'fft', got {method!r}")
    if method != "direct":
        a = L.as_array(x)
        t = L.real_vector(taps, np.float64, "taps")
        n = L.axis_length(a, axis) if a.ndim else 0
        if t.size and n and (method == "fft" or t.size >= _FIR_FFT_MIN_TAPS):
            return _fir_by_fft(t, a, axis, out, workers)
    return _rows_filter("rows_fir", [taps], x, axis, out, workers)


def _fir_by_fft(taps, x, axis, out, workers):
    """The first len(x) samples of the full linear convolution, by FFT."""
    dtype = _signal_dtype(x)
    rows, lead, n = L.as_rows(x, axis, dtype)
    out_rows, result = L.output_rows(lead, n, dtype, out, axis)
    t = L.ascontiguousarray(taps, dtype)
    full = np.empty((rows.shape[0], n + t.size - 1), dtype)
    getattr(_ext, f"rows_convolve_{c.suffix(dtype)}")(rows, t, full, _ext.ConvolutionMethod.fft, False,
                                                      L.workers(workers))
    out_rows[...] = full[:, :n]
    return L.restore(result, axis, out)


def _butter_apply(x, edges, btype, sample_rate, order, axis, out, workers):
    return sosfilt(butter(order, edges, btype, fs=sample_rate), x, axis=axis, out=out, workers=workers)


def lowpass(x, cutoff: float, sample_rate: float, order: int = 4, axis: int = -1, out=None, workers=None) -> np.ndarray:
    """Causal Butterworth low-pass (sections, from zero state) of order ``order``, along ``axis``."""
    return _butter_apply(x, cutoff, "lowpass", sample_rate, order, axis, out, workers)


def highpass(x, cutoff: float, sample_rate: float, order: int = 4, axis: int = -1, out=None, workers=None) -> np.ndarray:
    """Causal Butterworth high-pass of order ``order``, along ``axis``."""
    return _butter_apply(x, cutoff, "highpass", sample_rate, order, axis, out, workers)


def bandpass(x, low: float, high: float, sample_rate: float, order: int = 4, axis: int = -1, out=None,
             workers=None) -> np.ndarray:
    """Causal Butterworth band-pass (order 2*``order``), along ``axis``."""
    return _butter_apply(x, [low, high], "bandpass", sample_rate, order, axis, out, workers)


def bandstop(x, low: float, high: float, sample_rate: float, order: int = 4, axis: int = -1, out=None,
             workers=None) -> np.ndarray:
    """Causal Butterworth band-stop (order 2*``order``), along ``axis``."""
    return _butter_apply(x, [low, high], "bandstop", sample_rate, order, axis, out, workers)


# ------------------------------------------------------------------ analysis


def _grid(worN, fs):
    if np.ndim(worN) == 0:
        n = int(worN)
        if n < 1:
            raise ValueError("worN must be positive")
        return np.arange(n) * (fs / 2) / n
    return L.real_array(worN, np.float64, "worN")  # complex was truncated with a ComplexWarning (Phase 9.8, SC-022)


def freqz(b, a=1, worN=512, fs: float = 2.0):
    """Frequency response of b(z)/a(z). ``worN`` is a number of points spaced
    over [0, fs/2) or an array of frequencies (units of ``fs``). Returns (f, h)."""
    f = _grid(worN, fs)
    # Complex b or a raise TypeError; they were truncated with a ComplexWarning (Phase 9.8, SC-022).
    h = _ext.frequency_response_ba(np.atleast_1d(L.real_array(b, np.float64, "b")),
                                   np.atleast_1d(L.real_array(a, np.float64, "a")), L.ascontiguousarray(f), float(fs))
    return f, h


def sosfreqz(sos, worN=512, fs: float = 2.0):
    """Frequency response of second-order sections. Returns (f, h)."""
    f = _grid(worN, fs)
    h = _ext.frequency_response_sos(L.sos_array(sos, np.float64), L.ascontiguousarray(f), float(fs))
    return f, h


def roots(p) -> np.ndarray:
    """Roots of a polynomial with real coefficients, highest power first
    (as :func:`numpy.roots`), by the Aberth-Ehrlich iteration."""
    return _ext.polynomial_roots(np.atleast_1d(L.real_array(p, np.float64, "p")))  # complex was truncated with a ComplexWarning (Phase 9.8, SC-022)


def sos2zpk(sos):
    """Zeros, poles and gain of second-order sections (closed-form section roots)."""
    return _ext.sos_to_zpk(L.sos_array(sos, np.float64))


def is_stable(a=None, *, sos=None) -> bool:
    """True if every pole lies strictly inside the unit circle. Pass a
    denominator ``a`` (Schur-Cohn step-down test) or ``sos=`` (stability
    triangle per section); neither needs root finding."""
    if (a is None) == (sos is None):
        raise ValueError("pass exactly one of a or sos")
    if sos is not None:
        return _ext.is_stable_sos(L.sos_array(sos, np.float64))
    return _ext.is_stable_ba(np.atleast_1d(L.real_array(a, np.float64, "a")))  # complex was truncated with a ComplexWarning (Phase 9.8, SC-022)
