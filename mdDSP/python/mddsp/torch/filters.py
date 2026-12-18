"""Filtering, convolution and resampling on CPU tensors.

Each signal along ``dim`` is processed by the same compiled 1-D kernel as
:mod:`mddsp.filter`, from zero initial state; results are bit-identical to
the NumPy API. Coefficients are designed in double. FIR taps are rounded
once to the signal's precision; ``sosfilt``, ``lfilter`` and the Butterworth
helpers keep float64 coefficients and state also for float32 signals and
round only the output, as :func:`mddsp.filter.sosfilt`. These operators
have no CUDA implementation.
"""

import math
from typing import Optional

import numpy as np
import torch

from .. import convolution as _np_conv
from .. import filter as _np_filter
from ..audio import resample_poly as _np_resample_poly
from . import _ops
from .. import _common as _c
from .. import _layout as _L
from .. import _mddsp as _ext
from .interoperability import empty_result, from_numpy, no_gradient, to_numpy

__all__ = ["bandpass", "bandstop", "convolve", "correlate", "fir_filter", "highpass", "lfilter", "lowpass",
           "resample_poly", "sosfilt"]


def _w(workers):
    return _L.workers(workers)


def _real_out(dtype):
    return torch.float32 if dtype in (torch.float32, torch.float16) else torch.float64


def _same_layout_fake(x, dim, length=None):
    shape = list(x.shape)
    if length is not None:
        shape[dim] = length
    d = dim % x.dim()
    moved = shape[:d] + shape[d + 1:] + [shape[d]]
    return x.new_empty(moved, dtype=_real_out(x.dtype)).movedim(-1, d)


# ---- sosfilt / lfilter / fir_filter


def _out_for(x, dim):
    return empty_result(x.shape, dim, _real_out(x.dtype))


def _sosfilt_cpu(sos: torch.Tensor, x: torch.Tensor, dim: int, workers: int) -> torch.Tensor:
    out = _out_for(x, dim)
    _np_filter.sosfilt(to_numpy(sos), to_numpy(x), axis=dim, out=to_numpy(out), workers=workers)
    return out


def _sosfilt_fake(sos, x, dim, workers):
    return _same_layout_fake(x, dim)


_sosfilt_op = _ops.define("sosfilt", _sosfilt_cpu, _sosfilt_fake)


def _lfilter_cpu(b: torch.Tensor, a: torch.Tensor, x: torch.Tensor, dim: int, workers: int) -> torch.Tensor:
    out = _out_for(x, dim)
    _np_filter.lfilter(to_numpy(b), to_numpy(a), to_numpy(x), axis=dim, out=to_numpy(out), workers=workers)
    return out


def _lfilter_fake(b, a, x, dim, workers):
    return _same_layout_fake(x, dim)


_lfilter_op = _ops.define("lfilter", _lfilter_cpu, _lfilter_fake)


def _signal_np_dtype(t: torch.Tensor):
    return np.float32 if t.dtype in (torch.float32, torch.float16) else np.float64


def _fir_cpu(taps: torch.Tensor, x: torch.Tensor, dim: int, workers: int) -> torch.Tensor:
    out = _out_for(x, dim)
    if taps.dim() == 1:                                   # shared coefficients
        _np_filter.fir_filter(to_numpy(taps), to_numpy(x), axis=dim, out=to_numpy(out), workers=workers)
        return out
    xm = x.movedim(dim, -1)
    if xm.dim() >= 2 and xm.stride(-2) == 0 and xm.shape[-2] == taps.shape[0]:
        # The channels are one broadcast signal (LearnableFilterBank expands
        # its input to the F filters): filter the shared rows once per
        # filter, without materialising F copies of the input (it was copied
        # F times, Phase 9.1 audit M20). Direct form, as rows_fir_bank, so the
        # result is the same as for a materialised input.
        base = to_numpy(xm.select(-2, 0))
        om = out.movedim(dim, -1)
        tn = to_numpy(taps)
        for ch in range(taps.shape[0]):
            _np_filter.fir_filter(tn[ch], base, axis=-1, out=to_numpy(om.select(-2, ch)), workers=workers,
                                  method="direct")
        return out
    # Channel-specific coefficients (C, M): signal row r uses taps[r % C],
    # i.e. the channel is the last axis other than `dim`.
    dt = _signal_np_dtype(x)
    rows, lead, n = _L.as_rows(to_numpy(x), dim, np.dtype(dt))
    if not lead or lead[-1] != taps.shape[0]:
        raise ValueError(f"taps of shape {tuple(taps.shape)} need {taps.shape[0]} channels on the last axis "
                         f"other than dim; the signal has leading shape {tuple(lead)}")
    out_rows, _ = _L.output_rows(lead, n, np.dtype(dt), to_numpy(out), dim)
    getattr(_ext, f"rows_fir_bank_{'f32' if dt == np.float32 else 'f64'}")(
        np.ascontiguousarray(to_numpy(taps), dtype=dt), rows, out_rows, _L.workers(workers))
    return out


def _fir_fake(taps, x, dim, workers):
    if taps.dim() == 2:   # the real kernel's channel check (Phase 9.1 audit, L33)
        lead = [s for i, s in enumerate(x.shape) if i != dim % x.dim()]
        if not lead or lead[-1] != taps.shape[0]:
            raise ValueError(f"taps of shape {tuple(taps.shape)} need {taps.shape[0]} channels on the last axis "
                             f"other than dim; the signal has leading shape {tuple(lead)}")
    return _same_layout_fake(x, dim)


def _rows_of(t: torch.Tensor, dim: int) -> torch.Tensor:
    """(rows, n) view or copy with the signal axis last (differentiable)."""
    m = t.movedim(dim, -1)
    return m.reshape(-1, m.shape[-1])


def _fir_setup(ctx, inputs, output):
    taps, x, ctx.dim, ctx.workers = inputs
    ctx.save_for_backward(taps if ctx.needs_input_grad[1] else None, x if ctx.needs_input_grad[0] else None)
    ctx.taps_shape = tuple(taps.shape)
    ctx.taps_dtype = taps.dtype


# Internal switch for measurements (benchmarks/python/phase93_filterbank_memory.py):
# False restores the general path that materialises broadcast inputs.
_BROADCAST_TAP_GRAD = True


def _fir_backward(ctx, g):
    # grad_x = R fir(h, R g) (time-reversed filter); grad_h[k] = sum_n g[n] x[n-k]
    # summed over the signals sharing h (docs/math/differentiable-dsp.md §6).
    taps, x = ctx.saved_tensors
    grad_taps = grad_x = None
    if ctx.needs_input_grad[1]:
        grad_x = _fir_op(taps, g.flip(ctx.dim), ctx.dim, ctx.workers).flip(ctx.dim)
    if ctx.needs_input_grad[0]:
        xm = x.movedim(ctx.dim, -1)
        if (_BROADCAST_TAP_GRAD and len(ctx.taps_shape) == 2 and xm.dim() >= 2 and xm.stride(-2) == 0
                and ctx.taps_shape[0] > 1):
            # The channels are one broadcast signal (LearnableFilterBank): use the
            # shared rows once. _rows_of(x) materialised F copies of the input
            # (16 MB per batch for F = 16 in the Phase 9 experiment; Phase 9.3).
            grad_taps = _tap_grad_broadcast(g.movedim(ctx.dim, -1), xm.select(-2, 0).to(g.dtype),
                                            ctx.taps_shape[-1], ctx.workers)
            return grad_taps.to(ctx.taps_dtype), grad_x, None, None
        per_row = _tap_grad(_rows_of(g, ctx.dim), _rows_of(x.to(g.dtype), ctx.dim), ctx.taps_shape[-1],
                            ctx.workers)
        if len(ctx.taps_shape) == 1:
            grad_taps = per_row.sum(0)
        else:
            grad_taps = per_row.reshape(-1, ctx.taps_shape[0], ctx.taps_shape[1]).sum(0)
        grad_taps = grad_taps.to(ctx.taps_dtype)
    return grad_taps, grad_x, None, None


_fir_op = _ops.define("fir_filter", _fir_cpu, _fir_fake, backward=_fir_backward, setup_context=_fir_setup)


# ---- coefficient gradient kernel: out[r, k] = sum_n g[r, n] x[r, n-k], k < num_taps


def _tap_grad_cpu(g: torch.Tensor, x: torch.Tensor, num_taps: int, workers: int) -> torch.Tensor:
    if g.dim() != 2 or x.dim() != 2 or g.shape[0] != x.shape[0]:
        raise ValueError("fir_tap_grad expects (rows, n) tensors with equal row counts")
    out = torch.empty(g.shape[0], num_taps, dtype=_real_out(g.dtype), device="cpu")
    dt = _signal_np_dtype(g)
    getattr(_ext, f"rows_fir_tap_grad_{'f32' if dt == np.float32 else 'f64'}")(
        np.ascontiguousarray(to_numpy(g), dtype=dt), np.ascontiguousarray(to_numpy(x), dtype=dt), to_numpy(out),
        _L.workers(workers))
    return out


def _tap_grad_fake(g, x, num_taps, workers):
    if g.dim() != 2 or x.dim() != 2 or g.shape[0] != x.shape[0]:
        raise ValueError("fir_tap_grad expects (rows, n) tensors with equal row counts")
    return g.new_empty(g.shape[0], num_taps, dtype=_real_out(g.dtype))


def _tap_grad_setup(ctx, inputs, output):
    g, x, ctx.num_taps, ctx.workers = inputs
    ctx.save_for_backward(g if ctx.needs_input_grad[1] else None, x if ctx.needs_input_grad[0] else None)
    ctx.ng, ctx.nx = g.shape[1], x.shape[1]


def _tap_grad_backward(ctx, v):
    # The kernel is bilinear in (g, x); both VJPs are FIR filters with
    # per-row coefficients v (§6, "Higher order").
    g, x = ctx.saved_tensors
    grad_g = grad_x = None
    if ctx.needs_input_grad[0]:
        xp = torch.nn.functional.pad(x, (0, ctx.ng - ctx.nx)) if ctx.ng > ctx.nx else x[:, :ctx.ng]
        grad_g = _fir_op(v, xp, -1, ctx.workers)
    if ctx.needs_input_grad[1]:
        grad_x = _fir_op(v, g.flip(-1), -1, ctx.workers).flip(-1)[:, :ctx.nx]
        if ctx.nx > ctx.ng:
            # x[n - k] is read only for n < len(g): later samples get zero
            # gradient. The result had len(g) columns, not len(x) (L33).
            grad_x = torch.nn.functional.pad(grad_x, (0, ctx.nx - ctx.ng))
    return grad_g, grad_x, None, None


_tap_grad_op = _ops.define("fir_tap_grad", _tap_grad_cpu, _tap_grad_fake, backward=_tap_grad_backward,
                           setup_context=_tap_grad_setup)


# Coefficient gradient: direct sum (rows_fir_tap_grad, L*M multiply-adds per
# row in double) or FFT correlation (O(L' log L') per row with mdDSP's real
# FFT). Crossovers measured in Phase 9 (96 rows x 16000 samples, float32;
# Phase 9 report section 6): FFT is faster from M ~ 12 on one thread and
# from M ~ 54 with all threads. Both are within float32 rounding of a float64
# reference (2.5e-8 direct, 2.7e-7 FFT, normwise).
_TAP_GRAD_FFT_MIN_TAPS = {1: 16, "threads": 64, "threads_few_rows": 16}


def _tap_grad_threshold(workers: int, rows: int) -> int:
    """Taps from which the coefficient gradient uses the FFT. With threads,
    the direct kernel parallelises over rows, so it stays faster up to 64
    taps only when there are enough rows to share; with fewer than 4 rows
    the FFT was faster from 31 taps (2.5x at 63; Phase 9.4,
    docs/performance/data/phase94_fir_crossover.json)."""
    if workers == 1:
        return _TAP_GRAD_FFT_MIN_TAPS[1]
    return _TAP_GRAD_FFT_MIN_TAPS["threads"] if rows >= 4 else _TAP_GRAD_FFT_MIN_TAPS["threads_few_rows"]


def _tap_grad_fft(g: torch.Tensor, x: torch.Tensor, num_taps: int, workers: int) -> torch.Tensor:
    """out[r, k] = sum_n g[r, n] x[r, n - k] by circular correlation of
    zero-padded rows: size >= len(g) + M - 1 >= len(x) + M - 1 keeps the
    wrapped negative lags on zeros. Uses the differentiable rfft/irfft
    operators, so second derivatives still work."""
    from .transforms import _irfft_op, _rfft_op
    size = 1 << (g.shape[-1] + num_taps - 2).bit_length()
    gp = torch.nn.functional.pad(g, (0, size - g.shape[-1]))
    xp = torch.nn.functional.pad(x, (0, size - x.shape[-1]))
    spec = _rfft_op(gp, -1, "backward", workers) * _rfft_op(xp, -1, "backward", workers).conj()
    return _irfft_op(spec, size, -1, "backward", workers)[..., :num_taps]


def _tap_grad(g: torch.Tensor, x: torch.Tensor, num_taps: int, workers: int) -> torch.Tensor:
    w = _L.workers(workers)
    threshold = _tap_grad_threshold(w, g.shape[0] if g.dim() == 2 else g.reshape(-1, g.shape[-1]).shape[0])
    if num_taps >= threshold and g.shape[-1] >= num_taps:
        return _tap_grad_fft(g, x, num_taps, workers)
    return _tap_grad_op(g, x, num_taps, workers)


def _tap_grad_broadcast(g: torch.Tensor, x: torch.Tensor, num_taps: int, workers: int) -> torch.Tensor:
    """grad_h[f, k] = sum over the leading axes of sum_n g[..., f, n] x[..., n - k]
    for g (..., F, n) and one shared x (..., n): the coefficient gradient of
    per-channel filters applied to a broadcast signal, without copying x per
    filter. The same per-row values and summation order as the general path,
    so the result is bitwise identical to it."""
    f, n = g.shape[-2], g.shape[-1]
    g3 = g.reshape(-1, f, n)
    x2 = x.reshape(-1, x.shape[-1])
    w = _L.workers(workers)
    threshold = _tap_grad_threshold(w, g.shape[0] if g.dim() == 2 else g.reshape(-1, g.shape[-1]).shape[0])
    if num_taps >= threshold and n >= num_taps:
        # One spectrum of x, broadcast over the filters.
        return _tap_grad_fft(g3, x2.unsqueeze(-2), num_taps, workers).sum(0)
    # Direct kernel per filter: the shared rows x2 and one (rows, n) slice of g.
    return torch.stack([_tap_grad_op(g3[:, i, :].contiguous(), x2, num_taps, workers).sum(0) for i in range(f)])


def _coeffs(v, like: torch.Tensor, name: str = "sosfilt") -> torch.Tensor:
    """Coefficients as a CPU tensor (double; sosfilt/lfilter keep them in double for every signal type)."""
    if isinstance(v, torch.Tensor):
        no_gradient("filter coefficients", v)
        _ops.require_cpu(name, v)
        if v.is_complex():  # truncated to the real part before (Phase 9.8, SC-022)
            raise TypeError(f"{name}: filter coefficients must be real")
        return v
    return torch.from_numpy(_L.real_array(v, np.float64, f"{name} coefficients"))


def _taps(v) -> torch.Tensor:
    """FIR coefficients: a tensor keeps its autograd graph (learnable taps)."""
    if isinstance(v, torch.Tensor):
        _ops.require_cpu("fir_filter taps", v)
        if v.dim() not in (1, 2) or v.shape[-1] < 1:
            raise ValueError("taps must have shape (num_taps,) or (channels, num_taps)")
        if v.is_complex():  # Phase 9.8, SC-022
            raise TypeError("fir_filter: taps must be real")
        return v
    return torch.from_numpy(_L.real_array(v, np.float64, "taps"))


@_ops.tensor_args('x')
def sosfilt(sos, x: torch.Tensor, dim: int = -1, workers: Optional[int] = None) -> torch.Tensor:
    """Filter every signal along ``dim`` with second-order sections ``sos``
    (shape (n_sections, 6)) from zero initial state."""
    no_gradient("sosfilt", x)
    _ops.require_cpu("sosfilt", x)
    return _sosfilt_op(_coeffs(sos, x, "sosfilt"), x, dim, _w(workers))


@_ops.tensor_args('x')
def lfilter(b, a, x: torch.Tensor, dim: int = -1, workers: Optional[int] = None) -> torch.Tensor:
    """Filter every signal along ``dim`` with b(z)/a(z) from zero initial state."""
    no_gradient("lfilter", x)
    _ops.require_cpu("lfilter", x)
    return _lfilter_op(_coeffs(b, x, "lfilter"), _coeffs(a, x, "lfilter"), x, dim, _w(workers))


@_ops.tensor_args('x')
def fir_filter(taps, x: torch.Tensor, dim: int = -1, workers: Optional[int] = None) -> torch.Tensor:
    """FIR-filter every signal along ``dim`` (zero initial state, output
    length = input length). Shared (M,) taps use :func:`mddsp.filter.fir_filter`
    with ``method="auto"`` (direct form below 640 taps, FFT from 640 on);
    per-channel (C, M) taps use the direct form.

    ``taps`` of shape (M,) is shared by all signals; shape (C, M) gives each
    channel its own coefficients, the channel being the last axis other
    than ``dim`` (e.g. x of shape (batch, C, n)). Differentiable with respect
    to ``x`` and to tensor ``taps``."""
    if x.is_complex():
        # Per-channel (C, M) taps dropped the imaginary part (with a warning),
        # 1-D taps raised: both raise now, before dispatch, so the fake kernel
        # agrees (Phase 9.8, SC-020).
        raise TypeError("fir_filter: complex signals are not supported (filter real and imaginary parts separately)")
    _ops.require_cpu("fir_filter", x)
    return _fir_op(_taps(taps), x, dim, _w(workers))


def _butter(x, edges, btype, sample_rate, order, dim, workers):
    return sosfilt(_np_filter.butter(order, edges, btype, fs=sample_rate), x, dim=dim, workers=workers)


@_ops.tensor_args('x')
def lowpass(x: torch.Tensor, cutoff: float, sample_rate: float, order: int = 4, dim: int = -1,
            workers: Optional[int] = None) -> torch.Tensor:
    """Causal Butterworth low-pass along ``dim`` (as :func:`mddsp.filter.lowpass`)."""
    return _butter(x, cutoff, "lowpass", sample_rate, order, dim, workers)


@_ops.tensor_args('x')
def highpass(x: torch.Tensor, cutoff: float, sample_rate: float, order: int = 4, dim: int = -1,
             workers: Optional[int] = None) -> torch.Tensor:
    """Causal Butterworth high-pass along ``dim``."""
    return _butter(x, cutoff, "highpass", sample_rate, order, dim, workers)


@_ops.tensor_args('x')
def bandpass(x: torch.Tensor, low: float, high: float, sample_rate: float, order: int = 4, dim: int = -1,
             workers: Optional[int] = None) -> torch.Tensor:
    """Causal Butterworth band-pass (order 2*``order``) along ``dim``."""
    return _butter(x, [low, high], "bandpass", sample_rate, order, dim, workers)


@_ops.tensor_args('x')
def bandstop(x: torch.Tensor, low: float, high: float, sample_rate: float, order: int = 4, dim: int = -1,
             workers: Optional[int] = None) -> torch.Tensor:
    """Causal Butterworth band-stop (order 2*``order``) along ``dim``."""
    return _butter(x, [low, high], "bandstop", sample_rate, order, dim, workers)


# ---- convolution / correlation


_MODES = ("full", "same", "valid")


def _conv_cpu(a: torch.Tensor, b: torch.Tensor, mode: str, method: str, correlate: bool, dim: int,
              workers: int) -> torch.Tensor:
    f = _np_conv.correlate if correlate else _np_conv.convolve
    return from_numpy(np.asarray(f(to_numpy(a), to_numpy(b), mode=mode, method=method, axis=dim, workers=workers)))


def _conv_fake(a, b, mode, method, correlate, dim, workers):
    na, nb = a.shape[dim], b.shape[0]
    length = {"full": na + nb - 1, "same": na, "valid": abs(na - nb) + 1}[mode]
    single = a.dtype in (torch.float32, torch.float16) and b.dtype in (torch.float32, torch.float16)
    shape = list(a.shape)
    shape[dim] = length
    d = dim % a.dim()
    moved = shape[:d] + shape[d + 1:] + [shape[d]]
    return a.new_empty(moved, dtype=torch.float32 if single else torch.float64).movedim(-1, d)


def _conv_setup(ctx, inputs, output):
    a, b, ctx.mode, ctx.method, ctx.correlate, ctx.dim, ctx.workers = inputs
    ctx.save_for_backward(a if ctx.needs_input_grad[1] else None, b if ctx.needs_input_grad[0] else None)
    ctx.na, ctx.nb = a.shape[ctx.dim], b.shape[0]
    ctx.a_dtype, ctx.b_dtype = a.dtype, b.dtype


def _conv_backward(ctx, g):
    # Embed g in the full-length result (adjoint of the mode's crop), then
    # grad_a = correlate(g~, k, "valid") and grad_k = sum_rows tap_grad(g~, a)
    # with k = b (convolve) or reverse(b) (correlate) (§7).
    a, b = ctx.saved_tensors
    full = ctx.na + ctx.nb - 1
    start = {"full": 0, "same": (ctx.nb - 1) // 2, "valid": min(ctx.na, ctx.nb) - 1}[ctx.mode]
    gm = g.movedim(ctx.dim, -1)
    gt = torch.nn.functional.pad(gm, (start, full - start - gm.shape[-1])).movedim(-1, ctx.dim)
    grad_a = grad_b = None
    if ctx.needs_input_grad[0]:
        k = b.flip(0) if ctx.correlate else b
        grad_a = _conv_op(gt, k.to(gt.dtype), "valid", ctx.method, True, ctx.dim, ctx.workers).to(ctx.a_dtype)
    if ctx.needs_input_grad[1]:
        gk = _tap_grad(_rows_of(gt, ctx.dim), _rows_of(a.to(gt.dtype), ctx.dim), ctx.nb, ctx.workers).sum(0)
        grad_b = (gk.flip(0) if ctx.correlate else gk).to(ctx.b_dtype)
    return grad_a, grad_b, None, None, None, None, None


_conv_op = _ops.define("convolve", _conv_cpu, _conv_fake, backward=_conv_backward, setup_context=_conv_setup)


def _conv(name, a, b, mode, method, correlate, dim, workers):
    _ops.require_cpu(name, a, b)
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    if not isinstance(b, torch.Tensor):
        b = torch.from_numpy(_L.real_array(b, np.float64, "b"))  # complex was truncated with a ComplexWarning (Phase 9.8, SC-022)
    if b.dim() != 1:
        raise ValueError("b must be a 1-D kernel (applied to every signal of a along dim)")
    # "valid" with a kernel longer than the signal: |na - nb| + 1 samples, as
    # the NumPy API (SciPy semantics); this raised ValueError (Phase 9.6, B5).
    return _conv_op(a, b, mode, method, correlate, dim, _w(workers))


@_ops.tensor_args('a')
def convolve(a: torch.Tensor, b, mode: str = "full", method: str = "auto", dim: int = -1,
             workers: Optional[int] = None) -> torch.Tensor:
    """Linear convolution of every signal of ``a`` along ``dim`` with the 1-D
    kernel ``b``. Differentiable with respect to ``a`` and a tensor ``b``."""
    return _conv("convolve", a, b, mode, method, False, dim, workers)


@_ops.tensor_args('a')
def correlate(a: torch.Tensor, b, mode: str = "full", method: str = "auto", dim: int = -1,
              workers: Optional[int] = None) -> torch.Tensor:
    """Cross-correlation as :func:`scipy.signal.correlate` (1-D ``b``).
    Differentiable with respect to ``a`` and a tensor ``b``."""
    return _conv("correlate", a, b, mode, method, True, dim, workers)


# ---- resampling


def _resample_cpu(x: torch.Tensor, up: int, down: int, beta: float, dim: int, workers: int) -> torch.Tensor:
    return from_numpy(np.asarray(_np_resample_poly(to_numpy(x), up, down, beta, axis=dim, workers=workers)))


def _resample_fake(x, up, down, beta, dim, workers):
    g = math.gcd(up, down)
    n = x.shape[dim]
    return _same_layout_fake(x, dim, (n * (up // g) + (down // g) - 1) // (down // g))


_resample_op = _ops.define("resample_poly", _resample_cpu, _resample_fake)


@_ops.tensor_args('x')
def resample_poly(x: torch.Tensor, up: int, down: int, kaiser_beta: float = 5.0, dim: int = -1,
                  workers: Optional[int] = None) -> torch.Tensor:
    """Rational resampling of every signal along ``dim``, as
    :func:`scipy.signal.resample_poly` with its default Kaiser window."""
    no_gradient("resample_poly", x)
    _ops.require_cpu("resample_poly", x)
    up, down = _c.integer(up, "up"), _c.integer(down, "down")
    if up < 1 or down < 1:
        raise ValueError("up and down must be positive")
    return _resample_op(x, int(up), int(down), float(kaiser_beta), dim, _w(workers))
