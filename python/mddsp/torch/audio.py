"""Audio features on CPU tensors: spectrograms, mel spectrogram, MFCC, LFCC,
power_to_db and normalisation.

Same definitions as :mod:`mddsp.audio` (librosa conventions: Slaney mel
scale and normalisation by default, centred frames with zero padding,
periodic Hann window). The signal axis ``dim`` is replaced by trailing
``(frames, n)`` axes. float32 input gives float32 output; sums are
accumulated in double. No CUDA implementation.
"""

from typing import Optional

import numpy as np
import torch

from .. import _common as _c
from .. import _layout as _L
from .. import _mddsp as _ext
from .. import audio as _np_audio
from . import _ops
from .interoperability import from_numpy, no_gradient, to_numpy

__all__ = ["lfcc", "mel_spectrogram", "mfcc", "normalize_peak", "normalize_rms", "power_to_db", "spectrogram"]


def _w(workers):
    return _L.workers(workers)


def _out_dtype(dtype):
    return torch.float32 if dtype in (torch.float32, torch.float16) else torch.float64


def _frames_fake(x, dim, n_fft, hop, center, width):
    frames = _ext.spectrogram_frames(x.shape[dim], n_fft, hop, center)
    lead = [s for i, s in enumerate(x.shape) if i != dim % x.dim()]
    return x.new_empty(lead + [frames, width], dtype=_out_dtype(x.dtype))


# kind: 0 = power/magnitude spectrogram, 1 = mel energies, 2 = MFCC, 3 = LFCC.
def _features_cpu(x: torch.Tensor, kind: int, sample_rate: float, n_fft: int, hop: int, n_bands: int, n_coeffs: int,
                  fmin: float, fmax: float, htk: bool, slaney_norm: bool, center: bool, power: float, top_db: float,
                  dim: int, workers: int) -> torch.Tensor:
    a = to_numpy(x)
    top = None if top_db < 0 else top_db
    norm = "slaney" if slaney_norm else None
    if kind == 0:
        r = _np_audio.spectrogram(a, n_fft, hop, center, power, axis=dim, workers=workers)
    elif kind == 1:
        r = _np_audio.mel_spectrogram(a, sample_rate, n_fft, hop, n_bands, fmin, fmax, htk, norm, center, power,
                                      axis=dim, workers=workers)
    elif kind == 2:
        r = _np_audio.mfcc(a, sample_rate, n_coeffs, n_fft, hop, n_bands, fmin, fmax, htk, top, center, axis=dim,
                           workers=workers)
    else:
        r = _np_audio.lfcc(a, sample_rate, n_coeffs, n_fft, hop, n_bands, fmin, fmax, top, center, axis=dim,
                           workers=workers)
    return from_numpy(np.asarray(r))


def _features_fake(x, kind, sample_rate, n_fft, hop, n_bands, n_coeffs, fmin, fmax, htk, slaney_norm, center, power,
                   top_db, dim, workers):
    width = n_fft // 2 + 1 if kind == 0 else (n_bands if kind == 1 else n_coeffs)
    return _frames_fake(x, dim, n_fft, hop, center, width)


_features_op = _ops.define("audio_features", _features_cpu, _features_fake)


def _check(name, x):
    no_gradient(name, x)
    _ops.require_cpu(name, x)
    if x.is_complex():
        raise TypeError(f"{name} needs real input")
    if x.dim() == 0:
        raise ValueError("expected a tensor with at least one dimension")


def _fmax(fmax, sample_rate):
    return float(sample_rate) / 2 if fmax is None else float(fmax)


def _top(top_db):
    # -1 is the internal "no floor" marker, so a negative top_db must be
    # rejected here: it silently disabled the floor, where the NumPy API
    # raises (Phase 9.1 audit, L17).
    if top_db is None:
        return -1.0
    t = float(top_db)
    if not t >= 0:
        raise ValueError(f"top_db must be non-negative or None, got {top_db!r}")
    return t


@_ops.tensor_args('x')
def spectrogram(x: torch.Tensor, n_fft: int = 2048, hop_length: int = 512, center: bool = True, power: float = 2.0,
                dim: int = -1, workers: Optional[int] = None) -> torch.Tensor:
    """``|STFT|^power`` (periodic Hann) of every signal along ``dim``:
    shape (..., frames, n_fft//2 + 1)."""
    _check("spectrogram", x)
    return _features_op(x, 0, 0.0, _c.integer(n_fft, "n_fft"), _c.integer(hop_length, "hop_length"), 0, 0, 0.0, 0.0, False, True, bool(center),
                        float(power), -1.0, dim, _w(workers))


@_ops.tensor_args('x')
def mel_spectrogram(x: torch.Tensor, sample_rate: float, n_fft: int = 2048, hop_length: int = 512, n_mels: int = 128,
                    fmin: float = 0.0, fmax: Optional[float] = None, htk: bool = False, norm: Optional[str] = "slaney",
                    center: bool = True, power: float = 2.0, dim: int = -1,
                    workers: Optional[int] = None) -> torch.Tensor:
    """Mel-band energies of every signal along ``dim``: (..., frames, n_mels)."""
    _check("mel_spectrogram", x)
    if norm not in ("slaney", None):
        raise ValueError("norm must be 'slaney' or None")
    return _features_op(x, 1, float(sample_rate), _c.integer(n_fft, "n_fft"), _c.integer(hop_length, "hop_length"), _c.integer(n_mels, "n_mels"), 0, float(fmin),
                        _fmax(fmax, sample_rate), bool(htk), norm == "slaney", bool(center), float(power), -1.0, dim,
                        _w(workers))


@_ops.tensor_args('x')
def mfcc(x: torch.Tensor, sample_rate: float, n_mfcc: int = 20, n_fft: int = 2048, hop_length: int = 512,
         n_mels: int = 128, fmin: float = 0.0, fmax: Optional[float] = None, htk: bool = False,
         top_db: Optional[float] = 80.0, center: bool = True, dim: int = -1,
         workers: Optional[int] = None) -> torch.Tensor:
    """Mel-frequency cepstral coefficients of every signal along ``dim``:
    (..., frames, n_mfcc); orthonormal DCT-II of power_to_db(mel), with the
    top_db floor relative to each signal's maximum."""
    _check("mfcc", x)
    if not 1 <= n_mfcc <= n_mels:
        raise ValueError("need 1 <= n_mfcc <= n_mels")
    return _features_op(x, 2, float(sample_rate), _c.integer(n_fft, "n_fft"), _c.integer(hop_length, "hop_length"), _c.integer(n_mels, "n_mels"), _c.integer(n_mfcc, "n_mfcc"), float(fmin),
                        _fmax(fmax, sample_rate), bool(htk), True, bool(center), 2.0, _top(top_db), dim, _w(workers))


@_ops.tensor_args('x')
def lfcc(x: torch.Tensor, sample_rate: float, n_lfcc: int = 20, n_fft: int = 2048, hop_length: int = 512,
         n_filters: int = 128, fmin: float = 0.0, fmax: Optional[float] = None, top_db: Optional[float] = 80.0,
         center: bool = True, dim: int = -1, workers: Optional[int] = None) -> torch.Tensor:
    """Linear-frequency cepstral coefficients (filters equally spaced in Hz)."""
    _check("lfcc", x)
    if not 1 <= n_lfcc <= n_filters:
        raise ValueError("need 1 <= n_lfcc <= n_filters")
    return _features_op(x, 3, float(sample_rate), _c.integer(n_fft, "n_fft"), _c.integer(hop_length, "hop_length"), _c.integer(n_filters, "n_filters"), _c.integer(n_lfcc, "n_lfcc"),
                        float(fmin), _fmax(fmax, sample_rate), False, True, bool(center), 2.0, _top(top_db), dim,
                        _w(workers))


# ---- element-wise / per-signal


def _ptd_cpu(s: torch.Tensor, ref: float, amin: float, top_db: float) -> torch.Tensor:
    return from_numpy(np.asarray(_np_audio.power_to_db(to_numpy(s), ref, amin, None if top_db < 0 else top_db)))


def _ptd_fake(s, ref, amin, top_db):
    return s.new_empty(s.shape, dtype=_out_dtype(s.dtype))


_ptd_op = _ops.define("power_to_db", _ptd_cpu, _ptd_fake)


@_ops.tensor_args('s')
def power_to_db(s: torch.Tensor, ref: float = 1.0, amin: float = 1e-10, top_db: Optional[float] = 80.0) -> torch.Tensor:
    """10 log10(max(amin, S)/ref), floored at max - top_db over the whole tensor (as librosa)."""
    _check("power_to_db", s)
    return _ptd_op(s, float(ref), float(amin), _top(top_db))


def _norm_cpu(x: torch.Tensor, rms: bool, level: float, dim: int, workers: int) -> torch.Tensor:
    # Scale factors from mdDSP (sums in double), the product in PyTorch: the
    # same IEEE multiplication as the NumPy API, into PyTorch-allocated memory.
    a = to_numpy(x)
    sig = _np_audio._signals(a)
    target = _np_audio._rms_level(level) if rms else _np_audio._peak_level(level)
    if sig.size == 0:
        return from_numpy(sig.copy())
    stat = _np_audio._rms(sig, dim, workers) if rms else _np_audio._peaks(sig, dim)
    f, fits = _np_audio._factors_fit(sig, stat, target)
    if not fits:
        # Extreme scales (factor not representable) or NaN/Inf: the same
        # two-step computation as the NumPy API (Phase 9.2).
        return from_numpy(_np_audio._normalized(sig, dim, stat, target))
    xt = x if x.dtype == _out_dtype(x.dtype) else x.to(_out_dtype(x.dtype))
    return torch.mul(xt, torch.from_numpy(f.astype(sig.dtype))).contiguous()


def _norm_fake(x, rms, level, dim, workers):
    return x.new_empty(x.shape, dtype=_out_dtype(x.dtype))


_norm_op = _ops.define("normalize", _norm_cpu, _norm_fake)


@_ops.tensor_args('x')
def normalize_peak(x: torch.Tensor, peak: float = 1.0, dim: int = -1) -> torch.Tensor:
    """Scale every signal along ``dim`` to ``max |x| = peak`` (all-zero signals unchanged)."""
    _check("normalize_peak", x)
    return _norm_op(x, False, float(peak), dim, 1)


@_ops.tensor_args('x')
def normalize_rms(x: torch.Tensor, rms_db: float = -20.0, dim: int = -1, workers: Optional[int] = None) -> torch.Tensor:
    """Scale every signal along ``dim`` to an RMS level of ``rms_db`` dB re 1
    (silent signals unchanged); the sum of squares is accumulated in double."""
    _check("normalize_rms", x)
    return _norm_op(x, True, float(rms_db), dim, _w(workers))
