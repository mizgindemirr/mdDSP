"""Audio features, pitch, voice activity and resampling.

Conventions follow librosa's documented definitions (Slaney mel scale and
area-normalised filters by default, power spectrogram, dB with ref=1,
amin=1e-10, top_db=80, orthonormal DCT-II for MFCC), but feature matrices
have one row per frame, i.e. shape (frames, features), which is the transpose
of librosa's layout. Compatibility with librosa itself has not been verified
against librosa (it is not a test dependency); the definitions are tested
against independent NumPy implementations.

The brief's call works as written::

    features = mddsp.audio.mfcc(filtered, sample_rate=16000, n_mfcc=40)
"""

from __future__ import annotations

import warnings

import numpy as np

from . import _common as c
from . import _layout as L
from . import _mddsp as _ext

__all__ = [
    "autocorrelation", "de_emphasis", "hz_to_mel", "lfcc", "linear_filterbank", "mel_filterbank", "mel_spectrogram",
    "mel_to_hz", "mfcc", "normalize_peak", "normalize_rms", "peak_scale", "pitch_yin", "power_to_db", "pre_emphasis", "rms_scale",
    "resample_poly", "Resampler", "spectral_centroid", "spectral_entropy", "spectral_flatness", "spectral_flux",
    "spectral_rolloff", "spectrogram", "voice_activity",
]


def _scale(htk: bool):
    return _ext.MelScale.htk if htk else _ext.MelScale.slaney


def _f64(x, name="x"):
    a = L.asarray(x)
    c.real_dtype(a.dtype)
    return c.real_1d(a, name, np.dtype(np.float64))


def hz_to_mel(hz, htk: bool = False):
    """Hz to mel (Slaney by default; HTK: 2595 log10(1 + f/700))."""
    return np.vectorize(lambda v: _ext.hz_to_mel(float(v), _scale(htk)), otypes=[float])(hz)


def mel_to_hz(mel, htk: bool = False):
    """Inverse of :func:`hz_to_mel`."""
    return np.vectorize(lambda v: _ext.mel_to_hz(float(v), _scale(htk)), otypes=[float])(mel)


def mel_filterbank(sample_rate, n_fft=2048, n_mels=128, fmin=0.0, fmax=None, htk=False, norm="slaney"):
    """Triangular mel filters, shape (n_mels, n_fft//2 + 1) (as librosa.filters.mel)."""
    fmax = sample_rate / 2 if fmax is None else fmax
    if norm not in ("slaney", None):
        raise ValueError("norm must be 'slaney' or None")
    bank = _ext.mel_filterbank(float(sample_rate), c.integer(n_fft, "n_fft"), c.integer(n_mels, "n_mels"), float(fmin), float(fmax), _scale(htk),
                               norm == "slaney")
    empty = int(np.count_nonzero(~np.any(bank != 0, axis=1)))
    if empty:
        # As librosa: such bands are -inf dB (floored at top_db) and distort MFCCs.
        warnings.warn(f"mel_filterbank: {empty} of {n_mels} filters are empty; "
                      "use fewer mels or a larger n_fft", UserWarning, stacklevel=2)
    return bank


def linear_filterbank(sample_rate, n_fft=2048, n_filters=128, fmin=0.0, fmax=None, norm="slaney"):
    """Triangular filters equally spaced in Hz (for LFCC). Same checks as
    :func:`mel_filterbank`: ``norm`` must be "slaney" or None, and empty
    filters warn (both were missing, Phase 9.1 audit L18)."""
    fmax = sample_rate / 2 if fmax is None else fmax
    if norm not in ("slaney", None):
        raise ValueError("norm must be 'slaney' or None")
    bank = _ext.linear_filterbank(float(sample_rate), c.integer(n_fft, "n_fft"), c.integer(n_filters, "n_filters"), float(fmin), float(fmax),
                                  norm == "slaney")
    empty = int(np.count_nonzero(~np.any(bank != 0, axis=1)))
    if empty:
        warnings.warn(f"linear_filterbank: {empty} of {n_filters} filters are empty; "
                      "use fewer filters or a larger n_fft", UserWarning, stacklevel=2)
    return bank


def _top_db(top_db):
    return float("inf") if top_db is None else float(top_db)


def _frames_rows(y, n_fft, hop_length, center, power, bank, filters, axis, workers):
    """Batch (mel/linear) spectrogram: (rows, frames*filters), leading shape, frames."""
    a = L.as_array(y)
    dtype = c.real_dtype(a.dtype)
    rows, lead, n = L.as_rows(a, axis, dtype, "y")
    if n == 0:
        raise ValueError("y is empty along the axis")
    frames = _ext.spectrogram_frames(n, c.integer(n_fft, "n_fft"), c.integer(hop_length, "hop_length"), bool(center))
    width = filters if bank.size else c.integer(n_fft, "n_fft") // 2 + 1
    out = np.empty(tuple(lead) + (frames * width,), dtype=dtype)
    out_rows = out.reshape(-1, frames * width) if frames * width else out.reshape(rows.shape[0], 0)
    getattr(_ext, f"rows_spectrogram_{c.suffix(dtype)}")(rows, c.integer(n_fft, "n_fft"), c.integer(hop_length, "hop_length"), bool(center),
                                                         float(power), L.ascontiguousarray(bank, np.float64),
                                                         int(filters), out_rows, L.workers(workers))
    return out_rows, tuple(lead), frames, width, dtype


def _shape(out_rows, lead, frames, width):
    return out_rows.reshape(tuple(lead) + (frames, width))


def spectrogram(y, n_fft=2048, hop_length=512, center=True, power=2.0, axis: int = -1, workers=None):
    """``|STFT|^power`` with a periodic Hann window of every signal along
    ``axis``: shape (..., frames, n_fft//2 + 1), the signal axis replaced by
    trailing frame and bin axes; frames centred on t*hop_length when
    ``center`` (zero padding). float32 in, float32 out."""
    r, lead, frames, width, _ = _frames_rows(y, n_fft, hop_length, center, power, np.zeros(0), 0, axis, workers)
    return _shape(r, lead, frames, width)


def mel_spectrogram(y, sample_rate, n_fft=2048, hop_length=512, n_mels=128, fmin=0.0, fmax=None, htk=False,
                    norm="slaney", center=True, power=2.0, axis: int = -1, workers=None):
    """Mel-band energies of every signal along ``axis``, shape (..., frames, n_mels)."""
    bank = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax, htk, norm)
    r, lead, frames, width, _ = _frames_rows(y, n_fft, hop_length, center, power, bank, n_mels, axis, workers)
    return _shape(r, lead, frames, width)


def power_to_db(s, ref=1.0, amin=1e-10, top_db=80.0):
    """10 log10(max(amin, S)) - 10 log10(max(amin, abs(ref))), floored at
    max - top_db over the whole array (``top_db=None`` disables), as
    librosa. NaN ``ref`` raises. Every value is computed in double and stored
    in the input's floating type (float32 stays float32)."""
    a = L.as_array(s)
    dtype = c.real_dtype(a.dtype)
    out = np.array(a, dtype=dtype, order="C", copy=True)          # the result buffer
    getattr(_ext, f"power_to_db_inplace_{c.suffix(dtype)}")(out.reshape(-1), float(ref), float(amin), _top_db(top_db))
    return out


def _cepstral(r, lead, frames, width, dtype, n, top_db, workers):
    out = np.empty(tuple(lead) + (frames * n,), dtype=dtype)
    out_rows = out.reshape(-1, frames * n) if frames * n else out.reshape(r.shape[0], 0)
    getattr(_ext, f"rows_cepstral_{c.suffix(dtype)}")(r, int(width), int(n), _top_db(top_db), out_rows,
                                                      L.workers(workers))
    return out_rows.reshape(tuple(lead) + (frames, n))


def mfcc(y, sample_rate, n_mfcc=20, n_fft=2048, hop_length=512, n_mels=128, fmin=0.0, fmax=None, htk=False,
         top_db=80.0, center=True, axis: int = -1, workers=None):
    """Mel-frequency cepstral coefficients of every signal along ``axis``,
    shape (..., frames, n_mfcc): orthonormal DCT-II of power_to_db(mel
    spectrogram), with the top_db floor relative to each signal's maximum."""
    if not 1 <= n_mfcc <= n_mels:
        raise ValueError("need 1 <= n_mfcc <= n_mels")
    bank = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax, htk, "slaney")
    r, lead, frames, width, dtype = _frames_rows(y, n_fft, hop_length, center, 2.0, bank, n_mels, axis, workers)
    return _cepstral(r, lead, frames, width, dtype, n_mfcc, top_db, workers)


def lfcc(y, sample_rate, n_lfcc=20, n_fft=2048, hop_length=512, n_filters=128, fmin=0.0, fmax=None, top_db=80.0,
         center=True, axis: int = -1, workers=None):
    """Linear-frequency cepstral coefficients: as :func:`mfcc` with filters
    equally spaced in Hz."""
    if not 1 <= n_lfcc <= n_filters:
        raise ValueError("need 1 <= n_lfcc <= n_filters")
    bank = linear_filterbank(sample_rate, n_fft, n_filters, fmin, fmax)
    r, lead, frames, width, dtype = _frames_rows(y, n_fft, hop_length, center, 2.0, bank, n_filters, axis, workers)
    return _cepstral(r, lead, frames, width, dtype, n_lfcc, top_db, workers)


def _feature(kind, magnitude, *args):
    a = L.as_array(magnitude)
    dtype = c.real_dtype(a.dtype)
    return getattr(_ext, f"{kind}_{c.suffix(dtype)}")(L.ascontiguousarray(a, dtype=dtype), *args)


def spectral_centroid(magnitude, sample_rate, n_fft):
    """Per frame sum f S / sum S (Hz) of a magnitude spectrogram (frames, bins)."""
    return _feature("spectral_centroid", magnitude, float(sample_rate), c.integer(n_fft, "n_fft"))


def spectral_rolloff(magnitude, sample_rate, n_fft, roll_percent=0.85):
    """Per frame lowest frequency below which ``roll_percent`` of the magnitude lies."""
    return _feature("spectral_rolloff", magnitude, float(sample_rate), c.integer(n_fft, "n_fft"),
                                 float(roll_percent))


def spectral_flux(magnitude):
    """Half-wave rectified frame-to-frame magnitude increase (0 for frame 0)."""
    return _feature("spectral_flux", magnitude)


def spectral_entropy(magnitude):
    """Normalised Shannon entropy of the power distribution per frame, in [0, 1]."""
    return _feature("spectral_entropy", magnitude)


def spectral_flatness(magnitude):
    """Geometric / arithmetic mean of the power per frame (Wiener entropy)."""
    return _feature("spectral_flatness", magnitude)


_ACF = {None: 0, "biased": 1, "unbiased": 2}


def autocorrelation(x, scaling=None):
    """r[k] = sum_n x[n] x[n+k] for k = 0..N-1 by FFT; ``scaling`` None,
    "biased" (/N) or "unbiased" (/(N-k))."""
    if scaling not in _ACF:
        raise ValueError("scaling must be None, 'biased' or 'unbiased'")
    a = L.as_array(x)
    dtype = c.real_dtype(a.dtype)
    return getattr(_ext, f"autocorrelation_{c.suffix(dtype)}")(c.real_1d(a, "x", dtype), _ACF[scaling])


def pitch_yin(y, sample_rate, fmin=60.0, fmax=1000.0, frame_length=2048, hop_length=512, threshold=0.1):
    """YIN fundamental frequency per frame (no padding). Returns (f0, aperiodicity);
    f0 is NaN for unvoiced frames."""
    return _ext.yin(_f64(y), float(sample_rate), float(fmin), float(fmax), c.integer(frame_length, "frame_length"), c.integer(hop_length, "hop_length"),
                    float(threshold))


def voice_activity(y, frame_length=400, hop_length=160, threshold_db=12.0, floor_percentile=0.1, hangover=4):
    """Energy-based voice activity per frame: energy above the noise floor
    (a percentile of frame energies) by ``threshold_db``, extended by ``hangover`` frames."""
    return _ext.voice_activity(_f64(y), c.integer(frame_length, "frame_length"), c.integer(hop_length, "hop_length"), float(threshold_db),
                               float(floor_percentile), c.integer(hangover, "hangover"))


def pre_emphasis(y, coef=0.97, axis: int = -1):
    """y[n] - coef * y[n-1] along ``axis`` (first sample unchanged)."""
    from .filter import fir_filter
    return fir_filter([1.0, -float(coef)], y, axis=axis)


def de_emphasis(y, coef=0.97, axis: int = -1):
    """Inverse of :func:`pre_emphasis`: x[n] = y[n] + coef * x[n-1]."""
    from .filter import lfilter
    return lfilter([1.0], [1.0, -float(coef)], y, axis=axis)


def _scale_factors(a, axis, m, target):
    """Per-signal factors target / m (1 where m == 0), in a's dtype, shaped to
    broadcast against `a` (the signal axis kept with length 1)."""
    m = np.expand_dims(m, axis) if m.ndim < a.ndim else m
    with np.errstate(all="ignore"):   # an unrepresentable factor becomes inf
        return np.where(m > 0, target / np.where(m > 0, m, 1.0), 1.0).astype(a.dtype)


def _signals(y):
    a = L.as_array(y)
    dtype = c.real_dtype(a.dtype)
    a = a.astype(dtype, copy=False)
    if a.ndim == 0:
        raise ValueError("expected an array with at least one dimension")
    return a


def _peak_level(peak) -> float:
    p = float(peak)
    if not (p > 0 and np.isfinite(p)):   # -1 flipped the sign (Phase 9.2)
        raise ValueError(f"peak must be positive and finite, got {peak!r}")
    return p


def _rms_level(rms_db) -> float:
    db = float(rms_db)
    if not np.isfinite(db):
        raise ValueError(f"rms_db must be finite, got {rms_db!r}")
    return 10 ** (db / 20)


def _peaks(a, axis):
    """max |x| per signal (keepdims, float64); NaN if the signal has a NaN."""
    with np.errstate(invalid="ignore"):
        return np.max(np.abs(a), axis=axis, keepdims=True).astype(np.float64)


def _rms(a, axis, workers):
    """RMS per signal (keepdims, float64) without overflow or underflow of
    the sum of squares: sum = m^2 s with m = 1 normally and m = max|x| when the
    plain double sum would overflow or underflow (Phase 9.2: inputs scaled by
    1e160 came out as zeros, by 1e-170 unscaled)."""
    view, lead, n = L._rows_view(a, axis)
    if view is not None:
        ms = getattr(_ext, f"rows_scaled_sum_squares_{c.suffix(a.dtype)}")(view, L.workers(workers))
        m, s = ms[:, 0].reshape(lead), ms[:, 1].reshape(lead)
    else:
        v = np.moveaxis(a, axis, -1)
        s = np.einsum("...i,...i->...", v, v, dtype=np.float64)
        m = np.ones_like(s)
        bad = ~((s >= 1e-280) & (s <= 1e300))
        if np.any(bad):
            pk = np.max(np.abs(v), axis=-1).astype(np.float64)
            with np.errstate(all="ignore"):
                q = v.astype(np.float64) / np.where(pk > 0, pk, 1.0)[..., None]
                s2 = np.einsum("...i,...i->...", q, q)
            use = bad & (pk > 0) & np.isfinite(pk)
            m = np.where(use, pk, 1.0)
            s = np.where(use, s2, s)
    with np.errstate(all="ignore"):
        r = m * np.sqrt(s / n)
    return np.expand_dims(r, axis) if r.ndim < a.ndim else r


def _factors_fit(a, stat, target):
    """target / stat per signal (1 for silent signals) and whether every
    factor is finite and representable in a's dtype."""
    info = np.finfo(a.dtype)
    silent = stat == 0
    with np.errstate(all="ignore"):
        f = np.where(silent, 1.0, target / np.where(silent, 1.0, stat))   # NaN stays NaN
    fits = silent | (np.isfinite(f) & (f >= info.tiny) & (f <= info.max))
    return f, bool(np.all(fits))


def _normalized(a, axis, stat, target):
    """a scaled so that each signal's statistic (peak or RMS) becomes
    target. One multiplication by the factor where it is representable;
    otherwise (x / max|x|) * (target / (stat / max|x|)), whose two factors are
    bounded, so no overflow occurs for any representable result (Phase 9.2:
    a subnormal peak made the factor overflow to inf)."""
    f, fits = _factors_fit(a, stat, target)
    if fits:
        return a * f.astype(a.dtype)
    pk = _peaks(a, axis)
    with np.errstate(all="ignore"):
        unit = a / np.where(pk > 0, pk, 1.0).astype(a.dtype)
        # A NaN or Inf statistic gives k = NaN: the normalised signal is
        # undefined, not the input returned unscaled.
        k = np.where(stat == 0, 1.0, target / (stat / np.where(pk > 0, pk, 1.0)))
    return unit * k.astype(a.dtype)


def peak_scale(y, peak=1.0, axis: int = -1):
    """Factors that :func:`normalize_peak` multiplies each signal by
    (shape of ``y`` with the signal axis of length 1). For peaks so small that
    the factor exceeds the dtype's range it is inf; :func:`normalize_peak`
    handles that case without the factor."""
    a = _signals(y)
    target = _peak_level(peak)
    m = _peaks(a, axis) if a.size else np.zeros(1)
    return _scale_factors(a, axis, m, target)


def rms_scale(y, rms_db=-20.0, axis: int = -1, workers=None):
    """Factors that :func:`normalize_rms` multiplies each signal by. The sum
    of squares is accumulated in double without a float64 copy of the input
    (rescaled by max|x| where it would overflow or underflow). As for
    :func:`peak_scale`, an unrepresentable factor is inf."""
    a = _signals(y)
    target = _rms_level(rms_db)
    view, lead, n = L._rows_view(a, axis)
    if n == 0 or a.size == 0:
        return _scale_factors(a, axis, np.zeros(lead), 1.0)
    return _scale_factors(a, axis, _rms(a, axis, workers), target)


def normalize_peak(y, peak=1.0, axis: int = -1):
    """Scale every signal along ``axis`` so that ``max |y| = peak`` (signals
    that are all zero are unchanged; a NaN or Inf sample makes the signal
    NaN). The dtype is preserved; the maximum is exact in any precision, for
    every representable input including subnormal peaks."""
    a = _signals(y)
    target = _peak_level(peak)
    if a.size == 0:
        return a.copy()
    return _normalized(a, axis, _peaks(a, axis), target)


def normalize_rms(y, rms_db=-20.0, axis: int = -1, workers=None):
    """Scale every signal along ``axis`` to an RMS level of ``rms_db`` dB
    relative to 1 (silent signals unchanged; a NaN or Inf sample makes the
    signal NaN). The dtype is preserved; the sum of squares is accumulated in
    double, without a float64 copy of the input, and rescaled where it would
    overflow or underflow, so any representable input is normalised."""
    a = _signals(y)
    target = _rms_level(rms_db)
    if a.size == 0:
        return a.copy()
    view, lead, n = L._rows_view(a, axis)
    if n == 0:
        return a.copy()
    return _normalized(a, axis, _rms(a, axis, workers), target)


def resample_poly(x, up, down, kaiser_beta=5.0, axis: int = -1, workers=None):
    """Rational resampling of every signal along ``axis``, as
    :func:`scipy.signal.resample_poly` with the default Kaiser window:
    ceil(N*up/down) output samples, delay compensated. float32 stays float32."""
    import math
    up, down = c.integer(up, "up"), c.integer(down, "down")
    if up < 1 or down < 1:
        raise ValueError("up and down must be positive")
    g = math.gcd(up, down)
    a = L.as_array(x)
    dtype = c.real_dtype(a.dtype)
    rows, lead, n = L.as_rows(a, axis, dtype)
    if n == 0:
        raise ValueError("x is empty along the axis")
    n_out = (n * (up // g) + (down // g) - 1) // (down // g)
    out_rows, result = L.output_rows(lead, n_out, dtype, None, axis)
    getattr(_ext, f"rows_resample_poly_{c.suffix(dtype)}")(rows, up, down, float(kaiser_beta), out_rows,
                                                           L.workers(workers))
    return L.restore(result, axis)


def _resampler_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise TypeError(f"dtype must be float32 or float64, got {dtype}")
    return dtype


class Resampler:
    """Streaming rational resampler (causal: the output of
    scipy.signal.upfirdn(h, x, up, down) produced block by block, delayed by
    the filter's group delay). Block-invariant."""

    def __init__(self, up, down, kaiser_beta=5.0, dtype=np.float64):
        self.filter = _ext.resample_filter(c.integer(up, "up"), c.integer(down, "down"), float(kaiser_beta))
        self._dtype = _resampler_dtype(dtype)
        cls = _ext.PolyphaseResamplerF32 if self._dtype == np.float32 else _ext.PolyphaseResamplerF64
        self._r = cls(c.integer(up, "up"), c.integer(down, "down"), self.filter)

    def process(self, x):
        """Resample the next block (1-D, converted to the resampler's dtype)."""
        a = L.as_array(x)
        c.real_dtype(a.dtype)
        return self._r.process(c.real_1d(a, "x", self._dtype))

    def reset(self):
        self._r.reset()
