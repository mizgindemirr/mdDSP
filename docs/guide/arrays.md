# Arrays: batches, channels, axes and dtypes

Most functions process every signal along one axis of an N-dimensional array.
The other axes may hold a batch, channels, or both. The design is described
in [ADR-0018](../architecture/adr/0018-row-views-and-batch-processing.md).

```python
import numpy as np
import mddsp as dsp

signals = np.random.default_rng(0).standard_normal((32, 6, 16000)).astype(np.float32)

spectra  = dsp.fft(signals, axis=-1)                                    # (32, 6, 16000) complex64
filtered = dsp.filter.lowpass(signals, cutoff=3000, sample_rate=16000, axis=-1)   # float32
mfcc     = dsp.audio.mfcc(filtered, sample_rate=16000, n_mfcc=40, axis=-1)        # (32, 6, frames, 40)
```

Every signal is processed by the same compiled 1-D kernel as a single-signal
call. Batch processing uses the same arithmetic as single-signal calls.
Bitwise comparisons are tested for selected operators and layouts;
coverage is not exhaustive.

## Supported functions

| Function | Output shape for input `(..., n)` along the last axis |
|---|---|
| `fft`, `ifft`, `rfft`, `irfft` | `(..., n)`, `(..., n//2+1)` (unchanged API) |
| `filter.sosfilt`, `lfilter`, `fir_filter`, `lowpass`, `highpass`, `bandpass`, `bandstop` | `(..., n)` |
| `convolve`, `correlate` (1-D kernel `b`) | `(..., n+m-1)` (`full`), `(..., n)` (`same`), `(..., n-m+1)` (`valid`) |
| `audio.resample_poly` | `(..., ceil(n*up/down))` |
| `spectral.welch`, `periodogram`, `coherence` | `(..., nperseg//2+1)`; `csd` gives complex |
| `stft` | `(..., frames, nperseg//2+1)` |
| `istft` (input `(..., frames, bins)`) | `(..., samples)` |
| `audio.spectrogram`, `mel_spectrogram` | `(..., frames, bins or n_mels)` |
| `audio.mfcc`, `lfcc` | `(..., frames, n_coefficients)` |
| `audio.normalize_peak`, `normalize_rms` | `(..., n)`, scaled per signal |
| `audio.pre_emphasis`, `de_emphasis` | `(..., n)` |

With `axis=k`, the output has the signal axis at position `k`. For the
functions that turn one signal axis into two (`stft`, the spectrograms and
the cepstral coefficients), the two new axes are always the last two.

Two-input functions (`csd`, `coherence`) need inputs of the same shape.
`convolve` and `correlate` apply one 1-D kernel to every signal.

## When a copy is made

A call reads your array in place if all three of these hold:

1. the samples along `axis` are contiguous in memory;
2. the other axes can be merged into one axis with a single non-negative
   stride. For inputs that stride may be smaller than the signal length,
   so overlapping rows such as sliding windows are allowed: they are only
   read. Outputs (`out=`) must not overlap;
3. the dtype is already the one the function computes in.

Otherwise it makes one contiguous copy of the input. To find out in advance,
call `mddsp.would_copy(x, axis=..., dtype=...)`:

| Input | `would_copy` |
|---|---|
| C-contiguous array, `axis=-1` | `False` |
| `x[:, :, 10:-10]` (slice of the sample axis) | `False` |
| `x.reshape(12, n)[::2]` (every other row) | `False` |
| `sliding_window_view(x1d, 256)[::64]` (overlapping windows) | `False` |
| `x[::2]` of a 3-D array (rows not uniformly spaced) | `True` |
| `x[..., ::2]` (strided samples) | `True` |
| C-contiguous array, `axis=0` | `True` (use a channels-last layout to avoid it) |
| `x[::-1]` (negative row stride) | `True` |
| int16 or float16 input | `True` (converted to float64 or float32) |

For data stored as `(samples, channels)`, which is typical of sensor logs,
`axis=0` costs one transpose copy. Storing the data as `(channels, samples)`
avoids it. See the [batch benchmarks](../performance/batch-processing.md).

## Outputs, `out=` and in-place use

The filters (`sosfilt`, `lfilter`, `fir_filter` and the Butterworth helpers),
the multichannel streaming filters, `fft`, `ifft`, `rfft` and `irfft` accept
`out=`:

- `out` must have the result's shape and dtype.
- It must be writable along `axis` without a copy. If it is not, the call
  raises `ValueError`; your `out` is never silently replaced by a temporary
  array.
- `out` may be the input itself (exact in-place use). An `out` that
  partially overlaps the input is rejected.

The other functions allocate their result. For large repeated calls, reusing
`out` avoids allocating and first-touching a new array each time.

## Threads: `workers=`

`workers=k` splits the signals between `k` threads; `-1` uses every
hardware thread. `k` must be an integer (`2.9` raises `TypeError`) and is
capped at the number of hardware threads. Thread pools are cached by size,
and the cached pools together hold at most twice the hardware threads, so
varying `workers` does not accumulate threads. The GIL is released during
the compiled loop, so other Python threads keep running. The result does not
depend on `workers`.

Concurrent calls of the stateless functions (`fft`, `sosfilt`, `welch`, ...)
from several Python threads are safe: they are tested, and they give
identical results. Stateful objects (`FirFilter`, `SosFilter`, `IirFilter`,
`LmsFilter`, `NlmsFilter`, `RlsFilter`, `Graph`) hold a stream's state and
must be used by one thread at a time: a call that enters while another
thread is inside the same object raises `RuntimeError`. Use one object
per thread.

## Multichannel streaming filters

`FirFilter`, `SosFilter` and `IirFilter` take `channels=C`. The filter then
keeps C independent states, and `process` takes a block holding exactly C
signals along the non-sample axes:

```python
sos = dsp.filter.butter(4, 50, fs=1000)
f = dsp.filter.SosFilter(sos, np.float32, channels=9)
for block in blocks_of_shape_9_by_10:          # (channels, samples)
    y = f.process(block)                        # state carried per channel
# (samples, channels) blocks: f.process(block, axis=0)
```

Feeding blocks of any size gives exactly the same output as filtering each
channel whole. `reset()` clears every channel.

## Dtypes

| Input dtype | Computed and returned as | Internal accumulation |
|---|---|---|
| float32 | float32 (complex64 for complex results) | double for sums that need it (see below) |
| float64 | float64 (complex128) | double |
| float16 | float32 (one conversion copy) | as float32 |
| int8–int64, uint, bool | float64 (one conversion copy) | double |
| complex64 / complex128 | FFT family only; real-input functions raise `TypeError` | — |
| longdouble wider than double | `TypeError` | — |

Rules:

- **Two inputs.** For two-input functions (`convolve`, `correlate`, `csd`,
  `coherence`), the computation is in single precision only if both inputs
  are single precision.
- **Coefficients.** Filter coefficients, windows and filter banks are
  designed in double. FIR taps, windows and filter banks are then rounded
  once to the signal's type: a float32 FIR filter uses float32 coefficients.
  Recursive-filter coefficients stay in double (next rule).
- **Recursive filters compute in double.** `sosfilt`, `lfilter`, the
  Butterworth helpers, `SosFilter` and `IirFilter` keep float64 coefficients
  and state also for float32 signals, and round only the output. In float32
  the pole of a section moves by about u₃₂/(2 sin θ), which for narrow bands
  is as large as the distance 1 − r to the unit circle: `butter(4, 1e-4)`
  settled at a DC gain of 0.50 instead of 1 when computed in float32. The C++ `SosFilter<float>` and the SOS nodes of `Graph<float>` (and so
  `mddsp.graph.Graph` with float32) also compute in double; a float32
  graph's SOS output equals `sosfilt` on the same float32 input bit for
  bit. The C++ `IirFilter<float>` still computes in float.
- **Accumulation in double.** These sums are always computed in double:
  Welch segment means and averages; mel and linear filter-bank products;
  spectral centroid, rolloff, flux, entropy and flatness; `power_to_db`;
  RMS normalisation. The value is stored in the result's dtype only at the
  end.
- **float64 only.** YIN, voice activity and the adaptive filters (LMS, NLMS,
  RLS, Kalman, Levinson, LPC, Wiener) compute in float64 and return float64.
  Their thresholds and recursions were validated in float64 only.

Tolerances for float32 results relative to a float64 reference follow from
the 1-D error bounds of each algorithm (see the mathematics pages). The
batch layer adds no arithmetic.

### Float16 and bfloat16

These are not supported as compute types. The reasons:

- float16 has 11 significand bits and bfloat16 has 8. The standard
  worst-case bound on the relative error of a length-N FFT grows like
  ε·log2 N, with ε = 2⁻¹¹ or 2⁻⁸. For N = 4096 that bound is about 0.6 %
  or 5 %, far looser than the tolerances this library tests against.
- Rounding IIR coefficients to 8–11 bits moves the poles. Narrow-band
  sections close to the unit circle can become unstable.
- Neither type has portable C++20 arithmetic (`std::float16_t` and
  `std::bfloat16_t` are C++23 and optional).
- The SIMD kernels would need separate conversion paths per ISA.

float16 input is accepted and computed in float32.

## Inputs from other libraries

Any object NumPy can view is accepted without a copy:

- NumPy arrays;
- objects with the buffer protocol or `__array__`;
- CPU DLPack producers. Objects exposing only `__dlpack__`, such as some
  framework tensors, are read through `np.from_dlpack`.

A PyTorch tensor with the lazy negative or conjugate bit set (`x.neg()`,
`x.conj()` views) is materialised first, which is a copy. A tensor that requires grad raises
`TypeError`.

GPU-resident tensors are rejected with an error. They are never copied to
the host implicitly; every public entry point reads its arguments through
a helper that checks the DLPack device first. NumPy results are DLPack producers themselves, so
frameworks can take them back without a copy, for example with
`torch.from_dlpack(result)`. See [AI integration](../research/ai-integration.md).
