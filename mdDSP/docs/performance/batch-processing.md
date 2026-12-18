# Batch and multichannel processing

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-16. Machine:

- AMD Ryzen 9 7900: 12 cores, 24 hardware threads, AVX-512.
- RTX 5070.
- Windows 11, MSVC 19.44, Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, CUDA 13.5.

Release build. Design: [ADR-0018](../architecture/adr/0018-row-views-and-batch-processing.md).
User guide: [Arrays](../guide/arrays.md).

## 1. Problems found (7.1 architecture audit)

| # | Finding | Consequence |
|---|---|---|
| 1 | Only `fft`/`ifft`/`rfft`/`irfft` accepted N-D input and `axis`. Every other Python function required a 1-D signal. | Batches needed Python loops. |
| 2 | C++ APIs took contiguous 1-D spans. Only the FFT plans had a batch entry point. | No native batch loop. |
| 3 | Stateful filters held one channel of state. | One Python object and one call per channel per block. |
| 4 | The Python audio module converted all inputs to float64 (`_f64`). | float32 pipelines doubled their memory and returned float64. |
| 5 | Non-contiguous inputs were copied silently by `np.ascontiguousarray`. | Hidden copies; no way to know in advance. |
| 6 | No `out=` outside the plan classes. | No in-place processing. |
| 7 | `normalize_peak`/`normalize_rms` were NumPy code in float64 over the whole array. | They were not per-signal and not dtype-preserving. |

Found while measuring (7.6):

| # | Finding | Action |
|---|---|---|
| 8 | The mel and linear filter banks were applied as dense products: 128 × 1025 multiply-adds per frame for filters with ~16 non-zero coefficients each (1.5 %). This was 88 % of mel-spectrogram time. | Fixed; the result is bit-identical (§6.2, §7). |
| 9 | The first version of the layout layer added 3–8 µs per single-signal call: `np.moveaxis` alone costs ~2 µs, even when the axis is already last. | Fast paths added (§6.1). |
| 10 | The first batch `normalize_rms` made a float64 copy and a float64 square of the input. It was 2–5× slower than the old per-signal loop. | Replaced by a C++ sum of squares accumulated in double (§6.3). |
| 11 | `fft` allocated a new result on every call. First-touching a 25 MB result costs ≥ 3.4 ms, which made a 192 × 16384 complex64 FFT 1.8× slower from Python than from C++. | `out=` added to `fft`/`ifft` (10.8 ms instead of 17.2 ms with a reused output). |
| 12 | Clang 19 with the GCC warning set: a lambda parameter shadowed a function parameter in the new bindings (`-Wshadow`), and a sign conversion in `cuda.cpp` (`-Wsign-conversion`). | Fixed. GCC itself was not available. |

## 2. Design decisions

- **One C++ batch abstraction.** `RowView<T>` is a non-owning
  `{data, rows, length, stride}`. A batch function is `for_each_row`
  around the unchanged 1-D kernel.
  - Consequence: the batch result is bit-identical to per-signal calls for
    every function, axis, layout and thread count. The tests check
    equality, not a tolerance.
  - No tensor type, no N-D strided kernels, no new compute engine (ADR-0018
    lists the alternatives).
- **Per-channel state.** `FilterBank<Filter>` holds one prototype copy per
  channel. It allocates nothing per call and is block-invariant.
- **Copy rules are explicit.** The Python layer reads the caller's memory
  when the samples are contiguous and the rows have one non-negative
  stride. Otherwise it makes exactly one copy. `mddsp.would_copy()`
  answers in advance. An `out=` that cannot be written in place is
  refused, never silently replaced.
- **dtype policy.** float32 in, float32 out. Sums that need it are
  accumulated in double. float16 is computed in float32. YIN, voice activity
  and the adaptive filters stay float64 and document it. The full table is
  in the arrays guide.
- **Threads.** `workers=` maps to a cached `ThreadPool`. The GIL is
  released for the whole row loop.
- **Out of scope**, as required by the design requirements: GPU batch paths beyond the
  FFT; DLPack device tensors; PyTorch operators; autodiff. These are
  analysed in [AI integration](../research/ai-integration.md), not
  implemented.

## 3. Code changes

| Area | Files |
|---|---|
| C++ row layer | `include/mddsp/core/rows.hpp`, `include/mddsp/filters/filter_bank.hpp` (new, header-only) |
| Mel/linear bank product | `src/audio/features.cpp` (`spectrogram`: non-zero spans) |
| CUDA warning | `src/backends/cuda.cpp` |
| Batch bindings | `python/bindings/batch.cpp` (new): rows_sosfilt/lfilter/fir/convolve/resample_poly/welch/csd/coherence/stft/istft/spectrogram/cepstral/sum_squares, filter banks, float32 spectral features, `power_to_db`, autocorrelation; `module.cpp`: `PolyphaseResamplerF32`, pool helper |
| Python layout | `python/mddsp/_layout.py` (new): `as_rows`, `output_rows`, `would_copy`, DLPack input |
| Python API | `filter.py`, `convolution.py`, `spectral.py`, `transforms.py` (`stft`/`istft`; `out=` for `fft`/`ifft`), `audio.py`, `__init__.py` |
| Build / CI | `MDDSP_SANITIZE=thread`; a TSan job (Clang 18) in `.github/workflows/ci.yml` |
| Tests | `tests/unit/test_rows.cpp` (7), `test_audio_adaptive.cpp` (+1), `tests/python/test_phase7_batch.py` (104), `test_docs_examples.py` (+1) |
| Benchmarks | `benchmarks/phase7_benchmark.cpp`, `benchmarks/python/phase7_benchmark.py` |
| Docs | ADR-0018, `guide/arrays.md`, `research/ai-integration.md`, this report, API pages, CHANGELOG, README |

## 4. Old and new architecture

| | Before (0.9.0 + audit) | After |
|---|---|---|
| Batch in C++ | FFT plans only (`execute_batch`) | any 1-D kernel via `RowView` + `for_each_row`; `FilterBank` |
| Batch in Python | FFT family; everything else 1-D | `axis=` on filters, convolution, PSD, STFT/ISTFT, spectrograms, MFCC/LFCC, resampling, normalisation |
| Multichannel streaming | one filter object per channel | `SosFilter(..., channels=C)` etc. |
| dtype of audio features | float64 always | input precision (float32 or float64) |
| Copies | silent `ascontiguousarray` | at most one, predictable with `would_copy` |
| `out=` / in place | plan classes only | filters and streaming filters |
| Threads outside FFT | none | `workers=` on every batch function |

## 5. API changes

Backward compatible for 1-D inputs: the same functions, defaults and
results. The exceptions are deliberate:

- The audio features, `power_to_db`, autocorrelation and the normalisation
  functions return float32 for float32 input (previously float64).
- `normalize_peak`/`normalize_rms` of an N-D array normalise each signal
  along `axis` (previously one factor for the whole array).
- `stft` of a 2-D input now treats it as a batch of signals instead of
  rejecting it.
- `convolve`/`correlate` require `b` to be 1-D (as before) and accept N-D
  `a`.

New parameters: `axis`, `workers`, `out` (filters, `fft`, `ifft`), `channels`
(streaming filters), `dtype` (`Resampler`). New function: `would_copy`.

## 6. Memory and performance

**Conditions.**

- Python measurements ran after an idle guard: system CPU utilisation had to
  stay below 15 % for 60 s first.
- System utilisation during each case (`GetSystemTimes`) was 6–16 % for the
  audio and scientific cases, 19–33 % for GPU, 0–50 % for the robotic rerun.
  These figures include this process.
- Variants are timed in rotation within each round. Times are medians (p50)
  over 7–40 rounds unless p95/p99 are shown.
- "loop" is a Python loop over signals calling the 0.9.0 1-D functions. Their
  bodies are copied into the benchmark so they run the same compiled
  kernels. The loop returns a list of arrays and does not reassemble them,
  which favours the loop slightly.
- The mel and linear filter-bank change (§1 #8) is in the kernel, so "loop"
  benefits from it too.
- Programs: `benchmarks/python/phase7_benchmark.py` and
  `benchmarks/phase7_benchmark.cpp`. Raw results are in
  `docs/performance/data/phase7_*`:
  - `phase7_python_idle.json`: all sections; its robotic `normalize_rms`
    rows predate the einsum change and are superseded by the next file;
  - `phase7_robotic.json`: robotic rerun after that change;
  - `phase7_overhead.json`: overhead section with the exact 0.9.0 baselines;
  - `phase7_cpp.txt`, `phase7_cuda_e2e.txt`.
  The "loop" rows in `phase7_python_idle.json` used thinner versions of
  the 0.9.0 `welch`/`stft` bodies (no frequency vector, fewer checks). This
  affects only the welch and STFT loop rows, by < 3 µs per signal.

### 6.1 Overhead of the new layer on single-signal calls

Measured at 2–12 % system load. Times are p50 in µs; "0.9.0" is the 0.9.0
function body.

| Call | n | 0.9.0 | the batch-processing work | Added |
|---|---|---|---|---|
| `sosfilt` | 64 | 2.7 | 3.4 | +0.7 |
| `sosfilt` | 4096 | 13.2 | 13.8 | +0.6 |
| `sosfilt` | 48000 | 130.6 | 131.3 | +0.7 (0.5 %) |
| `welch` (nperseg 256) | 256 | 5.5 | 7.6 | +2.1 |
| `welch` | 48000 | 212.4 | 215.3 | +2.9 (1.4 %) |
| `stft` (256, hop 128) | 256 | 3.7 | 4.6 | +0.9 |
| `stft` | 48000 | 135.5 | 137.4 | +1.9 (1.4 %) |

- The layer adds 0.6–2.9 µs per call: dtype, stride and overlap validation,
  then dispatch.
- Before the fast paths (§1 #9), the first version added 3–8 µs per call.
- For C++ users, `FilterBank::process` is within noise of a hand-written
  loop over the same filters: ratio 1.00–1.04 for blocks of 16 samples and
  more, idle. For one channel and one sample (9.3 → 12.0 ns), the fixed
  2.7 ns of view validation shows.

### 6.2 Audio AI workload (16 kHz, 3 s clips, float32)

Times in ms. Low-pass: order 4 at 3 kHz. STFT: 512/160, Hann. Mel: 80
bands. MFCC: 40 coefficients.

| Batch | Operation | the batch-processing work, 1 thread | the batch-processing work, 24 threads | 0.9.0 loop | SciPy |
|---|---|---|---|---|---|
| 1 | low-pass | 0.126 | 0.126 | 0.128 | 0.204 |
| 1 | STFT | 0.210 | 0.207 | 0.210 | 0.541 |
| 1 | mel | 0.651 | 0.645 | 0.814 | — |
| 1 | MFCC | 0.881 | 0.866 | 1.117 | — |
| 8 | low-pass | 1.10 | 0.437 | 1.02 | 1.78 |
| 8 | STFT | 2.20 | 0.813 | 2.26 | 4.17 |
| 8 | mel | 5.15 | 1.98 | 7.54 | — |
| 8 | MFCC | 6.78 | 2.48 | 9.17 | — |
| 32 | low-pass | 4.28 | 1.30 | 4.62 | 6.78 |
| 32 | STFT | 8.74 | 2.28 | 9.17 | 16.4 |
| 32 | mel | 19.9 | 3.81 | 28.3 | — |
| 32 | MFCC | 26.8 | 4.80 | 35.5 | — |
| 128 | low-pass | 19.3 | 4.52 | 19.7 | 27.3 |
| 128 | STFT | 34.6 | 7.11 | 38.3 | 65.2 |
| 128 | mel | 78.3 | 11.8 | 115 | — |
| 128 | MFCC | 107 | 15.9 | 143 | — |

Tail latency, batch 128 (p50 / p95 / p99, ms):

| | the batch-processing work, 1 thread | the batch-processing work, 24 threads |
|---|---|---|
| low-pass | 19.3 / 20.3 / 20.6 | 4.52 / 4.84 / 5.80 |
| MFCC | 107 / 107 / 107 | 15.9 / 16.7 / 16.7 |

- **One thread.** The batch layer matches the loop for low-pass and STFT
  (ratio 0.92–1.11). Mel and MFCC are 1.25–1.49× faster than the loop, for
  two reasons:
  - they now compute in float32, where 0.9.0 forced float64;
  - the work stays in C++.
- **Threads.** With 24 hardware threads (12 cores), batch 128 runs
  4.3× (low-pass) to 6.7× (MFCC) faster than one thread.
- **Pure C++ scaling** (`FilterBank`, 128 × 48000, float32, idle):
  - 2.00× at 2 threads, 3.96× at 4, 8.71× at 8, 19.1× at 24;
  - single rows do not parallelise (1.00).
  - Python batches scale less. The result is allocated serially before
    the threads start: first-touching a 25 MB array took 3.4 ms (§6.5),
    and the batch-128 low-pass result is 24.6 MB of a 4.52 ms call. The
    two figures are consistent; the split was not profiled further.
- **No external reference** for mel and MFCC: librosa is not installed.
- **Mel stage before and after the filter-bank fix.** 192 × 48000, n_fft
  2048, 128 mels, measured under ~60 % load: 1813 ms → 275 ms.
- **Memory.** tracemalloc peak during one batch call equals the output
  size plus < 0.1 % for low-pass and STFT. For mel and MFCC the peak is
  2.4–3.0× the output, because the intermediate mel energies of all
  signals are held for the cepstral step. Example: MFCC batch 128 peaks at
  18.7 MB for a 6.2 MB result.

### 6.3 Robotic workload (60 s, float32, stored as (samples, channels), processed along axis 0)

Times in ms, p50. "channels-first" is the same data stored as
(channels, samples), where no copy is needed.

| Channels × rate | low-pass axis 0 | channels-first | 0.9.0 loop | SciPy | Welch (1 s segments) | SciPy Welch |
|---|---|---|---|---|---|---|
| 6 × 100 Hz | 0.109 | 0.096 | 0.123 | 0.164 | 0.272 | 1.99 |
| 6 × 1000 Hz | 1.27 | 1.03 | 1.03 | 1.68 | 2.95 | 7.84 |
| 12 × 500 Hz | 1.33 | 1.02 | 1.12 | 1.74 | 2.93 | 7.44 |
| 32 × 100 Hz | 0.693 | 0.537 | 0.713 | 0.864 | 1.49 | 4.23 |
| 32 × 1000 Hz | 7.37 | 5.50 | 7.44 | 9.51 | 16.2 | 28.7 |

- **The transposition copy for axis 0** costs 12–28 % of a low-pass call
  (for example 1.9 ms of 7.4 ms at 32 × 1000 Hz). It is the largest overhead
  found. `would_copy(x, axis=0)` reports it in advance.
- **Resampling 1:2 and Welch along axis 0.** The loop/the batch-processing work time ratio
  is 0.89–1.05. Neither the batch layer nor the loop avoids the copy.
  `resample_poly`, `spectrogram` and `cepstral_coefficients` return vectors
  in C++. The binding copies each into the output row, one extra pass over
  the output.
- **`normalize_rms` along axis 0.** The sum of squares is computed by NumPy
  `einsum` in float64 on the strided data (no copy), then scaled. At
  12–32 channels it is 1.1–1.9× faster than the loop. At 6–9 channels it is
  0.5–1.06× (slowest at 500 Hz). The loop's own time varied up to 3×
  between runs at these sizes (6 × 1000 Hz: 0.28 ms in one run, 0.81 ms in
  the next), so the small cases are noisy.
- **Streaming in 10 ms blocks** (one `SosFilter(channels=C)` against C
  single-channel filter objects; p50 / p99 / max in µs; 2000 blocks):

  | Channels × rate (block) | channels= | C objects |
  |---|---|---|
  | 6 × 100 Hz (1) | 2.4 / 2.6 / 11.9 | 9.3 / 10.4 / 47.3 |
  | 12 × 500 Hz (5) | 2.7 / 3.9 / 23.8 | 18.4 / 22.7 / 42.5 |
  | 32 × 1000 Hz (10) | 3.2 / 3.8 / 16.3 | 48.7 / 51.9 / 94.0 |

  Per-block cost becomes nearly independent of the channel count: one call
  per block instead of one per channel. p99 stays below 4 µs and the
  maximum below 24 µs, against a 10 ms block period.

### 6.4 Scientific workload

Times in ms, p50.

| Case | the batch-processing work, 1 thread | the batch-processing work, 24 threads | 0.9.0 loop | SciPy (1 / all threads) | NumPy |
|---|---|---|---|---|---|
| FFT complex64, 64 × 65536 | 24.0 | 6.79 | — | 17.1 / 17.0 | 75.5 |
| Welch float64, 16 × 2²⁰, nperseg 4096 | 87.9 | 12.5 | 88.8 | 296 | — |
| correlate float64, 8 × 2¹⁷ by 4096 (FFT) | 46.3 | 12.3 | 46.4 | 15.8 | — |
| sosfilt float64, 16 × 2²⁰, order 8 | 53.9 | 10.5 | 54.8 | 84.5 | — |

- SciPy is faster for FFT on one thread (its pocketfft) and for
  FFT-based correlation (3×). The audit report found the same:
  - mdDSP pads FFT convolution to a power of two (2¹⁸ here);
  - SciPy uses a 5-smooth length and overlap-add.
- Threads reverse the comparison for FFT batches. SciPy's `workers=-1` did
  not speed up this batch.

### 6.5 GPU (RTX 5070, complex64 batch FFT)

C++ `cuda_benchmark e2e`, one call, ms:

| N × batch | GPU kernel | GPU incl. transfers (pinned) | (pageable) | transfers alone | CPU 1 thread | CPU 24 threads |
|---|---|---|---|---|---|---|
| 16384 × 192 | 0.159 | 1.12 | 2.43 | 0.90 | 9.58 | 1.00 |
| 2²⁰ × 32 | 2.49 | 11.9 | 27.9 | 9.32 | 171 | 69.2 |

Python, `dsp.fft(..., backend="cuda")`, end to end with NumPy (pageable)
memory and result allocation:

| N × batch | CPU 1 thread | CPU 24 threads | CUDA end to end |
|---|---|---|---|
| 16384 × 192 | 17.2 | 5.45 | 4.80 |
| 2²⁰ × 32 | 256 | 163 | 49.5 |

- Transfers dominate the end-to-end time: kernel 0.16 ms of 1.12 ms pinned,
  2.43 ms pageable.
- The GPU and CPU results are bit-identical (checked in the benchmark and
  in the tests).
- **Python vs C++ on one CPU thread** (17.2 ms vs 9.6 ms at 16384 × 192):
  allocating and first-touching a new 25 MB result costs 3.4 ms or more per
  call on this system. With the new `fft(..., out=)` and a reused output
  the call takes 10.8 ms.

### 6.6 Heap allocations per row (C++)

Counted with a global `operator new`, after one warm-up call:

| Per-row operation | Length | Allocations |
|---|---|---|
| `SosFilter` copy + process (batch `sosfilt`) | 48000 | 2 |
| `FirFilter` copy + process | 48000 | 3 |
| `spectrogram` with mel bank | 48000 | 16 |
| `cepstral_coefficients` (94 × 128 → 40) | 12032 | 202 (DCT plan per call) |
| `resample_poly` 147/160 | 48000 | 9 |
| `FilterBank::process`, 32 ch × 160 | 5120 | **0** |

The per-row allocations are each 1-D function's own setup, repeated per
signal. Their time share was checked where the count is largest. For a
192-signal MFCC, the cepstral step took 21 ms against ~1.8 s for the mel
step (before the filter-bank fix, under load). They were not
optimised (§10).

## 7. Numerical validation

- **Exactness of the batch layer.** For 16 functions × {float32, float64}:
  the batch result equals the per-signal result bit for bit. This also
  holds for every axis, six memory layouts (slices, reversed rows, strided
  samples, Fortran order, transposes), `workers` = 1 and 3, and concurrent
  calls from six Python threads.
- **Streaming.** Multichannel FIR/SOS/IIR filters fed blocks of 1, 639,
  1360 and 1001 samples equal one-channel filters fed the whole signal, bit
  for bit (C++ and Python). This also holds with a strided input and on a
  thread pool.
- **Filter-bank change.** The non-zero-span product equals the full sum
  bit for bit:
  - checked independently in C++ against a re-implemented full sum, with
    inf/NaN frames;
  - checked byte for byte in Python against outputs saved from the
    previous build (mel, LFCC, MFCC; float32 with inf, NaN, zero and
    3e38 inputs; float64).
- **Against SciPy (float64).**

  | Function | Tolerance |
  |---|---|
  | `sosfilt` along axis 1 of a 3-D array | abs 1e-12 |
  | `lfilter` | abs 1e-13 |
  | Welch along axis 0 | rel 1e-10 |
  | `resample_poly` | abs 1e-12 |
  | `convolve` (vs NumPy) | abs 1e-12 |

  These are the 1-D tolerances of the earlier phases; the batch layer adds
  no arithmetic.
- **CPU vs GPU.** The batch FFT of an (8, 6, 4096) complex64 array on CUDA
  equals the CPU result bit for bit.
- **float32 against float64 references** (benchmark accuracy columns):

  | Function | Normalised max error |
  |---|---|
  | low-pass | 1.4e-7 to 1.7e-7 (vs SciPy `sosfilt`, float64) |
  | STFT | 1.5e-7 to 1.9e-7 (vs `scipy.signal.stft`, float64) |
  | mel | 1.9e-7 to 2.7e-7 (vs mdDSP float64) |
  | MFCC | 1.5e-7 to 1.7e-7 (vs mdDSP float64) |

## 8. Tests

| Suite | Result |
|---|---|
| C++ Release (MSVC) | 221 passed, 1 skipped (CUDA multi-device) |
| C++ Debug | 223 passed, 1 skipped |
| C++ AddressSanitizer | 221 passed, 1 skipped, no reports |
| Python (pytest) | 664 passed, 1 skipped |
| Clang 19 with the GCC warning set (sources, bindings, new tests) | 0 diagnostics in that set |
| Sphinx `-W` (HTML, all pages including the new ones) | no warnings |

Failures: none in the final runs. Failures during development, all fixed:

- Three test expectations were wrong and were corrected against
  measurements:
  - `x[::2]` of a 3-D array cannot be one strided row set;
  - convolution promotes to float64 unless both operands are single
    precision;
  - ISTFT edge samples are under a window tip, so the test compares the
    interior, as the 1-D test does.
- A helper name collision in `audio.py` failed 20 tests until renamed.

## 9. Not verified

- **GCC, Linux, macOS, ARM64, ThreadSanitizer and UBSan** are configured in
  CI but were never run. This machine has no C++20 GCC (only GCC 6.2) and
  MSVC has no TSan or UBSan. Thread safety is covered here only by
  concurrent-use tests under MSVC.
- **Mel/MFCC against an external implementation.** librosa is not
  installed. The mel bank and MFCC definitions were validated in the streaming and arbitrary-length FFT work;
  the batch-processing work checks only exactness against the previous mdDSP results.
- **Python-side allocation counts.** tracemalloc reports peak bytes, not
  allocation counts. C++ allocation counts come from the C++ benchmark.
- **GPU paths other than the FFT** do not exist. GPU interop (DLPack
  device tensors, streams) is design only.
- **PyTorch.** Not installed; no framework interop was exercised beyond the
  DLPack protocol with a NumPy-backed producer.

## 10. Recommendations

1. Run CI (GCC 13, Clang 18, TSan, ARM64, macOS) before the next release.
   This is the largest remaining unknown.
2. If profiles of real workloads show per-row setup costs (STFT plan and
   window per row in `spectrogram`; DCT plan per row in
   `cepstral_coefficients`, 202 allocations), add plan-taking overloads and
   hoist them out of the row loop. Measured here, cepstral is ~1 % of MFCC
   time, so this was not done.
3. A device-side batch path for the FFT (DLPack/`__cuda_array_interface__`
   input, caller stream) is the next contained GPU step
   ([AI integration](../research/ai-integration.md) §2–3).
4. For time-major sensor data `(samples, channels)`, document or offer a
   channels-first acquisition layout. The transposition copy is the
   largest overhead measured in the robotic workloads (§6.3).
5. `resample_poly`, `spectrogram` and `cepstral_coefficients` return
   `std::vector`s. Span-output overloads would remove the copy into the
   output row and the per-row allocation of the result. Resampling along
   axis 0 at 9–12 channels is where this would show (loop/the batch-processing work ratio
   0.89).
6. Extend `out=` to the remaining allocating functions (`rfft`, `stft`,
   the spectrograms) if large repeated calls show the first-touch cost of
   §6.5.
