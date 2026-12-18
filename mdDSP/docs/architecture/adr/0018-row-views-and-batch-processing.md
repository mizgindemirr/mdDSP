# ADR-0018: Row views for batch and multichannel processing

- Status: accepted
- Date: 2026-12-16

## Context

The batch-processing work architecture audit found:

- Only `fft`, `ifft`, `rfft` and `irfft` accepted N-dimensional input and an
  `axis`. Every other Python function required a 1-D signal, so a batch of
  signals had to be processed with a Python loop.
- The C++ API took contiguous 1-D spans. Only the FFT plans had a batch
  entry point (`execute_batch`).
- The stateful filters held one channel of state. A multichannel stream
  needed one filter object per channel.
- The audio functions converted every input to float64. Non-contiguous
  inputs were copied without notice. No function outside the plan classes
  accepted `out=`.

The requirement is batch and multichannel processing of `[samples]`,
`[channels, samples]`, `[batch, samples]` and `[batch, channels, samples]`
arrays along any axis, with dtype preservation, explicit copies, in-place
use and native C++ loops. the design requirements rules out a tensor framework or a
general compute engine.

## Decision

### One C++ abstraction: rows

`mddsp::RowView<T>` (`include/mddsp/core/rows.hpp`) is
`{T* data; rows; length; stride}`. It describes `rows` signals of `length`
contiguous samples, with consecutive rows `stride >= length` elements apart.
`T` may be const (a read-only view). The view does not own memory.

- Any of the four layouts, with the processing axis last in memory, is a
  row view. This includes a strided slice such as `x[:, :, 10:-10]` and a
  single signal. No copy is needed.
- `for_each_row(rows, pool, f)` runs `f(i)` for every row, either serially
  or on a `ThreadPool`. Every batch function is this loop around the
  existing 1-D kernel. The batch result is therefore **bit-identical** to
  the per-signal result, with or without threads. The tests assert this
  equality, not a tolerance.
- `require_same_or_disjoint(in, out)` accepts exact in-place use, or input
  and output ranges that do not intersect. Anything else throws, because a
  kernel that reads a row while writing another row of the same buffer
  would give an order-dependent result.

Nothing else was added to the C++ API surface. The 1-D kernels and their
plans are unchanged.

### Multichannel state

`FilterBank<Filter>` (`include/mddsp/filters/filter_bank.hpp`) holds one
copy of a prototype filter per channel. `process(RowView in, RowView out,
pool)` filters row c with filter c. It works for `FirFilter`, `SosFilter`
and `IirFilter`. It allocates nothing per call: the measured allocation
count for 32 channels × 160 samples is 0. Block-wise processing equals
filtering each channel whole, bit for bit.

### Python: axis to rows

`mddsp/_layout.py` turns `(array, axis)` into a 2-D row array:

1. Move `axis` last. This is a view; it is skipped when the axis is already
   last.
2. Collapse the leading axes into one row axis without copying (NumPy's
   `reshape(copy=False)`).
3. Use the input directly if the samples are contiguous and the rows have
   one non-negative stride. Otherwise make **one** C-contiguous copy.

A copy also happens when the dtype changes. `mddsp.would_copy(x, axis,
dtype)` reports in advance whether a call will copy. The rules are listed in
[the arrays guide](../../guide/arrays.md).

The compiled batch functions (`python/bindings/batch.cpp`):

- take the 2-D row arrays without conversion;
- validate shape, strides, writability and overlap;
- release the GIL;
- run `for_each_row`, on a pool of `workers` threads when `workers > 1`.

Outputs are allocated in the result's final memory order, or written into a
user `out` array. An `out` that cannot be written row-wise is refused rather
than replaced by a copy.

### Dtypes

- float32 input is processed and returned in float32 (complex64 for complex
  results).
- float64 and integer input are processed in float64.
- float16 is computed in float32 (one conversion copy).
- Internal sums that need it (PSD means, filter-bank products, spectral
  features, `power_to_db`) accumulate in double whatever the storage type.
  This was already the case in the kernels.
- Coefficients (filter sections, windows) are designed in double and
  rounded once to the signal's type. (Changed in the numerical accuracy review: recursive
  filters, i.e. second-order sections and b/a, keep double coefficients and
  state for float32 signals and round only the output; FIR taps and
  windows are still rounded. See the arrays guide.)
- YIN, voice activity and the adaptive filters remain float64-only. Their
  thresholds and recursions were validated in float64. They convert float32
  input and document it.

The full table is in the arrays guide.

### Device location

Row views are host memory. The existing CUDA path (`cuda::FftPlan`,
`DeviceBuffer`, `fft(..., backend="cuda")`) is unchanged, and its batch FFT
gives the same bits as the CPU batch FFT (tested).

- DLPack inputs are accepted when they live on the CPU (`np.from_dlpack`).
- GPU-resident inputs raise an error instead of being transferred
  implicitly.
- GPU interoperability (DLPack device tensors, `__cuda_array_interface__`,
  streams) was a design note only when this was written: see
  [AI integration](../../research/ai-integration.md). (Since the PyTorch integration work, GPU
  interoperability exists through PyTorch: `mddsp.torch` runs the CUDA FFT
  family on CUDA tensors on PyTorch's current stream, ADR-0019. The NumPy
  API still rejects GPU-resident inputs.)

## Alternatives considered

- **An N-dimensional strided view (mdspan-like) in C++.** It is more
  general, but every kernel would need to understand arbitrary strides, or
  the view would have to be lowered to rows anyway. Rows are what every
  algorithm here consumes: each operates on one contiguous signal at a
  time.
- **A tensor type with ownership, dtype and device.** This is explicitly out
  of scope. It would duplicate NumPy, DLPack and the frameworks that already
  provide it.
- **NumPy generalized ufuncs.** They provide axis handling, but no control
  over GIL release, thread pools, per-row state or the copy rules. They also
  add a dependency on NumPy's C API.
- **A Python-level loop over the 1-D functions.** This was the previous
  state, kept as the "loop" baseline in the batch-processing work benchmarks.

## Consequences

- Each algorithm gained a batch binding of 10–20 lines. No algorithm was
  rewritten.
- Per-row work that a 1-D call does once per call (filter construction,
  STFT and DCT plans inside `spectrogram` and `cepstral_coefficients`) is
  repeated per row in the bindings. The measured counts are 2–14 heap
  allocations per row, and 202 for `cepstral_coefficients`. The share of
  time is small: cepstral is ~1 % of MFCC time. Hoisting these out of the
  row loop would need plan-taking overloads of the kernels. It was not done
  because the measurements did not justify it.
- The single-signal path goes through the same layout code. Its overhead
  was measured, and the common cases were given fast paths (see the batch-processing report).
- The C++ batch API is the row view plus the 1-D functions. A C++ user
  writes `for_each_row(view.rows, pool, [&](size_t r){ kernel(view.row(r),
  ...); })`, which is the same code the bindings use.
