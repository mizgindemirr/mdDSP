# ADR-0014: CUDA backend; backends as separate plan types with explicit memory

- Status: accepted
- Date: 2026-12-15
- Supersedes the deferral in ADR-0005 (point 5 of ADR-0012)

## Context

ADR-0005 postponed the backend interface until a GPU backend existed, because
two questions could only be answered against a real implementation:

1. where data lives;
2. how execution is ordered.

The CUDA backend now exists. Measurements on the development machine (RTX
5070, PCIe; CPU and CUDA report §5.6) answer the questions with numbers:

- A host-to-device-to-host round trip costs **2–14×** the kernel. Examples:
  $2^{22}$ complex float, 0.38 ms kernel against 1.64 ms with pinned and 5.1
  ms with pageable memory; 1024 × 4096 rows, 0.15 ms kernel against 1.40 ms.
- Whether the GPU beats the CPU depends on size, batch, precision and on
  where the data already is. A single 1024-point transform takes 2 µs on the
  CPU and 57 µs through the GPU; a $2^{22}$ transform takes 30 ms on one CPU
  thread and 1.6 ms through the GPU.

An interface that hides transfers behind a common `execute(span)` would hide
the dominant cost and make the backend choice invisible.

## Decision

1. **Backends are separate plan types with the same semantics, not
   subclasses of a virtual interface.**
   - `mddsp::FftPlan<T>` (CPU) and `mddsp::cuda::FftPlan<T>` (GPU) take the
     same arguments (direction, normalisation, batches of contiguous rows).
     They produce **bit-identical** results.
   - Code that wants to choose at run time does so at a higher level: the
     the execution-engine work processing graph and the Python `backend=` argument. These know
     where the data is.
2. **Device memory is an explicit type.**
   - `cuda::DeviceBuffer<T>` owns device memory and `cuda::PinnedBuffer<T>`
     page-locked host memory. Transfers are explicit (`upload`, `download`)
     and ordered on a `cuda::Stream`.
   - `execute` on device buffers is asynchronous, allocation-free, and takes
     an explicit workspace (ADR-0010).
   - A host convenience overload (transfer, compute, synchronise) exists for
     simple use and for Python. Its cost includes both transfers, and it is
     documented as such.
3. **Own kernels, no cuFFT in the library.** The project rules exclude
   external FFT libraries from the algorithms. cuFFT is linked only into
   `mddsp_cuda_benchmark`, as a reference for timing and accuracy.
4. **Same results as the CPU.**
   - The kernels use the CPU's twiddle values and butterfly operations, with
     the `_rn` intrinsics and `--fmad=false`, so nothing is contracted into
     FMA.
   - The GPU uses a self-sorting (Stockham) layout instead of the CPU's
     bit-reversal. That changes where intermediate values are stored, not how
     any value is computed
     ([mathematics](../../mathematics/gpu-fft.md)).
   - Tests assert `memcmp` equality for every power of two up to $2^{22}$, all
     normalisations and directions, and batches beyond one grid dimension.
5. **Build:** `MDDSP_ENABLE_CUDA=AUTO|ON|OFF`.
   - AUTO enables the backend when CMake finds a CUDA compiler.
   - The runtime is linked statically, so a build with CUDA still loads and
     runs on machines without an NVIDIA driver: `cuda::available()` returns
     false and the CPU paths are unaffected.
   - `CMAKE_CUDA_ARCHITECTURES` defaults to `native`; redistributable builds
     must set it explicitly.
6. **Scope of the first version:** complex FFT, powers of two up to $2^{30}$,
   float and double. Real FFT, any-length FFT and filters on the GPU are not
   implemented.

## Consequences

- The cost of moving data is visible in the API. It is reported separately
  from kernel time, as the design requirements requires.
- Adding Metal later means adding a third plan type with its own buffer type.
  No interface has to be retrofitted.
- Automatic selection needs a model of kernel and transfer costs. That model
  is the execution-engine work cost model; it decides from measured, not assumed, figures.
- Bit identity rules out some faster GPU formulations (FMA, higher radices
  with reassociated twiddle products). The measured price is 1.0–2.0× of
  cuFFT's kernel time; see the CPU and CUDA report.
