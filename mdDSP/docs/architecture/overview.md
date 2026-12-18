# Architecture overview

mdDSP separates its public interfaces, DSP algorithms and execution kernels. Decisions with long-term consequences are recorded as ADRs in
`docs/architecture/adr/`, starting with
[ADR-0001](adr/0001-cpp20-core-with-python-bindings.md).

## Layers

```
            Python API (mddsp package, NumPy arrays in/out)
                              │  pybind11, zero-copy for contiguous arrays
            C++ API (include/mddsp/…, std::span in/out, plans)
                              │
   ┌──────────────┬───────────┴─────┬───────────────┬──────────────┐
 transforms     filters         spectral          audio        adaptive      ← algorithm modules
   └──────────────┴───────────┬─────┴───────────────┴──────────────┘
                              │
            kernels per backend: scalar CPU │ SIMD CPU │ CUDA │ Metal   (Metal: not built)
                              │
            core: types, aligned memory, thread pool, ring buffers
```

Beside the algorithm modules sit the streaming layer (stateful block
processors and ring buffers), the processing graph, the batch layer
(`RowView`) and the optional `mddsp.torch` package.

## Components

| Component | Status |
|---|---|
| Core types, aligned allocation | implemented |
| Naive DFT/IDFT (any length) | implemented, tested |
| Radix-2 FFT/IFFT, iterative and recursive traversal | implemented, tested |
| Python bindings for the above | implemented, tested |
| Real FFT, windows, convolution/correlation, STFT/ISTFT | implemented, tested |
| FIR/IIR/SOS streaming filters; Butterworth, Chebyshev I/II, elliptic, window FIR design; response, roots, stability | implemented, tested |
| Periodogram, Welch, CSD, coherence | implemented, tested |
| Batched (N-D, any axis) FFTs in Python | implemented, tested |
| Any-length FFT (mixed radix, Bluestein), DCT, Hilbert, Goertzel, signal generation | implemented, tested |
| Streaming: ring buffer, overlap-save FIR, streaming resampler | implemented, tested |
| Audio features (mel, MFCC/LFCC, spectral features, YIN, VAD), resampling, adaptive filters, Kalman, LPC | implemented, tested |
| SIMD FFT kernels (AVX2, AVX-512) and FIR kernel (AVX2, also used for AVX-512 requests), thread pool, parallel/batched FFT | implemented, tested |
| CUDA backend (complex power-of-two FFT), backend interface | implemented, tested (one RTX 5070) |
| NEON kernels (radix-2 FFT, FIR), selected automatically on AArch64 | implemented, tested on hosted ARM64 CI |
| Metal | not started (design only, ADR-0017) |
| Processing graph (buffer reuse, fusion, profiling), measured cost models, automatic backend selection | implemented, tested |
| Batch and multichannel processing (`RowView`, `FilterBank`, `axis=`) | implemented, tested |
| PyTorch operators (`mddsp.torch`), CUDA FFT family on PyTorch's stream | implemented, tested (PyTorch 2.16 CPU in CI; CUDA with PyTorch 2.11 locally) |
| Analytic gradients, learnable FIR layers | implemented, tested |

## Central abstractions

**Plans.** Every transform with non-trivial precomputation is split into a
*plan* (constructed once, may allocate, may throw) and an *execution* (const,
safe to call concurrently on the same plan). This is the FFTW model. Execution
makes no heap allocation after a warm-up call on the paths listed in
[Memory](../guide/memory.md), which `tests/alloc/test_allocations.cpp`
checks; Bluestein and odd-length real FFTs need a caller workspace for that,
and `Stft::synthesize` and `DctPlan::inverse` allocate. Allocation-free is
necessary for a real-time callback but not sufficient: nothing bounds
worst-case latency, and only latency percentiles were measured (on Windows).
See [ADR-0003](adr/0003-plan-execute-split.md).

**Spans, not containers.** Algorithms take `std::span<const T>` inputs and
`std::span<T>` outputs. The caller owns memory; the library never resizes or
reallocates caller buffers. `AlignedVector<T>` (a `std::vector` with a 64-byte
aligned allocator) is offered for callers who want SIMD-friendly storage, but no
algorithm requires it.

**Interleaved complex.** Complex data is `std::complex<T>`, which the standard
guarantees to be layout compatible with `T[2]`. This matches NumPy's
`complex64`/`complex128` and C's `_Complex`, so Python data passes through
without copies. See [ADR-0002](adr/0002-interleaved-complex-layout.md).

**Backends.** CPU kernels (scalar, AVX2, AVX-512, NEON) are selected at run
time inside the CPU plans; the CUDA backend has its own plan types with
explicit device memory ([ADR-0014](adr/0014-cuda-backend-and-backend-interface.md),
which supersedes [ADR-0005](adr/0005-defer-backend-abstraction.md)). The
automatic choice between CPU, thread pool and CUDA comes from a measured
cost model (ADR-0016). See [backends](../guide/backends.md).

## Source layout

```
include/mddsp/          public headers (the C++ API)
  core/                   types.hpp, aligned_allocator.hpp
  transforms/             dft, fft, real_fft, stft
  mathematics/            windows, convolution
  filters/                filter (application), design, analysis
  spectral/               psd (periodogram, Welch, CSD, coherence)
src/                      implementation; internal headers live next to sources
  transforms/             transform_common.hpp (unit roots), dft, fft, real_fft, stft
  mathematics/ filters/ spectral/   as above; filters/elliptic.hpp (Jacobi functions)
python/
  bindings/               pybind11 module source (_mddsp)
  mddsp/                Python package (thin layer: dtype dispatch, docs)
tests/
  unit/                   GoogleTest (C++)
  python/                 pytest API tests
  numerical/              pytest accuracy tests against an mpmath oracle
benchmarks/               C++ timing harness, Python comparison scripts
docs/                     architecture, ADRs, mathematics, performance reports
```

The tree lists the main directories; additional modules are present.

## Build

CMake ≥ 3.21, C++20. The library is built as a static library with
position-independent code so it can be linked into the Python extension.
Options:

| Option | Default | Effect |
|---|---|---|
| `MDDSP_BUILD_TESTS` | ON when top-level | GoogleTest suite |
| `MDDSP_BUILD_BENCHMARKS` | OFF | `mddsp_fft_benchmark` |
| `MDDSP_BUILD_PYTHON` | OFF | pybind11 extension `_mddsp` |
| `MDDSP_SANITIZE` | OFF | `ON`/`address`: AddressSanitizer (+UBSan on GCC/Clang); `thread`: ThreadSanitizer (GCC/Clang only) |
| `MDDSP_WARNINGS_AS_ERRORS` | OFF | `-Werror` / `/WX` |

No architecture-specific flags (`-march=native`, `/arch:AVX2`) are set for
the library as a whole: the baseline build is meant to run on any x86-64 or
AArch64 machine, and the SIMD kernels are compiled separately and selected at
run time. CPU builds have been tested on Windows, Linux and macOS, including ARM64. Floating-point contraction is disabled on
GCC/Clang (`-ffp-contract=off`) so results do not depend on whether the compiler
chose to emit FMA instructions; see [ADR-0004](adr/0004-numerical-conventions.md).
