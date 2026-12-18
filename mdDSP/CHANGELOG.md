# Changelog

Notable changes to mdDSP are listed here. The project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/). Before 1.0, minor releases may introduce incompatible API changes.

## [Unreleased]

### Added

- Batch and multichannel processing, including axis selection, worker counts and output buffers for supported Python operations.
- CPU DLPack input support for compatible arrays and tensors.
- Optional PyTorch integration with native CPU operators and CUDA FFT operators.
- Reverse-mode differentiation for FFT, IFFT, RFFT, IRFFT, STFT, ISTFT, FIR filtering, convolution and correlation. Second derivatives are supported for these operators (for ISTFT, with respect to the spectrum only).
- Learnable FIR, low-pass, band-pass and filter-bank modules in `mddsp.torch.nn`.
- CUDA inverse real FFT and device-memory FFT execution on caller-provided streams.
- AArch64 NEON kernels for radix-2 FFT and FIR filtering.
- Calibrated FIR method selection, reusable spectrogram and cepstral plans, and additional FFT output-buffer support.
- Guard-page tests, concurrency stress tests, six fuzzing targets and CPU code coverage reporting.
- Package installation and external CMake consumer tests, plus additional compiler and sanitizer configurations.
- Memory ownership and edge hardware documentation, and third-party notices in distribution packages.

### Changed

- The Python recursive filters, C++ `SosFilter<float>` and the SOS nodes of float32 graphs now use double-precision coefficients, state and computation for float32 signals. The C++ `IirFilter<float>` still computes in float. Numerical results may differ from 0.9.0.
- `fir_filter` accepts `method="auto"`, `"direct"` and `"fft"`. Automatic selection uses measured crossover rules, with optional calibration.
- `nperseg` defaults to the supplied window length for array windows and to 256 for named windows in STFT and spectral estimation functions.
- Supported audio and spectral functions preserve float32 output for float32 inputs; sensitive accumulations use double precision.
- STFT and ISTFT support leading batch dimensions. Convolution and correlation support multidimensional signals with one-dimensional kernels.
- Python argument validation is stricter. Non-integer sizes, unsupported device inputs, invalid output buffers and overlapping writable views are rejected rather than silently converted. Some exception types have changed.
- `resample_poly` limits reduced rate ratios to 2^20 to bound resource requirements.
- Improved FFT planning, FIR execution, batch feature extraction and gradient memory usage.
- CUDA host execution uses a per-device mdDSP memory pool and per-thread streams.
- Builds reject fast-math options that conflict with numerical guarantees.

### Fixed

- Out-of-bounds memory access and size overflow in FFT planning, FFT-based FIR filtering, YIN, resampling, adaptive filters and filter-bank construction.
- SIMD FIR tail reads beyond the input buffer, invalid graph node references and use of moved-from graph and FFT plan objects.
- CUDA buffer size overflow, device mismatches, asynchronous plan initialization and memory-pool cleanup on errors.
- Numerical instability in narrow-band recursive filters, high-order IIR designs, low-energy adaptive filtering and extreme-amplitude spectral calculations.
- ISTFT gradient handling near zero window energy and CUDA real FFT gradients for single-sample transforms.
- Incorrect handling of lazy conjugate and negative tensor views, complex-to-real conversion, misaligned arrays and concurrent access to stateful Python objects.
- Invalid hop lengths, transform sizes, non-finite parameters and resource allocation requests.
- Thread-pool construction failures and parallel FFT work partitioning.
- CPU-only CUDA stubs, compiler compatibility, allocation instrumentation and sanitizer-related build failures.

### Security

- Added input, size, overlap and allocation checks at native and Python API boundaries.
- Added regression tests for identified memory-safety defects and fuzzing-based findings.
- Restricted GitHub Actions token permissions to read-only repository contents.

The next release is intended to be 0.10.0 because of changes to numerical results and API error behavior. It has not been released. Low-level CUDA pointer APIs still require the caller to provide valid buffers of sufficient size. Additional CUDA sanitizer and multi-GPU validation remains outstanding.

## [0.9.0] - 2026-12-15

### Added

- C++20 DSP library with CMake installation and export, and Python bindings.
- Direct DFT, arbitrary-length FFT, real FFT, DCT, Hilbert transform, Goertzel and STFT/ISTFT.
- Window functions, convolution, correlation, FIR and IIR design, streaming filters and frequency response analysis.
- Periodogram, Welch PSD, cross-spectral density and coherence.
- Signal generators, polyphase resampling, spectrograms, mel and linear filter banks, MFCC, LFCC, pitch estimation and voice activity detection.
- LMS, NLMS, RLS, Kalman filtering, Wiener FIR, LPC and Levinson–Durbin.
- Reusable transform plans, aligned containers, explicit workspaces and a single-producer/single-consumer ring buffer.
- AVX2 and AVX-512 acceleration, runtime SIMD selection and threaded FFT execution.
- Optional CUDA radix-2 complex FFT backend, device and pinned memory buffers, and stream management.
- Block-processing graph with buffer reuse, element-wise fusion and profiling.
- Calibrated FFT backend selection and direct/FFT FIR method selection.
- Python and C++ examples, mathematical notes, API documentation, tests and benchmark tools.
- CI configurations and CPU wheel build workflows for supported platforms.

### Changed

- Optimized twiddle generation, FIR accumulation, polyphase filtering and FFT-based convolution.
- Added cached transform plans to the Python interface.
- Documented the API stability policy and marked the project as alpha.

Detailed development records and earlier benchmark results are retained in the repository documentation and Git history.
