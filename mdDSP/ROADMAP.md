# Roadmap

mdDSP is in alpha development. The current priority is reliability,
documentation and usability rather than adding new features.

## Current status

The library includes Fourier transforms, filtering, spectral analysis, audio
features, resampling, streaming and multichannel processing. It also provides
CPU SIMD kernels, a processing graph, a limited CUDA backend and PyTorch
integration with differentiable DSP operators.

The safety and correctness audit has been merged. Its final branch
Before the rename, the CI run passed all 20 jobs ([run 50273420271](https://github.com/mizgin8240/OpenDSP/actions/runs/50273420271)).
This does not cover every hardware configuration or establish production readiness.
See the [audit report](docs/audit/safety-and-correctness.md) for the fixes,
validation results and remaining limitations.

## Near-term work

- Simplify user and developer documentation, installation instructions and examples.
- Review build and release dependencies. The security reporting policy is in [SECURITY.md](SECURITY.md).
- Complete the C++ API reference: document missing public members,
  resolve Doxygen cross-references and enable warnings as errors once resolved.
- Run and validate the GitHub wheel workflow for Linux, macOS and Windows.
- Review the API for consistency and test it in real applications.
- Improve regression tests for poorly covered code paths.

## Outstanding validation

- CUDA on Linux, NVIDIA Compute Sanitizer and multi-device CUDA.
- Raw device pointer extent checks in `cuda::FftPlan::execute_device`; the
  existing limitation remains open.
- Physical edge hardware, including Jetson.
- JAX and torchaudio integration in CI, and PyTorch Inductor compatibility.
- MSVC debug STL limitation (CI-019, previously accepted).
- Reproducible benchmarks across several machines, including comparisons with
  FFTW, KissFFT and Apple Accelerate.

## Future development

New features will be prioritized according to measured bottlenecks and actual
application requirements. The following items are candidates, not release commitments.

- **Transforms:** SIMD mixed-radix FFT and real-FFT post-processing;
  Rader/hybrid algorithms for large prime factors if benchmarks justify them.
- **GPU:** real-input and arbitrary-length FFTs, filtering and a native
  real-to-complex kernel; evaluate a Metal backend when hardware is available.
- **Streaming and graphs:** streaming STFT synthesis, rate-changing nodes,
  feedback, GPU graph steps and partitioned convolution.
- **Differentiable DSP:** faster per-channel FIR coefficient gradients;
  gradients for IIR, resampling, spectral estimation and mel/MFCC/LFCC;
  forward-mode differentiation.

Additional algorithm and performance targets are described in the
[differentiable DSP report](docs/differentiable-dsp-report.md).

## Release criteria

A stable release requires documented API contracts, numerical and regression
validation, reproducible builds, tested distribution packages and a clear
account of supported platforms and unresolved limitations. Version 1.0 remains
pending until the relevant release requirements are met.

## Development history

Detailed implementation and measurement records remain available:
[performance reports](docs/performance/), [differentiable DSP report](docs/differentiable-dsp-report.md) and
[validation audits](docs/audit/). Open validation issues are tracked in the
[issue registry](docs/audit/issue-registry.md) and the individual audit reports.
