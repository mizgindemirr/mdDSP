# mdDSP

[![PyPI](https://img.shields.io/pypi/v/mddsp)](https://pypi.org/project/mddsp/)
[![CI](https://github.com/mizgindemirr/mdDSP/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mizgindemirr/mdDSP/actions/workflows/ci.yml)

mdDSP is an open-source digital signal processing library written in C++20,
with Python bindings. It provides DSP algorithms for numerical computing,
audio processing and machine learning research, with CPU execution and an
optional CUDA backend.

The C++ core implements the DSP algorithms directly. NumPy, SciPy and
other reference implementations are used for numerical validation and
performance comparisons.

## Features

- DFT, FFT, real FFT, DCT, Hilbert transform, Goertzel and STFT/ISTFT.
- Digital filter design, FIR and IIR filtering, convolution and correlation.
- Spectral estimation, signal generation, audio features and polyphase resampling.
- Adaptive filtering, including LMS, NLMS and RLS, and Kalman filtering.
- Stateful streaming processors, processing graphs and multichannel operations.
- SIMD acceleration (AVX2, AVX-512 and NEON, depending on the operation),
  multithreaded execution and reusable FFT plans.
- Optional CUDA acceleration for power-of-two complex FFTs.
- PyTorch integration, DLPack tensor exchange and differentiable DSP operators.

## Installation

Install from [PyPI](https://pypi.org/project/mddsp/):

```bash
pip install mddsp
```

The published wheels are CPU-only, with builds for Python 3.9–3.13 on
Linux (x86-64 and ARM64), macOS (ARM64 and x86-64) and Windows (x86-64).

NumPy is installed as a dependency.

For optional PyTorch integration:

```bash
pip install "mddsp[torch]"
```

### Build from source

A C++20 compiler, CMake 3.21 or later and Python 3.9 or later are required.

```bash
git clone https://github.com/mizgindemirr/mdDSP.git
cd mdDSP
python -m pip install . -Ccmake.define.MDDSP_ENABLE_CUDA=OFF
```

To enable the optional CUDA backend, follow the
[installation guide](docs/guide/installation.md).

### C++ library and tests

From the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMDDSP_ENABLE_CUDA=OFF
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

See the [installation guide](docs/guide/installation.md) for compiler
requirements, CUDA configuration and CMake integration.

## Quick start

### Python

```python
import numpy as np
import mddsp as dsp

fs = 16_000
x = dsp.generate.sine(frequency=1000, sample_rate=fs, duration=1.0)

X = dsp.rfft(x)
f = np.fft.rfftfreq(len(x), d=1 / fs)

sos = dsp.filter.butter(4, 2000, btype="low", fs=fs, output="sos")
y = dsp.filter.sosfilt(sos, x)
```

### C++

```cpp
#include <mddsp/mddsp.hpp>
#include <complex>
#include <vector>

int main() {
    mddsp::FftPlan<float> plan(1024);
    std::vector<std::complex<float>> x(1024), X(1024);

    x[0] = 1.0f;
    plan.execute(x, X, mddsp::Direction::forward);
}
```

See the [quick-start guide](docs/guide/quickstart.md) and [examples](examples/)
for more usage examples.

### Validated examples

FFT analysis, digital filtering and a spectrogram computed with mdDSP and
compared with NumPy and SciPy: [examples/validation](examples/validation/).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mizgindemirr/mdDSP/blob/main/examples/validation/spectrogram.ipynb)

![Spectrogram of a 100 Hz to 3 kHz sweep computed with mdDSP](examples/validation/spectrogram.png)

## Design and performance

mdDSP separates transform planning from execution, supports reusable
workspaces and exposes device transfers explicitly. Selected processing paths
avoid heap allocations after initialization or warm-up. The applicable
conditions are described in the [memory guide](docs/guide/memory.md).

Numerical tests compare results with reference implementations and analytical
bounds. Benchmarks measure execution time, numerical error and, where
applicable, memory use. Performance depends on the operation, input size,
precision, hardware and build configuration; mdDSP does not aim to be faster
than established libraries on every workload.

See the [mathematical documentation](docs/mathematics/),
[benchmark sources](benchmarks/) and
[performance validation](docs/audit/performance-validation.md).

## Project status

mdDSP is in alpha development. Version 0.9.0 is available on
[PyPI](https://pypi.org/project/mddsp/0.9.0/). APIs and implementation
details may change before 1.0.

A recorded development CI run covers C++ and Python tests on Windows, Linux
and macOS, Linux ARM64, CPU PyTorch, sanitizer configurations, fuzz testing,
packaging and documentation. Some tests require specific hardware or build
configurations.

The [safety and correctness audit](docs/audit/safety-and-correctness.md)
records fixes for memory safety, input validation and numerical correctness,
with regression tests. The audit also documents outstanding limitations.

CUDA has been tested separately on an RTX 5070. GPU execution is not covered
by the recorded CI matrix. Linux CUDA, Compute Sanitizer and multi-GPU
validation remain open in the audit.

### Current limitations

- No Metal backend or rate-changing processing graph nodes.
- Mixed-radix FFTs do not currently use SIMD kernels.
- CUDA transforms are limited to power-of-two lengths; PyTorch real FFTs
  use the complex CUDA FFT internally. General GPU filtering and audio
  operators are not implemented.
- Analytic gradients are available for selected operators, including FFT,
  STFT/ISTFT, FIR and convolution, but not for IIR filtering, resampling,
  spectral estimation or mel/MFCC/LFCC features.
- Low-level CUDA APIs accepting raw device pointers require callers to
  provide valid, sufficiently sized device memory.
- Allocation-free execution is available only on documented paths and does
  not imply a hard real-time latency guarantee.

See the [backend guide](docs/guide/backends.md),
[PyTorch guide](docs/guide/torch.md) and [roadmap](ROADMAP.md) for details.

## Documentation

- [User guide and API reference](docs/index.md)
- [Architecture](docs/architecture/overview.md)
- [Mathematical foundations](docs/mathematics/)
- [Differentiable DSP](docs/mathematics/differentiable-dsp.md)
- [API stability policy](docs/policy/api-stability.md)
- [Safety and correctness audit](docs/audit/safety-and-correctness.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development, testing and benchmark
requirements.

## License

mdDSP is licensed under the [MIT License](LICENSE). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party notices.
