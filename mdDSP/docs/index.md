# mdDSP

mdDSP is a C++20 digital signal processing library with a Python interface.
This documentation covers installation, numerical conventions, APIs and measured
performance. See the guides to get started.

```{toctree}
:maxdepth: 1
:caption: User guide

guide/installation
guide/quickstart
guide/arrays
guide/torch
guide/backends
guide/graph
guide/memory
guide/edge-hardware
guide/jetson
```

```{toctree}
:maxdepth: 1
:caption: API reference

api/python
api/cpp
policy/api-stability
```

```{toctree}
:maxdepth: 1
:caption: Mathematics

mathematics/dft-and-fft
mathematics/real-fft
mathematics/fft-any-length
mathematics/windows
mathematics/convolution
mathematics/stft
mathematics/digital-filters
mathematics/spectral-estimation
mathematics/signal-generation
mathematics/dct-hilbert-goertzel
mathematics/streaming
mathematics/audio-features
mathematics/adaptive-filters
mathematics/simd-and-parallel-execution
mathematics/gpu-fft
mathematics/processing-graph
mathematics/differentiable-dsp
mathematics/operator-costs
```

```{toctree}
:maxdepth: 1
:caption: Design

architecture/overview
research/landscape
architecture/adr/0001-cpp20-core-with-python-bindings
architecture/adr/0002-interleaved-complex-layout
architecture/adr/0003-plan-execute-split
architecture/adr/0004-numerical-conventions
architecture/adr/0005-defer-backend-abstraction
architecture/adr/0006-radix2-traversal-variants
architecture/adr/0007-real-fft-packing-and-in-place-mode
architecture/adr/0008-filter-design-in-zpk-and-sections
architecture/adr/0009-stateful-filters-for-streaming
architecture/adr/0010-any-length-fft-and-workspaces
architecture/adr/0011-streaming-primitives
architecture/adr/0012-simd-kernels-bit-identical-dispatch
architecture/adr/0013-thread-parallelism
architecture/adr/0014-cuda-backend-and-backend-interface
architecture/adr/0015-processing-graph
architecture/adr/0016-measured-cost-models
architecture/adr/0017-metal-and-jetson
architecture/adr/0018-row-views-and-batch-processing
architecture/adr/0019-pytorch-integration
research/heterogeneous-placement
research/ai-integration
```

```{toctree}
:maxdepth: 1
:caption: Performance and validation records

performance/fft-foundations
performance/dsp-fundamentals
performance/streaming-and-transforms
performance/cpu-and-cuda
performance/execution-engine
performance/release-preparation
performance/audit-report
performance/batch-processing
performance/pytorch-interoperability
differentiable-dsp-report
audit/architecture-review
audit/numerical-accuracy
audit/memory-safety
audit/performance-validation
audit/platform-validation
audit/research-validation
audit/ci-validation
audit/safety-and-correctness
audit/issue-registry
validation-summary
```
