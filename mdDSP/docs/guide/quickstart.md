# Quick start

## Python

```python
import numpy as np
import mddsp as dsp

fs = 48_000
x = dsp.generate.sine(frequency=1000, sample_rate=fs, duration=1.0)

X = dsp.fft(x.astype(complex))                    # any length
P = np.abs(dsp.rfft(x)) ** 2
f, psd = dsp.spectral.welch(x, fs=fs, nperseg=1024)

sos = dsp.filter.butter(4, 2000, btype="low", fs=fs, output="sos")
y = dsp.filter.sosfilt(sos, x)

mfcc = dsp.audio.mfcc(x, sample_rate=fs, n_mfcc=40)
```

Plans, threads and backends (CUDA requires a CUDA-enabled build and a supported GPU):

```python
plan = dsp.FftPlan(4096, dtype=np.complex64)
batch = np.ones((8, 4096), dtype=np.complex64)
Y = dsp.fft(batch, workers=-1)
Y = dsp.fft(batch, backend="auto")
if "cuda" in dsp.backends.available():
    Y = dsp.fft(batch, backend="cuda")
```

On one machine and build, all thread counts and the CPU and CUDA backends
give bit-identical complex FFTs (conditions in [backends](backends.md)).

## C++

FFT example:

```cpp
#include <mddsp/mddsp.hpp>
#include <complex>
#include <vector>

int main() {
    mddsp::FftPlan<float> plan(1024);
    std::vector<std::complex<float>> x(1024), X(1024);
    plan.execute(x, X, mddsp::Direction::forward);
}
```

For streaming filters and workspace requirements, see [memory ownership](memory.md).
See the [processing graph](graph.md) for chains of filters, and
[backends](backends.md) for threads and CUDA.
