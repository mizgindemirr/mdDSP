"""Basic use of the mdDSP Fourier transforms from Python.

Run with the package installed (`pip install .`) or with PYTHONPATH pointing at
<build>/python.
"""

import numpy as np

import mddsp as dsp

sample_rate = 16000.0
n = 1024
t = np.arange(n) / sample_rate
x = np.sin(2 * np.pi * 1000.0 * t) + 0.25 * np.sin(2 * np.pi * 3500.0 * t)

# One-off transform; the plan is built internally.
spectrum = dsp.fft(x)
magnitude = np.abs(spectrum[: n // 2]) / (n / 2)
for k in np.flatnonzero(magnitude > 1e-6):
    print(f"bin {k:3d}  {k * sample_rate / n:9.3f} Hz  amplitude {magnitude[k]:.12f}")

# Round trip.
print("max |ifft(fft(x)) - x| =", np.max(np.abs(dsp.ifft(spectrum) - x)))

# Repeated transforms of one size: build the plan once and reuse the output
# buffer. Here: four consecutive frames of a longer single-precision signal.
long_t = np.arange(4 * n) / sample_rate
long_x = np.sin(2 * np.pi * 1000.0 * long_t).astype(np.float32)
plan = dsp.FftPlan(n, dtype=np.complex64)
out = np.empty(n, dtype=np.complex64)
for frame in long_x.reshape(4, n):
    plan.forward(frame, out=out)
    print("frame peak bin:", int(np.argmax(np.abs(out[: n // 2]))))

# Lengths that are not powers of two: only the O(N^2) reference DFT for now.
print("dft of 1000 samples, bin 0:", dsp.dft(np.ones(1000))[0])
