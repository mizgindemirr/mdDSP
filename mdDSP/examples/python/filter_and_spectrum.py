"""Filter design, streaming filtering, STFT and spectral estimation from Python.

Run with the package installed (`pip install .`) or with PYTHONPATH pointing at
<build>/python.
"""

import numpy as np

import mddsp as dsp

fs = 16000.0
t = np.arange(1 << 16) / fs
rng = np.random.default_rng(1)
x = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 5000 * t) + 0.1 * rng.standard_normal(t.size)

# The brief's target call: a causal Butterworth low-pass (order 4 by default).
low = dsp.filter.lowpass(x, cutoff=3000, sample_rate=fs)

# An elliptic band-pass, applied block by block as in a real-time callback.
sos = dsp.filter.ellip(6, 0.5, 60, [700, 1500], btype="bandpass", fs=fs)
stream = dsp.filter.SosFilter(sos)
band = np.concatenate([stream.process(block) for block in np.split(x, x.size // 256)])
assert np.array_equal(band, dsp.filter.sosfilt(sos, x))  # block-invariant

f, h = dsp.filter.sosfreqz(sos, 4096, fs=fs)
print("band-pass gain at 1 kHz: %.2f dB" % (20 * np.log10(abs(h[np.argmin(abs(f - 1000))]))))

for name, y in (("input", x), ("low-pass 3 kHz", low), ("band-pass", band)):
    f, p = dsp.spectral.welch(y, fs=fs, nperseg=1024, scaling="spectrum")
    k1, k5 = np.argmin(abs(f - 1000)), np.argmin(abs(f - 5000))
    print(f"{name:<15} power at 1 kHz {p[k1]:.3f}, at 5 kHz {p[k5]:.2e}")

# STFT and its least-squares inverse.
s = dsp.stft(x, "hann", nperseg=512, hop=128)
back = dsp.istft(s, "hann", hop=128)
print("STFT frames x bins:", s.shape, " reconstruction error (interior):",
      np.max(np.abs(back[512:-512] - x[512 : back.size - 512])))

# Fast convolution chooses its method automatically.
print("convolve 65536 x 2048 uses", dsp.choose_convolution_method(65536, 2048))
