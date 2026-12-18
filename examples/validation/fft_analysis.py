"""FFT analysis with mdDSP: find the frequency components of a noisy signal.

The spectrum is computed with mdDSP and compared with NumPy's FFT.

    pip install mddsp matplotlib        # in Colab: !pip install mddsp
    python fft_analysis.py
"""

# %%
import numpy as np
import matplotlib.pyplot as plt

import mddsp as dsp

print("mddsp", dsp.__version__, "| numpy", np.__version__)

# %% Test signal: two tones in white noise
fs = 1000.0          # sample rate, Hz
n = 1000             # 1 s of data; not a power of two
tones = [(50.0, 1.0), (120.0, 0.5)]   # (frequency in Hz, amplitude)

x = dsp.generate.white_noise(num_samples=n, std=0.2, seed=1)
for f, a in tones:
    x = x + dsp.generate.sine(f, fs, num_samples=n, amplitude=a)

# %% Spectrum with mdDSP
X = dsp.rfft(x)
freqs = dsp.rfftfreq(n, d=1 / fs)
amplitude = 2 * np.abs(X) / n          # single-sided amplitude spectrum
amplitude[0] /= 2                      # the DC bin is not doubled

# The two largest peaks
peaks = np.sort(np.argsort(amplitude)[-2:])
for k in peaks:
    print(f"peak at {freqs[k]:6.1f} Hz, amplitude {amplitude[k]:.3f}")

# %% Comparison with NumPy
X_ref = np.fft.rfft(x)
rel_err = np.max(np.abs(X - X_ref)) / np.max(np.abs(X_ref))
print(f"max |mddsp - numpy| / max |numpy| = {rel_err:.2e}")

# A floating-point FFT of this size agrees to about 1e-15 relative error; the
# check leaves a wide margin and still catches any real difference.
assert rel_err < 1e-12, rel_err
assert np.allclose(freqs[peaks], [f for f, _ in tones])
assert np.allclose(amplitude[peaks], [a for _, a in tones], atol=0.05)

# %% Plot
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(freqs, amplitude, lw=1, label="mdDSP rfft")
ax.plot(freqs, 2 * np.abs(X_ref) / n, "--", lw=1, alpha=0.7, label="NumPy rfft")
for k in peaks:
    ax.annotate(f"{freqs[k]:.0f} Hz", (freqs[k], amplitude[k]),
                textcoords="offset points", xytext=(6, 4))
ax.set(xlabel="Frequency (Hz)", ylabel="Amplitude", xlim=(0, fs / 2),
       title=f"Amplitude spectrum (relative difference to NumPy: {rel_err:.1e})")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("fft_analysis.png", dpi=150)
if plt.get_backend().lower() != "agg":   # no window when run headless
    plt.show()
