"""Time-frequency analysis with mdDSP: the spectrogram of a frequency sweep.

The short-time Fourier transform is computed with mdDSP and compared with
scipy.signal.spectrogram using the same window, frame length and hop.

    pip install mddsp scipy matplotlib  # in Colab: !pip install mddsp
    python spectrogram.py
"""

# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy import signal

import mddsp as dsp

print("mddsp", dsp.__version__, "| scipy", scipy.__version__)

# %% Signal: a linear sweep from 100 Hz to 3 kHz plus a steady 1 kHz tone
fs = 8000.0
duration = 2.0
n = int(fs * duration)
x = (dsp.generate.chirp(100.0, 3000.0, duration, fs, num_samples=n)
     + dsp.generate.sine(1000.0, fs, num_samples=n, amplitude=0.3)
     + dsp.generate.white_noise(num_samples=n, std=0.01, seed=3))

# %% STFT with mdDSP: periodic Hann window, 256-sample frames, hop 64
nperseg, hop = 256, 64
Z = dsp.stft(x, window="hann", nperseg=nperseg, hop=hop)      # (frames, bins)
power = np.abs(Z) ** 2
times = (np.arange(Z.shape[0]) * hop + nperseg / 2) / fs
freqs = dsp.rfftfreq(nperseg, d=1 / fs)

# %% Comparison with SciPy
# Same framing (no padding, frame t starts at t * hop), no detrending, and the
# raw complex STFT: SciPy's 'spectrum' scaling divides by the window sum.
f_ref, t_ref, Z_ref = signal.spectrogram(
    x, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg - hop,
    detrend=False, scaling="spectrum", mode="complex")
window_sum = signal.get_window("hann", nperseg).sum()
Z_ref = Z_ref.T * window_sum                                  # (frames, bins)

assert Z.shape == Z_ref.shape, (Z.shape, Z_ref.shape)
rel_err = np.max(np.abs(Z - Z_ref)) / np.max(np.abs(Z_ref))
print(f"frames x bins: {Z.shape[0]} x {Z.shape[1]}")
print(f"max |mddsp - scipy| / max |scipy| = {rel_err:.2e}")
assert np.allclose(times, t_ref) and np.allclose(freqs, f_ref)
assert rel_err < 1e-12, rel_err

# The strongest bin of each frame follows the sweep's straight line. Frames
# where the sweep crosses the 1 kHz tone are left out; elsewhere the error can
# only come from the bin spacing, so it is at most half a bin.
ridge = freqs[np.argmax(np.where(np.abs(freqs - 1000.0) > 60, power, 0), axis=1)]
expected = 100.0 + (3000.0 - 100.0) * times / duration
away = np.abs(expected - 1000.0) > 100.0
track_err = np.max(np.abs(ridge - expected)[away])
half_bin = fs / nperseg / 2
print(f"largest deviation of the sweep from 100 Hz + 1450 Hz/s * t: {track_err:.1f} Hz "
      f"(half a bin: {half_bin:.2f} Hz)")
assert track_err <= half_bin + 1e-9, track_err

# %% Plot
db = dsp.audio.power_to_db(power, ref=power.max(), top_db=80.0)
fig, ax = plt.subplots(figsize=(8, 4))
mesh = ax.pcolormesh(times, freqs, db.T, shading="auto", cmap="magma")
fig.colorbar(mesh, ax=ax, label="Power (dB)")
ax.set(xlabel="Time (s)", ylabel="Frequency (Hz)",
       title=f"Spectrogram, 100 Hz to 3 kHz sweep + 1 kHz tone (difference to SciPy: {rel_err:.1e})")
fig.tight_layout()
fig.savefig("spectrogram.png", dpi=150)
if plt.get_backend().lower() != "agg":   # no window when run headless
    plt.show()
