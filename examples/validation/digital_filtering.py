"""Digital filtering with mdDSP: remove an unwanted high-frequency component.

A Butterworth low-pass filter is designed and applied with mdDSP and compared
with SciPy: the frequency response, the filter itself on the same
coefficients, and the complete design-and-filter result.

    pip install mddsp scipy matplotlib  # in Colab: !pip install mddsp
    python digital_filtering.py
"""

# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy import signal

import mddsp as dsp

print("mddsp", dsp.__version__, "| scipy", scipy.__version__)

# %% Signal: a 10 Hz component to keep, 150 Hz interference and some noise
fs = 1000.0
n = 2000
t = np.arange(n) / fs
clean = dsp.generate.sine(10.0, fs, num_samples=n)
x = (clean
     + dsp.generate.sine(150.0, fs, num_samples=n, amplitude=0.5)
     + dsp.generate.white_noise(num_samples=n, std=0.1, seed=2))

# %% Design: 6th-order Butterworth low-pass at 40 Hz, as second-order sections
order, cutoff = 6, 40.0
sos = dsp.filter.butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
sos_ref = signal.butter(order, cutoff, btype="lowpass", fs=fs, output="sos")

# The two libraries may pair poles and zeros into sections differently, so the
# designs are compared through their frequency response.
f, h = dsp.filter.sosfreqz(sos, worN=2048, fs=fs)
_, h_ref = signal.sosfreqz(sos_ref, worN=2048, fs=fs)
resp_err = np.max(np.abs(h - h_ref))
print(f"max |H_mddsp - H_scipy|             = {resp_err:.2e}")

# %% Filtering
y = dsp.filter.sosfilt(sos, x)

# Same coefficients in both libraries: isolates the filtering itself.
same_err = np.max(np.abs(dsp.filter.sosfilt(sos_ref, x) - signal.sosfilt(sos_ref, x)))
# Each library with its own design: the end-to-end result.
total_err = np.max(np.abs(y - signal.sosfilt(sos_ref, x)))
print(f"max |y_mddsp - y_scipy| (same sos)  = {same_err:.2e}")
print(f"max |y_mddsp - y_scipy| (own sos)   = {total_err:.2e}")

# Attenuation of the 150 Hz interference. The filter starts from rest, so the
# first part of the output contains its transient response; the attenuation is
# measured on the steady state (t >= 0.5 s) and compared with the design.
_, h150 = dsp.filter.sosfreqz(sos, worN=[150.0], fs=fs)
designed_db = 20 * np.log10(np.abs(h150[0]))

steady = slice(500, n)
m = n - 500
k150 = int(round(150.0 * m / fs))
tone = dsp.generate.sine(150.0, fs, num_samples=n, amplitude=0.5)
tone_out = dsp.filter.sosfilt(sos, tone)
measured_db = 20 * np.log10(np.abs(dsp.rfft(tone_out[steady])[k150]) / np.abs(dsp.rfft(tone[steady])[k150]))
print(f"150 Hz attenuation: designed {designed_db:.2f} dB, measured {measured_db:.2f} dB (steady state)")

# Double-precision results; the bounds allow for rounding in a 6th-order
# recursion and for the different section pairing.
assert resp_err < 1e-10, resp_err
assert same_err < 1e-12, same_err
assert total_err < 1e-10, total_err
assert abs(measured_db - designed_db) < 0.01, (measured_db, designed_db)

# %% Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
ax1.plot(f, 20 * np.log10(np.maximum(np.abs(h), 1e-12)), lw=1.5, label="mdDSP")
ax1.plot(f, 20 * np.log10(np.maximum(np.abs(h_ref), 1e-12)), "--", lw=1, label="SciPy")
ax1.axvline(cutoff, color="gray", lw=0.8)
ax1.set(xlabel="Frequency (Hz)", ylabel="Magnitude (dB)", ylim=(-120, 5),
        title=f"6th-order Butterworth low-pass, {cutoff:.0f} Hz")
ax1.grid(alpha=0.3)
ax1.legend()

window = slice(0, 500)
ax2.plot(t[window], x[window], lw=0.8, alpha=0.6, label="input")
ax2.plot(t[window], y[window], lw=1.5, label="filtered (mdDSP)")
ax2.set(xlabel="Time (s)", ylabel="Amplitude",
        title=f"150 Hz interference attenuated by {-measured_db:.1f} dB (steady state)")
ax2.grid(alpha=0.3)
ax2.legend()
fig.tight_layout()
fig.savefig("digital_filtering.png", dpi=150)
if plt.get_backend().lower() != "agg":   # no window when run headless
    plt.show()
