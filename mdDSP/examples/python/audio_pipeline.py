"""The project brief's example pipeline, plus the Phase 3 features around it.

Run with the package installed (`pip install .`) or with PYTHONPATH pointing at
<build>/python.
"""

import numpy as np

import mddsp as dsp

# --- The brief's target API (section 6), unchanged except for backend=. ---
signal = dsp.generate.sine(frequency=1000, sample_rate=16000, duration=3.0)
spectrum = dsp.fft(signal)  # 48000 samples: mixed radix (2^7 * 3 * 5^3)
filtered = dsp.filter.lowpass(signal, cutoff=3000, sample_rate=16000)
features = dsp.audio.mfcc(filtered, sample_rate=16000, n_mfcc=40)
print("FFT algorithm for 48000 points:", dsp.FftPlan(48000).algorithm)
print("MFCC matrix (frames, coefficients):", features.shape)

# --- A synthetic "voice": harmonic tone at 196 Hz in bursts, over pink noise. ---
fs = 16000
t = np.arange(2 * fs) / fs
voice = sum(np.sin(2 * np.pi * 196.0 * k * t) / k for k in range(1, 8))
voice *= (np.floor(t * 2) % 2 == 1)  # on for every other half second
x = 0.3 * voice + dsp.generate.pink_noise(num_samples=t.size, std=0.02, seed=1)

active = dsp.audio.voice_activity(x, frame_length=400, hop_length=160)
f0, aperiodicity = dsp.audio.pitch_yin(x, fs, fmin=80, fmax=500, frame_length=1024, hop_length=160)
voiced = ~np.isnan(f0)
print(f"voice activity in {active.mean():.0%} of frames; median f0 of voiced frames: "
      f"{np.median(f0[voiced]):.1f} Hz")

# --- Spectral shape features from a magnitude spectrogram. ---
mag = np.sqrt(dsp.audio.spectrogram(x, n_fft=512, hop_length=160))
print("mean spectral centroid: %.0f Hz" % dsp.audio.spectral_centroid(mag, fs, 512).mean())

# --- Resample 16 kHz -> 44.1 kHz (SciPy-compatible) and back. ---
up = dsp.audio.resample_poly(x, 441, 160)
back = dsp.audio.resample_poly(up, 160, 441)
print("44.1 kHz length:", up.size, " round-trip RMS error: %.2e" % np.sqrt(np.mean((back - x) ** 2)))

# --- Echo cancellation with NLMS: far-end x, echo through a room response. ---
rng = np.random.default_rng(2)
room = rng.standard_normal(128) * np.exp(-np.arange(128) / 25)
far = dsp.generate.white_noise(num_samples=3 * fs, seed=3)
echo = dsp.filter.fir_filter(room, far)
# The microphone also picks up near-end noise 50 dB below the echo; without it
# the canceller would converge to machine precision (an unrealistic ~300 dB).
mic = echo + dsp.generate.white_noise(num_samples=far.size, seed=4, std=np.std(echo) * 10 ** (-50 / 20))
_, residual = dsp.adaptive.NlmsFilter(128, mu=0.5).process(far, mic)
erle = 10 * np.log10(np.sum(mic[-fs:] ** 2) / np.sum(residual[-fs:] ** 2))
print(f"echo-return-loss enhancement after 2 s: {erle:.1f} dB")
