# mdDSP examples

Three short examples of the `mddsp` package. Each computes its result with
mdDSP, checks it against NumPy or SciPy, and saves a figure. A check that
fails stops the script with an `AssertionError`.

| Example | Shows | Reference | Result |
|---|---|---|---|
| [`fft_analysis`](fft_analysis.py) | frequency components of a noisy two-tone signal (1000 samples, not a power of two) | `numpy.fft.rfft` | 50 Hz and 120 Hz found with amplitudes 0.991 and 0.502; relative difference 1.5e-16 |
| [`digital_filtering`](digital_filtering.py) | 6th-order Butterworth low-pass at 40 Hz removing 150 Hz interference | `scipy.signal.butter`, `sosfreqz`, `sosfilt` | frequency responses agree to 6.6e-15; outputs to 8.9e-15 (bit-identical with the same coefficients); 72.7 dB attenuation at 150 Hz, equal to the design |
| [`spectrogram`](spectrogram.py) | short-time Fourier transform of a 100 Hz to 3 kHz sweep plus a 1 kHz tone | `scipy.signal.spectrogram` | relative difference 2.6e-16; the sweep is tracked to within half a frequency bin |

Results from `mddsp` 0.9.0, NumPy 2.5.5, SciPy 1.18.1, Python 3.12, Windows x64.

## Running

Each example is available as a script (`.py`) and as a notebook (`.ipynb`)
with the same code. The notebook's first cell installs mdDSP, so it runs on
Google Colab as is.

```sh
pip install mddsp scipy matplotlib
python fft_analysis.py
python digital_filtering.py
python spectrogram.py
```

![Spectrogram of a frequency sweep](spectrogram.png)
