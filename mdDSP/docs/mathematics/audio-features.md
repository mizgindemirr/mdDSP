# Audio features, pitch, voice activity and resampling

Conventions follow librosa's documented definitions, so features can be
exchanged with existing pipelines. Feature matrices are stored frames ×
features, the transpose of librosa's layout. librosa itself is not a test
dependency: the definitions below are tested against independent NumPy
implementations, not against librosa's code.

## 1. Mel scale and filter banks

Pitch perception is roughly linear in frequency below 1 kHz and logarithmic
above. Two standard mel scales capture this:

- **Slaney** (Auditory Toolbox; librosa's default):
  $m = f/(200/3)$ below 1000 Hz, $m = 15 + \ln(f/1000)/(\ln 6.4/27)$ above;
- **HTK**: $m = 2595\log_{10}(1 + f/700)$.

A filter bank of $M$ triangular filters places $M + 2$ edge frequencies
equally spaced on the mel scale between $f_\min$ and $f_\max$. Filter $i$
rises linearly from edge $i$ to edge $i+1$ and falls to edge $i+2$, evaluated
at the rfft bin frequencies: $w_{ik} = \max(0, \min(\text{rising}, \text{falling}))$.
With Slaney normalisation each filter is multiplied by
$2/(f_{i+2} - f_i)$, giving all filters equal area. Without it they have
equal peak height. The linear filter bank (for LFCC) spaces the edges equally
in Hz. Its unnormalised triangles sum to exactly 1 between the first and last
centre (partition of unity; tested).

## 2. Spectrogram, mel spectrogram, MFCC, LFCC

- Spectrogram: $|\mathrm{STFT}|^p$ ($p = 2$: power) with a periodic Hann
  window of $n_\text{fft}$ samples and hop $H$. With `center`, the signal is
  padded by $n_\text{fft}/2$ zeros on both sides, so that frame $t$ is
  centred on sample $tH$.
- Mel spectrogram: $E = S\,W^T$ (frames × mel bands).
- dB: $10\log_{10}\max(a_\min, E) - 10\log_{10}\max(a_\min, \text{ref})$, then
  floored at (global maximum − top_db). The floor keeps silent frames from
  dominating the cepstrum with $-100$ dB values.
- MFCC: orthonormal DCT-II along the mel axis of the dB values; the first
  $n$ coefficients. The DCT decorrelates the log energies of overlapping
  bands, and low coefficients describe the spectral envelope.
- LFCC: the same with the linear filter bank. It is useful where
  high-frequency detail matters (e.g. spoofing detection), which the mel scale
  compresses.

## 3. Spectral shape features

Per frame of a magnitude spectrogram $S_k$ at bin frequencies $f_k$:
centroid $\sum f_kS_k/\sum S_k$ (the "centre of mass" of the spectrum);
roll-off: lowest $f_k$ where $\sum_{j\le k}S_j \ge 0.85\sum S$; flux
$\sum_k\max(0, S_{t,k} - S_{t-1,k})$ (half-wave rectified, the
onset-detection convention); entropy
$-\sum p_k\ln p_k/\ln K$ with $p_k = S_k^2/\sum S^2$ (0 for a pure tone, 1 for
flat noise); flatness: geometric over arithmetic mean of $S^2$ (with
$a_\min = 10^{-10}$).

Autocorrelation $r_k = \sum_n x_nx_{n+k}$ is computed as
$\mathrm{IFFT}(|\mathrm{FFT}(x)|^2)$ with zero padding to the next power of
two $\ge 2N - 1$, so no circular wrap-around occurs. It can be returned
unscaled, biased ($/N$, always positive semi-definite) or unbiased
($/(N-k)$).

## 4. Pitch: YIN

YIN (de Cheveigné & Kawahara 2002) estimates the period $\tau$ of a frame
from the difference function

$$d(\tau) = \sum_{j=0}^{W-1}(x_j - x_{j+\tau})^2,$$

which is small at multiples of the period. Its *cumulative mean normalised*
form $d'(\tau) = d(\tau)\,\tau/\sum_{j=1}^{\tau}d(j)$, with $d'(0) = 1$,
removes the bias towards small lags that makes autocorrelation pick
harmonics. The estimate is the first lag in $[f_s/f_\max, f_s/f_\min]$ where
$d'$ dips below a threshold (0.1), followed to its local minimum. If no dip
exists the frame is unvoiced, and the global minimum is reported as
aperiodicity. A parabola through the minimum and its neighbours refines
$\tau$ to sub-sample precision, also at both ends of the search range ($d'$
is evaluated up to $\tau_\max + 1$; before the 0.9 audit the ends were not
refined and the estimate locked to $f_s/\tau_{\min}$, up to 3 % off). The
parabola's shift is used only when it opens upwards, and is clamped to
$[-\tfrac12, \tfrac12]$ sample. If the refined $f_0 = f_s/(\tau + \delta)$
lies outside $[f_\min, f_\max]$, the frame is reported as unvoiced (NaN):
a vertex beyond the searched lags means a period outside the range, which
before the architecture review audit (L20) was reported as a slightly wrong
frequency, or an octave error. Frames whose peak amplitude lies outside
$[10^{-100}, 10^{100}]$ are first scaled by a power of two, which leaves
$d'$ unchanged and avoids overflow and underflow in $d$ (the numerical accuracy review)
(`yin` in `src/audio/features.cpp`).

Measured on harmonic signals at $f_s = 16$ kHz: within 0.1 % from 60 to
700 Hz. Above, the lag grid is coarse (16–20 samples) and the parabola's
bias grows: 0.12 % at 800 Hz and up to 0.30 % between 900 and 1000 Hz
(`tests/python/test_audit_regressions.py`).
A naive (aliased, discontinuous) sawtooth gives a V-shaped minimum, and
parabolic interpolation is then biased by up to about 0.15 % depending on the
fractional period. The difference function is evaluated directly,
$O(W\tau_\max)$ per frame. An FFT-based evaluation is a possible optimisation.

## 5. Voice activity

An energy detector. Frame energies in dB are compared with a noise floor
estimated as a low percentile (default 10 %) of all frame energies plus a
margin (12 dB). Detections are extended by a few frames of hangover so that
word endings are not cut. This is a baseline, robust when speech is
present in less than about 90 % of frames and the SNR is above the margin.
Statistical-model or learned detectors are outside the scope of this review.

## 6. Resampling

Changing the rate by $L/M$ means upsampling by $L$ (insert $L-1$ zeros), a
low-pass at $\min(\pi/L, \pi/M)$ to remove images and prevent aliasing, and
keeping every $M$-th sample. The polyphase form evaluates only the products
that meet non-zero inputs and only the outputs that are kept. Output $i$ needs
filter taps $k \equiv iM \pmod L$, about $\text{taps}/L$ of them.

`resample_poly` reproduces SciPy's algorithm. The filter is a Kaiser-windowed
($\beta = 5$) sinc with $2\cdot10\max(L,M) + 1$ taps, cutoff $1/\max(L,M)$ of
Nyquist, gain $L$. The filter is padded so that output samples fall on its
centre, and its delay is removed so the output is aligned with the input. The
result agrees with `scipy.signal.resample_poly` to $10^{-12}$. The streaming
`PolyphaseResampler` produces the causal `upfirdn` output block by block
(delayed by the filter's group delay) with state carried across blocks.

## References

- M. Slaney, "Auditory Toolbox, version 2," Interval Research Corporation, Technical Report 1998-010 (1998).
- S. Davis, P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," *IEEE Trans. Acoust., Speech, Signal Process.* 28(4) (1980) 357–366.
- A. de Cheveigné, H. Kawahara, "YIN, a fundamental frequency estimator for speech and music," *J. Acoust. Soc. Am.* 111(4) (2002) 1917–1930.
- R. E. Crochiere, L. R. Rabiner, *Multirate Digital Signal Processing*, Prentice-Hall (1983).
- B. McFee et al., "librosa: Audio and music signal analysis in Python," *Proc. 14th Python in Science Conference* (2015) 18–25.
