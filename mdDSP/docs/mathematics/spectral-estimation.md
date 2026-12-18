# Spectral estimation

## 1. Problem

For a stationary random signal the quantity of interest is its power spectral
density (PSD): how the signal's power is distributed over frequency. It is a
property of the process, not of one finite record. Any estimate from $L$
samples has bias (from the finite window) and variance (from the randomness of
the record); the methods below trade one against the other.

## 2. Periodogram and its scaling

For a windowed record of $N$ samples with DFT $X_k = \sum_n w_n x_n e^{-2\pi i kn/N}$,
two normalisations are in use:

- **density** (units²/Hz): $P_k = |X_k|^2 / (f_s \sum w_n^2)$. With a
  rectangular window, Parseval gives $\sum_k P_k\,\frac{f_s}{N} = \frac1N\sum x_n^2$:
  the area under the PSD is the mean power. This identity is a test case.
- **spectrum** (units²): $P_k = |X_k|^2 / (\sum w_n)^2$. A sinusoid of amplitude
  $A$ centred on bin $k_0$ has $|X_{k_0}| = \frac A2\sum w_n$, so it reads
  $A^2/4$, i.e. $A^2/2$ after one-sided doubling, which is its mean power. With
  a periodic Hann window the neighbouring bins read $A^2/8$ and all others
  zero, because the window's DFT has only three non-zero bins
  (`windows.md` §2). Another test case.

For real signals only bins $0..N/2$ are returned; bins $1..N/2-1$ are doubled
to include the negative frequencies, DC and Nyquist are not.

The periodogram's variance does not decrease with $N$: for Gaussian noise each
bin is approximately $P\chi^2_2/2$-distributed (standard deviation equal to the
mean) however long the record is. Longer records only add more, equally noisy,
bins.

## 3. Welch's method

Welch (1967) cuts the record into segments of $N$ samples overlapping by $V$
(step $N - V$), detrends and windows each, and averages the $K$ periodograms.
For independent segments the variance falls by $1/K$. Overlapping segments are
correlated, but with a Hann window and 50 % overlap they remain nearly
independent while giving almost twice as many segments. The price is
frequency resolution: bins are $f_s/N$ apart instead of $f_s/L$.

Segmentation follows `scipy.signal.welch` without padding:
$K = 1 + \lfloor (L - N)/(N - V) \rfloor$ segments starting at multiples of
$N - V$. Detrending `constant` subtracts each segment's mean before windowing,
removing the DC leakage into the lowest bins.

## 4. Cross-spectral density and coherence

For two signals the cross-spectral density averages
$\overline{X_k} Y_k$ over segments, with the same scaling. Its phase is the
phase lag of $y$ relative to $x$. The magnitude-squared coherence

$$C_{xy}(f) = \frac{|P_{xy}(f)|^2}{P_{xx}(f) P_{yy}(f)} \in [0, 1]$$

(defined where $P_{xx}P_{yy} > 0$) measures, per frequency, how much of $y$
is explained by a linear time-invariant transformation of $x$: it is 1 for
$y = h * x$ and 0 for independent signals (in expectation). With $K$
segments the estimate of a true coherence of zero is biased upwards, roughly
by $1/K$, so values comparable to $1/K$ are not significant.

A bin where $x$ or $y$ has no power is $0/0$ and is returned as NaN, as
SciPy does; non-finite input propagates as NaN. (Before the numerical accuracy review both cases
returned 0.)

**Implementation.** One routine computes the averaged, scaled, one-sided
$\overline{X}Y$. The auto-spectrum calls it with $y = x$, skipping the second
FFT; in that case the imaginary parts are exactly zero and `welch` equals the
real part of `cross_spectral_density(x, x)` bit for bit. Both properties are
tested.

## 5. Accuracy

The rounding errors of these estimators are those of the real FFT plus a few
operations per bin, far below their statistical uncertainty. Measured against
SciPy on $2^{16}$ samples, the results agree to $6$–$8\cdot10^{-16}$ relative
for the PSD and CSD and to $0.8$–$1.6\cdot10^{-15}$ for coherence
(`nperseg` 256 and 1024).

## 6. Limitations

- Any segment length is accepted: since the streaming and arbitrary-length FFT work the real FFT handles every
  length (mixed radix or Bluestein; odd lengths and Bluestein sizes use a
  workspace allocated once per call). Power-of-two lengths are the fastest.
- Mean averaging only (SciPy's median averaging with its bias correction is not
  implemented); detrending: none or constant (not linear).
- Real input only (no two-sided spectra of complex signals).

## References

- P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms," *IEEE Trans. Audio Electroacoust.* 15(2) (1967) 70–73.
- J. S. Bendat, A. G. Piersol, *Random Data: Analysis and Measurement Procedures*, 4th ed., Wiley (2010).
- G. Heinzel, A. Rüdiger, R. Schilling, "Spectrum and spectral density estimation by the discrete Fourier transform (DFT), including a comprehensive list of window functions and some new flat-top windows," Max-Planck-Institut für Gravitationsphysik report (2002).
