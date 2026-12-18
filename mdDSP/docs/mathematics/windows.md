# Window functions

## 1. Problem

A DFT of $N$ samples treats them as one period of a periodic signal. Unless
the signal completes an integer number of cycles in the frame, the periodic
extension has a jump at the frame boundary, and the energy of a single
sinusoid spreads over all bins ("leakage"). Multiplying the frame by a window
$w_n$ that falls smoothly to zero at both ends removes the jump. In the
frequency domain the windowed spectrum is the convolution of the signal
spectrum with the window's transform $W$, so the shape of $W$ (main-lobe width,
side-lobe level, side-lobe decay) decides resolution and leakage.

## 2. Generalised cosine windows

$$w_n = \sum_{k=0}^{K} (-1)^k a_k \cos\frac{2\pi k n}{L}, \qquad n = 0,\dots,N-1.$$

Hann ($a = (\tfrac12, \tfrac12)$), Hamming ($0.54, 0.46$) and Blackman
($0.42, 0.5, 0.08$) are of this form. Each cosine term has a DFT with only two
non-zero bins, so a cosine window's DFT has only $2K+1$ non-zero bins when
$L = N$. That is why the choice of $L$ matters:

- **symmetric** ($L = N-1$): $w_n = w_{N-1-n}$, the window is an even function
  around its centre; used for FIR filter design (linear phase);
- **periodic** ($L = N$): the first $N$ samples of a symmetric window of
  length $N+1$; its DFT is exactly the $2K+1$ bins above (Harris 1978 calls
  these "DFT-even"); used for spectral analysis and the STFT.

**Implementation.** $\cos(2\pi kn/L)$ is taken as the real part of the
exactly reduced root of unity $\omega_L^{(kn \bmod L)}$
(`dft-and-fft.md` §6). The cosine values for $n$ and $L-n$ are then identical
bit for bit, so symmetric windows are exactly symmetric, and the Hann window
has exact zeros at its ends and an exact 1 at the centre of odd lengths.

**Equivalent noise bandwidth.** $\mathrm{ENBW} = N\sum w^2/(\sum w)^2$ bins
measures how much noise power a window collects relative to a rectangular
window. For a periodic cosine window, $\sum_n \cos(2\pi kn/N) = 0$ and
$\sum_n \cos^2(2\pi kn/N) = N/2$ for $0 < k < N/2$, so

$$\mathrm{ENBW} = \frac{a_0^2 + \tfrac12\sum_{k\ge1} a_k^2}{a_0^2}:$$

1.5 bins for Hann, 1.3628 for Hamming, 1.7268 for Blackman. These exact values
are test cases.

## 3. Kaiser window

$$w_n = \frac{I_0\!\left(\beta\sqrt{1 - r_n^2}\right)}{I_0(\beta)},\qquad r_n = \frac{2n}{L} - 1,$$

approximates the discrete prolate spheroidal sequence, the window that
concentrates the most energy in a given main-lobe width (Kaiser & Schafer
1980). $\beta$ trades main-lobe width for side-lobe level. $1 - r^2$ is
evaluated as $(1-r)(1+r)$, which stays accurate near the edges where
$r \to \pm1$.

$I_0$ is evaluated by its power series

$$I_0(x) = \sum_{k\ge0} \left(\frac{(x/2)^k}{k!}\right)^2,$$

term by term with $t_k = t_{k-1}\,(x/2)^2/k^2$, stopping when a term drops
below $u/16$ of the sum. All terms are positive, so there is no cancellation
and the relative error is a few units of rounding (checked against 30-digit
values). The series overflows double precision near $|x| = 713$; $\beta$ is
restricted to $[0, 700]$, far above practical values (about 2–15).

## 4. Limitations

Windows are computed in double precision and rounded once to float32 when a
float32 window is requested. Tukey, flat-top, Dolph–Chebyshev and DPSS windows
are not implemented.

## References

- F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier transform," *Proc. IEEE* 66(1) (1978) 51–83.
- J. F. Kaiser, R. W. Schafer, "On the use of the I0-sinh window for spectrum analysis," *IEEE Trans. Acoust., Speech, Signal Process.* 28(1) (1980) 105–107.
- A. H. Nuttall, "Some windows with very good sidelobe behavior," *IEEE Trans. Acoust., Speech, Signal Process.* 29(1) (1981) 84–91.
