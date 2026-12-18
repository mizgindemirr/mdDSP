# Real-input FFT

## 1. Problem

Most signals are real. Their spectrum is conjugate symmetric,
$X_{N-k} = \overline{X_k}$ (see `dft-and-fft.md` §3), so half of a complex FFT's
output is redundant and half of its input (the zero imaginary parts) carries
no information. The real FFT computes the $N/2+1$ independent bins
$X_0,\dots,X_{N/2}$ with about half the work. The derivation below is for $N$
a power of two; other lengths use the mixed-radix and Bluestein paths of the
complex FFT (any $N \ge 1$ is accepted).

## 2. Packing two half-length transforms

Let $M = N/2$ and split $x$ into its even and odd samples, $e_m = x_{2m}$ and
$o_m = x_{2m+1}$. From the radix-2 decomposition,

$$X_k = E_k + w^k O_k,\qquad w = e^{-2\pi i/N},$$

where $E$ and $O$ are length-$M$ DFTs of real sequences. Both are obtained
from one complex transform: form $z_m = e_m + i\,o_m$ and $Z = \mathrm{FFT}_M(z)$.
By linearity $Z_k = E_k + i O_k$, and since $E$ and $O$ are spectra of real
sequences, $\overline{Z_{M-k}} = \overline{E_{M-k}} - i\,\overline{O_{M-k}}
= E_k - i O_k$. Adding and subtracting:

$$E_k = \tfrac12\left(Z_k + \overline{Z_{M-k}}\right),\qquad
O_k = -\tfrac{i}{2}\left(Z_k - \overline{Z_{M-k}}\right),$$

and therefore, with $Z_M \equiv Z_0$,

$$X_k = \tfrac12\left[\left(Z_k + \overline{Z_{M-k}}\right) - i\,w^k\left(Z_k - \overline{Z_{M-k}}\right)\right],\qquad k = 0,\dots,M.$$

For $k = 0$ this gives $X_0 = \mathrm{Re}\,Z_0 + \mathrm{Im}\,Z_0$ and
$X_M = \mathrm{Re}\,Z_0 - \mathrm{Im}\,Z_0$, both real. The packing $z_m$ is
exactly the memory layout of $x$ read as complex numbers, so no data movement
is needed beyond the copy into the output buffer.

**In place.** Bins $k$ and $M-k$ need the same two values $Z_k$, $Z_{M-k}$, so
the separation runs over pairs $(k, M-k)$ for $k = 1..M/2$ and overwrites both
in place. Only twiddles $w^0..w^{N/4}$ are stored: the partner's twiddle is
$w^{M-k} = -\overline{w^k}$. Because the output buffer of $N/2+1$ complex values
holds $N+2$ reals, a caller may place the input in the first $N$ reals of the
output and transform in place; the STFT uses this to need no frame buffer.
It is allocation-free when `workspace_size()` is 0 (even $N$ whose half
length needs no Bluestein workspace) or a workspace is passed. Odd $N$ and
even $N$ with a Bluestein half length need a workspace, and the overload
without one allocates it on every call (ADR-0010).

## 3. Inverse

Given $X_0..X_M$, the same relations solved for $Z$ give

$$2 Z_k = \left(X_k + \overline{X_{M-k}}\right) + i\,\overline{w^k}\left(X_k - \overline{X_{M-k}}\right),$$

and $\mathrm{IFFT}_M(2Z) = 2M z = N z$, i.e. the unscaled inverse of length $N$;
the requested normalisation is applied afterwards. The imaginary parts of
$X_0$ and $X_M$ must vanish for a real signal and are ignored, as in
`numpy.fft.irfft`.

## 4. Cost and accuracy

The half-length FFT costs $\frac52 N\log_2(N/2)$ operations; the separation
adds about $5N$, so the total is roughly half a complex FFT of length $N$.
Measured on the reference machine the real FFT takes 0.45–0.64 of the
complex FFT's time (`docs/performance/dsp-fundamentals.md`).

Error: write the separation as $X = PZ$. From the formula,
$|X_k| \le |Z_k| + |Z_{M-k}|$, hence $\|P E\|_2 \le 2\|E\|_2$ for any
perturbation $E$, and by Parseval
$\|Z\|_2^2 = M\|x\|_2^2 \le \|X_{0..M}\|_2^2$. The half-length FFT's error,
bounded by $B(M)\|Z\|$ (Higham 2002, Thm. 24.2), therefore contributes at most
$2B(M)$ relative to $\|X_{0..M}\|$. The separation itself performs two complex
additions, one multiplication by a twiddle with error $\mu$, one addition and
a scaling per bin: at most $(8u + \mu)(|Z_k| + |Z_{M-k}|)$, contributing
$2(8u+\mu)$. The tests use

$$\frac{\|\hat X - X\|}{\|X\|} \le 2B(N/2) + 2(8u + \mu).$$

## References

- J. W. Cooley, P. A. W. Lewis, P. D. Welch, "The fast Fourier transform algorithm: programming considerations in the calculation of sine, cosine and Laplace transforms," *J. Sound Vib.* 12(3) (1970) 315–337.
- H. V. Sorensen, D. L. Jones, M. T. Heideman, C. S. Burrus, "Real-valued fast Fourier transform algorithms," *IEEE Trans. Acoust., Speech, Signal Process.* 35(6) (1987) 849–863.
