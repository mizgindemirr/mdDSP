# Convolution and correlation

## 1. Definitions

Linear convolution of $a$ (length $N_a$) and $b$ (length $N_b$):

$$c_k = \sum_i a_i\, b_{k-i},\qquad k = 0,\dots,N_a+N_b-2.$$

It is the output of an FIR filter with impulse response $b$ driven by $a$, and
the product of polynomials with coefficients $a$ and $b$. Cross-correlation
measures similarity as a function of lag; in the convention of
`scipy.signal.correlate`,

$$r_k = \sum_n a_{n+k-(N_b-1)}\, b_n,$$

which is the convolution of $a$ with $b$ reversed (real data), with zero lag at
index $N_b-1$. Circular convolution of two length-$N$ sequences uses indices
modulo $N$: $c_k = \sum_i a_i\,b_{(k-i) \bmod N}$.

## 2. Two algorithms

**Direct summation** evaluates each $c_k$ as an inner product of at most
$\min(N_a, N_b)$ terms: $N_aN_b$ multiply–adds in total.

**FFT method.** The DFT turns circular convolution into multiplication
(convolution theorem): if $C = \mathrm{DFT}(a)\cdot\mathrm{DFT}(b)$ for length-$L$
sequences, then $\mathrm{IDFT}(C)$ is their circular convolution. Zero-padding
both inputs to $L \ge N_a+N_b-1$ makes the circular wrap-around fall on zeros,
so the circular result equals the linear one. mdDSP uses the real FFT
(`real-fft.md`) with $L$ the next power of two: three real FFTs of length $L$
and a product of $L/2+1$ complex values, $O(L\log L)$.

Circular convolution of arbitrary $N$ is computed as a linear convolution of
length $2N-1$ (by either method) folded onto $N$ samples:
$c_k = c^{\mathrm{lin}}_k + c^{\mathrm{lin}}_{k+N}$.

## 3. Accuracy

**Direct.** Each output is an inner product of $m \le \min(N_a, N_b)$ terms,
so (Higham 2002, eq. 3.5)

$$|\hat c_k - c_k| \le \gamma_m \,(|a| * |b|)_k,\qquad \gamma_m = \frac{mu}{1-mu}.$$

Small integer inputs give exact results as long as partial sums stay below
$2^{24}$ (float) or $2^{53}$ (double); the tests use this.

**FFT method.** Let $A, B$ be the half-spectra and $b_r$ the real-FFT error
bound at length $L$ (`real-fft.md` §4). The spectra carry errors of at most
$b_r\|A\|_2 \le b_r\sqrt{L}\,\|a\|_2$ (and likewise for $b$), and
$|A_k| \le \|a\|_1$. The perturbation of the product therefore satisfies

$$\|\delta C\|_2 \le \sqrt{L}\left[b_r\left(\|a\|_2\|b\|_1 + \|a\|_1\|b\|_2\right) + \sqrt2\gamma_2\|a\|_1\|b\|_2\right].$$

The inverse transform maps a half-spectrum perturbation to the signal with
factor at most $\sqrt{2/L}$ and adds its own error, at most
$b_r\sqrt2\,\|c\|_2 \le b_r\sqrt2\,\|a\|_1\|b\|_2$. Altogether:

$$\|\hat c - c\|_2 \le \sqrt2\left[b_r\left(\|a\|_2\|b\|_1 + \|a\|_1\|b\|_2\right) + \left(\sqrt2\gamma_2 + b_r\right)\|a\|_1\|b\|_2\right].$$

The FFT error is spread over all outputs in proportion to the input norms. An
output much smaller than the typical output size (for example a deep notch)
is computed with a large *relative* error by the FFT method, but accurately by
direct summation, whose error is proportional to $(|a|*|b|)_k$. This is the
accuracy argument for preferring direct summation when it is not much slower.

**Which bound applies.** `method="auto"` chooses by cost (§4), so for long
inputs it uses the FFT method and only the normwise bound holds: with one
$10^6$ spike in $10^{-6}$ noise (1000 samples each), 1998 of 1999 outputs
exceed the componentwise bound, by up to $10^{20}$ (the architecture review audit, M18).
Pass `method="direct"` where the componentwise bound is needed. The same
applies to `mddsp.filter.fir_filter`, whose `"auto"` method uses the FFT
from 640 taps on. That is a fixed threshold (`_FIR_FFT_MIN_TAPS`), the
measured crossover of the SIMD FIR kernel on the reference machine
(550–1250 taps). Before the performance validation, `fir_filter` used this section's cost
estimate instead, which prices the generic direct method and chose the FFT
from 127 taps, up to 4.3× slower (the performance validation).

**Non-finite input.** The FFT method mixes every input sample into every
output: one NaN or Inf makes the whole result NaN (4159 of 4159 outputs for an
Inf in a 4096-sample signal and a 64-tap kernel; the sign of an Inf is lost).
Direct summation makes exactly the affected outputs non-finite (64 there),
with the correct sign. Neither hides a non-finite input.

## 4. Choosing the method

`ConvolutionMethod::automatic` compares two cost estimates, in nanoseconds:
$c_d N_a N_b$ for direct summation and $c_f L\log_2 L + c_0$ for the FFT
method, with $c_d = 0.55$, $c_f = 2.3$ and $c_0 = 1500$. The constants are
estimates from timings on the reference machine. The benchmark
`mddsp_phase2_benchmark convolve` measures both methods on a grid of 58
length pairs ($16 \le N_a \le 65536$, $4 \le N_b \le N_a$). There the
automatic choice selected the faster method in every case. The crossover lies
near $N_b \approx 64$–$128$ for $N_a \ge 1024$. The constants are
machine-dependent but fixed in the library (`src/mathematics/convolution.cpp`),
so the choice does not depend on the machine; the calibrated cost models of
ADR-0016 cover the FFT executor and the graph's FIR method, not this
choice.

## 5. Limitations

- Real inputs only; complex convolution is not implemented.
- The FFT method of `convolve`/`correlate` allocates its buffers on every
  call. For streams, long FIR filters use `FftFirFilter` (overlap-save with a
  persistent plan, the streaming and arbitrary-length FFT work; also the graph's overlap-save FIR node), whose
  `process` is allocation-free; `FirFilter` uses direct summation.
- Power-of-two FFT lengths only: the padding to $L$ can nearly double the work
  in the worst case ($N_a+N_b-1$ just above a power of two).

## References

- A. V. Oppenheim, R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson (2010), §8.7 (linear convolution using the DFT).
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM (2002), §3.1.
