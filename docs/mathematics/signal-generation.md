# Test-signal generation

## 1. Periodic waveforms without phase drift

The obvious $x_n = \sin(2\pi f n/f_s)$ rounds an argument that grows with
$n$: at $n = 10^7$ the angle is about $6\cdot10^6$ radians, and its rounding
error, about $u$ times the angle ($\approx 7\cdot10^{-10}$ rad), shows up
directly in the sample. mdDSP evaluates the phase in **cycles** and reduces
it before the trigonometric call:

$$\varphi_n = \operatorname{frac}\!\left(n\,\frac{f}{f_s} + \frac{\phi_0}{2\pi}\right) \in [0, 1),\qquad x_n = A\sin(2\pi\varphi_n).$$

The argument of $\sin$ is then at most $2\pi$, and the remaining error is
that of the product $n\cdot f/f_s$ (relative $u$, i.e. at most
$u\,n f/f_s$ cycles). When $f/f_s$ is a dyadic fraction (e.g. 1/8) the phase
is exact at every $n$; the tests use this to check that sample $10^7$ is
correct to $4u$.

Square, sawtooth and triangle waves are piecewise functions of the same
$\varphi_n$, with SciPy's conventions: square is $+A$ for
$\varphi < \text{duty}$; sawtooth rises from $-1$ to $1$ over a fraction
`width` of the period and falls back over the rest (`width` 0.5 is the
triangle). At a discontinuity, which side a sample falls on depends on the
last bit of $\varphi_n$; implementations may legitimately differ there.

**Chirps** integrate the instantaneous frequency in closed form (cycles):
linear $f_0t + \frac{f_1-f_0}{2t_1}t^2$, quadratic (vertex at 0)
$f_0t + \frac{f_1-f_0}{3t_1^2}t^3$, logarithmic
$f_0\beta\left((f_1/f_0)^{t/t_1} - 1\right)$ with $\beta = t_1/\ln(f_1/f_0)$.
The integer part is removed before the cosine.

## 2. Noise

**White Gaussian noise.** Uniform 64-bit integers come from xoshiro256++
(Blackman & Vigna 2021), seeded through splitmix64. They are mapped to
$(0, 1]$ with 53 random bits (never 0, so the logarithm below is finite) and
turned into pairs of independent standard normals by the Box–Muller transform
$r = \sqrt{-2\ln u_1}$, $(r\cos 2\pi u_2, r\sin 2\pi u_2)$. The sequence
depends only on the seed: it is reproducible across runs and threads on one
platform, but may differ in the last bits across C libraries (`log`, `cos`).
`std::normal_distribution` is not used because its algorithm is
implementation-defined.

**Pink noise** ($1/f$ power spectral density) is synthesised in the frequency
domain: independent complex Gaussian bins $Z_k/\sqrt{k}$ for
$k = 1..\lfloor N/2\rfloor$ (DC zero, Nyquist bin real), an inverse real FFT,
and scaling to the requested sample standard deviation. The expected PSD is
then exactly proportional to $1/f$ on the DFT grid. Filter-based pink-noise
approximations are only accurate to a fraction of a dB over a limited band.
The price is that the whole signal is generated at once. The test fits the
log–log slope of a Welch estimate: $-1 \pm 0.03$.

## References

- D. Blackman, S. Vigna, "Scrambled linear pseudorandom number generators," *ACM Trans. Math. Softw.* 47(4) (2021) 36:1–36:32.
- G. E. P. Box, M. E. Muller, "A note on the generation of random normal deviates," *Ann. Math. Statist.* 29(2) (1958) 610–611.
