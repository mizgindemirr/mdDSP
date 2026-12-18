# Digital filters: application, design, analysis

## 1. Problem

A linear time-invariant digital filter maps an input $x$ to

$$y_n = \sum_{k=0}^{M} b_k x_{n-k} - \sum_{k=1}^{P} a_k y_{n-k},\qquad
H(z) = \frac{\sum_k b_k z^{-k}}{1 + \sum_k a_k z^{-k}}.$$

With $P = 0$ it is a finite impulse response (FIR) filter; otherwise its
impulse response is infinite (IIR). mdDSP separates *design* (turning a
specification into coefficients, in double precision) from *application*
(running the recursion on data, in float32 or float64), as the design requirements
requires.

## 2. Application

**FIR, direct form.** $y_n = \sum_k h_k x_{n-k}$. The filter keeps the last
$K - 1$ inputs in front of each chunk of new inputs, so every window is
contiguous and no index wraps inside the inner loop. Since the CPU and CUDA acceleration work the
products are summed in a fixed 8-lane order, the same for the scalar and the
AVX2 kernel. Its error bound is $\gamma_{\lceil K/8\rceil+3}\sum_k|h_k x_{n-k}|$
instead of $\gamma_K\sum_k|h_k x_{n-k}|$ for sequential summation
([details](simd-and-parallel-execution.md#4-canonical-fir-dot-product)).

**Second-order sections, transposed direct form II.** Each section computes

$$y = b_0x + s_1,\qquad s_1 \leftarrow b_1x - a_1y + s_2,\qquad s_2 \leftarrow b_2x - a_2y.$$

The transposed form needs two state variables per section. In floating point,
the states hold partial sums of comparable magnitude to the signal, which
avoids the large internal values of direct form II near poles close to the
unit circle. It is also the structure of `scipy.signal.sosfilt`.

**General $b/a$.** `IirFilter` runs the same transposed recursion for arbitrary
order, matching `scipy.signal.lfilter`.

**Streaming contract.** State is carried across `process` calls, and each
output sample is computed by the same sequence of operations whatever the block
boundaries are. Filtering in blocks of any sizes (including empty blocks)
therefore gives output *bit-identical* to filtering in one call. This is
asserted for all three structures with random block partitions. In-place
processing is allowed. `process` performs no allocation.

## 3. Why second-order sections

Expanding a high-order filter into polynomials $b(z)$, $a(z)$ is
ill-conditioned: the roots of a polynomial are extremely sensitive to its
coefficients when they cluster, and the poles of sharp low-pass filters cluster
near $z = 1$. Measured for elliptic low-pass filters (0.5 dB, 80 dB): rounding
the $b/a$ coefficients of an order-8 design (cutoff 0.05 of Nyquist) to float32
moves the poles by up to 0.19 and one pole to radius 1.143, so the filter
becomes unstable. Rounding its sections to float32 moves the poles by
$2.3\cdot10^{-7}$ for that design. That figure is not general: a section with
poles $r e^{\pm i\theta}$ moves them by about $u_{32}/(2\sin\theta)$, so
narrow bands suffer most (cutoff $10^{-4}$: a shift comparable to $1-r$,
and a DC gain of 0.68 from the rounding alone, measured in the numerical accuracy review). The
Python API therefore runs recursive filters in float64 also for float32
signals. At order 12 even double precision is not enough: the poles
recovered from the double-precision $a(z)$ are off by $3\cdot10^{-2}$. (Pole
positions from `numpy.roots` of the rounded polynomials, against the designed
poles.) A cascade of sections keeps every pole pair in its own quadratic,
whose roots are well conditioned. Designs are therefore
returned as zeros/poles/gain or sections, never as $b/a$ (the Python API does
not offer `output="ba"`).

## 4. IIR design

The classical route (Parks & Burrus 1987; Oppenheim & Schafer 2010, ch. 7):

1. an **analog low-pass prototype** with passband edge 1 rad/s;
2. an **analog frequency transformation** to the requested response type at
   pre-warped edge frequencies;
3. the **bilinear transformation** to the $z$ domain;
4. **pairing** into second-order sections.

Poles and zeros are kept explicit until the last step.

### 4.1 Prototypes

*Butterworth*: $|H(j\Omega)|^2 = 1/(1+\Omega^{2N})$, maximally flat at
$\Omega = 0$. The poles are the left-half-plane solutions of
$1 + (s/j)^{2N} = 0$: $p_m = -e^{j\pi m/(2N)}$, $m = -N+1, -N+3, \dots, N-1$,
equally spaced on the unit circle.

*Chebyshev type I*: $|H|^2 = 1/(1+\varepsilon^2T_N^2(\Omega))$ with the
Chebyshev polynomial $T_N$, which oscillates between $\pm1$ on $[-1, 1]$.
This gives an equiripple passband between 1 and $1/\sqrt{1+\varepsilon^2}$,
$\varepsilon^2 = 10^{r_p/10}-1$. With $\mu = \operatorname{asinh}(1/\varepsilon)/N$
the poles are $p_m = -\sinh(\mu + j\pi m/(2N))$, which lie on an ellipse. For
even $N$ the DC gain is at the bottom of the ripple, $1/\sqrt{1+\varepsilon^2}$.

*Chebyshev type II* (inverse Chebyshev): equiripple stopband at least $r_s$ dB
down, monotone passband. Its poles are the reciprocals of type-I-like poles,
and its zeros lie on the imaginary axis at $\pm j/\sin(\pi m/(2N))$. The edge
frequency is the stopband edge.

*Elliptic (Cauer)*: equiripple in both bands; for given $N$, $r_p$, $r_s$ the
transition band is the narrowest possible. With $\varepsilon_p$, $\varepsilon_s$
from the ripples, the discrimination $k_1 = \varepsilon_p/\varepsilon_s$ and
the selectivity $k$ (passband edge 1, stopband edge $1/k$) are tied by the
degree equation $N\,K'(k)/K(k) = K'(k_1)/K(k_1)$ (written the other way round
before the 0.9 audit; the code always solved the correct one, verified
against an 80-digit mpmath design). Following Orfanidis (2006),
$k$ is obtained from the exact product

$$k' = (k_1')^N\prod_{i=1}^{\lfloor N/2\rfloor}\operatorname{sn}^4(u_iK', k_1'),\qquad u_i = \frac{2i-1}{N},$$

and the zeros and poles are $j/(k\,\operatorname{cd}(u_iK, k))$ and
$j\operatorname{cd}((u_i - jv_0)K, k)$, with $v_0$ from
$\operatorname{sn}(jv_0NK_1, k_1) = j/\varepsilon_p$. The Jacobi functions are
evaluated by descending Landen transformations
$k_{n+1} = (k_n/(1+k_n'))^2$ down to a negligible modulus, where
$\operatorname{sn} \approx \sin$, and ascending recurrences back.

**A numerical pitfall, found by measurement.** The first implementation
recomputed $k' = \sqrt{1-k^2}$ from a rounded $k$ at each Landen step. For sharp
filters $k \to 1$ (or $k_1 \to 0$, whose complement tends to 1), and this
cancels catastrophically. Compared with a 50-digit mpmath design, an order-12
filter with $r_p = 0.01$ dB, $r_s = 120$ dB had gain errors of $10^{-2}$ and an
order-7, 80 dB filter pole errors of $10^{-8}$, while the band-edge tests
passed. The implementation now carries $k'$ alongside $k$ through every step,
using the cancellation-free recurrence
$k'_{n+1} = 2\sqrt{k'_n}/(1+k'_n)$, and takes $k'$ directly from the degree
equation. Roots and gains now agree with the exact design to
$\le 1.5\cdot10^{-14}$, including transition bands with $k' = 6\cdot10^{-6}$
(`tests/numerical/test_filter_design_accuracy.py`).

### 4.2 Frequency transformations and the bilinear transform

Low-pass to low-pass, high-pass ($s \to \Omega_c/s$), band-pass
($s \to (s^2+\Omega_0^2)/(Bs)$) and band-stop transformations map each prototype
root to one or two roots. Roots at infinity become zeros at the origin
(high-pass, band-pass) or at $\pm j\Omega_0$ (band-stop).

The bilinear transformation $s = 2f_s\frac{z-1}{z+1}$ maps the left half-plane
onto the unit disc, so stability is preserved, and the $j\Omega$ axis onto the
unit circle. On the circle $\Omega = 2f_s\tan(\pi f/f_s)$: the frequency axis
is compressed nonlinearly. Specifying the analog edges at the *pre-warped*
values $2f_s\tan(\pi f_e/f_s)$ places the digital edges exactly at $f_e$, which
the tests verify (Butterworth gain $1/\sqrt2$ at the edges to $10^{-9}$).
Zeros at infinity map to $z = -1$. The gain is adjusted by
$\prod(2f_s - z_i)/\prod(2f_s - p_i)$.

### 4.3 Pairing into sections

Poles closest to the unit circle have the largest resonant gain, so they are
paired with the zeros nearest to them, which partly cancel that gain. The
algorithm takes the remaining pole closest to the circle (with its conjugate,
or with the nearest other real pole), pairs it with the nearest zero pair (or
the two nearest real zeros), and places these sections last in the cascade,
after the better-damped ones (Jackson 1996). Missing roots are padded at the
origin; the gain goes into the first section. mdDSP's pairing differs in
detail from SciPy's, so the section coefficients differ; the overall responses
agree to $10^{-11}$.

## 5. FIR design by the window method

The ideal low-pass response with cutoff $f_c$ (normalised to Nyquist = 1) has
impulse response $h_n = f_c\operatorname{sinc}(f_c m)$, $m = n - (N-1)/2$,
which is infinite. A band $[l, r]$ is the difference of two low-passes,
$r\operatorname{sinc}(rm) - l\operatorname{sinc}(lm)$. Truncating to $N$ taps
causes Gibbs ripples; multiplying by a window trades ripple for transition
width. The taps are symmetric about $(N-1)/2$, so the filter has exactly linear
phase; the tests check that symmetry bit for bit. Finally the filter is
scaled to unit gain at DC, at Nyquist, or at the centre of the first passband,
as `scipy.signal.firwin` does. An even-length symmetric filter (type II)
necessarily has a zero at Nyquist, so high-pass and band-stop designs need an
odd number of taps.

## 6. Analysis

*Frequency response*: $H(e^{j\omega})$ by Horner's rule in $z^{-1}$ for $b/a$,
as a product over sections, or directly from zeros and poles.

*Stability without root finding*: a section is stable if and only if
$(a_1, a_2)$ lies inside the stability triangle $|a_2| < 1$,
$|a_1| < 1 + a_2$. For a general denominator, the Schur–Cohn step-down
recursion computes reflection coefficients
$k_p = c_p$, $c^{(p-1)}_i = (c_i - k_p c_{p-i})/(1 - k_p^2)$; all roots are
inside the unit circle if and only if every $|k_p| < 1$.

*Roots*: polynomial roots (for $b/a$ pole–zero analysis) are found by the
Aberth–Ehrlich iteration, which updates all roots simultaneously with
$z_i \leftarrow z_i - \frac{p/p'}{1 - (p/p')\sum_{j\ne i}1/(z_i - z_j)}$ and
converges cubically for simple roots. Section roots use the closed form
$q = -\frac12(b + \operatorname{sign}(b)\sqrt{b^2-4ac})$, roots $q/a$ and $c/q$,
which avoids cancellation.

## 7. Limitations

- Streaming FIR filtering (`FirFilter`) is direct-form, $O(K)$ per sample.
  Offline `fir_filter` chooses direct form or FFT convolution by cost
  (the numerical accuracy review), and C++ `FftFirFilter` and `mddsp.graph` provide streaming
  overlap-save. (This line said "not yet implemented" until the architecture review
  audit, M21.)
- No zero-phase (forward–backward) filtering, no initial-condition helpers
  (`lfilter_zi`), no group-delay computation, no Bessel filters.
- Filter design uses fixed orders; order-estimation functions (`buttord`,
  `ellipord`) are not implemented.
- Polynomial root finding is not robust for multiple roots of high
  multiplicity (convergence becomes linear and accuracy drops to
  $u^{1/m}$); section-based analysis does not have this problem.

## References

- T. W. Parks, C. S. Burrus, *Digital Filter Design*, Wiley (1987).
- A. V. Oppenheim, R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson (2010), ch. 6–7.
- S. J. Orfanidis, "Lecture notes on elliptic filter design," Rutgers University (2006).
- L. B. Jackson, *Digital Filters and Signal Processing*, 3rd ed., Kluwer (1996).
- O. Aberth, "Iteration methods for finding all zeros of a polynomial simultaneously," *Math. Comp.* 27 (1973) 339–344.
- L. W. Ehrlich, "A modified Newton method for polynomials," *Commun. ACM* 10(2) (1967) 107–108.
- E. I. Jury, *Theory and Application of the z-Transform Method*, Wiley (1964).
