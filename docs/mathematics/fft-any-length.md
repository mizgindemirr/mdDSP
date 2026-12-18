# FFT of any length: mixed radix and Bluestein

## 1. Problem

The radix-2 FFT of the initial FFT implementation needs $N = 2^m$. Real data rarely comes in such
lengths: audio frames of 400 or 480 samples, records of 1000 or 44100
samples, prime-length test signals. Zero-padding to a power of two changes the
transform (it interpolates the spectrum on a finer grid) and is not an option
when the exact $N$-point DFT is required. Two classical algorithms cover all
lengths:

- **mixed-radix Cooley–Tukey** for $N$ whose prime factors are small, in
  $O(N\sum_i r_i)$ operations;
- **Bluestein's chirp-z algorithm** for any $N$, as a convolution of length
  $M \ge 2N-1$ computed with power-of-two FFTs, in $O(M\log M)$.

`FftPlan` chooses: powers of two use radix 2 (unchanged, bit-identical to
the initial FFT implementation), lengths whose prime factors are all at most 13 use mixed radix, and
everything else Bluestein.

## 2. Mixed-radix Cooley–Tukey

Write $N = r_0 r_1 \cdots r_{m-1}$. Decimation in time by the first radix
$r = r_0$, with $N = rL$, splits $x$ into $r$ subsequences $x^{(j)}_n = x_{nr+j}$
of length $L$ with DFTs $Y_j$:

$$X_{k+qL} = \sum_{j=0}^{r-1} w_N^{j(k+qL)} Y_j[k] = \sum_{j=0}^{r-1}\left(w_N^{jk}Y_j[k]\right) w_r^{jq},\qquad 0 \le k < L,\ 0 \le q < r,$$

because $w_N^{jqL} = w_r^{jq}$. Each output group is an $r$-point DFT of the
twiddled inputs $t_j = w_N^{jk}Y_j[k]$. Recursing on the $Y_j$ with the
remaining radices gives the algorithm.

**Iterative form.** Unrolling the recursion places input $x_n$, with mixed-radix
digits $n = j_0 + r_0(j_1 + r_1(j_2 + \cdots))$, at position
$j_0\frac{N}{r_0} + j_1\frac{N}{r_0r_1} + \cdots$ (the generalisation of bit
reversal). After this *digit-reversal* permutation, the stages run from the
innermost radix outwards. The stage with radix $r$ and sub-length $L$ (the
product of the radices already processed) treats each group of $Lr$
consecutive values as $r$ sub-transforms of length $L$ and combines them with
the formula above, in place. The twiddle $w_{Lr}^{jk}$ is $w_N^{jk\,N/(Lr)}$,
read from one table of the $N$ roots $w_N^m$. These roots are generated
exactly as in the initial FFT implementation (octant reduction, bit-identical to `unit_root`).

**Permutation in place.** Unlike bit reversal, digit reversal is generally
not an involution, so it cannot be done with pairwise swaps. The plan stores
one *leader* index per non-trivial cycle of the permutation. Executing in
place follows each cycle, moving each element once and keeping only the
leader's value aside. No scratch memory is needed. Because a cycle walk
over a table that is not a permutation would never end, the constructor
verifies that every position is filled exactly once (O(N), once per plan).

**Butterflies.** Radix 4 ($w_4 = \mp i$: additions and a swap only), 2, 3 and
5 have specialised butterflies that exploit $w_r^{j} = \overline{w_r^{r-j}}$.
For radix 5, for example,

$$y_{1,4} = t_0 + c_1(t_1+t_4) + c_2(t_2+t_3) \pm i\left[s_1(t_1-t_4) + s_2(t_2-t_3)\right],$$
$$y_{2,3} = t_0 + c_2(t_1+t_4) + c_1(t_2+t_3) \pm i\left[s_2(t_1-t_4) - s_1(t_2-t_3)\right],$$

with $w_5 = c_1 + is_1$, $w_5^2 = c_2 + is_2$ read from the same root table.
That takes 4 real multiplications per output pair instead of 16. Radices 7,
11 and 13 use a generic $O(r^2)$ butterfly. Factors are taken as 4s first,
then 2, 3, 5, 7, 11, 13.

**Cost.** $O(N\sum_i r_i)$ for the generic butterfly, $O(N\log N)$ with
small radices; measured times are in the streaming and transforms report. The plan holds a
root table of $N$ complex values plus per-stage contiguous copies of the
twiddles each stage reads (`stage_twiddles_` in
`include/mddsp/transforms/fft.hpp`).

## 3. Bluestein's algorithm

Using $nk = \frac12\left[n^2 + k^2 - (k-n)^2\right]$ and the chirp
$c_n = e^{-\pi i n^2/N}$:

$$X_k = \sum_n x_n w_N^{nk} = c_k \sum_n (x_n c_n)\,\overline{c_{k-n}}.$$

The sum is a linear convolution of $a_n = x_nc_n$ (length $N$) with the
filter $b_m = \overline{c_m}$, $|m| < N$ (note $c_{-m} = c_m$). It is
computed as a circular convolution of length $M = 2^{\lceil\log_2(2N-1)\rceil}$
by the radix-2 FFT. The plan precomputes the chirp and the filter's spectrum,
the latter in double precision and pre-scaled by $1/M$ (exact), so one
execution costs two FFTs of length $M$ and three pointwise products.
Inverse transforms use $\mathrm{IDFT}(x) = \overline{\mathrm{DFT}(\overline x)}$
(unscaled).

**Accurate chirp.** Evaluating $e^{-\pi i n^2/N}$ with a floating-point angle
loses accuracy quickly: $n^2/N$ reaches $N$, and its rounding error grows with
it. Instead, $c_n = w_{2N}^{\,n^2 \bmod 2N}$, with the exponent reduced exactly
in 64-bit integers and the root evaluated by the octant method.

**Workspace.** The convolution needs $M$ complex values of scratch. A const,
thread-safe plan cannot own mutable scratch, so the caller may pass a
workspace of `workspace_size()` values for allocation-free execution;
otherwise one is allocated per call (ADR-0010).

## 4. Accuracy

**Mixed radix**, first-order bound used by the tests. In a stage of radix
$r$, each output is a combination of the $r$ inputs, multiplied by twiddles
with error $\mu$, with coefficients of modulus at most 1, computed in at most
$r + 3$ rounding steps: two for the twiddle product, two for the product
with a power of $w_r$ (one for the real constant times a sum in radix 3, plus
the rotation), and $r - 1$ additions. (Radix 2, 4 and 5 need only $r + 2$;
before the 0.9 audit the bound used $r + 2$ for every radix.) Hence
$|\delta y_q| \le (\sqrt2\gamma_{r+3} + 2\mu)\sum_j|e_j|$. With
$\sum_j|e_j| \le \sqrt r\,\|e\|$ and $\|y\| = \sqrt r\,\|e\|$ for an $r$-point
DFT, the stage's relative error is at most
$\sqrt r(\sqrt2\gamma_{r+3} + 2\mu)$, and the stages add (to first order).
For radix 2 this gives about twice Higham's sharper constant; it is a
conservative bound, not a tight one.

**Bluestein.** With $B(M)$ the radix-2 bound and the FFT-convolution bound
of `convolution.md` §3 applied to $\|a\|_2 = \|x\|_2$,
$\|a\|_1 \le \sqrt N\|x\|_2$, $\|b\|_2 = \sqrt{2N-1}$, $\|b\|_1 = 2N-1$, and
$\|X\| = \sqrt N\|x\|$:

$$\frac{\|\hat X - X\|}{\|X\|} \lesssim \frac{B(M)\left[(2N-1) + \sqrt{N(2N-1)}\right] + (\sqrt2\gamma_2 + B(M) + \beta)\sqrt{N(2N-1)}}{\sqrt N} + 2(\sqrt2\gamma_2 + \mu),$$

where $\beta$ bounds the error of the precomputed filter spectrum. The bound
grows like $\sqrt N\,B(M)$. It is a worst case built from norm inequalities;
the measured errors (streaming and transforms report) are far smaller.

## 5. Limitations

- Prime factors above 13 send the whole transform to Bluestein, even when most
  of $N$ is smooth (e.g. $N = 2\cdot 1009$). A Rader or hybrid decomposition
  would be faster for such lengths; whether it is worth it is to be decided by
  measurement.
- Mixed radix uses breadth-first stages only (no recursive traversal option).
- The mixed-radix butterflies are still scalar code: the SIMD kernels of
  the CPU and CUDA acceleration work cover the radix-2 path only, and Bluestein uses them only through
  its inner power-of-two FFT. Mixed radix is about 2.6× slower per point
  than radix 2 (differentiable DSP report §5); SIMD for it is a future optimization work target.

## References

- J. W. Cooley, J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," *Math. Comp.* 19 (1965) 297–301.
- R. C. Singleton, "An algorithm for computing the mixed radix fast Fourier transform," *IEEE Trans. Audio Electroacoust.* 17(2) (1969) 93–103.
- L. I. Bluestein, "A linear filtering approach to the computation of discrete Fourier transform," *IEEE Trans. Audio Electroacoust.* 18(4) (1970) 451–455.
- L. R. Rabiner, R. W. Schafer, C. M. Rader, "The chirp z-transform algorithm," *IEEE Trans. Audio Electroacoust.* 17(2) (1969) 86–92.
- C. Temperton, "Self-sorting mixed-radix fast Fourier transforms," *J. Comput. Phys.* 52(1) (1983) 1–23.
