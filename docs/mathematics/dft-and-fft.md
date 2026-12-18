# Discrete Fourier transform and the radix-2 FFT

This document derives the DFT and radix-2 FFT and describes their implementation, cost and accuracy. Notation: $N$ is the transform length, $i^2 = -1$,
$\omega_N = e^{-2\pi i/N}$, and $u$ is the unit roundoff of the working
precision ($u = 2^{-24}$ for float32, $2^{-53}$ for float64).

## 1. The problem

A sequence of $N$ samples $x_0, \dots, x_{N-1}$ is to be written as a
combination of the $N$ sampled complex exponentials whose frequencies are
integer multiples of $1/N$ cycles per sample:

$$x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k \, e^{+2\pi i nk/N}.$$

The coefficient $X_k$ measures how much of frequency $k/N$ the signal contains.
These $N$ exponentials are the natural basis for finite sequences because they
are the eigenvectors of every circular shift, and therefore of every linear
time-invariant operation on periodic sequences (filtering, convolution).

## 2. Definition and inversion

The DFT is

$$X_k = \sum_{n=0}^{N-1} x_n \, \omega_N^{nk}, \qquad k = 0, \dots, N-1.$$

To see that the formula of §1 inverts it, substitute and exchange the sums:

$$\frac{1}{N}\sum_{k} X_k \omega_N^{-mk}
 = \frac{1}{N}\sum_{n} x_n \sum_{k} \omega_N^{(n-m)k}.$$

The inner sum is a geometric series with ratio $r = \omega_N^{n-m}$. If
$n = m$, every term is 1 and the sum is $N$. Otherwise $r \ne 1$ but
$r^N = e^{-2\pi i (n-m)} = 1$, so the sum $(1 - r^N)/(1 - r)$ is zero. Only the
$n = m$ term survives, giving $x_m$. In matrix form, with
$F_{kn} = \omega_N^{nk}$, this says $F^{*}F = N I$: the columns of $F$ are
orthogonal with squared norm $N$, and $F^{-1} = F^{*}/N$.

The inverse transform therefore has the same structure as the forward one with
$\omega_N$ replaced by its conjugate. mdDSP implements both directions with
one kernel and conjugated twiddle factors.

**Normalisation.** Where the factor $1/N$ is placed is a convention. mdDSP
follows NumPy's `norm` argument (ADR-0004): `backward` puts $1/N$ on the
inverse, `forward` on the forward transform, and `ortho` puts $1/\sqrt{N}$ on
both, which makes $F/\sqrt{N}$ unitary.

## 3. Properties used for verification

Each property below is an exact identity, which makes it a test whose expected
result does not depend on another implementation.

- **Impulse.** $x = \delta_0$ gives $X_k = \omega_N^0 = 1$ for all $k$; a delayed
  impulse $\delta_m$ gives $X_k = \omega_N^{mk}$ (the shift theorem: delay
  becomes linear phase).
- **Frequency localisation.** $x_n = e^{2\pi i jn/N}$ gives
  $X_k = \sum_n \omega_N^{(k-j)n} = N\,\delta_{kj}$ by the geometric-series
  argument of §2: a pure tone occupies a single bin.
- **Parseval.** From $F^{*}F = NI$,
  $\|X\|^2 = x^{*}F^{*}Fx = N\|x\|^2$; with `ortho` scaling the norms are equal.
- **Conjugate symmetry.** For real $x$,
  $X_{N-k} = \sum_n x_n \omega_N^{n(N-k)} = \sum_n x_n \overline{\omega_N^{nk}}
  = \overline{X_k}$.
- **Round trip.** $F^{-1}F x = x$.

## 4. Direct summation

Evaluating the definition costs $N$ complex multiply–adds per output, $N^2$ in
total, i.e. $8N^2$ real floating-point operations. mdDSP keeps this algorithm
as a reference (`mddsp::dft`) for any $N$.

**Exponent reduction.** Computing $\omega_N^{nk}$ as
$\exp(-2\pi i\,nk/N)$ rounds an angle that grows to almost $2\pi N$; the
absolute rounding error of that angle grows with $nk$. Because
$\omega_N^{nk} = \omega_N^{nk \bmod N}$, the implementation tabulates the $N$
roots $\omega_N^j$ once and looks up index $(nk) \bmod N$, maintained
incrementally (add $k$, subtract $N$ on overflow) so no product $nk$ is formed.

**Accuracy.** Each output is an inner product of length $N$. With recursive
summation, the standard bound (Higham 2002, §3.1 and Lemma 3.5 for complex
products) is

$$|\hat X_k - X_k| \le \sqrt{2}\,(\gamma_{N+1} + \mu)\,\|x\|_1, \qquad
\gamma_m = \frac{mu}{1-mu},$$

where $\mu$ bounds the error of the tabulated roots. Converting to norms
($\|x\|_1 \le \sqrt{N}\|x\|_2$, $\|X\|_2 = \sqrt{N}\|x\|_2$) gives a relative
error bound of $\sqrt{2N}(\gamma_{N+1}+\mu)$, which grows like $N^{3/2}u$. This
is a worst-case bound; rounding errors of random sign accumulate like a random
walk, so typical errors grow closer to $\sqrt{N}u$. The measurements in
`docs/performance/fft-foundations.md` show where the implementation falls.

## 5. The Cooley–Tukey radix-2 algorithm

Let $N = 2M$. Split the sum into even and odd indices, $n = 2m$ and
$n = 2m+1$:

$$X_k = \sum_{m=0}^{M-1} x_{2m}\,\omega_N^{2mk} + \omega_N^{k}\sum_{m=0}^{M-1} x_{2m+1}\,\omega_N^{2mk}.$$

Since $\omega_N^2 = \omega_M$, both sums are DFTs of length $M$:
$X_k = E_k + \omega_N^k O_k$, where $E$ and $O$ are the DFTs of the even- and
odd-indexed samples. $E$ and $O$ are periodic with period $M$, and
$\omega_N^{k+M} = -\omega_N^k$, so for $k < M$

$$X_k = E_k + \omega_N^k O_k, \qquad X_{k+M} = E_k - \omega_N^k O_k.$$

This pair of equations is the **butterfly**: one complex multiplication by the
**twiddle factor** $\omega_N^k$, one addition, one subtraction.

**Cost.** With $N = 2^L$, the recursion $T(N) = 2T(N/2) + \frac{N}{2}\cdot c$
has $L = \log_2 N$ levels of $N/2$ butterflies each. A butterfly costs a
complex multiplication (4 multiplications, 2 additions) and two complex
additions (4 additions): 10 real operations. The total is
$\frac{N}{2}\log_2 N \cdot 10 = 5N\log_2 N$ operations. This is the origin of
the "$5N\log_2 N$" convention used to quote FFT speeds in MFLOPS, which the
benchmark reports follow even though actual counts differ slightly (the first
level has twiddle factor 1 and needs no multiplication).

### 5.1 From recursion to an in-place iteration: bit reversal

Unrolling the even/odd split: at the top level the lowest bit of the index $n$
decides whether $x_n$ goes to the first or second half; within a half the next
bit decides the quarter, and so on. After all $L$ splits, sample $x_n$ sits at
the position whose binary digits are those of $n$ read in reverse. If the input
is first permuted into this **bit-reversed order**, every level of the recursion
combines adjacent blocks, and the whole transform can be done in place:

```
permute x into bit-reversed order
for m = 2, 4, 8, ..., N:                # block size
    for each block of m consecutive values:
        for k in 0 .. m/2 - 1:
            w = ω_N^(k·N/m)             # = ω_m^k, read from a table of N/2 roots
            t = w · x[block + k + m/2]
            x[block + k + m/2] = x[block + k] − t
            x[block + k]       = x[block + k] + t
```

The bit-reversal table is computed once per plan with the recurrence
$\text{rev}(i) = \lfloor \text{rev}(\lfloor i/2 \rfloor)/2 \rfloor + (i \bmod 2)\,2^{L-1}$.
For out-of-place execution the permutation is fused with the copy: since
bit reversal is its own inverse, `out[i] = in[rev[i]]` writes `out`
sequentially.

### 5.2 Two traversal orders

The loop nest above is **breadth-first**: it completes one level over the entire
array before starting the next. The same butterflies can be evaluated
**depth-first**, following the recursion directly:

```
transform(block of size m):
    if m == 2: one butterfly with w = 1; return
    transform(first half); transform(second half)
    combine the halves with twiddles ω_m^k
```

Each butterfly reads the same operands and performs the same operations in both
orders, so the results are bit-identical (asserted by the test suite); only the
order in time differs (ADR-0006).

**Memory traffic.** Let the cache hold $Z$ complex values in lines of $B$
values. Breadth-first, each of the $L$ levels streams the full array through
the cache, so once $N > Z$ every level costs about $N/B$ misses:
$Q_\text{iter} \approx (N/B)\log_2 N$. Depth-first, a sub-transform of size
$\le Z$ is loaded once and finished in cache ($N/B$ misses for all of its
levels together); only the $\log_2(N/Z)$ levels above that size stream the
array. Hence $Q_\text{rec} \approx (N/B)(1 + \log_2(N/Z))$. The recursion needs
no knowledge of $Z$ to achieve this; it is *cache-oblivious* in the sense of
Frigo et al. (1999), although the asymptotically optimal cache-oblivious FFT of
that paper uses a $\sqrt{N}\times\sqrt{N}$ split rather than a binary one. The
price of the recursion is function-call overhead, roughly $N/2$ calls at the
leaves, which matters when the whole array fits in cache anyway. The benchmark
measures where the crossover lies on real hardware.

## 6. Twiddle factors and accuracy

**Error bound.** For the radix-2 Cooley–Tukey FFT in floating-point arithmetic,
Higham (2002, Theorem 24.2) proves

$$\frac{\|\hat y - y\|_2}{\|y\|_2} \le \frac{L\eta}{1 - L\eta},\qquad
\eta = \mu + \gamma_4(\sqrt{2} + \mu),\quad L = \log_2 N,$$

where $\mu$ bounds the absolute error of each computed twiddle factor. Two
consequences shape the implementation:

1. The bound grows with $\log_2 N$, not with $N$ as for direct summation
   (§4); the FFT is not just faster but more accurate.
2. If $\mu$ grows with $N$, the guarantee is lost. Generating the twiddles by a
   recurrence ($w_{k+1} = w_k \cdot w_1$) accumulates an error proportional to
   $k$; Schatzman (1996) shows that the method of twiddle computation dominates
   the observed FFT error in practice.

**Implementation.** Each factor $\omega_N^k$ is evaluated directly with one
`sin`/`cos` call in double precision, after reducing the angle exactly:
writing $\theta = 2\pi k/N = \frac{\pi}{4}\cdot\frac{8k}{N}$, the integer
quotient $o = \lfloor 8k/N \rfloor$ selects the octant and the integer remainder
$r = 8k - oN$ gives the angle within it, $\frac{\pi}{4}\cdot\frac{r}{N}$. Odd
octants are reflected ($\frac{\pi}{4}\cdot\frac{N-r}{N}$ with sine and cosine
exchanged), so `sin`/`cos` are only evaluated on $[0, \pi/4]$, and the quadrant
is applied by exact sign changes and swaps. Consequences:

- the argument of `sin`/`cos` is at most $\pi/4$ and carries a relative error of
  at most $3u$, so each component is within about $3.4u$ and
  $\mu \le 5u$ in double precision;
- values at multiples of $\pi/2$ are exact ($\cos(\pi/2)$ is exactly zero),
  and $\omega_N^{N-k} = \overline{\omega_N^k}$, $\omega_N^{k+N/2} = -\omega_N^k$
  hold bit for bit;
- single-precision plans round the double-precision value once, so
  $\mu \le u_\text{float} + 5u_\text{double}$.

For float32 the bound evaluates to about $6.66\,u\log_2 N$; for $N = 2^{16}$
that is $6.3\cdot10^{-6}$. For float64 it is about $10.66\,u\log_2 N$ (the
larger coefficient reflects the conservative $\mu = 5u$), $1.9\cdot10^{-14}$ at
$N = 2^{16}$. The test suites use exactly these bounds as tolerances.

**No FMA contraction.** The butterfly is written with separate multiplications
and additions, and the build disables compiler contraction into fused
multiply–add (`-ffp-contract=off`; MSVC does not contract under `/fp:precise`).
The bound above assumes separately rounded operations.

**What "bit-identical" covers.** Given the same twiddle table, the scalar,
AVX2, AVX-512, multithreaded and CUDA paths perform the same IEEE operations
and produce the same bits (tests compare them with `memcmp`). Two limits,
found in the 0.9 audit:

- *NaN payloads and signs.* If an output is NaN, its sign bit and payload may
  differ between paths (AVX2 computes $a + (-b)$ where scalar code computes
  $a - b$). The claim is for non-NaN results.
- *The twiddle table depends on the host's `sin`/`cos`.* Twiddles are
  evaluated with `std::sin`/`std::cos` after exact reduction to
  $[0, \pi/4]$. These are accurate to about 1 ulp but not correctly rounded
  everywhere: for $N = 2^{16}$ the Windows C runtime returns 532 of 16386
  values that differ from the correctly rounded result. A different C math
  library can therefore produce different twiddles and different output bits.
  Results are reproducible on one platform (and between CPU and GPU there,
  since the GPU uses the host's table), not across operating systems.

The build rejects configurations that would contract or reassociate:
fast-math flags, MSVC before 19.30, and it adds `-ffp-contract=off`
(`/clang:-ffp-contract=off` for clang-cl, `-fp-model=precise` for Intel) and
SSE2 arithmetic on 32-bit x86 (`cmake/mdDSPCompilerOptions.cmake`).

## 7. Memory

A radix-2 plan of size $N$ stores per-stage contiguous twiddle tables
($N-2$ complex values in total, one table of $h$ values per stage with
half-length $h = 2, 4, \dots, N/2$) and $N$ 32-bit bit-reversal indices:
about $12N$ bytes for float32 and $20N$ bytes for float64
(`include/mddsp/transforms/fft.hpp`). (The initial FFT implementation plan stored $N/2$
twiddles: $8N$ and $12N$ bytes.) Mixed-radix and Bluestein plans store
more (per-stage tables; chirp, chirp spectrum and an inner power-of-two
plan). Radix-2 execution uses no memory beyond the caller's buffers: it
makes no heap allocation after a warm-up call, which
`tests/alloc/test_allocations.cpp` checks (see [Memory](../guide/memory.md)).

## 8. Usage

C++:

```cpp
#include <mddsp/mddsp.hpp>

mddsp::FftPlan<double> plan(1024);                    // allocates, may throw
std::vector<std::complex<double>> x(1024), X(1024);
plan.execute(x, X, mddsp::Direction::forward);        // no allocation
plan.execute(X, x, mddsp::Direction::inverse);        // x restored (scaled by 1/N)
```

Python:

```python
import numpy as np
import mddsp as dsp

X = dsp.fft(x)                         # any length; precision follows x
plan = dsp.FftPlan(1024, dtype=np.complex64)
out = np.empty(1024, np.complex64)
plan.forward(x32, out=out)             # reuses the plan and the output buffer
```

## 9. Implementation limits

The radix-2 kernel handles power-of-two lengths. Other lengths use mixed
radix or Bluestein; see [arbitrary-length FFTs](fft-any-length.md). Real
input uses a separate [real FFT](real-fft.md). Radix-2 execution supports
SIMD and threading and stores contiguous twiddle tables by stage.

Radix-4 and split-radix alternatives may reduce arithmetic work, but are
not implemented as separate optimized kernels. Mixed-radix SIMD remains
open. Bit-reversal access patterns can become costly outside cache.

## References

- J. W. Cooley, J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," *Math. Comp.* 19 (1965) 297–301.
- P. Duhamel, M. Vetterli, "Fast Fourier transforms: a tutorial review and a state of the art," *Signal Processing* 19 (1990) 259–299.
- M. Frigo, C. E. Leiserson, H. Prokop, S. Ramachandran, "Cache-oblivious algorithms," *Proc. 40th IEEE FOCS* (1999) 285–297.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM (2002), chapters 3 and 24.
- J. C. Schatzman, "Accuracy of the discrete Fourier transform and the fast Fourier transform," *SIAM J. Sci. Comput.* 17(5) (1996) 1150–1166.
- C. F. Van Loan, *Computational Frameworks for the Fast Fourier Transform*, SIAM (1992), chapter 1.
