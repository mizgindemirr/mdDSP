# Vectorised and parallel execution without changing the result

This note covers the CPU and CUDA acceleration work execution paths: SIMD radix-2 butterflies,
the cache-blocked bit-reversal permutation, the canonical FIR dot product, and
the parallel radix-2 FFT. Each one must produce exactly the bits of the serial
scalar code (ADR-0012, ADR-0013). The sections below show why each does.

## 1. Problem

A floating-point result depends on the order of operations and on whether
products are fused with additions. Vectorisation and threading usually change
both, so results vary with the machine and thread count. For mdDSP the goals
are:

- speed from vector units and cores;
- results that are a function of the input and the plan only;
- every accuracy bound proved and tested for the scalar code (earlier transform and DSP work)
  continuing to apply.

## 2. Radix-2 butterflies in vector registers

### 2.1 Operations

A radix-2 butterfly with twiddle $w = w_r + i w_i$ computes $t = w\,b$, then
$a' = a + t$ and $b' = a - t$, where

$$t_r = w_r b_r - w_i b_i,\qquad t_i = w_r b_i + w_i b_r.$$

The scalar code evaluates exactly these four products and two additions; no
FMA, because contraction is disabled (ADR-0004). For the inverse transform it
uses $\bar w$, i.e. $-w_i$. Negation is exact.

### 2.2 AVX2

Interleaved complex numbers occupy lanes $(r, i)$ pairwise. With

- $W_r = (w_r, w_r)$ (duplicate the even lane),
- $W_i = (w_i, w_i)$ (duplicate the odd lane, sign flipped by XOR for the
  inverse),
- $B = (b_r, b_i)$ and $B^{s} = (b_i, b_r)$ (swap within each pair),

the instruction `addsub` computes even lanes as a difference and odd lanes as
a sum:

$$\mathrm{addsub}(W_r B,\; W_i B^s) = (w_r b_r - w_i b_i,\; w_r b_i + w_i b_r).$$

These are the scalar products and the scalar addition or subtraction, each
rounded once, so every lane is bit-identical. A 256-bit register holds two
double or four float butterflies.

### 2.3 AVX-512

AVX-512 has no `addsub`. The kernel computes $W_r B + (W_i B^s \oplus S)$, where
$S$ flips the sign bit of the even lanes. IEEE 754 defines $x - y$ as
$x + (-y)$ with a single rounding, and the sign flip is exact. The result is
again the scalar one.

### 2.4 Twiddle layout

The scalar code of the initial FFT implementation read $w_N^{k\cdot N/(2h)}$ from one table of length
$N/2$ with a stride that doubles per stage. Strided loads would make the
vector kernels gather-bound. The CPU and CUDA acceleration work stores one contiguous table per stage:
$w_{2h}^{k}$ for $k < h$, $h = 2, 4, \dots, N/2$. That is
$\sum h = N - 2$ complex values instead of $N/2$. The values are the same
correctly rounded numbers (`generate_unit_roots`, ADR-0004), merely copied,
so the scalar path changed only in its addressing.

### 2.5 Narrow stages

- Stages with $h < $ the vector width (in complex values) fall back to the next
  narrower kernel: AVX-512 → AVX2 → scalar.
- The first stage ($h = 1$, twiddle 1) is a pure sum and difference in every
  kernel.

## 3. Cache-blocked bit reversal

An out-of-place radix-2 transform starts with $y_{\mathrm{rev}(j)} = x_j$.
Written naively, either the reads or the writes have stride $N/2$, and for
large $N$ every access misses the cache.

Following Carter and Gatlin (1998), write an index of $n = \log_2 N$ bits as
$j = (a, m, c)$: $q$ high bits, $n - 2q$ middle bits, $q$ low bits. Then

$$\mathrm{rev}(a, m, c) = (\mathrm{rev}_q(c),\ \mathrm{rev}_{n-2q}(m),\ \mathrm{rev}_q(a)).$$

For a fixed middle $m$, the $2^q \times 2^q$ inputs over all $(a, c)$ map onto
a $2^q \times 2^q$ block of outputs. The kernel:

1. reads the inputs row by row into a tile, where each row holds $2^q$
   consecutive addresses;
2. writes the outputs row by row, also in runs of $2^q$ consecutive addresses.

With $q = 4$, a row of complex doubles is 256 bytes, four cache lines.

This is pure data movement, so the result is unchanged. Tiles for different
$m$ are independent, which also makes the permutation parallel (§5). It is
used for $N \ge 2^{10}$. Below that, the naive gather fits in L1 and is
faster.

## 4. Canonical FIR dot product

### 4.1 Order

An FIR output is $y_n = \sum_{k=0}^{K-1} h_k x_{n-k}$, a dot product of
length $K$. A vector unit with $L$ lanes naturally keeps $L$ partial sums, so
it cannot reproduce the sequential order $k = 0, 1, \dots$ without serialising.

mdDSP therefore fixes one order for every implementation:

- lane $j \in \{0..7\}$ accumulates the products with $k \equiv j \pmod 8$, in
  increasing $k$, starting from zero;
- the result is $((l_0 + l_1) + (l_2 + l_3)) + ((l_4 + l_5) + (l_6 + l_7))$.

AVX2 float holds the 8 lanes in one register; AVX2 double in two. The scalar
fallback runs the same 8-lane loop in plain C++. The last partial group of
lanes is padded with exact zeros: masked loads in AVX2, `T{0}` in scalar code.
Hence scalar and vector outputs are bit-identical. The tests check this for
1–70 taps.

### 4.2 Error bound

With $m = \lceil K/8 \rceil$, each product passes through:

- one multiplication;
- at most $m - 1$ lane additions (adding to the initial zero is exact);
- three tree additions.

By the standard argument (Higham 2002, §3.1),

$$|\hat y_n - y_n| \le \gamma_{m+3} \sum_k |h_k x_{n-k}|,\qquad \gamma_j = \frac{ju}{1 - ju},$$

against $\gamma_K$ for sequential summation. For $K = 512$ the constant drops
from $\gamma_{512}$ to $\gamma_{67}$. Padding with zeros adds no error.

### 4.3 Block evaluation

The streaming filter places the last $K - 1$ inputs and up to 256 new inputs
in one contiguous buffer. It then computes all outputs of that chunk with one
kernel call, and finally moves the last $K - 1$ inputs to the front. Every
window is contiguous. Consecutive outputs are independent and overlap in the
pipeline. Chunking does not change any output, so the filter stays
block-invariant (ADR-0009).

`resample_poly` uses the same dot product. Each polyphase branch is stored
reversed, so an output is one contiguous dot product with the zero-padded
input.

## 5. Parallel radix-2 FFT

After the permutation, stage $s$ (half-size $h = 2^{s-1}$) applies butterflies
to pairs $(g \cdot 2h + k,\ g \cdot 2h + k + h)$ with twiddle $w_{2h}^{k}$. Every
element belongs to exactly one butterfly per stage. The pool splits the work
in three phases:

1. **Permutation:** the tiles of §3 are split into contiguous ranges.
2. **Blocks:** choose a block length $B$, a power of two with $N/B \approx
   4T$ blocks (at most) and $B \ge 1024$. For $h < B$ every group of $2h$ elements lies
   inside one aligned block, so stages $1..\log_2 B$ applied to block $b$ alone
   are exactly the serial stages restricted to that block. Blocks touch
   disjoint data, so running them concurrently changes no value.
3. **Remaining stages** ($B \le h < N$, i.e. $\log_2(N/B)$ stages), one at a time with a barrier between
   stages. The $N/2$ butterflies of a stage are split into ranges of $k$
   within groups. Range lengths are multiples of 16, so vector kernels see no
   extra scalar tails. Bit identity does not depend on this, since vector and
   scalar butterflies agree anyway.

Each butterfly reads the same two values (the output of the same previous
butterflies), uses the same twiddle and performs the same operations as in the
serial order. The result is therefore bit-identical for any thread count.

Batches are simpler: rows are independent transforms, distributed over the
threads.

## 6. Complexity

| Path | Arithmetic | Extra memory | Synchronisation |
|---|---|---|---|
| SIMD butterflies | unchanged ($5N\log_2 N$ real flops) | twiddles $N - 2$ instead of $N/2$ complex | — |
| Blocked permutation | none | one $16 \times 16$ tile on the stack | — |
| Canonical dot product | $2K$ flops per output | $K - 1 + 256$ samples per filter | — |
| Parallel FFT | unchanged | none | $2 + \log_2(N/B)$ barriers |
| Parallel batch | unchanged | one workspace per part | 1 barrier |

## 7. Limitations

- Bit identity excludes FMA and reassociated radix-4/8 butterflies. Both are
  faster on some hardware but would change results, so they need their own
  error analysis (ADR-0012).
- Mixed-radix and Bluestein transforms use SIMD only through their inner
  radix-2 FFT (Bluestein). The generic radix-$r$ butterflies are scalar, and
  single transforms of these sizes are not parallelised.
- AVX-512 is implemented and tested but not the default (CPU and CUDA report §5.2).
  NEON kernels have been tested on hosted Linux AArch64 CI; physical edge boards remain unvalidated.
- In C++ the thread count is the caller's choice (the `ThreadPool` it
  passes). In Python, `workers` is capped at the number of hardware threads,
  and `rfft`/`irfft` run on the calling thread when a call has fewer than
  two rows or fewer than 32768 samples in total (`_PARALLEL_MIN_SAMPLES` in
  `python/mddsp/transforms.py`), where waking the pool cost more than it
  saved. Results do not depend on either rule.

## 8. References

- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
  SIAM, 2002, §3.1 (summation error) and §24.1 (FFT).
- L. Carter and K. S. Gatlin, "Towards an optimal bit-reversal permutation
  program", *Proc. 39th FOCS*, 1998, pp. 544–553.
- IEEE Std 754-2019, §5.4.1 (arithmetic operations, single rounding).
- Intel 64 and IA-32 Architectures Software Developer's Manual, Vol. 2
  (`ADDSUBPD`/`ADDSUBPS`, `VMASKMOV`, `XGETBV`).
