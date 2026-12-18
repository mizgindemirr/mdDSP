# Radix-2 FFT on the GPU: Stockham passes with CPU-identical arithmetic

## 1. Problem

Compute the same radix-2 decimation-in-time FFT as the CPU
([dft-and-fft.md](dft-and-fft.md)), bit for bit, on a GPU whose cost model is
very different:

- thousands of threads, so the work must be split into independent pieces;
- global memory with high bandwidth only for coalesced accesses (a warp
  reading adjacent addresses);
- small, fast shared memory per thread block;
- a large launch and synchronisation cost between kernels.

The CPU's first step, the bit-reversal permutation, is a scatter with no
locality, which is the worst access pattern for a GPU.

## 2. Why the layout can change without changing the result

A radix-2 DIT FFT is defined by its recursion, not by its memory layout. At
sub-transform length $L$ the input of length $N$ splits into $M = N/L$
interleaved sub-sequences $x_r[m] = x[r + mM]$, $r < M$. Their $L$-point DFTs
are $Y_r^{(L)}[k]$. One stage doubles $L$:

$$
Y_{r}^{(2L)}[k] = Y_r^{(L)}[k] + w_{2L}^{k}\, Y_{r+M/2}^{(L)}[k], \qquad
Y_{r}^{(2L)}[k+L] = Y_r^{(L)}[k] - w_{2L}^{k}\, Y_{r+M/2}^{(L)}[k],
$$

for $r < M/2$ and $k < L$, with $Y_r^{(1)}[0] = x[r]$.

- The even part of sub-sequence $r$ at length $2L$ is sub-sequence $r$ at
  length $L$, and the odd part is $r + M/2$.
- The CPU computes exactly these butterflies, after the bit-reversal has
  placed each $Y_r^{(L)}$ contiguously.
- Every implementation of this recursion computes each value from the same
  two operands, with the same twiddle $w_{2L}^k$ and the same operations:
  the complex product of §3, then one addition and one subtraction per
  component.
- Rounding happens per operation, so the results are identical **regardless
  of where the values are stored**. Different memory traffic, same
  arithmetic.

The GPU stores $Y_r^{(L)}[k]$ at index $r + kM$, the **Stockham** (self-sorting)
layout:

- At $L = 1$ this is the input in natural order.
- At $L = N$ ($M = 1$) it is the output in natural order.
- No permutation pass is needed. Each stage reads and writes with unit stride
  in $r$, which makes coalesced access possible.

## 3. Identical arithmetic

The CPU kernel (`kernels_scalar.cpp`) computes, with $w = w_r + i w_i$ taken
from per-stage tables ($w_i$ negated for the inverse):

$$t_r = w_r b_r - w_i b_i,\quad t_i = w_r b_i + w_i b_r,\quad
a' = (a_r + t_r,\ a_i + t_i),\quad b' = (a_r - t_r,\ a_i - t_i).$$

The first stage ($L = 1$, twiddle 1) is $(a + b, a - b)$ without a
multiplication.

The GPU kernel:

- evaluates the same expressions with `__fmul_rn`, `__fadd_rn`, `__fsub_rn`
  (and the `__d*_rn` versions for double); these are never contracted into
  FMA;
- is compiled with `--fmad=false` as well;
- keeps denormals: no `-ftz`, no fast-math;
- receives the twiddles as the CPU's table, copied value for value to the
  device;
- applies the normalisation as one multiplication in the last pass, as the
  CPU does.

Under IEEE 754 round-to-nearest each operation is therefore the same, and so
is the output. `tests/unit/test_cuda.cpp` checks this with `memcmp` for every
$N = 2^0 \dots 2^{22}$, float and double, both directions and all
normalisations.

## 4. Passes

Global memory is read and written once per kernel launch, so several stages
are done per launch in shared memory. A **pass** of $s$ stages takes length
$L$ to $L 2^s$.

**Groups.** Let $M' = N/(L 2^s)$. For a fixed pair (frequency
$k \bmod L$, sub-sequence $r \bmod M'$):

- the $2^s$ inputs $Y^{(L)}_{r + iM'}[k]$, $i < 2^s$, determine exactly the
  $2^s$ outputs $Y^{(L2^s)}_r[k + jL]$, $j < 2^s$;
- no other value is involved.

Such a set is a *group*, and groups are independent.

**Block work.** A thread block:

1. loads $G$ groups into shared memory;
2. runs the $s$ stages there, with a barrier after each stage; each thread
   keeps its butterfly results in registers until all reads of the stage are
   done, so a single buffer suffices;
3. writes the outputs.

**Coalescing.**

- *Load* addresses are $kM + iM' + r$, unit stride in $r$. The $G$ groups of
  a block are chosen with consecutive $r$ (or consecutive $k$ when
  $M' < G$), so each row of $G$ values is contiguous.
- *Store* addresses are $(k + jL)M' + r$, again contiguous in $r$, then in
  $k$.

**Plan (measured, CPU and CUDA report §5.6):**

1. **One pass** when the whole transform fits a tile: $N \le 4096$ (float) or
   $2048$ (double). For small $N$ a block holds several batch rows, so blocks
   have enough threads.
2. **Otherwise, the fewest passes** that keep at least 32 contiguous bytes per
   row: $G \ge 4$ complex floats or $G \ge 2$ complex doubles, the DRAM sector
   size.
3. **Stages spread evenly** over the passes.
4. **$G$ chosen to make a tile of about 2048 values** (at most 16 groups).
   Smaller tiles let more blocks share a multiprocessor. On the RTX 5070 they
   were up to 17 % faster than full 4096-value tiles.

So $2^{16}$–$2^{20}$ points take 2 passes and $2^{22}$–$2^{24}$ take 3.

**Index arithmetic.** All quantities are powers of two, so indices are split
with shifts and masks. Replacing integer division and modulo made the kernel
1.2–1.4× faster.

## 5. Complexity

| Quantity | Value |
|---|---|
| Arithmetic | $5N\log_2 N$ real flops, as on the CPU |
| Global memory traffic | $2 \cdot N \cdot$ (bytes per complex) per pass; 1–3 passes |
| Shared memory per block | one tile: at most 32 KiB |
| Workspace | $N \cdot$ batch values when there are 2 or more passes (ping-pong) |
| Twiddle table | $N - 2$ complex values in device memory |

## 6. Numerical stability

The error analysis is that of the CPU transform, since the results are
identical: Higham's bound (Thm. 24.2) with the measured errors of the
FFT foundations report.

The benchmark compares float32 against a float64 reference (relative RMS):

| N | mdDSP (GPU = CPU) | cuFFT |
|---:|---:|---:|
| 1024 | 1.21e-7 | 2.08e-7 |
| 65536 | 1.57e-7 | 2.46e-7 |
| 2^20 | 1.76e-7 | 3.53e-7 |

cuFFT's error is larger by a factor 1.7–2.0. Plausible causes are its
higher-radix butterflies and twiddle generation; its source is not
available, so this is not verified.

## 7. Limitations

- **Sizes:** powers of two only. Mixed radix and Bluestein are CPU-only.
- **Transform types:** no real-input kernel on the GPU; no in-place mode,
  since Stockham passes need two buffers. `mddsp.torch` provides CUDA
  `rfft`/`irfft` as compositions on this complex FFT (the input promoted to
  complex and the output cropped, or the input Hermitian-extended). They
  agree with the CPU real FFT within the FFT error bound, not bit for bit,
  and are 2.4–4.3× slower than cuFFT's real transforms (differentiable DSP report §7).
- **Identity conditions:** the GPU output equals the CPU output of the same
  build, whose twiddle tables come from the host's `sin`/`cos`. Tested on
  one GPU (RTX 5070, sm_120) on Windows 11, up to $2^{22}$ points.
- **Speed vs cuFFT:** 1.0–2.0× of cuFFT's kernel time for float, 0.8–1.7×
  for double, measured on the RTX 5070 with device-resident data. The
  largest gaps are 16384-point float transforms (two passes where cuFFT
  needs one) and tiny double transforms.
- **Excluded speed-ups:** register-level radix-4/8 butterflies with the same
  operations (two radix-2 stages per thread) would cut shared-memory traffic
  and are a candidate. FMA and reassociated higher radices would break bit
  identity (ADR-0014).

## 8. References

- T. G. Stockham, "High-speed convolution and correlation", *AFIPS Spring
  Joint Computer Conference*, 1966 (self-sorting FFT).
- C. Van Loan, *Computational Frameworks for the Fast Fourier Transform*,
  SIAM, 1992, §1.7 (Stockham autosort frameworks).
- N. K. Govindaraju et al., "High performance discrete Fourier transforms on
  graphics processors", *SC08*, 2008.
- NVIDIA, *CUDA C++ Programming Guide*, §§ on floating-point intrinsics
  (`__fmul_rn`), shared memory and global memory coalescing.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
  SIAM, 2002, Thm. 24.2.
