# ADR-0012: SIMD kernels that are bit-identical to scalar code, with run-time dispatch

- Status: accepted (point 5 superseded by ADR-0014)
- Date: 2026-12-15

## Context

The CPU and CUDA acceleration work adds vector kernels for the radix-2 FFT butterflies and the FIR dot
product. There are three questions to answer:

1. Which instruction sets to support, and how to choose between them on a given
   machine.
2. Whether vector results may differ from scalar results, as is common when
   vectorisation reorders a reduction or uses fused multiply-add.
3. Whether this needs the backend interface that ADR-0005 deferred.

The measurements behind the decision are in the
[CPU and CUDA report](../../performance/cpu-and-cuda.md). The profile showed the
butterflies took 75–90 % of the FFT time, so they were the target. On the
development machine (Zen 4) AVX-512 measured no faster than AVX2, and
sometimes slower.

## Decision

1. **Kernels are bit-identical to the scalar code, at every level.**
   - Each lane performs exactly the scalar operations, in the scalar order. The
     complex product $(w_r b_r - w_i b_i,\; w_r b_i + w_i b_r)$ uses the same
     two products and one add/subtract per component. AVX2 does it with
     `addsub`; AVX-512 with `add` plus an exact sign flip of the even lanes,
     since $x + (-y) = x - y$ exactly in IEEE 754.
   - FMA stays disabled (ADR-0004).
   - Tests assert `memcmp` equality against the scalar kernel for every size
     $2^0..2^{18}$, both traversals and both directions, and for Bluestein plans.
2. **Reductions get one canonical order, shared by scalar and vector code.**
   - The FIR dot product sums into 8 lanes (lane $j$ takes the products
     $k \equiv j \pmod 8$, in increasing $k$), then adds the lanes with a fixed
     tree $((l_0+l_1)+(l_2+l_3))+((l_4+l_5)+(l_6+l_7))$.
   - The scalar fallback implements the same order. A machine without AVX2
     therefore produces the same bits as one with it.
   - The order also lowers the worst-case error bound from $\gamma_K$ to
     $\gamma_{\lceil K/8\rceil+3}$
     ([mathematics](../../mathematics/simd-and-parallel-execution.md)).
3. **Dispatch is per plan, at construction, through a function pointer.**
   - `SimdLevel {automatic, scalar, avx2, avx512}` (`neon` was added later):
     `FftPlan` and `FirFilter` take it as an optional argument.
   - CPUID and XGETBV detect support: the operating system must save the YMM
     state, and the ZMM state for AVX-512.
   - Asking for an unsupported level throws `std::invalid_argument`.
   - Each vector kernel lives in its own translation unit, compiled with its
     own architecture flag. The rest of the library stays baseline x86-64, so
     the binary runs on any x86-64 CPU.
4. **`automatic` selects AVX2, not AVX-512.** AVX-512 measured equal or slower
   on the only machine available (including a 2× slowdown for float64 at
   $2^{20}$). It remains selectable explicitly. The default changes only when a
   measurement on hardware with native 512-bit units shows a gain.
5. **No backend interface yet.** SIMD selection is an implementation detail of
   the CPU code; it does not change where data lives or how execution is
   scheduled. ADR-0005's questions (device memory, asynchronous streams)
   remain unanswered without a GPU backend, which is not built
   (no CUDA toolkit on the development machine, Metal not available on
   Windows). The deferral stands.

## Consequences

- Results do not depend on the chosen level or the thread count (ADR-0013)
  within one build on one platform and C runtime. That is stronger than most
  FFT libraries offer, and it lets every accuracy test from earlier transform and DSP work cover
  the vector code unchanged. Across machines the guarantee is weaker: twiddle
  factors are computed with the host's `sin`/`cos`, so another C runtime may
  change the last bits, and only Windows x64 (MSVC and MinGW-w64 GCC) has
  been run. The FIR filter has an AVX2 kernel only (AVX-512 requests use it).
- Bit identity rules out some faster formulations: FMA, a different
  summation order in the butterflies, radix-4 kernels that reassociate the
  twiddle products. Any of these would need its own error analysis and an
  ADR that drops the identity guarantee for that path.
- NEON was not implemented when this was written: no ARM hardware is
  available to test on. (the architecture review audit: NEON kernels have since been
  added; they have never run.) The dispatch has room for it, and the
  identity requirement applies unchanged.
