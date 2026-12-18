# ADR-0004: Numerical conventions and determinism

- Status: accepted
- Date: 2026-12-15

## Decision

**Sign and scaling.** The forward transform is
X[k] = Σ x[n]·exp(−2πi·nk/N); the inverse uses exp(+2πi·nk/N). Normalisation
follows NumPy's `norm` argument so that results can be compared directly:

| `Normalization` | forward scale | inverse scale |
|---|---|---|
| `backward` (default) | 1 | 1/N |
| `ortho` | 1/√N | 1/√N |
| `forward` | 1/N | 1 |

**Twiddle factors** are computed directly, one `sin`/`cos` evaluation per
factor, in double precision, after reducing the angle to the first octant
[0, π/4] by exact integer arithmetic. Recurrences (multiplying by a fixed
rotation) are not used: their error grows with the number of steps, and
Schatzman (1996) shows that twiddle accuracy dominates FFT accuracy. The octant
reduction makes values at multiples of π/4 exact or correctly rounded
(cos(π/2) is exactly 0, not 6.1·10⁻¹⁷) and makes the symmetries
w(N−k) = conj(w(k)) hold bit for bit. Single-precision plans round the
double-precision factors once.

**Index reduction in the DFT.** The naive DFT uses w^(nk) = w^((nk) mod N),
looked up from a table of N exact roots, instead of evaluating
exp(−2πi·nk/N) with a floating-point angle whose rounding error grows with nk.

**No fused multiply–add contraction.** GCC and Clang contract `a*b + c` into an
FMA by default when the target supports it, which makes results depend on
compiler flags and target. mdDSP compiles with `-ffp-contract=off`; MSVC does
not contract under `/fp:precise` (the default) since Visual Studio 2022.
Explicit FMA use, where it improves accuracy or speed, will be a deliberate
decision in a specific kernel, not a compiler side effect.

**No fast-math.** `-ffast-math` / `/fp:fast` are never enabled: they allow
reassociation (different results for different vector widths) and assume no
NaN/Inf.

**Determinism.** For a given build, a given plan and a given input, outputs are
bit-identical across calls, threads and plan instances. Results are not
guaranteed to be bit-identical across compilers or across future SIMD kernels;
they are guaranteed to be within the documented error bounds.

**Non-finite input.** No special handling: NaN propagates (every output depends
on every input), and an infinite input generally produces Inf and NaN outputs
(∞·0 = NaN in the butterflies). Tests assert that every output bin is
non-finite in these cases, not a particular pattern.
