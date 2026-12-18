# ADR-0006: Two traversal orders over one radix-2 kernel

- Status: accepted
- Date: 2026-12-15

## Context

The development plan asks for a recursive and an iterative Cooley–Tukey FFT.
The textbook recursive formulation is out-of-place: it splits the input into
even and odd samples by striding, recurses into two output halves, and combines
them. Compared with the iterative algorithm it differs in many ways at once:
memory access pattern, out-of-place versus in-place, twiddle indexing, and call
overhead. A performance comparison between the two would not say which
difference matters.

## Decision

Both variants share the same precomputation (bit-reversal table, n/2 twiddles)
and the same butterfly:

- **Iterative (breadth-first):** permute into bit-reversed order, then
  log₂ n passes; pass s combines blocks of size 2^s across the entire array.
- **Recursive (depth-first):** permute into bit-reversed order, then
  `transform(block of size m) = transform(first half); transform(second half);
  combine`. Each block is finished completely before the next is touched.

The two perform exactly the same floating-point operations on exactly the same
operands, so their outputs are bit-identical; this is asserted by a test. Their
performance difference is therefore entirely due to traversal order: the
iterative variant streams the whole array through the cache once per pass,
whereas the depth-first variant processes cache-sized sub-blocks to completion
before moving on (the cache-oblivious argument of Frigo et al. 1999).

Both are allocation-free and in-place; out-of-place execution fuses the copy
with the bit-reversal permutation.

The default variant is chosen by measurement (see
`docs/performance/fft-foundations.md`).

## Consequences

- The comparison is a controlled experiment rather than a comparison of two
  unrelated programs.
- The textbook out-of-place recursion is not implemented; it is described in
  `docs/mathematics/dft-and-fft.md` for exposition.
