# ADR-0002: Interleaved complex layout (`std::complex<T>`) at API boundaries

- Status: accepted
- Date: 2026-12-15

## Context

Complex arrays can be stored interleaved (`re0 im0 re1 im1 …`) or split (two
separate arrays of real and imaginary parts). Split storage maps more directly
onto SIMD registers (one register holds several real parts) and is what Apple
vDSP uses internally. Interleaved storage is what NumPy, C99 `_Complex`, CUDA
`cuComplex`, and `std::complex` use.

## Decision

Public APIs use interleaved `std::complex<T>`. [complex.numbers.general] in the
C++ standard guarantees that an array of `std::complex<T>` can be accessed as an
array of `T` with real and imaginary parts alternating, so data can be shared
with NumPy and CUDA without conversion.

Kernels do not use `std::complex` arithmetic operators. Multiplication is
written out explicitly on real and imaginary parts, because:

1. libstdc++ implements `operator*` for `std::complex` with a call to
   `__muldc3`/`__mulsc3` (C Annex G semantics for infinities) unless
   `-fcx-limited-range` is given, which is far slower in an FFT inner loop;
2. the exact sequence of floating-point operations, and therefore the result,
   then depends only on mdDSP source code, not on the standard library.

If a later SIMD backend benefits from split storage, it will convert internally
inside a plan (scratch buffers owned by the plan) and keep the interleaved API.

## Consequences

- Python ↔ C++ calls are zero-copy for C-contiguous complex arrays.
- A future split-format kernel pays a conversion; whether it is still a net win
  must be measured in the CPU and CUDA acceleration work.
