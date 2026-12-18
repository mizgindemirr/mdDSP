# ADR-0003: Separate planning from execution

- Status: accepted
- Date: 2026-12-15

## Context

An FFT of size n needs n/2 twiddle factors and a bit-reversal permutation.
Computing these on every call costs O(n) transcendental function evaluations,
which is comparable to the transform itself for small n, and requires memory
allocation. Real-time audio callbacks must not allocate, lock, or throw.

## Decision

Transforms with precomputation are exposed as plan objects:

- The constructor validates arguments, allocates, precomputes, and may throw.
- Execution methods are `const`, do not allocate, and keep no mutable state.
  (Qualified later: Bluestein plans and odd-length real FFTs are
  allocation-free only with a caller workspace, and `Stft::synthesize` and
  `DctPlan::inverse` allocate. The allocation-free paths are listed in
  [Memory](../../guide/memory.md) and checked by
  `tests/alloc/test_allocations.cpp`.)
  Concurrent execution of one plan from several threads is therefore safe
  without synchronisation. This is tested (`FftPlan.ConcurrentExecutionIsSafe`).
- Execution validates span sizes and throws `std::invalid_argument` on
  mismatch. The check is O(1). It exists because a size mismatch is a common
  programming error whose alternative is silent memory corruption.
- Plans are regular value types (copyable and movable); a copy owns its own
  tables.

For convenience, free functions (`mddsp::fft`, `mddsp::ifft`) build a plan,
execute it, and return a new vector. They allocate and are meant for scripts and
tests, not for real-time paths.

## Consequences

- The same plan object serves batch processing, streaming, and multithreaded
  use.
- The Python `mddsp.fft()` function builds a plan per call (O(n) setup next
  to the O(n log n) transform). Users who call many transforms of the same size
  should hold an `mddsp.FftPlan`. A plan cache was considered and rejected for
  now: it introduces global mutable state, which conflicts with deterministic
  behaviour and thread safety, and its benefit has not been measured.
  (Superseded: the Python transforms now keep the 16 most recently used
  plans in an LRU cache, `_PLAN_CACHE_SIZE` in `python/mddsp/transforms.py`.
  Plans are immutable, so sharing them between threads does not change the
  results.)
