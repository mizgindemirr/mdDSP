# ADR-0010: Any-length FFT plans and explicit workspaces

- Status: accepted
- Date: 2026-12-15
- Amends: ADR-0003 (allocation-free execution)

## Context

The streaming and arbitrary-length FFT work extends `FftPlan` to every length. Mixed radix can run in place
without scratch memory, but Bluestein's algorithm needs a buffer of
$M \ge 2N-1$ complex values. ADR-0003 promised const, thread-safe and
allocation-free execution. A buffer owned by the plan would be mutable state
shared between threads, breaking thread safety.

## Decision

- `FftPlan(N)` accepts any $1 \le N \le 2^{31}$ and chooses its algorithm from
  $N$: radix 2 (powers of two, unchanged), mixed radix (prime factors
  $\le 13$), Bluestein (otherwise). `algorithm()` and `factors()` report the
  choice. Bluestein sizes are limited further: the convolution length
  $2^{\lceil\log_2(2N-1)\rceil}$ must fit $2^{31}$, so in practice
  $N \le 2^{30}$ (the architecture review audit, L7).
- `workspace_size()` states the scratch requirement: 0 for radix 2 and mixed
  radix, $M$ for Bluestein. Every execute function has an overload taking a
  caller-provided workspace span. The overload without one allocates a
  workspace per call when `workspace_size() > 0`.
- `RealFftPlan` follows the same scheme (odd lengths always need $N$ values
  plus the inner plan's workspace, so an odd-length real FFT without a
  caller workspace allocates on every call).
- Higher-level objects that run many transforms per call (STFT, Welch)
  allocate one workspace per call, not per frame, when the transform needs
  one.

ADR-0003's guarantee becomes: execution is const and thread-safe for every
size, and allocation-free whenever `workspace_size()` is 0 or a workspace is
supplied.

## Consequences

- Real-time users choose smooth sizes (the common audio sizes 160, 320, 400,
  441, 480, 512, 882, 960, 1024 are all 2/3/5/7-smooth) or pass a workspace.
- The power-of-two path, its tests and its performance are unchanged.
