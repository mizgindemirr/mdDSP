# ADR-0009: Stateful filter objects with a block-invariance guarantee

- Status: accepted
- Date: 2026-12-15

## Context

The streaming and arbitrary-length FFT work builds a streaming engine; real-time audio processes a signal in
blocks whose sizes are chosen by the audio driver. A filter applied block by
block must behave exactly like the same filter applied to the whole signal,
or the output depends on buffer sizes. SciPy handles this with explicit
initial/final conditions (`zi`, `zf`) that the caller threads through calls.

## Decision

- Filters are objects that own their state (`FirFilter`, `SosFilter`,
  `IirFilter`); `process(in, out)` continues from the current state and
  `reset()` returns to zero state. Unlike FFT plans, these objects are
  stateful and must not be shared between threads.
- Contract: for any partition of a signal into blocks (including empty
  blocks), the concatenated output is bit-identical to a single call. This is
  stronger than "equal up to rounding". It holds because every output sample
  is produced by the same sequence of operations on the same values regardless
  of block boundaries (the FIR delay line is stored twice so its inner loop
  never depends on where a block started). Tests assert it with random
  partitions.
- `process` does not allocate and accepts in-place operation.

## Consequences

- Streaming components in the streaming and arbitrary-length FFT work can be built from these objects directly.
- Explicit-state functions (`zi`/`zf` style) are not provided; they can be
  added on top if users need to snapshot or transfer state.
