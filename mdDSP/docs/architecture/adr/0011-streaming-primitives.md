# ADR-0011: Streaming primitives: SPSC ring buffer, block-aligned processors, causal resampler

- Status: accepted
- Date: 2026-12-15

## Context

The streaming and arbitrary-length FFT work adds the pieces a real-time pipeline needs between an audio callback
and processing code: thread-safe data transfer with backpressure, FIR
filtering whose cost does not grow with the filter length, and sample-rate
conversion with state. Each has a design choice with lasting consequences.

## Decision

1. **Ring buffer: single producer, single consumer, non-blocking.**
   `SpscRingBuffer` uses two monotonic counters with release/acquire ordering
   and no locks or compare-and-swap. A short write is the backpressure signal.
   Blocking, dropping or resizing is the application's policy, not the
   buffer's. Multi-producer queues are not provided: an audio graph has one
   writer per edge.
2. **Block-aligned FFT filtering.** `FftFirFilter` processes multiples of its
   block size $B$ and adds no latency. Accepting arbitrary sizes would require
   internal FIFOs and $B - 1$ samples of latency, which the caller should opt
   into explicitly (the execution-engine work graph).
3. **Offline versus streaming resampling are different functions.**
   `resample_poly` matches SciPy: centred, delay-compensated output of exactly
   $\lceil NL/M\rceil$ samples. That requires seeing the end of the signal.
   `PolyphaseResampler` is causal (the `upfirdn` output with the filter's group
   delay) and block-invariant. Compensating the delay in a stream would need
   look-ahead, so the delay is documented instead of hidden.
4. All streaming objects follow ADR-0009: state across calls, allocation-free
   `process`, bit-identical output for any partition into valid block sizes.

## Consequences

- Latency is explicit in every API: zero for the filters, the group delay for
  the resampler, $B - 1$ samples only if a caller adds a FIFO.
- The execution-engine work processing graph can connect these objects with ring buffers and
  account for latency per edge.
