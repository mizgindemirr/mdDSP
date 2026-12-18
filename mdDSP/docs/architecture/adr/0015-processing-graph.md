# ADR-0015: Block-processing graph with compiled schedule, buffer reuse and fusion

- Status: accepted
- Date: 2026-12-15

## Context

The execution-engine work asks for an execution engine: connect processors into a pipeline,
reuse memory, fuse cheap element-wise steps, and run in real time. The streaming and arbitrary-length FFT work
built the pieces: streaming FIR/SOS/IIR and overlap-save filters, all
block-invariant and allocation-free (ADR-0009, ADR-0011). What is missing is
a way to compose them without hand-written glue, with three guarantees:

- no allocation while processing;
- output identical to the hand-written chain;
- per-node cost measurable.

## Decision

1. **`mddsp::Graph<T>`: a directed acyclic graph of nodes over blocks of
   fixed length $B$.**
   - Nodes have 1–2 inputs and one output, at one sample rate. Rate-changing
     nodes are out of scope for this version: resampling must happen
     outside the graph.
   - Node kinds:
     - stateful filters: FIR direct, FIR overlap-save, SOS;
     - element-wise unary: gain, offset, clip, absolute value, square;
     - element-wise binary: add, multiply, mix with weights;
     - input and output.
   - Building the graph (`add_*`) may allocate. `compile()` prepares
     everything. `process()` then makes no heap allocation (counted by
     `tests/alloc/test_allocations.cpp` since the memory-safety review). That makes it
     usable in a real-time callback, but its worst-case latency is not
     bounded; only percentiles were measured (execution-engine report).
2. **`compile()` does three things.**
   - **Schedule:** a topological order. (the architecture review audit: there is no cycle
     check; cycles cannot be built, because a node can only reference nodes
     created before it.)
   - **Fusion:** an element-wise node (unary or binary) whose value has a
     single reader that is itself element-wise, and is not a graph output,
     joins that reader's expression tree (at most 16 operations). A tree is
     evaluated operation by operation over chunks of 512 samples that stay in
     L1. Every sample sees the same operations in the same order, so the
     output is bit-identical to the unfused graph. Fusion only removes memory
     passes. (The first version fused unary chains only; the profile of
     the execution-engine work §5 showed the remaining binary steps, and trees replaced
     chains.)
   - **Buffer assignment:** liveness over the schedule, then greedy reuse,
     i.e. interval colouring in schedule order. A buffer is freed after the
     last reader of its value has run.
     - A chain of any length needs at most two buffers; the input block is
       read in place. With fusion and in-place filters, the tested chain
       FIR → gain/offset/clip → SOS → abs/square uses one
       (`tests/unit/test_graph.cpp`, `tests/python/test_phase5_api.py`).
     - In-place execution is used where an operation allows it: element-wise
       nodes and filters writing over their input when it has no other
       reader.
3. **Per-node profiling.**
   - `set_profiling(true)` records the time spent in every scheduled step,
     as accumulated nanoseconds and calls. Results are read with
     `profile()`.
   - It costs two clock reads per step and is off by default.
   - the execution-engine work's real-time work is driven by these profiles.
4. **Filter method choice by measured cost.** `add_fir(taps)` chooses
   between direct form and overlap-save with the cost model (ADR-0016) for
   the graph's block length. `add_fir(taps, FirMethod::direct)` forces one.
   Both methods add no latency. The choice changes speed and the last bits
   (overlap-save is within the FFT-convolution bound), so the automatic rule
   is a fixed table rather than a run-time measurement. (Superseded by
   ADR-0016: fitted cost constants replaced the table; still fixed, not
   measured at run time.)

## Consequences

- A graph is a value object owned by one thread; parallel graphs need
  separate instances. That matches the audio-callback use case and keeps the
  engine lock-free.
- Rate changes, feedback loops and multi-output nodes need a later extension
  with explicit FIFOs and latency accounting, as ADR-0011 anticipated.
- The engine runs on the CPU. GPU work is not scheduled inside a real-time
  graph. A host round trip costs at least about 57 µs per call (ADR-0014),
  which a 64-sample block at 48 kHz (1333 µs) could afford, but the latency
  jitter of a shared GPU has not been characterised.
