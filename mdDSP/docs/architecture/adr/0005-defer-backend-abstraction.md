# ADR-0005: Defer the backend abstraction until a second backend exists

- Status: superseded by [ADR-0014](0014-cuda-backend-and-backend-interface.md)
  (the backend interface was designed when the CUDA backend arrived)
- Date: 2026-12-15

## Context

The project goals include CPU (scalar and SIMD), CUDA, and Metal execution with
automatic selection. It is tempting to define a `Backend` interface, a registry
and a device-memory type in the initial FFT implementation.

## Decision

The initial FFT implementation contains no backend interface. The CPU scalar implementation is called
directly. The interface will be designed in the CPU and CUDA acceleration work when the SIMD CPU kernels and
the CUDA backend exist, because the two hardest questions can only be answered
against real implementations:

1. Where does data live? A GPU backend needs device buffers and asynchronous
   streams; a CPU backend does not. Whether the user-facing type is a span, a
   tagged buffer, or a tensor with a device field depends on how transfers are
   scheduled.
2. What is the unit of dispatch? Per call, per plan, or per graph node. The
   answer depends on the measured cost of dispatch and of transfers.

Likewise, the Python `backend=` argument shown in the design requirements is not
accepted yet: a parameter whose only valid value is `"cpu"` would suggest a
capability that does not exist.

## Consequences

- No speculative interfaces to maintain or to get wrong.
- The CPU and CUDA acceleration work includes the cost of introducing the interface and adapting earlier
  call sites; plans are already the natural place for a backend to keep device
  resources, so this cost is expected to be small.
