# ADR-0017: Metal and Jetson: how they fit the backend design (not implemented)

- Status: accepted as design; no Metal code exists, Jetson is untested
- Date: 2026-12-16

## Context

Apple Metal and NVIDIA Jetson are target platforms. Neither device was
available during development. No Mac means no Metal compiler, and no Jetson
board was at hand. This ADR records how both fit the backend structure of
ADR-0014, so the work can be done and tested where the hardware exists. It
is not evidence that anything works.

## Decision

### Jetson (CUDA on an integrated GPU)

1. **Build:** Jetson uses the existing CUDA backend unchanged:
   `-DMDDSP_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87` for Orin (see
   `docs/guide/edge-hardware.md`).
2. **CPU kernels:** on aarch64 the CPU side selects the NEON kernels
   (radix-2 FFT and FIR) added in the 0.9 audit automatically. They are
   written to follow the scalar code's operation order, and their sources
   have been type-checked, but they have never been compiled into an ARM
   binary or executed, so their bit identity with the scalar code is
   untested.
3. **Memory is the difference.** The GPU shares DRAM with the CPU, so
   `cudaMemcpy` between "host" and "device" is a copy within the same memory.
   - `cuda::DeviceInfo::integrated` reports this.
   - The cost model needs no change of structure (ADR-0016). It times what
     it runs, and must be calibrated on the board; constants from a discrete
     GPU do not transfer.
4. **Not done:** zero-copy execution on host memory (`cudaHostAllocMapped`,
   or managed memory). It would remove the copies on integrated GPUs. It
   needs its own `DataLocation` and a measurement on a board before it is
   worth its API.

### Metal (Apple GPUs)

The plan follows ADR-0014: a separate plan type with the same semantics,
explicit buffers, and no virtual interface.

| CUDA | Metal |
|---|---|
| `cuda::DeviceBuffer<T>` | `metal::Buffer<T>` wrapping `MTLBuffer` (storage mode shared on Apple silicon: CPU and GPU see the same memory) |
| `cuda::Stream` | `metal::Queue` wrapping `MTLCommandQueue`; one command buffer per `execute` |
| `cuda::FftPlan<T>` | `metal::FftPlan<float>`: the Stockham passes of `gpu-fft.md` as an MSL compute kernel |

Constraints that decide whether bit identity survives:

1. **Double precision:** Apple GPUs have no FP64 compute, so Metal can
   provide float32 only.
2. **Fast math:** MSL compiles with fast math by default, which allows FMA
   contraction and reassociation. The library must compile its kernels with
   `MTLCompileOptions.mathMode = MTLMathModeSafe` (or `fastMathEnabled = NO`
   on older systems).
   - The butterflies must avoid `fma()` and use separately rounded `*` and
     `+`.
   - Whether the compiler then never contracts has to be tested against the
     CPU with `memcmp`, as the CUDA tests do. Until that test passes on a Mac,
     the claim must not be made.
3. **Denormals:** Metal may flush float32 subnormals to zero. If it does, the
   result can differ from the CPU for subnormal data. The subnormal test of
   `test_cuda.cpp` should be ported to decide this.
4. **Twiddles:** the host computes the table (`generate_unit_roots`) and
   copies it into a buffer, so GPU and CPU use the same values (as on CUDA).

The selection side (`mddsp.backends.available()`, the cost model's
executor list) gains a `metal` entry once the plan exists. The cost model
already handles a new executor as one more calibrated table.

## Consequences

- No Metal or Jetson support is claimed. The README and the release notes
  list both as not verified.
- The NEON kernels and the ARM64 CI jobs (Linux aarch64, macOS arm64) are the
  part of this work that can be verified without new hardware.
