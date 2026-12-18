# AI framework integration: design and feasibility

This design note records the framework interoperability options. The
[PyTorch guide](../guide/torch.md) describes the current implementation;
[ADR-0019](../architecture/adr/0019-pytorch-integration.md) records the
implementation decisions. CPU DLPack, PyTorch CUDA FFTs and analytic
reverse-mode gradients for selected operators are implemented. General
GPU DLPack interoperability remains a design topic.

## 1. CPU tensor sharing (implemented)

- **Input.** Any object that NumPy can view is read in place. Objects that
  expose only `__dlpack__` (and not `__array__`) go through
  `np.from_dlpack`. This is zero-copy for CPU memory. The test
  `test_dlpack_producer_without_array_interface` checks it with a producer
  object.
- **Output.** mdDSP returns NumPy arrays. NumPy arrays implement
  `__dlpack__` and `__dlpack_device__`, so `torch.from_dlpack(y)` takes the
  result without a copy. This follows from NumPy's DLPack support, not from
  mdDSP code.
- **Ownership.** A DLPack import keeps the producer alive through the
  capsule's deleter. mdDSP never holds a view beyond one call: compiled
  functions read and write during the call, with the GIL released, and
  return arrays they allocated. Release of the GIL is safe because the
  calling frame keeps a reference to every buffer for the duration of the
  call.
- **Read-only inputs.** NumPy marks some DLPack imports read-only. mdDSP
  only reads inputs, so this matters only for `out=`, which must be
  writable and is checked.

## 2. GPU buffers (not implemented)

A GPU tensor passed today raises an error. It is never copied to the host
implicitly. A device path would need:

1. **Import.** Read `__dlpack__(stream=...)` with a kDLCUDA device, or
   `__cuda_array_interface__` (version 3: pointer, shape, strides, typestr,
   stream).
2. **Map to the CUDA FFT.** `cuda::FftPlan<T>` (ADR-0014) executes on
   contiguous device rows. A device row view is the same `{ptr, rows,
   length, stride}`. The kernels currently index rows by their length
   (`cuda_kernels.cuh`), so a row stride different from the length means
   one extra kernel parameter plus tests. Otherwise the input needs a
   device-side copy into contiguous rows.
3. **Export.** Allocate the result with `cudaMallocAsync` on the consumer's
   stream (the backend already uses the stream-ordered allocator). Wrap it
   in a DLPack capsule whose deleter calls `cudaFreeAsync`.

Only the FFT exists on the GPU. Filters, STFT and mel features would need
GPU kernels, and the design requirements excludes large sets of new algorithms. A device
path for the FFT alone is a contained piece of work. For the other
functions it is not.

## 3. CUDA streams (not implemented)

The backend uses `cudaStreamPerThread` (ADR-0014). Framework interop
requires running on the caller's stream:

- DLPack (v0.8 and later) and `__cuda_array_interface__` v3 carry a stream
  handle. The consumer must make its work wait for the producer's stream
  (`cudaStreamWaitEvent`), or launch on that stream.
- `cuda::FftPlan::execute` would gain a `Stream` argument. `Stream` already
  wraps a handle. Launches and the async allocator already take a stream, so
  the change is in the API, not the kernels.
- Since a bit-identical result does not depend on the stream, the existing
  CPU/GPU equality tests carry over unchanged.

## 4. PyTorch operators (feasibility)

Two routes:

- **`torch.library.custom_op` in Python** around the NumPy functions.
  - CPU tensors: `tensor.numpy()` is zero-copy for contiguous CPU tensors
    without autograd history, and the result returns through
    `torch.from_numpy`.
  - This gives `torch.compile` compatibility (with a registered fake/meta
    implementation for shapes) at the cost of Python-level dispatch,
    measured at ~3 µs per call for small signals (batch-processing report). (the PyTorch integration work
    measured this route: 6–10 µs eager, ~18 µs through the dispatcher.)
- **A C++ extension (`TORCH_LIBRARY`)** calling the C++ kernels on
  `at::Tensor::data_ptr()` with a `RowView`.
  - It avoids Python but adds a build-time dependency on libtorch and its
    ABI.
  - That is a separate package (for example `mddsp-torch`), not part of
    the core. the design requirements keeps deep-learning frameworks out of scope.

Neither route was built. Both reuse the row-view contract unchanged.

## 5. Automatic differentiation (feasibility)

The linear operators have closed-form adjoints, so their backward pass needs
no new numerics:

| Operator | Adjoint (backward) |
|---|---|
| FFT (unnormalised) | conjugate transform: `grad_x = N · ifft(grad_y)` |
| real FFT | inverse real FFT with the half-spectrum weighting: interior bins ×2, DC and Nyquist ×1 |
| FIR filtering / convolution | correlation with the same kernel; kernel gradient: correlation of input and output gradient |
| STFT (no padding) | weighted overlap-add of the inverse FFT of each frame, multiplied by the window |
| mel / linear filter bank | transpose of the bank |
| DCT-II (ortho) | DCT-III (ortho) |

The nonlinear and recursive operators need more work:

- **IIR and SOS filters.** The gradient with respect to the input is the
  same recursion run backward in time on the reversed output gradient.
  Coefficient gradients need the adjoint recursion or a stored state
  trajectory. This is feasible and memory-bound (O(n) state per section).
- **`|STFT|^p`, `power_to_db` and the `top_db` clamp.** These are
  element-wise and differentiable except at the clamp and at zero
  magnitude. Frameworks handle such points with subgradients.
- **Plans, YIN, voice activity, adaptive filters.** These are not
  meaningfully differentiable. YIN and voice activity are discrete
  decisions. The adaptive filters are online estimators.

Implementation would be `torch.autograd.Function` (or JAX `custom_vjp`)
wrappers that call mdDSP for both forward and backward. Each adjoint
needs a gradient check against finite differences. Selected learnable FIR layers are now implemented; see the PyTorch guide.

## Summary

| Item | State |
|---|---|
| CPU arrays, buffer protocol, `__array__` | implemented, zero-copy, tested |
| CPU DLPack input (PyTorch, JAX) | implemented, zero-copy, tested (the PyTorch integration work) |
| DLPack output | provided by NumPy result arrays; consumed by PyTorch and JAX in tests |
| PyTorch CPU tensors | `mddsp.torch`, zero-copy, tested (the PyTorch integration work) |
| PyTorch CUDA tensors | FFT family on device memory, tested (the PyTorch integration work) |
| Caller-provided CUDA streams | `cuda::FftPlan::execute_device`; PyTorch's current stream (the PyTorch integration work) |
| PyTorch custom operators | `torch.library.custom_op`, `opcheck` and `torch.compile` (aot_eager) tested (the PyTorch integration work) |
| GPU DLPack / `__cuda_array_interface__` for other frameworks | design only |
| Autodiff | analytic reverse-mode gradients for selected operators; forward mode unsupported |
