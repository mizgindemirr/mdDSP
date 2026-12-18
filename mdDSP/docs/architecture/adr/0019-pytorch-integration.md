# ADR-0019: PyTorch integration through custom operators

- Status: accepted; partly superseded by the differentiable DSP work (see "Status update
  (the differentiable DSP work)" at the end)
- Date: 2026-12-16

## Context

The PyTorch integration work asks for mdDSP to work on PyTorch tensors with minimal data
movement:

- CPU tensors through the batch-processing work batch layer (ADR-0018);
- CUDA tensors through the existing GPU FFT (ADR-0014), on PyTorch's
  streams;
- support for `torch.compile`;
- explicit failure where gradients are not available.

mdDSP does not implement a new tensor library, autograd engine or framework, and
asks for one integration mechanism rather than one per algorithm.

## Decision

### One mechanism: `torch.library.custom_op`

Every operator is defined once with `mddsp.torch._ops.define(name, cpu,
fake, cuda=None)`, which registers four things:

- **CPU kernel** (`device_types="cpu"`). It calls the mdDSP NumPy batch
  function on zero-copy NumPy views of the tensors.
- **CUDA kernel**, only where mdDSP has GPU code: `fft`/`ifft`, and
  `rfft` built on the complex FFT. Other operators have no CUDA kernel.
  The public wrappers raise a `NotImplementedError` that says so, and there
  is no automatic CPU fallback.
- **Fake kernel.** Output shape, dtype and strides without data, for
  FakeTensor and `torch.compile` tracing. Strides match the real kernels
  (signal axis last in memory, moved back to `dim`).
- **Autograd registration** whose backward raises. Calling an operator on a
  tensor that requires grad cannot silently cut the graph. Additionally, the
  public wrappers raise before the call when grad mode is on, with
  instructions (`torch.no_grad()`, `inference_mode()`, `.detach()`).

Alternatives considered:

- **A C++ `TORCH_LIBRARY` extension.** It would avoid the Python
  custom-operator dispatch, measured at ~18 µs per call (PyTorch interoperability report
  §6.1). But it ties the build to libtorch's C++ ABI and a specific PyTorch
  version, and it needs a second compiled module. Instead, plain eager
  calls skip the dispatcher (below).
- **DLPack-only adapters without registration.** These are invisible to
  `torch.compile`; a graph break occurs at every call.
- **`torch.autograd.Function` per operator.** It provides no fake/meta
  registration and no device dispatch, and a backward is out of scope
  (the differentiable DSP work).

### Eager calls skip the dispatcher

A Python custom operator's dispatcher round trip costs ~18 µs on this
machine, against 3–4 µs for the same NumPy API call. The public functions
therefore call the registered kernel for the tensors' device directly when
that is equivalent:

- not compiling (`torch.compiler.is_compiling()`);
- no dispatch mode (FakeTensor, functionalisation) and no functorch
  transform active;
- only plain `torch.Tensor` inputs, none requiring grad.

Otherwise, including under `torch.compile` and for direct
`torch.ops.mddsp.*` calls, the call goes through the dispatcher. The
remaining Python overhead is 6–10 µs per call.

### CPU: memory stays where it is

- **Inputs.** `Tensor.detach().numpy()` gives a view of the tensor's
  storage. The batch-processing work layout rules decide whether mdDSP reads it in place
  (`would_copy`). Overlapping read-only rows, such as `Tensor.unfold` windows,
  are read in place.
- **Outputs, for operators whose NumPy function accepts `out=`** (filters,
  FFT): the output is allocated with `torch.empty` in mdDSP's result layout
  and written in place. PyTorch's CPU allocator reuses freed blocks, whereas
  a new NumPy array of the same size was first-touched on every call. That
  cost about 0.9 ms per 7.7 MB on the development machine, which made the
  NumPy-allocating path 2× slower for a large FFT.
- **Outputs, for the other operators:** the NumPy result is wrapped with
  `torch.from_numpy`, with no copy. The tensor keeps the array alive.
- **Copies happen only** for: a lazy conjugate or negative bit (resolved);
  float16 or integer input (computed in float32 or float64); layouts that
  `would_copy` reports. bfloat16 has no NumPy type and is rejected.

### CUDA: the caller's memory, the caller's stream

`cuda::FftPlan<T>::execute_device(in, out, batch, direction, norm,
workspace, stream)` is the new C++ entry point. It takes raw device pointers
and a `cudaStream_t`. It enqueues the existing kernels and returns without
synchronising. Before launching it checks:

- that the current device is the plan's device;
- that every buffer is device or managed memory of that device
  (`cudaPointerGetAttributes`);
- that the input, output and workspace ranges are pairwise disjoint.

The Python CUDA kernel:

- moves the transform axis last and makes it contiguous on the device
  (a device copy, when needed);
- allocates the output and the workspace with `torch.empty` on the tensor's
  device;
- passes `torch.cuda.current_stream(device).cuda_stream`.

Because the buffers come from PyTorch's caching allocator on that stream,
their memory is not reused before the kernels complete. This holds even if
the caller drops the input right after the call (tested).

PyTorch links its own CUDA runtime (12.8); mdDSP links CUDA 13.5. The two
runtimes keep separate "current device" state, but they share the driver's
primary context per device. Device pointers and stream handles are therefore
valid across them; this was verified by running mdDSP kernels on PyTorch
allocations and streams. Plans are cached per (length, precision, device)
and built under `cuda::DeviceGuard(device)`; each call sets the device the
same way.

### What is deliberately not done

- **No GPU kernels for other operations** (filters, STFT, mel). the design requirements
  excludes large new algorithm sets. The operators state that they are
  CPU-only.
- **No `out=` and no in-place variants in the PyTorch API.** These would
  need mutating schemas (`mutates_args`) and alias analysis. The NumPy API
  keeps `out=`.
- **No backward passes.** The differentiable DSP work preparation is in
  [AI integration](../../research/ai-integration.md).

## Consequences

- `import mddsp` does not import PyTorch (tested); `mddsp.torch` needs
  PyTorch ≥ 2.4 for `torch.library.custom_op`. Only 2.11 was tested.
- The first mdDSP operator call in a process costs ~0.8 s. PyTorch
  imports `torch._dynamo`, `sympy` and `torch.distributed` lazily on the
  first custom-operator dispatch (profiled). Later eager calls cost 6–10 µs
  more than the NumPy API, or ~18 µs through the dispatcher.
- CPU results are bit-identical to the NumPy API. CUDA `fft`/`ifft` results
  are bit-identical to the CPU FFT of the same build on the same machine
  (power-of-two lengths; tested on one RTX 5070 up to 2^22). CUDA
  `rfft`/`irfft` agree with the CPU real FFT within the FFT error bound
  (largest difference measured: 1.5e-5 in float32, 2.3e-14 in float64), not
  bit for bit.

## Status update (the differentiable DSP work)

Parts of the decision above describe the PyTorch integration work and no longer hold:

- **Autograd.** Operators listed in `mddsp.torch.DIFFERENTIABLE_OPERATORS`
  (`fft`, `ifft`, `rfft`, `irfft`, `stft`, `istft`, `fir_filter`,
  `convolve`, `correlate`) have analytic reverse-mode VJPs, registered with
  `register_autograd` and derived in
  [Differentiable DSP](../../mathematics/differentiable-dsp.md). The other
  operators keep a backward that raises. Forward mode (`torch.func.jvp`,
  `jacfwd`, `torch.autograd.forward_ad`) raises for every operator
  (the architecture review audit, M12). "No backward passes" under "What is deliberately
  not done" is therefore out of date.
- **CUDA kernels.** `fft`, `ifft`, `rfft` and `irfft` have CUDA kernels,
  for power-of-two lengths (`mddsp.torch.CUDA_OPERATORS`). `rfft` and
  `irfft` are compositions on the complex FFT (cropped, or
  Hermitian-extended), and the backward passes of the four run on the GPU.
  The CUDA kernels follow the CPU dtype rule: float32, float16 and complex64
  are computed as complex64, everything else as complex128.
- **`torch.compile`.** Verified only with `backend="aot_eager"`
  (`fullgraph=True`, including a backward pass). The default `inductor`
  backend failed on the development machine before reaching mdDSP code
  and is untested.
