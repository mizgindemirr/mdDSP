# PyTorch integration (`mddsp.torch`)

`mddsp.torch` runs mdDSP operators on PyTorch tensors. CPU tensors are
read directly by the compiled batch kernels when layout and dtype permit. CUDA tensors are processed
by mdDSP's GPU FFT on PyTorch's current stream. The design is described in
[ADR-0019](../architecture/adr/0019-pytorch-integration.md).

## Installation

```
pip install "mddsp[torch]"
```

- **Versions.** The `torch` extra requires PyTorch ≥ 2.4, the first version
  with `torch.library.custom_op`. **Only PyTorch 2.11.0 (CUDA 12.8 build)
  and torchaudio 2.11.0 were tested.**
- **Optional dependency.** PyTorch is not needed by `import mddsp`, and
  the NumPy and C++ APIs work without it.
- **CUDA operators** need mdDSP built with the CUDA backend
  (`docs/guide/backends.md`) and a PyTorch build with CUDA. They were tested
  on an RTX 5070 (sm_120) with driver 610.88.
- **Two CUDA runtimes.** PyTorch's CUDA runtime (12.8) and mdDSP's (13.5)
  coexist in the process. Both use the driver's primary context, so device
  memory and streams are shared.

## Supported operators

| Operator | CPU | CUDA | Gradient | Input → output |
|---|---|---|---|---|
| `fft`, `ifft` | any length | powers of two | input; 2nd order | real or complex (..., n) along `dim` → complex |
| `rfft` | any length | powers of two (see below) | input; 2nd order | real → complex (..., n//2+1) |
| `irfft` | any length | powers of two | input; 2nd order | complex → real (..., n) |
| `stft` | ✓ | — | signal and tensor window; 2nd order | real (..., n) → complex (..., frames, nperseg//2+1) |
| `istft` | ✓ | — | spectra (window: error) | complex (..., frames, bins) → real (..., n) |
| `fir_filter` (taps (M,) or per channel (C, M)) | ✓ | — | signal and taps; 2nd order | real (..., n) → (..., n) |
| `convolve`, `correlate` (1-D kernel) | ✓ | — | both inputs; 2nd order | (..., n) → (..., n+m−1 / n / \|n−m\|+1) |
| `sosfilt`, `lfilter`, `lowpass`, `highpass`, `bandpass`, `bandstop` | ✓ | — | — (error) | real (..., n) → (..., n) |
| `resample_poly` | ✓ | — | — (error) | (..., n) → (..., ceil(n·up/down)) |
| `welch`, `periodogram`, `csd`, `coherence` | ✓ | — | — (error) | returns `(frequencies, estimate)` |
| `spectrogram`, `mel_spectrogram`, `mfcc`, `lfcc` | ✓ | — | — (error) | (..., n) → (..., frames, bins / n_mels / n_coeffs) |
| `power_to_db`, `normalize_peak`, `normalize_rms` | ✓ | — | — (error) | same shape |

A differentiable mel or MFCC pipeline can be composed from differentiable
pieces: `stft` → `abs()**2` → a filter-bank matrix product → `log` →
orthonormal DCT, the last four in PyTorch.

Each operator is also reachable through the dispatcher, as
`torch.ops.mddsp.<name>` (for example `torch.ops.mddsp.fft`). The
definitions are those of the NumPy API (`mddsp.*`). The CPU results are
bit-identical to it.

- **Conventions.** Parameter names follow the NumPy API, except that the
  processing axis is `dim`, as in PyTorch. `workers=k` splits signals
  between k threads; `-1` uses all threads. **The positional order differs
  from the NumPy API** in several functions, so pass everything after the
  signal as keywords:
  - `fft(x, dim, norm, ...)` here, `mddsp.fft(x, norm, axis, ...)`; the
    same for `ifft`, `rfft`, and `irfft(x, n, dim, norm, ...)`;
  - `stft(x, nperseg, hop, window, dim, ...)` here,
    `mddsp.stft(x, window, nperseg, hop, axis, ...)`; `istft(z, hop,
    nperseg, window, ...)` here, `mddsp.istft(spectra, window, hop,
    nperseg, ...)`;
  - the filters have no `out=`, so `workers` is the parameter after `dim`
    here and after `out` in the NumPy API.
- **Argument checks.** Sizes such as `n`, `nperseg` or `hop` must be
  integers (`TypeError` otherwise); `irfft` with `n <= 0` raises
  `ValueError`; a signal argument that is not a tensor raises `TypeError`.
  `convolve`/`correlate` with `mode="valid"` and a kernel longer than the
  signal return |n−m|+1 samples, as the NumPy API does.
- **`stft` vs `torch.stft`.** mdDSP's `stft` uses mdDSP conventions: no
  padding, frames t·hop … t·hop+N, output (..., frames, bins).
  `torch.stft(..., center=False)` with the same window computes the same
  transform and returns (..., bins, frames).
- **`rfft` on CUDA** is the complex FFT of the input promoted to complex,
  cut to n//2+1 bins. It is bit-identical to `fft(x.to(complex))[..., :n//2+1]`
  on the CPU. It is not bit-identical to the CPU `rfft`, which uses a
  half-length packing algorithm. `irfft` on CUDA is the complex inverse FFT
  of the Hermitian-extended input. Both agree with the CPU real FFT within
  the FFT error bound (largest difference measured: 1.5e-5 in float32,
  2.3e-14 in float64).
- **Unsupported CUDA requests are errors, never silent CPU fallbacks.** For
  example, `rfft` of a (128, 48000) CUDA tensor raises `ValueError`,
  because 48000 is not a power of two. `mel_spectrogram` of a CUDA tensor
  raises `NotImplementedError`. Move data explicitly with `x.cpu()` if that
  is what you want.

```python
import torch
import mddsp.torch as dsp

signals = torch.randn(32, 6, 48000)
spectrum = dsp.fft(signals, dim=-1)                                 # (32, 6, 48000) complex64
features = dsp.mel_spectrogram(signals, sample_rate=16000, n_mels=128)   # (32, 6, 94, 128)

gpu = torch.randn(128, 32768, device="cuda")
half = dsp.rfft(gpu)                                                # (128, 16385) on the GPU
```

## Dtypes

The rules are those of the NumPy API ([Arrays](arrays.md)):

- float32 in, float32 out; complex64 for complex results;
- float64 in, float64 out;
- float16 is computed in float32 (one conversion copy);
- integers are computed in float64;
- bfloat16 is rejected (`TypeError`): NumPy has no such type, so convert
  explicitly with `x.float()`.

On CUDA the FFT family follows the CPU rule for the complex dtype:
float32, float16 and complex64 are computed as complex64, every other dtype
(float64, complex128, integers) as complex128. The conversion is a
device-side copy.

## Memory ownership and zero copy

- **CPU inputs** are read through `Tensor.detach().numpy()`, a view of the
  tensor's storage. mdDSP reads that memory in place whenever
  `mddsp.would_copy(x.numpy(), axis=dim)` is `False`. The tests check
  this with pointers and allocation tracing:
  - for a contiguous (64, 48000) input, the traced NumPy allocations during
    a filter call stay below 1 % of the input size;
  - for the same data stored (48000, 64) and filtered along `dim=0`, there
    is exactly one copy.
- **Overlapping windows** from `Tensor.unfold` are read without copying.
- **CPU outputs.** Filters and FFT write into a tensor that PyTorch
  allocated. The other operators return a tensor over the NumPy array
  mdDSP allocated, which the tensor keeps alive. mdDSP keeps no
  reference to any buffer after a call.
- **Copies are made** only for:
  - layouts that `would_copy` reports (the processing axis not contiguous,
    or rows that cannot be merged);
  - dtype conversion (float16, integers), including real input to `fft`
    and `ifft` on the CPU, which is promoted to complex in new memory;
  - tensors with a lazy conjugate or negative bit (`x.conj()` views),
    which are resolved;
  - on CUDA, a processing axis that is not contiguous and last, or real
    input to the FFT. These are device-side copies via
    `x.movedim(dim, -1).to(complex).contiguous()`; nothing goes to the
    host.
- **DLPack.** The NumPy API also accepts any CPU DLPack producer (PyTorch,
  JAX; tested) without copying.
  - Read-only producers (JAX) give read-only views, which are never used as
    `out=`.
  - A producer on a GPU raises `TypeError` rather than being copied to the
    host.
  - A raw DLPack capsule is rejected: pass the producer object, because a
    capsule may be consumed only once.
  - Results are NumPy arrays and export themselves with `__dlpack__`
    (`torch.from_dlpack`, `jax.numpy.from_dlpack`; tested).

## CUDA streams

mdDSP's CUDA operators enqueue their kernels on
`torch.cuda.current_stream(x.device)` and return without synchronising, as
PyTorch's own operators do:

- Work issued afterwards on the same stream is ordered after the FFT.
- Inside `with torch.cuda.stream(s):` the FFT runs on `s`.
- The usual PyTorch rules apply when a result is consumed on a different
  stream (`Stream.wait_stream`, `Tensor.record_stream`).
- The output and workspace come from PyTorch's caching allocator on the same
  stream. Their memory is therefore not handed out again before the kernels
  finish, even if the input tensor is dropped immediately after the call
  (tested).
- Each plan is bound to one device; plans are cached per device. Tensors
  on `cuda:1` use plans built on device 1. **Only one GPU was available, so
  multi-device execution is untested.**

## Gradients

The operators marked in the table have analytic backward passes.
They are derived in [Differentiable DSP](../mathematics/differentiable-dsp.md).
Every backward is a vector-Jacobian product computed with mdDSP
transforms, never a Jacobian matrix.

- **Computed with differentiable operators.** The backward passes use
  mdDSP operators and PyTorch tensor operations, never NumPy on detached
  data. They are therefore differentiable again: `gradgradcheck` passes for
  the FFT family, STFT, FIR and convolution.
- **Verified three ways** (`tests/python/test_torch_autograd.py`): adjoint
  identities with the complex inner product, finite differences
  (`gradcheck`), and gradients of `torch.fft`, `torch.stft` and `conv1d`.
- **Complex conventions** follow PyTorch's (conjugate Wirtinger, §1 of the
  derivation). Real input to `fft` gets a real gradient.
- **CUDA.** The backward of `fft`, `ifft`, `rfft` and `irfft` on CUDA runs on
  the GPU, using the same kernels as the forward.
- **Saved tensors.** Only what the requested gradients need is saved:
  - nothing for the FFT family;
  - the signal for the coefficient gradient of FIR, and for the window
    gradient of STFT;
  - the coefficients for the signal gradient of FIR.
- **Operators without a backward** (`sosfilt`, `lfilter`, the Butterworth
  helpers, `resample_poly`, the spectral estimators, mel/MFCC/LFCC,
  `power_to_db`, normalisation) raise `RuntimeError` when called with grad
  mode on and an input that requires grad. Use them under `torch.no_grad()`
  or on `x.detach()`; direct `torch.ops.mddsp.*` calls keep the graph, and
  their backward raises. The spectral estimators also raise for a window
  tensor that requires grad, and for a CUDA window.
- **Reverse mode only.** `torch.library.custom_op` has no forward-mode
  formula, so every operator raises `RuntimeError` for a forward-mode
  tangent (`torch.func.jvp`, `jacfwd`, `torch.autograd.forward_ad`). The
  JVPs derived in [Differentiable DSP](../mathematics/differentiable-dsp.md) are
  not implemented. `torch.func.grad`, `vjp` and `jacrev` raise inside
  PyTorch: its generated `autograd.Function` for custom operators does not
  support functorch transforms in 2.11. `torch.func.vmap` works, through
  PyTorch's per-sample fallback (slow, with a warning).
- **Default device and function modes.** Under `torch.set_default_device`
  or `with torch.device(...)`, and under any other `TorchFunctionMode`,
  calls go through the dispatcher instead of the eager fast path, and CPU
  kernels allocate their results on the CPU explicitly.
- **ISTFT near the signal edges.** The gradient scales with $1/w$ where only
  one frame covers a sample. For example, up to $2.7\times10^4$ for a
  512-point Hann window (§5 of the derivation); crop the edges from the
  loss if this matters.

## Learnable filters (`mddsp.torch.nn`)

```python
import torch
import mddsp.torch as dsp

x = torch.randn(16, 16000, requires_grad=True)
layer = dsp.nn.LearnableFIR(num_taps=63)           # free coefficients
y = layer(x)
y.square().mean().backward()                       # x.grad and layer.weight.grad
```

| Layer | Learned parameters | Constraint |
|---|---|---|
| `LearnableFIR(num_taps, channels=None, symmetric=False)` | M coefficients (per channel if `channels`) | `symmetric=True`: exact linear phase, ⌈M/2⌉ parameters |
| `LearnableLowpass(num_taps, sample_rate, cutoff)` | cutoff (and optionally gain) | f_min < cutoff < f_max < Nyquist (sigmoid) |
| `LearnableBandpass(num_taps, sample_rate, center, bandwidth)` | centre, bandwidth (and optionally gain) | edges in [f_min, f_max], bandwidth ≥ f_s/M, no edge swap |
| `LearnableFilterBank(n_filters, num_taps, sample_rate)` | centre, bandwidth, gain per filter | as above; input (..., n) → (..., n_filters, n) |

- **Coefficients.** The constrained layers compute their coefficients with
  mdDSP's window-method design (`firwin`), written with PyTorch operations
  so that it is differentiable. The tests check the coefficients against
  `firwin` to 1e-15.
- **Parametrisations.** The parametrisation choices (sigmoid, softplus, the
  bandwidth floor) are justified in §8 of the derivation.
- **Learnable IIR.** Learnable IIR filters are out of scope.
- **Saved state.** `LearnableLowpass`, `LearnableBandpass` and
  `LearnableFilterBank` store `sample_rate`, `f_min` and `f_max` in
  `state_dict` (extra state) and refuse to load a state saved with other
  values: the parameters are positions between f_min and f_max, so loading
  a state with a different sample rate would change the learned frequencies.
- **Forward pass of the filter bank.** The input is broadcast to the F
  filters without being copied; each filter reads the shared rows.

## `torch.compile`

- **Tested:** `torch.compile(..., fullgraph=True, backend="aot_eager")` on a
  pipeline of `sosfilt`, `mfcc` and `fft` traced without graph breaks and
  gave bit-identical results.
- **Not tested:** the default `inductor` backend failed on the development
  machine before reaching mdDSP code. Plain PyTorch code fails the same
  way: a `UnicodeDecodeError` from the Turkish-locale MSVC toolchain.
- **Operator registration:** `torch.library.opcheck` passes (schema,
  FakeTensor, autograd registration) for the operators exercised in the
  tests.

## Numerical validation

- **Against the NumPy API:** CPU results are compared bit for bit.
- **Against independent implementations:** results are compared against
  PyTorch, torchaudio and SciPy, with identical definitions and with bounds
  derived in `tests/python/test_torch_numerics.py`:

  | Comparison | Bound | Measured / bound |
  |---|---|---|
  | `fft` vs `torch.fft` (float32, float64; n = 64 … 65536) | 2 × Higham's radix-2 bound | 0.017–0.027 |
  | CUDA `fft` vs `torch.fft` on CUDA (cuFFT), n = 2¹⁸ | same | 0.022 |
  | `stft` vs `torch.stft(center=False)` | same + windowing | 0.024 |
  | `mel_spectrogram` vs torchaudio (`pad_mode="constant"`, Slaney) | per-band relative | 0.10 |
  | `mfcc` vs torchaudio (`norm="ortho"`, `top_db=80`) | per-frame dB error through the orthonormal DCT | 0.015 |
  | `convolve`/`correlate` vs `conv1d` | 2γ_K (abs·abs) componentwise; this bound holds for `method="direct"` only: the FFT method, which `"auto"` picks for long inputs, satisfies a normwise bound instead | within |
  | `sosfilt`, `resample_poly`, `welch` vs SciPy (float64) | 1e-12 abs / 1e-10 rel | within |

## Examples

These scripts in `examples/python/` run complete pipelines. Their signals
are **synthetic**, generated by the scripts; no dataset is downloaded.

- `torch_audio_classification.py`: high-pass → resample 48 → 16 kHz → STFT
  (spectral centroid) + MFCC → 1-D CNN.
- `torch_imu_classification.py`: 6-channel IMU at 100 Hz → low-pass →
  `unfold` windows (zero-copy) → RMS normalisation → Welch band powers → MLP.
  Also streaming inference with `SosFilter(channels=6)`.
- `torch_vibration_anomaly.py`: vibration frames → CUDA FFT band energies,
  Welch resonance energy, kurtosis and crest factor → autoencoder trained on
  healthy frames only.

The tasks are easy on purpose. The examples check that the DSP-to-model
path works end to end; they are not classifier benchmarks.

## Benchmark methodology

`benchmarks/python/phase8_torch_benchmark.py` compares:

- native PyTorch;
- torchaudio;
- the mdDSP NumPy API;
- `mddsp.torch` on the CPU;
- `mddsp.torch` on CUDA.

The measurement rules are:

- **Thread configurations** are stated per case: `1t` means
  `torch.set_num_threads(1)` and `workers=1`; `mt` means PyTorch's default
  thread count and `workers=-1`.
- **CPU variants** are timed in rotation. The system load during each case
  is recorded.
- **GPU kernel-side times** use CUDA events on device-resident tensors.
  End-to-end times run from host memory to a host result, synchronised.
- **Plans** are built in a warm-up call.
- **Memory:** GPU memory is `max_memory_allocated`. CPU memory is reported
  only for the NumPy paths (tracemalloc), because PyTorch's CPU allocator is
  not visible to it.

See the [PyTorch benchmarks](../performance/pytorch-interoperability.md) for results and conditions.

## Known limitations

- **CUDA:** only the FFT family (`fft`, `ifft`, `rfft`, `irfft`), at
  power-of-two lengths. On CUDA, `rfft` and `irfft` are built on the complex
  FFT and are slower than cuFFT's real transforms in the recorded measurements.
- **Gradients:** only for the operators marked in the table, and in
  reverse mode only (see Gradients).
- **API:** no `out=` or in-place variants in the PyTorch API.
- **First call:** ~0.8 s for PyTorch's lazy imports.
- **Dispatch overhead:** small eager calls pay 6–10 µs over the NumPy API,
  or ~18 µs through the dispatcher (`torch.ops.mddsp.*`, `torch.compile`).
  For a 64-sample `sosfilt` that is 13.6 µs against 3.6 µs.
- **Validation limits:** multi-device CUDA, `inductor` and PyTorch on macOS
  remain unverified (CI runs the PyTorch tests on Linux and Windows).
  The CUDA measurements cited here are from Windows.
- **CUDA Compute Sanitizer** (2026.4.0) could not
  check any kernel. On Windows it needs the WDDM debugger interface, a
  system-wide setting (`HKLM`, administrator) that was not changed.
