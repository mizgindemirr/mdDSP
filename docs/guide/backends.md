# Threads, SIMD and CUDA

## Numerical agreement

In one build on one platform and C runtime, the scalar, AVX2
and AVX-512 kernels, any number of threads and, for power-of-two complex
FFTs, the CUDA backend produce the same bits for the FFT. The test suite
checks this with `memcmp` (ADR-0012 to ADR-0014). The choice of executor is
therefore only a choice of speed. The limits:

- Twiddle factors are computed with the host's `sin`/`cos` (after an exact
  octant reduction), and the GPU uses the host's tables. A build with
  another C runtime may differ in the last bits.
- The NEON kernels follow the scalar operation order; bit identity was
  tested on Linux AArch64 in CI.
- CUDA `rfft`/`irfft` in `mddsp.torch` are the complex FFT, cropped or
  Hermitian-extended. They agree with the CPU real FFT within the FFT error
  bound (largest difference measured: 1.5e-5 in float32, 2.3e-14 in
  float64), not bit for bit.
- CUDA was verified on Windows 11 x64 only (MSVC 19.44; one RTX 5070, up to
  2^22 points). MinGW-w64 builds have no CUDA backend.

## SIMD

**FFT.** The kernel is chosen when an `FftPlan` is constructed:
- `SimdLevel::automatic` uses AVX2 when the CPU supports it, NEON on
  AArch64, and scalar code otherwise;
- AVX-512 is used only when requested, because on the measured Zen 4 CPU it
  was not faster.
- The NEON kernels (`src/transforms/kernels_neon.cpp`) are selected
  automatically on AArch64 and tested in hosted ARM64 CI
  ([edge hardware](edge-hardware.md)).

**FIR.** `FirFilter` has an AVX2 kernel and a NEON kernel
(`src/filters/fir_kernels_neon.cpp`). There is no AVX-512 FIR
kernel: a request for `SimdLevel::avx512` uses the AVX2 kernel.

## Threads

C++:
- `ThreadPool pool(n)`;
- `plan.execute(in, out, dir, norm, pool)` for one large power-of-two
  transform ($N \ge 2^{15}$);
- `plan.execute_batch(in, out, dir, norm, pool)` for rows.

Python: `fft(x, workers=n)`, with `-1` for all hardware threads.

Measured on a 12-core CPU:
- single transforms scale up to about 4 threads;
- batches scale up to 12 threads.

See the [CPU measurements](../performance/cpu-and-cuda.md).

## CUDA

C++:

```cpp
mddsp::cuda::FftPlan<float> plan(1 << 20);
mddsp::cuda::Stream stream;
mddsp::cuda::DeviceBuffer<std::complex<float>> in(n), out(n), ws(plan.workspace_size(1));
in.upload(host_data, &stream);
plan.execute(in, out, 1, Direction::forward, Normalization::backward, ws, stream);
out.download(host_result, &stream);
stream.synchronize();
```

Python: `fft(x, backend="cuda")` copies to the GPU and back on every call.
The first CUDA call of a process also creates the CUDA context, which took
about 70 ms on the reference machine.

**Device memory of the host path.** These calls stage the data through
mdDSP's own stream-ordered memory pool, one per device. Up to 64 MiB of
freed memory per device stays mapped between calls, so small and medium
transforms do not map memory again on every call; the rest returns to the
system when the call ends. `mddsp.backends.cuda_cached_memory()` reports
the cached amount, and `mddsp.backends.cuda_release_memory()` (C++:
`cuda::release_host_path_cache()`) returns it. The device's default memory
pool, which PyTorch and other libraries may use, is not modified.

**When it pays.** Transfers cost 3–8× the kernel time. From host memory the
GPU pays off:
- from about $2^{16}$ points per row with pinned memory;
- from about $2^{20}$ points with ordinary NumPy arrays.

With data already on the device, the kernel is 8–29× faster than the best
CPU time for large transforms. See the [GPU measurements](../performance/cpu-and-cuda.md).

## Automatic choice

`fft(x, backend="auto")` uses `mddsp.tuning.fft_cost_model()`. That model
times every executor on this machine, once per process (about 3.5 s), and
picks the fastest prediction. To avoid repeating the calibration:

```python
model = dsp.tuning.calibrate()
open("mddsp-model.txt", "w").write(model.serialize())
# later, or in another process:
dsp.tuning.set_fft_cost_model(dsp.tuning.load_fft_cost_model(open("mddsp-model.txt").read()))
```
