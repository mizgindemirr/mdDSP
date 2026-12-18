# PyTorch interoperability

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-16. Design: [ADR-0019](../architecture/adr/0019-pytorch-integration.md).
User guide: [PyTorch integration](../guide/torch.md).
Environment, including what was installed for this review:
`docs/performance/data/phase8_environment.txt`.

The development machine:

- AMD Ryzen 9 7900 (12 cores, 24 threads), RTX 5070 (sm_120, driver
  610.88), Windows 11;
- MSVC 19.44 and CUDA 13.5;
- PyTorch 2.11.0+cu128, torchaudio 2.11.0, JAX 0.12.1 (CPU);
- GCC 14.2 (WinLibs, MinGW-w64).

## 1. Problems found

| # | Problem | Where found | Status |
|---|---|---|---|
| 1 | `sos_group<T, int S>` used a signed template parameter as an array bound and loop index (`-Wsign-conversion`) | independent review; GCC | fixed: `std::size_t S` |
| 2 | Exact root-of-unity symmetry relied on sin(fl(π/4)) == cos(fl(π/4)). Correctly rounded, they differ by one ulp (…746 vs …757). MSVC's CRT returns …757 for both; MinGW's libm rounds correctly, so three symmetry tests failed under GCC 14. | GCC 14 test run | fixed: √½ correctly rounded at the π/4 octant boundary; MSVC outputs unchanged (hash of FFT/DCT/window outputs) |
| 3 | GCC 14 `-Werror`: `-Wdangling-else` around a gtest assertion; `posix_memalign` used on MinGW in two benchmarks | GCC 14 build | fixed |
| 4 | `RowView`: public mutable fields bypassed the constructor's checks; no address-overflow check; a null pointer could be offset for zero-length rows | 3.2 audit | fixed: private members with accessors, overflow and null checks |
| 5 | `require_same_or_disjoint` recognised exact in-place use by address, stride and row count only: a shorter row length, or another element type over the same bytes, passed as "in place" | 3.2 audit | fixed: type, address, rows, length and stride must all match (tested) |
| 6 | Compiled batch functions called directly checked input/output overlap only for filters, convolution and resampling | 3.2 audit | fixed: all check |
| 7 | `DctPlan::forward` allocated two buffers per call (per frame in MFCC); `cepstral_coefficients` built a DCT plan per call (202 allocations per signal); `spectrogram` built window, STFT plan and buffers per signal (16 allocations) | 3.3 | fixed: `SpectrogramPlan`, `CepstralPlan`, DCT workspace (0 allocations) |
| 8 | The power spectrum used hypot(re, im)², 2.2 ms of a 4.5 ms spectrogram | 8.7 profiling | changed to re² + im² in double (§5) |
| 9 | `normalize_rms` summed squares in one latency-bound double chain | 8.7 benchmark | eight accumulators |
| 10 | New NumPy outputs are first-touched on every call: ~0.9 ms per 7.7 MB here. This doubled the time of a large FFT from Python compared with C++. | 8.7 profiling | `mddsp.torch` writes into PyTorch-allocated outputs where the kernel takes `out=` |
| 11 | The Python batch layer allocated a bool array of the output's size to compute a shape whenever `out=` was given | memory test | fixed |
| 12 | Empty arrays with arbitrary strides (views of empty tensors) were rejected by the compiled batch functions | test | fixed |
| 13 | `fft(x, axis=3)` on a 2-D array raised `IndexError` | test | fixed: `ValueError` |
| 14 | Custom-operator dispatch costs ~18 µs per call (against 3–4 µs for the NumPy call) | 8.7 benchmark | eager fast path: 6–10 µs |
| 15 | A the batch-processing work statement was wrong: "cepstral ≈ 1 % of MFCC time". That holds at n_fft 2048 with the old dense bank; at n_fft 512 it was 20–27 %. | 3.3 measurement | corrected here; optimised (item 7) |

## 2. Architecture decisions (summary of ADR-0019)

- **One mechanism.** Every operator is a `torch.library.custom_op` with:
  - a CPU kernel (zero-copy views into the batch-processing work batch layer);
  - a CUDA kernel only for the FFT family;
  - a fake kernel;
  - a backward that raises.

  Plain eager calls call the kernel directly; anything else goes through the
  dispatcher.
- **CUDA.** `cuda::FftPlan::execute_device` runs the existing kernels on
  foreign device memory and on the caller's stream, without
  synchronisation, after checking device, pointer kind and overlap.
  - PyTorch's CUDA 12.8 runtime and mdDSP's 13.5 runtime share the
    driver's primary context. This was verified by running mdDSP kernels on
    PyTorch allocations and streams.
  - Buffers come from PyTorch's caching allocator on the current stream.
- **Gradients.** None. A tensor that requires grad is an error, never a
  silent detach.
- **No new tensor type, no GPU versions of other algorithms, no autograd.**

## 3. Changed source files

| Area | Files |
|---|---|
| GCC / numerics | `src/filters/filter.cpp`, `src/transforms/transform_common.hpp`, `tests/unit/test_spectral.cpp`, `benchmarks/fft_benchmark.cpp`, `benchmarks/phase7_benchmark.cpp` |
| Row views | `include/mddsp/core/rows.hpp`, `include/mddsp/filters/filter_bank.hpp`, `python/bindings/batch.cpp`, `python/mddsp/_layout.py` |
| Workspaces | `include/mddsp/transforms/dct.hpp`, `src/transforms/dct.cpp`, `include/mddsp/audio/features.hpp`, `src/audio/features.cpp` |
| CUDA interop | `include/mddsp/backends/cuda.hpp`, `src/backends/cuda.cpp`, `python/bindings/module.cpp` |
| PyTorch module (new) | `python/mddsp/torch/{__init__,_ops,interoperability,transforms,filters,spectral,audio}.py` |
| NumPy API | `python/mddsp/{audio,transforms}.py` (`rms_scale`/`peak_scale`, axis validation) |
| Tests (new) | `tests/python/test_torch_integration.py` (115), `test_torch_numerics.py` (17), `test_torch_examples.py` (4); C++ `test_rows.cpp` (+4), `test_unit_root.cpp` (+1), `test_audio_adaptive.cpp` (+1) |
| Examples (new) | `examples/python/torch_{audio_classification,imu_classification,vibration_anomaly}.py` |
| Benchmarks | `benchmarks/python/phase8_torch_benchmark.py` (new), `benchmarks/phase7_benchmark.cpp`, `benchmarks/cuda_benchmark.cpp` |
| Packaging / docs | `pyproject.toml` (`torch` extra), ADR-0019, `guide/torch.md`, `guide/arrays.md`, `research/ai-integration.md`, `api/cpp.md`, README, CHANGELOG |

## 4. Supported PyTorch operators; CPU and CUDA

- **CPU, all operators:** `fft`, `ifft`, `rfft`, `irfft`, `stft`, `istft`,
  `sosfilt`, `lfilter`, `fir_filter`, `lowpass`, `highpass`, `bandpass`,
  `bandstop`, `convolve`, `correlate`, `resample_poly`, `welch`,
  `periodogram`, `csd`, `coherence`, `spectrogram`, `mel_spectrogram`,
  `mfcc`, `lfcc`, `power_to_db`, `normalize_peak`, `normalize_rms`.
- **dtypes:** float32 and float64, complex64 and complex128 for the FFT
  family; float16 and integers by conversion; bfloat16 rejected.
- **CUDA:** `fft`, `ifft` and `rfft`, at power-of-two lengths. Every other
  operator raises `NotImplementedError` on CUDA tensors; there is no silent
  CPU fallback.
- **Devices:** tested on one device. Multi-device code paths (plans per
  device, `DeviceGuard`) are untested.

## 5. Zero-copy verification

| Check | Result |
|---|---|
| `to_numpy(t).ctypes.data == t.data_ptr()`, strides preserved, for contiguous and strided tensors | pass |
| contiguous (64, 48000) float32 `sosfilt`: traced NumPy allocations during the call | < 1 % of the input (no input copy, output from PyTorch) |
| same data stored (48000, 64), `dim=0` | exactly one input copy (0.99–1.05 × input bytes) |
| `Tensor.unfold` overlapping windows | read in place (`data_ptr` equal, result bit-identical) |
| lifetimes: input view outlives the tensor; tensor keeps the NumPy result alive | pass |
| DLPack PyTorch → NumPy (non-zero offset, strided), NumPy → PyTorch, JAX → NumPy (read-only), NumPy → JAX | zero copy, pass; read-only memory never written |
| raw capsule passed to mdDSP; second consumption of a capsule | rejected / refused by the consumer |
| CUDA: mdDSP kernels on PyTorch memory and streams, input freed before the kernels finish | bit-identical results |

**Power spectrum change (item 8):**

- float32 spectrogram, mel and MFCC outputs are unchanged, checked bit for
  bit on 16 × 48000 signals.
- float64 changes by ≤ 1 ulp (spectrogram) and ≤ 4 ulp (mel).
- MFCC changes by ≤ 4.7 × 10⁻¹⁶ relative per frame. The largest ulp count
  is at a coefficient of −2.7 × 10⁻⁵, where the absolute change is
  7 × 10⁻¹⁶.

## 6. Numerical accuracy

The CPU operators are bit-identical to the NumPy API (115 integration
tests). CUDA FFT results are bit-identical to the CPU FFT. Against
independent implementations, with identical definitions:

| Comparison | Bound (derivation in `test_torch_numerics.py`) | Measured / bound |
|---|---|---|
| `fft` vs `torch.fft`, float32, n = 64, 1024, 65536 | 2 × log₂N·η (Higham Thm 24.2) | 0.022, 0.020, 0.017 |
| same, float64 | same | 0.027, 0.023, 0.017 |
| CUDA `fft` vs cuFFT (`torch.fft` on CUDA), n = 2¹⁸ | same | 0.022 |
| `stft` vs `torch.stft(center=False)` | FFT bound + windowing | 0.024 |
| `mel_spectrogram` vs torchaudio (zero padding, Slaney) | per-band relative | 0.103 |
| `mfcc` vs torchaudio (`norm="ortho"`, `top_db=80`) | per-frame dB error through the orthonormal DCT | 0.015 |
| `convolve` / `correlate` vs `conv1d` (k = 7, 64) | 2γ_K (abs ∗ abs) | within |
| `sosfilt`, `resample_poly`, `welch` vs SciPy, float64 | 1e-12 abs / 1e-10 rel | within |

Robotic workload consistency checks:

- `sosfilt` vs a torchaudio `lfilter` biquad cascade, float64: max abs
  difference 2.4 × 10⁻¹⁵.
- `welch` vs an equivalent PyTorch implementation: max relative difference
  3.0 × 10⁻⁷ (that implementation is float32; mdDSP accumulates in double).

## 7. Benchmarks

**Conditions.**

- Every run started after an idle guard: system CPU utilisation had to stay
  below 15 % for 60 s first.
- Recorded utilisation was 3–16 % for single-thread cases. Multithreaded
  ("mt") cases show 50–88 %; `GetSystemTimes` counts this process, so that
  figure is mostly the measured work itself.
- Times are p50 over 5–40 interleaved rounds.
- "1t" means `torch.set_num_threads(1)` and `workers=1`. "mt" means PyTorch's
  default 12 intra-op threads and `workers=-1` (24).
- GPU times are CUDA events around the call on device-resident tensors,
  after a 1.5 s clock warm-up. They include the operator's output and
  workspace allocation from the caching allocator.
- End-to-end GPU times are host to host, synchronised.
- Raw data is in `docs/performance/data/phase8_*`:
  - `run1_all`: audio;
  - `run2_dispatch_robotic`: dispatch overhead and robotic;
  - `run3_gpu`: GPU, with the corrected strided-layout case and fast-path
    code;
  - `cuda_kernel`: the C++ kernel-only comparison;
  - `cpp_allocations`.

### 7.1 Dispatch overhead (single signal, µs, p50)

| Call | NumPy API | `mddsp.torch` (eager) | through dispatcher | `torch.fft` |
|---|---|---|---|---|
| `sosfilt`, n = 64 | 4 | 16 | 22 | — |
| `sosfilt`, n = 1024 | 7 | 18 | 25 | — |
| `sosfilt`, n = 48000 | 131 | 145 | 153 | — |
| `fft` c64, n = 64 | 4 | 11 | — | 4 |
| `fft` c64, n = 1024 | 6 | 13 | — | 6 |

Before the eager fast path (run 1), the PyTorch path cost 28 µs at n = 64.

### 7.2 Workload A: audio, 16 kHz (ms per batch, p50)

STFT 512/160 with a periodic Hann window; mel 80 bands; MFCC 40
coefficients. torchaudio is configured with zero padding and Slaney scale
and normalisation, matching mdDSP's definitions.

| Clip, batch, threads | rfft: torch / mdDSP | STFT: torch / mdDSP | mel: torchaudio / mdDSP | MFCC: torchaudio / mdDSP |
|---|---|---|---|---|
| 3 s, 1, 1t | 0.74 / 0.28 | 0.10 / 0.26 | 0.56 / 0.54 | 0.67 / 0.76 |
| 3 s, 1, mt | 0.09 / 0.27 | 0.06 / 0.27 | 0.33 / 0.54 | 0.40 / 0.74 |
| 3 s, 32, 1t | 2.10 / 7.96 | 3.44 / 8.35 | 16.2 / 12.7 | 17.6 / 19.1 |
| 3 s, 32, mt | 0.88 / 8.93 | 1.25 / 2.32 | 4.57 / 2.61 | 5.41 / 3.78 |
| 3 s, 256, 1t | 16.8 / 63.6 | 30.1 / 67.2 | 136 / 100 | 152 / 151 |
| 3 s, 256, mt | 3.54 / 69.3 | 15.1 / 15.2 | 47.5 / 14.4 | 54.1 / 21.4 |
| 10 s, 1, mt | 0.19 / 1.10 | 0.09 / 1.07 | 0.57 / 1.59 | 0.75 / 2.22 |
| 10 s, 256, 1t | 61.1 / 260 | 100 / 227 | 465 / 336 | 519 / 505 |
| 10 s, 256, mt | 11.0 / 264 | 50.3 / 44.3 | 158 / 44.8 | 184 / 67.5 |

The mdDSP column is `mddsp.torch`; the NumPy API (`od_numpy` in the
data) is within ±5 % of it in every audio case. All 40 cases are in the
data.

**Where PyTorch is faster:**

- the FFT of batches:
  - 2.3–4.2× at batch ≥ 8 on one thread;
  - up to 25× multithreaded, because mdDSP's rfft has no `workers` and
    runs on one thread;
- STFT on one thread: 2.2–3.3×;
- batch-1 mel/MFCC with threads: 1.6–3.0×. torchaudio parallelises within
  one signal; mdDSP parallelises across signals.

**Where mdDSP is faster:**

- the FFT of a single 3 s or 10 s clip on one thread: 2.4–2.7×;
- mel at batch ≥ 32: 1.3–1.4× on one thread, 1.7–3.5× multithreaded;
- MFCC at batch ≥ 32, multithreaded: 1.4–2.7×;
- STFT at batch 256, multithreaded: roughly equal (0.99–1.14×).

**GPU-resident torchaudio, for reference** (CUDA events, ms; mdDSP has no
GPU STFT/mel/MFCC):

| Clip, batch | STFT | mel | MFCC | peak GPU memory, MFCC |
|---|---|---|---|---|
| 3 s, 32 | 0.077 | 0.22 | 0.35 | 62.5 MiB |
| 3 s, 256 | 0.93 | 2.65 | 2.87 | 502 MiB |
| 10 s, 256 | 3.10 | 8.80 | 10.5 | 1662 MiB |

### 7.3 Workload B: robotic sensors, 60 s, float32, (channels, samples) (ms, p50)

| Channels × rate, threads | low-pass: mdDSP / torchaudio biquad cascade | `normalize_rms`: mdDSP / torch | Welch (1 s segments): mdDSP / torch† |
|---|---|---|---|
| 6 × 100 Hz, 1t | 0.14 / 0.72 | 0.046 / 0.032 | 0.34 / 0.34 |
| 6 × 1000 Hz, 1t | 1.07 / 4.80 | 0.13 / 0.09 | 2.73 / 1.89 |
| 6 × 1000 Hz, mt | 0.32 / 2.96 | 0.14 / 0.10 | 0.83 / 0.60 |
| 32 × 100 Hz, mt | 0.17 / 1.36 | 0.13 / 0.07 | 0.29 / 0.54 |
| 32 × 1000 Hz, 1t | 5.11 / 36.4 | 0.51 / 0.38 | 14.4 / 13.5 |
| 32 × 1000 Hz, mt | 0.58 / 15.3 | 0.33 / 0.26 | 2.59 / 4.31 |

† "torch" is an equivalent Welch written with `unfold` and `torch.fft.rfft`
in float32: Hann window, 50 % overlap, mean removal, density scaling.
mdDSP accumulates in double; the two differ by ≤ 3.0 × 10⁻⁷ relative.
The torchaudio cascade, in float64, differs from mdDSP's `sosfilt` by
≤ 2.4 × 10⁻¹⁵.

- **Filtering:** mdDSP is 4.3–26× faster than torchaudio's `lfilter`.
- **Normalisation:** PyTorch's float32 normalisation is 1.3–2.6× faster
  than mdDSP's double-accumulated one.
- **Welch:** mixed, from 0.69× (6 × 1000 Hz, one thread) to 2.2× (9 ×
  100 Hz, multithreaded) relative to the PyTorch version.
- **Streaming 10 ms blocks** through `SosFilter(channels=C)`:
  - p50 2.7–5.2 µs and p99 3.1–7.4 µs for 6–32 channels;
  - torchaudio's `lfilter` has no state between calls, so it has no
    equivalent.

### 7.4 Workload C: GPU-resident batched FFT, complex64

| N × batch | mdDSP CUDA (event) | cuFFT via `torch.fft` (event) | strided layout: mdDSP / cuFFT | peak GPU memory: mdDSP / cuFFT | end to end: mdDSP / torch / transfers alone | CPU mt: mdDSP / torch |
|---|---|---|---|---|---|---|
| 2¹⁰ × 4096 | 0.151 | 0.085 | 0.292 / 0.112 | 32 / 32 MiB | 3.80 / 3.44 / 3.26 | 1.46 / 1.49 |
| 2¹⁴ × 1024 | 0.933 | 0.464 | 1.93 / 1.06 | 256 / 128 MiB | 15.0 / 14.1 / 13.5 | 7.95 / 9.04 |
| 2¹⁸ × 64 | 1.010 | 0.936 | 2.20 / 1.18 | 256 / 256 MiB | 15.3 / 14.4 / 13.4 | 61.0 / 17.1 |
| 2²⁰ × 16 | 1.281 | 1.004 | 2.38 / 1.71 | 256 / 256 MiB | 15.6 / 14.7 / 13.6 | 37.8 / 28.9 |

- **Kernel only** (C++ `cuda_benchmark kernel`, device buffers, no
  allocation): mdDSP / cuFFT = 1.00–2.01 for 2⁶ … 2²⁴ points (complex64).
- **Results:** mdDSP CUDA results are bit-identical to the CPU in every
  case.
- **End to end from host memory,** host-to-device and device-to-host
  transfers are 87–95 % of the time. A GPU path pays off only when the data
  already lives on the GPU.
- **Strided layout:** the transform axis strided ((n, batch) storage) costs
  mdDSP a device-side transposition copy, 1.9–2.2× the time.
- **Memory:** with more than one pass, mdDSP needs a workspace as large as
  the data. That doubles the peak memory at 2¹⁴ × 1024 (256 against
  128 MiB).
- **Two streams:** two independent 64 × 2¹⁶ batches take 0.51 ms on two
  streams and 0.52 ms on one. The kernels already fill the GPU; the
  operators run concurrently but gain nothing here.

### 7.5 Allocations per signal (C++, after the plan changes)

| Operation | Before (the batch-processing work) | Now |
|---|---|---|
| mel spectrogram row, allocating API | 16 | 15 |
| `SpectrogramPlan::execute` with workspace (used by the batch path) | — | **0** |
| cepstral row, allocating API | 202 | 13 |
| `CepstralPlan::execute` with workspace (used by the batch path) | — | **0** |
| `DctPlan::forward`, without / with workspace | 2 / — | 1 / **0** |
| `FilterBank::process` | 0 | 0 |

Effect of the plan changes on the batch path (128 × 48000, float32, one
thread, n_fft 512, measured at 0 % load before and after; outputs identical
bit for bit): mel 109 → 72 ms, MFCC 137 → 97 ms.

## 8. Tests

| Suite | Result |
|---|---|
| C++ MSVC Release | 227 passed, 1 skipped |
| C++ MSVC Debug | 229 passed, 1 skipped |
| C++ MSVC AddressSanitizer | 227 passed, 1 skipped, 0 reports |
| C++ **GCC 14.2 (MinGW-w64, Windows)**, `-DMDDSP_WARNINGS_AS_ERRORS=ON`, library + tests + benchmarks + examples | built without warnings; 220 passed, 8 skipped (7 CUDA tests: the GCC build has no CUDA, nvcc needs MSVC on Windows) |
| Python (NumPy API, PyTorch, DLPack/JAX, examples) | 804 passed, 2 skipped (one needs a build without CUDA, one needs two GPUs) |
| `torch.library.opcheck` (schema, FakeTensor, autograd registration) for 5 operators | pass |
| `torch.compile(fullgraph=True, backend="aot_eager")` | pass, bit-identical |
| `torch.compile` default (`inductor`) | **not verified**: fails on this machine for plain PyTorch code too (`UnicodeDecodeError` from the Turkish-locale MSVC toolchain) |
| Sphinx `-W` (including the new pages) | no warnings |

Failures during development, all fixed:

- the three GCC symmetry failures (item 2);
- a benchmark bug: `nn.Module.cuda()` moved the CPU transform in place;
- test expectations corrected against measurements: allocation peaks after
  the switch to PyTorch-allocated outputs; `welch` with a segment longer
  than the signal; first-call warm-up.

## 9. Not verified

- **GCC on Linux, Clang on Linux/macOS, ARM64, TSan/UBSan.** Configured in
  CI, never run. The GCC 14 result above is a Windows (MinGW-w64,
  UCRT/libm) result and does not cover glibc or libstdc++ on Linux.
- **Multiple CUDA devices.** One GPU available.
- **CUDA Compute Sanitizer.** Not part of the installed CUDA components; not
  installed, to stay within the approved installs.
- **PyTorch versions other than 2.11.** The extra allows ≥ 2.4.
- **`inductor`** (see §8). Linux PyTorch wheels.
- **External mel/MFCC references other than torchaudio.** librosa is not
  installed.
- **Real datasets in the examples.** Their signals are synthetic.

## 10. Remaining technical debt

1. CPU FFT speed: PyTorch (pocketfft) is faster for batched transforms.
   - rfft batches, one thread: 2.3–4.2× (§7);
   - multithreaded batches: our rfft has no `workers` and stays on one
     thread (up to 25×);
   - STFT, one thread: 2.2–3.3×.

   mdDSP is faster for a single clip on one thread (2.4–2.7×).

   The audit found the same against FFTW for small and mixed-radix sizes.
2. GPU: mdDSP's radix-2 FFT is 1.0–2.0× cuFFT's kernel time (the CPU and CUDA acceleration work;
   §7 here), and there are no GPU kernels for any other operation.
3. No `out=`/in-place variants in the PyTorch API, and no `workers` for
   `rfft`/`irfft`.
4. ~0.8 s first-call cost from PyTorch's lazy imports; 6–10 µs eager
   overhead per call.
5. Compute Sanitizer, multi-GPU and Linux runs are still missing.

## 11. Preparation for the differentiable DSP work (differentiable DSP)

- **Every operator already has an autograd registration slot**
  (`register_autograd`). The differentiable DSP work replaces the raising backward with real
  adjoints, operator by operator, and checks each with
  `torch.autograd.gradcheck`.
- **Adjoints:** the ones that need no new numerics are listed in
  [AI integration §5](../research/ai-integration.md):
  - FFT ↔ scaled inverse;
  - convolution ↔ correlation;
  - STFT ↔ windowed overlap-add;
  - filter bank ↔ its transpose;
  - DCT-II ↔ DCT-III.

  Recursive filters need the time-reversed adjoint recursion.
- **Plan objects to reuse in the backward:** `SpectrogramPlan`,
  `CepstralPlan` and the DCT workspace give the backward allocation-free
  building blocks.
- **Graph capture** (`torch.compile`, `aot_eager`) already traces the
  operators. AOTAutograd will pick up registered backwards without further
  changes.
- **The no-gradient policy** (error instead of silent detach) stays in force
  for every operator without a verified backward.
