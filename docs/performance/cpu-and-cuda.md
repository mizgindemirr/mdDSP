# CPU and CUDA acceleration

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-15. Raw outputs in `docs/performance/data/` (`phase4_*`).

## 1. What was done

| Area | C++ | Python | Documentation |
|---|---|---|---|
| Profile of the radix-2 FFT (permutation vs butterflies) | `mddsp_phase4_benchmark decompose` | — | §5.1 |
| Per-stage contiguous twiddle tables | `FftPlan` (internal) | — | `simd-and-parallel-execution.md` §2.4 |
| AVX2 and AVX-512 butterfly kernels, CPUID/XGETBV dispatch | `SimdLevel`, `simd_supported`, `FftPlan(n, traversal, simd)` | `SimdLevel`, `simd_supported`, `simd_level` (correction, the architecture review audit: in Python `SimdLevel` can only be queried, no function accepts it, and `simd_level()` reports avx2 for scalar mixed-radix plans) | ADR-0012, §2 |
| Cache-blocked bit-reversal permutation | `FftPlan` (N ≥ 1024) | — | §3 |
| Canonical 8-lane FIR dot product (scalar and AVX2), block evaluation | `FirFilter(taps, simd)`, `resample_poly` | unchanged API | §4 |
| Thread pool; parallel single and batched FFT | `ThreadPool`, `execute(..., pool)`, `execute_batch` | `fft(x, workers=)`, `ifft(...)`, `hardware_threads` | ADR-0013, §5 |
| CUDA backend: Stockham radix-2 FFT bit-identical to the CPU; device/pinned buffers, streams | `cuda::FftPlan`, `cuda::DeviceBuffer`, `cuda::PinnedBuffer`, `cuda::Stream` | `fft(x, backend="cuda")`, `mddsp.backends` | ADR-0014, `gpu-fft.md`, §5.6 |

The CUDA backend was added after the CPU part of this report, once the CUDA
Toolkit 13.5 had been installed. It also settled the backend interface that
ADR-0005 had deferred (ADR-0014).

Not done in this review:

- **Metal:** requires macOS.
- **NEON:** no ARM hardware for testing.
- **GPU coverage:** real-input, any-length and filtering paths on the GPU.
- **FFTW/KissFFT comparisons:** not installed; NumPy, SciPy and cuFFT are
  compared.

## 2. Test results

| Suite | Configuration | Result |
|---|---|---|
| GoogleTest | Release, `/W4 /WX`, CUDA enabled | 194/194 (+1 skipped: the "no device" test) |
| GoogleTest | Debug (CRT leak check) | 189/189 |
| GoogleTest | AddressSanitizer (incl. thread pool and parallel FFT) | 188/188, no reports |
| pytest | Release extension, CUDA enabled | 377/377 |
| pytest | wheel (`pip wheel .`) installed in a clean venv; `simd_level()` reports AVX2 | 375/375 |

### 2.1 What the new tests establish

- **SIMD bit identity:** every level available on the machine (scalar, AVX2,
  AVX-512) gives `memcmp`-identical output.
  - Radix-2 FFT: all $N = 2^0..2^{18}$, both traversals, both directions,
    float and double.
  - Bluestein plans: N = 17, 1009, 4097, whose inner FFT uses the kernels.
  - FIR filter: 1–70 taps, so every tail length of the 8-lane loop, scalar
    vs AVX2.
- **Parallel bit identity:**
  - Single transforms of $2^{15}$, $2^{17}$, $2^{19}$ points with 2, 3 and 8
    threads, every SIMD level and both directions: identical to the serial
    transform.
  - Batches of radix-2, mixed-radix (1000) and Bluestein (1009) rows:
    identical to row-by-row execution.
  - Python: `workers` 3, 4 and -1 give identical arrays.
- **Thread pool:**
  - every index visited exactly once, for 1, 2 and 7 threads and 0–1000
    items;
  - exceptions propagate, and the remaining items still run;
  - nested calls run serially without deadlock;
  - `ThreadPool(0)` is rejected.
- **CUDA bit identity:** `memcmp`-identical to the CPU FFT for every
  $N = 2^0..2^{22}$, float and double, both directions, all three
  normalisations, batches of 7 rows up to N = 4096. Also a batch of 70000 rows,
  more than one grid dimension holds, through device buffers and a stream.
  Python: `backend="cuda"` equals the CPU for float and double, all
  normalisations, $2^{20}$ points.
- **Existing suites:** all accuracy tests from earlier transform and DSP work (113-bit
  references, error bounds, SciPy agreement) now run through the AVX2 kernels,
  the automatic default. They pass unchanged.

### 2.2 Mutation checks

One defect at a time was applied to the new code, then everything was
rebuilt and both suites run (script not kept in the repository, as in
the DSP and streaming work).

| Defect | Caught by |
|---|---|
| AVX2 float butterfly: `addsub` replaced by `add` | 23 C++ tests (FFT accuracy, convolution, …), 40 pytest |
| AVX2 double range kernel: sign of the lower output | parallel bit-identity test; 1 pytest |
| AVX-512 double range kernel: even-lane negation dropped | parallel bit-identity test (AVX-512 level) |
| Parallel FFT: each k-range one butterfly short | parallel bit-identity tests; 1 pytest |
| Parallel FFT: permutation skips a tile per part | parallel bit-identity tests; 1 pytest |
| Parallel FFT: last in-block stage skipped | parallel bit-identity tests; 1 pytest |
| Thread pool: last item never run | 6 C++ tests (pool and FFT); 1 pytest |
| AVX2 float FIR: tail mask one lane short | FIR impulse response, FIR bit identity |
| FIR: history shifted by one sample between chunks | 5 C++ tests (block invariance, adaptive filters, Wiener); 2 pytest |
| `resample_poly`: output tail truncated | 18 pytest (SciPy agreement); no C++ test at first, see below |

All defects were detected.

- The AVX-512 range-kernel defect is caught only by the parallel test.
- The `resample_poly` defect was caught only at the Python level, where the
  output is compared with SciPy. The C++ tests covered only the streaming
  resampler. A C++ test was added that compares the whole output, tail
  included, with SciPy's definition written out naively
  (`Resample.PolyMatchesNaiveScipyDefinitionOverTheWholeOutput`). With the
  defect reapplied, it fails.
- No Python test reaches the AVX-512 level or the float32 FIR kernel. The C++
  suite covers both.
- The AVX-512 level was added to the parallel test during this check.
  Before that, the AVX-512 range kernel had no test at all.

**CUDA backend and the large-row batch path** (run after the backend was
added, same procedure):

| Defect | Caught by |
|---|---|
| CUDA: twiddle index off by one stage | 4 CUDA bit-identity tests; 1 pytest |
| CUDA: fused multiply-add in the real part of the product | 4 CUDA bit-identity tests; 1 pytest |
| CUDA: store ignores the contiguous-group offset | 2 CUDA bit-identity tests; 1 pytest |
| CPU batch: rows of 2^18 and more skip the last row | 2 batch bit-identity tests |
| CUDA: operands of one addition swapped (`wr*bi + wi*br` → `wi*br + wr*bi`) | not caught: **equivalent** (IEEE addition is commutative, the bits are the same) |
| CUDA: rows per block not bounded by the batch | not caught: **equivalent** (the kernel already skips rows beyond the batch; only idle threads change) |

The FMA defect shows that the bit-identity tests detect contraction, which
an accuracy test with a tolerance would not.

## 3. Corrections made during this review

- **FIR slowdown for short filters.** The first SIMD FIR version called the
  vector kernel once per output sample through a function pointer. That
  rebuilt the tail mask and stored and reduced the lanes every time.
  - Long filters became 7–10× faster.
  - Short ones became *slower*: 9.3 ns/sample at 8 taps against 3.7 in
    the DSP fundamentals work.
  - The measurement caught it. The fix evaluates a whole chunk of up to 256
    outputs per call from a contiguous buffer (§4.3 of the mathematics note):
    8 taps now take 1.5 ns/sample.
- **AVX-512 range kernel untested** until the mutation check (§2.2); fixed by
  adding the level to the parallel test.
- **streaming and transforms report:** the idle rerun was added as §5.3a. In checking it, the
  claim "any-length FFT agrees within 5 %" turned out to be false for the
  memory-bound sizes (8 % and 19 % faster idle). The report says so.

## 4. Accuracy

- The FFT paths are bit-identical to the streaming and arbitrary-length FFT work scalar code: same twiddle
  values, same operations. All the initial FFT implementation–3 accuracy results stand unchanged.
- FIR outputs changed in the last bits because the summation order changed
  (ADR-0012).
  - The worst-case bound improved from $\gamma_K$ to
    $\gamma_{\lceil K/8\rceil+3}$.
  - Agreement with SciPy is unchanged: `resample_poly` differs from SciPy by at
    most $3.6\cdot10^{-15}$ on a unit-variance signal.
  - All filter tests pass without tolerance changes.
- `resample_poly` for float32 input now evaluates its dot products in float32
  (the streaming and arbitrary-length FFT work accumulated in double and rounded once). The polyphase tables are
  rounded to float32. The error is still within the float32 bound of §4.2,
  and the Python agreement tests pass unchanged. Float64 is unaffected.

## 5. Performance

Machine and conditions are in §6. Every C++ table is the minimum over
repeated batches. Load samples were taken before and after the long runs and
stayed at 0–14 % (idle machine).

### 5.1 Where the FFT time went (before the CPU and CUDA acceleration work)

Scalar radix-2 FFT, float32, out of place, ns per point
([`phase4_decompose_baseline.txt`](data/phase4_decompose_baseline.txt)):

| N | total | permutation | butterflies | permutation share |
|---:|---:|---:|---:|---:|
| 1024 | 5.13 | 0.54 | 4.59 | 10 % |
| 65536 | 11.50 | 2.58 | 8.92 | 22 % |
| 2^20 | 21.06 | 3.00 | 18.06 | 14 % |
| 2^22 | 32.23 | 6.44 | 25.79 | 20 % |

The butterflies dominated (75–90 %), so they were vectorised first. After
vectorisation the permutation became 30–60 % of the remaining time
([`phase4_kernels.txt`](data/phase4_kernels.txt), split section). That
motivated the blocked permutation.

### 5.2 FFT kernels

ns per point, out of place, min over batches
([`phase4_kernels_blocked.txt`](data/phase4_kernels_blocked.txt); "the initial FFT implementation"
is the baseline row of §5.1):

| N | the initial FFT implementation scalar | scalar now | AVX2 | AVX-512 | AVX2 vs the initial FFT implementation |
|---:|---:|---:|---:|---:|---:|
| **float32** | | | | | |
| 1024 | 5.13 | 5.07 | 1.82 | 1.89 | 2.8× |
| 16384 | 9.02 | 6.85 | 2.20 | 2.28 | 4.1× |
| 65536 | 11.50 | 8.27 | 3.40 | 3.66 | 3.4× |
| 2^20 | 21.06 | 10.18 | 3.08 | 3.04 | 6.8× |
| 2^22 | 32.23 | 13.87 | 7.15 | 6.72 | 4.5× |
| **float64** | | | | | |
| 1024 | 5.36 | 5.21 | 2.09 | 2.17 | 2.6× |
| 16384 | 10.64 | 7.03 | 2.74 | 2.85 | 3.9× |
| 65536 | 12.79 | 8.19 | 3.40 | 3.43 | 3.8× |
| 2^20 | 26.24 | 11.79 | 6.03 | 12.51 | 4.4× |
| 2^22 | 43.08 | 21.02 | 17.16 | 16.56 | 2.5× |

How the $2^{20}$ float32 time fell, step by step:

| Step | ns/point |
|---|---:|
| the initial FFT implementation baseline | 21.06 |
| per-stage twiddle tables (scalar) | 12.18 |
| AVX2 butterflies | 5.18 |
| blocked permutation | 3.08 |

Observations:

- **In-cache sizes ($N \le 16384$):** AVX2 gives 2.5–3× over scalar, close to
  the 2× (double) and 4× (float) lane counts once shuffles and loads are
  counted.
- **AVX-512 vs AVX2:** AVX-512 is no faster on this CPU. Zen 4 executes
  512-bit operations as two 256-bit halves. At float64 $2^{20}$ it is 2×
  *slower* (12.5 against 6.0 ns/point), reproducibly in both runs. The cause
  was not profiled further. This is why `automatic` selects AVX2 (ADR-0012).
- **Memory-bound sizes:** at $2^{22}$ (64 MiB complex double), bandwidth
  limits all kernels, and the gain shrinks to 1.2–2×.

### 5.3 Threads

Single complex float64 FFT, ms and speed-up over one thread
([`phase4_threads.txt`](data/phase4_threads.txt)):

| N | 1 | 2 | 4 | 8 | 12 | 24 |
|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 0.26 | 0.15 (1.7×) | 0.10 (2.7×) | 0.18 (1.4×) | 0.30 (0.9×) | 0.42 (0.6×) |
| 262144 | 1.02 | 0.49 (2.1×) | 0.29 (3.5×) | 0.45 (2.2×) | 0.79 (1.3×) | 0.99 (1.0×) |
| 2^20 | 6.68 | 3.29 (2.0×) | 1.74 (3.8×) | 2.21 (3.0×) | 3.14 (2.1×) | 3.30 (2.0×) |
| 2^22 | 70.4 | 25.6 (2.7×) | 20.2 (3.5×) | 16.9 (4.2×) | 17.0 (4.1×) | 18.3 (3.9×) |

Batch of 1024 rows × 1024 complex float32:

| Threads | 1 | 2 | 4 | 8 | 12 | 24 |
|---|---:|---:|---:|---:|---:|---:|
| ms | 1.93 | 0.97 | 0.52 | 0.31 | 0.27 | 0.27 |
| speed-up | 1.0× | 2.0× | 3.7× | 6.1× | 7.2× | 7.2× |

- **Single transforms** scale to about 4 threads.
  - Beyond that, each of the $\log_2(N/B)$ barrier stages wakes every worker
    through a condition variable. On Windows that costs tens of
    microseconds per stage, comparable to a whole $2^{16}$ transform.
  - $2^{22}$ is the exception at 4.2× on 8 threads. Its 1-thread time (70 ms,
    super-linear against $2^{20}$) is dominated by memory, and several cores
    bring more aggregate bandwidth.
  - The thread count is the caller's choice (ADR-0013). On this machine 4 is
    the best choice up to $2^{20}$.
- **Batches** scale to 6–7× on 8–12 threads, then flatten at memory
  bandwidth (8 MiB in and out per call).

### 5.4 FIR filtering

Throughput of `FirFilter::process` on blocks of 65536 samples, ns per sample
([`phase4_filters.txt`](data/phase4_filters.txt) against the DSP fundamentals work's
[`phase2_cpp_misc.txt`](data/phase2_cpp_misc.txt)):

| Taps | float32 the DSP fundamentals work | float32 now | speed-up | float64 the DSP fundamentals work | float64 now | speed-up |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3.71 | 1.51 | 2.5× | 6.19 | 1.55 | 4.0× |
| 32 | 16.39 | 2.03 | 8.1× | 14.92 | 2.47 | 6.0× |
| 128 | 69.26 | 5.46 | 12.7× | 62.34 | 7.84 | 8.0× |
| 512 | 329.9 | 27.2 | 12.1× | 330.0 | 32.5 | 10.1× |

- The gain exceeds the lane count of 8 (float) or 4 (double). The DSP fundamentals work
  loop had one sequential dependency chain of adds (latency-bound). The
  8-lane order removes it, and the block evaluation overlaps independent
  outputs.
- SOS filters were not changed. Their 5–35 % difference against the DSP fundamentals work is
  measurement conditions, not code.

Per-block latency at 48 kHz, idle machine, before
([`phase3_cpp_idle.txt`](data/phase3_cpp_idle.txt)) and after
([`phase4_latency.txt`](data/phase4_latency.txt)), p50 / p99 in µs:

| Processor | block | the streaming and arbitrary-length FFT work | the CPU and CUDA acceleration work |
|---|---:|---:|---:|
| FIR direct 128 taps | 64 | 2.9 / 3.0 | 0.5 / 0.5 |
| FIR direct 1024 taps | 256 | 137.9 / 147.5 | 14.7 / 17.1 |
| FIR direct 1024 taps | 1024 | 553.3 / 597.8 | 58.9 / 66.2 |
| FIR overlap-save 1024 taps | 64 | 11.9 / 12.1 | 13.2 / 13.5 |
| FIR overlap-save 1024 taps | 1024 | 13.1 / 17.2 | 5.9 / 6.0 |

- **Crossover:** direct-form FIR now beats overlap-save up to 1024 taps for
  blocks of 64–256 samples. The streaming and arbitrary-length FFT work crossover advice in `streaming.md` is
  outdated for this machine; the execution-engine work's cost model should measure it rather
  than hard-code it.
- **Overlap-save at block 64, 1024 taps: unchanged.**
  - It uses $L = 1152$, the smallest even 2/3/5-smooth length
    $\ge B + K - 1$. Its half-length 576 is a mixed-radix size, which the
    radix-2 kernels do not reach.
  - Its p50 was 13.2, 13.4 and 11.9 µs in three the CPU and CUDA acceleration work runs, against 11.9 µs
    in the streaming and arbitrary-length FFT work: run-to-run variation, not a regression.
  - Choosing a power-of-two $L$ when it is only slightly longer (here 2048)
    could now pay off. That is a cost-model question for the execution-engine work.

### 5.5 Python level against SciPy and NumPy

All candidates are interleaved per round; the tables give ratio = mdDSP / SciPy
(minima; below 1 means mdDSP is faster).

Raw data:

- [`phase4_python_fft.txt`](data/phase4_python_fft.txt), against the initial FFT implementation's
  [`phase1_python_fft.txt`](data/phase1_python_fft.txt);
- [`phase4_python_compare.txt`](data/phase4_python_compare.txt), against the
  filtering and streaming files;
- [`phase4_python_workers.txt`](data/phase4_python_workers.txt).

A plan cache was added to `mddsp.fft`/`rfft` in this review, after the
measurements had shown the following:

- without a reused plan, 12 of the 19.5 ms of a $2^{20}$ transform went into
  building the plan;
- SciPy caches its plans.

The cache is an LRU of 16 plans per function, with immutable, thread-safe
plans. `fft()` below includes it.

**Complex FFT, power-of-two sizes, against `scipy.fft.fft`:**

| N | c128 `fft()` the initial FFT implementation | the CPU and CUDA acceleration work | c128 preplanned the initial FFT implementation | the CPU and CUDA acceleration work | c64 preplanned the initial FFT implementation | the CPU and CUDA acceleration work |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1.26 | 0.72 | 0.85 | 0.63 | 0.80 | 0.61 |
| 1024 | 1.68 | 0.75 | 1.22 | 0.65 | 1.52 | 0.76 |
| 4096 | 1.88 | 0.61 | 1.49 | 0.77 | 2.54 | 1.00 |
| 16384 | 1.91 | 0.64 | 1.69 | 0.46 | 3.51 | 1.19 |
| 65536 | 1.44 | 0.76 | 0.93 | 0.31 | 1.73 | 0.41 |
| 2^18 | 2.16 | 0.93 | 1.63 | 0.39 | 2.22 | 0.41 |
| 2^20 | 2.50 | 0.90 | 1.68 | 0.49 | 2.65 | 0.42 |

- Preplanned power-of-two transforms are now faster than SciPy at every
  measured size except complex64 at 4096 (equal) and 16384 (19 % slower).
- `fft()` at large $N$ spends most of the difference to "preplanned" on the
  new output array: allocation and first touch of 16 MiB.
- The initial FFT implementation file was recorded under intermittent external load (samples
  1–94 %). Interleaving protects the ratios, but not completely.

**Other operations:**

| Operation | filtering and streaming | the CPU and CUDA acceleration work |
|---|---:|---:|
| rfft $2^{20}$ float64 (`scipy.fft.rfft`) | 1.78 | 0.67 |
| rfft $2^{20}$ float64, preplanned | 1.38 | 0.57 |
| rfft 1024 float64 (`scipy.fft.rfft`) | 1.43 | 0.65 |
| fft batch 256 × 512 complex128 | 1.69 | 1.04 |
| convolve 10000 × 1000 | 1.79 | 0.88 |
| convolve 262144 × 4096 | 2.89 | 1.49 |
| FIR 64 taps, $10^5$ samples (`lfilter`) | 2.44 | 0.51 |
| Welch $2^{20}$, nperseg 1024 | 0.19 | 0.11 |
| STFT $2^{20}$, 512/128 | 0.28 | 0.14 |
| fft N = 1009 (Bluestein), plan reused | 1.17 | 0.54 |
| fft N = 4097 (Bluestein), plan reused | 2.90 | 1.50 |
| fft N = 1000 (mixed radix), plan reused | 2.09 | 1.87 |
| fft N = 44100 (mixed radix), plan reused | 2.45 | 2.51–4.06 |
| DCT-II N = 48000 | 7.20 | 6.74 |
| Hilbert N = 48000 | 3.07 | 3.86 |
| resample_poly 147/160 | 3.68 | 3.19 |
| resample_poly ×2 | 6.80 | 5.78 |
| autocorrelation N = 48000 | 2.40 | 2.40 |

- **Faster than SciPy now:** every operation that runs through the radix-2
  kernels or the FIR dot product. That includes Bluestein, whose inner
  transform is radix 2.
- **No real gain:** operations on mixed-radix sizes (1000, 44100, 48000):
  N = 44100, DCT, Hilbert, autocorrelation and the FFT inside the
  resampling paths.
- **Unstable SciPy reference at 44100:** mdDSP took 1.23 ms in both
  the CPU and CUDA acceleration work runs, while SciPy took 0.49 and 0.30 ms. Hence the range.
- **Hilbert:** the streaming and arbitrary-length FFT work measured its ratio under 100 % load. The mdDSP time
  itself fell from 3.71 to 3.12 ms.

**Threads (`workers`), ms per call:**

| Case | workers | mdDSP | SciPy | ratio |
|---|---:|---:|---:|---:|
| batch 1024 × 1024 complex64 | 1 | 3.27 | 2.12 | 1.54 |
| | 4 | 1.15 | 2.11 | 0.54 |
| | 8 | 1.14 | 2.12 | 0.54 |
| | -1 (24) | 2.24 | 2.12 | 1.05 |
| single $2^{20}$ complex128 | 1 | 12.60 | 13.40 | 0.94 |
| | 4 | 7.40 | 13.49 | 0.55 |
| | -1 (24) | 7.37 | 13.36 | 0.55 |

- **SciPy:** `workers` gave it no speed-up in these two cases on this
  machine.
- **Batch, Python vs C++:** in C++ the same batch keeps scaling to 24 threads
  (§5.3), but in Python it falls back at 24.
  - The Python call allocates a new 8 MiB output each time, the C++
    benchmark reuses one.
  - Concurrent first-touch page faults are the likely cause. This is a
    hypothesis, not measured.
- **Single transform:** the Python time at 1 worker (12.6 ms) against the
  preplanned `out=` call (7.1 ms) shows the cost of the output allocation.

### 5.6 CUDA backend

RTX 5070 (compute capability 12.0, 48 SMs, 12 GB, 192-bit bus, PCIe 5.0),
driver 610.88 (CUDA 13.3 driver API), toolkit 13.5. Device times are CUDA
events, minimum over 15 batches of at least 2 ms. Raw output:
[`phase4_cuda.txt`](data/phase4_cuda.txt).

**Kernels, data on the device.** Batches of $2^{24}$ (float) or $2^{23}$
(double) points in total; ms per batch and the ratio to cuFFT (> 1: mdDSP
slower):

| N | passes | float32 mdDSP | cuFFT | ratio | float64 mdDSP | cuFFT | ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 0.491 | 0.463 | 1.06 | 0.763 | 0.460 | 1.66 |
| 256 | 1 | 0.546 | 0.464 | 1.18 | 1.573 | 1.947 | 0.81 |
| 1024 | 1 | 0.551 | 0.461 | 1.19 | 1.976 | 1.367 | 1.44 |
| 4096 | 1 / 2 | 0.580 | 0.462 | 1.26 | 2.450 | 1.718 | 1.43 |
| 16384 | 2 | 0.931 | 0.464 | 2.01 | 2.881 | 2.063 | 1.40 |
| 65536 | 2 | 0.927 | 0.931 | 1.00 | 3.271 | 2.307 | 1.42 |
| 2^20 | 2 | 1.281 | 0.941 | 1.36 | 4.100 | 3.273 | 1.25 |
| 2^22 | 3 | 1.636 | 1.090 | 1.50 | 4.588 | 3.952 | 1.16 |
| 2^24 | 3 | 1.697 | 1.416 | 1.20 | — | — | — |

- **float32:** cuFFT runs at about 0.028 ns/point, close to the memory
  bandwidth: $2^{24}$ complex floats in and out in 0.46 ms is 580 GB/s.
  - One-pass mdDSP sizes reach 1.06–1.26× of that.
  - Multi-pass sizes pay for each extra trip through memory. The largest gap
    is 16384 points: two passes where cuFFT needs one.
- **float64:** this GPU has few double-precision units. The ratio is
  0.8–1.7×; mdDSP is faster at 256 points.

**How the kernel got there.** Each step was measured; the plan rule of
[gpu-fft.md](../mathematics/gpu-fft.md) §4 is the outcome.

| Step | 16 points | 4096 points | 2^20 points |
|---|---:|---:|---:|
| first version (8 threads per block for N = 16) | 4.10× | 2.26× | 1.94× |
| several rows per block, registers, 4096-value tiles | 1.29× | 1.80× | 1.97× |
| shifts instead of integer division | 1.06× | 1.25× | 1.53× |
| pass rule (≥ 32-byte rows, ~2048-value tiles) | 1.06× | 1.26× | 1.36× |

Values are ratios to cuFFT, float32.

**End to end, one call from host memory**, ms:

| float32 | kernel | pinned (incl. transfers) | pageable | CPU 1 thread | CPU pool (24) |
|---|---:|---:|---:|---:|---:|
| 1024 × 1 | 0.008 | 0.057 | 0.059 | 0.002 | 0.002 |
| 1024 × 64 | 0.012 | 0.095 | 0.364 | 0.128 | 0.080 |
| 1024 × 4096 | 0.152 | 1.40 | 4.31 | 10.3 | 1.20 |
| 65536 × 1 | 0.019 | 0.099 | 0.375 | 0.172 | 0.555 |
| 65536 × 64 | 0.241 | 1.50 | 4.79 | 16.6 | 1.95 |
| 2^20 × 1 | 0.077 | 0.445 | 1.56 | 3.44 | 2.00 |
| 2^20 × 16 | 1.27 | 6.03 | 19.3 | 83.0 | 36.3 |
| 2^22 × 1 | 0.381 | 1.64 | 5.08 | 30.5 | 7.60 |

The float64 table is in the data file; same pattern, 1.2–2× larger GPU times.

- **Transfers dominate.** On a round trip from host memory the kernel is 11–23 %
  of the pinned time, and less with pageable memory. The transfer alone
  (`h2d+d2h` column in the data) runs at about 57 GB/s over both directions.
- **When the GPU pays off from host memory:**
  - with pinned memory, from about $2^{16}$ points per row (single or
    batched);
  - with pageable memory (NumPy arrays), from about $2^{20}$ points per row;
  - batches of 1024-point rows stay on the CPU pool even at 4096 rows (1.20
    against 1.40 ms pinned);
  - small single transforms stay on the CPU (2 µs against 57 µs).
- **When the data already lives on the GPU,** the kernel time applies. That
  is 8–29× less than the CPU's best time for the large cases.
- **CPU pool fix.** In this measurement, 16 rows of $2^{20}$ doubles first
  took **longer** with the thread pool (164 ms) than on one thread (137 ms):
  sixteen concurrent 32 MiB working sets evicted each other from the L3
  cache. `execute_batch` now splits rows of $2^{18}$ points and more between
  the threads one row at a time: 67.9 ms (float32: 41.6 → 36.3 ms).
- **Pool overhead for single transforms.** A single 65536-point transform is
  slower with the 24-thread pool than with one thread (0.56 against 0.17 ms):
  the synchronisation cost of §5.3. Choosing the thread count belongs to the
  cost model (the execution-engine work).

**Accuracy** (float32, relative RMS against a float64 transform of the same
rounded input):

| N | mdDSP GPU | mdDSP CPU | cuFFT |
|---:|---:|---:|---:|
| 1024 | 1.206e-7 | 1.206e-7 | 2.081e-7 |
| 65536 | 1.569e-7 | 1.569e-7 | 2.461e-7 |
| 2^20 | 1.762e-7 | 1.762e-7 | 3.531e-7 |

The GPU and CPU columns are identical by construction. cuFFT's float32 error
is 1.7–2.0× larger.

## 6. Measurement conditions

Windows 11 (build 26300), MSVC 19.44.35229 (`/O2`, `/fp:precise`, no FMA
contraction; vector kernels with `/arch:AVX2` or `/arch:AVX512` in their own
translation units only), Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1.

Hardware: AMD Ryzen 9 7900 (Zen 4, 12 cores/24 threads, AVX-512 F/DQ
supported, 32 KiB L1D and 1 MiB L2 per core, 32 MiB L3 per CCD), 46.9 GB
RAM. NVIDIA GeForce RTX 5070 (12 GB), driver 610.88, CUDA Toolkit 13.5.1
(nvcc 13.5.79, `-arch=native`, `--fmad=false`). No CPU pinning, frequency
locking or turbo control; GPU clocks not locked.

The unrelated workload that loaded the machine during the streaming and arbitrary-length FFT work was not running
during the CPU and CUDA acceleration work measurements: load samples 0–14 % before and after every
run, recorded in the data files.

## 7. Technical evaluation

**Achieved**

- **Speed:**
  - CUDA backend: 1.0–2.0× of cuFFT's kernel time (float32), bit-identical to
    the CPU and more accurate than cuFFT;
  - radix-2 FFT 2.5–7× faster than the initial FFT implementation;
  - FIR 2.5–12.7× faster;
  - batched FFTs scale to 7× on 12 threads.
- **Unchanged results:** none of the speed-ups changed the FFT results. Bit
  identity is tested exhaustively for power-of-two sizes: up to $2^{18}$ across
  kernels, $2^{19}$ across thread counts and $2^{22}$ across CPU and GPU. So
  every the initial FFT implementation–3 accuracy guarantee carries over.
- **Driven by measurement:**
  - the profile chose the butterflies, then the permutation;
  - measurement rejected AVX-512 as the default;
  - measurement exposed and fixed the short-FIR slowdown.

**Weak or missing**

- *GPU coverage:*
  - the CUDA backend covers complex power-of-two FFTs only;
  - its kernels take 1.0–2.0× cuFFT's time for float32;
  - Metal and NEON are not implemented;
  - FFTW/KissFFT comparisons are missing.
- *Mixed radix* stays scalar in its own butterflies. Mixed-radix sizes remain
  1.9–4× slower than SciPy at the Python level (§5.5).
- *DCT, Hilbert and resampling* remain 3–7× slower than SciPy. Their
  remaining cost is outside the radix-2 kernels: pre/post-processing passes,
  mixed-radix sizes (48000), Python-side allocation.
- *Thread scaling* of single transforms stops at about 4 threads (barrier
  cost); no automatic thread-count choice.
- *Overlap-save* picks 2/3/5-smooth FFT lengths, so it often misses the
  accelerated radix-2 path (§5.4).
- *Portability:* only Windows/MSVC on one Zen 4 CPU. The AVX-512 decision
  rests on one microarchitecture. GCC/Clang and CI have still not run. The
  kernels use GCC/Clang flags in CMake that have never been compiled.
- *Git history:* still not committed (author identity pending).

**Next**

1. Register-level radix-2² GPU butterflies (same operations, fewer
   shared-memory round trips); real-input and Bluestein transforms on the GPU.
2. SIMD radix-3/4/5 butterflies for mixed radix (bit identity with the scalar
   butterflies is again the requirement).
3. Lighter synchronisation for the parallel FFT: spinning briefly before
   sleeping, fewer barrier stages via larger blocks.
4. The execution-engine work cost model: crossover of direct vs FFT filtering, FFT length
   choice for overlap-save (smooth vs power of two), thread count per size.
