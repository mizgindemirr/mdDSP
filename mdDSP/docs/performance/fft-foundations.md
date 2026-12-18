# FFT foundations

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-15. All numbers in this report were produced by the scripts and
programs in this repository; raw outputs are in `docs/performance/data/`.

## 1. What was done

| Item | Where |
|---|---|
| Survey of FFT/DSP libraries and literature; positioning | `docs/research/landscape.md` |
| Architecture overview, ADR-0001 … ADR-0006 | `docs/architecture/` |
| CMake build (static library, install/export, `-Werror`/`/WX`, sanitizer option), GoogleTest fetched by pinned hash | `CMakeLists.txt`, `cmake/` |
| Core: `Real`/`Complex` types, `Direction`, `Normalization`, 64-byte `AlignedAllocator` | `include/mddsp/core/` |
| Direct-summation DFT/IDFT, any length | `src/transforms/dft.cpp` |
| Radix-2 FFT/IFFT, iterative and recursive traversal of one kernel, plan/execute split | `src/transforms/fft.cpp` |
| Accurate twiddle generation with exact octant reduction | `src/transforms/transform_common.hpp` |
| Python package (`fft`, `ifft`, `dft`, `idft`, `FftPlan`) via pybind11 | `python/` |
| Mathematical documentation of DFT/FFT | `docs/mathematics/dft-and-fft.md` |
| C++ benchmark with allocation accounting; accuracy and timing scripts | `benchmarks/` |

## 2. Main design decisions

- **Plan/execute split** (ADR-0003). Execution is `const`, allocation-free
  (measured: 0 allocations per call, §5) and thread-safe (tested with 8 threads
  sharing one plan, in C++ and from Python with the GIL released).
- **Interleaved `std::complex<T>`** at the API (ADR-0002) so NumPy arrays pass
  through without copies; complex arithmetic written out explicitly in kernels.
- **Numerical conventions** (ADR-0004): NumPy-compatible sign and `norm`
  semantics; twiddles evaluated directly after exact octant reduction; FMA
  contraction and fast-math disabled.
- **No backend abstraction yet** (ADR-0005); the Python `backend=` argument from
  the design requirements is deliberately not accepted until a second backend exists.
- **Two traversals of one kernel** (ADR-0006): the recursive and iterative FFT
  perform identical arithmetic, so their timing difference isolates the effect
  of memory access order; their outputs are bit-identical (tested up to 2^18).
- **Python bindings pulled forward from the DSP fundamentals work**, limited to the initial FFT implementation
  functionality, because comparing against NumPy/SciPy through the same
  interface is part of the initial FFT implementation's evaluation.

## 3. Test results

Environment for all runs: Windows 11 (build 26300), MSVC 19.44.35229, x64,
AMD Ryzen 9 7900.

| Suite | Configuration | Result |
|---|---|---|
| GoogleTest (`mddsp_unit_tests`) | Release, `/W4 /WX` | 53/53 passed |
| GoogleTest | Debug (adds a CRT heap-leak test) | 54/54 passed |
| GoogleTest | AddressSanitizer (`/fsanitize=address`) | 53/53 passed, no reports |
| pytest (`tests/python`, `tests/numerical`) | Release extension | 143/143 passed |
| pytest | wheel built with `pip wheel .` (scikit-build-core), installed in a clean venv | 143/143 passed |
| CMake install + `find_package(mdDSP)` | separate consumer project | builds, links, correct output |
| Examples (`examples/cpp`, `examples/python`) | Release | run; tones found at the expected bins with amplitudes 1.000000000000 and 0.250000000000 |

What the tests cover:

- **Analytic identities with exact expected values:** impulse → flat spectrum
  (asserted bit-exact), delayed impulse → linear phase, complex exponential →
  single bin (frequency localisation), Parseval, round trip, exactly Hermitian
  DFT spectrum for real input, exactness of twiddles at multiples of π/2 and of
  their symmetries.
- **Accuracy against an exact reference:** a 113-bit mpmath FFT/DFT oracle;
  every FFT/IFFT result for N = 1 … 4096 in both precisions and both traversals
  must lie within Higham's Theorem 24.2 bound, every DFT result within the
  recursive-summation bound.
- **Cross-checks:** float32 vs float64 FFT (N up to 2^16), FFT vs DFT (N up to
  1024), all with tolerances equal to the sum of the respective bounds.
- **Edge cases:** N = 1, sizes 0 and non-powers of two rejected, mismatched and
  partially overlapping spans rejected, exact aliasing treated as in-place,
  NaN and Inf reach every output bin, deterministic results across repeated
  calls and copied plans.
- **Python API:** NumPy conventions for all `norm` modes, dtype rules
  (float32/complex64/float16 → complex64; others → complex128; strings and
  extended precision rejected), non-contiguous and list input, `out=` written
  in place, lossy casts rejected, thread safety.

**Do the tests detect errors?** Each test category was checked by deliberately
breaking the code and confirming that the suite fails:

| Injected defect | Detected by |
|---|---|
| Twiddles of double plans rounded to float precision | 5 tests (double accuracy, Parseval, round trip, …) |
| Forward/inverse twiddle sign swapped | 6 tests (analytic and DFT comparisons); round-trip and float-vs-double tests do *not* catch it, which is why the analytic tests exist |
| A leaked `FftPlan` in the leak test | `FftMemory.PlansReleaseAllMemory` |

No tolerance was widened after seeing a failure; each tolerance has its
derivation written next to the assertion.

## 4. Accuracy

Normwise relative error ‖ŷ − y‖₂ / ‖y‖₂ against the 113-bit reference, median
of 3 random inputs (uniform in [−1, 1)², float32-representable so one
reference serves both precisions), in units of the unit roundoff u
(u = 2⁻²⁴ ≈ 5.96·10⁻⁸ for float32, 2⁻⁵³ ≈ 1.11·10⁻¹⁶ for float64).
Script: `benchmarks/python/accuracy_study.py`; data: `data/phase1_accuracy.csv`.

**float64 (complex128)**

| N | mdDSP FFT | NumPy | SciPy | mdDSP DFT | Thm. 24.2 bound |
|---:|---:|---:|---:|---:|---:|
| 2^4 | 0.89 | 0.95 | 0.95 | 1.04 | 42.6 |
| 2^6 | 1.09 | 1.19 | 1.19 | 2.47 | 63.9 |
| 2^8 | 1.53 | 1.58 | 1.58 | 4.70 | 85.3 |
| 2^10 | 1.86 | 1.92 | 1.92 | 9.62 | 106.6 |
| 2^12 | 2.10 | 2.13 | 2.13 | 19.19 | 127.9 |
| 2^14 | 2.33 | 2.46 | 2.41 | – | 149.2 |
| 2^16 | 2.54 | 2.71 | 2.53 | – | 170.5 |

**float32 (complex64)**

| N | mdDSP FFT | NumPy | SciPy | mdDSP DFT | Thm. 24.2 bound |
|---:|---:|---:|---:|---:|---:|
| 2^4 | 1.17 | 0.45 | 1.07 | 1.28 | 26.6 |
| 2^6 | 1.48 | 0.41 | 1.36 | 2.63 | 39.9 |
| 2^8 | 1.80 | 0.43 | 1.66 | 4.94 | 53.3 |
| 2^10 | 1.99 | 0.42 | 1.88 | 9.64 | 66.6 |
| 2^12 | 2.26 | 0.42 | 2.10 | 19.47 | 79.9 |
| 2^14 | 2.45 | 0.42 | 2.30 | – | 93.2 |
| 2^16 | 2.63 | 0.43 | 2.53 | – | 106.5 |

Observations:

1. **The FFT stays far below its worst-case bound.** The largest observed
   error relative to the bound is 12 % at N = 2 (float32, where the bound is
   smallest), at most 5.3 % for N ≥ 4, and 2.5 % at N = 2^16; in float64 at most
   3.3 %. The error grows slowly with log₂ N (from about 1u to 2.5u). This is the typical
   behaviour of rounding errors with random signs; the bound is a worst case.
2. **The direct DFT grows like √N, as predicted.** Each 4× increase in N
   doubles its error (2.5u → 4.7u → 9.6u → 19.2u for N = 64 … 4096), the
   random-walk growth of recursive summation. Its worst-case bound grows like
   N^{3/2} (it is about 3.7·10⁵ u at N = 4096) and is very pessimistic. At
   N = 4096 the DFT is already 9× less accurate than the FFT: the FFT is not only
   faster but more accurate.
3. **mdDSP is as accurate as pocketfft** (the engine of NumPy and SciPy): equal
   within a few percent in float64, and within 4–9 % of SciPy in float32.
4. **NumPy's complex64 FFT is not a single-precision computation.** Its error is
   0.42u for every N, the error of rounding an exact result once to float32.
   This is consistent with NumPy evaluating float32 transforms in double
   precision and rounding the output. SciPy and mdDSP compute in single
   precision. Timing comparisons of float32 FFTs against NumPy must take this
   into account.

## 5. Performance (C++, single thread)

Program: `mddsp_fft_benchmark` (Release, flags `/O2 /Ob2 /EHsc`, no
architecture-specific flags, so SSE2 baseline code). Each figure is the median
per-call time over 31 batches of at least 2 ms after a warm-up batch; input and
output are preallocated, 64-byte aligned, out-of-place forward transforms.
MFLOPS* is the conventional 5 N log₂ N / t (not an operation count).
Hardware: AMD Ryzen 9 7900 (Zen 4; 32 KiB L1D and 1 MiB L2 per core, 32 MiB L3
per CCD), 12 cores/24 threads, 46.9 GB RAM. The run finished before any other
significant load was started on the machine (see §7). Data:
`data/phase1_cpp_fft.txt`.

| N | type | iterative | recursive | rec/iter | ns per point | MFLOPS* (iter.) | plan build |
|---|---|---:|---:|---:|---:|---:|---:|
| 2^4 | float32 | 51 ns | 72 ns | 1.41 | 3.20 | 6253 | 1.3 µs |
| 2^4 | float64 | 48 ns | 62 ns | 1.29 | 3.00 | 6660 | 1.1 µs |
| 2^6 | float32 | 240 ns | 297 ns | 1.24 | 3.74 | 8011 | 1.2 µs |
| 2^6 | float64 | 237 ns | 305 ns | 1.29 | 3.70 | 8103 | 2.5 µs |
| 2^8 | float32 | 1.12 µs | 1.40 µs | 1.25 | 4.38 | 9128 | 2.0 µs |
| 2^8 | float64 | 1.16 µs | 1.42 µs | 1.22 | 4.54 | 8803 | 2.6 µs |
| 2^10 | float32 | 5.40 µs | 6.94 µs | 1.29 | 5.27 | 9488 | 6.7 µs |
| 2^10 | float64 | 5.68 µs | 6.70 µs | 1.18 | 5.55 | 9007 | 6.1 µs |
| 2^12 | float32 | 25.8 µs | 30.3 µs | 1.17 | 6.30 | 9531 | 25.2 µs |
| 2^12 | float64 | 31.1 µs | 33.9 µs | 1.09 | 7.60 | 7893 | 32.4 µs |
| 2^13 | float32 | 88.5 µs | 98.9 µs | 1.12 | 10.81 | 6014 | 43.1 µs |
| 2^13 | float64 | 93.7 µs | 96.3 µs | 1.03 | 11.44 | 5681 | 61.8 µs |
| 2^14 | float32 | 160 µs | 162 µs | 1.01 | 9.74 | 7188 | 93.0 µs |
| 2^14 | float64 | 171 µs | 190 µs | 1.12 | 10.42 | 6719 | 87.1 µs |
| 2^16 | float32 | 787 µs | 854 µs | 1.08 | 12.01 | 6662 | 325 µs |
| 2^16 | float64 | 848 µs | 920 µs | 1.09 | 12.93 | 6185 | 256 µs |
| 2^18 | float32 | 4.42 ms | 4.34 ms | 0.98 | 16.85 | 5342 | 1.35 ms |
| 2^18 | float64 | 5.21 ms | 5.19 ms | 1.00 | 19.87 | 4530 | 1.36 ms |
| 2^20 | float32 | 24.7 ms | 24.8 ms | 1.01 | 23.57 | 4243 | 5.19 ms |
| 2^20 | float64 | 32.9 ms | 34.0 ms | 1.04 | 31.34 | 3191 | 5.45 ms |
| 2^21 | float32 | 61.2 ms | 63.7 ms | 1.04 | 29.16 | 3600 | 10.4 ms |
| 2^21 | float64 | 90.5 ms | 83.0 ms | 0.92 | 43.15 | 2433 | 11.4 ms |
| 2^22 | float32 | 163 ms | 165 ms | 1.01 | 38.85 | 2831 | 19.4 ms |
| 2^22 | float64 | 204 ms | 188 ms | 0.92 | 48.59 | 2264 | 25.1 ms |

Direct DFT versus FFT (iterative):

| N | type | DFT | FFT | speed-up |
|---|---|---:|---:|---:|
| 2^4 | float64 | 295 ns | 48 ns | 6× |
| 2^6 | float64 | 2.81 µs | 237 ns | 12× |
| 2^8 | float64 | 38.9 µs | 1.16 µs | 33× |
| 2^10 | float64 | 643 µs | 5.68 µs | 113× |
| 2^12 | float64 | 10.5 ms | 31.1 µs | 337× |

Memory: plans allocate exactly 8N bytes (float32) and 12N bytes (float64),
measured by a global `operator new` counter. Execution performs 0 heap
allocations per call; the reference DFT performs 1 (its root table).

The benchmark data in `data/phase1_cpp_fft.*` was recorded before one change:
the bit-reversal table was then a `std::vector<uint32_t>`, and MSVC's
`std::allocator` pads blocks of 4 KiB or more by `sizeof(void*) + 31` = 39 bytes
in order to align them to 32 bytes itself. That is why `plan_bytes` reads
8N + 39 / 12N + 39 for N ≥ 1024 in the data file. The table now uses the 64-byte
`AlignedAllocator` like the twiddles, and a re-run shows exactly 8N and 12N
bytes. The execution kernels did not change.

Observations:

1. **Traversal order.** The iterative (breadth-first) order is 9–41 % faster
   up to N = 2^12: the recursion's ~N/2 calls at the leaves cost more than any
   cache benefit while the data fits in L1/L2. Between 2^13 and 2^20 the two
   are within 12 % of each other. Only for float64 at N ≥ 2^21 (32 MiB of
   data and more, beyond the L3 cache) does the depth-first order win, by 8 %.
   The cache model of `docs/mathematics/dft-and-fft.md` §5.2 predicts the
   direction of this effect, but its size is small on this machine, where L3
   holds the data and the plan tables up to about 2^20 points in either precision. **Decision:** the
   iterative traversal remains the default. A hybrid (depth-first above a
   cache-sized block, iterative below) is the natural next experiment.
2. **Throughput falls off with N.** 6–9.5 GFLOPS* while the transform fits in
   L1/L2 (N ≤ 2^12), 6–7 GFLOPS* in L2/L3, 2.3–2.8 GFLOPS* beyond L3. With
   O(log N) operations per byte, large radix-2 transforms are memory-bound
   (roofline argument); fewer passes (radix 4/8) and a cache-friendlier
   bit-reversal permutation should help more than faster arithmetic.
3. **float32 is barely faster than float64.** In scalar code both types take one
   instruction per operation; float32 only gains from halved memory traffic at
   large N. SIMD (the CPU and CUDA acceleration work) is where single precision should pay off.
4. **Unexplained step at N = 2^13.** Time per point jumps from 6.3 to 10.8 ns
   (float32) between 2^12 and 2^13, and then *falls* to 9.7 ns at 2^14. The step
   occurs at the same N for float32 and float64, whose data sizes differ by 2×,
   and for both traversals, so it is not a cache-capacity effect. Likely
   candidates are cache-set conflicts from power-of-two strides or 4K aliasing
   in the bit-reversal gather. This has not yet been profiled with hardware
   counters, and it was not re-measured because the machine was under external
   load.
5. **Plan construction is expensive.** One sin/cos evaluation per twiddle makes
   building a plan cost about as much as executing it at N = 2^12, and about
   20 % of an execution at N = 2^20. This matters for `mddsp.fft()`, which
   builds a plan on every call. Because the twiddles are already computed by
   octant reduction, the factors of seven octants can be derived from the
   first one by exact sign changes and swaps: 8× fewer transcendental calls
   with bit-identical tables, which the test suite can verify.

## 6. Comparison with NumPy and SciPy timings — pending

`benchmarks/python/compare_fft.py` was started but stopped, because a
multi-threaded workload unrelated to this project started on the machine
during the run (system CPU load 35–75 %). The partial results are not
reported. They must be re-measured on an idle machine:

```sh
PYTHONPATH=build/msvc-release/python python benchmarks/python/compare_fft.py \
    --min-log2 4 --max-log2 20 --repeat 15 --csv docs/performance/data/phase1_python_fft.csv
```

## 7. Measurement conditions and limitations

- One machine and one compiler (Windows 11, MSVC 19.44). Linux and macOS builds,
  GCC and Clang have not been run; the CI workflow exists but has not been
  executed.
- Timing: no CPU pinning, frequency locking or turbo control; the medians of 31
  batches with p95 are reported to expose variation. Batch p95 values are not
  per-call latency percentiles, which belong to the streaming benchmarks.
- FFTW, KissFFT, cuFFT and Apple Accelerate were not part of the initial FFT implementation. They are
  not installed here, and FFTW and cuFFT are compared against vectorised and GPU
  code (the CPU and CUDA acceleration work), not against a scalar radix-2 baseline.
- CPU/GPU utilisation and energy were not measured (no reliable instrumentation
  set up).
- Accuracy statistics use 3 random inputs per size; the worst-case behaviour
  for adversarial inputs is covered only by the a-priori bounds.

## 8. Technical evaluation

**Solid:**
- Correctness is established by exact identities, a 113-bit reference and
  rigorous error bounds, with checks that the tests detect injected defects.
- Accuracy equals that of pocketfft, a mature implementation.
- The plan/execute contract (no allocation, thread safety, determinism) is
  measured or tested, not just documented.
- The traversal experiment gives a reasoned basis for the default.

**Weak / missing:**
- Performance is that of a scalar radix-2 FFT: adequate as a baseline, not
  competitive with SIMD libraries. That is the intended starting point.
- Plan construction is slow (§5.5); `mddsp.fft()` pays for it on every call.
- Only power-of-two lengths; no real-input FFT (real signals pay 2×).
- Unexplained performance step at 2^13 (§5.4).
- Portability unverified beyond MSVC; an attempt to check GCC/Clang warnings
  locally was not possible in this environment. Code was reviewed for
  GCC/Clang-specific issues (`std::bit_width` return type before LWG 3656,
  missing standard headers) and fixed, but only CI can confirm it.

## 9. Recommended next steps, in order

1. Run CI on GitHub (Linux GCC/Clang, macOS, Windows, ASan) and fix what it finds.
2. Re-run the NumPy/SciPy timing comparison on an idle machine; re-measure the
   2^13 step and profile it (AMD uProf or `perf` on Linux).
3. Octant-symmetric twiddle generation (expected ~8× faster plan build,
   bit-identical tables).
4. The DSP fundamentals work start: window functions and the real-input FFT, then STFT/ISTFT,
   since everything in the DSP and streaming work builds on them.
5. Keep radix-4/split-radix, hybrid traversal and a cache-friendly bit-reversal
   in the CPU and CUDA acceleration work optimisation queue, together with SIMD, where they can be
   evaluated with profiles.
