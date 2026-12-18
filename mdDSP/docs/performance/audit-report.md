# Technical audit of 0.9.0

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-16.
- **Raw outputs:** `docs/performance/data/` (`audit_*`).
- **Measurement conditions:** every number below was measured with the
  machine idle (load 0–7 %, logged in each data file), unless a line says
  otherwise. The reference machine is that of the CPU and CUDA report §6:
  Ryzen 9 7900, RTX 5070, Windows 11, MSVC 19.44, CUDA 13.5.

## 1. Method

1. **Source review against the mathematics.** Three independent read-only
   reviews covered the transforms, the filters and spectral estimation, and
   audio and adaptive filters. Each checked the code against the derivations
   in `docs/mathematics` and probed suspected defects numerically against
   mpmath, SciPy and hand-written references. Every reported defect was
   reproduced before it was fixed, and each fix has a regression test that
   fails on the old code.
2. **Portability.** No GCC is available on the development machine. Clang 19's
   frontend (from `clang-tidy`) type-checked every source file with the
   GCC/Clang warning set, for x86-64 and for AArch64 (against MSVC's ARM64
   intrinsic headers, with `-D_ARM64_DISTINCT_NEON_TYPES`). `misc-include-cleaner`
   found standard symbols used without their header.
3. **Performance.** Profiles first (`mddsp_audit_benchmark`), then changes,
   then the same benchmark on the same idle machine. Where external load could
   not be avoided, the comparison is an interleaved A/B in one process.

## 2. Defects found and fixed

| # | Severity | Location | Defect | Fix and test |
|---|---|---|---|---|
| 1 | major | `src/adaptive/adaptive.cpp` (RLS update) | With λ < 1 and missing excitation (silence, a pure tone), P grew as λ⁻ⁿ until it overflowed; the filter then stayed NaN for good (after 4.4 s of silence at 16 kHz with λ = 0.99) | Trace of P bounded by 10⁶ × its initial value. It does not act under persistent excitation: bit-identical to the textbook recursion in that case. `test_rls_*`. **Correction (the architecture review audit, H3):** the claim held only near unit input level. The bound was absolute, so it acted on every sample for inputs with an RMS below about √((1−λ)δ)·10⁻³ and stopped convergence. The bound is now relative to the input's weighted energy (`include/mddsp/adaptive/adaptive.hpp`) |
| 2 | major | `src/spectral/psd.cpp` | float32 Welch/CSD/coherence summed the segment mean and the periodograms in float32. With a DC offset, the low bins were 1.16× (nperseg 4096) to 8.7·10⁵× (65536) too large; the error grew linearly with the number of segments | Sums in double. `test_welch_float32_*` |
| 3 | major (accuracy) | `src/audio/features.cpp` (YIN) | The ends of the lag range were never interpolated, so estimates locked to f_s/τ_min: 995 Hz read as 1000 Hz, 970 Hz with 3 % error | Edges interpolated. The measured accuracy, 0.30 % near f_max, is now documented instead of the unsupported "0.1 %" claim. `test_yin_*`. **Correction (the architecture review audit, L20):** the edge interpolation lets estimates exceed `fmax`, where they can become octave errors |
| 4 | minor (silent wrong result) | `src/transforms/fft.cpp` `execute_batch`; `python/bindings/module.cpp` | Input and output overlapping by whole rows passed the per-row checks; the result was wrong, and threaded execution raced | Whole-span check. `test_fft_rejects_*` |
| 5 | minor | `src/filters/design.cpp` `zpk_to_sos` | Missing zeros padded at z = 0 (advancing the filter one sample each) instead of at infinity, as the `Zpk` definition says | Delays shifted into sections; nz > np rejected. `FilterDesignAudit.*` |
| 6 | minor | `design.cpp` `split_conjugates` | Conjugate pairs matched many to one: {a, b, ā, ā} was accepted and built (b, b̄) | One-to-one matching. Same test |
| 7 | minor | `features.cpp` `power_to_db`, `voice_activity`; mel bank | NaN turned into finite dB values; `top_db = 0` disabled the floor (librosa clips); `std::sort` on NaN (undefined behaviour); empty mel filters without a warning | NaN propagated; `top_db` semantics as librosa; non-finite input rejected; warning |
| 8 | minor | `design.cpp` `iir_sos` | Designs whose poles round onto the unit circle in double precision (elliptic order 80) were returned unstable | Rejected with an explanation. **Correction (the architecture review audit, M19):** order 80 is rejected by the order cap before the stability check, so the test passes for that reason; the stability check itself is not exercised by it |
| 9 | minor | `fft.cpp`, `cuda.cpp` | A workspace overlapping the data was not detected | Checked |
| 10 | performance defect | `python/bindings/module.cpp` (22 functions) | Result vectors converted through Python lists, one Python float per sample: `resample_poly` from Python took 13× its C++ time | Zero-copy capsule arrays |
| 11 | test adequacy | `tests/numerical`, `test_support.hpp` | The Bluestein tests used a rigorous bound 10⁴ times wider than the error, so a naive chirp (10⁴× less accurate) passed all of them | A second, tight regression bound (8 u log₂M, with a stated margin). It catches the naive chirp (verified by mutation) |
| 12 | documentation | several | Elliptic degree equation written inverted (the code was right); stale overlap-save and autocorrelation lengths; Goertzel growth N² vs N³; mixed-radix bound γ_{r+2} where radices 3, 7, 11, 13 need γ_{r+3}; bit-identity claim without its limits | Corrected (see §4) |

**Build and portability problems:**
- 29 Clang warnings in tests, benchmarks and the CUDA benchmark (conversions,
  unused code). They would have failed the Linux and macOS CI jobs, which
  build with `-Werror`.
- Standard headers missing in 49 files, relying on MSVC's transitive
  includes.
- Build flags that did not guarantee "no FMA contraction" for clang-cl,
  MSVC < 19.30, Intel icx, 32-bit x87, or fast-math in `CMAKE_CXX_FLAGS`.

All are fixed (`cmake/mdDSPCompilerOptions.cmake`).

**Checked and found correct** by the reviews:
- the FFT family (derivations, index arithmetic up to 2³⁰, accuracy up to
  N = 1,048,577, CPU/GPU/thread bit identity);
- IIR designs against SciPy for orders 1–40 in all four families, and
  elliptic poles against an 80-digit reference;
- windows, convolution, resampling, LMS, NLMS, Kalman, Levinson and LPC;
- mel and MFCC against librosa's definitions;
- the SPSC ring buffer's memory ordering;
- the graph engine: a randomized differential test of 3000 graphs, now a
  permanent 150-graph test.

## 3. Changes beyond defect fixes

| Area | Change | Why (measured) |
|---|---|---|
| Mixed-radix FFT (`fft.cpp`) | per-stage contiguous twiddles; radices 2–5 as compile-time templates; precomputed r×r root tables; plan construction without per-index divisions | profile: stages took 90–94 % of the time; strided twiddle reads and per-element modulo. Results bit-identical, checked on 126 arrays |
| DCT, Hilbert (`dct.cpp`, bindings) | plans reused across calls; `analytic_signal` overload taking a plan | plan construction took 1.1–1.6 ms of a 1.7–3.8 ms call |
| CUDA host path (`cuda.cpp`) | per-thread stream and stream-ordered pool with release threshold | per-call stream creation and cudaMalloc. The first version with the pool was 4–7× slower (default release threshold 0), caught by the A/B test and fixed |
| NEON (`kernels_neon.cpp`, `fir_kernels_neon.cpp`) | radix-2 stage/range kernels and the canonical FIR dot product for AArch64, same bit-identity rule | scope: ARM64 support |
| FIR method choice (`graph.cpp`) | fitted cost model (direct a + bK, overlap-save c + d L log₂L / B) with fixed constants; opt-in per-machine calibration | the crossover table could not represent power-of-two rounding of L; see §5 |
| CI | ARM64 Linux job; explicit Ninja | NEON first executes there |

**Architecture decisions:**
- **FIR model constants:** stay fixed, so results do not depend on the
  machine; per-machine calibration is opt-in (ADR-0016).
- **Metal and Jetson:** recorded as a design, not implemented (ADR-0017).
- **Bit-identity claim:** now states its limits. NaN payloads may differ, and
  the twiddle table depends on the host's `sin`/`cos` (532 of 16386 values
  differ from correct rounding with the Windows C runtime). Bit identity
  therefore holds across kernels, threads and CPU/GPU on one platform, not
  across operating systems.

## 4. Changed files

- **Library:** `src/transforms/{fft.cpp, dct.cpp, kernels.hpp, kernels_scalar.cpp, kernels_neon.cpp (new)}`,
  `src/filters/{design.cpp, filter.cpp, fir_kernels.hpp, fir_kernels_neon.cpp (new), elliptic.hpp}`,
  `src/spectral/psd.cpp`, `src/audio/features.cpp`, `src/adaptive/adaptive.cpp`,
  `src/graph/{graph.cpp, fir_cost_model.inc (new, replaces fir_crossover.inc)}`,
  `src/backends/cuda.cpp`.
- **Public headers:** `transforms/{fft.hpp (SimdLevel::neon), dct.hpp}`,
  `graph/graph.hpp (FirCostModel)`, `backends/cuda.hpp`,
  `audio/features.hpp`, `adaptive/adaptive.hpp`.
- **Standard includes:** 49 files.
- **Build and CI:** `cmake/mdDSPCompilerOptions.cmake`, `src/CMakeLists.txt`,
  `benchmarks/CMakeLists.txt`, `.github/workflows/ci.yml`, `.gitignore`.
- **Bindings and package:** `python/bindings/module.cpp`;
  `python/mddsp/{audio, graph, tuning}.py`.
- **Tests:**
  - new: `tests/python/{test_audit_regressions, test_graph_fuzz}.py`;
  - additions to `test_filters`, `test_simd`, `test_cuda`, `test_graph`,
    `test_streaming`, `test_phase5_api` and
    `tests/numerical/test_fourier_accuracy.py`.
- **Benchmarks:**
  - new: `audit_benchmark.cpp`, `python/compare_audit.py`;
  - sections added to `phase5_benchmark.cpp` and `cuda_benchmark.cpp`.
- **Docs:** ADR-0016 (revised), ADR-0017 (new),
  `research/heterogeneous-placement.md` (new), corrections in six mathematics
  notes, the guides, README, CHANGELOG.

## 5. Results before and after

**Mixed-radix FFT, C++, complex double, ns per point**: before = this
audit's rebuild of the previous code, same idle machine
(`audit_profile_before.txt`, `audit_profile_after.txt`).

| N | before | after | plan before | plan after |
|---:|---:|---:|---:|---:|
| 1000 | 10.5 | 7.9 | 17 µs | 10 µs |
| 6000 | 12.5 | 6.8 | 143 µs | 46 µs |
| 44100 | 27.6 | 18.6 | 1.28 ms | 0.73 ms |
| 48000 | 16.9 | 11.1 | 1.29 ms | 0.42 ms |
| 10⁶ | 27.1 | 16.1 | 38 ms | 24 ms |

**Python level, ratio mdDSP / SciPy** (before: the execution-engine work data, idle;
after: `audit_python_compare.txt`):

| Operation | before | after |
|---|---:|---:|
| DCT-II N = 48000 | 7.49 | 1.71 |
| Hilbert N = 48000 | 3.85 | 2.00 |
| resample_poly 147/160 | 2.96 | 0.63 |
| resample_poly ×2 | 4.92 | 0.75 |
| fft N = 44100 (mdDSP time) | 1233 µs | 817 µs |

**CUDA host convenience path**, interleaved A/B (`audit_cuda.txt`):
- the new path takes 0.94–2.01 times as long as the old one, depending on
  size and precision;
- small transforms are within ±16 %, because pageable copies and
  synchronisation dominate them;
- the gains are at 2²⁰ points (1.6–1.9×) and at batched double precision
  (2.0×).

**Real time, audio chain graph, 2,000,000 blocks of 64 samples**
(44 minutes of audio at 48 kHz, `audit_graph_latency.txt`):
- per block: mean 0.70 µs; p50 0.70, p95 0.70, p99 0.80, p99.9 1.40,
  p99.99 3.60 µs; maximum 266 µs;
- the period is 1333 µs. No block missed it, and one block exceeded 10 % of
  it.

This is soft real time on a general-purpose OS. No hard real-time guarantee
is made: the maximum is set by the operating system, not the code.

**Planner** (`audit_planner.txt`):
- **Decision cost:** 272 ns for the FFT model, 19 ns for the FIR model.
- **FIR rule at off-grid block lengths and tap counts**, regret = chosen /
  best:

  | Rule | geometric mean | worst case |
  |---|---:|---:|
  | fitted model | 1.017 | 1.26 |
  | always direct | 1.168 | 3.51 |
  | always overlap-save | 2.164 | 10.11 |
  | former table (one run under 20–82 % load) | 1.034 | 2.02 |

- **FFT executor model:** its validation is unchanged (execution-engine report §4.2).

## 6. Comparison with NumPy, SciPy and FFTW

Data: `audit_python_compare.txt`. Methodology is in the script header:
- same precision, size and normalisation, one thread unless stated;
- warm-up, candidates interleaved within each round, 15 rounds;
- preplanned and unplanned results kept separate.

**Preplanned, complex128, ratio to FFTW (FFTW_MEASURE):**

| Size | mdDSP |
|---|---:|
| 4096–262144 | 1.39–1.81 |
| 2²⁰ | 0.72 |
| mixed 1000 / 44100 / 48000 | 4.7 / 7.8 / 5.0 |
| primes 1009 / 4099 | 1.18 / 2.87 |

- Below 4096 points, every Python-level candidate is dominated by call
  overhead: mdDSP's `plan.forward` takes about 2 µs, FFTW's object call
  0.3 µs. Those ratios measure the bindings, not the FFT.
- complex64 shows the same picture: mdDSP is 2.0–3.9× FFTW for
  4096–262144 and 0.55× at 2²⁰.

**Unplanned (each library's own caching; FFTW plans with ESTIMATE per call):**
- mdDSP is faster than SciPy for radix-2 sizes from 16384 up and for
  Bluestein 1009;
- SciPy is faster for mixed-radix sizes (44100: 2.5×, 48000: 1.4×) and for
  4099.

**Threads** (256 × 4096 complex64), mdDSP time relative to FFTW:

| Threads | mdDSP / FFTW |
|---:|---:|
| 1 | 2.7× |
| 4 | 6.0× |
| 24 | 9.1× |

This comparison is not like for like. The FFTW object writes into a
preallocated array, while mdDSP's and SciPy's `fft` allocate the 8 MiB
output on every call, which costs 1–2 ms here (CPU and CUDA report §5.5).

**Where mdDSP is slower:**
- mixed-radix sizes, against every library;
- FFTW below 2²⁰;
- threaded batches;
- DCT (1.7×) and Hilbert (2.0×) against SciPy.

Not measured: Apple Accelerate (no macOS), cuFFT from Python (cuFFT is
compared in C++ in the CPU and CUDA report §5.6: mdDSP's kernels take 1.0–2.0×
cuFFT's time).

## 7. Tests

| Suite | Result |
|---|---|
| GoogleTest, Release (CUDA) | 213 passed, 1 skipped ("no CUDA device" test) |
| GoogleTest, Debug (CRT leak and allocation checks) | 215 passed, 1 skipped |
| GoogleTest, AddressSanitizer | 213 passed, 1 skipped, no reports |
| pytest (incl. numerical, 150 random graphs) | 559 passed, 1 skipped |
| CPU-only wheel (`MDDSP_ENABLE_CUDA=OFF`) in a clean venv | 558 passed, 2 skipped (CUDA tests); backends = ["cpu"] |
| Clang 19 frontend, x86-64 and AArch64, all sources | 0 diagnostics |
| Sphinx, warnings as errors | 0 warnings |

**Failed tests:** none at the end. During the audit, the new regression tests
failed on the old code as intended (correction, the architecture review audit: not the test for #8, which fails for another reason; see the table). Four of the tests I wrote first were
themselves wrong and were corrected with measurements:
- a YIN tolerance that ignored the interpolation bias near f_max;
- the expected `amin` floor in `power_to_db`;
- an elliptic order that is in fact representable (64 → 80);
- a shape assertion.

## 8. Verified and not verified

| Verified (built and run) | Type-checked only | Not verified |
|---|---|---|
| Windows 11 x86-64, MSVC 19.44: Release, Debug, ASan; AVX2, AVX-512, scalar; CUDA 13.5 on RTX 5070 | Clang 19 x86-64 and AArch64 (frontend); NEON kernels | GCC; Linux; macOS; any execution on ARM64; Metal (design only, ADR-0017); Jetson (instructions only); Doxygen output; the GitHub CI and wheel workflows |

## 9. Remaining technical debt

- **Mixed-radix FFT:** its butterflies are scalar, at 3–5× radix-2's cost
  per N log N and 5–8× FFTW's time.
  - *Next step:* vectorising across k, the same per-element operations as
    the radix-2 kernels, which keeps bit identity.
- **Thread pool:**
  - single transforms stop scaling at about 4 threads (condition-variable
    wake-ups per stage);
  - Python `fft(..., workers=)` allocates its output on every call.
- **DCT and Hilbert:** 1.7–2.0× SciPy, mostly because 48000 is a mixed-radix
  size.
- **Bit identity across platforms:** needs correctly rounded `sin`/`cos` for
  the twiddles; today it holds per platform only.
- **CUDA coverage:** complex power-of-two FFT only. Small host-path calls are
  bounded by pageable copies, about 40 µs.
- **Graph:**
  - single rate;
  - CPU only;
  - no parallel step execution, and no whole-graph cost model (formulated in
    `research/heterogeneous-placement.md`, not built).
- **Unrun CI:** GCC and libstdc++ differences can only surface there.

## 10. Academic originality

mdDSP reimplements known algorithms (Cooley–Tukey, Stockham, Bluestein,
Makhoul's DCT, overlap-save, RLS, YIN, …); that is engineering, not
research. Two properties are less common in comparable libraries:
- bit-identical results across SIMD, threads and GPU, enforced by tests;
- measured cost models that are validated against fixed strategies.

Whether they are novel has not been established by a literature search.

The heterogeneous placement problem is formulated as a mixed-integer
program in [`research/heterogeneous-placement.md`](../research/heterogeneous-placement.md),
with prior work (HEFT, StarPU, SDF, StreamIt, Halide, TVM, FFTW, SPIRAL,
Roofline) and three candidate directions. None is claimed as a result.

## 11. Publishing readiness

**Licensing:**
- *The library:* MIT.
- *Build and test dependencies:* pybind11 (BSD-3), GoogleTest (BSD-3,
  test-only, fetched), scikit-build-core (Apache-2.0), NumPy (BSD) at run
  time.
- *Benchmark-only, not distributed:* cuFFT is linked only into the benchmark
  executable; pyFFTW/FFTW (GPL) are used only by `compare_audit.py`.
- *CUDA runtime:* the library links it statically only when built with CUDA,
  and the published wheels are CPU-only.

**Before publishing:**
1. Create the git history. No commit exists, because no author identity was
   given; none should be invented or back-dated.
2. Push and run CI (Linux GCC/Clang/ASan, macOS arm64, Windows, Linux ARM64)
   and fix whatever it finds.
3. Run the wheel workflow.
4. Run Doxygen and review its warnings.
5. Tag 1.0.0 only after 2–4 pass, under the API stability policy
   (`docs/policy/api-stability.md`).
