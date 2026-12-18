# Validation summary

Date: 2026-12-16. Historical validation summary for the differentiable
DSP implementation and related architecture, numerical, memory-safety,
performance, platform and research reviews.

The initial report preceded hosted CI. The [CI validation](audit/ci-validation.md)
records the subsequent 19-job successful run; the
[safety and correctness audit](audit/safety-and-correctness.md)
records the later 20-job successful run. CUDA on Linux, Compute Sanitizer
and physical edge hardware remain unvalidated. The findings below describe
the original review date, not the latest release status.

## 1. Executive summary

**Decision: CONDITIONAL — VALIDATION REQUIRED.**

**What is in good shape.**

- **Every High and Medium defect of the 9.1 audit is resolved**, as are all
  Low defects. So are the 22 numerical defects found in 9.2, and the 4
  memory-safety, 2 performance, 4 packaging and 9 API-consistency defects
  found in 9.3–9.6.
- **Each fix has a regression test** that failed on the defective code,
  except a few documented fault-injection cases.
- **Full test suites pass with zero warnings in five builds** on the
  development machine:
  - MSVC Release, Debug and AddressSanitizer;
  - MinGW-w64 GCC Release and UBSan;
  - pytest.

At the time of this review, hosted Linux, macOS, ARM64, ThreadSanitizer
and Compute Sanitizer had not been run. Later CI evidence is linked above.
GPU validation and the remaining issues in §10 were not closed by this
review.

## 2. Architecture audit closure (the architecture review)

**Statuses used.** Resolved, Partially resolved, Unresolved, Not
reproducible, Deferred with justification. Details of each fix are in
docs/audit/architecture-review.md §12 and
docs/audit/numerical-accuracy.md §3.2.

### 2.1 Verified defects (4 High, 21 Medium, 37 Low)

| ID | Status | Where fixed / evidence |
|---|---|---|
| H1 graph sentinel id | Resolved | 9.1; `Graph.RejectsInvalidUse`, `test_graph_rejects_the_internal_marker_as_a_node_id` |
| H2 `hop_length=0` crash | Resolved | 9.1; 12 Python cases + gtest |
| H3 RLS low-level convergence | Resolved | 9.1; bit-identity with the textbook recursion |
| H4 CUDA conjugate views | Resolved | 9.1. Extended in 9.6 to the NumPy API: lazy negative/conjugate bits (B1) |
| M1–M17 | Resolved | 9.1 fix plan, steps 1–10 plus M4 and M11. M3 and M4 are verified by fault-injection programs, not automated tests (replacing `operator new` in the unit binary would affect all tests) |
| M18–M21 | Resolved | 9.2. M21's "auto" rule was refined in 9.4 (P1, threshold 640 taps) |
| M20 | Resolved | 9.2 (forward) and 9.3 S3 (backward) |
| L1–L33 | Resolved | 9.2. L7 is documentation only. L14 (no CUDA tables without a device) is resolved by code review; testing it needs a machine without a GPU |
| Further 1–4 | Resolved | 9.2 |

### 2.2 Potential risks (§4 of the audit)

| ID | Status | Justification |
|---|---|---|
| P1 concurrent mutation of stateful objects | Resolved | Python wrappers detect concurrent entry (M15). C++ objects are per-thread by contract (docs/guide/memory.md), tested in `test_concurrency.cpp` |
| P2 multi-GPU device guard | Deferred with justification | one GPU; `test_second_device` exists but cannot run. Needs a 2-GPU machine |
| P3 CUDA pool leak on exception | Deferred with justification | needs GPU fault injection, which is unavailable. The Compute Sanitizer could not attach |
| P4 masked loads past buffers | Unresolved | no fault on Zen 4, and ASan cannot see masked loads. The proposed fix (pad internal buffers by 7 elements) is cheap; it is listed for future optimization work because the AMD manual's guarantee was not established |
| P5 float SOS sections unstable after rounding | Partially resolved | 9.6 (B2): float filters keep double coefficients, and the Python and float32-graph paths pass double. A caller passing float coefficients to `SosFilter<float>` still gets them as given |
| P6 Windows ARM64 Visual Studio generator | Deferred with justification | no ARM64 toolchain |
| P7 overflow for block sizes ≥ 2^63 | Unresolved (Low) | absurd sizes |
| P8 lock-free `static_assert` | Unresolved (Low) | x86-64 only here |
| P9 per-thread scratch never shrinks | Unresolved (Low) | memory, not correctness |
| P10 AVX-512 never automatic | Deferred with justification | the decision rests on single-run measurements (methodology audit M10). Revisit with repeated, interleaved runs on more than one CPU |

### 2.3 Performance opportunities (§5 of the audit)

| ID | Status | Note |
|---|---|---|
| Q1 scalar mixed radix | Deferred with justification (future optimization work) | measured in 9.4 §3: 1.3–2.0× SciPy. A new SIMD kernel |
| Q2 odd-length rfft | Deferred with justification (future optimization work) | 9.4 §3: 3.8× SciPy at 3^9. A new algorithm |
| Q3 `parallel_for` wakes all workers | Unresolved | latency for small counts only |
| Q4 scalar direct convolution | Partially resolved | `fir_filter` "auto" now uses a threshold measured against the SIMD kernel (9.4 P1). `convolve`'s own direct path is still scalar, and its cost model describes that path correctly |
| Q5 `lfilter(b, [1])` scalar | Unresolved | |
| Q6 Bluestein per-call workspace (Python) | Unresolved | allocation-free with a caller workspace in C++ (9.3) |
| Q7 DCT binding allocating overload | Unresolved | |
| Q8 coherence 4 FFTs | Unresolved | |
| Q9 GIL held in several bindings | Unresolved | |
| Q10 dispatcher under `no_grad` | **Resolved** (9.6) | the fast path is taken when autograd does not record; test `test_no_grad_calls_with_parameters_take_the_direct_kernel_and_match` |
| Q11 Kalman allocations | Unresolved | |
| Q12 FFT tap-gradient error with large DC offset | Unresolved | documented in the 9.1 audit |

### 2.4 Test-quality items (§7 of the audit)

| ID | Status |
|---|---|
| T1 CI job with PyTorch | Partially resolved: job configured, CI never ran |
| T2, T3, T4, T9, T11, T12, T13 | Resolved (9.1/9.2 tests) |
| T6 allocation claim checked only in Debug | Resolved: `tests/alloc` runs in every build (9.3) |
| T14 LFCC values | Resolved (9.5, `test_lfcc_matches_its_definition`). The Kalman state is compared with a closed form in the existing tests |
| T5 tautological FIR-method test | Unresolved (Low) |
| T7 graph fuzz tolerance / fusion toggle | Unresolved (Low). The float32 graph is now checked bit for bit against `sosfilt` (9.6) |
| T8 SPSC test on x86 only | Deferred with justification: needs ARM (CI) |
| T10, T15 | Unresolved (Low) |
| T16 `opcheck` covered 5 of 16 ops | Resolved (9.6): all 16 registered operators in `TestRegistration.test_opcheck` |
| §6 incorrect or overstated claims | Resolved in 9.1; the remaining drift was corrected by the 9.6 documentation pass (§9) |

**Not reproducible:** none. Every 9.1 defect was reproduced before it was
fixed.

## 3. Mathematical correctness

The numerical accuracy review (docs/audit/numerical-accuracy.md):

- fixed 22 numerical defects (N1–N22);
- measured the error of every transform, filter, spectral estimate, audio
  feature and gradient against SciPy, mpmath and PyTorch references;
- documented the supported numerical domains.

Numerically relevant changes in 9.3–9.6:

- **C++ float SOS paths (B2).** `SosFilter<float>` and float32 graphs (C++
  and Python) ran their sections in float32. They now run in double: the
  defect 9.2 fixed for `sosfilt` (DC gain 0.50 instead of 1 for
  `butter(4, 1e-4)`) existed on these paths too. The float32 graph now
  equals `sosfilt` bit for bit. Tests: `SosFilterFloat.*`,
  `test_float32_graph_*`.
- **`fir_filter(method="auto")`** switches to the FFT at 640 taps instead
  of 127. Results below 640 taps are now the direct form, which has the
  componentwise bound.
- **CUDA FFT in half precision.** CUDA `fft` of float16 is computed in
  complex64, the CPU rule.
- **No change to the transforms' numerics.** A CUDA half-size rfft was
  implemented and verified (max relative error 4.4e-7 float32 /
  7.7e-16 float64 against cuFFT), but removed for performance reasons
  (§5).

## 4. Memory safety (the memory-safety review)

Defects fixed (docs/audit/memory-safety.md):

| # | Severity | Defect |
|---|---|---|
| S1 | High | MinGW GCC AVX stack alignment (GCC bug 54412): 14 crashing tests in Debug |
| S2 | Medium | allocations in the threaded FFT |
| S3 | Medium | F-fold copy in the FilterBank backward |
| S4 | Low | Debug-only allocation in `SpectrogramPlan` |

Ownership, lifetime and thread-safety contracts are documented in
docs/guide/memory.md and checked by:

- an allocation counter (7 cases, 0 allocations per call after warm-up);
- concurrency tests that compare every thread with a serial reference;
- MSVC ASan;
- GCC UBSan.

**Not run:**

- **ThreadSanitizer:** not available on Windows.
- **Compute Sanitizer:** cannot attach under WDDM without an administrator
  change.

## 5. Performance (the performance validation)

See docs/audit/performance-validation.md.

**Fixed.**

| # | Fix | Effect |
|---|---|---|
| P1 | `fir_filter` "auto" | was up to 4.3× slower than direct; now within 1.15× of the faster method on the measured grid (interleaved re-run) |
| P2 | torch tap gradient for few rows | was up to 2.5× slower |

**Methodology.** An independent methodology audit found 20 issues. Three
could change published claims:

- preplanned comparisons that did not count mdDSP's output allocation;
- unequal thread budgets against PyTorch;
- a script that never restored PyTorch's thread count.

These were fixed in the scripts and relabelled in the README. New
measurements follow five rules: interleaving, equal thread budgets, median
plus dispersion, stored environment, and output comparison.

**Deferred to future optimization work, with measurements.** These need new kernels:

- **Mixed-radix and odd-length CPU FFT:** 1.3–3.8× SciPy's time.
- **CUDA rfft/irfft:** 2.3–4.5× cuFFT's time and 3× its memory. A half-size
  packing built from PyTorch element-wise operations was correct but slower
  for 4 of 5 shapes, so a native real-input kernel is needed. cuFFT was not
  substituted for the native kernels.

**No defect found** in:

- **STFT/ISTFT memory:** only the needed tensors are saved.
- **DLPack and dispatch overhead:** about 5 µs, about 15 µs, and about
  55 µs with autograd; relevant only below about 4096 samples.

**Regression suite:** `benchmarks/python/regression_suite.py`. Its baseline
is in `docs/performance/data/phase94_regression_suite.json`.

## 6. Platform matrix (the platform validation)

See docs/audit/platform-validation.md for the full matrix.

| Platform / item | State |
|---|---|
| Windows 11 x64, MSVC 19.44 (Release, Debug, ASan), CUDA 13.5 on RTX 5070 | Verified on physical hardware |
| Windows 11 x64, MinGW-w64 GCC 14.2 (Release, UBSan Debug) | Verified on physical hardware (this is not Linux GCC) |
| Python 3.12, NumPy 2.5.5 and 1.26.4, PyTorch 2.11 (optional), JAX 0.12 (DLPack only) | Verified on physical hardware |
| Clean install without PyTorch; sdist → wheel; CMake install + external consumer (MSVC, MSVC+CUDA, GCC) | Verified on physical hardware |
| Linux GCC/Clang, ASan/UBSan, TSan; macOS arm64; Ubuntu ARM64 (NEON); packaging on Linux | Configured but not executed |
| Jetson Orin (sm_87) | Configured but not executed (instructions only) |
| CUDA Compute Sanitizer | Failed (the tool could not attach; no finding about the code) |
| Metal | Unsupported (design only) |
| Verified in CI, virtualized, cross-compiled | none |

## 7. Test summary

| Suite | Start of the memory-safety review | End of the differentiable DSP work |
|---|---|---|
| C++, MSVC Release (msvc-release and audit-msvc) / ASan | 241 | 253: 252 passed, 1 skipped (the "no CUDA backend" test) |
| C++, MinGW GCC Release / GCC UBSan | 241 | 253: 244 passed, 9 skipped (CUDA tests; GCC builds have no CUDA) |
| C++, MSVC Debug | 243 | 255: 254 passed, 1 skipped |
| pytest (`tests/python`, `tests/numerical`), MSVC Release build with CUDA | 1091 passed, 2 skipped | 1168 passed, 2 skipped |
| pytest in a clean venv from the wheel, without PyTorch (NumPy 2.5.5, and again with NumPy 1.26.4) | — | 841 passed, 87 skipped (torch and CUDA tests) |

**Final regression.**

- **When:** 2026-12-16, 22:25–22:35, after the last code change.
- **Warnings:** zero in every build.
- **Logs:** `docs/audit/data/phase96/`.

**New in 9.3–9.6:**

- **C++:**
  - `tests/alloc` (7 cases);
  - `test_concurrency.cpp` (3);
  - `SosFilterFloat.*` (2).
- **Python:**
  - `test_phase93_memory.py` (16);
  - `test_phase95_coverage.py`;
  - `test_phase96_api.py`;
  - new assertions in existing files: filter-design zeros, YIN, Goertzel
    bound.

**Tests changed, each justified in its file:**

- **`SosMatchesThePlainRecursionBitForBit<float>`:** the reference is now
  the recursion in double, the new contract (B2).
- **Torch CUDA float16:** the test expected `TypeError` and now expects the
  CPU rule (B8).
- **Graph profiling:** `total_ns >= 0` replaces `> 0`, because one clock
  tick is 100 ns; the call count is still checked.
- **CUDA stream check:** `still_running` is made deterministic with a GPU
  spin, not removed.
- **Goertzel float bound:** tightened.

No test was removed, and no tolerance was widened.

## 8. Research reproducibility (the research and API validation)

See docs/audit/research-validation.md. The differentiable DSP work A/B/C experiment
compared three frontends:

- **A:** a fixed mel bank;
- **B:** a free Conv1d;
- **C:** a trained, constrained mel bank (`LearnableFilterBank`).

### 8.1 Reproduction

- **Determinism.** Data generation is bitwise reproducible, and training is
  deterministic within and across processes.
- **the differentiable DSP work numbers.** For seeds 0–4, 54 of the 60 stored accuracies are
  identical. Five differ by one test signal of 600, and one by nine; the
  re-runs used 6 threads instead of 12.
- **The §8 table** reproduces to within 0.003.
- **Final build.** C and B for seed 0 were re-trained with the final the differentiable DSP work
  build, after all 9.3–9.6 changes. Accuracies are identical
  (`docs/performance/data/phase9_research/recheck_final_build.json`).

### 8.2 Design audit

- **No leakage.** Train, validation and test sets are disjoint.
- **Split coupling.** They come from one random stream per seed, so
  resizing one set changes the others.
- **The "validation" set is never used for selection.**
- **Test-set tuning** cannot be ruled out, because no search code exists.
- **No trivial cue.** RMS and envelope probes score at chance.
- **Undocumented structure:**
  - the distractor tone is the only source of error;
  - in about 16 % of signals it falls in another class's band, which caps
    band-energy methods at about 0.89;
  - −10 dB is mild for narrow bands, about +5 dB in-band SNR.

### 8.3 Main results

10 seeds, independent 2000-signal test sets, mean ± 95 % t-interval:

| Frontend | 0 dB | −10 dB | −15 dB |
|---|---|---|---|
| A, fixed mel bank | 0.689 ± 0.009 | 0.622 ± 0.029 | 0.337 ± 0.036 |
| B, Conv1d | 0.871 ± 0.006 | 0.382 ± 0.072 | 0.195 ± 0.046 |
| C, trained mel bank | 0.753 ± 0.014 | 0.652 ± 0.047 | 0.309 ± 0.056 |

Paired per seed, C − A is:

| Noise | C − A |
|---|---|
| 0 dB | +0.064 ± 0.013 |
| −10 dB | +0.030 ± 0.025 |
| −15 dB | −0.028 ± 0.065 (no gain) |

### 8.4 Status of the differentiable DSP work claims

The measurements hold. B is best at the training noise level and collapses
at −10 dB, C is above A down to −10 dB, and C costs 1.28× B per step.

**The central interpretation does not hold.** the differentiable DSP work said that "the
constraints trade in-distribution accuracy for robustness". The ablations
show this is an artefact of one learning rate shared by frontend and
backbone:

- **B at 0.1× the frontend learning rate** holds 0.807 at −10 dB.
- **An unconstrained 1040-tap FIR** trained at 0.1× reaches 0.854 at 0 dB
  and 0.845 at −10 dB, ahead of C on both.
- **Re-centring the backbone's log-energy features** restores the collapsed
  models to 0.84–0.87. The backbone is miscalibrated; the information is
  still there.
- **Why C's centres do not reach the class bands:**
  - co-adapted local minima, with noise-dominated centre gradients, not
    saturation;
  - a 10× frontend learning rate places all six classes in every seed.

docs/differentiable-dsp-report.md §8 now carries a correction note.

### 8.5 Disclosed limitations

- **Analyses added after interim results:** two (`FIR_mel_lr0.1` and the
  feature-shift diagnostic), disclosed.
- **Scope:** one synthetic task, one backbone.
- **Distributions:** bimodal across seeds for B-type models at high noise,
  so those intervals are approximate.

### 8.6 Performance

**Fixed taps.** `torch.nn.functional.conv1d` gives identical accuracy and
is 4.2× faster for inference than the mdDSP operator (1.51 vs 6.30 ms,
batch 64, 6 threads). This differs from the single-filter case of §5, where
mdDSP's FIR is 6–9× faster than `conv1d`:

- A 16-filter bank over a batch is one multi-output-channel convolution,
  which PyTorch's convolution kernels handle as a matrix product.
- mdDSP runs one FIR per filter and row.

A bank-level kernel is a future optimization work candidate.

**Peak training memory.** The research runs used the build from before the
the memory-safety review FilterBank fix (S3). Their peak training memory for C (267 MiB,
1.39× B) therefore includes the broadcast copy that S3 removed, which
lowered allocated bytes by 12–23 %. Accuracies are unaffected: the S3
gradients are bitwise identical, as the final-build re-train confirms.

## 9. Public API stability

**API consistency audit (C++ / NumPy / PyTorch).** These were verified
consistent:

- output dtypes for 16 operators × 6 input dtypes;
- CPU bit-identity between the NumPy and torch APIs;
- default parameters;
- CUDA error behaviour.

Findings and their status:

| ID | Finding | Status |
|---|---|---|
| B1 | NumPy API ignored PyTorch's lazy negative/conjugate bits (wrong sign, silently) | Resolved |
| B2 | float32 SOS precision differed between entry points | Resolved |
| B3 | torch truncated non-integer sizes | Resolved |
| B4 | torch `irfft(n<0)` raised RuntimeError | Resolved (ValueError) |
| B5 | torch `convolve(mode="valid")` with a long kernel raised | Resolved |
| B6 | positional parameter order differs between the NumPy and torch APIs (`stft`, `istft`, `fft`, `irfft`) | Deferred with justification: fixing it breaks positional callers. Recommendation for 1.0: keyword-only parameters after the signal in both APIs; documented in docs/guide/torch.md |
| B7 | keyword names differ (`fs`/`sample_rate`, `nperseg`/`n_fft`, C++ vs Python names) | Deferred with justification: SciPy/librosa compatibility; renaming is breaking. Aliases and a name map are recommended |
| B8 | CUDA dtype rule differed from the CPU rule | Resolved |
| B9 | error messages named the wrong operator | Resolved |
| B10 | non-tensor input to torch gave StopIteration/AttributeError | Resolved (TypeError) |
| B11 | `out=` availability | Documented |
| B12 | mixed-precision rules; `fir_filter(auto)` vs streaming `FirFilter` above 640 taps | Documented |
| B13 | `Graph` defaults to float32, filters to float64 | Deferred (breaking). Documented |
| B14 | thread-safety statements | Consistent |

**Stability levels.** Statuses are documented in
docs/policy/api-stability.md and in the feature table of the documentation
audit:

| Status | Areas |
|---|---|
| Stable (Windows x86-64) | CPU FFT family, filters and design, spectral estimation, audio features, adaptive filters, streaming, float64 graph |
| Experimental | `mddsp.torch` (differentiable DSP, `torch.compile` with aot_eager only), AVX-512 (opt-in), the `backend="auto"` cost model, NEON (never executed) |
| Partially supported | CUDA (complex FFT, power-of-two lengths; torch rfft/irfft), real-time use (allocation-free paths, no worst-case latency bound) |
| Planned | Jetson (instructions only) |
| Unsupported | Metal |

**Behaviour changes in [Unreleased]** (CHANGELOG):

- float32 recursive filters (now double internally);
- `fir_filter` "auto";
- several error types.

Under the project's pre-1.0 policy, the next release is 0.10.0.

**Documentation integrity.** A read-only audit compared every document
with the code and found:

- 6 High items: graph bit identity, unconditional bit-identity claims,
  "real-time" wording, the stale ADR-0019, NEON status contradictions, and
  a non-existent AVX-512 FIR kernel;
- 8 Medium items;
- about 20 Low items.

All were corrected in the 9.6 documentation pass (summary in §11).

**Release hygiene.**

- **Fixed:**
  - third-party notices (pybind11 in wheels);
  - local absolute paths with the user name in stored logs (scrubbed);
  - the NumPy floor (fallback);
  - `.gitignore` safety patterns;
  - sdist size.
- **Version** is consistent at 0.9.0 in all five places.
- **Licences:** no vendored code. GoogleTest, cuFFT, FFTW, NumPy, SciPy,
  PyTorch and JAX are used only for building, testing or benchmarking.
  Redistributing a CUDA build falls under the NVIDIA CUDA EULA (noted in
  THIRD_PARTY_NOTICES.md).

## 10. Release blockers

| # | Blocker | Owner | How to close |
|---|---|---|---|
| R1 | Linux, macOS and ARM64 builds and tests never executed | user approval needed (commit and push) | run CI once; all jobs green |
| R2 | ThreadSanitizer never run | same | CI `clang-tsan` job |
| R3 | CUDA Compute Sanitizer never ran successfully | administrator setting on Windows, or a Linux GPU machine | memcheck, racecheck, initcheck, synccheck over `test_cuda` and the CUDA pytest cases |
| R4 | Doxygen never run | CI `docs` job | run Doxygen once and review its warnings. Sphinx itself was verified locally: `-W` with no suppressed warnings builds cleanly (Sphinx 9.1.1, MyST 5.2.0) |

None of these is a known defect. Each is missing evidence.

## 11. Remaining technical debt

- **Performance (future optimization work candidates):**
  - SIMD mixed-radix FFT;
  - odd-length real FFT;
  - native CUDA real-input FFT;
  - `parallel_for` waking all workers;
  - GIL release in the analysis bindings;
  - the scalar direct `convolve`;
  - the Kalman per-step allocations;
  - a filter-bank-level FIR kernel: PyTorch's `conv1d` is 4.2× faster for
    a 16-filter bank, §8.6.
- **API before 1.0:**
  - keyword-only parameters (B6);
  - name aliases (B7);
  - the `Graph` default dtype (B13);
  - private PyTorch APIs in `_ops.py`, which pin the supported PyTorch
    range (only 2.11 was tested; the declared floor is 2.4).
- **Robustness (Low):**
  - padding for masked loads (P4);
  - overflow caps (P7);
  - lock-free `static_assert` (P8);
  - multi-GPU guard (P2);
  - CUDA exception safety (P3).
- **Tests (Low):**
  - the any-length FFT above n = 1009 against a high-precision reference;
  - C++ tests for the FFT cost model.
- **Benchmarks:**
  - repeated, interleaved C++ runs for the AVX-512 decision, the FIR
    crossover table and the cost-model regret;
  - `run_all.py` coverage;
  - a source revision in result metadata (impossible without commits).
- **Platform:**
  - `CMAKE_CUDA_ARCHITECTURES=native` in installed libraries;
  - header-only templates compiled under consumer flags.

## 12. Evidence index

| Topic | Report | Data and logs | Tests and scripts |
|---|---|---|---|
| Architecture audit | docs/audit/architecture-review.md | — | `tests/python/test_audit_phase9_fixes.py` |
| Numerical correctness | docs/audit/numerical-accuracy.md | `docs/performance/data/` (accuracy) | `tests/python/test_phase92_regressions.py`, `tests/unit/test_phase92.cpp`, `tests/numerical/` |
| Memory safety | docs/audit/memory-safety.md | `docs/audit/data/phase93/`, `phase9.3-baseline-manifest.txt`, `docs/performance/data/phase93_filterbank_memory.json` | `tests/alloc/`, `tests/unit/test_concurrency.cpp`, `tests/python/test_phase93_memory.py` |
| Performance | docs/audit/performance-validation.md | `docs/performance/data/phase94_*.json` | `benchmarks/python/phase94_*.py`, `regression_suite.py` |
| Platforms and packaging | docs/audit/platform-validation.md | `docs/audit/data/phase95/` | `tests/package/consumer/`, `.github/workflows/ci.yml` |
| Research | docs/audit/research-validation.md | `docs/performance/data/phase9_research/` | `benchmarks/python/phase9_research.py` |
| API and documentation | this report §9 | — | `tests/python/test_phase96_api.py`, `tests/python/test_phase95_coverage.py` |
| Guides | docs/guide/memory.md, docs/guide/edge-hardware.md | — | — |
| Changes | CHANGELOG.md [Unreleased] | — | — |
