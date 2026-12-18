# Platform and packaging validation

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

> **the CI validation update (2026-12-17).** CI has run twice (run 49997696345 on
> `54be897`, run 50044315545 on `c97e861`). The CI rows of §2 and §6 are updated with its results;
> everything else is as of the platform validation. Fixes for the failed jobs are local
> only until the next CI run: see
> [phase9.7-ci-resolution.md](ci-validation.md).

Date: 2026-12-16. Starting point: the end of the performance validation
([performance validation](performance-validation.md)); the memory-safety review
memory-safety fixes are kept.

**Summary.**

- **One physical machine.** Everything verified in this review ran on one
  machine: Windows 11 x64, AMD Ryzen 9 7900 (AVX2 and AVX-512), NVIDIA RTX 5070.
- **Not executed:** Linux, macOS and ARM64. There is no WSL, container
  runtime, emulator or ARM device on this machine, and the repository has no
  commits, so CI has never run. Those rows of the matrix below therefore say
  "Configured but not executed", never "Verified".
- **Windows GCC is not Linux GCC.** The Windows GCC results are from MinGW-w64
  GCC 14.2 on Windows. They are not evidence for Linux GCC.

## 1. Validation states

The matrix uses exactly these states:

| State | Meaning here |
|---|---|
| Verified on physical hardware | built and the full test suite passed on the machine above |
| Verified in CI | passed in a CI run (the CI validation: run 49997696345; see the CI rows below) |
| Verified in virtualized environment | **none**: no VM, WSL or container was available or installed |
| Cross-compiled only | **none**: no cross-compiler for another target was available |
| Configured but not executed | build/CI configuration exists and was reviewed, but nothing ran |
| Failed | ran and failed |
| Unsupported | not supported by design |

## 2. Compiler and build matrix

Test counts are from the final run of this review (2026-12-16, 22:25–22:35),
after every code change:

- 253 C++ tests in non-Debug builds; 255 in MSVC Debug, which adds two
  debug-iterator and allocation tests.
- "passed" includes the skips listed: 1 in CUDA builds (the "no backend"
  test, which needs a build without CUDA); 9 in the GCC builds, which are
  built without CUDA, so the CUDA tests skip.
- pytest: 1168 passed, 2 skipped (a CUDA-less path, and a second GPU).

| Platform | Compiler | Configuration | CUDA | Result | State |
|---|---|---|---|---|---|
| Windows 11 x64 | MSVC 19.44 | Release, `/W4 /WX` (msvc-release, audit-msvc) | ON, nvcc 13.5.79, sm_120 | ctest 253/253 (1 skipped), pytest 1168 passed + 2 skipped | Verified on physical hardware |
| Windows 11 x64 | MSVC 19.44 | Debug (msvc-debug) | ON | ctest 255/255 (1 skipped) | Verified on physical hardware |
| Windows 11 x64 | MSVC 19.44 | Debug + AddressSanitizer (msvc-asan) | ON | ctest 253/253 (1 skipped) | Verified on physical hardware |
| Windows 11 x64 | MinGW-w64 GCC 14.2 | Release, `-Werror` (gcc14-release) | OFF | ctest 253/253 (9 CUDA tests skipped) | Verified on physical hardware |
| Windows 11 x64 | MinGW-w64 GCC 14.2 | Debug + UBSan, trap mode (gcc-ubsan) | OFF | ctest 253/253 (9 CUDA tests skipped) | Verified on physical hardware |
| Windows x64, CI | MinGW-w64 GCC (runner's) | Release; Debug + UBSan | OFF | 253/253 each (run 49997696345) | Verified in CI |
| Windows x64, CI | MSVC (runner's) | Release; Debug | OFF | run 1: build error C4661; run 2 (50044315545): 251/262 and 253/264 passed, 11 skipped (CUDA, AArch64) | Verified in CI |
| Ubuntu 24.04 x64 | GCC 13 | Release | OFF | 253/253 (run 49997696345) | Verified in CI |
| Ubuntu 24.04 x64 | Clang 18 | Release | OFF | run 1: build error (CI-002, fixed); run 2: builds, 1 test failed (CI-013) | Failed; fix local only (CI-013) |
| Ubuntu 24.04 x64 | GCC 13 | Debug + ASan/UBSan | OFF | run 1: 7 allocation tests failed (CI-003); run 2: 251 passed, 11 skipped | Verified in CI |
| Ubuntu 24.04 x64 | Clang 18 | RelWithDebInfo + ThreadSanitizer | OFF | run 1: compile error (CI-002); run 2: link error, duplicate operator new (CI-014); no TSan test has run | Failed; fix local only (CI-014) |
| Ubuntu 24.04 ARM64 | GCC 13 | Release (NEON kernels) | OFF | 253/253; NEON kernels compiled and the NEON FIR test ran (run 49997696345) | Verified in CI |
| macOS arm64 (macos-26) | Apple Clang | Release (NEON kernels) | — | run 1: could not start (CI-005); run 2: 250 passed, 2 failed (CI-013, CI-015), 10 skipped; NEON selected and bit-identical | Failed; fixes local only |
| Linux x64 + CUDA | any | — | ON | — | Configured but not executed (no CI GPU runner exists) |
| NVIDIA Jetson Orin | GCC ≥ 11 + nvcc | sm_87 | ON | — | Configured but not executed (instructions only, docs/guide/edge-hardware.md) |
| macOS + GPU | — | Metal | — | — | Unsupported (design only, ADR-0017) |
| Any | Clang on Windows | — | — | — | Not available on this machine (clang-tidy only); not tested |

**Compiler warnings.** All five local builds compile with zero warnings:
- MSVC `/W4 /WX`;
- GCC `-Wall -Wextra -Wconversion -Werror` in Release.

## 3. CPU backends

| Backend | How it is selected | Evidence | State |
|---|---|---|---|
| Scalar kernels | always available; reference operation order | `test_simd.cpp` (memcmp against scalar), whole suite with `simd=scalar` cases | Verified on physical hardware |
| AVX2 FFT and FIR | default on x86-64 with AVX2 | memcmp tests in `test_simd.cpp`, `test_threads.cpp` | Verified on physical hardware (MSVC and MinGW GCC) |
| AVX-512 FFT | opt-in (`SimdLevel::avx512`); FIR falls back to AVX2 | `test_simd.cpp` (the CPU supports AVX-512) | Verified on physical hardware |
| Thread pool (batches, radix-2 N ≥ 2^15, FilterBank) | `workers=` / `ThreadPool&` | `test_threads.cpp`, `test_concurrency.cpp` (the memory-safety review), Python concurrency tests | Verified on physical hardware. ThreadSanitizer: Configured but not executed |
| NEON FFT and FIR | automatic on AArch64 | the CI validation: compiled, selected and bit-identical to the scalar path on GitHub-hosted `ubuntu-24.04-arm` (runs 1 and 2) and `macos-26` Apple Silicon (run 2) | Verified in CI (Linux AArch64, Apple Silicon); Jetson not executed |
| CUDA complex FFT (power-of-two lengths) | `backend="cuda"`, torch CUDA tensors | `test_cuda.cpp`, CUDA tests in pytest (bit-identical to the CPU), up to 2^22 | Verified on physical hardware (one RTX 5070, sm_120) |

## 4. Python and optional dependencies

| Check | Result | State |
|---|---|---|
| `import mddsp` without PyTorch, torchaudio or JAX | imports, `sys.modules` contains neither torch nor jax; `import mddsp.torch` raises an `ImportError` that names `mddsp[torch]` | Verified on physical hardware |
| Test suite in a clean venv with no PyTorch | 841 passed, 87 skipped; every skip is a torch import or a CUDA requirement (`docs/audit/data/phase95/clean_install_no_torch.txt`) | Verified on physical hardware |
| Oldest NumPy installable on Python 3.12: NumPy 1.26.4 with SciPy 1.13.1 | 841 passed, 87 skipped (`numpy126_install.txt`) | Verified on physical hardware |
| NumPy 1.22–1.24 (the declared floor) | not installable on Python 3.12. `np.exceptions.AxisError` (NumPy ≥ 1.25) was used unconditionally; there is now a fallback to `np.AxisError` (`_layout.py`) | Configured but not executed |
| Python 3.9–3.11 (declared `requires-python >= 3.9`) | only Python 3.12 is installed | Configured but not executed (wheel matrix in `wheels.yml`) |
| PyTorch 2.11.0+cu128 (CPU and CUDA), torchaudio 2.11 | full suite | Verified on physical hardware |
| PyTorch 2.4–2.10 (declared floor `torch>=2.4`) | untested. The code uses private APIs (`torch._C._len_torch_*_stack`, `torch._functorch.pyfunctorch`, `torch.cuda._sleep` in a test) that can change between versions | Configured but not executed |
| JAX 0.12.1 (CPU) | used only in the DLPack interoperability test, as required | Verified on physical hardware |

torch, torchaudio and JAX are not run-time dependencies. `pyproject.toml`
declares only `numpy>=1.22`, with torch as the optional extra `mddsp[torch]`.

## 5. Autograd and framework compatibility

| Check | Evidence | State |
|---|---|---|
| Reverse-mode gradients of the operators in `DIFFERENTIABLE_OPERATORS` | `torch.autograd.gradcheck` / `gradgradcheck` in `test_torch_autograd.py`; analytic VJPs compared with PyTorch's own operators (stft, conv1d, fft) | Verified on physical hardware (CPU and CUDA) |
| CUDA rfft/irfft gradients | gradcheck on CUDA, including n = 1 (the numerical accuracy review) | Verified on physical hardware |
| Forward mode (`jvp`, `jacfwd`), `torch.func.grad` | raise an explicit error (documented) | Verified on physical hardware (the error) |
| `torch.compile` | `backend="aot_eager", fullgraph=True` only (`test_torch_integration.py`); Inductor is not tested | Verified on physical hardware for aot_eager |
| DLPack import (PyTorch CPU, JAX CPU) through the NumPy API | zero-copy; the producer is kept alive. **Fixed in this review:** lazily negated or conjugated tensors were read without the sign (B1) | Verified on physical hardware |

## 6. Sanitizers

| Sanitizer | Build | Result | State |
|---|---|---|---|
| AddressSanitizer (MSVC) | msvc-asan, Debug | 253/253, no reports | Verified on physical hardware |
| UndefinedBehaviorSanitizer (GCC, trap mode) | gcc-ubsan, Debug | 253/253. In trap mode a UB check stops the process instead of reporting, so no trap means no UB was detected. This build found the MinGW AVX stack-alignment fault (the memory-safety review, S1) | Verified on physical hardware |
| ASan + UBSan (GCC, Linux) | CI job | run 1: 7 allocation tests failed (CI-003); run 2: passed | Verified in CI |
| ThreadSanitizer | CI job (Clang 18, Linux) | not available on Windows (MSVC and MinGW have no TSan); run 1 did not compile (CI-002), run 2 did not link (CI-014) | Failed (build); no TSan test has run |
| CUDA Compute Sanitizer 13.5.76 (memcheck, racecheck, initcheck, synccheck) | msvc-release CUDA tests | cannot attach: "Failed to initialize WDDM debugger interface" and "Device not supported". Enabling the interface needs an administrator change to a system setting, which was not made (`docs/audit/data/phase93/`) | Failed (tool could not run; no finding about the code either way) |

## 7. Packaging

All packaging checks ran outside the repository, in temporary directories,
with virtual environments that were created for the purpose and then left
in the scratch directory. Nothing was published.

| Check | Result | State |
|---|---|---|
| `python -m build` (sdist, then wheel built from the sdist, CUDA OFF) | succeeds; sdist 936 KB / 344 files, wheel 549 KB / 28 files (final source tree) (`packaging_build.txt`, `packaging_contents.txt`) | Verified on physical hardware |
| sdist content | sources, headers, bindings, tests, docs, benchmarks; no `.venv`, build output, binaries or caches | Verified on physical hardware |
| Wheel content | the package, the compiled extension, `LICENSE`, `THIRD_PARTY_NOTICES.md` | Verified on physical hardware |
| Clean install of the wheel and test run (no torch) | §4 | Verified on physical hardware |
| `cmake --install` and an external `find_package(mdDSP 0.9)` consumer (`tests/package/consumer`) | built and run with MSVC (CUDA OFF), MSVC + CUDA (the consumer then needs the CUDA toolkit, via `find_dependency(CUDAToolkit)`), and MinGW GCC 14.2 (`cmake_install_consumer.txt`) | Verified on physical hardware |
| Same on Linux and macOS | `package` CI job | Linux and Windows: Verified in CI (run 49997696345: clean venv 841 passed / 87 skipped; CMake consumer ran). macOS: not in the job |
| Wheels for other platforms (cibuildwheel) | `wheels.yml` | Configured but not executed |

**Defects found and fixed.**

| # | Severity | Defect | Fix |
|---|---|---|---|
| P1 | High | pybind11 (BSD-3-Clause) is compiled into every wheel's extension, but its notice was not shipped. The licence requires that notice in binary distributions | `THIRD_PARTY_NOTICES.md` (pybind11 licence text; the CUDA runtime note for CUDA builds), listed in `license-files`, and installed by `cmake --install` together with `LICENSE` (`share/doc/mddsp`) |
| P2 | Medium | `np.exceptions.AxisError` needs NumPy ≥ 1.25, but the declared floor is 1.22, so an invalid axis raised `AttributeError` on 1.22–1.24 | fallback to `np.AxisError` in `_layout.py` |
| P3 | Low | the sdist carried 6 MB of raw per-run research logs | `sdist.exclude` for `docs/performance/data/phase9_research/*.jsonl`. They stay in the repository as evidence. The sdist went from 3.08 MB to 0.81 MB at the time; 0.94 MB with the final tree |
| P4 | Low | `find_package(mdDSP)` had never been exercised; `LICENSE` was not installed | consumer project + CI job; `LICENSE` installed |

**Still open (documented, not fixed).**

- `CMAKE_CUDA_ARCHITECTURES=native` (the default) bakes the build machine's
  GPU into an installed CUDA library.
- Header-only templates (`rows.hpp`, `filter_bank.hpp`, `ring_buffer.hpp`)
  compile under the consumer's flags. The project's rejection of fast-math
  does not reach them.

## 8. Test-quality audit

An independent read-only review covered:

- 173 C++ test macros;
- 1142 Python test items;
- every skip and its condition;
- the reference used by each test.

The full report is summarised here; the fixes are listed in the table.

**Inventory.**

- Every library module has tests against an independent reference (SciPy,
  NumPy, mpmath, torch, closed forms), except two:
  - the FFT cost model (`mddsp.tuning`), which is self-consistent by nature;
  - the any-length FFT above n = 1009, checked float vs double only.
- The torch layer is largely checked for parity with the NumPy API, which is
  itself checked against references.

**Code that cannot run here.**

- The NEON kernels.
- The Linux `/proc` branch of a thread-count test.
- The two-GPU test.
- The "no CUDA" Python path (the extension is the CUDA build).

**Gaps closed in this review** (all new tests compare with an independent
reference):

| Gap | Severity | Closed by |
|---|---|---|
| `backend="auto"` choosing the CUDA executor never ran | High | `test_auto_backend_with_a_cuda_capable_model_gives_the_cpu_result` (calibrated model with CUDA; non-power-of-two sizes must not reach CUDA) |
| Never called: torch `power_to_db`, `normalize_peak`, `highpass`, `bandpass`, `bandstop`; NumPy `highpass`, `peak_scale`, `rms_scale`, `mel_to_hz`, `bessel_i0`, `impulse`, `triangle` | High | `tests/python/test_phase95_coverage.py`: compared with SciPy, closed forms or `np.i0` |
| LFCC values never checked (shape only) | High | `test_lfcc_matches_its_definition`: independent linear filterbank, power spectrum, dB and DCT-II (rel < 1e-12) |
| Filter-design zeros computed but not compared with SciPy | Medium | `test_iir_designs_match_scipy` now compares the zeros (all 20 family/band pairs) |
| Levinson reflection coefficients and error discarded | Medium | `test_levinson_reflection_coefficients_and_prediction_error` |
| VAD checked only as "something is active" | Medium | `test_voice_activity_separates_noise_from_tone` |
| `YinMarksNoiseUnvoiced` passed vacuously on an empty track | Medium | `ASSERT_FALSE(track.f0.empty())` |
| Goertzel float tolerance about 2^29 times too loose (it used u_float for a recursion that runs in double) | Medium | the bound uses u_double for the recursion and u_T for the output rounding |
| Timing-dependent assertions | Medium | `total_ns > 0` → `>= 0` (a step can be shorter than one clock tick; `calls == 10` is still checked); the "stream still running" check is kept and made deterministic by queueing a GPU spin first |
| Test isolation: the process-wide FFT cost model leaked from one test into later ones; two gradient tests used the global RNG | Medium | fixture restoring the model; local seeded generators |
| `pytest.raises(Exception)` for a requires-grad producer | Low | `TypeError, match="DLPack"` (B1) |
| `opcheck` covered 5 of the 16 registered operators | Low | all 16 in `TestRegistration.test_opcheck` |

**Open, deferred with justification.**

- **Large-n any-length FFT** (n > 1009): no independent high-precision
  reference. The accuracy study of the numerical accuracy review covers the error growth, but no
  per-test bound.
- **No direct C++ tests for `tuning/fft_cost_model.hpp`.** It is exercised
  through Python.
- **`spectral::rfft_frequencies` (C++)** is not bound and not tested.
- **`cuda::PinnedBuffer`** is never used.
- **Python concurrency tests (`test_api.py`) start threads without a
  barrier**, so they may barely overlap. They still compare each thread's
  result with the serial one; `_hammer` uses a `Barrier`. The C++ tests in
  `test_concurrency.cpp` now start all threads together (`std::latch`).

## 9. CI review

**Changes to `.github/workflows/ci.yml`:**

- **MinGW-w64 GCC jobs:** Release, and Debug with UBSan, on `windows-2022`.
  These mirror the configurations verified locally; the MSVC environment
  step now runs only for MSVC jobs.
- **New `package` job** (Ubuntu and Windows):
  - builds the sdist and the wheel;
  - installs the wheel into a clean venv without PyTorch;
  - asserts that `import mddsp` does not import torch or jax;
  - runs the test suite outside the source tree;
  - installs the C++ library and builds and runs the external consumer.
- **`MDDSP_SANITIZE=undefined`** is now listed among the cache values.

**Unchanged and noted:**

- **No GPU runner**, so CUDA is tested only locally.
- **The `docs` job runs Sphinx with `-W`**, but `docs/conf.py` suppresses
  `myst.xref_missing`, so broken cross-references do not fail the build
  (addressed in the research and API validation).
- **Doxygen has never run.**
- **CI has never run**: the repository has no commits, and pushing needs the
  maintainer's approval. Every CI row above is therefore "Configured but not
  executed".

## 10. Edge hardware

The new `docs/guide/edge-hardware.md` covers NVIDIA Jetson Orin, Apple
Silicon and generic ARM64 Linux. For each it gives:

- what is shared with x86-64 and what differs (NEON kernels, the CUDA
  architecture, unified memory, the cost-model calibration);
- build commands;
- what a device report should contain.

Every statement on that page is marked unexecuted. The previous Jetson page
said that NEON kernels were not implemented and that results were identical
on every platform. Both statements were wrong, so the page now points to the
new guide.

## 11. Readiness impact

Linux, macOS, ARM64, ThreadSanitizer and Compute Sanitizer remain
unvalidated. Under the release-readiness rules, this alone rules out "READY
FOR future optimization work" (docs/validation-summary.md). To close the gap:

1. **Run CI once:** commit and push, after the maintainer approves. That executes
   the Linux, macOS arm64, Ubuntu ARM64 (NEON), TSan, ASan/UBSan and
   packaging jobs.
2. **Run Compute Sanitizer.** On Windows this needs the WDDM debugger
   interface enabled by an administrator; on Linux it works without it.
3. **Optionally,** report from a Jetson Orin following
   docs/guide/edge-hardware.md.

## 12. Evidence

- Packaging and installs: `docs/audit/data/phase95/`
  - `packaging_build.txt`
  - `packaging_contents.txt`
  - `clean_install_no_torch.txt`
  - `numpy126_install.txt`
  - `cmake_install_consumer.txt`
- Sanitizers: `docs/audit/data/phase93/`
  - `ctest_gcc_ubsan_debug.txt`
  - `sanitizer_*.txt`
- Consumer project: `tests/package/consumer/`
- New tests:
  - `tests/python/test_phase95_coverage.py`
  - `tests/python/test_phase96_api.py`
  - `SosFilterFloat.*` in `tests/unit/test_filters.cpp`
