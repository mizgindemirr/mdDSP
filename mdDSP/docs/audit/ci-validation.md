# CI validation and failure resolution

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-17.

- Baseline: commit `54be897` ("Initial mdDSP the research and API validation baseline"), the first
  push to the repository.
- First CI run: GitHub Actions run 49997696345.
- Issue details: [issue-registry.md](issue-registry.md).

The final recorded run (50062047163, commit `2a3a651`) passed all 19
jobs. The following sections retain the final acceptance evidence and the
three earlier runs. GPU, physical edge hardware, Doxygen warnings and
wheel distribution validation remained outside that result.

## -2. Final acceptance audit: CI run 50062047163

### -2.1 Evidence

- **Collection.** All read-only, with the GitHub CLI:
  - `gh run view 50062047163` (summary and `--json jobs`);
  - `gh run view 50062047163 --job <id> --log` for each of the 19 jobs.
- **Archive.** `data/phase97/run4/`; per-job test states in
  `data/phase97/run4/test_states.txt`.
- **Run.** Event `push`, status `completed`, conclusion `success`; 19 jobs
  `success`.
- **Annotations.** The only one is GitHub's notice of macOS arm64 queue
  times. There is no Node.js 20 warning.

### -2.2 Test execution per job

| Job | Passed | Failed | Skipped | Not executed |
|---|---|---|---|---|
| C++ windows-2022 msvc Release | 258 | 0 | 11 | 0 |
| C++ windows-2022 msvc Debug | 260 | 0 | 11 | 0 |
| C++ windows-2022 mingw-gcc Release | 258 | 0 | 11 | 0 |
| C++ windows-2022 mingw-gcc-ubsan Debug | 258 | 0 | 11 | 0 |
| C++ ubuntu-24.04 gcc Release | 258 | 0 | 11 | 0 |
| C++ ubuntu-24.04 gcc-asan Debug | 258 | 0 | 11 | 0 |
| C++ ubuntu-24.04 clang Release | 258 | 0 | 11 | 0 |
| C++ ubuntu-24.04 clang-tsan RelWithDebInfo | 256 | 0 | 13 | 0 |
| C++ ubuntu-24.04-arm gcc Release | 259 | 0 | 10 | 0 |
| C++ macos-26 apple-clang Release | 258 | 0 | 11 | 0 |
| Python ubuntu-24.04 / ubuntu-24.04-arm / windows-2022 | 842 | 0 | 87 | 0 |
| Python macos-26 | 841 | 0 | 88 | 0 |
| Python + PyTorch (CPU) ubuntu-24.04 / windows-2022 | 1118 | 0 | 37 | 0 |
| Packaging ubuntu-24.04 / windows-2022 | 842 | 0 | 87 | 0 |
| Documentation | Sphinx `-W`: build succeeded | — | — | Doxygen 1.9.8: 191 warnings (non-fatal, CI-017) |

**Skip reasons**, from the logs:

- **C++, every job:** 10 CUDA tests (no backend, no GPU).
- **C++, x86-64 jobs:** `Simd.AArch64SelectsNeon`.
- **macOS C++:** the 4097-thread test (EAGAIN; `kern.num_taskthreads` 3072).
- **TSan:** the two failure-injection tests (hook backend).
- **Python without PyTorch:** 78 PyTorch tests; 10 CUDA or two-GPU tests;
  on macOS also the native-thread-count test.
- **Python with PyTorch:** 35 CUDA or two-GPU tests; 1 torchaudio test;
  1 JAX test.
- **Interpretation.**
  - No skip is counted as a pass.
  - No CUDA skip is counted as GPU validation; CUDA was validated only on
    the development machine's RTX 5070.

### -2.3 Closure of the remaining issues

| Issue | Remote evidence (run 4) | Result |
|---|---|---|
| CI-020 | Clang 18 configure: "MDDSP_SIZED_DEALLOCATION_BY_DEFAULT - Failed", "…_WITH_FLAG - Success", flag enabled; `mddsp_alloc_tests` built; all allocation tests pass in Clang Release, and in TSan except the two injection tests (skipped) | VERIFIED |
| CI-021 | The Linux Clang assembly line is `callq _Znwm@PLT`, the predicted parser blind spot. Object, assembly and IR columns agree for all 8 probes on Clang 18 (Release and TSan jobs) and Apple Clang 21; object and assembly agree for GCC 13 (x64, arm64) and MinGW GCC 14. Escaped probes have 1 reference everywhere | VERIFIED |
| CI-013 | `AllocationInstrumentation.*` pass with Clang 18, Apple Clang 21, GCC 13, MinGW GCC 14 and MSVC. The seven zero-allocation tests pass everywhere, including under TSan with the hook backend | VERIFIED |
| CI-014 | TSan job links, smoke test passes (`vm.mmap_rnd_bits=28`, no workaround needed), 256 tests run, 0 failures, no ThreadSanitizer report. Includes every `ThreadPool`, `Threads`, `Concurrency` test and the 4097-thread test | VERIFIED |
| CI-022 | No diagnostic ran without its binary; `mmap_rnd_bits` read correctly | VERIFIED |
| CI-001…CI-009, CI-011, CI-012, CI-015, CI-016, CI-018 | Still green in run 4. The macOS pole report is unchanged (matched 2.765e-16, maximum 4.710e-16). macOS still skips only the 4097-thread test | remain resolved |

The elision table for every compiler is in the registry's closure section.

### -2.4 Acceptance criteria

**the CI validation scope (iteration 1).**

| Criterion | Evidence | Met |
|---|---|---|
| All confirmed CI defects fixed | CI-001…CI-006 and the 16 found later: 19 verified or closed; CI-010, CI-017, CI-019 deliberately carried (registry) | yes |
| MSVC Release and Debug builds passing | 258 / 260 passed | yes |
| Clang Release builds passing | 258 passed | yes |
| ASan mismatch resolved without suppression | gcc-asan 258 passed; no `ASAN_OPTIONS`, suppression or linker override anywhere in CI or CMake | yes |
| All allocation tests passing | 19/19 in 9 C++ jobs; 17 passed + 2 skipped (injection) under TSan | yes, with the TSan skips recorded |
| TSan tests actually executed | 256 of 269 executed, 0 failures, no reports | yes |
| Documentation build passing with warnings as errors | Sphinx `-W` succeeded; Doxygen ran (warnings tracked, not fatal) | yes for Sphinx; the Doxygen debt is CI-017 |
| macOS runner configuration validated | `macos-26`, runner.arch ARM64, `uname -m` arm64, both macOS jobs green | yes |
| Previously passing jobs remain passing | all 11 jobs green in run 1 are green in runs 2, 3 and 4 | yes |
| No new correctness regressions | all local builds and all CI jobs green; no DSP algorithm changed | yes |
| Actual CI evidence obtained | four archived runs | yes |

**Iterations 2 and 3.**

| Criterion | Evidence | Met |
|---|---|---|
| Allocation measurement reliable across compilers | positive, negative and elision controls pass on GCC, Clang, Apple Clang and MSVC; the probe is consistent across object, assembly and IR | yes |
| macOS Apple Clang Release passing | 258 passed | yes |
| ThreadSanitizer build and actual test execution passing | yes (above) | yes |
| macOS Python IIR numerical correctness passing | `bandpass-ellip` passes; matched pole error 2.765e-16 | yes |
| Sized deallocation tests remain functional | the sized, unsized, aligned, scalar and array forms run in every job | yes |
| Allocation elision probes trustworthy | three independent columns agree | yes |
| No unresolved sanitizer findings | ASan, UBSan and TSan clean | yes |
| No weakened assertions or hidden failures | see below | yes |

**Changed assertions, listed openly.**
- New positive controls use "at least one allocation per call", because
  MSVC debug containers allocate a proxy.
- The 4097-thread test reports SKIPPED only on EAGAIN.
- Root comparisons pair roots one to one instead of sorting, with the same
  tolerances.
- MSVC Debug starts the injection loop at the second allocation (CI-019).
- No pre-existing tolerance was widened and no test was removed.

### -2.5 The four iterations

| Run | Commit | Jobs passed | What it found | Engineering outcome |
|---|---|---|---|---|
| 1: 49997696345 | `54be897` (baseline) | 11 / 19 (6 failed, 2 cancelled) | MSVC CPU-only template instantiation; Clang unused field; ASan mismatch in the test's operator replacement; docs without PyTorch; retired `macos-14`; Node 20 actions | CPU-only CUDA stubs complete; allocation instrumentation replaces every form; docs extra includes PyTorch; `macos-26`; actions on Node 24; own MSVC environment script; read-only token |
| 2: 50044315545 | `c97e861` | 15 / 19 | Clang omits unescaped new-expressions; TSan runtime owns operator new; macOS thread limit; sort-order-dependent pole test; Doxygen debt; missing skip reasons | Shared allocation counter with a sanitizer-hook backend; escaped positive controls; FFT split tested for any pool size; order-independent root matching; skip reasons in CI |
| 3: 50056367561 | `a37d635` | 17 / 19 | Clang < 19 lacks sized deallocation with libstdc++; probe parser missed `callq`; diagnostics without a binary | CMake capability check for `-fsized-deallocation`; object-symbol-based probe with assembly and IR cross-checks; guarded diagnostics |
| 4: 50062047163 | `2a3a651` | **19 / 19** | none | ThreadSanitizer executed for the first time (256 tests, clean); the CI validation closed |

**Lessons.**
- **Local coverage.** The local matrix lacked the CPU-only and Clang
  configurations that CI builds (CI-008).
- **Test instrumentation.** It was the cause of four of the failures; no
  library code was at fault.
- **Strict CI.** Every finding came from the warnings-as-errors and
  sanitizer settings, which stayed on throughout.

### -2.6 Outstanding validation

The open items were tracked in the [issue registry](issue-registry.md):
wheel distribution, Doxygen warnings, the MSVC debug STL limitation, GPU
and physical edge validation, and JAX/torchaudio coverage. The subsequent
[safety and correctness audit](safety-and-correctness.md) records
additional findings and the expanded CI matrix.

## -1. Iteration 3: CI run 50056367561

### -1.1 Results of run 3

Per-job counts are in `data/phase97/run3/test_states.txt`; all 19 logs are in
`data/phase97/run3/jobs/`.

| Job | Result | Passed | Failed | Skipped | Not executed |
|---|---|---|---|---|---|
| C++ ubuntu-24.04 clang Release | **failure** | — | — | — | all: compile error (CI-020) |
| C++ ubuntu-24.04 clang-tsan RelWithDebInfo | **failure** | — | — | — | all: compile error (CI-020); TSan smoke test passed |
| C++ macos-26 apple-clang Release | success | 258 | 0 | 11 (10 CUDA; 4097-thread test, EAGAIN) | 0 |
| C++ ubuntu-24.04 gcc Release, gcc-asan Debug | success | 258 | 0 | 11 (10 CUDA, AArch64 test) | 0 |
| C++ ubuntu-24.04-arm gcc Release | success | 259 | 0 | 10 (CUDA) | 0 |
| C++ windows-2022 msvc Release / Debug | success | 258 / 260 | 0 | 11 | 0 |
| C++ windows-2022 mingw-gcc Release / mingw-gcc-ubsan Debug | success | 258 | 0 | 11 | 0 |
| Python ubuntu-24.04, ubuntu-24.04-arm, windows-2022 | success | 842 | 0 | 87 (PyTorch, CUDA, JAX absent) | 0 |
| Python macos-26 | success | 841 | 0 | 88 (as above, plus `test_audit_phase9_fixes.py:92`: no native thread count on macOS) | 0 |
| Python + PyTorch (CPU) ubuntu-24.04 / windows-2022 | success | 1118 | 0 | 37 (CUDA, two GPUs, torchaudio) | 0 |
| Packaging ubuntu-24.04 / windows-2022 | success | 842 | 0 | 87 | 0 |
| Documentation | success | Sphinx `-W` | — | — | Doxygen: 191 warnings (CI-017, the API documentation backlog) |

**Notes.**
- The CUDA skips in CI are not GPU validation. CUDA is validated on the
  local RTX 5070 only; Jetson remains pending.
- NEON is selected and bit-identical on Linux arm64 and Apple Silicon.

**Verified in run 3.**

| Issue | What run 3 shows |
|---|---|
| CI-013 | Apple Clang 21: every `AllocationInstrumentation.*` test passed. Unescaped new-expressions are omitted by Apple Clang and GCC; escaped ones are kept by every compiler |
| CI-015 | macOS reports `kern.num_taskthreads` = 3072, so the 4096-worker test is SKIPPED there with EAGAIN. It PASSED on Linux x64/arm64 and Windows. The split test and both resource tests pass everywhere |
| CI-016 | **Closed.** The macOS pole report gives a sorted error of 1.387 and a matched error of 2.765e-16; the largest matched error over 16 cases is 4.710e-16, against a tolerance of 1e-12. One mdDSP conjugate pair is not bit-symmetric on macOS; that was the cause |
| CI-018 | Every skip is now listed with its reason |

### -1.2 Root causes and fixes

| Issue | Root cause | Fix | Commit |
|---|---|---|---|
| CI-020 | libstdc++ declares sized `operator delete` only under `__cpp_sized_deallocation`, which Clang before 19 leaves off. Run 2 compiled because the operators were defined in the same file. Reproduced before the fix with the Clang 19 frontend and libstdc++ 14 headers (errors without the flag, none with it) | CMake probe on the counter target. `-fsized-deallocation` is added, PUBLIC to the counter's users only, if and only if a sized delete call needs it. The flag branch was checked with GCC + `-fno-sized-deallocation`: 19/19 allocation tests pass | see §5 |
| CI-021 | The probe's assembly pattern required whitespace after `call`/`jmp`/`bl`/`b`. LLVM's x86-64 printer writes `callq`, so every Clang x86 probe read 0. The Linux Clang assembly itself was not printed in run 3, so this is the expected cause, to be confirmed by the new output | One object file per probe. The result is its undefined allocation symbols (`nm -u`); assembly lines (any mnemonic) and Clang IR are cross-checks. Fails on an omitted escaped allocation or on disagreement | see §5 |
| CI-022 | SIMD step ran without a binary after a failed build; `/proc/sys/vm/mmap_rnd_bits` not readable without root | SIMD step requires `steps.build.outcome == 'success'` (still runs after a ctest failure); `sysctl -n` with `sudo` fallback | see §5 |

### -1.3 Local regression (iteration 3)

**Setup.** Final sources, 2026-12-17 16:09–16:11
(`data/phase97/local_iteration3/`).

| Build | Warnings | ctest |
|---|---|---|
| msvc-release, audit-msvc, msvc-asan (`alloc_dealloc_mismatch=1`), cpu-msvc-release | 0 | 269/269 |
| msvc-debug, cpu-msvc-debug | 0 | 271/271 |
| gcc14-release, gcc-ubsan (MinGW-w64 GCC 14.2) | 0 | 269/269 |
| pytest (msvc-release) | — | 1169 passed, 2 skipped |

**Also run.**
- The elision probe with MinGW GCC 14.2 at `-O3` and `-O0`: object and
  assembly columns agree.
- The CI-020 flag branch (above).

### -1.4 Linux reproduction: not available

**What was checked.**
- `wsl.exe --status` reports that the Windows Subsystem for Linux is not
  installed.
- There is no Docker, Podman, QEMU, Multipass or Vagrant.

**Consequence.**
- Linux Clang 18 Release, the Clang elision probe and the Clang TSan build
  and tests (allocation counter controls, concurrency tests) were **not run
  locally**. They are not reported as validated.
- Installing WSL (with Ubuntu 24.04, clang-18 and libstdc++ 14, as on the
  runners) changes system configuration. It needs administrator rights and
  the maintainer's approval, and an earlier instruction excluded it. It has not
  been done.
- Until then, the next CI run is the only Linux check.

## 0. Iteration 2: CI run 50044315545

### 0.1 Results of run 2, per job

From `gh run view 50044315545` and every job log (read-only;
`data/phase97/run2/`). Counts are ctest or pytest results. "Not executed"
means the job did not reach its tests.

| Job | Result | Passed | Failed | Skipped | Not executed |
|---|---|---|---|---|---|
| C++ windows-2022 msvc Release | success | 251 | 0 | 11 | 0 |
| C++ windows-2022 msvc Debug | success | 253 | 0 | 11 | 0 |
| C++ windows-2022 mingw-gcc Release | success | 251 | 0 | 11 | 0 |
| C++ windows-2022 mingw-gcc-ubsan Debug | success | 251 | 0 | 11 | 0 |
| C++ ubuntu-24.04 gcc Release | success | 251 | 0 | 11 | 0 |
| C++ ubuntu-24.04 gcc-asan Debug | success | 251 | 0 | 11 | 0 |
| C++ ubuntu-24.04-arm gcc Release | success | 252 | 0 | 10 | 0 |
| C++ ubuntu-24.04 clang Release | **failure** | 250 | 1 (CI-013) | 11 | 0 |
| C++ macos-26 apple-clang Release | **failure** | 250 | 2 (CI-013, CI-015) | 10 | 0 |
| C++ ubuntu-24.04 clang-tsan RelWithDebInfo | **failure** | — | — | — | all: link failed (CI-014) |
| Python ubuntu-24.04 / ubuntu-24.04-arm / windows-2022 | success | 841 | 0 | 87 | 0 |
| Python macos-26 | **failure** | 839 | 1 (CI-016) | 88 | 0 |
| Python + PyTorch (CPU) ubuntu-24.04 / windows-2022 | success | 1117 | 0 | 37 | 0 |
| Packaging ubuntu-24.04 / windows-2022 | success | 841 | 0 | 87 | 0 |
| Documentation | success | Sphinx `-W`: build succeeded | — | — | Doxygen 1.9.8: 191 warnings (CI-017) |

**Skips (C++).**
- The 10 or 11 skips are the CUDA tests: no GPU and no CUDA backend in CI.
  The x86-64 jobs also skip `Simd.AArch64SelectsNeon`.
- A skipped CUDA test is not a GPU validation. CUDA is validated only on the
  RTX 5070 locally; a Jetson has never been tested. Both stay pending in CI.

**Skips (Python).**
- The 87 or 88 skips are the PyTorch, CUDA and JAX tests in environments
  without them.
- The reasons were not printed (CI-018). Per-test lists are in
  `data/phase97/run2/test_states.txt`.

**NEON.**
- On `ubuntu-24.04-arm` the dispatch log reads "SIMD levels available:
  scalar, neon; automatic chooses 4" and "AArch64: automatic SIMD level is
  NEON".
- On `macos-26` (Apple Silicon), `Simd.AArch64SelectsNeon`,
  `Simd.AllLevelsAreBitIdenticalToScalar`, `Simd.BluesteinIsBitIdenticalAcrossLevels`
  and `Simd.FirKernelsAreBitIdentical` passed inside ctest. This is the
  first Apple Silicon run.
- NEON coverage:
  - radix-2 stage kernels: `Simd.*BitIdentical*` at every level;
  - k-range kernel: `Threads.ParallelTransformIsBitIdenticalToSerial` at
    every level;
  - FIR block and dot kernels: `Simd.FirKernelsAreBitIdentical`.
- Mixed-radix, Bluestein and real-FFT post-processing are scalar on every
  platform.

### 0.2 Root causes and fixes

Details are in the registry.

| Issue | Root cause | Fix | Commit |
|---|---|---|---|
| CI-013 | Clang (and GCC 14 at -O2/-O3) omits the allocation of a new-expression whose pointer does not escape ([expr.new]/10). Shown in generated code by `tools/alloc-elision-probe.sh`; MSVC omits nothing | Shared counter `tests/alloc/counter`; positive controls escape their pointer; new positive and negative controls; a test that records the compiler's choice; CI elision probe | `a72ce3f` |
| CI-014 | The TSan runtime defines the global operator new/delete; the tests and two benchmarks defined them too | Counter backend chosen by CMake: replaced operators, or the sanitizer malloc hooks under TSan. Benchmarks use the counter. TSan runtime smoke test in CI | `a72ce3f` |
| CI-015 | The end-to-end M2 test starts 4096 workers; macOS limits threads per process (EAGAIN). ThreadPool reported it correctly | Split arithmetic extracted unchanged and tested for pools up to 2^24 without threads. The 4097-thread test kept, reported SKIPPED only on EAGAIN. Failure-injection and impossible-size tests. CI logs thread limits | `26c6c9e` |
| CI-016 | Probable: `np.sort_complex` orders a conjugate pair differently when one side's real parts differ in the last bit; response and output agreed | One-to-one root matching with the same tolerances and full-precision failure output. `tools/iir_pole_report.py` in CI to confirm or refute on macOS. Design code unchanged | `3f1fc7b` |
| CI-017 | Doxygen's first run: 156 undocumented public API members, 35 unresolved README links | Recorded; tracked as the API documentation backlog in `ROADMAP.md`; Doxygen stays non-fatal | (this commit) |
| CI-018 | `pytest -q` prints no skip reasons | `-rs`; SIMD dispatch step runs even after a ctest failure | `6fb53dc` |
| CI-019 (local) | MSVC debug STL: `std::vector` default constructor is `noexcept` but allocates a proxy, so its failure terminates | Injection starts at the second allocation only in that mode, documented. Every later failure point and all of Release are clean | `26c6c9e` |

**Allocation results after the fix.**
- The seven zero-allocation results measure out-of-line library functions,
  which no call-site optimisation can omit.
- They are 0 with MSVC (no elision) and with GCC in CI. They will be
  re-measured with Clang, and with the hook backend under TSan, in the next
  run.

### 0.3 Local regression (iteration 2)

**Setup.**
- Windows 11 x64, Ryzen 9 7900, RTX 5070.
- Final sources, 2026-12-17 15:41–15:43.
- Logs: `data/phase97/local_iteration2/`.

| Build | Warnings | ctest | Skipped |
|---|---|---|---|
| msvc-release, audit-msvc (CUDA) | 0 | 269/269 | 3 (AArch64; two CPU-only tests) |
| msvc-debug (CUDA) | 0 | 271/271 | 3 |
| msvc-asan (CUDA, `alloc_dealloc_mismatch=1`) | 0 | 269/269 | 3 |
| cpu-msvc-release / cpu-msvc-debug (= CI MSVC options) | 0 | 269/269, 271/271 | 11 (10 CUDA, AArch64) |
| gcc14-release, gcc-ubsan (MinGW-w64 GCC 14.2) | 0 | 269/269 | 11 |
| pytest (msvc-release, torch 2.11 CUDA) | — | 1169 passed | 2 |

**What ran.**
- The 4097-thread FFT test ran and passed on Windows.
- `AllocationInstrumentation.*` (10 tests) and `ThreadPoolResources.*`
  (2 tests) passed in every build.

**Not run locally.** Linux Clang, ThreadSanitizer and macOS: no such
toolchain or machine here. For these the fixes are FIXED BUT NOT
VERIFIED.

### 0.4 Remaining validation (iteration 2)

A CI run on the iteration-2 commits must show:

1. Linux Clang Release and macOS Apple Clang Release pass, with
   `AllocationInstrumentation.*` passing and the elision probe printed.
2. ThreadSanitizer:
   - the smoke test passes;
   - the job builds and **all** tests run;
   - no data race is reported;
   - the two failure-injection tests are reported as SKIPPED, with the
     reason.
3. macOS: the 4097-thread test passes or is SKIPPED with EAGAIN, and the
   log shows `kern.num_taskthreads`.
4. Python macOS passes, and the IIR pole report shows the matched errors
   and conjugate symmetry. A matched pole error above 1e-12 would reopen
   CI-016 as a numerical defect.
5. All 15 jobs that passed in run 2 still pass.

The safety and correctness audit and future optimization work have not been started.

## 1. Original CI failure summary

The job states were read with the GitHub CLI (read-only).

**Commands.**
- `gh auth status`
- `gh run view 49997696345`
- `gh run view 49997696345 --log-failed`
- `gh run view --job <id> --log` for the passing jobs used as evidence
- `gh api .../jobs` and `gh api .../check-runs/<id>/annotations` for the
  macOS jobs

The maintainer's `mddsp_ci_errors.txt` is the same `--log-failed` output
(2,854 lines, same run).

**Counts.** 11 succeeded, 6 failed, 2 cancelled. The two cancelled macOS jobs
are reported by the API as `cancelled`; the design requirements counted them as blocked.

| Job | Result | First error |
|---|---|---|
| C++ windows-2022 msvc Release | failure (Build) | `cuda.cpp(559)`: C2220, warning C4661 for `FftPlan<float>::launch` |
| C++ windows-2022 msvc Debug | failure (Build) | same |
| C++ ubuntu-24.04 clang Release | failure (Build) | `cuda.hpp:81`: private field `previous_` is not used (`-Werror,-Wunused-private-field`) |
| C++ ubuntu-24.04 clang-tsan RelWithDebInfo | failure (Build) | same; no test ran |
| C++ ubuntu-24.04 gcc-asan Debug | failure (Test) | 7/253 failed: `Allocations.*`, AddressSanitizer alloc-dealloc-mismatch (operator new vs free), `test_allocations.cpp:50` |
| Documentation | failure (Sphinx) | `ModuleNotFoundError: No module named 'torch'` in autodoc of `mddsp.torch` and `mddsp.torch.nn`; 2 warnings with `-W`; Doxygen skipped |
| C++ macos-14 apple-clang Release | cancelled after 1 s | "The configuration 'macos-14-arm64-us-xl' is not supported" |
| Python macos-14 | cancelled after 1 s | same |
| C++ ubuntu-24.04 gcc Release | success | 253/253 |
| C++ ubuntu-24.04-arm gcc Release | success | 253/253 (NEON, see §8) |
| C++ windows-2022 mingw-gcc Release | success | 253/253 |
| C++ windows-2022 mingw-gcc-ubsan Debug | success | 253/253 |
| Python ubuntu-24.04 / ubuntu-24.04-arm / windows-2022 | success | 841 passed, 87 skipped each (no PyTorch) |
| Python + PyTorch (CPU) ubuntu-24.04 / windows-2022 | success | torch 2.16.0+cpu: 1117 passed, 37 skipped (CUDA, two-GPU and torchaudio skips) |
| Packaging ubuntu-24.04 / windows-2022 | success | clean venv 841 passed / 87 skipped; CMake install and consumer: `bin1000=24000.000000 bin999=2.458e-09` |

Every job also carried a "Node.js 20 is deprecated" warning annotation (CI-006).

## 2. Root cause analysis

Each item is detailed in the registry.

- **CI-001.**
  - The explicit instantiation of `cuda::FftPlan<T>` in the CPU-only branch
    of `src/backends/cuda.cpp` instantiates every member, but the private
    `launch` had no CPU-only definition.
  - Only MSVC diagnoses this (C4661).
  - Every local MSVC build had CUDA enabled, so the branch had never been
    compiled with MSVC.
- **CI-002.**
  - `DeviceGuard::previous_` is used only by the CUDA destructor.
  - Only Clang warns about unused private fields.
  - The earlier clang-tidy audit analysed the CUDA configuration.
- **CI-003.**
  - The allocation-test executable replaced the throwing `operator new`
    forms but not the nothrow ones, while every `operator delete` freed with
    `free()`.
  - GoogleTest's `std::stable_sort` allocated through the nothrow form, which
    came from ASan's runtime, and released the block through the replaced
    delete.
  - The defect is in the test harness, before any test body runs. It does
    not show that library code is faulty, and its fix does not show that
    library code is safe.
- **CI-004.** The docs extra lacked PyTorch, which autodoc needs to import
  the documented `mddsp.torch` modules.
- **CI-005.** GitHub retired the `macos-14` image for GitHub Actions on
  2 November (actions/runner-images#13518). `macos-14` is absent from the
  current runner reference.
- **CI-006.**
  - `actions/checkout@v4`, `actions/setup-python@v5` and
    `ilammy/msvc-dev-cmd@v1` declare Node 20.
  - Node 20 was removed from runners on 23 September 2026.

Found while fixing:

- **CI-007.** The CPU-only MSVC Release build also hit C4702 (unreachable
  code) once C4661 was gone. CI never got that far.
- **CI-008.** The local validation matrix did not cover CPU-only MSVC or
  CPU-only Clang analysis. This is why CI-001, CI-002 and CI-007 escaped
  the platform validation.
- **CI-009.** The old instrumentation did not count nothrow allocations.

## 3. Implemented fixes

| Issue | Fix | Not done (by the design requirements's rules) |
|---|---|---|
| CI-001, CI-007 | CPU-only `FftPlan::launch` defined; it throws like every CPU-only entry point. Only `DeviceBuffer<T>::check` is explicitly instantiated in the CPU-only branch | `/WX` kept; C4661 and C4702 not suppressed; no silent no-op |
| CI-002 | `[[maybe_unused]]` on `DeviceGuard::previous_`, with the reason in a comment (a conditional member would change the public class layout) | `-Werror` kept; no global suppression |
| CI-003, CI-009 | Every replaceable allocation and deallocation function replaced over one allocator pair. Standard failure semantics (`new_handler`, `bad_alloc`, nothrow null). Zero-size and alignment handled | no ASan option changed; no test removed, skipped or weakened |
| CI-004 | `docs` extra gains `torch>=2.4`. The docs job installs the CPU wheel and checks the documented imports. Doxygen runs after a Sphinx failure and reports its warning count | `-W` kept; no mocks; PyTorch not a runtime dependency |
| CI-005 | `macos-26` (arm64) in CI; `macos-26` and `macos-26-intel` in `wheels.yml`. An architecture guard step. `tools/validate-macos-arm64.sh` for an Apple Silicon Mac | macOS not removed; no x86-64 run reported as arm64 |
| CI-006 | `checkout`, `setup-python` and `upload-artifact` at `v7` (Node 24, tags verified). `ilammy/msvc-dev-cmd` replaced by `.github/scripts/msvc-env.ps1`. `permissions: contents: read` | no unverified action versions |

## 4. Changed files

| File | Issue |
|---|---|
| `src/backends/cuda.cpp` | CI-001, CI-007 |
| `include/mddsp/backends/cuda.hpp` | CI-002 |
| `tests/unit/test_cuda.cpp` | CI-001 (`CpuOnlyBuildThrowsFromEveryEntryPoint`), CI-002 (`DeviceGuardRestoresThePreviousDevice`) |
| `tests/alloc/test_allocations.cpp` | CI-003, CI-009 |
| `pyproject.toml` | CI-004 |
| `.github/workflows/ci.yml` | CI-004, CI-005, CI-006 |
| `.github/workflows/wheels.yml` | CI-005, CI-006 |
| `.github/scripts/msvc-env.ps1` (new) | CI-006 |
| `tests/unit/test_simd.cpp` | CI-005 / §8 (`Simd.AArch64SelectsNeon`) |
| `tools/validate-macos-arm64.sh` (new) | CI-005 |
| `docs/guide/edge-hardware.md` | NEON status after the first CI run |
| `docs/audit/issue-registry.md` (new), this report, `docs/audit/platform-validation.md`, `docs/validation-summary.md`, `docs/index.md`, `CHANGELOG.md` | documentation |
| `docs/audit/data/phase97/` (new) | evidence |

## 5. Git commits

Each fix is its own commit on `main`, on top of the baseline. No history was
rewritten and nothing was pushed.

| Commit | Message | Issues |
|---|---|---|
| `ecf5932` | fix(cuda): resolve template instantiation in CPU-only builds | CI-001, CI-007 |
| `6e5d0ed` | fix(cuda): correct device guard configuration in CPU-only builds | CI-002 |
| `307bd82` | fix(test): correct allocation instrumentation under sanitizers | CI-003, CI-009 |
| `01bc929` | fix(docs): install required optional dependencies for API documentation | CI-004 |
| `6bffca3` | ci: correct macOS runner configuration | CI-005 |
| `af73eca` | ci: update workflow dependencies and runtime compatibility | CI-006 |
| (this commit) | docs(audit): the CI validation CI resolution report and issue registry | — |

## 6. Local regression results

**Machine and builds.**
- Windows 11 x64, Ryzen 9 7900, RTX 5070.
- The build used is the final tree (`af73eca` plus documentation),
  2026-12-17 13:35–13:37.
- Every build was rebuilt incrementally from the final sources.

**Test counts.** There are 9 more C++ tests than in the research and API validation: 6
`AllocationInstrumentation`, 2 `Cuda` and 1 `Simd`.

| Build | Compiler, options | CUDA | Warnings | ctest | Skipped (reason) |
|---|---|---|---|---|---|
| msvc-release | MSVC 19.44 Release `/W4 /WX` | ON | 0 | 262/262 | 3: AArch64 test; two CPU-only tests |
| audit-msvc | MSVC 19.44 Release `/W4 /WX` | ON | 0 | 262/262 | same 3 |
| msvc-debug | MSVC 19.44 Debug | ON | 0 | 264/264 | same 3 |
| msvc-asan | MSVC 19.44 Debug + ASan, run with `ASAN_OPTIONS=alloc_dealloc_mismatch=1` | ON | 0 | 262/262 | same 3 |
| cpu-msvc-release (new, = CI MSVC Release options) | MSVC 19.44 Release `/W4 /WX`, benchmarks on | OFF | 0 | 262/262 | 11: 10 CUDA tests (no backend); AArch64 test |
| cpu-msvc-debug (new, = CI MSVC Debug options) | MSVC 19.44 Debug `/W4 /WX` | OFF | 0 | 264/264 | same 11 |
| gcc14-release | MinGW-w64 GCC 14.2 `-Werror` | OFF | 0 | 262/262 | 11 as above |
| gcc-ubsan | MinGW-w64 GCC 14.2 Debug + UBSan (trap) | OFF | 0 | 262/262 | 11 as above |
| pytest, msvc-release | Python 3.12.10, torch 2.11.0+cu128 | ON | — | 1168 passed, 2 skipped | a no-CUDA path; a second GPU |

**Skips.**
- A skip in a CPU-only build means the CUDA code was not exercised. It is not
  a CUDA validation.
- CUDA is validated only by the CUDA builds on the RTX 5070. There, all CUDA
  tests ran, including the new `DeviceGuardRestoresThePreviousDevice`.

**Documentation.** Sphinx 9.1.1 `-W --keep-going` in a new virtual
environment with only CPU torch 2.16.0 and `.[docs]` succeeded with no
warnings. Doxygen was not run; it is not installed locally (CI-011).

**Windows GCC is MinGW-w64 GCC on Windows.** It is not evidence for Linux
GCC.

## 7. Sanitizer results

| Sanitizer | Where | Result |
|---|---|---|
| MSVC AddressSanitizer | local, msvc-asan, stricter `alloc_dealloc_mismatch=1` | 262/262 passed, including all 13 allocation tests |
| MinGW GCC UBSan (trap) | local, gcc-ubsan; CI mingw-gcc-ubsan | 262/262 locally; 253/253 in run 49997696345 (before this review's tests) |
| GCC AddressSanitizer (Linux) | CI only | failed in run 49997696345 (CI-003). The fix is not yet run there: **pending** |
| Clang ThreadSanitizer (Linux) | CI only | did not build in run 49997696345 (CI-002). **No TSan test has ever run: pending** |
| NVIDIA Compute Sanitizer | — | not run (needs a system setting on Windows; no Linux GPU runner). Unchanged from the memory-safety review |

Fixing the instrumentation removes a false failure. It is not evidence that
the library is memory-safe beyond what the sanitizer jobs show when they
pass.

## 8. CI validation matrix

- **State after run 1:** the state from run 49997696345 on the baseline.
- **Expected after these commits:** a prediction, not a result.

| Job | Run 1 (baseline) | Local evidence for the fix | State after run 1 | Next run |
|---|---|---|---|---|
| C++ windows-2022 msvc Release / Debug | Failed (CI-001) | cpu-msvc-release/debug pass, 0 warnings | Failed → FIXED BUT NOT VERIFIED | pending |
| C++ ubuntu-24.04 clang Release | Failed (CI-002) | minimal clang-tidy reproduction only | Failed → FIXED BUT NOT VERIFIED | pending |
| C++ ubuntu-24.04 clang-tsan | Failed (CI-002) | none (no TSan on Windows) | Failed → FIXED BUT NOT VERIFIED; TSan tests never run | pending |
| C++ ubuntu-24.04 gcc-asan Debug | Failed (CI-003) | allocation tests pass in all local builds; libstdc++ + ASan not available | Failed → FIXED BUT NOT VERIFIED | pending |
| Documentation (Sphinx) | Failed (CI-004) | clean-venv Sphinx `-W` passes | Failed → FIXED BUT NOT VERIFIED | pending |
| Documentation (Doxygen) | skipped | none | never executed | pending (CI-011) |
| C++ macos-26 apple-clang (was macos-14) | cancelled: runner retired (CI-005) | YAML only | Configured but not executed | pending; BLOCKED if macOS minutes are unavailable (CI-012) |
| Python macos-26 (was macos-14) | cancelled (CI-005) | YAML only | Configured but not executed | pending; same |
| C++ ubuntu-24.04 gcc Release | Verified in CI (253/253) | regression local | Verified in CI | must stay green |
| C++ ubuntu-24.04-arm gcc Release | Verified in CI (253/253) | — | Verified in CI (NEON, below) | must stay green; `Simd.AArch64SelectsNeon` must pass |
| C++ windows-2022 mingw-gcc / mingw-gcc-ubsan | Verified in CI | gcc14-release / gcc-ubsan pass | Verified in CI | must stay green |
| Python ubuntu-24.04 / -arm / windows-2022 | Verified in CI (841 + 87 skipped) | — | Verified in CI | must stay green |
| Python + PyTorch (CPU) ubuntu / windows | Verified in CI (1117 + 37 skipped) | — | Verified in CI | must stay green |
| Packaging ubuntu / windows | Verified in CI | — | Verified in CI | must stay green; Windows now uses `msvc-env.ps1` |
| CUDA (any CI job) | not available (no GPU runners) | RTX 5070 builds pass | Verified on physical hardware only | unchanged |

**Linux ARM64 NEON evidence from run 1.**
- Job "C++ ubuntu-24.04-arm gcc Release" compiled
  `transforms/kernels_neon.cpp` and `filters/fir_kernels_neon.cpp`; that
  happens only on AArch64.
- `Simd.FirKernelsAreBitIdentical<float/double>` reported **Passed**, not
  Skipped. The test skips only when no vector FIR kernel is supported, and
  on AArch64 the only vector kernel is NEON.
- So NEON FIR kernels ran and matched the scalar kernel bit for bit.
  `Simd.AllLevelsAreBitIdenticalToScalar` iterates every supported level,
  including NEON.
- From the next run, `Simd.AArch64SelectsNeon` asserts it directly, and a
  workflow step prints the selected level.
- Log: `data/phase97/run_49997696345_arm64_gcc_job.txt`.
- This is "Verified in CI" on GitHub-hosted Linux AArch64 hardware. It is
  not physical edge hardware, and not Apple Silicon.

## 9. Remaining validation requirements

Before the CI validation COMPLETE can be stated, a CI run on these commits must show:

1. Windows MSVC Release and Debug build and pass.
2. Linux Clang Release builds and passes.
3. Linux Clang ThreadSanitizer builds, and its tests actually run and pass.
   A successful build alone is not enough.
4. Linux GCC ASan passes with all 7 `Allocations.*` and 6
   `AllocationInstrumentation.*` tests, without suppressions.
5. Documentation: Sphinx `-W` passes, and Doxygen runs and its warnings are
   reviewed (CI-011).
6. macOS arm64 C++ and Python run on `macos-26`, with the architecture step
   showing ARM64, or are recorded as BLOCKED (CI-012).
7. All jobs that passed in run 1 still pass, including
   `Simd.AArch64SelectsNeon` on ubuntu-24.04-arm.
8. No Node 20 deprecation annotations remain.

**Not covered by CI at all:** CUDA on Linux, Compute Sanitizer, physical
edge hardware (Jetson) and Apple Silicon outside GitHub's runners.

## 10. Required maintainer actions

1. Push the commits (they were not pushed during the audit):
   ```
   git push origin main
   ```
2. Let the CI run finish. Then I can collect the new results read-only with
   `gh run list` / `gh run view <id> --log-failed` and update this report
   and the registry.
3. If the macOS jobs do not start, check the account's Actions billing for
   private repositories, or run `tools/validate-macos-arm64.sh` on an Apple
   Silicon Mac and attach `validate-macos-arm64.log`.
4. Optional: run the `Wheels` workflow once by manual dispatch before any
   release (CI-010).

## 11. Evidence

All under `docs/audit/data/phase97/`; user paths are replaced by `<repo>`,
`<scratch>` and `<home>`.

**CI run 1.**
- `run_49997696345_view.txt`, `run_49997696345_jobs.json`
- `run_49997696345_log_failed_raw.txt`
- `run_49997696345_arm64_gcc_job.txt`, `run_49997696345_python_arm64_job.txt`
- `passing_jobs/job_*.txt`

**Local.**
- `local/regression_summary.txt`
- `local/build_*.txt` and `local/ctest_*.txt` (8 builds)
- `local/pytest_msvc_release.txt`
- `local/repro_ci001_msvc_cpuonly_baseline.txt`,
  `local/repro_ci002_minimal_clang_tidy.txt`,
  `local/repro_ci003_msvc_asan_baseline.txt`
- `local/docs_clean_venv_build.txt`

**External references (read 2026-12-17).**
- docs.github.com, "GitHub-hosted runners" reference (runner labels).
- actions/runner-images README and issue #13518 (macOS 14 retirement).
- GitHub changelog "Deprecation of Node 20 on GitHub Actions runners" and
  its updates (Node 24 default on 16 June 2026, Node 20 removed on
  23 September 2026).
- `action.yml` of actions/checkout@v7, actions/setup-python@v7,
  actions/upload-artifact@v7 (`node24`), ilammy/msvc-dev-cmd@v1 (`node20`)
  and pypa/cibuildwheel@v2.23 (composite).
