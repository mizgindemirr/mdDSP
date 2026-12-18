# Validation issue registry

The registry starts in the CI validation with the first GitHub Actions run (run
[49997696345](https://github.com/mizgin8240/OpenDSP/actions/runs/49997696345),
commit `54be897`). The second run,
[50044315545](https://github.com/mizgin8240/OpenDSP/actions/runs/50044315545)
on `c97e861`, verified most fixes and found CI-013 to CI-018. The third,
[50056367561](https://github.com/mizgin8240/OpenDSP/actions/runs/50056367561)
on `a37d635`, passed 17 of 19 jobs, verified CI-013 (Apple Clang, GCC),
CI-015, CI-016 and CI-018, and found CI-020 to CI-022. The fourth,
[50062047163](https://github.com/mizgin8240/OpenDSP/actions/runs/50062047163)
on `2a3a651`, passed 19 of 19 jobs and verified everything else; see the
closure section at the end. Findings from earlier phases are in the differentiable DSP work audit
reports (`docs/audit/`). The CI validation report,
[phase9.7-ci-resolution.md](ci-validation.md), has the details and
the evidence.

**Status values.**

| Status | Meaning |
|---|---|
| OPEN | not fixed |
| FIXED BUT NOT VERIFIED | fixed and tested locally; the CI job that failed has not run again |
| VERIFIED | the failing CI job passed after the fix |
| BLOCKED | cannot be validated with the resources available |
| ACCEPTED RISK | known and documented; deliberately not changed in this review |

**Overview.**

| ID | Title | Severity | Status |
|---|---|---|---|
| CI-001 | MSVC C4661: `FftPlan::launch` not defined in CPU-only builds | Build break (Windows MSVC, 2 jobs) | VERIFIED (run 2: MSVC Release and Debug pass) |
| CI-002 | Clang `-Wunused-private-field`: `DeviceGuard::previous_` | Build break (Linux Clang, 2 jobs) | VERIFIED (run 4: Linux Clang Release and Clang TSan build and pass) |
| CI-003 | ASan alloc-dealloc-mismatch in the allocation instrumentation | 7 test failures (Linux GCC ASan) | VERIFIED (run 2: Linux GCC ASan passes, 251 passed, 11 skipped) |
| CI-004 | Sphinx autodoc cannot import `mddsp.torch` (no PyTorch in the docs job) | Docs job failure | VERIFIED (run 2: Sphinx `-W` succeeds) |
| CI-005 | macOS jobs never start: `macos-14` runner retired | 2 jobs cancelled | VERIFIED (run 2: `macos-26`, runner.arch ARM64, `uname -m` arm64; the jobs ran and failed on CI-013, CI-015, CI-016) |
| CI-006 | Actions on the retired Node.js 20 runtime | Warnings in every job | VERIFIED (run 2: no Node.js 20 annotation; MSVC and Windows packaging jobs pass with `msvc-env.ps1`) |
| CI-007 | MSVC C4702 in CPU-only Release, hidden behind CI-001 | Build break (found locally) | VERIFIED (run 2) |
| CI-008 | Local validation matrix had no CPU-only MSVC build and no CPU-only Clang analysis | Process gap | CLOSED (run 4: CPU-only MSVC and CPU-only Clang both green in CI; locally only MSVC can be built) |
| CI-009 | The allocation instrumentation did not count nothrow allocations | Test-quality gap | VERIFIED (run 2: Linux ASan) |
| CI-010 | `pypa/cibuildwheel` kept at v2.23 (current major v4) | Maintenance risk | ACCEPTED RISK |
| CI-011 | Doxygen has never run on this code base | Validation gap | CLOSED (run 2: Doxygen 1.9.8 ran; findings are CI-017) |
| CI-012 | Apple Silicon validation depends on the account being able to run macOS jobs on a private repository | Validation risk | CLOSED (run 2: both macOS jobs ran) |
| CI-013 | Clang omits unescaped new-expressions; positive controls counted 0 | 1 test failure (Linux Clang, macOS) | VERIFIED (run 4: every `AllocationInstrumentation.*` passes with Clang 18, Apple Clang 21, GCC 13, MinGW GCC 14, MSVC; elision probe object/asm/IR agree) |
| CI-014 | ThreadSanitizer: duplicate global operator new/delete (tests/alloc, two benchmarks) | Link failure (TSan job) | VERIFIED (run 4: TSan job links and runs 256 of 269 tests, 0 failures, no ThreadSanitizer report; hook backend in use) |
| CI-015 | 4097-thread FFT test exceeds the macOS per-process thread limit | 1 test failure (macOS) | VERIFIED (run 3: macOS `kern.num_taskthreads` = 3072 < 4096 workers; the end-to-end test is SKIPPED there and PASSED on Linux x64/arm64 and Windows; split and resource tests pass everywhere) |
| CI-016 | Elliptic bandpass pole comparison fails on macOS arm64 (order of `np.sort_complex`) | 1 test failure (Python macOS) | CLOSED, VERIFIED (run 3 pole report: sorted error 1.387, matched 2.765e-16; largest matched error 4.710e-16 over all cases; one mdDSP conjugate pair not bit-symmetric) |
| CI-017 | Doxygen: 191 warnings (156 undocumented public API members, 35 unresolved README references) | Documentation debt | OPEN; tracked as the API documentation backlog (ROADMAP) |
| CI-018 | Python CI did not print skip reasons; macOS skipped one test more than Linux | Test-reporting gap | VERIFIED (run 3: every skip is listed; the extra macOS skip is `test_audit_phase9_fixes.py:92`, "no native thread count on this platform") |
| CI-020 | Clang 18 + libstdc++: sized `operator delete` not declared without `-fsized-deallocation` | Build break (Linux Clang Release, TSan) | VERIFIED (run 4: Clang 18 configure takes the flag branch, allocation tests build and pass in Clang Release and TSan) |
| CI-021 | Elision probe: assembly parser missed Clang's `callq`, reporting 0 calls for every probe | False probe result (Linux Clang) | VERIFIED (run 4: Linux Clang assembly is `callq _Znwm@PLT`; object, assembly and IR columns agree on all compilers) |
| CI-022 | SIMD diagnostic ran after a failed build; TSan smoke test could not read `vm.mmap_rnd_bits` | Diagnostic noise | VERIFIED (run 4: no diagnostic ran without its binary; smoke test reads vm.mmap_rnd_bits=28) |
| CI-019 | MSVC debug STL: a std::vector member's default constructor is `noexcept` but allocates, so its allocation failure terminates | Finding (MSVC Debug only; not an mdDSP defect) | ACCEPTED RISK; documented and excluded from the injection range in that mode only |

The overview holds the current status. The "CI status" line in each section
below records the state when the fix was made.

---

## CI-001: MSVC template instantiation in CPU-only builds

- **Root cause.**
  - `src/backends/cuda.cpp` explicitly instantiates `cuda::FftPlan<float>`
    and `cuda::FftPlan<double>`. An explicit instantiation instantiates every
    member.
  - The CPU-only branch (`#else // !MDDSP_HAVE_CUDA`) had no definition of
    the private `FftPlan::launch`, so MSVC reported C4661, an error under
    `/WX`.
  - GCC and Clang do not diagnose this.
  - Every local MSVC build had CUDA enabled, so the branch had never been
    compiled with MSVC (see CI-008).
- **Affected files:** `src/backends/cuda.cpp`; declaration in
  `include/mddsp/backends/cuda.hpp:231`.
- **Fix:**
  - The CPU-only `launch` is defined and throws "built without the CUDA
    backend", like every other CPU-only entry point.
  - It is unreachable, because no `FftPlan` constructor succeeds without the
    backend.
  - It is not a no-op.
- **Regression test:** `Cuda.CpuOnlyBuildThrowsFromEveryEntryPoint`. In a
  CPU-only build every public entry point throws `std::runtime_error`; the
  test is skipped in CUDA builds.
- **Local evidence:**
  - The CPU-only MSVC Release build of the baseline commit reproduces C4661
    exactly (`data/phase97/local/repro_ci001_msvc_cpuonly_baseline.txt`).
  - After the fix, CPU-only MSVC Release (262 tests) and Debug (264 tests)
    build with zero warnings and pass.
  - The CUDA builds are unchanged and pass.
- **CI status:** FIXED BUT NOT VERIFIED (jobs "C++ windows-2022 msvc
  Release/Debug").
- **Commit:** `ecf5932`.
- **Remaining risk:** the runner's MSVC version may differ from the local
  19.44.

## CI-002: Clang unused private field

- **Root cause.**
  - `cuda::DeviceGuard::previous_` is read only by the destructor of a CUDA
    build.
  - In a CPU-only build the constructor throws and the destructor is
    defaulted. Clang's `-Wunused-private-field`, an error under `-Werror`,
    fired in `src/backends/cuda.cpp`.
  - GCC and MSVC have no such warning.
  - The architecture review clang-tidy audit used a CUDA-enabled compile database,
    where the field is used.
- **Affected files:** `include/mddsp/backends/cuda.hpp:81`.
- **Fix:**
  - The field is marked `[[maybe_unused]]`, with the reason in a comment.
  - It is not made conditional: `MDDSP_HAVE_CUDA` is a private definition
    of the library target, so a conditional member would give the public
    class different layouts in the library and in its users.
  - No warning flag was changed.
- **Regression test:** `Cuda.DeviceGuardRestoresThePreviousDevice` (CUDA
  builds). The guard switches the device and restores the previous one, and
  a rejected index changes nothing. It passed on the RTX 5070.
- **Local evidence:**
  - Reproduced, and the fix confirmed, on a minimal file with clang-tidy 19
    (`repro_ci002_minimal_clang_tidy.txt`).
  - clang-tidy targeting the MSVC standard library did not report the
    warning for the full translation unit, so the Linux Clang jobs remain the
    real check.
- **CI status:** FIXED BUT NOT VERIFIED (jobs "C++ ubuntu-24.04 clang
  Release", "clang-tsan RelWithDebInfo").
- **Commit:** `6e5d0ed`.
- **Remaining risk:**
  - The Clang jobs stopped at the first error. Other Clang-only diagnostics
    may appear once this one is gone.
  - The ThreadSanitizer tests have never run.

## CI-003: AddressSanitizer alloc-dealloc mismatch

- **Root cause.**
  - `tests/alloc/test_allocations.cpp` replaced only the throwing
    `operator new` forms, but every `operator delete` form, each releasing
    with `free()`.
  - GoogleTest's `std::stable_sort` takes a temporary buffer from the
    nothrow `operator new`. That form was not replaced, so it came from the
    runtime; under ASan it is ASan's own `operator new`.
  - The buffer was then freed by the replaced `operator delete(void*,
    size_t)` with `free()`. ASan reported "alloc-dealloc-mismatch (operator
    new vs free)" before any test body ran.
  - All 7 `Allocations.*` tests aborted.
  - The defect is in the test instrumentation; no library code is on the
    stack.
- **Affected files:** `tests/alloc/test_allocations.cpp`.
- **Fix:**
  - Every replaceable allocation and deallocation function of C++20
    [new.delete] is replaced:
    - throwing and nothrow forms;
    - scalar and array forms;
    - with and without `std::align_val_t`;
    - sized and unsized delete, and nothrow delete.
  - All of them share one allocator pair: `malloc`/`free`, and for extended
    alignment `_aligned_malloc`/`_aligned_free` on Windows or
    `aligned_alloc`/`free` elsewhere.
  - Failure handling follows [new.delete.single]: the `new_handler` is
    called and the allocation retried.
  - Zero-size requests return distinct non-null pointers.
- **Regression tests** (`AllocationInstrumentation.*`, 6 tests):
  - every direct form, each with its matching deallocation function;
  - every new-expression form;
  - the `stable_sort` temporary buffer;
  - zero-size requests;
  - alignments from 16 to 4096;
  - failure through an injected-failure hook, both throwing and nothrow,
    with and without a `new_handler`.
- **Local evidence:**
  - All 13 allocation tests pass in every local build, including MSVC ASan
    with the stricter `alloc_dealloc_mismatch=1`.
  - The seven zero-allocation assertions are unchanged and still hold.
  - MSVC ASan does not reproduce the original report, even with that option
    (`repro_ci003_msvc_asan_baseline.txt`), because the MSVC runtime's
    nothrow `new` calls the replaced throwing `new`.
  - The failure is specific to libstdc++ with ASan, which is not available
    on this machine.
- **CI status:** FIXED BUT NOT VERIFIED (job "C++ ubuntu-24.04 gcc-asan
  Debug").
- **Commit:** `307bd82`.
- **Remaining risk:**
  - The full Linux ASan suite has not passed yet.
  - This fix makes no claim about the library's memory safety beyond what
    that job shows.

## CI-004: Documentation build cannot import `mddsp.torch`

- **Root cause.**
  - `docs/api/python.md` documents `mddsp.torch` and `mddsp.torch.nn`
    with autodoc, which imports them.
  - The `docs` extra installed only Sphinx and MyST, so the import failed
    and `-W` turned two autodoc warnings into a failure.
  - The Doxygen step was then skipped.
- **Affected files:** `pyproject.toml`, `.github/workflows/ci.yml`.
- **Fix:**
  - The `docs` extra now includes `torch>=2.4`.
  - The docs job installs the CPU wheel of PyTorch first, then checks that
    every documented module imports.
  - Sphinx still runs with `-W --keep-going`, and no module is mocked.
  - Doxygen now runs even after a Sphinx failure and prints its version and
    warning count.
  - PyTorch remains optional for `import mddsp`.
- **Regression check:** the import step in the docs job.
- **Local evidence:** a new virtual environment containing only
  CPU PyTorch 2.16.0 and `.[docs]` (mdDSP built from source with CUDA off)
  builds with Sphinx 9.1.1 `-W`: "build succeeded", no warnings
  (`docs_clean_venv_build.txt`).
- **CI status:** FIXED BUT NOT VERIFIED.
- **Commit:** `01bc929`.
- **Remaining risk:** see CI-011 (Doxygen).

## CI-005: macOS runner configuration

- **Root cause.**
  - Both macOS jobs failed within one second with "The configuration
    'macos-14-arm64-us-xl' is not supported".
  - GitHub's runner reference no longer lists `macos-14`.
  - actions/runner-images#13518 announces the retirement of macOS 14 arm64
    on GitHub Actions on November 2.
  - `wheels.yml` also used the retired `macos-13`.
- **Affected files:** `.github/workflows/ci.yml`, `.github/workflows/wheels.yml`.
- **Fix:**
  - `macos-26` (standard arm64 runner) is used in the C++ and Python
    matrices.
  - `wheels.yml` uses `macos-26` and `macos-26-intel`.
  - The arm64 entries are marked `arch: arm64`. A step logs `runner.os`,
    `runner.arch`, `uname -m` and the compiler target, and fails if an arm64
    entry runs on another architecture.
  - `tools/validate-macos-arm64.sh` is for a user's Apple Silicon Mac.
- **Regression tests:**
  - The architecture step.
  - `Simd.AArch64SelectsNeon`: on AArch64, NEON must be selected.
- **Local evidence:** the workflows parse as YAML. The script passes
  `bash -n`; it was not run, because no Mac is available.
- **CI status:** FIXED BUT NOT VERIFIED.
- **Commit:** `6bffca3`.
- **Remaining risk:** CI-012.

## CI-006: Actions runtime compatibility

- **Root cause.**
  - `actions/checkout@v4`, `actions/setup-python@v5` and
    `ilammy/msvc-dev-cmd@v1` declare Node.js 20.
  - GitHub removed Node 20 from runners on 23 September 2026, and the
    runners forced the actions onto Node 24, with a warning annotation on
    every job.
- **Affected files:** `.github/workflows/ci.yml`,
  `.github/workflows/wheels.yml`, new `.github/scripts/msvc-env.ps1`.
- **Fix:**
  - `checkout`, `setup-python` and `upload-artifact` moved to `v7`. The tags
    exist and their `action.yml` declares `node24`.
  - `ilammy/msvc-dev-cmd` has no Node 24 release, so it is replaced by
    `msvc-env.ps1`, which uses `vswhere` and `vcvars64.bat` and exports the
    changed variables to `$GITHUB_ENV`.
  - `permissions: contents: read` is set in both workflows.
- **Regression check:** `msvc-env.ps1` was run locally against a stand-in
  `$GITHUB_ENV`. It exported 38 variables, among them `PATH` with `cl.exe`,
  `INCLUDE` and `LIB`, written without a byte-order mark.
- **CI status:** FIXED BUT NOT VERIFIED.
- **Commit:** `af73eca`.
- **Remaining risk:** CI-010.

## CI-007: MSVC C4702 in CPU-only Release (new)

- **Root cause.**
  - With CI-001 fixed, the CPU-only MSVC Release build failed on C4702
    (unreachable code) in `include/mddsp/backends/cuda.hpp:144,149`.
  - The CPU-only branch instantiated the whole `DeviceBuffer` class, which
    inlined `upload()` and `download()` next to a `check()` that never
    returns.
  - CI never saw this, because the build stopped at CI-001.
- **Fix:** only the out-of-line member `check()` is explicitly instantiated.
- **Regression test:** `Cuda.CpuOnlyBuildThrowsFromEveryEntryPoint` calls
  `upload()` and `download()` on a CPU-only buffer.
- **Status:** FIXED BUT NOT VERIFIED.
- **Commit:** `ecf5932` (together with CI-001).

## CI-008: Local validation gap (new)

- **Root cause.**
  - The local build matrix had no CPU-only MSVC build.
  - The architecture review clang-tidy audit used a CUDA-enabled compile database.
  - So the CPU-only code paths that CI builds were never compiled with MSVC
    and never analysed by Clang.
- **Fix:**
  - `build/cpu-msvc-release` and `build/cpu-msvc-debug` were added, with the
    same options as the CI MSVC jobs, and are part of the local regression.
- **Status:**
  - The fix holds for MSVC.
  - A full CPU-only Clang build is still not available locally; the Linux
    CI is the check.

## CI-009: nothrow allocations were not counted (new)

- **Root cause:** same as CI-003. An allocation through the nothrow forms
  bypassed the counter, so a "zero allocations" result could miss it.
- **Fix:** CI-003.
- **Evidence:** the seven zero-allocation assertions still hold with every
  form counted.
- **Status:** FIXED BUT NOT VERIFIED (Linux).

## CI-010: cibuildwheel major version

`pypa/cibuildwheel@v2.23` is a composite action and runs. Its current major
is v4, which changes the supported Python versions and the build defaults.
The wheels workflow has never run. Upgrading needs a validated run of
`wheels.yml` (manual dispatch), so the upgrade was not made blind.

**Status:** ACCEPTED RISK.

## CI-011: Doxygen never run

Doxygen is not installed on the development machine. In CI it was skipped
after the Sphinx failure.

**Status:** OPEN. After the next CI run its warnings must be reviewed before
it can be made fatal.

## CI-012: macOS availability for a private repository

The repository is private. macOS jobs draw from the account's included
minutes at the macOS rate. Whether the account can run them is not visible
from the CLI.

**Status:** OPEN. If the `macos-26` jobs do not start, the macOS rows are
BLOCKED, not removed. `tools/validate-macos-arm64.sh` is then the way to
validate on a Mac.

## CI-013: Clang omits unescaped new-expressions (run 2)

- **Observed.**
  - Linux Clang Release and macOS Apple Clang Release:
    `AllocationInstrumentation.NewExpressionsAreCountedOnce` counted 0
    instead of 5 for six of its eight lines (`tests/alloc/test_allocations.cpp:297-304`).
  - The two nothrow scalar forms were counted.
- **Root cause.**
  - C++ allows a compiler to omit the allocation of a new-expression whose
    pointer does not escape ([expr.new]/10).
  - In a `delete new int(1)` lambda nothing observes the pointer, so Clang
    omits both calls.
  - Direct calls of `::operator new` are not new-expressions and were all
    counted.
  - The counter was right; the positive control was not a reliable one.
- **Generated-code evidence** (`tools/alloc-elision-probe.sh`,
  `tests/alloc/elision_probe.cpp`):
  - MinGW GCC 14.2 at `-O2`/`-O3` also omits the unescaped scalar, array and
    over-aligned new-expressions, and keeps the nothrow one. At `-O0` it
    keeps everything.
  - MSVC 19.44 `/O2` keeps all eight.
  - Every compiler keeps the escaped forms.
  - Clang and Apple Clang are probed in CI; there is no full Clang toolchain
    locally.
  - Logs: `data/phase97/local/elision_probe_*.txt`.
- **Fix.**
  - The counter moved to `tests/alloc/counter`, a separate object library
    shared by the tests and the benchmarks.
  - Positive controls pass their pointer through `alloc_counter::escape()`, a
    store to and load from a `volatile` pointer that the compiler must treat
    as observed.
  - New tests:
    - `PositiveControlsAreCounted` (`std::vector`, `std::string`, an FFT plan
      built in the library);
    - `NegativeControlsCountZero` (arithmetic on existing buffers, stack
      arrays);
    - `UnescapedNewExpressionsMayBeOmitted`, which records the compiler's
      choice and accepts only 0 or exactly one allocation per call;
    - `ReportsItsBackend`.
  - Production optimisation levels are unchanged.
- **The seven zero-allocation results.**
  - They measure out-of-line library functions (libmddsp), where no
    allocation can be omitted at the call site in the test.
  - They are 0 with MSVC, which omits nothing, and with GCC and Clang in CI.
  - They remain measurements of the compiled library, not of every possible
    caller.
- **CI status:** FIXED BUT NOT VERIFIED.

## CI-014: ThreadSanitizer and global operator new/delete (run 2)

- **Observed.** The TSan job failed to link with "multiple definition of
  `operator new(unsigned long)`" and 23 more, between
  `libclang_rt.tsan_cxx` and `tests/alloc/test_allocations.cpp` and
  `benchmarks/fft_benchmark.cpp`. `benchmarks/phase7_benchmark.cpp` has the
  same definitions; its link had not been reached.
- **Root cause.** The ThreadSanitizer runtime defines the replaceable global
  allocation functions itself, as strong symbols. A program that also
  defines them cannot be linked with `-fsanitize=thread`.
- **Fix.**
  - One counter, two backends, chosen by CMake
    (`tests/alloc/counter/CMakeLists.txt`):
    - replaced operators in all other builds;
    - under `MDDSP_SANITIZE=thread`, the sanitizer's own
      `__sanitizer_install_malloc_and_free_hooks`. These see every
      allocation of the sanitizer allocator (operator new, malloc, calloc,
      realloc), so they count at least as much as the operator backend, and
      the program aborts if the hooks cannot be installed.
  - The tests and both benchmarks use the counter; no file defines the
    operators any more except the counter's replacement backend.
  - No linker flag allows duplicates, TSan stays on, and no report is
    suppressed.
  - A new CI step builds and runs a minimal two-thread program with
    `-fsanitize=thread`, to check the runner's TSan runtime independently.
    If the kernel's mmap randomisation is too high for the runtime, it
    applies and logs the documented `vm.mmap_rnd_bits=28`.
- **Under TSan:**
  - The two tests that need failure injection
    (`AllocationInstrumentation.FailureThrowsOrReturnsNull`,
    `ThreadPoolResources.ConstructorFailureAtEveryAllocationIsClean`) report
    SKIPPED with the reason.
  - All other allocation tests, including the seven zero-allocation ones,
    run with the hook backend.
- **CI status:** FIXED BUT NOT VERIFIED. It needs a Linux TSan run; TSan is
  not available on Windows.

## CI-015: ThreadPool resource exhaustion on macOS (run 2)

- **Observed.** On macOS arm64, `ThreadPool.ParallelFftWithMorePiecesThanValuesMatchesSerial`
  threw "thread constructor failed: Resource temporarily unavailable".
- **Root cause.**
  - The test builds `ThreadPool(n / 8 + 1)` with n = 2^15, that is 4096
    worker threads.
  - Audit M2 needs more work pieces than k values, which with n = 2^15 takes
    more than 4096 threads.
  - macOS limits threads per process (`kern.num_taskthreads`), and EAGAIN is
    its answer.
  - The constructor behaved as documented: it joined the started workers and
    propagated `std::system_error`.
  - The CI log of the next run prints `kern.num_taskthreads` and
    `ulimit -u` as evidence; that value has not been read yet.
- **Fix.**
  - The work-split arithmetic of the threaded FFT moved, unchanged, into
    `src/transforms/parallel_split.hpp`.
  - `ThreadPool.ParallelFftSplitCoversEveryStageForAnyPoolSize` checks it for
    pool sizes up to 2^24 and n up to 2^22 on every platform, without
    starting threads: piece >= 16, a multiple of 16, and every k covered
    exactly once.
  - The end-to-end 4097-thread test is kept. It reports SKIPPED, with the
    OS error, only when the platform refuses the threads with EAGAIN; any
    other error fails.
  - New `ThreadPoolResources` tests (tests/alloc):
    - an allocation failure at each of the first 40 allocations of
      `ThreadPool(8)` either fails cleanly or the pool works, and the
      process can start threads afterwards;
    - `ThreadPool(SIZE_MAX)` fails with `std::length_error` before starting
      any thread.
- **Not done:** the thread count of the test was not lowered.
- **CI status:** FIXED BUT NOT VERIFIED.

## CI-016: Elliptic bandpass poles on macOS arm64 (run 2)

- **Observed.**
  - Python macOS arm64 (NumPy 2.5.5, SciPy 1.18.1, Python 3.12.10):
    `test_iir_designs_match_scipy[bandpass-ellip]`.
  - Stability, frequency response (< 1e-11) and filter output (< 1e-10)
    agreed.
  - `np.allclose(np.sort_complex(p), np.sort_complex(pr), atol=1e-12)`
    failed.
  - The same test passes on Linux x86-64 and arm64 and on Windows.
- **Analysis.**
  - `np.sort_complex` orders by real part, then imaginary part.
  - If the two members of a conjugate pair differ in the last bit of their
    real part on one side only, that side sorts x+iy before x-iy and the
    other side does the opposite. The comparison then measures |2y|, about
    1, while every pole agrees to 1e-16.
  - A frequency response that matched to 1e-11 is consistent with this, and
    hard to reconcile with a real pole error above 1e-12.
  - On Windows all pairs are bit-exact conjugates on both sides, and the
    largest pole error is 1.2e-16 over all 16 cases
    (`data/phase97/local/iir_pole_report_windows.txt`).
  - The macOS values were not printed in full by the failing assertion, so
    this is the probable cause, not yet a confirmed one.
- **Fix (test only; the design code is unchanged).**
  - `assert_roots_match` pairs the roots one to one with
    `scipy.optimize.linear_sum_assignment`. It applies the same per-pair
    tolerance (1e-12 for poles, 1e-9 for zeros, np.allclose's rtol where the
    old line used it) and prints every pair at full precision, with absolute
    error and ULP distance, on failure.
  - `test_root_matching_is_independent_of_order_and_still_strict` shows the
    sort failure on a one-bit asymmetry and still rejects a 1e-9 error.
  - The tolerance is not widened.
  - `tools/iir_pole_report.py` runs in every Python CI job and prints, per
    family and band, the sorted and matched errors, how many conjugate pairs
    are not bit-exact on each side, and the ellip bandpass poles at full
    precision.
- **What would change the conclusion.** A matched error above 1e-12 on macOS
  in that report. That would be a real numerical difference, to be traced
  through the prototype, frequency transformation and bilinear stages,
  instead of a test artefact.
- **CI status:** FIXED BUT NOT VERIFIED.

## CI-017: Doxygen warnings (run 2)

- **Observed.** Doxygen 1.9.8 ran for the first time: 191 warnings (240 log
  lines), listed in `data/phase97/run2/doxygen_warnings.txt`.
  - 156: public C++ API members without documentation. By file:
    - `backends/cuda.hpp` 23
    - `adaptive/adaptive.hpp` 22
    - `graph/graph.hpp` 18
    - `audio/features.hpp` 13
    - `filters/filter.hpp` 11
    - `filters/design.hpp` 10
    - `tuning/fft_cost_model.hpp` 9
    - `core/aligned_allocator.hpp` 8
    - `transforms/fft.hpp` 6
    - `core/rows.hpp` 6
    - `filters/fft_filter.hpp` 5
    - `transforms/stft.hpp`, `real_fft.hpp` and `dct.hpp` 4 each
    - `filters/filter_bank.hpp` 3
    - `core/thread_pool.hpp` 3
    - `streaming/ring_buffer.hpp`, `core/types.hpp` and `audio/resample.hpp`
      2 each
    - `mathematics/convolution.hpp` 1
  - 35: links in `README.md` (an input of the Doxygen main page) to
    `docs/*.md` that Doxygen cannot resolve.
- **Decision.**
  - Not fixed in the CI validation: writing correct contracts for 156 members is API
    documentation work, and invented descriptions are worse than none.
  - Tracked as the API documentation backlog in `ROADMAP.md`: parameters, returns, exceptions,
    ownership, thread safety, numerical assumptions and workspaces, taken
    from code and tests.
  - The Doxygen step stays non-fatal until then.
  - Sphinx (the Python reference) is clean with `-W`.
- **Status:** OPEN.

## CI-018: Skip reasons not reported (run 2)

- **Observed.**
  - The Python jobs run `pytest -q`, which prints counts but no skip
    reasons.
  - macOS skipped 88 tests and the other plain Python jobs 87; the extra
    skip cannot be identified from the log.
- **Fix:** `-rs` in the Python and packaging jobs, so every skip is listed
  with its reason.
- **Status:** FIXED BUT NOT VERIFIED.

## CI-019: MSVC debug containers terminate on allocation failure (found locally)

- **Observed.** The new `ThreadPoolResources.ConstructorFailureAtEveryAllocationIsClean`
  ended the process with exit code 3 (`std::terminate`) in MSVC Debug
  builds only.
- **Root cause.**
  - A scratch program (`data/phase97/local/threadpool_failure_injection_msvc.txt`)
    failed the k-th allocation of `ThreadPool(8)`. Only k = 1 terminates.
  - That allocation is the container proxy of the pool's
    `std::vector<std::thread>` member. Under `_ITERATOR_DEBUG_LEVEL=2`, MSVC's
    `vector()` is declared `noexcept` (`<vector>`, line 670 in 14.44) and
    allocates the proxy through `_Alloc_proxy` (`<xmemory>`, line 1219).
  - The failure therefore calls `std::terminate` inside the standard library,
    before the `ThreadPool` constructor body runs.
  - Every failure at k = 2..9 (the reserve and the thread starts) throws
    `std::bad_alloc` cleanly, and the pool joins its started workers.
  - In Release, k = 1..8 all throw cleanly.
  - Every standard container behaves this way in this MSVC mode.
- **Decision.**
  - mdDSP is not changed for a debug-mode property of one standard
    library.
  - The test starts the injection at k = 2 only under MSVC
    `_ITERATOR_DEBUG_LEVEL == 2`, records that in a test property, and says
    so in a comment.
  - All other builds inject from k = 1.
- **Status:** ACCEPTED RISK.

## Run 3 confirmations (50056367561)

- **CI-015.**
  - The macOS runner reports `hw.ncpu: 5`, `kern.num_taskthreads: 3072`,
    `kern.num_threads: 15360` and `ulimit -u: 2000`.
  - The 4097-thread test needs 4096 workers in one process, over the
    per-process limit. On macOS it is reported **SKIPPED** (EAGAIN), not
    passed.
  - It **PASSED** on Linux x64 (GCC, ASan), Linux arm64, Windows MSVC
    Release/Debug and MinGW (Release, UBSan).
  - `ThreadPool.ParallelFftSplitCoversEveryStageForAnyPoolSize` and both
    `ThreadPoolResources` tests passed on macOS.
- **CI-016.**
  - `tools/iir_pole_report.py` on macOS arm64 (NumPy 2.5.5, SciPy 1.18.1):
    for ellip bandpass the sorted pole error is 1.387 and the matched error
    is 2.765e-16. The largest matched pole error over the 16 cases is
    4.710e-16, against a tolerance of 1e-12.
  - The asymmetry count "1+0 / 0+0" shows that one mdDSP conjugate pair
    is not bit-symmetric on that platform; SciPy's pairs are.
  - Cause confirmed: the sorted comparison paired x+iy with x-iy.
  - There is no numerical defect under the 1e-12 contract. Making mdDSP's
    pairs exactly conjugate would be an enhancement, not a fix.
  - **CLOSED.**
- **CI-018.** The macOS-only skip is
  `test_distinct_workers_values_do_not_accumulate_thread_pools` through
  `_native_threads()` (`tests/python/test_audit_phase9_fixes.py:92`). The
  helper counts native threads on Linux (`/proc`) and Windows (Toolhelp)
  only, so on macOS this thread-accumulation check is not run. This is a
  known coverage gap, not a pass.

## CI-020: Sized deallocation with Clang 18 and libstdc++ (run 3)

- **Observed.** Linux Clang 18.1.3 Release and TSan:
  `tests/alloc/test_allocations.cpp:198, 200, 207, 209, 326`: "no matching
  function for call to 'operator delete'" for the sized forms, scalar and
  array, plain and aligned.
- **Root cause.**
  - libstdc++ 14 declares the sized deallocation functions in `<new>` only
    `#if __cpp_sized_deallocation` (lines 139–175).
  - GCC and MSVC define that macro by default; Clang enables
    `-fsized-deallocation` by default only from Clang 19.
  - In run 2 the calls compiled because the same file *defined* those
    operators, and a definition is a declaration. Since CI-013/CI-014 moved
    the definitions to `tests/alloc/counter`, the test relies on `<new>`.
  - Apple Clang 21 (libc++) is not affected.
- **Minimal reproduction** (before the fix;
  `data/phase97/local_iteration3/ci020_repro.txt`):
  - A file with `::operator delete(p, 24)` and
    `::operator delete[](q, 24, std::align_val_t{128})`.
  - Checked with the Clang 19 frontend (clang-tidy) against libstdc++ 14.2
    headers (MinGW).
  - The same two errors without the flag (and with
    `-fno-sized-deallocation`); none with `-fsized-deallocation`.
- **Fix.**
  - `tests/alloc/counter/CMakeLists.txt` compiles a probe of a sized delete
    call (`check_cxx_source_compiles`).
  - Only if it fails and the same probe compiles with `-fsized-deallocation`
    is that flag added, PUBLIC on the counter target, so it applies to the
    allocation tests and the two benchmarks only, never to the library.
  - Otherwise configuration stops with an error.
  - No test, overload or warning flag was removed; no global declaration
    was added.
- **Local check of the flag branch.**
  - MinGW GCC 14.2 configured with `CMAKE_CXX_FLAGS=-fno-sized-deallocation`,
    which reproduces Clang 18's default.
  - Result: "MDDSP_SIZED_DEALLOCATION_BY_DEFAULT - Failed",
    "…_WITH_FLAG - Success", the flag added, `mddsp_alloc_tests` built,
    19/19 passed (`ci020_cmake_flag_branch.txt`).
- **TSan.** The TSan runtime defines the sized forms (`_ZdlPvm` in
  `tsan_new_delete.cpp`); the hook backend does not define operators.
- **Status:** FIXED BUT NOT VERIFIED. No Linux Clang toolchain is available
  locally.

## CI-021: Allocation elision probe on Linux Clang (run 3)

- **Observed.** Linux Clang 18 `-O3`: 0 calls for all eight probes,
  including the escaped ones, while GCC 13 (x64, arm64), MinGW GCC 14 and
  Apple Clang 21 report 1 per escaped probe.
- **Root cause.**
  - The probe parsed assembly for `(call|jmp|bl|b)` followed by whitespace.
  - GCC prints `call _Znwm`, and Apple Clang on arm64 prints `bl __Znwm`.
  - LLVM's x86-64 AT&T printer uses suffixed mnemonics (`callq`, `jmpq`),
    which the pattern cannot match (`ci021_parser_check.txt`).
  - So the 0s were a parser artefact.
  - Runtime evidence agrees: the escaped new-expression controls passed with
    Apple Clang in run 3. The Linux Clang runtime tests have not run yet
    (CI-020).
  - The full Linux Clang assembly was not printed in run 3, so the
    `callq` form is the expected cause, to be shown by the new probe's
    output.
- **Fix.**
  - Each probe function is now compiled into its own object file. The
    primary result is the object's undefined references to the global
    allocation functions (`nm -u`), which does not depend on assembly
    syntax.
  - Two cross-checks:
    - assembly instructions naming such a symbol, with any mnemonic;
    - for Clang, calls in the LLVM IR.
  - The probe fails if an escaped probe has no reference, or if the columns
    disagree, and prints the escaped probe's allocation lines.
  - Checked locally with MinGW GCC 14.2 at `-O3` and `-O0`: the columns
    agree, and at `-O3` the unescaped scalar, array and aligned probes have
    no reference (`ci021_probe_mingw_gcc14.txt`).
  - The probe is evidence; the runtime controls in
    `tests/alloc/test_allocations.cpp` remain the test.
- **Status:** FIXED BUT NOT VERIFIED.

## CI-022: Workflow diagnostics (run 3)

- **Observed.**
  - After the Clang build failed, the SIMD step ran and reported "No such
    file or directory" for the test binary.
  - The TSan smoke test printed `cat: /proc/sys/vm/mmap_rnd_bits:
    Permission denied`.
- **Fix.**
  - The Build step has an id. The SIMD step runs only if the build
    succeeded, and also after a ctest failure, so a real SIMD failure is
    still shown.
  - The elision probe, which does not need the build, stays independent.
  - The smoke test reads the value with `sysctl -n`, falling back to
    `sudo`.
- **Status:** FIXED BUT NOT VERIFIED.

## CI validation closure: run 4 (50062047163, commit `2a3a651`)

19 of 19 jobs succeeded. The only annotation was GitHub's notice about macOS
arm64 queue times; there was no Node.js 20 warning. All logs are in
`data/phase97/run4/`, and the per-job test states in
`data/phase97/run4/test_states.txt`.

**ThreadSanitizer** (`C++ ubuntu-24.04 clang-tsan RelWithDebInfo`, Clang 18.1.3):
- 269 tests registered: 256 passed, 13 skipped, 0 failed. No
  "WARNING: ThreadSanitizer" in the log.
- The 13 skips:
  - 10 CUDA tests (no backend in CI);
  - `Simd.AArch64SelectsNeon` (x86-64);
  - `AllocationInstrumentation.FailureThrowsOrReturnsNull` and
    `ThreadPoolResources.ConstructorFailureAtEveryAllocationIsClean`, which
    need failure injection and so the replaced-operator backend. Both run
    and pass in the 9 other C++ jobs.
- Passed under TSan, among others:
  - every `ThreadPool.*`, `Threads.*` and `Concurrency.*` test;
  - `Phase92.ThreadPoolRunsEveryItemOnEveryPath`;
  - the 4097-thread FFT test;
  - the seven zero-allocation tests and the other
    `AllocationInstrumentation.*` tests, counted through the sanitizer
    hooks.
- Smoke test: `vm.mmap_rnd_bits=28` on the runner, so the `sysctl`
  workaround branch did not run.

**Allocation elision evidence** (`tools/alloc-elision-probe.sh -O3`).
Columns are references to a global operator new: in the object file
(`nm -u`), in the assembly, and in the LLVM IR (Clang only).

| Compiler | Unescaped scalar / array / aligned | Unescaped nothrow | Escaped (all four) | Escaped scalar in assembly |
|---|---|---|---|---|
| Clang 18.1.3 (x86-64, Release and TSan jobs) | 0 / 0 / 0 (object, asm, IR) | 0 | 1 each (object, asm, IR) | `callq _Znwm@PLT` |
| Apple Clang 21 (arm64) | 0 / 0 / 0 | 0 | 1 each | `bl __Znwm` |
| GCC 13.3 (x86-64) | 0 / 0 / 0 | 1 | 1 each | `call _Znwm@PLT` |
| GCC 13.3 (aarch64) | 0 / 0 / 0 | 1 | 1 each | `bl _Znwm` |
| MinGW GCC 14.2 (CI) | 0 / 0 / 0 | 1 | 1 each | `call _Znwy` |
| MSVC 19.44 /O2 (local) | 1 / 1 / 1 | 1 | 1 each | `call ??2@...` |

**Platform-specific test limitations carried forward.** Each is reported as
SKIPPED, never as passed.

| Limitation | Where | Covered instead by |
|---|---|---|
| 4097-thread end-to-end FFT test skipped (`kern.num_taskthreads` 3072 < 4096) | macOS arm64 | the same test passing on Linux x64/arm64, Windows and under TSan; the split-arithmetic test on every platform |
| `test_distinct_workers_values_do_not_accumulate_thread_pools` skipped (no native thread count) | Python macOS | Linux and Windows runs |
| Failure-injection allocation tests skipped | TSan (hook backend) | 9 other C++ jobs |
| First injection point excluded (CI-019) | MSVC Debug only | all other builds start at the first allocation |
| JAX and torchaudio tests skipped | all CI jobs (not installed) | development machine only (the PyTorch integration work) |
| CUDA tests skipped | all CI jobs (no GPU runner) | RTX 5070 locally; see below |

**Outstanding validation, not covered by any CI job.**
- CUDA on Linux, and the CUDA tests in CI: validated only on the
  development machine's RTX 5070 under Windows.
- NVIDIA Compute Sanitizer: never run. On Windows it needs an administrator
  setting the maintainer has not allowed.
- Jetson and other physical edge hardware: never run.
- Documentation debt: CI-017, 191 Doxygen warnings, the API documentation backlog.
- cibuildwheel and the wheels workflow: CI-010, never dispatched.

**Status after run 4.** Every issue opened in the CI validation is VERIFIED or
CLOSED except CI-010 (accepted risk), CI-017 (open, the API documentation backlog) and CI-019
(accepted risk). None of these three is a CI failure or a correctness
defect.

---

# Safety and correctness audit: safety and correctness audit (SC-001 to SC-031)

- **Branch:** `phase-9.8-safety-correctness`.
- **Details:** root cause, reproduction, test and evidence for each issue
  are in [phase9.8-safety-correctness.md](safety-and-correctness.md)
  §2.
- **Status values:** as above. "VERIFIED LOCALLY" means the regression test
  failed on the unfixed code and passes in every local build.
- **Remote CI:**
  - Run 1 (50086836825, PR #1, head `ebe06f0`): 11 jobs failed and 1 was
    cancelled.
  - Root causes:
    - SC-028 was incomplete, and libFuzzer found SC-030;
    - the rows fuzz harness allocated without a bound;
    - the fuzz driver could wait on a Debug CRT dialog (the MSVC Debug job
      made no progress for 84 min);
    - the report was missing from the toctree;
    - Graphviz was missing (since the CI validation);
    - there were no CI time limits.
  - SC-031 and a harness evaluation-order defect were found while resolving
    it.
  - All are fixed and validated locally (report §15).
  - Run 2 (50113051118, head `c708cf8`): 19/20.
    - Every C++ job passed except clang-tsan, which did not link: the fuzz
      driver's operator new clashed with the TSan runtime.
    - Fuzz, Documentation (with Graphviz), Python and Packaging passed.
    - The TSan link is fixed locally (report §17).
  - Run 3 (50273420271, head `ed60235`): **20/20**.
    - TSan reported 0 warnings; libFuzzer was clean.
    - Every issue below marked VERIFIED LOCALLY is also verified by CI.
    - The raw-device-pointer extent check remains open, including the L-1
      deferral.
- **Commit IDs:** the CI validation entries above give the original commit IDs,
  on which CI ran. The history was rewritten later; the mapping is in
  report §16.

| ID | Sev. | Title | Status |
|---|---|---|---|
| SC-001 | P0 | YIN lag range converted to size_t before validation (UB, out-of-range reads) | VERIFIED LOCALLY |
| SC-002 | P0 | `levinson_durbin` order + 1 wrap (Python crash) | VERIFIED LOCALLY |
| SC-003 | P1 | `Graph::process` on a moved-from graph (null dereference) | VERIFIED LOCALLY |
| SC-004 | P2 | adaptive float parameters not validated after narrowing | VERIFIED LOCALLY |
| SC-005 | P1 | `PolyphaseResampler` size wrap with huge `up` | VERIFIED LOCALLY |
| SC-006 | P1 | partial in/out and workspace overlap accepted (FFT-FIR, resampler, adaptive, feature plans) | VERIFIED LOCALLY |
| SC-007 | P3 | generator phase reached 1.0 (sawtooth NaN) | VERIFIED LOCALLY |
| SC-008 | P2 | `is_stable({NaN})` returned true | VERIFIED LOCALLY |
| SC-009 | P1 | cost-model interpolation heap out-of-bounds read | VERIFIED LOCALLY (ASan) |
| SC-010 | P0 | `FftFirFilter` constructor heap write overflow for huge blocks | VERIFIED LOCALLY (ASan) |
| SC-011 | P3 | STFT `frames * bins` formed before checking | FIXED |
| SC-012 | P2 | AVX2 FIR masked tail loads past internal buffers | FIXED (guard-page tests) |
| SC-013 | P0 | CUDA `execute(DeviceBuffer)` batch overflow: out-of-bounds device writes | VERIFIED ON GPU |
| SC-014 | P0 | CUDA buffer byte-count overflow | VERIFIED ON GPU |
| SC-015 | P1 | CUDA plan device not checked against the current device | FIXED, NOT EXECUTED (one GPU) |
| SC-016 | P0 | twiddle upload not complete before non-blocking-stream kernels (wrong results 9/10) | VERIFIED ON GPU |
| SC-017 | P2 | CUDA host-path pool blocks leaked on error | FIXED, NOT EXECUTED |
| SC-018 | P2 | moved-from `cuda::FftPlan` (division by zero, null dereference) | VERIFIED ON GPU |
| SC-019 | P3 | stale CUDA error after a failed free | FIXED |
| SC-020 | P1 | complex input truncated in multichannel and per-channel torch paths | VERIFIED LOCALLY |
| SC-021 | P2 | misaligned NumPy buffers passed to C++ | VERIFIED LOCALLY |
| SC-022 | P2 | complex coefficients and windows truncated | VERIFIED LOCALLY |
| SC-023 | P2 | Graph reset/profiling and adaptive weights not guarded against concurrent process | VERIFIED LOCALLY |
| SC-024 | P3 | axis IndexError, `workers=True` | VERIFIED LOCALLY |
| SC-025 | P1 | high-order IIR band designs returned NaN coefficients (fuzzing) | VERIFIED LOCALLY |
| SC-026 | P2 | `resample_poly` huge-ratio allocation (fuzzing) | VERIFIED LOCALLY |
| SC-027 | P2 | spectrogram allocated before validating n_fft (fuzzing) | VERIFIED LOCALLY |
| SC-028 | P2 | RLS/Kalman matrix size products; Kalman `predict` exception safety. The first fix checked them after other members had allocated (CI run 1) | FIXED AGAIN, VERIFIED LOCALLY |
| SC-030 | P2 | `iir_sos` returned sections unstable as stored (poles about 1e-10 from z = 1; libFuzzer in CI) | VERIFIED LOCALLY |
| SC-031 | P2 | mel/linear filter bank `n + 2` and `n x (n_fft/2 + 1)` unchecked before allocation | VERIFIED LOCALLY (allocation-instrumented) |
| SC-029 | P3 | zero-energy windows gave NaN/inf silently | VERIFIED LOCALLY |

**Open limitations** (report §9):

| ID | Item | Status |
|---|---|---|
| L-1 | `execute_device` raw-pointer extent unchecked | P2, open: caller contract |
| L-2 | private `_ext` outputs without `.noconvert()` | P3, open |
| L-3 | Python and PyTorch P3 items | P3, open |
| L-4 | Compute Sanitizer not executed; no Linux CUDA, Jetson or multi-GPU | open risk |
| L-5 | low C++ coverage of features, generators and cost model | open risk |
| L-6 | libFuzzer, Linux sanitizers and TSan stress runs only in CI | pending |

