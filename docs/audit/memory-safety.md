# Memory safety and resource ownership

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-16. Starting point: the end of the numerical accuracy review
([numerical validation](numerical-accuracy.md)), whose fixes and
tests are kept. The source state at the start is recorded in
`docs/audit/data/phase9.3-baseline-manifest.txt`: 288 files with SHA-256
hashes, since the repository has no commits.

## 1. Baseline and method

**Baseline tests.** The last the numerical accuracy review run gave:

- MSVC Release: 241 tests (240 passed, 1 skipped).
- MSVC Debug: 243 (242 passed, 1 skipped).
- MSVC ASan: 241 (240 passed, 1 skipped).
- GCC 14 Release: 241 (233 passed, 8 skipped).
- pytest: 1091 passed, 2 skipped.

**Method.**

- **Components.** The components listed in the design requirements were reviewed for
  ownership and lifetime. The architecture review audit had six reviewers on the same
  code, so this review re-checks its conclusions with tests rather than
  re-reading everything.
- **New instruments:**
  - an allocation counter that replaces the global `operator new`, as a
    separate test program (`tests/alloc/test_allocations.cpp`);
  - concurrency stress tests in C++ (`tests/unit/test_concurrency.cpp`) and
    Python (`tests/python/test_phase93_memory.py`), which compare every
    thread's result bit for bit with a single-threaded reference;
  - an UndefinedBehaviorSanitizer build with GCC (new `MDDSP_SANITIZE=undefined`);
  - the CUDA Compute Sanitizer, attempted (§5).

**Tools available on this machine.**

| Tool | Status |
|---|---|
| MSVC AddressSanitizer | available, run |
| GCC UBSan | available in trap mode: MinGW ships no UBSan runtime, so UB stops the process instead of printing a report |
| ThreadSanitizer | unavailable: MSVC has none, MinGW GCC has none, and no Linux environment (WSL is not installed) |
| CUDA Compute Sanitizer 13.5.76 | present, but cannot attach to the GPU (§5) |

## 2. Defects found and fixed

| # | Severity | Defect | Root cause | Fix | Regression test |
|---|---|---|---|---|---|
| S1 | High | Windows GCC (MinGW-w64) builds crash in the AVX kernels: 14 of 251 tests died with SIGSEGV in the GCC Debug build | GCC bug 54412: MinGW-w64 GCC does not align the stack to 32 bytes for spilled AVX registers, and emits aligned moves for the spills. gdb shows `vmovapd %ymm0,-0x40(%rbp)` with `rbp = 0x5fe670`, a slot aligned to 16 bytes, not 32, in `fir_kernels_avx2.cpp:133`. Release builds spill less, which is why the architecture review/9.2 GCC runs (Release) passed. They are not immune | `-Wa,-muse-unaligned-vector-move` for the AVX2/AVX-512 kernel files under MinGW (`src/CMakeLists.txt`): the assembler rewrites aligned vector moves as unaligned ones, which cost the same on aligned data. This also covers the `alignas(32)` stack arrays of the FIR kernels, which MinGW does not align either | GCC Debug with UBSan: 251/251 (it crashed before). The plain GCC Release suite keeps passing |
| S2 | Medium | `FftPlan::execute(…, ThreadPool&)`, documented as allocation-free, made 4 heap allocations per call | `ThreadPool::parallel_for` took `const std::function&`. Each lambda whose captures exceeded `std::function`'s small buffer was copied to the heap | `parallel_for` takes `IndexFunction`, a non-owning reference to the callable (two pointers; `thread_pool.hpp`). Callers are unchanged, since lambdas and `std::function` both convert to it | `Allocations.FftPlanWithThreadPool`: 20 allocations per 5 calls before, 0 after |
| S3 | Medium | `LearnableFilterBank` backward copied the broadcast input once per filter | The coefficient gradient reshaped the stride-0 view `(B, F, n)` into `B·F` contiguous rows | A broadcast-aware coefficient gradient (`_tap_grad_broadcast`): the direct path runs per filter on the shared rows; the FFT path takes one spectrum of x, broadcast over the filters. Same per-row values and summation order, so the gradients are bitwise identical | `test_filter_bank_backward_does_not_materialise_the_broadcast_input` (3 cases): a guard raises if a stride-0 tensor is materialised, and gradients are compared bit for bit with the old path |
| S4 | Low | `SpectrogramPlan::execute` (documented as allocation-free with a workspace) allocated once per call in MSVC Debug builds | `Stft::analyze` constructed an empty `AlignedVector` for the (unused) Bluestein workspace; MSVC's debug iterators allocate a container proxy even for an empty vector. Release builds were unaffected | No container is constructed unless the frame size needs a workspace (`std::optional`) | `Allocations.FeaturePlansWithWorkspace` in the MSVC Debug build: 5 allocations per 5 calls before, 0 after |

S3 completes the architecture review item M20, whose forward-pass half was fixed in the numerical accuracy review.

## 3. FilterBank backward: measurements

**Setup.**

- Script: `benchmarks/python/phase93_filterbank_memory.py`.
- Raw data: `docs/performance/data/phase93_filterbank_memory.json`.
- Configuration: 65 taps, 16000 samples per signal, float64.
- Each configuration ran in its own process. Gradients were compared bit for
  bit between the two paths: all 30 configurations are identical.

**Metrics.**

- **Allocated:** all bytes allocated through PyTorch during one forward +
  backward, each allocation counted once (torch.profiler, the op's own
  allocations).
- **Peak:** the maximum of live PyTorch allocations during the step,
  replayed from the profiler's allocation and free events.
- **Natural:** output + its gradient + the input gradient, 3·B·F·n·8 bytes:
  memory any implementation needs.
- **Latency:** the median of 15 runs.
- **Conditions.** Measured while another process trained models on 6
  threads: latencies are comparable between the two paths, not absolute.
- **Thread budget (methodology audit, the performance validation).** In the rows with more
  than one thread, PyTorch was limited to 6 threads (`torch.set_num_threads`)
  while mdDSP's kernels used `workers=-1` (24). Both paths ran with this
  same setting, so the before/after comparison holds, but the "Threads"
  column means "PyTorch 6, mdDSP 24", not a single equal budget.

| Threads | B | F | Allocated before → after (MB) | Peak (MB) | Natural (MB) | Backward before → after (ms) |
|---|---|---|---|---|---|---|
| 1 | 1 | 4 | 6.3 → 5.5 | 1.0 | 1.5 | 1.0 → 0.9 |
| 1 | 1 | 16 | 25.3 → 21.4 | 4.2 | 6.1 | 2.9 → 2.1 |
| 1 | 1 | 64 | 101.4 → 84.8 | 16.7 | 24.6 | 15.3 → 9.3 |
| 1 | 4 | 16 | 108.1 → 84.2 | 16.5 | 24.6 | 15.3 → 9.1 |
| 1 | 16 | 32 | 862.4 → 666.8 | 131.2 | 196.6 | 109.1 → 75.8 |
| 1 | 16 | 64 | 1724.7 → 1329.4 | 262.4 | 393.2 | 302.1 → 224.5 |
| 6 | 4 | 64 | 432.6 → 333.7 | 65.8 | 98.3 | 27.1 → 17.1 |
| 6 | 16 | 16 | 431.2 → 335.5 | 65.6 | 98.3 | 30.1 → 16.6 |
| 6 | 16 | 64 | 1724.7 → 1329.4 | 262.4 | 393.2 | 106.0 → 73.0 |

The full table (F = 4, 8, 16, 32, 64; B = 1, 4, 16; 1 and 6 threads) is in
the JSON file.

- **Allocated bytes** fall by 12–23 %.
- **Backward time** falls by a median of 28 % (from −0.5 % to 45 %). The
  smallest configuration (6 threads, B = 1, F = 4) is unchanged within
  noise; the gain grows with F and B.
- **The peak is unchanged.** It is set by the output-sized tensors (the
  output, its gradient, and the FFT path's padded rows and spectra), and it
  stays below the natural size. The removed input copies were transient and
  not alive at the peak. So the fix reduces allocation traffic and time,
  not peak memory. The differentiable DSP report's figure of a "16 MB transient copy
  per batch" referred to these copies.
- **Still allocated, by design.** About 3.4× the natural size is allocated
  in total. This is the FFT coefficient-gradient path:
  - g padded to a power of two (16384 here);
  - the spectra of g and the product;
  - the inverse-transform rows.

  These are gradient-sized intermediates, not copies of the input. Reducing
  them would need a fused correlation kernel, which is future optimization work work.
- **Forward pass.** The forward makes no input copy since the numerical accuracy review (M20).

## 4. Ownership, lifetime and validation review

The contracts are written down in [docs/guide/memory.md](../guide/memory.md).
The table gives the review result per component and the evidence.

| Component | Ownership and lifetime | Validation | Evidence | Status |
|---|---|---|---|---|
| `RowView`, spans | Borrowed for the call; never stored | Null with a non-empty extent, writable overlap, and address overflow throw | `test_rows.cpp` | Correct |
| FFT, real FFT, DCT, STFT plans | Own their tables; `const` execution | Sizes are validated before inner plans are built (L8); workspace overlap is rejected (L6) | `Phase92.*`, `Concurrency.*` | Correct |
| Reusable workspaces | Caller-owned; one call at a time | Size and overlap are checked | `Phase92.OverlappingWorkspacesAndOutputsAreRejected` | Correct |
| Streaming filters, FilterBank, resampler, adaptive filters | Own their state; one stream each | Block sizes are checked; in place is allowed, partial overlap rejected | `Allocations.StreamingFilters`, `test_streaming_filter_state_is_per_object` | Correct; not thread-safe by design (documented; Python raises on concurrent use) |
| Graph buffers | Own buffers, sized at `compile()` | Operand ids (H1), exception-safe `compile` (M4), moved-from object (L3) | `Graph.RejectsInvalidUse`, `Phase92.MovedFromGraphIsEmptyAndThrows`, `Allocations.GraphProcess` | Correct |
| Thread-local scratch (bindings) | Per thread; grows, never shrinks; freed when the thread ends | Not shared between threads | `test_stateless_functions_are_deterministic_under_concurrency` | Correct; retention documented (§6) |
| Python capsules | `vec()` results own a heap `std::vector` through a capsule | — | `test_results_own_their_memory` | Correct |
| NumPy arrays | Borrowed during the call; results are new arrays | dtype, byte order and layout are checked; `out=` is strict (M10) | `test_cpu_zero_copy_input_is_read_in_place`, the architecture review tests | Correct |
| DLPack | `np.from_dlpack` keeps the producer alive; GPU producers are rejected (M9) | Device type is checked first | `test_dlpack_import_keeps_the_producer_alive` | Correct |
| PyTorch tensors | Outputs are new tensors and never alias inputs; conj/neg views are resolved (H4) | dtype and device checks; CPU-only operators raise for CUDA tensors | `test_torch_outputs_share_no_memory_with_inputs_and_survive_them` | Correct |
| CUDA device buffers | `DeviceBuffer` and `Stream` are RAII; host-path staging uses a private pool (M11) | §5 | `test_cuda_host_path_memory_is_bounded_and_releasable`, `CudaFft.*` | Correct as far as testable without the sanitizer |
| Autograd saved tensors | Only what the requested gradients need; the FilterBank input is saved as one storage | — | the differentiable DSP work tests and S3 | Correct |

**Buffer and tensor validation.**

| Case | Result | Evidence |
|---|---|---|
| Invalid sizes or shapes | Raises | the architecture review H2, M5, M7, L29 and the numerical accuracy review edge-case probe (3266 cases, no crash) |
| Negative and zero strides | Read in place where supported (read-only rows may repeat), otherwise copied; writable rows with a zero stride raise | `test_rows.cpp`, the batch-processing work batch tests |
| Non-contiguous tensors | Copied once, as `would_copy` predicts, or read in place | the batch-processing work/8 tests |
| Partial overlap; exact in place | Partial overlap raises; exact in place is supported where documented | `FftPlan`, `RealFftPlan`, streaming filters; L6 |
| Read-only buffers | Read; read-only outputs raise | `rows_of_array` (`batch.cpp`) |
| Unaligned memory | Supported: the SIMD kernels use unaligned loads and stores on user data. float64 and complex128 arrays offset by 1 byte gave the same results for `fir_filter`, `fft`, `rfft` and `sosfilt` | Probe in §7 |
| Wrong dtype | Raises, or converts as documented in `docs/guide/arrays.md` | the numerical accuracy review N17, L15, N21 |
| Size overflow | Checked: `RowView` address range, CUDA `batch·size` (L11), resample length (L25), `next_smooth_size` (L26), `execute_device` | the numerical accuracy review tests |
| Empty input | Defined per function (empty result or controlled error) | the numerical accuracy review edge-case table |

## 5. CUDA

- **`execute_device`** (raw device pointers) verifies:
  - the current device;
  - `batch·size` overflow;
  - null pointers;
  - that each pointer is device memory of the plan's device;
  - that the buffers do not overlap.
- It cannot verify the length of each allocation, or that the memory
  outlives the asynchronous execution. These are documented as the
  caller's responsibility.
- **Through `mddsp.torch`,** the buffers are PyTorch tensors on the
  current stream, so the caching allocator orders reuse after the kernels.
  This is tested by `test_runs_asynchronously_on_the_current_stream` and
  `test_two_streams_concurrently`.
- **Other properties:**
  - Kernel launch errors are checked after every launch.
  - Plans release their twiddle buffers in their destructors.
  - The private host-path pools live for the process; at most 64 MiB is
    cached per device, and `cuda_release_memory()` returns it.
- **Multiple devices:** not testable; one GPU is installed.
- **CUDA Compute Sanitizer: NOT RUN.** The `memcheck`, `racecheck`,
  `initcheck` and `synccheck` tools were each started on the CUDA tests
  (`CudaFft.*:Cuda.*`).
  - Each reported "Failed to initialize WDDM debugger interface. Please run
    EnableDebuggerInterface.bat as an administrator" and "Device not
    supported". `racecheck` then crashed.
  - Running that script changes a system-wide registry setting (HKLM),
    which was not done without the maintainer's approval.
  - Logs: `docs/audit/data/phase93/sanitizer_*.txt`.
  - No kernel has therefore been checked by a sanitizer.

## 6. Remaining risks (not defects)

- **Caller data races.**
  - The GIL is released during computation, so another Python thread can
    write to an input array while mdDSP reads it. The result is then
    undefined, as for any GIL-releasing library.
  - Stateful objects detect concurrent use in Python. In C++ they do not.
- **Retained memory.**
  - The bindings' thread-local scratch buffers grow to the largest request
    and are freed only when the thread ends. Pool threads end when their
    pool is evicted (at most 2 × hardware threads in cached pools).
  - The CUDA host-path pools keep up to 64 MiB per device.
- **No ThreadSanitizer run.** Data-race freedom of the thread pool and the
  plan caches is supported by the stress tests (bitwise-identical results,
  8 threads × 20–50 rounds) and by review, but not by a race detector.
- **No Compute Sanitizer run** (§5).

## 7. Regression results

The run after all the memory-safety review changes is recorded in §7 of the final validation
report ([phase9-final-validation](../validation-summary.md)), together
with the other phases. Specific to this review:

- **Allocation tests:** 7/7 in MSVC Release and Debug. The thread-pool case
  failed before S2, and the spectrogram case in Debug before S4.
- **Concurrency gtests:** 3/3. Python memory and concurrency tests: 16/16.
- **GCC UBSan (trap mode), Debug:** 251/251. Before S1, 14 crashed. Log:
  `docs/audit/data/phase93/ctest_gcc_ubsan_debug.txt`.
- **Unaligned-input probe:**

  ```python
  buf = np.zeros(8 * 4096 + 1, np.uint8)
  x = np.frombuffer(buf.data, np.float64, 4096, offset=1)   # address % 8 == 1
  # fir_filter(method="direct"), fft, rfft and sosfilt equal the aligned results
  ```
