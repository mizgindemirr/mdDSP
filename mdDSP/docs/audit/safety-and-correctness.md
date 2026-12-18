# Safety and correctness audit

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

- **Date:** 2026-12-17.
- **Branch:** `phase-9.8-safety-correctness`, based on `main` at `b1922dd`:
  the CI validation final audit commit. The maintainer rewrote the history
  after this review started; that
  commit was `5d71c6c` before the rewrite, with an identical tree (§16).
- **Remote CI at the start:**
  - run 50065380842 on the original `5d71c6c`: 19/19 jobs successful;
  - after the rewrite, run 50072599843 on `b1922dd`: 19/19 successful
    (both checked read-only with `gh run view`).
- **Issue IDs:** SC-001 to SC-031. They are also listed in the
  [validation issue registry](issue-registry.md).

## Summary

The final recorded CI run (50273420271, commit `ed60235`) passed all 20
jobs. Six fuzz targets completed with 3,136,635 executions in total; the
ThreadSanitizer job reported no warnings. The audit recorded 31 defects:
6 P0, 7 P1, 13 P2 and 5 P3. All P0 and P1 findings were resolved with
regression tests according to the audit records.

The earlier runs failed (8/20, then 19/20). Their findings and fixes are
retained below. The outstanding limitations in §9 remain open, including
raw CUDA device pointer extent checks and Compute Sanitizer validation.
A green CI run is not a guarantee of security or production readiness.

## 1. Method

**Four independent read-only reviews** covered the whole implementation:
- transforms and SIMD kernels;
- filters, audio, spectral, adaptive and graph code;
- the CUDA backend and the pybind11 bindings;
- the Python and PyTorch layer.

Every reported finding was then handled the same way:

1. Reproduced with a new test, or a standalone program, run on the unfixed
   code (`git archive` of the baseline where the working tree had already
   changed).
2. Classified: confirmed defect, documented contract, unsupported use, or
   no defect.
3. Fixed in the smallest way.
4. Re-run.

**New infrastructure:**
- guard-page boundary tests;
- six structured fuzz targets;
- concurrency stress tests;
- a coverage build.

**libFuzzer in CI found one more (SC-030).** The fuzz runs had already found
five defects that the reviews missed: SC-025
to SC-029.

**Environment.**

| Item | Version |
|---|---|
| Machine | Windows 11 x64; AMD Ryzen 9 7900 (Zen 4, AVX2 and AVX-512); NVIDIA GeForce RTX 5070 (compute 12.0), driver 610.88 |
| MSVC | 19.44 (VS 2022 Build Tools 14.44.35207): Release, Debug, RelWithDebInfo + AddressSanitizer |
| CUDA | Toolkit 13.5 (nvcc 13.5.79) |
| GCC | MinGW-w64 14.2 (WinLibs): Release and Debug + UBSan (trap mode); `--coverage` build |
| Clang | Linux Clang 18.1.3 only in CI; locally clang-tidy 19 (frontend only) |
| Python | 3.12.10, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128; gcovr 8.9 in `.venv` |
| Compute Sanitizer | 2026.4.0 (13.5.76) |

## 2. Findings

**Severity.**
- **P0:** memory corruption, undefined behaviour, critical resource
  lifetime, or seriously incorrect results.
- **P1:** significant correctness, concurrency, reliability or validation
  defect.
- **P2:** robustness.
- **P3:** minor.

**Reachability.** "Python" means reachable through the public Python API;
"C++" means the public C++ API only.

**Columns.**
- **Before:** what the reproduction showed on the unfixed code.
- **Test:** the regression test.
- **Status:** "Verified locally" (test passing in all local builds) or
  "Verified on GPU" (on the RTX 5070).

| ID | Sev. | Subsystem / function | Defect | Reach | Before | Test | Status |
|---|---|---|---|---|---|---|---|
| SC-001 | P0 | `audio::yin` (features.cpp) | `fs/fmin` beyond `size_t` converted to `size_t` (UB); GCC/Clang gave 0 and the lag search read past the difference function | Python | GCC: no error, out-of-range reads (`before_gcc_yin.txt`); MSVC happened to throw | `Phase98.YinRejects…`, `test_pitch_yin_rejects…` | Verified locally |
| SC-002 | P0 | `adaptive::levinson_durbin` | `order + 1` wrapped for `order = 2^64-1`: read of `r[0]` from any span, write to `a[0]` of an empty vector | Python | **Python interpreter crashed** (access violation); gtest SEH 0xc0000005 | `Phase98.Levinson…`, `test_levinson…` | Verified locally |
| SC-003 | P1 | `Graph::process` | null dereference on a moved-from graph (the L3 fix missed `process`) | C++ | SEH 0xc0000005 | `Phase98.MovedFromGraphProcessThrows` | Verified locally |
| SC-004 | P2 | `Lms/Nlms/RlsFilter<float>` constructors | parameters validated as double, then narrowed: `mu = inf`, `eps = 0` (0/0), `lambda = 0` (division by zero) | C++ | test failed | `Phase98.AdaptiveFloatParameters…` | Verified locally |
| SC-005 | P1 | `PolyphaseResampler` | `up = SIZE_MAX` wrapped `filter.size() + up - 1`: empty phase and history buffers written by `process`; `max_output` could wrap below the real output length | C++ | hang (Debug), out-of-bounds write path | `Phase98.ResamplerRejects…` | Verified locally |
| SC-006 | P1 | `FftFirFilter`, `PolyphaseResampler`, `Lms/Nlms/RlsFilter::process`, `SpectrogramPlan`/`CepstralPlan::execute` | partially overlapping in/out (and workspace/data) accepted; filtered values re-read as input; results silently wrong | C++ | tests failed | `Phase98.StreamingProcessorsRejectPartialOverlap`, `…FeaturePlansRejectAWorkspace…` | Verified locally |
| SC-007 | P3 | `generate::cycle_phase` | `p - floor(p)` rounds to 1.0 for tiny negative p; sawtooth returned NaN | C++/Python | NaN | `Phase98.GeneratorPhaseStaysBelowOne` | Verified locally |
| SC-008 | P2 | `analysis::is_stable(a)` | `{NaN}` (or `{inf}`) reported stable | C++/Python | `true` | `Phase98.StabilityOfNonFinite…` | Verified locally |
| SC-009 | P1 | `FftCostModel::interpolate` | heap out-of-bounds read with a deserialised one-column table; `log` of unmeasured cells | C++ (`deserialize`) | **ASan heap-buffer-overflow** | `Phase98.CostModelWithOneBatchColumn…` | Verified locally |
| SC-010 | P0 | `FftFirFilter` constructor | `bit_ceil(block + K - 1)` before validation: wrap gave a 2-point plan and a **heap write overflow** in the constructor | C++ | **ASan heap-buffer-overflow (WRITE)** | `Phase98.FftFirFilterRejectsBlockSizes…` | Verified locally |
| SC-011 | P3 | `Stft::analyze` | `frames * bins` formed before checking (wraps only for ≥ 64 GiB inputs) | C++ | theoretical | code review; covered by fuzz_features | Fixed |
| SC-012 | P2 | AVX2 FIR kernels (`fir_kernels_avx2.cpp`) | 8-lane masked tail loads spanned up to 7 elements past `reversed_`/`buffer_`/resampler tables; pointer `h + i + 4` beyond one-past-end (UB). Masked-off lanes do not fault on Intel; AMD documents the behaviour as implementation dependent | C++/Python | not observed: guard-page test passed on Zen 4 before the fix | `GuardPages.FirKernelsStayInsideTheirBuffers` | Fixed: tails copied to zeroed stack arrays, results bit-identical |
| SC-013 | P0 | `cuda::FftPlan::execute(DeviceBuffer…)` | `batch * size` wrapped (single-pass plans skip the workspace check): kernels wrote far past the buffers | C++ | **RTX 5070: "an illegal memory access was encountered"; the CUDA context was unusable afterwards** | `Cuda.ExecuteRejectsBatchesWhoseSizeWraps` | Verified on GPU |
| SC-014 | P0 | `cuda::DeviceBuffer` / `PinnedBuffer` | `size * sizeof(T)` wrapped: an 8-byte allocation reporting 2^61 + 1 elements | C++ | allocation succeeded | `Cuda.BufferByteCountsThatWrapAreRejected` | Verified on GPU |
| SC-015 | P1 | `cuda::FftPlan::execute` (both overloads), binding `CudaFftPlan.execute` | no check that the current device is the plan's device; the host path used the current device's pool and stream with the plan's twiddles | C++/private `_ext` | not testable with one GPU | — (needs two GPUs) | Fixed (check plus `DeviceGuard` in the binding); **not executed** |
| SC-016 | P0 | plan construction / `copy_to_device` without a stream | twiddles uploaded with `cudaMemcpy` from pageable memory, which may return before the DMA completes; the first kernel on a non-blocking stream read incomplete twiddles | C++; PyTorch side streams | **9 of 10 runs gave a wrong FFT** (n = 65536) on the RTX 5070 | `Cuda.FreshPlansAreReadyForNonBlockingStreams` (fixed: 50/50 correct) | Verified on GPU |
| SC-017 | P2 | `cuda::FftPlan::execute(span)` | pool blocks leaked, and a copy could still be pending, when an allocation, pass or copy threw | C++/Python | not provokable without fault injection | — | Fixed by RAII guard; reviewed, **not executed** |
| SC-018 | P2 | moved-from `cuda::FftPlan` | `execute(span)` divided by `size_ = 0`; the other paths dereferenced null | C++ | **SEH 0xc0000094 (integer division by zero)** | `Cuda.MovedFromPlanThrows…` | Verified on GPU |
| SC-019 | P3 | `device_free` / `pinned_free` | a failed free left the CUDA last-error set, reported later as a kernel failure | C++ | review | — | Fixed |
| SC-020 | P1 | `_layout.as_rows` (multichannel streaming filters), `mddsp.torch.fir_filter` with (C, M) taps | complex input silently reduced to its real part | Python | tests failed | `test_multichannel_streaming…`, `test_torch_fir_filter_rejects…` | Verified locally |
| SC-021 | P2 | `_layout` (all array inputs and outputs) | misaligned C-contiguous buffers (`np.frombuffer(…, offset=1)`) passed to C++ as typed pointers (UB) | Python | test failed | `test_misaligned_arrays_are_copied_or_refused` | Verified locally |
| SC-022 | P2 | `freqz`, `roots`, `is_stable`, `firwin` window, `general_cosine`, torch windows and coefficients | complex coefficients silently truncated | Python | tests failed | `test_complex_coefficients_raise…`, `test_torch_complex…` | Verified locally |
| SC-023 | P2 | `Graph.reset`/`set_profiling`/`clear_profile`, `_Adaptive.weights` | not covered by the M15 `Exclusive` guard; raced with `process` running with the GIL released | Python | test failed (never refused) | `test_graph_reset_is_guarded…` | Verified locally |
| SC-024 | P3 | `fir_filter`/`periodogram` axis, `workers=True` | `IndexError` instead of `ValueError`; `True` accepted as 1 | Python | tests failed | `test_axis_out_of_range…`, `test_workers_rejects_bool` | Verified locally |
| SC-025 | P1 | `design::iir_zpk` (fuzzing) | the analog design ran at the real sample rate; the bilinear gain's product over 78 poles overflowed. Chebyshev I/II, elliptic and Butterworth band designs of order ≥ 30 returned **NaN coefficients without an error** (SciPy: finite) | Python | `iir_sos` returned NaN (fuzz input `sc025-…bin`) | `Phase98.HighOrderIirDesigns…`, `test_high_order_chebyshev_bandpass_matches_scipy` | Verified locally |
| SC-026 | P2 | `resample_filter`/`resample_poly` (fuzzing) | a reduced ratio of 2^32 asked for a 687 GB filter: bad_alloc, or a killed process with overcommit | Python | ASan out-of-memory | `Phase98.ResampleRatiosThatNeedHugeFilters…` | Verified locally |
| SC-027 | P2 | `SpectrogramPlan` (fuzzing) | `n_fft = 2^32` (above the FFT limit) allocated and filled a 32 GB window before failing | Python | fuzz input hung for > 120 s | `Phase98.SpectrogramRejectsOversizedFrames…` | Verified locally |
| SC-028 | P2 | `RlsFilter`, `KalmanFilter` | `taps * taps` and `states * states` unchecked: an empty matrix later written past; `predict` assigned `x` before `P` could throw. **The first fix was incomplete:** the check ran in the matrix's initialiser, after `w_`, `line_` (RLS) and `H` (Kalman) had already asked for 32–96 GiB; Windows granted that and the test passed locally, Linux and the CI runners refused it (`std::bad_alloc`, macOS killed the process). The sizes are now checked in the first member's initialiser (§15) | C++/Python | review; CI run 1 | `Phase98.MatrixSizesThatWrapAreRejected` (now also time-bounded) | Fixed |
| SC-030 | P2 | `design::iir_sos` | conjugate poles about 1e-10 from z = 1 passed the 2^-40 pole margin. As second-order sections they cannot be stored: 1 + a1 + a2 = \|1 − p\|² ≈ 1e-20 is below the rounding of a1 and a2, which moves the roots by about √u. The returned sections were unstable or not depending on the libm: 190 Chebyshev II and elliptic low-pass designs with roughly ≥ 250 dB attenuation in a sweep, on MSVC and on GCC. Sections are now checked as stored and the design is rejected otherwise | C++/Python | libFuzzer in CI run 1 | `Phase98.IirSosIsStableAsReturnedOrRejected`; corpus `sc030-cheby2-order2-397db-unstable-section.bin` | Fixed |
| SC-031 | P2 | `audio::mel_filterbank`, `audio::linear_filterbank` | `n + 2` and `n x (n_fft/2 + 1)` were not checked. `n = SIZE_MAX` wrapped `n + 2`. Where the edge and frequency vectors could be allocated (about 80 GiB or more), the product could wrap to a small bank that the loop then wrote past. Both are now checked against `vector::max_size()` before any allocation (`std::length_error`) | C++/Python | review of similar constructors after CI run 1 | `SizeChecksBeforeAllocation.FilterBankDimensions` (allocation-instrumented) | Fixed |
| SC-029 | P3 | `design::fir_window`, `spectral::welch`/`csd` | an all-zero window (or zero sum for spectrum scaling) gave NaN or inf silently | C++/Python | review | `Phase98.ZeroWindowsAreRejected` | Fixed |

### Classified as not a defect, or a documented contract

- **`irfft(n=True)` / `n=8.0`:** pybind11 already raises `TypeError` (the
  regression test passed on the baseline). A `c.integer` check was added for
  a clearer message.
- **Python-level "uncontrolled sizes":** a valid but huge request, such as a
  2^31-point FFT, allocates what it asks for. Only invalid sizes must fail
  early, and they now do (SC-026, SC-027).
- **`cuda::FftPlan::execute_device`:** caller-supplied raw device pointers
  are checked for device and overlap, but not for extent; the CUDA runtime
  offers no allocation-size query. The contract states that the caller
  provides `batch * size()` values. The PyTorch wrapper computes `batch`
  from the tensor shape. This is the P2 limitation L-1 in §9, and its
  the extent check remains an open limitation.
- **`batch.cpp` outputs without `.noconvert()`:** reachable only through the
  private `_ext` module; the public layer enforces exact output dtypes
  (P3, L-2).
- **Fuzz harness defects.** Five fuzz stops came from the harness, not the
  library: huge valid sizes, oracle overflow, and the NaN bit-pattern
  oracle. Each is documented in §5.

## 3. Audit coverage matrix

| Subsystem (files) | Reviewed | Safety properties checked | Defects | Reproduction | Regression tests | Evidence | Remaining limitations |
|---|---|---|---|---|---|---|---|
| FFT plans, radix-2/mixed/Bluestein, threaded split (`fft.cpp`, `parallel_split.hpp`, `transform_common.hpp`) | all `execute*`, constructors, permutation, split | bounds, workspace sizes, overlap, overflow, thread split | none new (split extracted in 9.7) | guard pages, fuzz_fft | `GuardPages.FftExecute`, fuzz_fft | ASan/UBSan clean | — |
| SIMD kernels AVX2/AVX-512/NEON (`kernels_*.cpp`, `fir_kernels_*.cpp`) | every load/store, tails | unaligned loads, tails, masked loads | SC-012 | guard pages (Zen 4) | `GuardPages.FirKernels…`, `Simd.*` | bit-identical to scalar | NEON verified in CI only (no local ARM) |
| Real FFT, DCT, DFT, STFT (`real_fft.cpp`, `dct.cpp`, `dft.cpp`, `stft.cpp`) | all public members | workspace and in-place layout, overlap, size products | SC-011 | review | `GuardPages.RealFft`, fuzz_fft, fuzz_features | — | — |
| FIR/SOS/IIR filters, FilterBank, FFT-FIR (`filter.cpp`, `fft_filter.cpp`, `filter_bank.hpp`) | constructors, `process`, `reset` | overlap, state, chunking, validation | SC-006, SC-010 | ASan, tests | `Phase98.*`, `GuardPages.FirFilterProcess`, fuzz_filters (block invariance) | ASan clean | — |
| Filter design and analysis (`design.cpp`, `elliptic.hpp`, `analysis.cpp`) | prototypes, transforms, bilinear, sos pairing, stability | overflow, non-finite results | SC-008, SC-025, SC-029 | fuzzing, SciPy | `Phase98.HighOrderIirDesigns…`, Python vs SciPy | finite and stable for all families, orders 1–64 | — |
| Convolution, windows, generators (`convolution.cpp`, `windows.cpp`, `generate.cpp`) | all | output lengths, overlap, phase range | SC-007 | test | `Phase98.GeneratorPhase…`, `GuardPages.Convolution…` | — | — |
| Resampling (`resample.cpp`) | one-shot, streaming | ratio bounds, size products, overlap, split invariance | SC-005, SC-006, SC-026 | tests, fuzzing | `Phase98.*`, fuzz_resample (split invariance) | — | — |
| Spectral (`psd.cpp`) | welch, csd, coherence, periodogram | scaling, segment counts | SC-029 | review | `Phase98.ZeroWindows…`, fuzz_features | — | — |
| Audio features (`features.cpp`) | spectrogram, cepstral, YIN, VAD, spectral features | lag conversion, workspace overlap, size validation | SC-001, SC-006, SC-027 | GCC run, fuzzing | `Phase98.*`, fuzz_features | — | coverage 53 % from C++ tests (most paths are tested from Python, §8) |
| Adaptive filters, Kalman, Levinson (`adaptive.cpp`) | all constructors and `process` | narrowing, overlap, size products, exception safety | SC-002, SC-004, SC-006, SC-028 | crash, tests | `Phase98.*` | — | — |
| Graph (`graph.cpp`) | build, compile, process, moved-from | liveness, buffer reuse, ids | SC-003 | SEH | `Phase98.MovedFromGraph…`, fuzz_graph (vs direct evaluation) | — | — |
| ThreadPool, RowView (`thread_pool.cpp`, `rows.hpp`) | lifecycle, `parallel_for`, extent checks | races, exceptions, partial construction | none (9.7 CI-015/019 earlier) | stress tests | `ConcurrencyStress.*`, `ThreadPoolResources.*`, fuzz_rows | TSan in CI (9.7: 256 tests clean) | stress tests not yet run under TSan |
| Streaming ring buffer (`ring_buffer.hpp`) | acquire/release pairing | ordering | none | review | existing tests | 100 % line coverage | — |
| FFT cost model (`fft_cost_model.cpp`) | interpolate, deserialize | bounds | SC-009 | ASan | `Phase98.CostModel…` | ASan clean | calibration paths mostly untested in C++ (23 %) |
| CUDA backend (`cuda.cpp`, `cuda_kernels.cu`, `cuda.hpp`) | buffers, streams, plans, kernels, pools | byte counts, batch overflow, device, ordering, moved-from, error paths | SC-013 to SC-019 | RTX 5070 runs | `Cuda.*` (4 new) | 9/10 → 50/50 (SC-016) | Compute Sanitizer not executed; multi-GPU not testable; no Linux GPU |
| Bindings (`module.cpp`, `batch.cpp`) | buffers, GIL release, overlap, DeviceGuard | ownership, dtype, alignment, overflow | SC-015 (binding) | review | Python tests | — | L-2 (`noconvert` on private outputs) |
| Python package (`_layout.py`, `filter.py`, `graph.py`, `adaptive.py`, windows, transforms) | every public entry | complex, alignment, locks, axis, bool | SC-020 to SC-024 | pytest | `test_phase98_safety.py` (21 tests) | — | P3 items L-3 |
| PyTorch integration (`mddsp/torch/*`) | ops, fakes, VJPs, DLPack | complex, windows, device | SC-020, SC-022 | pytest | as above | VJPs re-derived by review | P3 fake-kernel dim wrap, ISTFT zero-frame backward (L-3) |
| Test infrastructure (`tests/alloc`, new `tests/fuzz`, guard pages) | — | — | five fuzz-harness defects (§5) | — | — | — | — |

## 4. Memory safety and SIMD

**Guard pages** (`tests/unit/guard_pages.hpp`). Buffers are placed directly
against a `PAGE_NOACCESS` (Windows) or `PROT_NONE` (POSIX) page, at the end,
or at the start with 0–2 element misalignment. `test_guard_pages.cpp`
covers, for every SIMD level the processor supports (scalar, AVX2 and
AVX-512 here; NEON in the Linux and macOS arm64 CI jobs):

- **FIR kernels, called directly:**
  - 1–33 taps, so tails 1–7 for 8-float vectors and for 2×4-double vectors;
  - 1–9 outputs per call;
  - the dot kernels.
- **`FirFilter`:** blocks around the 256-sample chunk, in place.
- **FFT plans:** radix-2, mixed radix and Bluestein, sizes 1–4096; both
  traversals; out of place and in place.
- **Real FFT / inverse:** sizes 1–66.
- **Convolution:** direct and FFT.
- **Also:** DCT, SOS and the polyphase resampler.

Results are compared bit for bit with the scalar path. All 10 tests passed
before and after the SC-012 change. So on this Zen 4 processor, masked-off
lanes that touch a no-access page do not fault. AMD does not guarantee this,
hence the fix.

**Alignment.** No kernel uses aligned loads on caller memory; the review
found `loadu`, `storeu` and `vld1q` throughout. Misaligned Python buffers
are now copied (inputs) or refused (outputs) before reaching typed C++
pointers (SC-021).

**Overlap rules, made consistent.**
- An output may be identical to an input (in place) where the algorithm
  reads each value before writing it.
- Any other overlap is rejected.
- Applied in `FftFirFilter`, `PolyphaseResampler` (in place only when
  `up <= down`), the adaptive filters, and feature workspaces (SC-006).

**Sanitizers.**

| Configuration | Run | Result |
|---|---|---|
| MSVC 19.44 ASan (RelWithDebInfo), `ASAN_OPTIONS=alloc_dealloc_mismatch=1` | full ctest (310 tests including 6 fuzz targets × 2000 inputs) | clean (§7) |
| MinGW GCC 14.2 UBSan (trap) | full ctest | clean (§7) |
| Linux GCC ASan+UBSan, Clang TSan | CI | pending (this branch) |
| NVIDIA Compute Sanitizer | — | not executed (§6.3) |

## 5. Fuzz testing

**Targets** (`tests/fuzz`). There was no fuzz infrastructure before this
phase. Six targets, each with an oracle, not only "no crash":

| Target | Inputs decoded from bytes | Oracle |
|---|---|---|
| `fft` | complex/real/DCT sizes (small, SIMD-width-adjacent, powers of two, extremes up to 2^62), SIMD level, traversal, direction, normalisation, NaN/inf/subnormal data | every level and traversal bit-identical to scalar (NaN payloads excepted); round trip within 8 (log2 n + 2) eps sqrt(n) max\|x\|; in place equals out of place; too-small workspace rejected |
| `filters` | IIR family, order −3..70, response, sample rate and edges (including NaN/inf), ripple; FIR/SOS/IIR/FFT-FIR with random block splits | design: finite and stable or a documented error; streaming: output independent of the block split; `reset()` restores the initial state; FFT-FIR within an error bound of the direct form |
| `resample` | up/down 1..40 and extremes, length, split | one-shot length ≤ n·up/down + 1; streaming output independent of the split and never above `max_output()` |
| `rows` | rows, length, stride (including extremes and overlapping strides), in place | checked `RowView` construction; each `FilterBank` row equals the single filter |
| `graph` | operation sequences (gain, offset, abs, sum, product, mix, clip, FIR), invalid node ids, fusion on/off, missing output | invalid ids rejected and valid ones accepted; output bit-identical to direct evaluation |
| `features` | spectrogram n_fft/hop/center, cepstral sizes and top_db, STFT, Welch, YIN parameters (including NaN/inf/tiny fmin) | documented errors only; too-small workspaces rejected |

**Engines.**
- **libFuzzer** (`-DMDDSP_FUZZ_ENGINE=libfuzzer`, Clang). In CI: ASan +
  UBSan, `-seed=1 -max_total_time=60` per target.
- **Deterministic driver** (`fuzz_driver.cpp`), for any compiler. It uses a
  xoshiro256** generator with a fixed seed and replays the corpus. It is
  registered in CTest as `fuzz.<target>`, with 2000 inputs at seed 1, so
  every local build, including MSVC ASan and GCC UBSan, runs it.
- Sizes are bounded (`kMaxLength` = 4096; valid sizes above it are skipped,
  invalid ones still tested), so no input asks for an uncontrolled
  allocation.

**Regression corpus** (`tests/fuzz/corpus/<target>/`):
- `filters/sc025-cheby1-bandpass-order39-nan.bin`;
- `features/sc027-spectrogram-n_fft-2pow32.bin`;
- `fft/nan-operands-bluestein-133.bin`.

**Runs** (MSVC ASan, seed 1, 2000 inputs per target, plus the corpus):

| Target | Inputs | Time | Result |
|---|---|---|---|
| fft | 2001 | 1.7 s | clean |
| filters | 2001 | 0.1 s | clean after SC-025 |
| resample | 2000 | — | clean after SC-026 and the oracle fix |
| rows | 2000 | 88 s | clean |
| graph | 2000 | 0.5 s | clean |
| features | 2001 | 6.9 s | clean after SC-027 |

**Longer campaign** (MSVC ASan, seed 2, 20 000 inputs per target up to
1024 bytes; `data/phase98/fuzz/long_seed2/`):

| Target | Inputs | Time | Result |
|---|---|---|---|
| fft | 20 001 | 21.3 s | clean |
| filters | 20 001 | 1.9 s | clean |
| resample | 20 000 | 5.5 s | clean |
| rows | 20 000 | 370.7 s | clean |
| graph | 20 000 | 5.1 s | clean |
| features | 20 001 | 35.9 s | clean |

In total 120 006 inputs, no finding. The same targets ran clean under
MinGW GCC UBSan (2000 inputs each, seed 1).

**Findings and their handling.**

| Stop | Cause | Classification | Action |
|---|---|---|---|
| `iir_sos returned a non-finite coefficient` | SC-025 | library defect (P1) | fixed; corpus file |
| features target hung (> 120 s) | SC-027 | library defect (P2) | fixed; corpus file |
| resample ASan out-of-memory (687 GB) | SC-026 | library defect (P2) | fixed |
| FFT "not bit-identical" with NaN/inf data | NaN payload and sign differ between vector and scalar operand order | oracle too strict (IEEE 754 does not specify NaN propagation bits) | oracle compares values, any NaN equals any NaN; corpus file |
| FFT target hung | harness built a valid 2^31-point plan | harness | valid sizes above 4096 skipped |
| resample/rows ASan out-of-memory | harness allocated per-row expectations for 2^61 rows, or asked for huge valid ratios | harness | bounded |
| `resample_poly length above bound` | oracle computed n·up unreduced and overflowed (up = down = 2^63−1) | harness | reduced ratio |
| GCC UBSan trap in `fuzz.filters` | the harness called `memcmp` on the null `data()` of empty vectors | harness (test infrastructure) | guarded; found with gdb |
| CI run 1, libFuzzer: `iir_sos returned an unstable filter` | SC-030 | library defect (P2) | fixed; corpus file (the 41-byte input from the CI log) |
| CI run 1: `fuzz.rows` `std::bad_alloc` (Linux), 0xc0000409 (Windows runners), ASan out-of-memory of 32 GiB (libFuzzer) | with `rows = 0`, nothing bounded `len` (up to 2^62). The harness still built the prototype expectation row, 16–32 GiB for `len = 2^31` or `2^32`. This machine granted it; that is why the local `fuzz.rows` runs took 88–370 s | harness (test infrastructure) | the row is built only when `rows > 0`. The deterministic driver now enforces libFuzzer's 2 GiB allocation limit (`-malloc_limit_mb`), so such inputs fail locally too: the old harness stops at once with "allocation of 34359738368 bytes exceeds the 2048 MiB limit" |

**After CI run 1** (data/phase98/fuzz/after_ci1/), with the allocation
limit active:

| Engine | Seeds | Inputs per target | Total | Result |
|---|---|---|---|---|
| MSVC ASan | 2 and 3, up to 1024 bytes | 50 000 per seed | 600 008 | clean |
| GCC UBSan | 2, up to 1024 bytes | 20 000 | 120 003 | clean |

`fuzz.rows` now takes 1.4–3.9 s, against 88–370 s before.

**libFuzzer in CI run 1** (Clang 18, ASan + UBSan, 60 s per target, seed 1):

| Target | Result |
|---|---|
| fft | 327 029 executions, clean |
| resample | 938 339 executions, clean |
| graph | 327 996 executions, clean |
| features | 205 561 executions, clean |
| filters | SC-030, after 794 944 executions |
| rows | harness out-of-memory after 463 executions |

**Not measured.** libFuzzer coverage and edge counts are available only from
the CI job (no local Clang). The driver runs report execution counts only,
and are not a claim of coverage-guided fuzzing.

## 6. CUDA safety and resource management

**Hardware and software:**
- NVIDIA GeForce RTX 5070, compute capability 12.0;
- driver 610.88 (WDDM);
- CUDA Toolkit 13.5;
- MSVC 19.44 host compiler;
- Windows 11.

### 6.1 Fixed and verified on the GPU

| Issue | Evidence |
|---|---|
| SC-013 | before: illegal memory access, context lost; after: `std::invalid_argument` and a following correct transform |
| SC-014 | before: 8-byte allocation for 2^61 + 1 elements; after: `std::length_error` |
| SC-016 | before: 9 of 10 runs wrong at n = 65536; after: 50 of 50 bit-identical to the CPU |
| SC-018 | before: SEH integer division by zero; after: `std::logic_error` |

All `Cuda.*` and `CudaFft.*` tests pass (13 on the GPU build).

### 6.2 Fixed by construction, not executable here

- **SC-015 (plan device vs current device):** one GPU.
- **SC-017 (RAII on the host path's pool blocks):** needs fault injection
  in the CUDA runtime.
- **SC-019 (stale error after a failed free).**

### 6.3 Compute Sanitizer: not executed

**Commands.** `compute-sanitizer --tool {memcheck,racecheck,initcheck,synccheck}`
on `mddsp_unit_tests --gtest_filter=CudaFft/0.BitIdenticalToCpuForEveryPowerOfTwo`.

**Result.** All four tools stop with:
- "Failed to initialize WDDM debugger interface. Please run
  EnableDebuggerInterface.bat as an administrator";
- "Device not supported".

No kernel was checked.

**Decision.** Running the script changes a machine-wide (HKLM) setting. The
required setting was not enabled during this audit. **No Compute Sanitizer result
exists**, and nothing in this report is based on one.

**Also not validated:**
- Linux CUDA;
- Jetson;
- multiple GPUs.

Windows GPU results do not stand in for them.

## 7. Regression results

**Setup.**
- Final sources of this branch after the CI run 1 fixes, 2026-12-17
  18:40–18:43 (incremental builds). The first full run, before CI, gave the
  same results with one test fewer.
- Logs: `data/phase98/local/` (`regression_summary.txt`, per-build build
  and ctest logs, `pytest_msvc_release.txt`).
- Each ctest run includes the six fuzz targets (2000 inputs each) and the
  new tests: 310 tests in non-Debug builds, 312 in Debug, up from 269 and
  271 in the CI validation.

| Build | Compiler, options | CUDA | Warnings | ctest |
|---|---|---|---|---|
| msvc-release | MSVC 19.44 Release `/W4 /WX` | ON | 0 | 310/310 |
| audit-msvc | MSVC 19.44 Release `/W4 /WX` | ON | 0 | 310/310 |
| msvc-debug | MSVC 19.44 Debug | ON | 0 | 312/312 |
| msvc-asan | MSVC 19.44 RelWithDebInfo + ASan, `ASAN_OPTIONS=alloc_dealloc_mismatch=1` | ON | 0 | 310/310 |
| cpu-msvc-release / cpu-msvc-debug | as the CI MSVC jobs | OFF | 0 | 310/310, 312/312 |
| gcc14-release | MinGW-w64 GCC 14.2 Release `-Werror` | OFF | 0 | 310/310 |
| gcc-ubsan | MinGW-w64 GCC 14.2 Debug + UBSan (trap) | OFF | 0 | 310/310 (see below) |
| pytest | Python 3.12.10, torch 2.11.0+cu128, on msvc-release | ON | — | 1190 passed, 2 skipped (a no-CUDA path; a second GPU) |

**The first gcc-ubsan run trapped in `fuzz.filters`.**
- Cause: the harness called `memcmp` on the null `data()` of two empty
  vectors, which is undefined even for size 0. Found with gdb: the backtrace
  is at `fuzz_filters.cpp:60`, with `n = 0`.
- Classification: a test infrastructure defect, not a library one.
- After guarding it, gcc-ubsan passes every test, and every fuzz target is
  clean under UBSan (2000 inputs each, seed 1).

**Skips.**
- The CUDA builds skip 3 tests: the AArch64 test and two CPU-only tests.
- The CPU-only and GCC builds skip 15:
  - 10 CUDA tests and the AArch64 test;
  - the 4 new CUDA regression tests (no backend).
- None is counted as passed.

## 8. Coverage

**Measurement.**
- MinGW-w64 GCC 14.2, Debug with `--coverage -fprofile-update=atomic`,
  CUDA off.
- Run: the full ctest suite (309 tests, including the fuzz drivers).
- Report: gcovr 8.9 with `--exclude-unreachable-branches
  --exclude-throw-branches`, over `src/` and `include/`, without CUDA.
- Summary: `data/phase98/coverage/summary.txt` and `summary.json`. The HTML
  report is regenerated with the same gcovr command plus `--html-details`.

| Scope | Line | Branch | Function |
|---|---|---|---|
| All CPU production code | **81.3 %** (6472/7956) | **66.7 %** (5009/7511) | 85.8 % |

**Critical CPU modules (memory, arithmetic, concurrency, ownership):**

| Module | Line | Branch |
|---|---|---|
| SIMD kernels (`kernels_avx2`, `kernels_avx512`, `fir_kernels_avx2`, `fir_kernels.hpp`) | 100 % | 93–100 % |
| `transform_common.hpp` (overlap, size and root helpers) | 96.6 % | 93.4 % |
| `thread_pool.cpp` / `.hpp` | 96.2 % / 92.0 % | 85.5 % / 100 % |
| `rows.hpp` | 93.5 % | 64.1 % |
| `real_fft.cpp`, `stft.cpp`, `dct.cpp`, `dft.cpp`, `convolution.cpp`, `psd.cpp` | 91–100 % | 70–100 % |
| `design.cpp`, `elliptic.hpp`, `windows.cpp` | 94.7 %, 97.1 %, 97.0 % | 88.5 %, 95.5 %, 92.5 % |
| `fft.cpp` | 84.1 % | 69.8 % |
| `graph.cpp` | 85.6 % | 80.3 % |
| `filter.cpp`, `fft_filter.cpp` | 78.8 %, 73.3 % | 59.3 %, 63.9 % |
| `adaptive.cpp`, `resample.cpp` | 76.8 %, 78.9 % | 54.9 %, 69.1 % |

**Below target:**

| Module | Line |
|---|---|
| `features.cpp` | 53.5 % |
| `generate.cpp` | 57.4 % |
| `fft_cost_model.cpp` | 23.0 % |
| `aligned_allocator.hpp` | 79.5 % |

**Reading these numbers.**
- **Python tests not counted.** The C++ test suite does not call many paths
  that the Python suite (1190 tests) exercises: mel and cepstral features,
  VAD, noise generators, the `float` instantiations of filters and adaptive
  filters, cost-model calibration. The Python extension is built with MSVC,
  so gcov cannot see those runs. The coverage of the code as a whole is
  higher than shown; this measurement cannot quantify by how much.
- **gcov artefact.** gcov lists some lines as missing although they run in
  every FFT test, for example the `FftPlan` constructor at `fft.cpp:178`.
  The cause is a constructor emitted twice under the Itanium ABI, once as
  the complete-object and once as the base-object constructor; one of the
  two is never called. The real `fft.cpp` coverage is therefore higher than
  84 %.
- **Target.** The 90 % target is met for the kernels, `transform_common`,
  the thread pool, `rows`, real FFT, STFT, DCT, DFT, convolution, PSD and
  design.
- **Not met:** `fft.cpp`, `filter.cpp`, `fft_filter.cpp`, `adaptive.cpp`,
  `resample.cpp`, `graph.cpp` (75–86 %) and the four modules above.
- **Uncovered critical paths** in those files are mostly:
  - validation branches of the `float` instantiations;
  - error branches tested only from Python;
  - the cost-model calibration (timing-dependent and not used for
    correctness).
- **Remaining risk:** L-5.
- **GPU coverage:** not measured. No device-code coverage tool is
  available on this setup; the CUDA paths are covered by the 13 GPU
  tests (§6).

## 9. Remaining limitations and risks

| ID | Item | Severity | Proposed handling |
|---|---|---|---|
| L-1 | `cuda::FftPlan::execute_device` cannot verify that raw device pointers hold `batch * size()` values (no allocation-size query in the CUDA runtime; the driver API's `cuMemGetAddressRange` would need linking `cuda.lib`) | P2 | Open: documented caller contract; a driver-API range check remains a possible improvement |
| L-2 | `batch.cpp` output parameters lack `.noconvert()` (private `_ext` only) | P3 | later cleanup |
| L-3 | Python P3: fake kernels wrap out-of-range `dim`; ISTFT backward with zero frames raises `RuntimeError`; `peak_scale` on empty N-D input returns shape (1, 1); `Graph.process` flattens N-D input of the block size; `torch/interoperability.py` overstates the lifetime guarantee of a CPU view under concurrent `resize_` | P3 | later cleanup |
| L-4 | Compute Sanitizer not executed; no Linux CUDA, Jetson or multi-GPU validation | risk | needs the setting or a Linux GPU runner |
| L-5 | `features.cpp`, `generate.cpp` and `fft_cost_model.cpp` have low C++ line coverage (§8); their paths are exercised by the Python tests, which coverage does not measure | risk | Python-driven coverage of the extension (needs a GCC/Clang Python build) in a future update |
| L-6 | No local Clang or Linux: the libFuzzer job, the Linux sanitizer jobs and the stress tests under TSan run only in CI | resolved by CI | All passed in CI run 3 (§18) |

## 10. CI changes

- **New job `fuzz`:**
  - ubuntu-24.04, Clang 18, ASan + UBSan, libFuzzer;
  - 60 s per target at seed 1;
  - crash inputs uploaded as an artifact.
- **Matrix size:** 19 → **20 required jobs**.
- **Existing jobs:** unchanged.
  - The fuzz targets and the new tests also run inside every existing C++
    job through CTest.
  - The concurrency stress tests therefore run under ThreadSanitizer in the
    `clang-tsan` job.

## 11. Thread-safety contracts

| Object | Concurrent use |
|---|---|
| `FftPlan`, `RealFftPlan`, `DctPlan`, `Stft`, `SpectrogramPlan`, `CepstralPlan`, `cuda::FftPlan` (const members) | safe from many threads, each with its own output and workspace |
| `ThreadPool` | `parallel_for` may be called from several threads (calls are serialised) and from inside a job (runs serially); construction and destruction while other pools run are safe |
| `FirFilter`, `SosFilter`, `IirFilter`, `FftFirFilter`, `FilterBank`, `PolyphaseResampler`, adaptive filters, `KalmanFilter`, `Graph` | stateful: one instance per thread, or external synchronisation. The Python wrappers raise `RuntimeError` on concurrent use (M15, extended by SC-023) |
| Python functions | release the GIL around native work; plan caches are mutex-protected; results are identical to serial execution (`test_concurrent_python_calls_match_serial_results`) |

## 12. Regression test inventory

| File | Tests | Purpose |
|---|---|---|
| `tests/unit/test_phase98.cpp` | 18 | one per CPU defect (SC-001 to SC-011, SC-025 to SC-030); SC-030 has two (a sweep and the exact CI design) |
| `tests/alloc/test_allocations.cpp` | 4 new | `SizeChecksBeforeAllocation.*`. Requests above 64 MiB are refused by the allocation counter, so each size check is shown to run before any large allocation (SC-002, SC-005, SC-010, SC-026 to SC-028, SC-031), and a regression fails safely instead of allocating |
| `tests/unit/test_guard_pages.cpp` (+ `guard_pages.hpp`) | 10 | SIMD and buffer boundaries with no-access pages |
| `tests/unit/test_phase98_concurrency.cpp` | 4 | mixed workloads, contention with exceptions, pool lifecycles, per-thread processors |
| `tests/unit/test_cuda.cpp` | 4 new | SC-013, SC-014, SC-016, SC-018 on the GPU |
| `tests/python/test_phase98_safety.py` | 21 | Python boundary (SC-001, SC-002, SC-020 to SC-025, concurrency) |
| `tests/fuzz/*` | 6 targets, 3 driver checks | structured fuzzing, deterministic in CTest, libFuzzer in CI. `fuzz.driver_reports_*` check that a hang, an uncaught exception and an oversized allocation are reported and end the process |

No existing test was removed and no tolerance was widened.

## 13. Acceptance status

| Criterion | Status |
|---|---|
| No unresolved confirmed P0 or P1 defects | met |
| No unresolved sanitizer findings in executed configurations | met: MSVC ASan and GCC UBSan locally; Linux GCC ASan, MinGW UBSan, Clang TSan (0 warnings) and libFuzzer with ASan + UBSan in CI run 3. Compute Sanitizer not executed (L-4) |
| SIMD boundary safety verified | met (guard pages, all local levels; NEON in CI) |
| Integer overflow protection verified | met for every finding (tests at the numeric limits, without huge allocations) |
| Resource ownership and cleanup verified | CPU: met. CUDA: met on the RTX 5070 for testable paths; Compute Sanitizer not executed |
| Concurrency contracts verified | met: stress tests locally and under ThreadSanitizer in CI run 3 (0 warnings) |
| Systematic fuzz testing | met: 6 targets with oracles. 720 011 local inputs, and libFuzzer in CI run 3: 3 136 635 executions in 6 × 60 s, clean. Both CI run 1 crash inputs are in the corpus |
| Numerical correctness regression tests | met (SC-025 high-order designs vs SciPy; block-split, round-trip and level-identity oracles) |
| Actual CPU and available GPU validation | met (Windows CPU and RTX 5070); Linux GPU and Jetson not available |
| No regression of the CI validation CI baseline | met in CI run 3: 20/20, the 19 baseline jobs plus `fuzz` (§18). Runs 1 and 2 failed (§15, §17) |
| Remaining limitations documented | met (§9) |
| L-1 disposition | Open; no extent check implemented |

## 14. Evidence

All under `docs/audit/data/phase98/`; user paths are replaced by `<repo>`,
`<scratch>` and `<home>`.

- **`before_fix/`:** every new test run against the unfixed code.
  - `summary_msvc_asan.txt` and one log per test (MSVC ASan);
  - `before_gcc_yin.txt` (GCC);
  - `py_before_full.txt` (the interpreter crash in SC-002);
  - `py_before_rest.txt`.
- **`cuda/`:**
  - the baseline build's runs of the new CUDA tests on the RTX 5070
    (`base_cuda_run.txt`: illegal memory access; one file per test);
  - `sc016_repeat.txt` (9/10 wrong before the fix, 50/50 right after);
  - Compute Sanitizer outputs `cs_*.txt` (WDDM debugger interface
    unavailable).
- **`fuzz/`:**
  - MSVC ASan (`out_*.txt`) and GCC UBSan (`ubsan_*.txt`) driver runs;
  - the hang locations for the 2^31 harness case and SC-027.
- **`local/`:** final regression build, ctest and pytest logs and
  `summary.txt` (after the CI run 1 fixes).
- **`ci/run_50086836825/`:** job list and the logs of the 11 failed jobs
  of CI run 1 (read with `gh`, read-only).
- **`before_fix/sc030/`:** `Phase98.IirSosIsStableAsReturnedOrRejected`
  before the fix (190 unstable designs on MSVC and on GCC) and after it.
- **`fuzz/after_ci1/`:**
  - the fuzz runs after the fixes;
  - the old rows harness stopped by the new allocation limit.
- **`sc030/`:** `analysis.py` and its output `analysis.txt`. It compares
  SciPy, mdDSP and a 60-digit mpmath reference.
- **`ci1_resolution/`:**
  - the CI crash artifacts (SHA-1 verified);
  - the before and after runs for Issues 1 and 2;
  - the replays of both crash inputs on every local build;
  - the Debug CRT report-mode check.
- **`coverage/`:** gcovr summary (text and JSON).
- **Reproducers:** `tests/fuzz/corpus/` holds the fuzz inputs.

## 15. Remote CI run 1: root causes and fixes

**Run.** 50086836825, pull request #1, head `ebe06f0` (read-only with
`gh`).
- 8 jobs passed: both Packaging jobs and all six Python jobs.
- 11 failed.
- MSVC Debug was cancelled after 1 h 28 min.

All failed job logs and the `fuzz-crashes` artifact were retrieved. Both
artifact files match the SHA-1 in their names.

| # | Symptom (jobs) | Root cause | Class | Fix |
|---|---|---|---|---|
| 1 | `Phase98.MatrixSizesThatWrapAreRejected`: `std::bad_alloc` instead of `std::length_error` (all 10 C++ jobs; macOS killed the process) | The size check ran in the matrix member's initialiser. Members are initialised in declaration order, so `RlsFilter` first allocated `w_` (32 GiB at 2^32 taps) and `line_` (64 GiB), and `KalmanFilter(1, 2^32)` allocated `H` (32 GiB). This machine committed that memory, so the test passed here | library (SC-028 incomplete) | `rls_taps<T>` and `kalman_states_squared` check every product in the first member's initialiser, against `vector<T>::max_size()` rather than only for wrap-around. The non-wrapping case 2^31 (2^62 doubles) is therefore also rejected before any allocation |
| 2 | `fuzz.rows`: `std::bad_alloc` (Linux), 0xc0000409 (Windows Release), ASan out-of-memory of 0x800000000 bytes (libFuzzer) | Artifact `rows-crash-0c2c...` decodes to rows 0, len 2^32. The harness built the prototype expectation row, `vector<double>(len)` (32 GiB), even for zero rows. It did not catch `bad_alloc`, so the exception ended the process | fuzz harness | row built only for `rows > 0`. Extreme dimensions are still generated and still reach `RowView` and `FilterBank` |
| 3 | MSVC Debug: no output after `Start 309: fuzz.rows` for 84 min (15:23:21 to 16:47:44 UTC) | Same uncaught `bad_alloc` (the runner refused 32 GiB in 0.02 s in the same job), then `std::terminate`, then `abort()`. The Debug CRT reports `abort()` through `_CrtDbgReport(_CRT_ERROR)`, whose default mode is a message box (`_CRT_ERROR` = 4 = window, checked here). Release builds end at once with 0xc0000409. The driver had none of the protections gtest applies to its own executables, and ctest had no timeout | fuzz driver; CI | the driver sends CRT reports to stderr, turns off the system error dialogs, reports uncaught exceptions, and ends a report with `_Exit` (status 77, or 70 for a timeout) instead of `abort()` |
| 4 | libFuzzer `filters`: `iir_sos returned an unstable filter` | see SC-030 below | library (SC-030) | sections checked as stored; designs that are not representable are rejected |
| 5 | Sphinx `-W`: this report not in any toctree | new document not added to `docs/index.md` | documentation (new in 9.8) | added beside the other audit reports. Local `sphinx -W` is clean |
| 6 | Doxygen: `sh: 1: dot: not found` (13 times) | Graphviz not installed. The same 13 messages appear in the 19/19 baseline run 50072599843; Doxygen's 240 warning lines are also unchanged (the API documentation backlog debt) | CI dependency (since 9.7) | `graphviz` installed, `dot -V` printed, and the step fails if Doxygen cannot run `dot` |
| 7 | one job held for 88 min | no `timeout-minutes`, no CTest timeout | CI | 30 min per job (the slowest baseline job takes 4.8 min); 300 s per CTest test (slowest: 4 s in CI, 18 s here); libFuzzer `-timeout=25 -malloc_limit_mb=2048` and a 300 s bound per target; driver `--timeout 60` per input. A timeout is a failure |

**Found while resolving the run:**
- **SC-031.** The same pattern as row 1, in the mel and linear filter
  banks (§2).
- **Unspecified evaluation order in three harnesses.**
  - The affected reads were `range - flag` (filters), `len + range - (flag ? range : 0)` (rows) and three `yin` arguments (features).
  - MSVC evaluated them in a different order from Clang and GCC, so the
    same bytes decoded to different cases. The SC-030 input gives order 2
    on Clang and GCC and order 0 on MSVC. That is why it was not reproduced
    by the MSVC replay at first.
  - Each read is now its own statement, and `fuzz_common.hpp` states the
    rule.
  - The MSVC-found SC-025 input had its two order bytes swapped so that it
    still decodes to the documented case (corpus README).

**SC-030 analysis** (`data/phase98/sc030/analysis.txt`):

| Item | Value |
|---|---|
| Decoded specification | Chebyshev II low-pass, order 2, fs 21846.340442 Hz, stopband edge 8468.20956 Hz (0.775 × Nyquist), rs 397.642 dB (rp 1.373 dB decoded, not used by this family) |
| Validity | accepted by the API (order 1–64, edge in (0, fs/2), rs > 0). rs exceeds the dynamic range of double precision (20·log10(2^-53) = −319 dB) |
| Reference poles (mpmath, 60 digits) | 0.999999999378304 ± 6.217e-10 j; \|p\| = 1 − 6.22e-10; \|1 − p\| = 8.8e-10 |
| Reference a1, a2 | −1.99999999875660802…, 0.99999999875660802…; 1 + a1 + a2 = \|1 − p\|² = 7.7e-19 |
| mdDSP `iir_zpk` poles | relative error 4.0e-17 against the reference: prototype, prewarp and bilinear transform are accurate |
| Stored section (mdDSP before the fix, MSVC and GCC bit-identical; SciPy 1.18.1 identical) | a1 = −1.999999998756608, a2 = 0.9999999987566079; 1 + a1 + a2 = **0 exactly**; roots 1, 1; not stable |
| Conditioning | a coefficient error of u moves the roots by about 8.9e-8, 144 times their distance to the unit circle |

- **Classification.** The input is valid and the design algorithm is
  accurate. The pole pair cannot be represented as a double-precision
  second-order section: 1 + a1 + a2 is 140 times smaller than u, so every
  IEEE platform rounds the stored section to a double pole at z = 1.
- **The oracle is correct.** The documented contract is a stable filter or
  an error.
- **The defect.** `iir_sos` returned the unstable section instead of an
  error. SciPy returns the same unstable section without an error.

**Failure policy.**
- `iir_sos` checks each section as stored, with the test of
  `analysis::is_stable`. If a section is not stable, the design is rejected
  with `std::invalid_argument` (`ValueError` in Python), and the message
  names the cause and the remedies.
- No pole is moved and no response is altered.
- `iir_zpk` still returns the accurate poles, since they pass its 2^-40
  margin.
- Designs exactly at the boundary can differ between platforms only if
  their libm results differ in the last bit. This input is rejected on
  every IEEE platform (`Phase98.IirSosRejectsTheLibFuzzerDesignOfCiRun1`).

**Before and after the fixes.** Every "before" run is bounded: no test
allocated tens of GiB.

| Check | Before | After |
|---|---|---|
| `SizeChecksBeforeAllocation` (requests above 64 MiB refused), on the library of `ebe06f0` | 2 of 4 failed, 6 expectations: `RlsFilter` 2^32, 2^31 and float 2^32, `KalmanFilter(1, 2^32)` and `(1, 2^31)`, `mel_filterbank`. All threw `std::bad_alloc` in about 1 ms, without allocating | 4/4 pass |
| Rows artifact, old harness, MSVC Debug driver | before the driver fix: no `abort()` message on stderr (it went to the report window), exit after 7 s with no dialog shown in this non-interactive environment | after: "allocation of 34359738415 bytes exceeds the 2048 MiB limit", the `abort()` message on stderr, and the input saved with the artifact's SHA-1, in 0 s |
| Rows artifact, fixed harness | — | clean on every build |
| `Phase98.IirSosIsStableAsReturnedOrRejected` | 190 unstable designs returned, on MSVC and on GCC | pass |
| Filters artifact | finding on Clang/glibc | rejected design, clean on every build |
| Driver self-tests (hang, uncaught exception, oversized allocation) | — | reported within 0.02–2.2 s, without dialogs, on MSVC Debug, MSVC Release, MSVC ASan, MinGW GCC Release and GCC UBSan |

**Local validation after the fixes** (`data/phase98/local/`):

| Configuration | Result |
|---|---|
| MSVC 19.44 Release, Release audit, Debug, ASan (CUDA on); CPU-only Release and Debug | 0 warnings; ctest 318/318, Debug 320/320; 3 skipped with CUDA (no AArch64, two CPU-only tests), 15 without |
| MinGW-w64 GCC 14.2 Release and Debug + UBSan (trap) | 0 warnings; 318/318 |
| pytest (Python 3.12, PyTorch 2.11 CUDA) | 1190 passed, 2 skipped (a no-CUDA path; a second GPU) |
| Deterministic fuzzing, both crash inputs in the corpus | MSVC ASan: 600 010 inputs (seeds 2 and 3); GCC UBSan: 120 005 inputs (seed 2); no finding |
| Sphinx `-W` | clean |

**Not available on this machine:**
- ThreadSanitizer, Linux ASan and UBSan, and libFuzzer: no Clang or Linux
  here. They run in the CI jobs clang-tsan, gcc-asan, Fuzz and the Linux
  jobs.
- Doxygen and Graphviz: not installed here, and not installed without
  approval. They are checked in the Documentation job.
- Compute Sanitizer: not executed (§6.3).

**Status.** CI run 1 failed. The fixes are validated locally; the safety and correctness audit
required a successful full CI run; see §18.

## 17. Remote CI run 2

**Run.** 50113051118, pull request #1, head `c708cf8` (merge commit
`3fc29e1` on `b1922dd`).
- **Logs:** supplied by the maintainer (`logs_135444042756.zip`).
- **Summary and evidence:** `data/phase98/ci/run_50113051118/`.

| Jobs | Result |
|---|---|
| C++ ×9 (all except clang-tsan) | ctest 318/318, MSVC Debug 320/320. Includes macOS, AArch64, Linux GCC ASan and MinGW UBSan |
| Fuzz (libFuzzer, Clang 18, ASan + UBSan) | clean, 60 s per target: fft 271 625, filters 1 250 444, resample 827 531, rows 856 588, graph 233 374, features 210 058 executions. Both CI run 1 crash inputs are in the corpus |
| Documentation | Sphinx `-W` clean. Graphviz 2.43.0 found and no `dot` errors. Doxygen warnings: 191 lines (240 without Graphviz); the remainder is the API documentation backlog debt |
| Python ×4, PyTorch ×2, Packaging ×2 | passed (861 / 860 and 1139 tests passed; skips as before) |
| **C++ ubuntu-24.04 clang-tsan** | **failed at link time; no test ran** |

**Root cause.** The fuzz driver replaced every global operator new and
delete, to enforce the 2 GiB limit (§15, row 2). ThreadSanitizer's runtime
(`libclang_rt.tsan_cxx`) defines them as well, so each one became a
duplicate definition when `mddsp_fuzz_fft` was linked. The allocation
counter has had the same split since the CI validation (CI-014); the driver did not
follow it.
- **Class:** test infrastructure, in a configuration that cannot be built
  here.

**Fix.**
- Under ThreadSanitizer (`__SANITIZE_THREAD__` or
  `__has_feature(thread_sanitizer)`), the driver does not replace the
  operators.
- The 2 GiB limit then comes from the runtime itself, through
  `__tsan_default_options()` returning `max_allocation_size_mb=2048`.
- The self-test `fuzz.driver_reports_oversized_allocation` accepts the
  runtime's report ("requested allocation size … exceeds maximum supported
  size of 0x80000000") as well as the driver's. Both state that the same
  limit was exceeded.

**Validation.**
- **Local:**
  - 8 builds, 0 warnings: ctest 318/318, Debug 320/320; pytest 1190
    passed;
  - driver self-tests pass on MSVC Debug, MSVC ASan and GCC UBSan;
  - the TSan branch of the driver compiles with GCC 14 under `-Wall
    -Wextra -Wpedantic -Wconversion -Werror` and `__SANITIZE_THREAD__`.
- **Not verified here:** linking with the Clang TSan runtime, and the
  runtime's report text. There is no Clang or Linux on this machine. CI
  run 3 must confirm both, and run the full suite under ThreadSanitizer for
  the first time with the safety and correctness audit changes.

**Status.** CI run 2 was 19/20. The safety and correctness audit is not accepted. It needs a
successful full CI run; see §18.

## 18. Remote CI run 3: 20/20

**Run.** 50273420271, pull request #1, head `ed60235` (read-only with
`gh`).
- **Result:** 20 of 20 jobs successful.
- **Evidence:** `data/phase98/ci/run_50273420271/`.

| Jobs | Result |
|---|---|
| C++ ×10 | 0 failures: ctest 318/318, MSVC Debug 320/320 |
| C++ ubuntu-24.04 clang-tsan | 318/318 without failure. 0 ThreadSanitizer warnings, including the 4 concurrency stress tests and the driver self-tests (the oversized allocation was reported by the runtime's limit). The first TSan run of the safety and correctness audit suite |
| Fuzz (libFuzzer, Clang 18, ASan + UBSan) | clean, 60 s per target: fft 226 404, filters 1 037 955, resample 667 041, rows 758 753, graph 248 762, features 197 720 executions (3 136 635 in total) |
| Documentation | Sphinx `-W` clean; Graphviz 2.43.0; Doxygen warnings 191 lines (the API documentation backlog) |
| Python ×4, PyTorch ×2, Packaging ×2 | passed |

**Skips under ThreadSanitizer: 21.**
- 15 are the CUDA and AArch64 tests that every CPU-only job skips.
- 2 are the existing failure-injection tests.
- 4 are the new `SizeChecksBeforeAllocation` tests. The counter cannot
  refuse allocations under TSan, because the runtime owns operator new.
  They run in the other nine C++ jobs.

None is counted as passed.

**Status.**
- Every mandatory criterion that can be checked by tests is met (§13).
- Open:
  - L-1 (`execute_device` extent check);
  - the documented limitations L-2 to L-5, which include Compute
    Sanitizer, not executed.

## 16. Commit identifiers after the history rewrite

**What changed.** The maintainer rewrote the history of `main` outside
this audit. The record is kept
in `%USERPROFILE%\Desktop\mddsp_commit_map.txt`, outside the repository.
- All 18 commits kept their trees and subjects. This was verified for each
  pair with `git rev-parse <id>^{tree}`, against the original objects that
  remain in the local backup.
- `54be897`, the root commit, is unchanged.
- The eight the safety and correctness audit commits were rebased onto the rewritten `main` with
  an identical final tree, so `ebe06f0` has the tree of the original
  `0cca3be`. No document refers to the original the safety and correctness audit IDs.

**Historical CI evidence keeps the original IDs.** The CI validation documents
and `data/phase97/` name the commits on which each CI run actually ran.
They are not rewritten, because those runs did not run on the new IDs.

| Original (CI ran on it) | After the rewrite | Referenced in |
|---|---|---|
| `54be897` | `54be897` | run 49997696345 |
| `ecf5932` | `6a7e63c` | CI-001, CI-007 |
| `6e5d0ed` | `a0249e9` | CI-002 |
| `307bd82` | `985535e` | CI-003, CI-009 |
| `01bc929` | `9722286` | CI-004 |
| `6bffca3` | `b320f42` | CI-005 |
| `af73eca` | `8bea4ca` | CI-006 |
| `c97e861` | `c1d0184` | run 50044315545 |
| `a72ce3f` | `b4118bf` | CI-013, CI-014 |
| `26c6c9e` | `043d866` | CI-015, CI-019 |
| `3f1fc7b` | `ce5817e` | CI-016 |
| `6fb53dc` | `e5be69c` | CI-018 |
| `a37d635` | `7ad26ce` | run 50056367561 |
| `0807a5a` | `2c9b89d` | — |
| `b1e2502` | `68c019c` | — |
| `6bf4cad` | `3c1b93a` | — |
| `2a3a651` | `e772824` | run 50062047163 (19/19, the CI validation closure) |
| `5d71c6c` | `b1922dd` | run 50065380842 (19/19); `b1922dd` has its own run 50072599843 (19/19) |

