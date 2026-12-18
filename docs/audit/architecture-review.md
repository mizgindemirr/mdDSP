# Architecture and code review

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-16. Scope: all code written in the initial implementation and differentiable DSP work.

- **Method.** The code, the tests and the documentation were read
  independently of the earlier reports. Each finding was reproduced by
  running it. Six reviewers covered disjoint areas:
  - core, concurrency and the graph;
  - transforms and SIMD;
  - filters and spectral estimation;
  - audio and adaptive filtering;
  - bindings, interop and CUDA;
  - PyTorch.

  The coordinator then reproduced every High finding and most Medium ones a
  second time, with separate scripts.
- **No source code was changed during the audit.** Fixes made afterwards,
  at the maintainer's request, are recorded in §12; the findings in §3 describe
  the code as audited.
- **Earlier claims were checked, not assumed.** Where an earlier report or
  document says something that is not true, §6 lists it, including the
  differentiable DSP report written by the same author.

Status key:

- **R:** reproduced twice, by the reviewer and independently by the
  coordinator;
- **V:** reproduced by the reviewer;
- **S:** suspected from the code, not reproduced (the reason is given).

Most reproductions are Python snippets run against the Release build. Run
them as:

```sh
PYTHONPATH=build/<config>/python python -c "<snippet>"
```

## Contents

1. Baseline
2. Summary
3. Verified defects (High, Medium, Low)
4. Potential risks
5. Performance opportunities
6. Incorrect or overstated earlier claims
7. Test quality
8. What actually executes
9. Checked and found correct
10. Not checked
11. Fix plan for High (and crash-class Medium) problems
12. Fix status

---

## 1. Baseline

**Builds.** All runs were made on 2026-12-16 at 17:49–17:52.

- `build/audit-msvc` and `build/audit-gcc` were fresh, empty build
  directories:
  - configured with warnings *not* treated as errors, so every warning would
    be visible;
  - with tests, benchmarks, examples and (MSVC) the Python module and CUDA
    enabled.
- The existing Debug and AddressSanitizer builds were rebuilt (no work was
  left) and run.

| Configuration | Compiler | Build steps | Warnings | C++ tests |
|---|---|---|---|---|
| Release + CUDA + Python | MSVC 19.44.35229, nvcc 13.5.79 | 83 | 0 (`/W4`) | 227 passed, 0 failed, 1 skipped |
| Debug | MSVC 19.44 | (up to date) | — | 229 passed, 0 failed, 1 skipped |
| AddressSanitizer (RelWithDebInfo) | MSVC 19.44 | (up to date) | — | 227 passed, 0 failed, 1 skipped |
| Release, CUDA off | GCC 14.2.0, MinGW-w64 (Windows, not Linux) | 73 | 0 (`-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion`) | 220 passed, 0 failed, 8 skipped |

**Python.** Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, PyTorch
2.11.0+cu128, JAX 0.12.1 (CPU). `tests/python` + `tests/numerical`: 903
passed, 0 failed, 2 skipped, 0 expected failures (no `xfail` exists).

**Skips.**

| Where | Count | Test(s) | Reason |
|---|---|---|---|
| MSVC | 1 | `Cuda.ReportsMissingBackendCleanly` | runs only without a CUDA backend |
| GCC | 8 | the CUDA tests | no CUDA in that build |
| Python | 1 | `test_cuda_backend_missing_is_reported` | CUDA present |
| Python | 1 | the two-GPU test | one GPU |

No `DISABLED_` tests exist. `FirFilter` SIMD tests skip on processors
without a vector FIR kernel (not this one).

**Clang static analysis.** Clang 19 (VS BuildTools `clang-tidy`) was run
over the 24 library translation units with `clang-analyzer-*`, `bugprone-*`
and the GCC warning set plus `-Wdouble-promotion`.

| Diagnostic | Count | Assessment |
|---|---|---|
| `-Wdouble-promotion` | 14 | intentional float→double promotions, mostly in the PyTorch integration work–9 code in `features.cpp` |
| `core.BitwiseShift` (`fft.cpp:223`) | 1 | false positive: the loop does not run for N = 1 |
| `unchecked-optional-access` (`graph.cpp:545`) | 1 | false positive: checked on the same line |
| `return-const-ref-from-parameter` (`features.cpp:173`) | 1 | false positive: the result is copied at once |
| `exception-escape` (`graph.cpp:689`) | 1 | false positive in practice: the filter `reset()` calls do not throw |
| `macro-parentheses` (`psd.cpp:159`) | 1 | — |

The two binding translation units could not be analysed: pybind11's
`offsetof` static assertion does not parse with Clang over the MSVC
headers.

**Hardware.**

- CPU: AMD Ryzen 9 7900, 12 cores / 24 threads, AVX2 and AVX-512 F/DQ;
  46.9 GB RAM.
- GPU: NVIDIA RTX 5070, 12 GB, compute capability 12.0, driver 610.88.
- OS: Windows 11.
- The machine was shared with another heavy process during the audit, so
  timings below are only used to establish which path runs, with clear
  margins.

**Platforms.**

| Platform | Status |
|---|---|
| Windows x86-64 with MSVC | built and tested |
| Windows x86-64 with GCC (MinGW) | built and tested |
| Linux (any compiler), macOS, AArch64/NEON, Windows ARM64 | never built or run; CI is configured but has never run (the repository has no commits) |
| ThreadSanitizer, UBSan | never run (not available for MSVC or MinGW) |
| CUDA Compute Sanitizer | not run (needs an administrator-only debugger setting) |
| Multi-GPU | not available |

**The test count is not evidence of reliability.** The suites pass while
this audit found four High and twenty-one Medium problems. Most of them sit
in paths no test exercises (§7).

## 2. Summary

| Class | Critical | High | Medium | Low |
|---|---|---|---|---|
| Verified defects (§3) | 0 | 4 | 21 | 37 |
| Potential risks (§4) | — | — | 1 | 9 |
| Performance opportunities (§5) | — | — | 4 | 8 |

**No Critical problem was found.** Critical here means memory corruption or
wrong results on a documented, valid call of a main path. The four High
problems are:

| ID | Problem |
|---|---|
| H1 | Out-of-bounds access through an unchecked sentinel node id in the graph |
| H2 | A process-killing division by zero for `hop_length=0` in every spectrogram API |
| H3 | An RLS safeguard that silently stops convergence for low-level inputs |
| H4 | Silently wrong CUDA FFT results for conjugate views in `mddsp.torch` |

**The numerical cores held up under independent checking:**

- FFT, real FFT, DCT, filter design, `sosfilt`/`lfilter`, Welch,
  `resample_poly`, windows, mel/MFCC and every the differentiable DSP work gradient;
- SIMD/scalar/GPU bit-identity;
- AddressSanitizer sweeps over thousands of edge-case configurations.

**The problems are concentrated at the edges:**

- input validation;
- unbounded `workers`;
- exception safety;
- Python wrappers that bypass shared checks;
- GIL-free mutation of stateful objects;
- the PyTorch integration boundary;
- documentation that has drifted from the code.

## 3. Verified defects

Each entry gives:

- severity and status;
- location;
- description and root cause;
- reproduction;
- impact;
- proposed fix;
- how to verify the fix.

### High

#### H1. Graph accepts the internal sentinel `0xFFFFFFFF` as a node id

- **Severity:** High. **Status:** R. **Fixed:** see §12.
- **Location:** `src/graph/graph.cpp:238-241`. Consequences at `:316`,
  `:334`, `:343`, `:356`, `:398`.
- **Description:** `Impl::add` validates an operand only when `v != none`.
  `none = 0xFFFFFFFF` is the internal "no operand" marker, so a caller can
  pass it as a node id.
  - **Unary nodes** (`add_gain(none)`, `add_fir(none)`): `compile()` indexes
    `absorbed[none]`, `last_read[none]`, `loc[none]`. That is an
    out-of-bounds read and write.
  - **Binary nodes** (`add_sum(x, none)`, `add_product`, `add_mix`):
    operand `b` silently stays at its default (leaf 0), so the node computes
    `x + x`.
- **Root cause:** the sentinel shares the id space with real nodes, and the
  validation exempts it.
- **Reproduction:**

  ```python
  import numpy as np; from mddsp.graph import Graph
  g = Graph(8, dtype=np.float64); x = g.input(); g.output(g.sum(x, 2**32-1)); g.compile()
  g.process(np.arange(1., 9.))          # -> [2 4 ... 16]: x + x, no error
  g = Graph(8, dtype=np.float64); x = g.input(); g.output(g.gain(2**32-1, 2.0)); g.compile()
  # -> process killed (segmentation fault, exit 139)
  ```

  With ASan: `heap-buffer-overflow WRITE of size 8 … graph.cpp:356` and
  `access-violation … graph.cpp:334`.
- **Impact:**
  - heap corruption or a crash from ordinary Python integers;
  - a silently wrong graph output.
- **Fix:** validate every required operand without exempting the sentinel:
  - unary nodes: `a < nodes.size()`;
  - binary nodes: `a` and `b` both valid.

  Store `none` internally only after validation.
- **Verification:**
  - the snippet must raise `ValueError`;
  - add `add_gain(0xFFFFFFFF)` and `add_sum(x, 0xFFFFFFFF)` to
    `Graph.RejectsInvalidUse`;
  - run under ASan.

#### H2. `hop_length=0` kills the process

- **Severity:** High. **Status:** R. **Fixed:** see §12.
- **Location:** `src/audio/features.cpp:121-124` (`frame_count` divides by
  `o.hop` unchecked). Reached before any validation from:
  - `python/bindings/batch.cpp:455-461`;
  - `python/mddsp/audio.py:87`;
  - `python/mddsp/torch/audio.py:33`.

  The validation in `SpectrogramPlan::validated` (`features.cpp:170`) runs
  too late.
- **Description:** `spectrogram`, `mel_spectrogram`, `mfcc` and `lfcc`
  (NumPy and torch) with `hop_length=0` raise a hardware integer
  division-by-zero exception. The C++ function is `noexcept`.
- **Root cause:** a public free function has an unchecked precondition, and
  the Python layer calls it first, to size the output.
- **Reproduction:**

  ```python
  dsp.audio.spectrogram(np.ones(100), n_fft=16, hop_length=0)
  ```

  The interpreter exits with code 127 (Windows: "int divide by zero"); no
  Python exception is raised. C++: `frame_count(100, {16, 0})` exits with
  0xC0000094.
- **Impact:** any caller with a computed hop that rounds to 0 kills the host
  process: a notebook, a server, a training loop.
- **Fix:**
  - `frame_count` throws `std::invalid_argument` for `hop == 0` or
    `n_fft == 0` (and drops `noexcept`, or validation moves into every
    caller);
  - the Python helpers validate `hop >= 1` before calling.
- **Verification:**
  - pytest: every spectrogram-family API, NumPy and torch, raises
    `ValueError` for hop 0 and n_fft 0;
  - gtest: `EXPECT_THROW`.

#### H3. RLS "anti-windup" clamp silently prevents convergence for low-level inputs

- **Severity:** High. **Status:** R. **Fixed:** see §12.
- **Location:**
  - `src/adaptive/adaptive.cpp:146-151`, where
    `max_trace = 1e6 · K / delta`;
  - claim in `include/mddsp/adaptive/adaptive.hpp:54-60`;
  - `docs/mathematics/adaptive-filters.md:27` calls the filter exact RLS
    and does not mention the clamp.
- **Description:** the bound on trace(P) is absolute. In steady state,
  trace(P) ≈ K(1−λ)/σ², so the clamp engages permanently whenever the
  input RMS σ is below √((1−λ)·δ/10⁶):
  - about 3·10⁻⁶ with the defaults (λ = 0.999, δ = 10⁻²);
  - about 10⁻⁴ with λ = 0.99, δ = 1.

  P is then scaled down at every step, and the filter adapts many orders of
  magnitude too slowly.
- **Root cause:** a scale-dependent bound. Its threshold is tied to δ,
  which is unrelated to the signal level. The earlier audit's claim that
  it "does not act under persistent excitation" (§6) was tested only at
  unit variance.
- **Reproduction:** K = 8, λ = 0.99, δ = 10⁻², 6000 samples of white noise
  through a random FIR. Misalignment ‖h − w‖/‖w‖:

  | Input RMS | mdDSP | Plain RLS recursion (NumPy) |
  |---|---|---|
  | 1 | −309.6 dB | −306.8 dB |
  | 10⁻⁶ | −4.1 dB | −305.2 dB |

  The reviewer saw the same with the defaults: −41 dB against −287 dB after
  60000 samples.
- **Impact:**
  - silently wrong (unconverged) weights for quiet signals, or for sensor
    data in SI units;
  - no error, no NaN.
- **Fix:** make the protection scale-invariant. Options:
  - bound P relative to 1/(running input power · (1−λ));
  - use leakage or regularised RLS;
  - expose the bound as an explicit parameter (`max_trace`, ∞ = textbook
    RLS).

  Correct the header and the math document.
- **Verification:**
  - extend `test_rls_is_unchanged_under_persistent_excitation` to input RMS
    10⁻⁶ and 10⁻⁸ and δ = 1, against the NumPy recursion;
  - keep the silence and pure-tone tests.

#### H4. CUDA `fft`/`ifft` in `mddsp.torch` ignore PyTorch's lazy conjugate bit

- **Severity:** High. **Status:** R. **Fixed:** see §12.
- **Location:** `python/mddsp/torch/transforms.py:81` (`.to(ctype)`,
  `.contiguous()`) and `:96` (`xc.data_ptr()`).
- **Description:** `z.conj()` on a complex tensor is a view with the
  conjugate bit set. `.to(same dtype)` and `.contiguous()` return the same
  tensor, so the raw pointer reads the unconjugated memory, and
  `dsp.fft(z.conj())` computes `fft(z)`. The CPU path is correct
  (`to_numpy` resolves the bit).
- **Root cause:** a raw `data_ptr` is used without `resolve_conj()` /
  `resolve_neg()`.
- **Reproduction:**

  ```python
  z = torch.randn(4, 256, dtype=torch.complex64, device="cuda")
  dsp.fft(z.conj())   # rel. error 1.42 against torch.fft.fft(z.conj()); equals fft(z)
  ```

  On the CPU the error is 1.4·10⁻⁷.
- **Impact:**
  - wrong numbers, with no error, on an advertised CUDA path;
  - typical trigger: correlation written as `fft(a) * fft(b.conj())`.
- **Fix:** `x = x.resolve_conj().resolve_neg()` at the start of the CUDA
  kernels (`fft`, `rfft`, `irfft`), or reject such views.
- **Verification:** add CUDA tests for `z.conj()` and `torch._neg_view(z)`
  against `torch.fft`.

### Medium

#### M1. `workers` is unbounded and every distinct value creates a permanent thread pool

- **Severity:** Medium. **Status:** R. **Fixed:** see §12.
- **Location:**
  - `python/bindings/module.cpp:106-115` (`pool_for`: a static map, never
    evicted);
  - `python/mddsp/_layout.py:174-181` and `transforms.py:98-104` (only
    `w >= 1` is checked; `workers=2.9` is truncated to 2).
- **Reproduction:**

  ```python
  for w in range(2, 17): dsp.fft(x, workers=w)
  ```

  Process threads went from 29 to 149 (24 hardware threads). The reviewer
  measured 1146 threads after `workers=300`.
- **Impact:** unbounded OS-thread and memory growth. It is also the gateway
  to M2 and M3.
- **Fix:**
  - clamp `workers` to `hardware_threads()` and reject non-integers;
  - keep one pool and limit how many workers participate per call (or evict
    pools).

  Use a single `workers` helper: today there are two, one using
  `os.cpu_count()` and one using `hardware_threads()`.
- **Verification:** the thread count stays at or below its starting value
  plus the hardware threads.

#### M2. Parallel FFT divides by zero for pools with more than 4096 threads

- **Severity:** Medium. **Status:** R. **Fixed:** see §12.
- **Location:** `src/transforms/fft.cpp:605-607`.
- **Description:** `piece = (half/pieces + 15)/16*16` is 0 when
  `pieces > half`, and the next line divides by `piece`.
- **Reproduction:**
  - `fft(np.ones(2**15, complex), workers=4097)` kills the interpreter with
    no exception;
  - C++: `ThreadPool(4097)` + `execute(…, pool)` exits with 0xC0000094.
- **Fix:** `piece = max(16, …)`, plus the clamp from M1.
- **Verification:** a gtest with a pool larger than `4·N/2`.

#### M3. `ThreadPool` constructor calls `std::terminate` if thread creation fails part-way

- **Severity:** Medium. **Status:** V for C++, by fault injection: the third
  allocation failing gives `std::terminate`. The Python trigger is S: not
  run, because it would spawn huge numbers of threads on a shared machine.
  **Fixed:** see §12.
- **Location:** `src/core/thread_pool.cpp:17-21`.
- **Root cause:** when the k-th `std::thread` construction throws, the
  destructor does not run, and the joinable threads in `workers_` are
  destroyed.
- **Fix:** catch, set `stop_`, notify, join the started threads, rethrow.
- **Verification:** the fault-injection program prints "caught" for every
  k.

#### M4. `Graph::compile()` is not exception-safe; a retry after a failure gives wrong output

- **Severity:** Medium. **Status:** V (fault-injected `operator new`). **Fixed:** see §12.
- **Location:** `src/graph/graph.cpp:260-417`. `filters` and `steps` are
  appended to, and `st.leaves` mutated, before `is_compiled` is set.
- **Reproduction:** after a failed allocation at k = 12–29, a retried
  `compile()` produced 4–6 steps instead of 3. For k = 27–29 the output
  differed from the reference.
- **Fix:** build into locals and move them in on success; or clear the
  state at entry.
- **Verification:** the same sweep gives 3 steps and the correct output for
  every k.

#### M5. `FftCostModel.calibrate` does not validate `max_log2_points`; the model then crashes

- **Severity:** Medium. **Status:** R. **Fixed:** see §12.
- **Location:** `src/tuning/fft_cost_model.cpp:212-215`, `:240` (a `1 << n`
  shift, undefined for n ≥ 64) and `:86` (`front()` on an empty grid).
- **Reproduction:**

  ```python
  m = mddsp.tuning.calibrate(pool_sizes=(0,), include_cuda=False, max_log2_points=4)
  ```

  - `load_fft_cost_model(m.serialize())` raises "malformed table header";
  - `m.choose(1024, 1, False, host)` kills the process (segmentation
    fault).
- **Fix:**
  - require 6 ≤ `max_log2_points` ≤ 28;
  - `interpolate` returns "no data" for empty tables;
  - make `serialize` and `deserialize` consistent.
- **Verification:** `calibrate(max_log2_points=4)` raises `ValueError`.

#### M6. ISTFT divides by near-zero window energy without a threshold or a warning

- **Severity:** Medium. **Status:** R. **Fixed:** see §12.
- **Location:** `src/transforms/stft.cpp:101-103` (`out/den` whenever
  `den > 0`). Documented only in `include/mddsp/transforms/stft.hpp:178-181`.
- **Description:** exact for an unmodified STFT. For a modified STFT, edge
  samples are divided by w² ≈ 10⁻¹¹. SciPy only divides where the
  normaliser exceeds 10⁻¹⁰, and it warns on NOLA failure.
- **Reproduction:** Hann window (2048), hop 512, STFT perturbed by 0.1 %
  relative noise.

  | | Edge max error | Interior max error |
  |---|---|---|
  | mdDSP | 123 (reviewer: 432) | 2.2·10⁻³ |
  | SciPy, same input | 35.5 | — |
- **Impact:** spikes at the signal ends in Griffin–Lim, denoising and
  source-separation pipelines.
- **Fix:** a relative threshold (`den > ε·max(den)`; below it, output 0 or
  the unnormalised value), plus a documented warning when NOLA fails at the
  edges.
- **Verification:** a test with a perturbed STFT bounding the edge error.

#### M7. Python `istft` accepts a window whose length does not match the spectrum

- **Severity:** Medium. **Status:** R. **Fixed:** see §12.
- **Location:** `python/mddsp/transforms.py:422-426`, `:474-482`.
- **Reproduction:** `dsp.istft(np.zeros((4, 5), complex), window=np.ones(2),
  hop=1)` returns 11 samples with no error. Spectra of 5 bins are
  reinterpreted as 10 frames of 2 bins.
- **Fix:** raise `ValueError` when `len(window) != 2·(bins−1)` (or the
  explicit `nperseg`).
- **Verification:** a pytest for the mismatch.

#### M8. float32 `coherence` is scale-dependent and returns NaN for large amplitudes

- **Severity:** Medium. **Status:** R. **Fixed:** see §12.
- **Location:** `src/spectral/psd.cpp:135` (`pxx·pyy` and `|pxy|²` in
  float). The averaged spectra are rounded to T at `:97` before the ratio.
- **Reproduction:** coherence of x and x + 0.5·noise, float32 inputs scaled
  by a, compared with SciPy float64:

  | a | Max error | NaN bins |
  |---|---|---|
  | 1 | 2·10⁻⁷ | 0 |
  | 10⁻¹² | 0.86 | 0 |
  | 10¹² | — | 129 of 129 |
- **Root cause:** the products underflow or overflow in float, although the
  sums are accumulated in double.
- **Impact:** wrong coherence, with no error, for sensor data in small or
  large units. A dimensionless quantity should not depend on scale.
- **Fix:** form the ratio from the double accumulators and cast only the
  result.
- **Verification:** float32 against float64 for amplitudes 10⁻¹⁵…10¹⁵,
  within 10⁻⁶.

#### M9. Several public functions silently copy GPU-resident arrays to the host

- **Severity:** Medium. **Status:** V, with a mock object exposing a CUDA
  DLPack device and a counting `__array__`. Real JAX-GPU arrays were not
  available. **Fixed:** see §12.
- **Location:** `_layout.as_array` (`python/mddsp/_layout.py:26-52`)
  rejects GPU producers, but these use `np.asarray` directly:
  - `transforms.py:224` (`irfft`), `:260`/`:272` (`dft`, `idft`),
    `:342`/`:381`/`:396` (`FftPlan`, `RealFftPlan`), `:487` (`dct`, `idct`,
    `hilbert`, `goertzel`);
  - `filter.py:132` (single-channel `process`);
  - `convolution.py:64` (kernel);
  - `adaptive.py` (`lpc`, LMS/NLMS/RLS);
  - `graph.py:124`/`:131`.
- **Reproduction:** in the mock test, these entry points each made one
  implicit host copy, while `fft`, `rfft`, `sosfilt`, `stft`, `istft`,
  `welch` and `resample_poly` raised `TypeError`.
- **Impact:** contradicts `docs/guide/arrays.md`, which says GPU-resident
  arrays are "never copied to the host implicitly". The copies are hidden
  and slow.
- **Fix:** route every public entry point through one `as_array` helper.
- **Verification:** a parametrised test with the mock over all public
  functions.

#### M10. `Graph.process_into` silently writes into a temporary for safely castable outputs

- **Severity:** Medium. **Status:** R. **Fixed:** see §12.
- **Location:** `python/mddsp/graph.py:129-131`; `python/bindings/module.cpp:260`
  (`std::vector<Out<T>>`: the list caster converts each element, and
  `noconvert` cannot apply to vector elements).
- **Reproduction:** a float32 graph with a big-endian output:

  ```python
  out = np.full(8, -1, '>f4')
  g.process_into([np.ones(8, np.float32)], [out])
  ```

  It returns normally, and `out` is still all −1. A Python list as output
  behaves the same.
- **Impact:** results are lost silently.
- **Fix:** check each output in Python (exact dtype, native byte order,
  C-contiguous, writeable), or take `py::array` and check the flags in C++.
- **Verification:** the snippet raises `TypeError`.

#### M11. The CUDA host path keeps GPU memory for the life of the process and changes a process-wide pool setting

- **Severity:** Medium. **Status:** R. **Fixed:** see §12.
- **Location:** `src/backends/cuda.cpp:397-405`. The release threshold of
  device 0's *default* memory pool is set to `UINT64_MAX`.
- **Reproduction:** after a warm-up call,
  `fft(8×2²⁰ complex128, backend="cuda")` followed by `del` and
  `gc.collect()` leaves device memory 368 MiB higher (183 → 551 MiB, as
  reported by `nvidia-smi`). There is no API to release it.
- **Impact:**
  - the memory is unavailable to PyTorch and other users until the process
    exits;
  - the setting also changes the behaviour of any other library that uses
    the default pool in the same process.
- **Fix:** a private `cudaMemPool_t` with a bounded threshold, a trim
  function, and documentation in `docs/guide/backends.md`.
- **Verification:**
  - retained memory returns to ≈ 0 after a trim;
  - the default pool's attribute is unchanged.

#### M12. Forward-mode AD silently returns a zero or missing tangent for every `mddsp.torch` op

- **Severity:** Medium. **Status:** R. **Fixed:** see §12.
- **Location:** `python/mddsp/torch/_ops.py:35-45` and `:118-135`. The
  claim "Gradients are never silently dropped" is at `_ops.py:14` and in
  the differentiable DSP report.
- **Reproduction:**

  ```python
  torch.func.jvp(dsp.fft, (x,), (v,))
  ```

  The tangent norm is 0.0, against 69.3 expected. With
  `torch.autograd.forward_ad` the tangent is `None`, also for
  non-differentiable ops such as `lowpass`.
- **Root cause:** `custom_op` + `register_autograd` defines only a backward.
  Dual tensors do not have `requires_grad`, so neither the guard nor the
  fast path notices them.
- **Fix:** detect dual tensors and functorch levels and raise; or give the
  linear ops (FFT family, FIR, convolution) a JVP, which is the op applied
  to the tangent.
- **Verification:** `jvp` matches `torch.fft.fft(v)`, or raises.

#### M13. The eager fast path breaks under `torch.set_default_device("cuda")` and other TorchFunctionModes

- **Severity:** Medium. **Status:** V. **Fixed:** see §12.
- **Location:**
  - `python/mddsp/torch/_ops.py:35-45`: the fast path does not check
    whether a TorchFunctionMode is active;
  - allocations without a device at `interoperability.py:82,84` and
    `filters.py:143`.
- **Reproduction:** with `torch.set_default_device("cuda")`,
  `dsp.fft(cpu_tensor)` raises "expected a CPU tensor, got one on cuda:0".
  The same happens for `fir_filter`, `sosfilt` and `lowpass`. The
  dispatcher path `torch.ops.mddsp.fft` works.
- **Fix:**
  - `_plain_eager` returns False when a TorchFunctionMode is active;
  - CPU kernels allocate with `device="cpu"`.
- **Verification:** the snippet works, and a logging mode sees the op.

#### M14. `welch`, `csd` and `coherence` in `mddsp.torch` silently detach a window that requires grad

- **Severity:** Medium. **Status:** V. **Fixed:** see §12.
- **Location:** `python/mddsp/torch/spectral.py:29` (`window.detach().cpu()`).
- **Reproduction:** a window with `requires_grad=True` gives no error, and
  the output has `grad_fn=None`. A CUDA window is also silently copied to
  the host. `istft` raises in the same situation.
- **Fix:** `no_gradient(name, window)` and `require_cpu` before detaching.
- **Verification:** the call raises.

#### M15. Concurrent `process()` on one adaptive filter corrupts its state (GIL released, no lock)

- **Severity:** Medium. **Status:** V. **Fixed:** see §12.
- **Location:** `python/bindings/module.cpp:816-834` releases the GIL
  around `LmsFilter`/`NlmsFilter`/`RlsFilter::process`, which have no
  synchronisation.
- **Reproduction:** two Python threads on one `RlsFilter(64)` gave NaN
  weights in 3 of 3 trials.
- **Impact:**
  - silent state corruption in multithreaded services;
  - `docs/guide/arrays.md` says "concurrent calls from several Python
    threads are safe" without qualification.
- **Fix:** a per-object mutex (or a try-lock that raises), and documented
  thread confinement. The same pattern exists in `Graph.process` and
  `FilterBank.process`, where no corruption was observed (§4, P1).
- **Verification:** a 2–8-thread stress test gives finite results or a
  clean error.

#### M16. `KalmanFilter` matrices are public `std::vector`s whose sizes are never checked

- **Severity:** Medium. **Status:** V (ASan). **Fixed:** see §12.
- **Location:**
  - `include/mddsp/adaptive/adaptive.hpp:85-86`: public `F, H, Q, R, x,
    P`;
  - `src/adaptive/adaptive.cpp:220-257`: these are indexed by `n_` and
    `m_`;
  - exposed through `module.cpp:844-849` (`def_readwrite`).
- **Reproduction:** `kf.F = {1.0}; kf.predict();` on a 3-state filter gives
  ASan `container-overflow READ … adaptive.cpp:177 ← predict`.
- **Fix:** private members with size-checking setters, or size checks at
  the start of `predict`/`update`.
- **Verification:** `EXPECT_THROW` for each wrongly sized member; a clean
  ASan run.

#### M17. Python `KalmanFilter.x[i] = …` and `F[i, j] = …` are silently discarded

- **Severity:** Medium. **Status:** V. **Fixed:** see §12.
- **Location:** `python/mddsp/adaptive.py:63-76`: the getters return a
  fresh copy each time.
- **Reproduction:** after `kf.x[0] = 5.0; kf.F[0, 1] = 5.0`, `kf.x` and
  `kf.F` are unchanged. Assigning the whole matrix through the setter does
  work.
- **Impact:** user initial conditions are lost; the estimates are wrong.
- **Fix:** return read-only arrays (element assignment then raises), or
  write-through views.
- **Verification:** `kf.x[0] = 1` raises, or updates the state.

#### M18. The componentwise error bound documented for convolution does not hold for the default method

- **Severity:** Medium. **Status:** V.
- **Location:** `docs/guide/torch.md:235`. The test
  `tests/python/test_torch_numerics.py:108-110` pins `method="direct"`.
- **Reproduction:** a = b = 1000 samples with one 10⁶ spike and 10⁻⁶
  noise. `auto` chooses FFT, and 1998 of 1999 outputs violate
  2γ_K·(|a|∗|b|), by up to 10²⁰×. `direct` gives 0 violations.
- **Fix:** state that the componentwise bound holds for `direct`, and give
  the FFT method's normwise bound. Test the default method.
- **Verification:** documentation updated, and a test for the normwise
  bound of `fft`/`auto`.

#### M19. A regression test passes for the wrong reason, and the defect it claims to guard is untested

- **Severity:** Medium. **Status:** R.
- **Location:** `tests/python/test_audit_regressions.py:160`;
  `docs/performance/audit-report.md:39,239`.
- **Description:** `ellip(80, 1, 60, 0.3)` raises because the order exceeds
  the cap of 64 (`design.cpp:23`), not because of the stability check at
  `design.cpp:433`. That check is reached by `ellip(64, 1, 40, 0.3)`, which
  no test uses. With the order cap, the earlier report's statement that
  "elliptic order 80 was returned unstable" cannot be reproduced, and no
  history exists to show whether the cap came later.
- **Fix:** test `ellip(64, 1, 40, 0.3)` and assert on the message; correct
  the report.
- **Verification:** the test fails when the check at `design.cpp:433` is
  removed.

#### M20. `LearnableFilterBank` copies its input F times in the forward pass, contrary to its documentation

- **Severity:** Medium (claim error with a memory cost). **Status:** V.
- **Location:** `python/mddsp/torch/nn.py:239-240` ("no copy in the
  forward pass"); `docs/differentiable-dsp-report.md` §8.
- **Reproduction:** input (4, 48000), F = 16. The input is 0.77 MB; the
  peak NumPy allocation during the forward is 12.3 MB.
- **Root cause:** `as_rows` cannot express rows with strides (n, 0) as one
  uniform `RowView`, so it copies them.
- **Fix:** support stride-0 channel rows in `rows_fir_bank`; or correct the
  documentation.
- **Verification:** peak allocation ≈ the output size.

#### M21. Python FIR filtering never uses overlap-save; the README lists it under `mddsp.filter`

- **Severity:** Medium (performance, and a claim error). **Status:** V.
- **Location:**
  - `python/bindings/batch.cpp:132` always builds the direct-form
    `FirFilter`;
  - `choose_fir_method` is used only by the graph (`graph.cpp:546`);
  - `FftFirFilter` has no Python binding;
  - the claim is at `README.md:38`.
- **Reproduction:** 10⁶ float32 samples, timings in ms:

  | Taps | `fir_filter` | `convolve(fft)` | SciPy `oaconvolve` |
  |---|---|---|---|
  | 1025 | 25.8 | 20.7 | 8.1 |
  | 4097 | 96 | 19 | 9.4 |
- **Fix:** use the FIR planner (or overlap-add) in `rows_fir`, or bind
  `FftFirFilter`. Correct the README row.
- **Verification:** the timing above, and agreement with `lfilter` within
  the FFT bound.

### Low

All Low findings are verified (V), except where marked R. All were fixed in
the numerical accuracy review ([phase9-numerical-validation.md](numerical-accuracy.md)
§3.2).

| ID | Location | Problem and root cause | Reproduction | Fix (verification: the reproduction then raises or matches) |
|---|---|---|---|---|
| L1 | `fft_cost_model.cpp:279-296` | `deserialize` accepts tables `choose()` cannot use: threads < 2, non-monotone axes, bad `ns` | a `table 1 0 …` line makes `fft(backend="auto")` fail with a `workers` error | validate the header and the grid |
| L2 | `thread_pool.cpp:43-48` vs `:71-74`; `thread_pool.hpp:7-10` | Exception semantics depend on the path: the serial paths stop at the first exception; the parallel path runs every item, as documented | `pool(1)`: 1 of 100 items run; `pool(4)`: 100 of 100 | catch, continue and rethrow in the serial paths |
| L3 | `graph.cpp:512-521` | A moved-from `Graph` crashes in `noexcept` accessors | ASan: access violation in `block_size` | check `impl_` or document |
| L4 | `python/mddsp/graph.py:51-57` | The output counter is incremented before the C++ call, so after a failed `output()` every `process()` fails | `output(999)`, then `process` gives "expected 1 outputs" | increment after success |
| L5 | `transforms.py:479-482` | `istft` of zero frames gives a NumPy reshape error | `istft(np.zeros((0, 5)))` | handle frames = 0 |
| L6 | `real_fft.cpp:74-80,156-161`; `stft.cpp:78-91`; `dct.cpp:157-163` | No aliasing or workspace-overlap checks outside `FftPlan` (which has them) | `RealFftPlan(2018)` with workspace = out + 4: error 1.7·10²; `Stft::synthesize` with out over spectra: 1.9; `analytic_signal` aliasing: 3.1 | `ranges_overlap` checks as in `FftPlan` |
| L7 | `fft.hpp:60-64` vs `fft.cpp:294-299` | Size range documented as 1…2³¹, but non-smooth sizes above 2³⁰ throw | `FftPlan(2^30+1)` throws a Bluestein-length error | document the limit |
| L8 | `real_fft.cpp:25-29`, `dct.cpp:75-76`, `stft.cpp:31-39` | Inner plans are built before the arguments are validated: misleading messages; possibly a large allocation first | `RealFftPlan(2^33)` reports the half size | validate first |
| L9 | `fft.cpp:177-204` | `traversal="recursive"` is accepted and reported for non-power-of-two sizes but has no effect | `FftPlan(12, recursive)` reports recursive | reject, or report iterative |
| L10 | `module.cpp:152`, `:474-481`; `fft.hpp:71-72` | `simd_level()` reports avx2 for mixed-radix plans that run scalar code; AVX-512 cannot be selected from Python, `RealFftPlan`, `Stft` or `DctPlan` | 3¹⁰ points: 536/535/534 µs at scalar/AVX2/AVX-512; `fft.obj` has no ymm/zmm | report the level per algorithm; expose `simd=` or drop the Python enum |
| L11 | `cuda.cpp:268-269`, `:335-341` | `batch * size` is not checked for overflow (unlike `execute_device`) | `workspace_size(1<<62)` returns 0 | overflow check |
| L12 | `batch.cpp:102-449` (`Arr<T>` without `c_style`) | Private `_ext.rows_*` bindings read strided coefficient arrays as contiguous: out-of-bounds read | `rows_fir_f64(taps[::-1], …)` reads −9.3·10⁻³¹⁰ | `array_t<T, c_style\|forcecast>` |
| L13 | `batch.cpp:140,169-208` | Private bindings take enums as unchecked ints | `method=7`, `detrend=9` accepted | use the bound enum types |
| L14 | `fft_cost_model.cpp` `choose()` | A loaded model picks CUDA on a machine without a device (explicit error, no silent fallback) | `CUDA_VISIBLE_DEVICES=-1` + a model with cuda: "no usable CUDA device" | skip unavailable executors |
| L15 | `_common.py:27`; `adaptive.py:25,89-101`; graph and `sosfilt` coefficients | dtype rules are inconsistent: big-endian float32 is promoted to float64; complex input to the adaptive filters, `lpc`, graph and SOS coefficients is truncated with only a `ComplexWarning`, while `rfft`/`convolve` raise | probes in the bindings review | normalise byte order; use the real-dtype helper everywhere |
| L16 | `features.cpp:106`; `audio.py:119-121` | `power_to_db` uses `max(amin, ref)` where librosa uses `abs(ref)`; NaN `ref` accepted; the docstring formula differs from the code | `ref=-2` gives +106 dB instead of +3 dB | `abs(ref)`, reject NaN, fix the docstring |
| L17 | `torch/audio.py:43,137` | Torch `mfcc`/`lfcc`/`power_to_db` with negative `top_db` silently disable the floor (sentinel −1); NumPy raises | `torch mfcc(top_db=-1)` equals `top_db=None` | a distinct sentinel; validate |
| L18 | `audio.py:69-73` | `linear_filterbank`/`lfcc` accept an invalid `norm` and do not warn about empty filters (`mel_filterbank` does both) | `norm="bogus"` accepted; 66 empty rows, no warning | share the checks |
| L19 | `features.cpp:305-338` | `spectral_centroid`/`rolloff` accept `n_fft=0`, negative `sample_rate`, and `n_fft` inconsistent with the bin count | `n_fft=0` gives NaN | validate |
| L20 | `features.cpp:460-467`; `features.hpp:159-161` | YIN's parabolic shift is not clamped at the search edge, so f0 is reported above `fmax` (a side effect of earlier-audit fix #3) | fmax = 1000: 1046 Hz is estimated as 1048.9 Hz; above ≈1080 Hz an octave error | clamp the shift to ±0.5; clip or mark unvoiced |
| L21 | `adaptive.cpp:263,289` | Misleading errors for NaN input to `lpc` and `wiener_fir` | "r[0] must be positive" / "zero power" | check finiteness first |
| L22 | `adaptive.cpp:227-257` | Kalman does not validate Q, R, P (symmetry, PSD) or a non-finite z; no `reset()` | R = −0.5 accepted, giving P[0,0] = −1 | validate; add `reset()` |
| L23 | `adaptive.cpp:39` and the `process` loops | LMS accepts `mu=inf`; one NaN poisons the filter permanently (`reset()` recovers it) | `LmsFilter(4, inf)` accepted | require finite `mu`; document |
| L24 | `features.cpp:147-148` | C++ `SpectrogramPlan` silently ignores a non-empty filter bank when `filters == 0` | output identical to a plain spectrogram | require an empty bank |
| L25 | `src/audio/resample.cpp:35,59` | `resample_poly` filter length overflows, and a one-at-a-time padding loop hangs for absurd ratios (C++ API) | `resample_filter(1.8e18, 1)` gives 9 taps; the call does not finish in 10 s | overflow checks; closed-form padding |
| L26 | `src/filters/fft_filter.cpp:16-19` | `next_smooth_size(SIZE_MAX)` loops forever; the function is dead code (only a test calls it) | no return within 5 s | remove it, or throw |
| L27 | `design.cpp:190,382,450`; `analysis.cpp:18`; `psd.cpp:30` | Only `fs > 0` is checked, so `fs=inf` gives NaN taps, poles and frequencies | `firwin(11, 0.2, fs=inf)` is all NaN | `isfinite(fs) && fs > 0` |
| L28 | `filter.cpp:126,208` | Normalising by a tiny `a0` overflows to inf after the finiteness check has passed | `lfilter([1], [1e-310, .5], ones(4))` gives `[inf nan nan nan]` | re-check finiteness after normalising |
| L29 | `batch.cpp:107,440`; `module.cpp:401`; `filter.py` | The SOS shape is not validated (only `size % 6`); arrays of shape (3,4) and transposed arrays are accepted | `sosfilt(np.ones((3, 4)), x)` runs | require shape (n, 6) |
| L30 | `convolution.py:54`; `spectral.py:45`; `filter.py:56,92` | Divergences from SciPy despite "follows SciPy": `valid` with `len(a) < len(b)` raises (SciPy swaps); a window array silently overrides `nperseg`; `butter(4.7)` is truncated; `noverlap=-1` gives a `TypeError` | probes in the filter review | swap; validate |
| L31 | `torch/transforms.py:226-230` | CUDA `irfft` with `n=1` returns 2 samples (bin 0 taken twice); the fake kernel says 1 | CUDA shape (2, 2) against (2, 1) on the CPU | special-case n = 1 |
| L32 | `torch/nn.py:96` (doc `:81`) | `LearnableFIR(symmetric=True, init="impulse")` with even M has two unit taps (DC gain 2), not an impulse | M = 32: taps at 15 and 16 | 0.5 at both centre taps; document |
| L33 | `torch/transforms.py:267-272,317-321`; `filters.py:99,170` | Fake kernels do not mirror the real kernels' checks or dtype; internal `fir_tap_grad` backward returns the wrong shape when x is longer than g | `istft` fake returns float64 where the real one is float32; `fir_tap_grad` shape error | mirror the checks; pad `grad_x` |

Further Low items, all V:

- **`mddsp.torch` layers.** `state_dict` does not store `sample_rate`,
  `f_min`, `f_max` (an fs = 8 kHz state loaded into a 16 kHz layer moves
  the centre from 1 to 2 kHz).
- **A tensor window overrides `nperseg`.** In `stft`/`welch` this happens
  silently.
- **`torch.func.grad`/`jacrev` raise** "must override setup_context" (an
  explicit error, undocumented).
- **Python plan cache** (`transforms.py:44-54`): `_real_plan` has two
  `lru_cache` decorators, and `fft()` and `FftPlan` use different cache
  keys, so the same plan is built twice.

## 4. Potential risks (not reproduced)

| ID | Sev. | Location | Risk | Why not reproduced | Fix |
|---|---|---|---|---|---|
| P1 | Low | `module.cpp:262-269` (graph), `:379-390` (filters), `batch.cpp:424-430` (`FilterBank`) | Stateful objects are mutated with the GIL released; concurrent use is a C++ data race (proven for the adaptive filters, M15) | no ThreadSanitizer on MSVC; 0 mismatches observed, because state is written back once | per-object lock or documented thread confinement |
| P2 | Medium | `cuda.cpp:383-423`; `module.cpp:212-223`; `cuda.cpp:399` | Host `execute` has no `DeviceGuard`, and the pool is hard-coded to device 0: wrong device or an illegal address on multi-GPU machines | one GPU | guard; per-device pool |
| P3 | Low | `cuda.cpp:412-422` | Pool allocations leak and the stream is left unsynchronised if a CUDA call throws mid-way | needs fault injection on the GPU | RAII guards |
| P4 | Low | `fir_kernels_avx2.cpp:25,88` | Masked loads touch up to 7 elements past `reversed_`, `buffer_`, `phases`, `padded`. Intel suppresses faults in masked lanes; whether AMD guarantees the same was not established from the AMD manual. ASan cannot see these accesses | no fault on Zen 4 | pad internal buffers by 7 elements |
| P5 | Low | `filter.cpp:110-131` | `SosFilter<float>` accepts sections that become unstable after rounding to float (`ellip(64, 1, 60, 0.3)`: the float32 sections fail `is_stable`) | no divergence within 2·10⁵ samples | check the rounded sections |
| P6 | Low | `src/CMakeLists.txt:37-51`; `filter.cpp:39-44` | A Windows ARM64 build with the Visual Studio generator (`-A ARM64`) probably fails to link: source selection uses `CMAKE_SYSTEM_PROCESSOR` (host value), so the NEON FIR file is not added while its stubs are compiled out | no cross-build attempted | select on the target architecture |
| P7 | Low | `graph.cpp:85,139,169,93` | `bit_ceil`, `block*16` and `k *= 2` overflow, or loop forever, for block sizes or `max_taps` above 2⁶³; division by a measured time of 0 | needs absurd sizes | cap the block size |
| P8 | Low | `ring_buffer.hpp:83-84` | "Lock-free" is not enforced (no `static_assert(is_always_lock_free)`) | 64-bit x86 only here | `static_assert` |
| P9 | Low | `batch.cpp:72-77` | Per-thread scratch never shrinks; with M1 every cached pool thread keeps its largest workspace | reasoning | shrink above a threshold |
| P10 | Low | `fft.cpp:182-189` | `automatic` never selects AVX-512; the choice rests on one Zen 4 measurement | no Intel or Zen 5 hardware | per-CPU choice or calibration |

## 5. Performance opportunities

All measured, except where noted.

| ID | Sev. | Location | Observation | Proposal |
|---|---|---|---|---|
| Q1 | Medium | `fft.cpp:73-155,368-381` | The mixed-radix FFT is entirely scalar (default for 48000 and 44100): 3¹⁰ points at 535 µs at every SIMD level, against 222 µs for 2¹⁶ with AVX2. Already acknowledged in the differentiable DSP report | SIMD radix-3/4/5 butterflies, keeping bit-identity |
| Q2 | Medium | `real_fft.cpp:85-101` | Odd-length `rfft` runs a full complex FFT: 29999 points take 1175 µs against 184 µs for 30000 | a real-input algorithm, or pack two real rows |
| Q3 | Medium | `thread_pool.cpp:81-86` | `parallel_for` wakes every worker regardless of the item count: `count = 2` costs 41 µs on a 24-thread pool against 0.4 µs on a 2-thread pool | wake min(workers, count − 1) participants |
| Q4 | Medium | `convolution.cpp:20-32,82-90` | Direct convolution is a scalar single-accumulator loop, 8× slower than the AVX2 FIR kernel on the same work (23.9 against 3.0 ms); the `auto` crossover was calibrated on it | reuse the FIR block kernel; recalibrate |
| Q5 | Low | `filter.cpp:214-229` | `lfilter(b, [1])` runs the scalar IIR recursion: 1975 ms against 96 ms for `fir_filter` at 4097 taps | dispatch to `FirFilter` when `a` has one coefficient |
| Q6 | Low | `fft.cpp:492-499,517-526` | Bluestein allocates and zero-fills per call (≈15 % at 65537 points); Python passes no workspace per row | thread-local workspace |
| Q7 | Low | `module.cpp:674-685`; `dct.cpp:90-93` | DCT binding uses the allocating overload (26.4 against 9.5 µs at 4096); `idct` has no workspace variant | workspace overloads |
| Q8 | Low | `psd.cpp:131-133` | `coherence` computes four real FFTs per segment where two suffice (code reading) | one pass |
| Q9 | Low | `module.cpp:777-813,852-862`; `batch.cpp:387-416` | The GIL is held during `yin`, `voice_activity`, `lpc`, `levinson`, `wiener_fir`, `resample_poly`, the spectral features and `power_to_db`; another thread advanced 0.1 ticks/ms during `pitch_yin` against ≈3500 during `sosfilt` | release the GIL |
| Q10 | Low | `torch/_ops.py:35-45` | Calls with any `requires_grad` input go through the dispatcher even under `no_grad()`, so every evaluation-mode forward of a learnable layer pays ≈18 µs (SUSPECTED, not timed) | allow the fast path when grad is disabled |
| Q11 | Low | `adaptive.cpp:171-257` | `KalmanFilter::predict`/`update` allocate ≈13 vectors per step (code reading, not measured) | preallocated scratch |
| Q12 | Low | `torch/filters.py` FFT tap gradient | Error scales with ‖g‖‖x‖: with a DC offset of 10⁴ the relative error is 7·10⁻⁶ against 2.6·10⁻⁸ for the direct sum | mention it in the accuracy statement; subtract the mean |

## 6. Incorrect or overstated earlier claims

Each claim below was checked against the code or by measurement. The items
from the differentiable DSP report were written by the same author as this audit.

| Where | Claim | Finding |
|---|---|---|
| `docs/performance/audit-report.md` #1; `adaptive.hpp:54-60` | The RLS trace bound "does not act under persistent excitation: bit-identical to the textbook recursion" | **False** for input RMS below ≈3·10⁻⁶ (defaults) or 10⁻⁴ (λ = 0.99, δ = 1); the filter does not converge (H3). It was tested only at unit variance |
| `audit-report.md` #8, line 239 | Elliptic order 80 "was returned unstable"; the test "failed on the old code as intended" | Not reproducible: order 80 is rejected by the order cap; the test does not reach the stability check (M19) |
| `audit-report.md` #3 | YIN edge interpolation fixed the lock to f_s/τ_min | The fix lets f0 exceed `fmax` and turn into octave errors above it (L20) |
| `README.md` (Clang row) | Clang 19 type-check of all sources with `-Wall -Wextra -Wconversion …`: "zero diagnostics" | **Stale**: 14 `-Wdouble-promotion` today (the flag was in the stated set), mostly in the PyTorch integration work–9 code; the binding files cannot be parsed by Clang at all |
| `README.md:38` | "Streaming FIR (direct, overlap-save)" under `mddsp.filter` | Overlap-save is reachable from Python only through `mddsp.graph` (M21) |
| `README.md:160` | Resampling "3–5× slower than SciPy" | Stale: 0.64–0.99× of SciPy's time in four measured ratios (not a defect; the README undersells) |
| `docs/guide/arrays.md` | GPU-resident arrays are "never copied to the host implicitly" | False for about 12 entry points (M9) |
| `docs/guide/arrays.md` | Tests compare bits "for every function below, every axis, layout and thread count" | Overstated: the FFT family, `istft`, `csd`, `coherence` and normalisation are missing; layouts are tested only for `sosfilt`; one thread count (3) |
| `docs/guide/arrays.md` | "Concurrent calls from several Python threads are safe" | Not for a shared stateful object (M15, P1) |
| `python/bindings/module.cpp:5-6` | The module "releases the GIL around computation" | Not for about 15 functions (Q9) |
| `python/mddsp/_layout.py` docstring | "The copy is never hidden" | `would_copy` returns False for strided inputs that `fft`/`rfft` do copy |
| `python/mddsp/graph.py:129-131` | `process_into` is the "allocation-free form" | 1121 bytes peak over 1000 calls; the binding builds vectors per call; and it can silently lose results (M10) |
| `docs/architecture/overview.md:66,75,94` | "Single backend (portable scalar C++) today"; graph and CUDA "no code yet" | Stale since the streaming and hardware acceleration work |
| `docs/guide/graph.md:37-39`; ADR-0015 §4; ADR-0016 | FIR method chosen from a "crossover table" | Replaced by fitted cost constants (`fir_cost_model.inc`) |
| ADR-0015 | "Cycles are rejected" | No such check exists; cycles are impossible by construction |
| `docs/mathematics/stft.md` §5; `docs/mathematics/real-fft.md:9` | Window and FFT lengths "must be powers of two" | Stale: any length works (ASan sweep over 1…300) |
| `docs/mathematics/simd-and-parallel-execution.md:192-193`; ADR-0012:44,72 | "NEON is not implemented" | NEON kernels exist (never run on ARM) |
| `docs/performance/cpu-and-cuda.md` §1 | Python `SimdLevel` as an API | It can only be queried; nothing accepts it; `simd_level()` reports avx2 for scalar mixed-radix plans (L10) |
| `docs/performance/execution-engine.md` | A row "FIR 64 taps (`lfilter`)" | The benchmark times `fir_filter`; mdDSP's `lfilter` on that filter is ≈5× slower (Q5) |
| `docs/api/cpp.md:60` | Invalid arguments throw `std::invalid_argument` | `bessel_i0` throws `std::domain_error` |
| `README.md` (adaptive row) | LMS/NLMS/RLS in float32 and float64 in C++ | The float32 instantiations have no test (they were checked in this audit and behave correctly) |
| `docs/guide/torch.md:235` | Componentwise error bound for convolution | Holds for `method="direct"` only (M18) |
| `python/mddsp/torch/_ops.py:14`; differentiable DSP report §2 | "Gradients are never silently dropped" | False for forward-mode AD (M12) and for `welch`/`csd`/`coherence` windows (M14) |
| `docs/differentiable-dsp-report.md` §8; `nn.py:239` | The filter-bank forward "reads [the broadcast input] without copying" | False: it copies the input F times (M20). (Written by this author) |
| `nn.py:73`; differentiable DSP report; CHANGELOG test description | Learnable-layer results do not depend on `workers` | False for coefficient gradients with 16 ≤ M < 64: the FFT/direct threshold depends on the thread count (difference up to 5.7·10⁻⁵ in float32). The test uses only M = 9. (Written by this author) |
| `docs/differentiable-dsp-report.md` §5 | One 48000-point rfft on one thread is "3.0× faster than `torch.fft.rfft`" | The number reproduces, but it measures PyTorch's ≈0.5 ms per-call overhead. Per row of computation mdDSP is ≈4× slower (7.9 against 2.0 ms for 32 rows). Misleading as worded. (Written by this author) |
| `python/mddsp/torch/__init__.py:14-23`; `interoperability.py:95` | "CUDA: fft, ifft, rfft only"; "no backward pass yet (planned for the differentiable DSP work)" | Stale after the differentiable DSP work |
| `nn.py:180` | Band-pass edges "strictly inside (f_min, f_max)" | Up to rounding: violations of 1.1·10⁻¹³ Hz (float64) and 2·10⁻⁶ Hz (float32) at saturated logits |
| `nn.py:81` | `init="impulse"` is the identity up to a delay | Not for even M with `symmetric=True` (L32) |

## 7. Test quality

The FFT and gradient tests are strong:

- a-priori error bounds rather than loose tolerances;
- lengths 1…300;
- SIMD bit-identity at every level;
- adjoint identities and `gradcheck` against independent references.

The weaknesses are elsewhere. Unless noted, every item was verified by
reading the tests and running the missing case.

| ID | Sev. | Problem |
|---|---|---|
| T1 | Medium | **CI would not run the PyTorch layer.** The Python CI job installs `.[test]` (pytest, SciPy, mpmath), which has no torch, so all 235 torch-dependent tests (26 % of the suite) are skipped by `importorskip`. CUDA is off in every CI job. CI has never run in any case |
| T2 | Medium | The regression test for unstable elliptic designs passes without reaching the check it guards (M19) |
| T3 | Medium | No test passes invalid sizes that crash: `hop=0`, `n_fft=0`, `workers` > 4096, sentinel node ids, small `max_log2_points` (H1, H2, M2, M5) |
| T4 | Medium | The RLS tests use only unit-variance input, so the scale dependence (H3) is invisible. The float32 adaptive filters have no tests |
| T5 | Low | `Graph.FirMethodChoiceFollowsTheBuiltinCostModel` is tautological: it recomputes the same formula. No C++ test for `FftCostModel`; the Python test checks only a round trip |
| T6 | Low | `Graph.ProcessDoesNotAllocate` runs only in MSVC Debug, so the "process never allocates" claim is unchecked in Release and on GCC |
| T7 | Low | The graph fuzz test compares with SciPy at 10⁻⁹ rather than bit-exactly; it never toggles fusion, never reaches the 16-operation limit, never tests `process_into` |
| T8 | Low | The two-thread SPSC test runs only on x86 (total store order), where it cannot detect a wrong acquire/release order |
| T9 | Low | No CUDA tests with conjugate or negative views (H4); no forward-AD test (M12); no default-device or TorchFunctionMode test (M13); the CUDA backward test compares with mdDSP's own CPU result |
| T10 | Low | Workers independence is tested only at M = 9; the linear-phase test only with `init="random"`; extreme band-pass parameters only for α = −β |
| T11 | Low | No ISTFT test with a modified STFT (M6) or a mismatched window (M7); no workspace-overlap rejection tests for `RealFftPlan`, `Stft`, `analytic_signal` |
| T12 | Low | No spectral scale-invariance test (M8); no odd `nperseg` in the Python spectral tests (odd lengths were checked here and match SciPy) |
| T13 | Low | The convolution error-bound test pins `method="direct"`, so the default path is unverified (M18) |
| T14 | Low | LFCC values are checked only for shape; the Kalman state is never compared with a reference (both were checked here and are correct) |
| T15 | Low | The torch example tests use loose thresholds on easy tasks (accuracy > 0.6, AUC > 0.7) |
| T16 | Low | `opcheck` covers 5 of the 16 registered ops (all 16 pass when run) |

## 8. What actually executes

**Evidence:** timings at different SIMD levels, disassembly of the object
files (only `kernels_avx2.obj`, `kernels_avx512.obj` and
`fir_kernels_avx2.obj` contain ymm/zmm code), binding signatures, and
Python call tracing.

**Transforms**

| Public path | Power of two | Mixed radix (factors ≤ 13) | Prime (Bluestein) |
|---|---|---|---|
| C++ `FftPlan` default / Python `fft`, `ifft`, `FftPlan` | AVX2 butterflies; permutation and scaling scalar | **scalar** (but `simd_level()` says avx2) | scalar chirp; inner FFT AVX2 |
| C++ `FftPlan(n, t, avx512)` | AVX-512 for the wide stages | scalar | inner FFT AVX-512 |
| `rfft`/`irfft`, even N | half-length complex FFT as above; separation pass scalar | scalar | inner AVX2 |
| `rfft`/`irfft`, odd N | — | full complex FFT, scalar | Bluestein, inner AVX2 |
| `stft`/`istft`, `dct`, `hilbert` | through the real or complex FFT as above; windowing and overlap-add scalar | same | same |
| `dft`, `goertzel` | scalar O(N²) / O(N) | — | — |
| `backend="cuda"` | GPU, bit-identical to the CPU up to 2²² | rejected | rejected |

**Filters and spectral estimation**

| Public path | Kernel |
|---|---|
| `fir_filter`, `FirFilter`, `FilterBank`, torch FIR forward | AVX2 direct form (no AVX-512 FIR kernel; `FirFilter(avx512)` runs AVX2); never FFT |
| `lfilter` (including FIR coefficients) | scalar transposed direct form II |
| `sosfilt` and the design helpers | scalar, sections kept in registers |
| `convolve`/`correlate` direct | scalar single accumulator |
| `convolve`/`correlate` FFT | real FFT (SIMD where the FFT is) |
| `resample_poly` | AVX2 dot products |
| streaming `Resampler` | scalar |
| `welch`, `csd`, `coherence` | real FFT plus scalar double accumulation |
| `FftFirFilter` (overlap-save) | real FFT; reachable from Python only through `mddsp.graph` |

**PyTorch**

| Public op | CPU | CUDA |
|---|---|---|
| fft family | native kernels; real input promoted through a NumPy copy | native kernels on PyTorch's stream; device copies for `movedim`, promotion, the `rfft` narrowing and the `irfft` Hermitian extension; no host copy |
| stft, istft, fir, convolve, filters, spectral, features | native `rows_*` kernels | `NotImplementedError` (explicit) |
| `normalize_peak` | NumPy `max(abs)` + `torch.mul`; no mdDSP kernel | `NotImplementedError` |
| nn layers | taps by torch ops; filtering native | `.to("cuda")` fails with a device-mismatch error |

**No silent CPU fallback for CUDA data exists.** Requests for CUDA without a
device raise, and CUDA tensors are rejected by every CPU-only op. The silent
host copies of M9 concern GPU arrays from *other* producers, not CUDA
execution. `CUDA_OPERATORS` is accurate.

## 9. Checked and found correct

- **FFT accuracy.** Against a long-double reference for 20 sizes from 1 to
  1048577 (primes, 13⁴, 3·2¹⁷): error ≤ 0.77·ε·log₂N in both precisions.
- **SIMD and threads.**
  - Bit-identity scalar = AVX2 = AVX-512 for every power of two up to 2¹⁶,
    both traversals and directions.
  - Pool = serial; CPU = CUDA up to 2²².
  - CPU dispatch checks OSXSAVE/XGETBV.
  - No FMA instructions in any vector object (MSVC and GCC).
- **Transforms against SciPy and NumPy.**
  - Real FFT (odd and even sizes, N = 1, 2, all norms).
  - DCT-II/III for N = 1…1000 (≤ 4.6·10⁻¹⁶).
  - `hilbert`, `goertzel`.
- **AddressSanitizer sweeps with no reports:**
  - every transform path for N = 1…300;
  - FIR with 1–40 taps and lengths 0–600 at every SIMD level, in place and
    out of place;
  - convolution, resampling, Welch/CSD/coherence with every overlap;
  - 2016 spectrogram and cepstral plan configurations;
  - the float32 adaptive filters;
  - graph fuzzing: 400 seeds, up to 65 nodes, bit-exact against node-by-node
    evaluation.
- **Filter design and filtering against SciPy.**
  - Butterworth, Chebyshev I/II, elliptic: orders 1–20, all band types,
    edges at 10⁻³ and 0.995 (≤ 4.2·10⁻⁹).
  - Extreme elliptic ripple and attenuation.
  - `firwin` exactly, for 1–255 taps.
  - `sosfilt`/`lfilter` with 0 difference; streaming bit-identical to one
    call.
- **Spectral estimation and resampling against SciPy.**
  - Welch/CSD/coherence with odd and even `nperseg`, every detrend, scaling
    and window.
  - `resample_poly` in 72 combinations (≤ 10⁻¹²).
  - Windows, generators, polynomial roots.
- **Audio features.**
  - Mel (HTK, Slaney), mel/linear banks, spectrogram, MFCC, LFCC against
    explicit references (≤ 10⁻¹⁵).
  - `power_to_db` for `ref > 0`.
  - float32 against float64.
- **Adaptive filtering.**
  - LMS/NLMS/RLS against NumPy recursions (≤ 1.3·10⁻¹⁵).
  - float32 RLS over 10⁶ samples, stable.
  - Kalman against NumPy (8.8·10⁻¹⁴); ill-conditioned runs stay symmetric
    and PSD; a singular S raises without changing the state.
  - Levinson against `solve_toeplitz`.
- **PyTorch gradients.**
  - Every differentiable op against pure-torch autograd: n = 1…97, all
    norms and dims, non-contiguous inputs, complex DC/Nyquist,
    `irfft` truncation and padding, per-channel FIR, every convolution mode
    including the FFT tap-gradient path (≤ 5.8·10⁻¹⁶).
  - `gradgradcheck`.
  - `torch.compile(aot_eager, fullgraph)`.
  - `opcheck` on all 16 ops.
  - In-place mutation after the forward is detected.
- **Core and bindings.**
  - `RowView` overflow and overlap rules, `AlignedAllocator`, and the
    acquire/release order of the SPSC ring buffer.
  - Thread-pool publication and generations; nested calls do not deadlock.
  - Result-array lifetime through capsules; inputs kept alive while the GIL
    is released; raw DLPack capsules rejected.
  - Partial in/out overlap rejected on the CPU paths.
  - Exceptions from pool workers propagate.

## 10. Not checked

- **Linux, macOS, AArch64/NEON, Windows ARM64:** no hardware or toolchain.
  CI has never run.
- **Data races under a race detector:** no ThreadSanitizer for MSVC or
  MinGW. M15 was shown empirically; P1 rests on reasoning.
- **CUDA Compute Sanitizer:** needs an administrator-only debugger setting.
  Multi-GPU (P2): one GPU.
- **Real JAX/TensorFlow GPU arrays** (M9 used a mock). torch.jit and
  TorchScript were not checked.
- **The binding sources under Clang static analysis:** they do not parse.
- **Behaviour at sizes near 2³¹–2⁶³:** not run, to protect a shared
  machine (L8, P7).
- **Performance claims in the README and earlier reports:** not re-measured
  under idle conditions, beyond the items above.
- **librosa:** not installed; its conventions were compared through its
  documented formulas.

## 11. Fix plan for High and crash-class Medium problems

In order. Each step is small and local, and each needs a test that fails
before the fix. Re-run the full baseline of §1 after every step.

| Order | Problems | Work | Done when |
|---|---|---|---|
| 1 | H2, M5, M2 | Validate before dividing or shifting: `frame_count` (hop, n_fft), `calibrate` (`max_log2_points`), the FFT parallel `piece` | each reproduction raises `ValueError`; new pytest and gtest cases |
| 2 | H1 | Validate every graph operand, including the sentinel | the reproduction raises; ASan clean; new case in `Graph.RejectsInvalidUse` |
| 3 | M1, M3 (with M2) | Clamp `workers` to the hardware threads in one shared helper; one pool with per-call participation; exception-safe `ThreadPool` constructor | the thread count is bounded in the M1 reproduction; the fault-injected constructor never terminates |
| 4 | H4 | `resolve_conj()`/`resolve_neg()` in the CUDA kernels of `mddsp.torch` | CUDA tests with `conj()` and negative views match `torch.fft` |
| 5 | H3 | Scale-invariant RLS protection (or an explicit `max_trace` parameter, ∞ by default); correct the header, the math document and the earlier audit report | the low-level RLS tests match the NumPy recursion; the silence and pure-tone tests still pass |
| 6 | M12, M14, M13 | Raise on forward-mode AD (or JVPs for the linear ops); stop detaching windows in the torch spectral ops; disable the fast path under TorchFunctionModes | the reproductions raise or match |
| 7 | M10, M9, M15, M16, M17 | Strict output checks in `process_into`; one `as_array` helper for every entry point; per-object locks (or documented confinement) for stateful objects; checked Kalman matrices with read-only getters | the reproductions raise; ASan clean |
| 8 | M6, M7, M8 | Relative ISTFT threshold, plus a NOLA warning; window-length validation; coherence formed in double | the perturbed-STFT, mismatch and scale-invariance tests pass |
| 9 | T1 | Install torch in a CI job (CPU wheels), so the 235 torch tests run | CI log shows them executed, not skipped |
| 10 | §6 | Correct every incorrect or stale claim listed in §6, including those in the differentiable DSP report | each listed sentence changed or removed |

M4 and M11 follow the same pattern (exception-safe `compile`; a private
CUDA pool) and can be scheduled after step 8. The performance items in §5
are left to future optimization work. Q1 and Q2 are already planned there.

## 12. Fix status

All ten steps of the fix plan (§11), and M4 and M11, were carried out
after the audit, at the maintainer's request, on 2026-12-16. Each fix has a test
or a program that failed (or killed the interpreter) on the audited code;
the failing-first run is recorded below. M18–M21, L1–L33 and the four
further Low items were closed in the numerical accuracy review: see §3.2 of
[phase9-numerical-validation.md](numerical-accuracy.md). Still open:
the potential risks of §4 and the performance items of §5.

| Problem | Change | Test | Before the fix | After |
|---|---|---|---|---|
| H2 | `audio::frame_count` throws `std::invalid_argument` for `hop == 0` or `n_fft == 0` (`src/audio/features.cpp`); Python receives `ValueError` | `test_spectrogram_family_rejects_zero_hop_and_zero_n_fft`, `test_torch_spectrogram_family_rejects_zero_hop` (12 cases with hop 0); gtest `Audio.FrameCountRejectsZeroHopAndZeroLength` | 8 hop-0 cases: interpreter exit code 127 | raise `ValueError` |
| M5 | `FftCostModel::calibrate` requires 6 ≤ `max_log2_points` ≤ 28; `interpolate` returns "no data" for an empty table (`src/tuning/fft_cost_model.cpp`) | `test_calibrate_rejects_max_log2_points_outside_the_grid` (0, 4, 5, 29, 64); `test_calibrate_at_the_smallest_grid_round_trips_and_chooses` | 0, 4, 5, 29 accepted (29 ran a 47 s calibration on 2^29-point buffers); 64 already raised | all five raise `ValueError` |
| M2 | piece size `max(16, …)` in the threaded FFT (`src/transforms/fft.cpp`) | gtest `ThreadPool.ParallelFftWithMorePiecesThanValuesMatchesSerial` (pool of 4097 threads, N = 2^15, bit-identical to serial); `test_workers_beyond_the_hardware_threads_runs_and_matches_one_thread` | exit code 127 | bit-identical to one thread |
| H1 | `Graph::Impl::add` checks every operand the node reads, with no exemption for the marker (`src/graph/graph.cpp`) | marker cases in gtest `Graph.RejectsInvalidUse` (gain, fir, sum, product, mix, output); `test_graph_rejects_the_internal_marker_as_a_node_id` (5 cases) | accepted; `compile()` then wrote out of bounds or computed `x + x` | raise `ValueError` / `std::invalid_argument` |
| M1 | one `workers` helper (`_layout.workers`): integers only, capped at the hardware threads; every torch module uses it. The binding's pool cache is bounded: at most 2 × hardware threads in cached pools, least recently used dropped first, a dropped pool lives until its running call returns (`python/bindings/module.cpp`) | `test_distinct_workers_values_do_not_accumulate_thread_pools` (workers 2..16 and 300: thread count ≤ start + 2 × hardware threads); `test_workers_must_be_an_integer` | the thread-count and integer tests failed | pass |
| M3 | `ThreadPool` constructor stops and joins the started workers, then rethrows (`src/core/thread_pool.cpp`) | the audit's fault-injection program (`operator new` failing at allocation k), rebuilt against the fixed library | k = 3: `std::terminate` | k = 1…8: "caught bad_alloc cleanly"; k ≥ 9: constructed |
| H4 | `resolve_conj()`/`resolve_neg()` before taking the device pointer (`python/mddsp/torch/transforms.py`) | `test_cuda_fft_honours_lazy_conjugate_and_negative_views` (fft/ifft × conj/neg); `test_cuda_rfft_and_irfft_of_negative_views` | the four fft/ifft cases failed; rfft/irfft already passed (their inputs are copied) | pass |
| H3 | The trace bound is relative to the input: `1e6·K / min(δ, E_peak)`, with `E_n = λE_{n−1} + x_n²` and `E_peak` its maximum since `reset()` (δ alone before any non-zero input; capped at √max_T / K). It never acts on a stationary input of any level and still stops windup (`src/adaptive/adaptive.cpp`; header, `docs/mathematics/adaptive-filters.md` and the earlier audit report corrected) | `test_rls_is_unchanged_under_persistent_excitation_at_low_level` (RMS 10⁻⁶, 10⁻⁸ × (λ, δ) = (0.98, 10⁻²), (0.99, 1): errors and weights bit-identical to the textbook recursion); `test_rls_survives_silence_after_a_quiet_input`; gtest `Adaptive.RlsConvergesForQuietInputs` (float32 and float64, RMS 1, 10⁻³, 10⁻⁶, 10⁻⁸) | the 4 Python low-level cases and the quiet-silence case failed; gtest: 7 failures, misalignment −4.6 to −0.0004 dB | pass; the existing silence, pure-tone and unit-level exact tests still pass |
| M12 | `Operator.__call__` raises `RuntimeError` when an argument carries a forward-mode tangent (`torch.autograd.forward_ad` dual level with a tangent) or a functorch Jvp transform is active (`python/mddsp/torch/_ops.py`). JVPs were not implemented: `custom_op` offers no forward-mode registration. Module docstring corrected ("Gradients are never silently dropped" was false for forward mode) | `test_jvp_raises_instead_of_returning_a_zero_tangent`; `test_forward_ad_dual_tensors_raise` (fft, rfft, fir_filter, lowpass); `test_reverse_mode_and_vmap_still_work` (guard) | all five forward-mode cases failed (no error) | raise |
| M13 | `_plain_eager` is False while a TorchFunctionMode is active; the CPU kernels' result allocations (`empty_result`, the tap-gradient kernel, the frequency axis) pass `device="cpu"`; three tensors built in `nn.py` forward passes use the parameters' device | `test_a_torch_function_mode_sees_the_operator`; `test_cpu_operators_under_a_cuda_default_device` (fft, fir_filter, lowpass, welch under `with torch.device("cuda")`) | the logging mode saw no mddsp op; with the audited fast path and allocations: "expected a CPU tensor, got one on cuda:0". Each half of the fix alone makes the device test pass | pass |
| M14 | `_window` in `mddsp.torch.spectral` applies `no_gradient` and `require_cpu` to a tensor window before converting it | `test_spectral_estimates_do_not_detach_a_window_that_requires_grad` (welch, csd, coherence); `test_spectral_estimates_reject_a_cuda_window` | no error; output `grad_fn` None; CUDA window copied | `RuntimeError` / `NotImplementedError` |

Found while fixing M12: `torch.func.grad`, `vjp` and `jacrev` do not work
with any `mddsp.torch` operator in PyTorch 2.11. PyTorch raises "In order
to use an autograd.Function with functorch transforms … it must override the
setup_context staticmethod" from the `autograd.Function` it generates for
`custom_op`. It is an error, not a silent failure, and it is now documented
in `docs/guide/torch.md`; supporting it would need a different registration
(an explicit `autograd.Function` with `setup_context`). `torch.func.vmap`
works through PyTorch's per-sample fallback.

| Problem | Change | Test | Before the fix | After |
|---|---|---|---|---|
| M10 | `Graph.process_into` checks each output (NumPy array, exact dtype in native byte order, C-contiguous, writeable) before calling the binding; docstring no longer claims "allocation-free" | `test_graph_process_into_rejects_outputs_it_cannot_write` (byte-swapped, list); the float64 and strided cases already raised; `test_graph_process_into_writes_a_valid_output` | byte-swapped and list outputs: returned normally, output unchanged | `TypeError` |
| M9 | `_layout.asarray`/`ascontiguousarray` (DLPack device check, then NumPy) replace every `np.asarray`/`np.ascontiguousarray` on arguments in `adaptive`, `audio`, `convolution`, `filter`, `graph`, `spectral`, `transforms`, `windows` and `_common.real_1d` | `test_gpu_resident_inputs_are_never_copied_to_the_host` (13 entry points with a mock CUDA DLPack producer that counts `__array__` calls) | 13 of 13 copied through `__array__` | `TypeError`, 0 copies |
| M15 | `_layout.Exclusive`: a per-object non-blocking lock in the Python wrappers of `LmsFilter`, `NlmsFilter`, `RlsFilter`, `FirFilter`, `SosFilter`, `IirFilter` and `Graph`; a second thread entering raises `RuntimeError` | `test_concurrent_use_of_one_rls_filter_raises_instead_of_corrupting_it`; `test_concurrent_use_of_one_streaming_filter_is_detected` (3 cases); `test_one_filter_per_thread_is_unaffected` | RLS: failed (non-finite weights); the streaming cases passed (no corruption had been observed there, §4 P1) | finite weights, clean errors |
| M16 | `KalmanFilter::check_sizes` at the start of `predict` and `update` (`src/adaptive/adaptive.cpp`) | gtest `Adaptive.KalmanRejectsWronglySizedMatrices` (each of F, H, Q, R, x, P); `test_kalman_rejects_wrongly_sized_matrices_from_the_extension` | the audit's ASan `container-overflow` reproduction; the gtest was not run on the audited code | `std::invalid_argument` / `ValueError` |
| M17 | `KalmanFilter` getters return read-only arrays | `test_kalman_element_assignment_is_not_lost_silently` | assignment to the copy was accepted and lost | `ValueError`; whole-matrix assignment works |
| M6 | `Stft::synthesize` sets samples whose window energy is at most `nola_threshold` (10⁻¹⁰) times the largest to 0; `satisfies_nola` uses the same threshold; Python `istft` warns when NOLA fails | `test_istft_of_a_perturbed_stft_is_bounded_at_the_edges` (Cauchy–Schwarz bound of the weighted overlap-add, per sample); `test_istft_of_an_unmodified_stft_is_exact_where_recoverable`; `test_istft_warns_when_nola_fails` | edge samples under w² ≈ 10⁻¹¹ not zero and far above the bound; no warning | pass |
| M7 | NumPy and torch `istft` reject a window whose length differs from the frame length, and a hop outside [1, N] | `test_istft_rejects_a_window_of_another_length`; torch variant | 11 samples returned, no error | `ValueError` |
| M8 | The averaged spectra, products and the coherence ratio are formed in double; only results are rounded to T (`src/spectral/psd.cpp`). float32 `welch`/`csd` change in the last bits | `test_float32_coherence_does_not_depend_on_the_scale` (inputs scaled by 2⁻⁵⁰, 2⁻⁴⁰, 2⁴⁰, 2⁵⁰: bit-identical to scale 1, and within 10⁻⁵ of float64) | all four failed | pass |
| M4 | `Graph::compile` clears the schedule, filters, buffers and counters at entry | fault-injection program (allocation k failing inside `compile()`, then a retry), against the library before and after | 13 of 23 retries wrong | 0 of 23 |
| M11 | Host-path transforms allocate from mdDSP's own pool per device (`cudaMemPoolCreate`, release threshold 64 MiB); `cuda::host_path_cached_bytes()`, `cuda::release_host_path_cache()`, Python `backends.cuda_cached_memory()`/`cuda_release_memory()`; the default pool is no longer modified | `test_cuda_host_path_memory_is_bounded_and_releasable` (cached ≤ 64 MiB after 8 × 2²⁰ complex128; 0 after release; default pool threshold still 0, read through the CUDA runtime) | default pool threshold changed from 0 to 2⁶⁴−1 by the first call; 368 MiB retained | device memory +48 MiB after the large call, −16 MiB after release (`nvidia-smi`, whole device) |
| T1 | CI job `python-torch` (Ubuntu, Windows): PyTorch CPU wheels, the whole Python suite, failure if any torch test is skipped for want of PyTorch | — | the `python` job installs no PyTorch | **not run**: CI has never executed (no remote) |
| §6 | Every claim in §6 corrected in place (README, guides, docstrings, `module.cpp`) or annotated "Correction, the architecture review audit" in historical reports and ADRs (earlier audit report, the CPU and CUDA acceleration work, 5 and 9 reports, ADR-0012, ADR-0015, overview) | Sphinx `-W` | — | — |

M4 and M3 have no automated test: replacing the global `operator new` in
the unit test binary would affect every other test. The fault-injection
programs are the verification.

The new Python file has 83 tests. 64 failed or killed the interpreter on the
audited code. 19 passed there and are kept as guards: n_fft = 0, which was
already rejected; `max_log2_points = 64`; the smallest valid calibration;
NumPy-integer `workers`; the CUDA rfft/irfft views; reverse mode and `vmap`
after the M12 change; two `process_into` outputs the binding already
rejected; the valid `process_into`; the three streaming-filter concurrency
cases and one filter per thread; the Kalman extension check (run with the
fixed C++ only); the exact unmodified ISTFT; the M11 test, which uses the new
API (its failing-first evidence is the default-pool threshold, measured
separately). Failing-first runs for step 7 used the Python sources of the
review ZIP (the audited code) with the current extension module.

Behaviour changes for callers:

- `workers` larger than the hardware threads now runs with the hardware
  threads (it used to start that many threads);
- non-integer `workers` raises `TypeError` (it used to be truncated);
- `tuning.calibrate(max_log2_points=…)` outside [6, 28] raises `ValueError`;
- forward-mode AD on any `mddsp.torch` operator raises instead of
  returning a zero or missing tangent;
- `welch`, `csd` and `coherence` raise for a window that requires grad or
  lives on CUDA;
- `RlsFilter` now converges for quiet inputs. For inputs louder than δ the
  bound is the old one, so results there are unchanged.

Two first drafts of the H3 tests were wrong, not the code: with λ = 0.999
(gtest) and with δ = 1 over 3000 samples (pytest) the textbook recursion
itself keeps a regularisation bias of about δλⁿ(1−λ)/σ², so absolute
convergence thresholds failed even though mdDSP matched the reference
exactly. The tests now use parameters where that bias is negligible, and
the pytest case checks bit-identity with the reference in every case.

Regression after all fixes (2026-12-16, 20:09–20:11):

| Build | Warnings | Tests |
|---|---|---|
| MSVC 19.44 Release (CUDA, Python, warnings as errors) | 0 | 232: 231 passed, 1 skipped |
| MSVC Debug | 0 | 234: 233 passed, 1 skipped |
| MSVC ASan | 0 | 232: 231 passed, 1 skipped; no ASan report |
| GCC 14.2 (MinGW, Windows) Release | 0 | 232: 224 passed, 8 skipped (CUDA) |
| pytest (`tests/python`, `tests/numerical`, Release build) | — | 991 passed, 2 skipped |

The skipped tests are those of the baseline (§1). Four gtest cases are new
(the totals were 228 and 230); pytest grew by 88 tests (903 → 991: 83 in
`test_audit_phase9_fixes.py`, 5 RLS cases in `test_audit_regressions.py`).
Linux, macOS and ThreadSanitizer remain unverified (§10).
