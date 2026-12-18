# Performance validation

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-16. Starting point: the end of the memory-safety review
([memory safety](memory-safety.md)).

**Machine.**

| Component | Value |
|---|---|
| CPU | AMD Ryzen 9 7900 (12 cores / 24 threads, AVX2 and AVX-512) |
| GPU | NVIDIA RTX 5070 |
| OS | Windows 11 x64 |
| Compilers | MSVC 19.44, nvcc 13.5.79 |
| Python | 3.12.10 |
| Libraries | NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128 |

**Conditions.** Most measurements in §3–§8 were taken while the research and API validation
research re-validation trained models on 6 CPU threads in another process.

- **Single-thread comparisons:** interleaved, so a load change affects every
  competitor alike. Ratios are reliable to roughly ±10 %; absolute times are
  not.
- **Multi-thread rows:** they compete with that process for cores. Read them
  as relative.
- **Idle-machine runs:** the regression suite (§9) and the interleaved FIR
  crossover re-run (§5) ran after it finished.

Ratios below are mdDSP's time divided by the reference's time: below 1
means mdDSP is faster.

## 1. Summary

| # | Finding | Action |
|---|---|---|
| P1 | `fir_filter(method="auto")` used the generic convolution cost model, which prices a scalar direct method, not the SIMD FIR kernel. It chose the FFT from 127 taps, up to 4.3× slower than direct | **Fixed:** fixed threshold of 640 taps, the measured crossover (§5) |
| P2 | The torch FIR coefficient gradient with several threads used the direct kernel up to 63 taps even for 1–3 signal rows, where it cannot parallelise: up to 2.5× slower | **Fixed:** threshold 16 taps when there are fewer than 4 rows (§5) |
| P3 | Benchmark methodology: 20 issues, 3 of them able to change a published conclusion (§2) | Scripts fixed where it affects the differentiable DSP work decisions. Published claims relabelled (README, by the docs pass of 9.6). The rest documented |
| P4 | CUDA rfft/irfft is 2.3–4.5× slower than cuFFT and peaks at 3× its memory. The native kernels compute a full-size complex transform of the real input | **Deferred (future optimization work):** a half-size packing built from PyTorch element-wise operations was implemented, verified and measured. It was slower for 4 of 5 shapes and did not lower the peak, so it was removed (§4). A native real-input CUDA kernel is the fix |
| P5 | Mixed-radix and odd-length FFTs are 1.3–2.0× SciPy's time (rfft of 3^9: 3.8×). Mixed-radix butterflies are scalar, and odd real lengths run a full complex transform | **Deferred (future optimization work):** SIMD mixed-radix kernels and an odd-length real-FFT algorithm are new kernels, outside a stabilization phase (§3) |
| P6 | `mddsp.torch` call overhead: about 15 µs (dispatch) plus about 55 µs when autograd records the call | **Documented.** It matters only below about 4096 samples per call (§7) |
| — | STFT/ISTFT memory: mdDSP saves only what the requested gradients need | No defect (§6) |
| — | LearnableFilterBank backward | Fixed in 9.3 (S3), measured there |

## 2. Benchmark methodology audit

An independent read-only review covered:

- every C++ benchmark (`benchmarks/*.cpp`);
- every Python benchmark script (`benchmarks/python/*.py`);
- the stored results.

For each program it recorded:

- the timer and GPU synchronisation;
- warm-up and repetitions;
- the statistic reported;
- whether competitors are interleaved or run back to back;
- the thread budget of each side;
- dead-code guards;
- what the timed region contains;
- the metadata stored with the results.

**What is sound.**

- **Dead code:** the C++ timings call into a separately compiled library
  (no LTO), so dead-code elimination is not a risk.
- **Interleaving:** most Python comparisons are interleaved.
- **GPU timing:** CUDA timings use events on the stream, or synchronise
  before the timer stops.

**Issues that can change a published conclusion (High).**

| # | Issue | Affected claim | Status |
|---|---|---|---|
| M1 | "Preplanned" comparisons time mdDSP with `out=` (no output allocation) against SciPy allocating its result (`compare_fft.py`, `compare_phase2.py`, `compare_phase3.py`, `compare_audit.py`) | README: "Preplanned complex FFT vs scipy.fft 0.3–0.8×". The allocation-matched comparison in the CPU and CUDA report gives 0.61–0.93× | README row relabelled "without output allocation", with the matched range (9.6) |
| M2 | "Multi-thread" comparisons gave PyTorch 12 threads (its default) and mdDSP 24 (`workers=-1`) in the PyTorch and differentiable DSP torch benchmarks; the memory-safety review FilterBank gave PyTorch 6 | the PyTorch integration work "mt" tables; the differentiable DSP work "gap to PyTorch 1.3–2.7×" | Documented here and in the 9.3 report. New scripts (`regression_suite.py`, `phase94_*`) give both sides the same budget |
| M3 | `phase9_tapgrad_methods.py` never restored PyTorch's thread count: after the first 1-thread pass its "all threads" rows ran PyTorch's operations on one thread | The tap-gradient threshold "64 taps with several threads" (differentiable DSP report) | **Fixed** in the script. The threshold was re-derived from `phase94_fir_crossover.py`, which sets the thread count per pass: 64 still holds for ≥ 4 rows, and 16 applies below that (P2) |

**Issues that add unreported noise or bias (Medium).**

- **Single runs.** Most C++ comparisons are single runs, back to back, and
  report the minimum with no dispersion.
  - Examples: the AVX-512 vs AVX2 decision; the FIR crossover table
    `fir_crossover.inc`; the FFT cost-model regret.
  - The latest stored run of the cost model gives regret 1.036 / 1.094
    against best fixed strategies of 1.737 / 1.366. The README range
    1.05–1.10 vs 1.28–1.39 is therefore not reproduced exactly, though the
    model still wins.
- **the execution-engine work latency.** The latency sections have no warm-up, which inflates
  the max column.
- **GPU clock warm-up** is missing in some sections.
- **the batch-processing work streaming baseline.** It allocated a new output per channel,
  where the new path uses `out=`.
- **the batch-processing work SciPy correlate.** It did a 2-D transform.
- **the differentiable DSP work rfft before/after.** It is labelled "at equal thread counts" but
  compares a 1-thread old path with a 24-thread new one.
- **FIR crossover order.** `phase94_fir_crossover.py` ran the two methods
  back to back although its docstring said interleaved.
  - **Fixed:** it now alternates blocks of 5 calls and records its
    environment and the rule in force.
  - The first run is kept as `phase94_fir_crossover_sequential.json`.
- **Metadata.** None of the results records the source revision (the
  repository has no commits). Several JSON files lacked the mdDSP version.
  The two CUDA rfft files had no generating script.
  - **Fixed** for the performance validation files: `environment()` from
    `regression_suite.py`, and `benchmarks/python/phase94_cuda_rfft.py`.

**Low.**

- `run_all.py` does not run the audit, the batch-processing work and PyTorch and differentiable DSP benchmarks.
- Stale docstrings (`compare_fft.py` says `mddsp.fft` plans on every
  call).
- p99 is taken over as few as 7 rounds in `phase7_benchmark.py`.

**Rules for new measurements (applied in §3–§9).**

- Competitors run interleaved.
- Both sides get the same thread budget.
- Report the median plus a dispersion measure: MAD, CV, or p95/p99.
- Store the environment with the data.
- Compare outputs, so a fast but wrong path cannot pass.

The regression suite (§9) implements all five.

## 3. RFFT and mixed-radix FFT (CPU)

**Setup.**

- Script: `benchmarks/python/phase94_fft_lengths.py`.
- Data: `docs/performance/data/phase94_fft_lengths.json`.
- Input: 8 rows, float64 / complex128, one thread, median of 21 interleaved
  rounds.
- Every implementation allocates its output.
- The last column is the relative error against SciPy.

| Transform | Length | mdDSP (ms) | NumPy (ms) | SciPy (ms) | mdDSP / SciPy | max rel. error |
|---|---|---|---|---|---|---|
| rfft | 4096 (2^12) | 0.071 | 0.092 | 0.054 | 1.31 | 3.4e-16 |
| fft | 4096 | 0.093 | 0.246 | 0.093 | 1.00 | 4.1e-16 |
| rfft | 65536 (2^16) | 2.587 | 2.834 | 2.755 | 0.94 | 4.9e-16 |
| fft | 65536 | 6.892 | 9.195 | 6.451 | 1.07 | 4.6e-16 |
| rfft | 48000 (2^7·3·5^3) | 2.812 | 1.890 | 2.161 | 1.30 | 6.0e-16 |
| fft | 48000 | 5.364 | 3.844 | 3.369 | 1.59 | 4.9e-16 |
| rfft | 160000 (2^8·5^4) | 13.149 | 8.658 | 6.601 | 1.99 | 5.4e-16 |
| fft | 160000 | 27.916 | 25.385 | 21.246 | 1.31 | 4.8e-16 |
| rfft | 19683 (3^9) | 2.812 | 1.367 | 0.745 | **3.78** | 5.9e-16 |
| fft | 19683 | 2.919 | 2.243 | 2.075 | 1.41 | 6.5e-16 |
| rfft | 1009 (prime) | 0.204 | 0.320 | 0.152 | 1.34 | 7.8e-16 |
| fft | 1009 | 0.185 | 0.316 | 0.155 | 1.19 | 7.7e-16 |
| rfft | 65521 (prime) | 22.852 | 60.614 | 28.196 | 0.81 | 9.4e-16 |
| fft | 65521 | 26.012 | 58.145 | 32.631 | 0.80 | 8.1e-16 |

**Analysis.**

- **Power-of-two and Bluestein (prime) lengths** are on par with SciPy or
  faster.
- **Mixed radix (48000, 160000)** is 1.3–2.0× SciPy's time. The radix-3/5
  butterflies run scalar code. `FftPlan::simd_level()` documents this, and
  the differentiable DSP report already listed SIMD mixed radix as future work.
- **Odd real lengths (3^9)** take as long as the complex transform of the
  same length: an odd N cannot use the half-length packing, so the real FFT
  runs a full complex transform of the real input. SciPy (pocketfft) has a
  dedicated real algorithm for odd lengths.
- **Accuracy.** Every row is within 1e-15 of SciPy, so no fast path trades
  accuracy.
- **Deferred to future optimization work.** Both fixes are new kernels (SIMD radix-3/5/7
  butterflies, a real-input odd-length algorithm), outside a stabilization
  phase. Neither is a correctness issue.

## 4. CUDA FFT/RFFT/IRFFT

**Setup.**

- Script: `benchmarks/python/phase94_cuda_rfft.py`.
- Timing: CUDA events, median of 50, float32.
- Reference: cuFFT through `torch.fft`. mdDSP never calls cuFFT; its
  native kernels were not replaced.
- Data: `docs/performance/data/phase94_cuda_rfft_current.json`.

| Shape | rfft mdDSP / cuFFT (ms) | irfft mdDSP / cuFFT (ms) | rfft fwd+bwd mdDSP / torch (ms) | peak MiB mdDSP / torch |
|---|---|---|---|---|
| 64 × 65536 | 0.336 / 0.074 | 0.435 / 0.116 | 1.113 / 0.463 | 96.0 / 32.0 |
| 256 × 4096 | 0.123 / 0.031 | 0.257 / 0.075 | 0.822 / 0.377 | 16.0 / 8.0 |
| 8 × 32768 | 0.117 / 0.028 | 0.282 / 0.072 | 0.832 / 0.355 | 6.0 / 2.0 |
| 1 × 2^20 | 0.130 / 0.064 | 0.270 / 0.112 | 0.965 / 0.454 | 24.0 / 8.0 |
| 64 × 1024 | 0.124 / 0.040 | 0.262 / 0.081 | 0.793 / 0.355 | 1.0 / 0.5 |

**Where the time goes** (64 × 65536, from the performance validation breakdown):

| Step of rfft | Cost |
|---|---|
| `to(complex)` conversion of the real input | 0.032 ms |
| Complex FFT of full length N | 0.241 ms. cuFFT's own complex FFT takes 0.202 ms, so the native kernel is within 1.2× of cuFFT |
| Crop to N/2+1 bins and make contiguous | the rest |

The rfft does about twice the necessary arithmetic, and holds the complex
input, the full spectrum and the cropped copy at the same time, hence 3×
the memory. irfft builds the Hermitian extension with PyTorch operations
before the inverse transform.

**Half-size experiment (rejected).**

- **Method:** the standard packing. The N real samples are read as N/2
  complex values; an N/2-point FFT follows, then the separation
  X[k] = A·Z[k] + B·conj(Z[N/2−k]); the inverse runs the reverse. It was
  implemented in `mddsp/torch/transforms.py` with PyTorch element-wise
  operations and the native N/2 kernel.
- **Correctness:** it was verified against cuFFT for:
  - n = 1…2^20, all three norms, float32 and float64;
  - a non-last `dim` and odd storage offsets;
  - gradcheck and gradgradcheck.

  Maximum relative error: 4.4e-7 (float32), 7.7e-16 (float64).
- **Speed** (`phase94_cuda_rfft_halfsize_rejected.json`): rfft was faster
  only for 64 × 65536 (0.286 vs 0.336 ms). It was 1.7–2.0× **slower** for
  the other four shapes, because the separation step launches about 8 small
  kernels whose launch cost exceeds the saved FFT work. irfft improved only
  for the largest shape. Peak memory did not fall.
- **Decision:** removed. The shipped path is unchanged. The real fix is a
  native CUDA real-input kernel that fuses the separation into the last
  butterfly stage, which is new GPU kernel work for future optimization work.

## 5. FIR crossover (direct vs FFT)

**Setup.**

- Script: `benchmarks/python/phase94_fir_crossover.py`.
- Filter lengths: 7, 15, 31, 63, 127, 255, 511 and 1023 taps.
- Signals: 1×48000, 8×48000, 64×4800 and 1×4800 (float32).
- Threads: one, and all (24) with the same budget for PyTorch.
- First run: `phase94_fir_crossover_sequential.json` (back-to-back timing).
- Re-run: interleaved, on the idle machine (`phase94_fir_crossover.json`).

**P1, NumPy/torch `fir_filter(method="auto")`.**

- **Before:** "auto" used `choose_convolution_method`, the cost model of the
  generic convolution. Its direct-method cost is that of a scalar dot
  product, but `fir_filter`'s direct path is the AVX2 FIR kernel, several
  times faster. "auto" therefore switched to the FFT from 127 taps.
- **Penalty of that choice** in the first run, one thread:

  | Taps | Penalty |
  |---|---|
  | 127 | 2.7–3.1× |
  | 255 | 1.7–2.1× |
  | 511 | 1.06–1.3× |

  With 24 threads the penalty reached 4.3× (8×48000, 127 taps).
- **Crossover.** Interpolated from the measured times (the direct kernel is
  linear in the taps, and the FFT time is nearly flat), the crossover lies
  between about 550 and 1250 taps over all 8 signal/thread configurations;
  most are 600–700.
- **Fix:** a fixed threshold of 640 taps (`_FIR_FFT_MIN_TAPS`). It is
  machine-independent, so results do not depend on where the code runs.
  - Worst remaining penalty in the measured grid: 1.17× in the first run, 1.15× in the interleaved re-run (64×4800, 24
    threads, 1023 taps, where direct is still faster).
  - Before: 4.3×.
- **Accuracy.** "fft" satisfies the normwise bound of
  docs/mathematics/convolution.md; the existing test
  `test_fir_filter_auto_uses_the_fft_for_long_filters_within_its_bound`
  (4097 taps) still applies.

**P2, torch FIR coefficient gradient.**

- **Before:** with one thread the FFT was used from 16 taps, which the data
  confirms. With several threads the rule was 64 taps.
- **What the data shows:**
  - That rule is right for 8 rows: the direct kernel splits the rows between
    threads.
  - For a single row the direct kernel cannot parallelise, and the FFT was
    already 1.2× faster at 31 taps and 2.5× at 63.
- **Fix:** with several threads the threshold is 16 taps when there are
  fewer than 4 rows, and 64 otherwise (`_tap_grad_threshold`). Both methods
  are covered by the existing gradient tests: gradcheck, and the comparison
  with `conv1d`.

**Interleaved re-run.**

- **Conditions:** 22:21, idle machine (CPU load 3 % at start), 15 rounds.
  The methods were interleaved in blocks of 5 calls, under the new rules
  (`phase94_fir_crossover.json`; the rules are stored in the file).
- **`fir_filter` crossover:** between 480 and 880 taps in 7 of the 8
  signal/thread configurations, interpolated linearly between measured
  lengths:

  | Threads | Signal | Crossover (taps) |
  |---|---|---|
  | 1 | 1×48000 | 561 |
  | 1 | 8×48000 | 577 |
  | 1 | 64×4800 | 505 |
  | 1 | 1×4800 | 494 |
  | 24 | 1×48000 | 541 |
  | 24 | 8×48000 | 879 |
  | 24 | 1×4800 | 479 |

  For 64×4800 with 24 threads, direct is still faster at 1023 taps. This
  confirms the first, sequential run's range (550–1250) as an upper
  estimate.
- **Penalty of "auto" under the 640-tap rule, over the whole grid:** at
  most 1.15× (64×4800, 24 threads, 1023 taps). Three further cases were
  1.01–1.05× at 511 taps. The old rule cost up to 4.3×.
- **Tap-gradient rule:** worst penalty 1.19× (8 rows, 24 threads, 63 taps,
  where the FFT was slightly faster in this run; it was slower in the first
  run). Every other configuration chose the faster method or one within
  1.18×.

## 6. STFT/ISTFT memory under autograd

**Setup.**

- Script: `benchmarks/python/phase94_stft_memory.py`.
- Data: `docs/performance/data/phase94_stft_memory.json`.
- Window: Hann, length 512, hop 128.
- Precision: float64, one thread.
- Each configuration runs in its own process.

**Three quantities, kept apart.**

- **Output:** the size of the result tensor.
- **Saved:** distinct storages autograd keeps for the backward pass, counted
  with `saved_tensors_hooks`.
- **Peak:** the peak of live allocations during the forward call and during
  `backward()`.
  - PyTorch allocations come from the profiler timeline.
  - mdDSP's CPU kernels return NumPy arrays wrapped without a copy, so
    their outputs appear in tracemalloc instead; the larger of the two is
    shown.
  - C++ workspaces are in neither figure; they are smaller than one frame
    per thread.

`torch.stft`/`torch.istft` are shown only as a reference; mdDSP does not
use them. In the table, "x+w" means gradients for both x and the window.

| Op | Impl. | Shape | Grad for | Output (MiB) | Saved (MiB, tensors) | Forward peak (MiB) | Backward peak (MiB) | fwd / bwd (ms) |
|---|---|---|---|---|---|---|---|---|
| stft | mdDSP | 1×160000 | x | 4.9 | 0.00 (1: window) | 5.0 | 9.8 | 2.0 / 6.3 |
| stft | mdDSP | 1×160000 | x+w | 4.9 | 1.22 (2) | 5.0 | 9.8 | 2.0 / 6.6 |
| stft | mdDSP | 16×48000 | x | 23.3 | 0.00 (1) | 23.4 | 46.7 | 8.3 / 42.6 |
| stft | mdDSP | 16×48000 | x+w | 23.3 | 5.86 (2) | 23.4 | 46.7 | 12.5 / 62.6 |
| stft | torch | 1×160000 | x | 4.9 | 4.88 (2) | 9.8 | 9.8 | 1.7 / 10.0 |
| stft | torch | 16×48000 | x | 23.3 | 23.25 (2) | 46.6 | 46.7 | 10.8 / 57.7 |
| stft | torch | 16×48000 | x+w | 23.3 | 29.11 (3) | 46.6 | 46.7 | 10.2 / 68.5 |
| istft | mdDSP | 1×160000 | z | 1.2 | 0.00 (1) | 1.3 | 4.9 | 3.3 / 3.6 |
| istft | mdDSP | 16×48000 | z | 5.9 | 0.00 (1) | 6.0 | 23.3 | 15.4 / 21.4 |
| istft | torch | 16×48000 | z | 5.9 | 0.37 (2) | 6.2 | 23.0 | 17.6 / 40.5 |

**Analysis.**

- **Saved tensors.** mdDSP's STFT keeps only what the requested gradients
  need:
  - for the gradient with respect to x, only the window (4 KiB);
  - for the window gradient as well, the input signal (1× the input).

  `torch.stft` keeps output-sized tensors: 4× the input.
- **Forward peak** equals the output.
- **Backward peak** is twice the output: the incoming gradient and one
  frame-sized real buffer `r`. This is the minimum for this formulation of
  the VJP.
- **ISTFT** saves only the window.
- **No defect.** The `istft` reference uses a periodic Hamming window,
  because `torch.istft(center=False)` rejects a window whose overlap-add
  has a zero sample.

## 7. PyTorch and DLPack overhead

**Setup.**

- Script: `benchmarks/python/phase94_interop_overhead.py`.
- Data: `docs/performance/data/phase94_interop_overhead.json`.
- Unit: µs per call, median of 31 interleaved rounds, one thread, float64.

**Layers timed**, each adding one layer to the previous:

| Layer | What it adds |
|---|---|
| kernel | the NumPy API on a NumPy array |
| NumPy API + tensor | the same API given a torch tensor: DLPack import |
| `mddsp.torch` | custom-operator dispatch and `from_numpy` |
| + autograd | the input requires grad, so an autograd node is recorded |
| PyTorch native | `torch.fft.rfft` / `conv1d`, for reference |

| Op | Shape | kernel | NumPy API + tensor | `mddsp.torch` | + autograd | PyTorch native |
|---|---|---|---|---|---|---|
| rfft | 1×256 | 6.0 | 11.5 | 22.6 | 75.6 | 6.2 |
| rfft | 1×4096 | 19.1 | 24.8 | 38.3 | 93.9 | 55.6 |
| rfft | 16×4096 | 243 | 238 | 251 | 328 | 196 |
| rfft | 8×48000 | 4385 | 4046 | 3653 | 3877 | 2506 |
| fir 63 taps | 1×256 | 12.3 | 38.8 | 33.7 | 90.6 | 19.8 |
| fir 63 taps | 1×4096 | 37.4 | 64.1 | 58.1 | 120.0 | 120.1 |
| fir 63 taps | 16×4096 | 487 | 520 | 523 | 642 | 3243 |
| fir 63 taps | 8×48000 | 2866 | 2886 | 2490 | 2593 | 21732 |

**Fixed costs.**

| Cost | Size |
|---|---|
| DLPack import per tensor | about 5 µs |
| Custom-operator dispatch | about 11–15 µs |
| Recording the autograd node (custom op through `torch.library`, saved tensors) | about 55 µs |

These matter only for small inputs. From about 16×4096 samples the layers
are within the run-to-run noise (rows with 8×48000 were measured under the
concurrent load).

The large-input rfft gap to PyTorch (1.3–1.5×) is the CPU FFT itself (§3),
not the interop layer. The FIR filter is 6–9× faster than `conv1d`.

`fir_filter` through the NumPy API with tensors costs about 26 µs more than
with arrays: two DLPack imports plus dtype and contiguity normalisation of
the taps. Reducing the 55 µs autograd overhead would mean bypassing
`torch.library`; that is deferred, since the custom operator is what makes
`torch.compile` and fake tensors work.

## 8. LearnableFilterBank backward memory

See [the memory-safety review](memory-safety.md) §3:

- F = 4…64 filters;
- allocated bytes −12 to −23 %;
- backward time −28 % median;
- gradients bitwise identical.

## 9. Regression suite

**Purpose.** `benchmarks/python/regression_suite.py` is the reference for
future comparisons. It covers the cases of the design requirements, each with one thread
and with all threads:

- rfft and fft at pow2 / mixed / prime / odd lengths;
- `fir_filter` at 7 / 63 / 255 / 1023 taps;
- sosfilt, convolve, resample;
- stft, istft, mel, mfcc;
- torch FIR forward and backward, and the torch FilterBank.

**What it records per case:**

- median, p95, p99, MAD and CV over 200 samples (interleaved blocks of 10);
- throughput;
- peak NumPy memory and PyTorch allocation count;
- maximum error against SciPy or PyTorch;
- the environment.

**Output.** JSON and CSV. `--compare old.json new.json` flags only changes
beyond max(10 %, 3 × the combined relative MAD).

### 9.1 Results (baseline)

**Conditions.**

- **Run:** 2026-12-16, 22:22, idle machine (CPU load 0 % at start).
- **Settings:** 200 samples per case, AVX2 kernels, frozen copy of the final
  build.
- **Data:** `phase94_regression_suite.json` / `.csv`.
- **Units:** times in ms; throughput in Msamples/s at one thread; NumPy peak
  in MiB (tracemalloc); error = maximum relative error against the
  reference named.
- **Columns:** "1 thread" uses `workers=1` with `torch.set_num_threads(1)`;
  "24 threads" uses `workers=-1` with `torch.set_num_threads(24)`.

| Case | 1 thread: median / p95 / p99 | CV | 24 threads: median / p99 | CV | Throughput | NumPy peak | Error (reference) |
|---|---|---|---|---|---|---|---|
| rfft_pow2_4096x8 | 0.072 / 0.144 / 0.151 | 0.045 | 0.090 / 0.200 | 0.092 | 457 | 0.3 | 3.4e-16 (scipy.fft.rfft) |
| fft_pow2_4096x8 | 0.124 / 0.235 / 0.241 | 0.085 | 0.093 / 0.191 | 0.096 | 264 | 0.5 | 4.1e-16 (scipy.fft.fft) |
| rfft_mixed_48000x8 | 2.486 / 2.791 / 2.979 | 0.013 | 0.944 / 1.278 | 0.069 | 154 | 2.9 | 4.8e-16 (scipy.fft.rfft) |
| fft_mixed_48000x8 | 4.843 / 5.605 / 6.068 | 0.012 | 1.465 / 1.912 | 0.044 | 79 | 5.9 | 4.6e-16 (scipy.fft.fft) |
| rfft_mixed_160000x8 | 11.352 / 12.127 / 12.469 | 0.007 | 3.006 / 3.673 | 0.056 | 113 | 9.8 | 5.1e-16 (scipy.fft.rfft) |
| fft_mixed_160000x8 | 17.500 / 18.353 / 18.749 | 0.006 | 5.218 / 6.058 | 0.037 | 73 | 19.5 | 5.1e-16 (scipy.fft.fft) |
| rfft_prime_1009x8 | 0.128 / 0.203 / 0.208 | 0.011 | 0.128 / 0.210 | 0.009 | 63 | 0.1 | 7.8e-16 (scipy.fft.rfft) |
| fft_prime_1009x8 | 0.109 / 0.181 / 0.192 | 0.007 | 0.097 / 0.402 | 0.252 | 74 | 0.1 | 8.2e-16 (scipy.fft.fft) |
| rfft_odd_19683x8 | 1.578 / 1.731 / 1.978 | 0.012 | 0.590 / 0.872 | 0.066 | 100 | 1.2 | 5.8e-16 (scipy.fft.rfft) |
| fft_odd_19683x8 | 1.712 / 1.930 / 2.013 | 0.055 | 0.721 / 1.022 | 0.086 | 92 | 2.4 | 6.4e-16 (scipy.fft.fft) |
| fir_filter_7taps_8x48000_f32 | 1.579 / 1.664 / 1.843 | 0.013 | 0.476 / 0.774 | 0.091 | 243 | 1.5 | 1.0e-07 (scipy.signal.lfilter) |
| fir_filter_63taps_8x48000_f32 | 1.848 / 1.989 / 2.100 | 0.010 | 0.533 / 0.801 | 0.075 | 208 | 1.5 | 1.1e-07 (scipy.signal.lfilter) |
| fir_filter_255taps_8x48000_f32 | 3.104 / 3.292 / 3.355 | 0.012 | 0.906 / 1.234 | 0.059 | 124 | 1.5 | 1.6e-07 (scipy.signal.lfilter) |
| fir_filter_1023taps_8x48000_f32 | 5.648 / 5.877 / 6.043 | 0.008 | 1.782 / 2.281 | 0.058 | 68 | 3.0 | 2.8e-07 (scipy.signal.lfilter) |
| sosfilt_order8_8x48000_f32 | 1.410 / 1.510 / 1.574 | 0.014 | 0.513 / 0.743 | 0.078 | 272 | 1.5 | 4.2e-08 (scipy.signal.sosfilt (float64)) |
| convolve_auto_8x48000_511 | 6.734 / 7.099 / 7.165 | 0.009 | 3.243 / 4.256 | 0.093 | 57 | 3.0 | 7.8e-16 (scipy.signal.fftconvolve) |
| resample_poly_147_160_8x48000 | 3.017 / 3.257 / 3.443 | 0.015 | 1.041 / 1.591 | 0.048 | 127 | 2.7 | 1.0e-15 (scipy.signal.resample_poly) |
| stft_hann512_hop128_8x48000 | 3.613 / 3.790 / 4.006 | 0.011 | 1.313 / 1.639 | 0.064 | 106 | 11.7 | 5.6e-16 (scipy.signal.stft (rescaled)) |
| istft_hann512_hop128_8x48000 | 3.477 / 4.176 / 4.315 | 0.040 | 1.212 / 1.686 | 0.049 | 110 | 2.9 | 3.8e-16 (round trip to the input) |
| mel_spectrogram_8x48000_f32 | 3.207 / 3.404 / 3.430 | 0.007 | 1.032 / 1.313 | 0.045 | 120 | 0.7 | 1.6e-07 (direct formula (|STFT|^2 mel bank, float64)) |
| mfcc_8x48000_f32 | 4.343 / 4.603 / 6.521 | 0.007 | 1.324 / 1.735 | 0.044 | 88 | 0.9 | — (none (consistency only)) |
| torch_fir_forward_backward_63taps_8x16000 | 1.723 / 2.288 / 2.368 | 0.019 | 1.340 / 2.085 | 0.055 | 74 | 0.0 | 1.1e-07 (conv1d autograd) |
| torch_filterbank16_fwd_bwd_4x16000 | 10.912 / 12.041 / 12.431 | 0.011 | 5.595 / 6.311 | 0.019 | 6 | 0.0 | — (none (consistency only)) |

**Reproducibility.**

- **Second run:** the suite was run again immediately
  (`phase94_regression_suite_rerun.json`) and compared with
  `regression_suite.py --compare`.
- **Result:** all 46 measurements are "within noise".
  - Single-thread medians changed by −5.3 % to +8.2 %, most by less than
    1 %.
  - Multi-thread medians changed by −13.6 % to +2.6 %, each below its
    threshold of max(10 %, 3 × combined relative MAD).
- **Dispersion:** single-thread CVs are 0.6–8.5 %. Multi-thread CVs are
  1.9–25 %; the largest is the 1009-point FFT, where 24 threads only add
  overhead.

**Observations.**

- **Threads on small batches.** With 24 threads, rfft of 8×4096 (0.090 ms)
  is slower than with one (0.072 ms): waking the pool costs more than the
  work. This is item Q3 of the 9.1 audit (`parallel_for` wakes every
  worker), still open.
- **Correctness.** Every case with a reference agrees to the working
  precision:
  - float64 cases: ≤ 1.1e-15;
  - float32 cases: ≤ 2.8e-7, the float32 rounding of the output;
  - float32 `sosfilt`: 4.2e-8 against SciPy in float64, because it runs in
    double.

## 10. Evidence

| Item | Script | Data (`docs/performance/data/`) |
|---|---|---|
| FFT lengths | `phase94_fft_lengths.py` | `phase94_fft_lengths.json` |
| CUDA rfft/irfft | `phase94_cuda_rfft.py` | `phase94_cuda_rfft_current.json`, `phase94_cuda_rfft_before.json`, `phase94_cuda_rfft_halfsize_rejected.json` |
| FIR crossover | `phase94_fir_crossover.py` | `phase94_fir_crossover_sequential.json` (first run), `phase94_fir_crossover.json` (interleaved re-run) |
| STFT/ISTFT memory | `phase94_stft_memory.py` | `phase94_stft_memory.json` |
| Interop overhead | `phase94_interop_overhead.py` | `phase94_interop_overhead.json` |
| FilterBank backward | `phase93_filterbank_memory.py` | `phase93_filterbank_memory.json` |
| Regression suite | `regression_suite.py` | `phase94_regression_suite.json` / `.csv` (baseline), `phase94_regression_suite_rerun.json` / `.csv` (reproducibility run) |

All scripts are in `benchmarks/python/`.
