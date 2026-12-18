# Differentiable DSP: derivations, implementation and measurements

Date: 2026-12-16. Derivations: [Differentiable DSP](mathematics/differentiable-dsp.md).
Cost characteristics for future optimization work: [Operator costs](mathematics/operator-costs.md).
User guide: [PyTorch integration](guide/torch.md).

Machine and software:

- AMD Ryzen 9 7900 (12 cores, 24 threads), RTX 5070, Windows 11;
- MSVC 19.44, GCC 14.2 (MinGW-w64), CUDA 13.5;
- Python 3.12.10, PyTorch 2.11.0+cu128 (12 intra-op threads by default),
  NumPy 2.5.5.

Raw results are in `docs/performance/data/phase9_*`.

The principle of the phase was correctness first, efficiency second,
features last. The report follows that order.

## 1. Mathematical derivations (summary)

Every backward pass is a vector-Jacobian product derived in
`docs/mathematics/differentiable-dsp.md`, under PyTorch's convention for complex
gradients (conjugate Wirtinger, $\nabla_z\mathcal L = \partial\mathcal
L/\partial\operatorname{Re}z + i\,\partial\mathcal L/\partial\operatorname{Im}z$).
No Jacobian is formed.

| Operator | VJP |
|---|---|
| `fft`/`ifft`, norm $m$ | `ifft`/`fft` with norm $\sigma(m)$ (`backward` ↔ `forward`, `ortho` fixed); real part for real input |
| `rfft` | $\tfrac12\,\mathrm{irfft}_{\sigma(m)}(g')$, $g'$ = $g$ with DC and, for even $N$, Nyquist doubled |
| `irfft` | $c\odot\mathrm{rfft}_{\sigma(m)}(g)$, $c$ = 1 at DC and even Nyquist, 2 elsewhere; cropped bins get 0 |
| `stft` | $\nabla_x = \sum_t P_t^\top(w\odot r_t)$, $\nabla_w=\sum_t r_t\odot P_t x$, $r_t = \tfrac12\mathrm{irfft}_{\text{fwd}}(G_t')$ |
| `istft` | $c\odot\mathrm{rfft}_{\text{fwd}}(w\odot P_t(g/D))$, 0 where $D=0$ |
| `fir_filter` | $\nabla_x = \mathcal R\,\mathrm{fir}(h,\mathcal R g)$; $\nabla_{h_k} = \sum_n g_n x_{n-k}$, summed over the signals sharing $h$ |
| `convolve`/`correlate` | $\nabla_a$ = valid correlation of the embedded gradient; $\nabla_b$ = the coefficient-gradient kernel |

**Higher order.** Each backward is computed with mdDSP operators that
have backward passes themselves. The coefficient-gradient kernel's own VJPs
are FIR filters. So second derivatives exist without further code.

## 2. Architecture decisions

1. **No second implementation.** Backward passes reuse the forward kernels:
   - FFT plans for the FFT family;
   - `RealFftPlan` for STFT and ISTFT;
   - `FirFilter` (and its SIMD kernels) for the FIR input gradient, through
     time reversal.

   One new kernel was needed: the coefficient gradient (`rows_fir_tap_grad`,
   a direct correlation over $M$ lags in double). The framing and
   overlap-add glue uses PyTorch's `unfold`/`fold`, which are themselves
   differentiable.
2. **One registration mechanism.** the PyTorch integration work's `torch.library.custom_op`
   operators gained `register_autograd` with the analytic VJPs. Operators
   without a backward keep the explicit error, so no gradient is dropped
   silently. (Correction, the architecture review audit M12/M14: this was false for
   forward-mode AD, whose tangents were lost, and for a window passed to
   `welch`/`csd`/`coherence`, which was detached. Both now raise.)
3. **Parametrised filters instead of free taps.** `LearnableLowpass`,
   `LearnableBandpass` and `LearnableFilterBank` learn cutoff, centre,
   bandwidth and gain. Their coefficients are mdDSP's `firwin` formula
   written in PyTorch operations; tests check them against `firwin` to
   1e-15. The constraints hold by construction (sigmoid, softplus, a
   bandwidth floor).
4. **CUDA without a silent fallback.** On CUDA, the backward passes of
   `fft`/`rfft`/`irfft` run on the GPU. `irfft` on CUDA was added: a
   Hermitian extension built with device tensor operations, then the
   mdDSP complex inverse FFT. Operations without GPU kernels raise.

## 3. Implementation

| Area | Files |
|---|---|
| Autograd formulas | `python/mddsp/torch/{_ops,transforms,filters}.py` |
| Learnable layers | `python/mddsp/torch/nn.py` (new) |
| C++ kernels and bindings | `python/bindings/batch.cpp`: `rows_rfft`, `rows_irfft` (parallel rows, per-thread workspace), `rows_fir_bank` (per-channel coefficients), `rows_fir_tap_grad` |
| NumPy API | `python/mddsp/transforms.py`: cached real FFT plans, `workers`/`out` for `rfft`/`irfft`, work-based thread gate |
| Tests | `tests/python/test_torch_autograd.py` (99 tests) |
| Benchmarks and experiment | `benchmarks/python/phase9_{autograd_benchmark,experiment,tapgrad_methods}.py`; `benchmarks/phase7_benchmark.cpp` (allocation counts) |
| Docs | `docs/mathematics/differentiable-dsp.md`, `docs/mathematics/operator-costs.md`, `docs/guide/torch.md`, this report |

## 4. Gradient verification

All in float64 (`tests/python/test_torch_autograd.py`, 99 tests, all
passing):

| Check | Coverage | Tolerance and its basis |
|---|---|---|
| Adjoint identity $\langle Ax,y\rangle = \langle x, A^*y\rangle$ (complex inner product; real part for real-linear maps) | FFT/IFFT × 3 norms × lengths 1, 2, 7, 8, 12, 17, 97, 128 (prime, Bluestein); RFFT/IRFFT incl. odd lengths and crop/pad; STFT/ISTFT × 4 hops incl. uncovered tail samples; FIR (signal, shared and per-channel taps); convolution and correlation × 3 modes | $4 \cdot 6.7\varepsilon\log_2 N(\lVert Ax\rVert\lVert y\rVert + \lVert x\rVert\lVert A^*y\rVert)$, from Higham Thm 24.2 and Cauchy–Schwarz |
| Finite differences (`gradcheck`) | all of the above, plus non-contiguous inputs, `dim` ≠ −1, strided samples, real input to `fft`, the band-pass parameters | PyTorch defaults (eps 1e-6, atol 1e-5, rtol 1e-3) |
| Second order (`gradgradcheck`) | FFT, RFFT, IRFFT, STFT (signal and window), FIR, convolution | as above |
| PyTorch reference autograd | `torch.fft.{fft,ifft,rfft,irfft}` × 3 norms × float32/float64 × N = 64, 1000, 4096; `torch.stft(center=False)` (signal and window); `conv1d` (signal and taps) | 2 × the FFT bound (×10 for the window gradient, which sums ~60 frames) |
| Edge cases | zero input (zero gradient), impulse, dynamic range 1e±150 (gradients scale exactly), ISTFT edge amplification against $1/\sin^2(\pi/512)$, gradient accumulation, shared vs per-channel equivalence, saved-tensor inventory, extreme filter parameters (±60 on the logits), CUDA on a side stream against the CPU | exact or 1e-12 relative |

Measured gradient differences against PyTorch in the benchmark, float32,
normwise relative:

- FFT family: 1.6–2.2 × 10⁻⁷;
- STFT: 1.7–2.5 × 10⁻⁷;
- FIR: 8–9 × 10⁻⁷;
- convolution: 5.6 × 10⁻⁷.

**What the tests found** (all fixed before the numbers above):

- **Bandwidth parametrisation.** The first band-pass parametrisation was
  correct in exact arithmetic but collapsed to zero bandwidth when the
  sigmoids saturated. Its taps then became 0/0. The bandwidth floor of §8
  of the derivation came from this.
- **Wrong figure in the first draft.** The first draft of the derivation
  gave a wrong ISTFT amplification (1.7 × 10³ instead of 2.7 × 10⁴).
  Recomputed before the test checked it.
- **`workers=-1`.** On the new per-channel FIR and coefficient-gradient
  paths it reached C++ unconverted; found by the experiment, covered by a
  test.

## 5. RFFT bottleneck analysis

Profile of `rfft` on 32 × 48000 float32 before the differentiable DSP work (one thread):

| Component | Time | Share |
|---|---|---|
| plan construction (rebuilt on every call) | 0.43 ms | 5 % |
| transform | 7.97 ms (249 µs per row) | 95 % |
| rows run in parallel | none: the binding looped on one thread | — |

The transform's cost per point depends on the length's factors, not on its
size (one thread, complex64):

| Length | Factors | mdDSP | torch.fft |
|---|---|---|---|
| 16384, 32768 | 2¹⁴, 2¹⁵ | 2.3–2.4 ns/pt | 1.7–1.8 ns/pt |
| 24000 / 24576 / 25000 / 30000 | 2⁶·3·5³ / 2¹³·3 / 2³·5⁵ / 2⁴·3·5⁴ | 5.9–6.4 ns/pt | 2.2–2.4 ns/pt |

- **The mixed-radix path is scalar as a whole.** One radix-3 stage (24576)
  costs as much as three radix-5 stages. Its radix-2 and radix-4 stages are
  scalar too, while the radix-2 path has SIMD. A 48000-point real FFT runs
  on that path, as a 24000-point complex FFT.
- **Changes made:**
  - real FFT plans are cached (LRU, 16 entries, like the complex plans);
  - `rows_rfft`/`rows_irfft` split rows over the thread pool, each thread
    with its own workspace (0 heap allocations per row, measured in C++);
  - below 32768 samples per call the pool is not woken. Dispatching to 24
    threads costs about 35 µs, which made 2 × 1024 take 38.9 µs instead
    of 5.3 µs; with the gate it takes 6.1 µs.
- **Not changed: the scalar mixed-radix kernel.** A bit-identical SIMD
  version needs:
  - a stage-major twiddle table;
  - exact handling of k = 0 (signed zeros, inf·0);
  - AVX2, AVX-512 and NEON variants.

  It is recorded for future optimization work with the measurements above.

**Before and after** (`phase9_autograd_benchmark.py --section rfft`, float32,
p50 in ms, measured after an idle guard; raw data
`phase9_rfft_plan_scaling.json`). "the PyTorch integration work" is the old path, re-run in the
same process: plan built per call, rows on one thread. System load during
the single-thread rows was 6–16 %, except 32 × 48000 (38 %) and 32 × 4096
(65 %).

| Rows × length | threads | the PyTorch integration work | the differentiable DSP work | torch.fft.rfft | the differentiable DSP work speed-up |
|---|---|---|---|---|---|
| 1 × 48000 | 1 | 0.452 | 0.237 | 0.700 | 1.9× |
| 32 × 48000 | 1 | 8.60 | 8.47 | 2.65 | 1.02× |
| 32 × 48000 | all | 8.98 | 1.72 | 0.934 | 5.2× |
| 256 × 48000 | 1 | 63.5 | 63.0 | 16.3 | 1.01× |
| 256 × 48000 | all | 70.4 | 11.0 | 4.07 | 6.4× |
| 256 × 160000 | 1 | 246 | 246 | 74.2 | 1.00× |
| 256 × 160000 | all | 270 | 29.9 | 17.0 | 9.0× |
| 32 × 4096 | all | 0.270 | 0.097 | 0.073 | 2.8× |
| 8 × 1024 | all | 0.018 | 0.016 | 0.009 | 1.1× |

- **Multithreaded batches:** 2.8–9.0× faster than the PyTorch integration work. This removes the
  "up to 25×" gap to PyTorch reported in the PyTorch integration work, which is now 1.3–2.7×.
- **Single signals:** 1.9× faster, from the cached plan. For one 48000-point
  signal on one thread, a call to mdDSP takes 0.237 ms against 0.700 ms for
  `torch.fft.rfft`. (Correction, the architecture review audit: this was worded as "3.0×
  faster", which is misleading. The gap is PyTorch's per-call overhead of
  about 0.5 ms; per row of computation mdDSP is about 4× slower, 7.9 against
  2.0 ms for 32 rows.) PyTorch leads from batches of 8 upwards.
- **One thread, batches:** unchanged. That is the scalar mixed-radix
  kernel, and PyTorch remains 3.2–3.9× faster there.
- **Small calls** (8 × 1024): no thread dispatch; they stay within the
  noise of one thread.

## 6. Forward and backward performance

One thread ("1t") unless marked "mt" (PyTorch's 12 intra-op threads,
`workers=-1`). p50 in ms. Backward is `torch.autograd.grad` of
$\langle W, f(x)\rangle$, timed separately from the forward that built the
graph. Saved bytes are the distinct storages autograd keeps, measured with
autograd hooks. The first run counted numel × element size; that
overcounted views only for PyTorch's STFT with a window gradient (48.8 MB
against 30.5 MB of storage). System load during
the single-thread cases was 5–11 %; in "mt" cases the recorded load is the
measured work itself.

| Case | mdDSP fwd / bwd / total | PyTorch fwd / bwd / total | saved bytes mdDSP / PyTorch |
|---|---|---|---|
| `fft` c64 32 × 48000, 1t | 12.3 / 12.8 / 25.1 | 5.0 / 5.0 / 10.0 | 0 / 0 |
| `fft` c64 32 × 48000, mt | 2.08 / 2.09 / 4.16 | 1.77 / 1.85 / 3.61 | 0 / 0 |
| `rfft` f32 32 × 48000, 1t | 8.89 / 9.85 / 18.7 | 3.27 / 4.92 / 8.18 | 0 / 6.1 MB |
| `rfft` f32 32 × 48000, mt | 1.25 / 1.79 / 3.04 | 1.23 / 2.05 / 3.27 | 0 / 6.1 MB |
| `irfft` c64 32 × 48000, mt | 1.22 / 1.44 / 2.66 | 1.19 / 1.38 / 2.57 | 0 / 0 |
| `stft` 32 × 48000, n 512, hop 128 (x), 1t | 12.0 / 32.1 / 44.1 | 4.79 / 26.9 / 31.7 | 2 KB / 24.4 MB |
| same, mt | 3.11 / 13.4 / 16.5 | 2.08 / 20.6 / 22.6 | 2 KB / 24.4 MB |
| `stft` (x and window), mt | 3.12 / 14.9 / 18.0 | 2.11 / 22.5 / 24.6 | 6.1 MB / 30.5 MB |
| `fir` shared, M = 63, 16 × 6 × 16000, 1t | 6.44 / 20.1 / 26.5 | 25.0 / 158 / 183 | 6.1 / 6.2 MB |
| same, mt | 1.04 / 5.10 / 6.15 | 6.90 / 32.0 / 38.9 | 6.1 / 6.2 MB |
| `fir` per channel, M = 15, 1t | 5.64 / 19.8 / 25.5 | 3.95 / 14.6 / 18.5 | 6.1 / 6.1 MB |
| `fir` per channel, M = 63, 1t | 6.44 / 19.3 / 25.8 | 7.75 / 48.0 / 55.7 | 6.1 / 6.2 MB |
| same, mt | 1.01 / 5.40 / 6.40 | 2.39 / 11.4 / 13.8 | 6.1 / 6.2 MB |
| `fir` per channel, M = 255, 1t | 12.6 / 27.3 / 39.9 | 21.5 / 186 / 207 | 6.2 / 6.2 MB |
| `convolve` full, 32 × 8000 ∗ 127, FFT method, 1t | 2.18 / 24.2 / 26.4 | 8.28 / 59.2 / 67.4 | 1.0 / 1.1 MB |

PyTorch reference implementations:

- FFT family: `torch.fft.*`;
- STFT: `torch.stft(center=False)`;
- FIR: `conv1d` on left-padded input, `groups=6` for per-channel taps;
- convolution: `conv1d`.

All cases, including M = 15 and 255 and the direct method, are in the raw
data.

**Where mdDSP is slower:**

- **FFT family, one thread:** 2.3–2.8× slower, the kernel of §5.
  Multithreaded, the gap is 0.93–1.15×.
- **STFT forward, one thread:** 2.5× slower.
- **CUDA `rfft`/`irfft`:** 2.4–4.3× slower than cuFFT's real transforms,
  with 33–133 % more peak memory (§7).
- **Per-channel FIR with M = 15, one thread:** 1.4× slower than grouped
  `conv1d`. Below the FFT threshold the coefficient gradient is a scalar
  loop in double. Before the FFT path existed, M = 63 and 255 were 1.15–1.2×
  slower too.

**Where mdDSP is faster:**

- **Shared-coefficient FIR:** 3.9–77× faster. PyTorch's `conv1d` on 96
  single-channel rows has a slow backward.
- **Per-channel FIR with M ≥ 63:** 2.2–5.2× faster on one thread, and
  2.2–6.3× faster multithreaded.
- **Convolution:** 1.5–17× faster.
- **STFT multithreaded:** 1.4× faster, with 0.01 % (signal gradient) to
  20 % (window gradient) of PyTorch's saved memory.

PyTorch saves the frames for its STFT backward; mdDSP saves the window,
and the signal only when the window needs a gradient.

### Coefficient gradient: direct sum vs FFT

`benchmarks/python/phase9_tapgrad_methods.py`: 96 rows × 16000 float32
samples; p50 in ms; normwise error against a float64 direct reference; raw
data `phase9_tapgrad_methods.txt`.

| M | 1 thread: direct / FFT | all threads: direct / FFT | error direct / FFT |
|---|---|---|---|
| 15 | 13.9 / 10.6 | **0.78** / 2.80 | 2.5e-8 / 2.7e-7 |
| 63 | 53.4 / **10.9** | 3.17 / **2.76** | 2.6e-8 / 2.7e-7 |
| 255 | 214 / **11.0** | 13.9 / **2.92** | 2.6e-8 / 2.7e-7 |
| 1023 | 884 / **24.1** | 48.3 / **6.14** | 2.6e-8 / 2.2e-7 |
| 4095 | 3176 / **24.1** | 179 / **6.37** | 2.5e-8 / 2.2e-7 |

- **Costs.** The direct sum costs $LM$ per row. The FFT path costs about
  the same for every M up to the next power of two of $L+M-1$.
- **Crossovers.** M ≈ 12 on one thread and M ≈ 54 with all threads.
- **Rule.** The backward of `fir_filter`, `convolve` and `correlate` now
  uses the FFT path for M ≥ 16 on one thread and M ≥ 64 with several
  threads, else the direct sum.
- **Accuracy.** Both errors are far below float32 resolution. The direct
  sum is 10× more accurate because it accumulates in double.
- **Second derivatives.** The FFT path is built from the differentiable
  `rfft`/`irfft` operators, so they still work. A test compares both paths
  and runs `gradcheck` on the FFT path.
- **Effect on the FIR backward** (table above, per-channel, one thread):
  M = 63 went from 65.1 to 19.3 ms and M = 255 from 242 to 27.3 ms.

### Plan construction vs steady state, batch scaling

| Measurement | Result |
|---|---|
| rfft 4 × 4096: first call / steady state | 0.146 / 0.041 ms (plan 72 % of the first call) |
| rfft 4 × 48000 | 1.24 / 1.02 ms (18 %) |
| rfft 4 × 160000 | 4.58 / 3.98 ms (13 %) |
| rfft 4 × 65537 (prime: Bluestein) | 22.9 / 14.6 ms (36 %) |
| rfft forward + backward, 48000 samples, `workers=-1`: per-signal time at batch 1 / 8 / 32 / 128 | 0.702 / 0.174 / 0.087 / 0.071 ms |
| per-signal throughput relative to batch 1 | 1.0 / 4.0 / 8.1 / 9.8× |

The plan cost is paid once per length and dtype (16 cached plans).
Throughput keeps rising with the batch size up to 128 signals. At 24
hardware threads the remaining limit is the per-row kernel.

## 7. CUDA

CUDA events on device-resident tensors (64 rows; ms). Peak memory is
`max_memory_allocated` over forward plus backward.

| Operation | mdDSP fwd / bwd | cuFFT via PyTorch fwd / bwd | peak MiB mdDSP / PyTorch |
|---|---|---|---|
| `fft` c64, 65536 | 0.241 / 0.241 | 0.206 / 0.206 | 64 / 64 |
| `rfft` f32, 65536 | 0.343 / 0.628 | 0.082 / 0.264 | 128 / 96 |
| `irfft` c64 → 65536 | 0.499 / 0.494 | 0.116 / 0.133 | 112 / 48 |

- **Complex FFT:** forward and backward are within 1.17× of cuFFT.
- **`rfft`/`irfft`:** built on the complex FFT. The promotion to complex and
  the Hermitian extension (device tensor operations) cost time and memory.
  A dedicated real-to-complex GPU kernel is future optimization work material.
- **Results:** CUDA results and gradients match the CPU (complex FFT
  bit-identical; `rfft`/`irfft` gradients within 1e-5 relative, float32).

## 8. Controlled experiment

**Setup.** `benchmarks/python/phase9_experiment.py`; raw results in
`docs/performance/data/phase9_experiment.json`. The run reported here was
made after the coefficient gradient gained its FFT path (§6). A first run
before that change gave the same accuracies to within 0.001, with C's
training step at 23.5 ms.

- **Task.** A synthetic task, defined in the script: 6 classes, each a
  120 Hz band centred at 600, 1100, …, 3100 Hz. The signals are 0.5 s at
  8 kHz and contain three things:
  - a tone at a random frequency inside the class band, with a random
    envelope;
  - a distractor tone at a random frequency anywhere between 100 and
    3800 Hz;
  - white noise at 0 dB SNR.

  Robustness is tested on fresh signals at −5 and −10 dB, a noise level
  never seen in training.
- **Frontends.** Three frontends of F = 16 channels and M = 65 taps:
  - **A:** a fixed mdDSP filter bank, mel-spaced band-pass filters, frozen;
  - **B:** `torch.nn.Conv1d(1, 16, 65)` with PyTorch's default
    initialisation;
  - **C:** the same bank as A, but trained (centre, bandwidth and gain per
    filter).

  The backbone is the same for all three: log frame energy, `Conv1d(16,
  32, 3)`, ReLU, global average, linear.
- **Training.** Same data, split, optimizer (Adam, 3e-3), batch (64),
  epochs (25) and backbone initialisation per seed; 5 seeds; float32 on the
  CPU.

**Results** (mean ± sample standard deviation over 5 seeds):

| | A fixed | B Conv1d | C constrained |
|---|---|---|---|
| validation accuracy, 0 dB (as trained) | 0.667 ± 0.015 | **0.863 ± 0.014** | 0.735 ± 0.025 |
| accuracy at −5 dB | 0.678 ± 0.024 | **0.860 ± 0.002** | 0.741 ± 0.013 |
| accuracy at −10 dB (unseen noise level) | 0.623 ± 0.040 | 0.342 ± 0.114 | **0.648 ± 0.052** |
| trainable parameters, frontend / total | 0 / 1766 | 1040 / 2806 | 48 / 1814 |
| epochs to reach 90 % of the final accuracy (per seed) | 2, 3, 4, 7, 2 | 2, 2, 1, 2, 2 | 3, 5, 7, 8, 2 |
| mean validation accuracy after epoch 1 / 5 / 25 | 0.42 / 0.62 / 0.67 | 0.75 / 0.84 / 0.86 | 0.44 / 0.65 / 0.74 |
| training step, batch 64 (p50) | 6.1 ms | 15.9 ms | 20.2 ms |
| forward / backward of one batch | 5.8 / 0.4 ms | 3.9 / 12.5 ms | 6.1 / 14.0 ms |
| saved tensors per batch (distinct storage) | 0.4 MiB | 17.1 MiB | 17.1 MiB |
| frontend gradient norm: median; p99 / median (per seed) | — | 0.37–0.41; 1.7–1.9 | 0.43–0.61; 1.9–2.8 |

**What the results say:**

- **At the noise level of training, the free convolution (B) is clearly
  best.** It is 13 points above C and 20 above A, and it converges in 1–2
  epochs. Its learned kernels peak exactly at the class bands: seed 0's 16
  kernels peak at 559–3092 Hz, in pairs and triples around 600, 1100,
  1600, 2100, 2600 and 3100 Hz.
- **At −10 dB, which no model saw in training, B collapses** (0.34 ±
  0.11). The fixed and constrained banks hold (0.62, 0.65). The constrained
  bank (C) is above the fixed one (A) at every noise level, with 48 frontend
  parameters against B's 1040.
- **The constrained filters did not move to the class bands within 25
  epochs.**
  - At initialisation the mel bank (A) has a filter centre within 120 Hz of
    every class centre.
  - After training, C has one near 33–83 % of the class centres.
  - C's gain over A is therefore not explained by centres moving onto the
    class bands. Bandwidths and gains changed too; the experiment did not
    separate their contributions.
  - Whether a different learning rate for the centre parameters, or a
    longer schedule, changes this was not tested.
- **C costs the most per step:** 1.3× B's step time, with the same saved
  memory (17.1 MiB).
  - The bank broadcasts the input to 16 channels as a stride-0 view, which
    autograd saves as one storage. (Correction, the architecture review audit M20: the
    forward does copy it, 16 times, when the FIR operator makes the rows
    contiguous; this was stated as "without copying".)
    The coefficient gradient then reshapes that view into 16 contiguous
    rows: a transient 16× copy (16 MB per batch here) during the backward.
  - The scalar coefficient-gradient kernel adds to the time.
  - Reading the broadcast rows in place in the gradient kernel would remove
    the copy; it is not done.
  - Measuring saved memory took two corrections:
    - Counting numel × element size counted the broadcast view as 16
      copies.
    - Counting distinct storages with a batch that was a slice of the
      training tensor counted the whole training set (34 MiB). The raw JSON
      still holds that figure.

    The table's figure counts distinct storages of an independent batch
    tensor, measured separately; the script now does the same.
- **Gradient stability:** no divergence in any run. C's frontend gradient
  norms vary somewhat more than B's (p99/median up to 2.8 against 1.9).

**Limits of this experiment.** One synthetic task, one backbone, one
learning rate, 25 epochs, 5 seeds. It shows that the constraints trade
in-distribution accuracy for robustness and parameter count on this task.
It does not show that constrained frontends are better in general.

```{note}
**Correction ([research reproducibility review](audit/research-validation.md)).**

- **The numbers above reproduce.** With 10 seeds and independent test sets
  they reproduce to within 0.003.
- **The trade-off claim is not supported.** It is an artefact of one
  learning rate shared by the frontend and the backbone. An unconstrained
  1040-tap FIR trained with a 10× lower frontend learning rate reaches 0.854
  at 0 dB and 0.845 at −10 dB, ahead of the constrained bank on both.
- **Cause of B's collapse at −10 dB.** It comes from the learning rate and
  from the backbone's calibration to the training noise level, not from the
  absence of constraints. Re-centring the log-energy features restores
  0.84–0.87.
- **The centres do not converge** because of co-adapted local minima. With a
  10× higher frontend learning rate, all six classes are covered in every
  seed.
- **C beats A at 0, −5 and −10 dB, but not at −15 dB.**
```

## 9. Regression and platform validation

All runs were made on 2026-12-16, after the last C++ change of this review:

- C++ sources were last changed at 16:23;
- every test binary was built between 16:23 and 16:30;
- Ninja reported no work left before the runs.

The machine is Windows 11 with an RTX 5070.

| Suite | Toolchain | Passed | Failed | Skipped |
|---|---|---|---|---|
| C++ unit tests, Release (with CUDA) | MSVC 19.44 | 227 | 0 | 1 |
| C++ unit tests, Debug | MSVC 19.44 | 229 | 0 | 1 |
| C++ unit tests, AddressSanitizer | MSVC 19.44 | 227 | 0 | 1 |
| C++ unit tests, `-Werror` build | GCC 14.2, MinGW-w64 (Windows) | 220 | 0 | 8 |
| Python, `tests/python` + `tests/numerical` | Python 3.12, PyTorch 2.11+cu128 | 903 | 0 | 2 |
| the differentiable DSP work autograd tests, warnings as errors | same | 99 | 0 | 0 |
| Sphinx `-W` documentation build | Sphinx | builds | 0 warnings | — |

The skipped tests:

- **MSVC:** one test that checks the error when the CUDA backend is
  missing. It only runs in builds without CUDA.
- **GCC:** the CUDA tests. That build has no CUDA backend.
- **Python:** the missing-backend test (CUDA is present) and the two-GPU
  test (one GPU).

Baseline before the differentiable DSP work: Python 804 passed, C++ 227 passed. The differentiable DSP work adds
99 autograd tests and 5 C++ tests: four `RowView` tests and the exact √½
test.

**GCC on Windows is not Linux validation.** The GCC 14 build is MinGW-w64 on
Windows: it checks the warning set and a second compiler and libm (which
found the π/4 twiddle bug, §3), not Linux.

## 10. Not verified

- **Linux** (GCC, Clang), **macOS**, **ARM64**, **TSan/UBSan.** Configured
  in CI, never run. GCC was verified only as MinGW-w64 on Windows.
- **CUDA Compute Sanitizer.** Downloaded (2026.4.0, checksum verified), but
  on Windows it needs the WDDM GPU debugger interface. That is a
  system-wide registry setting needing administrator rights, and it was not
  changed, as instructed. No kernel was checked.
- **Multiple GPUs:** one device available.
- **`torch.compile` with `inductor`:** fails for plain PyTorch on this
  machine (the PyTorch integration work). `aot_eager` with a backward pass is tested.
- **Hardware counters:** none were read. Operator costs are estimates or
  derived rates (docs/mathematics/operator-costs.md).

## 11. Failed or abandoned attempts and remaining problems

**Failed or abandoned attempts:**

- **Bandwidth parametrisation without a floor.** Abandoned. Correct in
  exact arithmetic, it collapses to zero bandwidth when the sigmoids
  saturate (§4).
- **Compute Sanitizer.** Downloaded and verified, but it cannot run on this
  machine without a system-wide debugger setting (§10).
- **`inductor`.** Not usable on this machine (§10).
- **SIMD for the mixed-radix FFT.** Not attempted in this review. It is
  measured and specified for future optimization work (§5).
- **Measuring through system load.** The first benchmark run started before
  external load had settled: 36–53 % in single-thread RFFT cases. Those
  sections were measured again when the machine was idle; only that second
  run is reported in §5.
- **Wrong figures in drafts.** Several figures in drafts of this review's
  documents were wrong and were corrected against recomputation or raw data
  before publication:
  - an ISTFT amplification factor;
  - a derived FLOP rate and an arithmetic intensity;
  - saved-tensor bytes counted per element rather than per storage.

**Remaining problems:**

1. **FFT family on the CPU, one thread:** 2.3–2.8× slower than PyTorch
   (the scalar mixed-radix kernel, §5).
2. **CUDA `rfft`/`irfft`:** 2.4–4.3× slower than cuFFT, with more memory
   (§7).
3. **Coefficient gradient for short filters:** below the FFT threshold it is
   a scalar loop in double. Per-channel FIR with M = 15 is 1.4× slower than
   grouped `conv1d` on one thread (§6).
4. **`LearnableFilterBank` backward:** copies the broadcast input 16× in
   transient memory (§8).
5. **ISTFT backward near the signal edges:** amplification by $1/w$
   (documented and tested, not changed: it is a property of the
   least-squares inverse).
6. **No gradients** for IIR filters, resampling, spectral estimation and
   mel/MFCC/LFCC. These still raise when called on inputs that require
   grad.

Added by the architecture review audit: results of the learnable layers and of
`fir_filter`'s coefficient gradient are not independent of `workers` for
16 ≤ M < 64 taps. The FFT path starts at M = 16 on one thread and at M = 64
with threads, so in that range the two settings use different algorithms
(differences up to 5.7·10⁻⁵ in float32). The test of this claim uses M = 9
only.

## 12. Preparation for future optimization work

- **Operator cost tables.** `docs/mathematics/operator-costs.md` gives, per
  operator:
  - FLOP estimates and compulsory memory traffic;
  - workspace and saved-tensor sizes;
  - parallelism;
  - expected bottlenecks, kept apart from measured and derived figures.
- **First targets, with measurements:**
  1. SIMD for the mixed-radix FFT path. It is 2.6× slower per point than
     the radix-2 path, and the gap does not depend on the radices (§5).
  2. A real-to-complex GPU kernel (§7).
  3. A vectorised or FFT-based coefficient gradient for per-channel FIR
     (§6).
- **Instruments still needed:** hardware counters (cache misses, vector
  utilisation) and Compute Sanitizer on a machine where its debugger
  interface can be enabled.
