# Execution engine

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-15. Raw outputs in `docs/performance/data/` (`phase5_*`).

## 1. What was done

| Area | C++ | Python | Documentation |
|---|---|---|---|
| Processing graph: schedule, buffer reuse by liveness, fusion of element-wise expression trees, per-step profiling, allocation-free `process()` | `mddsp::Graph<T>` | `mddsp.graph.Graph` | ADR-0015, `processing-graph.md` |
| FIR method choice from a measured crossover table | `choose_fir_method`, `FirMethod` | `graph.choose_fir_method`, `fir(..., method=)` | ADR-0016 |
| FFT executor cost model: calibration, interpolation, choice, serialisation; validation against fixed strategies | `FftCostModel` | `fft(..., backend="auto")`, `mddsp.tuning` | ADR-0016, §4 |
| Profile-driven kernel work | `SosFilter`, `FirFilter` AVX2 kernel, `FftFirFilter` and `autocorrelation` FFT lengths | (same objects) | `processing-graph.md` §5 |

**Not in this review:**
- rate-changing nodes and feedback loops in the graph;
- GPU steps inside a real-time graph: GPU latency jitter has not been
  characterised (ADR-0015);
- a partitioned convolution for long filters with short blocks.

## 2. Test results

| Suite | Configuration | Result |
|---|---|---|
| GoogleTest | Release, `/W4 /WX`, CUDA enabled | 208/208 (+1 skipped: the "no device" test) |
| GoogleTest | Debug (CRT leak check, graph allocation check), CUDA enabled | 210/210 (+1 skipped) |
| GoogleTest | AddressSanitizer, CUDA enabled | 208/208 (+1 skipped), no reports |
| pytest | Release extension | 381/381 |

### 2.1 What the new tests establish

**Graph** (`test_graph.cpp`):
- **Chains:** a 7-node chain (FIR, gain, offset, clip, SOS, abs, square)
  over 7 blocks with state carried between blocks is `memcmp`-equal to the
  same processors and loops written by hand. Checked for both FIR methods,
  float and double, using 1 intermediate buffer.
- **Diamond:** fan-out, two inputs and three outputs (one a pass-through
  input) match the hand-written code, using at most 2 buffers.
- **Fusion:** fused and unfused graphs give identical bits.
- **Other behaviour:**
  - `reset()` restores the initial state;
  - profiling counts every step;
  - invalid use is rejected: no output, adding nodes after `compile()`,
    unknown nodes, bad clip range, bad SOS layout, wrong block size,
    output overlapping input.
- **No allocation (Debug):** `process()` allocates nothing over 50 blocks
  (CRT cumulative byte count), with profiling on.
- **FIR method choice:** deterministic, and monotone in the tap count.

**Kernel changes:**
- the grouped SOS loop equals the plain sample-major recursion bit for bit
  for 1–9 sections, also across two calls;
- the four-output AVX2 FIR kernel equals the scalar kernel for 1–70 taps,
  also when the input arrives in pieces of 1–14 samples (remainder path).

**Python** (`test_phase5_api.py`):
- the graph matches a `scipy.signal.lfilter` / `sosfilt` chain;
- multiple inputs and outputs work, and profiling is exposed;
- a cost model serialises and deserialises to identical choices;
- `backend="auto"` equals the CPU result, also for a non-power-of-two
  length.

## 3. Corrections and changes of earlier results

- **Overlap-save and autocorrelation lengths.**
  - *Before:* both used the smallest 2/3/5-smooth FFT length. After the CPU and CUDA acceleration work
    those mixed-radix sizes were 4–7× slower per sample than the next power
    of two, which uses the AVX2 kernels.
  - *Now:* both use powers of two. Their outputs change in the last bits,
    within the same error bound; all tests pass unchanged.
  - *Doc fix:* the CPU and CUDA acceleration work note that overlap-save "often misses the
    accelerated radix-2 path" is resolved.
- **FIR crossover advice.** `streaming.md` and the streaming and transforms report described
  when overlap-save beats direct form. The measured table (§4.1) replaces
  that advice: direct form now wins below 256–512 taps, and always for
  blocks of 128 samples or less.
- **Cost-model check.** The first cost-model grid had no batch-2 column.
  Predictions at batch 2 were off by 7× (4 threads) to 100× (24 threads);
  the column was added before the validation in §4.2.

## 4. Cost models

### 4.1 FIR crossover (`phase5_fir_crossover.txt`)

ns per sample, direct / overlap-save, float32, after the kernel changes of
§5:

| B \ K | 32 | 128 | 512 | 1024 | 4096 |
|---:|---:|---:|---:|---:|---:|
| 16 | 2.9 / 14.6 | 4.6 / 48.2 | 13.4 / 201 | 25.8 / 406 | 94.0 / 1607 |
| 64 | 2.0 / 5.7 | 3.7 / 10.9 | 11.3 / 44.7 | 21.8 / 91.2 | 89.0 / 400 |
| 256 | 1.9 / 5.5 | 3.6 / 5.5 | 11.2 / 11.2 | 21.5 / 22.8 | 87.4 / 101 |
| 1024 | 1.9 / 5.8 | 3.6 / 5.8 | 11.2 / 5.8 | 21.5 / 5.8 | 87.4 / 25.1 |

- **Short blocks:** overlap-save transforms $L \ge B + K - 1$ points to
  produce only $B$ outputs, so with short blocks its cost per sample grows
  with $K/B$ and it never catches up.
- **Blocks of 256 (float32):** the two methods tie at 512 taps, and direct
  form stays ahead up to 4096 taps.

The full grid is in the data file. The generated table (`src/graph/fir_crossover.inc`) is:

| Block | float32: overlap-save from | float64: overlap-save from |
|---:|---:|---:|
| 16–128 | never (up to 4096 taps) | never |
| 256 | never | 256 taps |
| 512, 1024 | 256 taps | 256 taps |
| 2048, 4096 | 512 taps | 256 taps |

### 4.2 FFT executor model (`phase5_cost_model.txt`)

**Calibration:** 3.5 s on the reference machine, executors cpu, threads(4),
threads(24) and cuda.

**Validation grid** (disjoint from the calibration grid):
- $N = 2^7, 2^9, \dots, 2^{21}$;
- batches 1, 3, 40, 500 with $N \cdot b \le 2^{22}$;
- host data, every executor measured for every workload.

Regret = time of the strategy's executor / best measured time:

| Strategy | float32 geo-mean | max | within 10 % of best | float64 geo-mean | max | within 10 % |
|---|---:|---:|---:|---:|---:|---:|
| **cost model** | **1.10** | **2.45** | **19/24** | **1.05** | **2.13** | **21/24** |
| always 1 thread | 1.99 | 9.18 | 7/24 | 1.90 | 7.06 | 6/24 |
| always 4 threads | 1.39 | 3.86 | 14/24 | 1.28 | 3.14 | 16/24 |
| always 24 threads | 2.19 | 96.0 | 12/24 | 2.07 | 98.6 | 12/24 |
| always CUDA | 5.41 | 310 | 2/24 | 7.45 | 247 | 1/24 |

- **Model vs fixed strategies:** the model is better than every fixed
  strategy on every summary measure. No fixed choice is safe: "always 24
  threads" is 96× too slow on small batches, and "always CUDA" 300× on
  small transforms.
- **Where the model errs:** its worst choices (regret about 2) are workloads
  where two executors are close in calibration but differ at the validation
  point. Thread-pool times are also noisy: a single $2^{18}$ transform on 4
  threads took 211, 852 and 430 µs in three runs.
- **Predicted vs measured:** for chosen executors the ratio is mostly
  0.4–1.0. The model tends to underpredict batched pool calls, but the
  *ranking* is what matters for the choice.

## 5. Profile-driven performance work

The graph's per-step profiler was run on a two-branch audio chain:
- main branch: FIR 128 taps → 4 SOS → gain → clip;
- envelope branch: $|x|^2$ → 1 SOS → offset;
- then a product and a dry/wet mix.

Each row below is what the profile showed, the change, and the result at
256-sample blocks, float32, ns per sample:

| Step | Profile finding | Change | hand-written | graph |
|---|---|---|---:|---:|
| 0 | — | first graph (unary-chain fusion only) | 14.67 | 15.99 |
| 1 | a 1-section SOS cost as much as a 4-section one (1014 vs 1071 ns per block) | SOS state in registers, sections in groups of 4 (§5 of the note) | 10.54 | 11.84 |
| 2 | offset, product and mix ran as separate passes (200 ns per block) | fusion of element-wise *trees* instead of chains | 10.52 | 10.87 |
| 3 | FIR = 50 % of the time | four outputs per AVX2 kernel call | 8.71 | 9.06 |

- **Hand-written column:** it uses the same library objects, so steps 1 and
  3 sped it up too.
- **Graph overhead:** in the final recorded run (`phase5_graph.txt`, which
  measured 9.65–9.90 hand-written, about 10 % above the run in the table)
  the graph is 2–4 % slower than hand-written for blocks of 256 or more, and
  11 % at 64. Without fusion it is 11–25 % slower.
- **Run-to-run variation:** about 10 % between runs on this machine, so
  differences below that are not meaningful.

**Filter throughput** against the CPU and CUDA acceleration work (`phase5_filters.txt` vs
`phase4_filters.txt`), ns per sample:

| Filter | the CPU and CUDA acceleration work float32 | the execution-engine work float32 | the CPU and CUDA acceleration work float64 | the execution-engine work float64 |
|---|---:|---:|---:|---:|
| FIR 128 taps | 5.46 | 3.75 | 7.84 | 5.59 |
| FIR 512 taps | 27.2 | 11.5 | 32.5 | 22.5 |
| SOS 1 section | 3.86 | 2.29 | 3.88 | 2.29 |
| SOS 4 sections | 4.06 | 2.73 | 4.07 | 2.73 |
| SOS 8 sections | 6.58 | 5.46 | 6.96 | 5.46 |

**Latency of the graph** (chain above, 20000 blocks, float32, µs):

| Block | p50 | p99 | p99.9 | max | period at 48 kHz | p99 / period |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.70 | 0.80 | 0.80 | 16.2 | 1333 | 0.06 % |
| 256 | 2.60 | 2.60 | 5.20 | 19.5 | 5333 | 0.05 % |
| 1024 | 9.70 | 10.2 | 13.5 | 32.4 | 21333 | 0.05 % |

**Python level** against SciPy (`phase5_python_compare.txt`, ratio = mdDSP
/ SciPy, minima, interleaved):

| Operation | the CPU and CUDA acceleration work | the execution-engine work |
|---|---:|---:|
| autocorrelation N = 48000 | 2.40 | 1.27 |
| `sosfilt` elliptic order 8, $10^5$ samples | 1.01 | 0.62 |
| FIR 64 taps, $10^5$ samples (`fir_filter`; the row was labelled `lfilter`, but the benchmark times `fir_filter`. mdDSP's `lfilter` on this filter is ≈5× slower: the architecture review audit, Q5) | 0.51 | 0.38 |
| resample_poly 147/160 | 3.19 | 2.96 |
| resample_poly ×2 | 5.78 | 4.92 |

The remaining operations are unchanged within run-to-run variation.

## 6. Measurement conditions

As in the CPU and CUDA report §6: Windows 11, MSVC 19.44, CUDA 13.5, Ryzen 9
7900, RTX 5070. Load samples before and after each run were 1–5 %.

## 7. Technical evaluation

**Achieved**

- **Engine:**
  - no allocation in `process()`;
  - bit-identical to hand-written code;
  - minimal buffers (interval colouring);
  - 2–4 % overhead over hand-written code for blocks of 256 samples or more;
  - p99 latency below 0.06 % of the 48 kHz deadline for the test chain.
- **Automatic FFT executor choice:** beats every fixed strategy (geo-mean
  regret 1.05–1.10, against 1.28–1.39 for the best fixed one). It is
  validated on workloads that were not used to calibrate it.
- **Profile-driven work:** the profiler located three bottlenecks, and
  fixing them made the chain 1.7× faster. Filters (SOS 1.5–1.7×, long FIR up
  to 2.4×) and three Python-level operations got faster too.

**Weak or missing**

- *Graph scope:* single rate, no feedback, no GPU steps, element-wise
  operations do not fuse into filters.
- *Small blocks with long FIR filters:* no partitioned convolution.
  Overlap-save never wins below 256-sample blocks, so 4096 taps at 16
  samples cost 94 ns per sample in direct form.
- *Cost-model portability:* the FFT model must be calibrated per machine.
  The FIR table and all validation come from one machine.
- *Measurement noise* of about 10 % between runs limits how small an effect
  can be claimed.

**Next (the release preparation work)**

API reference documentation, packaging (wheels, CI), a stability policy and
the release checklist.
