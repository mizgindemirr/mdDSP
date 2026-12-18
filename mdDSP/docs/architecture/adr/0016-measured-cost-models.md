# ADR-0016: Measured cost models; run-time calibration only where results cannot change

- Status: accepted
- Date: 2026-12-15

## Context

The execution-engine work asks for automatic backend selection driven by a cost model,
validated against fixed choices. mdDSP makes two kinds of choice:

1. **Where an FFT runs:** one CPU thread, a thread pool of some size, or the
   GPU. All of them give bit-identical output (ADR-0012..0014), so the choice
   affects only speed.
2. **How an FIR filter is computed:** direct form or overlap-save. These
   differ in the last bits (overlap-save is within the FFT-convolution
   bound), so the choice affects the output.

The measurements of hardware acceleration and execution-engine work show that analytic models would be
wrong here:

- Thread-pool times jump between batch 1 (serial) and batch 2 (pool woken).
  Single transforms on a 24-thread pool were slower than on one thread.
- GPU times are dominated by transfers that depend on the bus and on host
  memory type.
- Overlap-save cost depends on whether its FFT length is a power of two.
  Before the execution-engine work that difference was 4–7× per sample.
- Every one of these figures changed during hardware acceleration and execution-engine work as kernels
  improved.

## Decision

1. **FFT executor: calibrated on the running machine.**
   - `FftCostModel::calibrate()` times each executor on a grid:
     - executors: CPU, thread pools of 4 and of all hardware threads, CUDA
       with host data and with device data;
     - sizes $N = 2^6..2^{22}$, batches 1, 2, 16, 256, with
       $N \cdot \text{batch} \le 2^{22}$;
     - float and double.
   - Prediction interpolates log time bilinearly in $(\log_2 N,
     \log_2 \text{batch})$, linearly in the batch count beyond the grid, and
     by $N\log N$ beyond the largest size.
   - `choose()` takes the minimum prediction.
   - Calibration takes about 3.5 s. Its result can be serialised and
     reloaded.
   - Python's `backend="auto"` calibrates once per process, or uses a model
     installed with `mddsp.tuning.set_fft_cost_model`.
2. **FIR method: a fitted cost model with fixed constants** (revised in the
   0.9 audit).
   - Per sample, direct form costs $a + bK$, and overlap-save costs
     $c + d\,L\log_2 L / B$ with $L = 2^{\lceil\log_2(B+K-1)\rceil}$.
   - The constants come from a weighted least-squares fit to the reference
     machine's grid and are compiled into the library, so a graph's output
     never depends on the machine or on timing noise.
   - *Why it replaced the table:* the first version was a table of
     crossover tap counts per power-of-two block length. Off the grid its
     worst choice was 2.0× slower than the best, because overlap-save's cost
     jumps with the power-of-two rounding of $L$, which the table cannot
     represent. Measured at off-grid points on an idle machine, the model's
     geometric-mean regret is 1.017 and its worst case 1.26× (the table:
     1.034 and 2.02×, in a run under partial load).
   - *Per-machine option, opt-in:* `calibrate_fir_cost_model` measures and
     fits on the running machine, and `Graph::set_fir_cost_model` uses the
     result. This trades reproducibility of the last bits across machines
     for speed.
   - *Explicit choice:* `FirMethod::direct` and `FirMethod::overlap_save`
     remain available.
   - *Planner cost:* a decision takes 19 ns for the FIR model and 272 ns for
     the FFT model (`docs/performance/data/audit_planner.txt`).
3. **Validation against fixed strategies** is part of the benchmark
   (`cost-model` section), measured on a grid disjoint from the calibration
   grid (odd powers of two, batches 1, 3, 40, 500). It reports the regret
   (chosen time / best measured time) of the model and of "always X". On the
   reference machine:

   | Strategy | float32 geo-mean / max regret | float64 geo-mean / max regret |
   |---|---:|---:|
   | cost model | 1.10 / 2.45 | 1.05 / 2.13 |
   | always 4 threads (best fixed) | 1.39 / 3.86 | 1.28 / 3.14 |

   Raw data: `docs/performance/data/phase5_cost_model.txt`. The latest
   stored run (`benchmarks/results/reference-ryzen9-7900-rtx5070-2026-12-15/phase5.txt`)
   does not reproduce these figures exactly: the model's geo-mean regret is
   1.036 (float32) / 1.094 (float64) against 1.737 / 1.366 for the best
   fixed strategy. The model still beats every fixed strategy. Both runs
   are single runs (the performance validation,
   [performance validation](../../audit/performance-validation.md)).

## Consequences

- Automatic choices are as good as the measurements behind them. Thread-pool
  times for single $2^{18}$ transforms varied up to 4× between runs (211–852
  µs), and the model inherits that noise.
- The fitted FIR constants reflect one machine. On a machine with different SIMD or
  cache behaviour the automatic method may be slower than the alternative,
  but never different in result from one run to the next.
- A calibrated model of a few kilobytes can be shipped with an application,
  which avoids the 3.5 s calibration.
