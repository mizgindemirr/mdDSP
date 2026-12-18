# Placing a DSP graph on heterogeneous hardware: formulation and prior work

This note states the research problem named in the 0.9 audit scope, relates
it to existing work, and separates what mdDSP already does from what would
be new. Nothing here is claimed as a new result. Novelty has not been
checked against a systematic literature search, and the experiments that
would support any claim have not been run.

## 1. Problem

**Inputs.**
- A processing graph $G = (V, E)$, as in ADR-0015: nodes are operators,
  edges carry blocks of $B$ samples per period $T = B/f_s$.
- A set of devices $D$, for example CPU cores with SIMD, a discrete GPU, an
  integrated GPU.
- For every node $v$ and device $d$, measured costs:
  - execution time $t_{v,d}$;
  - energy $e_{v,d}$;
  - memory $m_{v,d}$.
- For every edge $(u,v)$ crossing devices $d \ne d'$, a transfer time
  $c_{uv}^{dd'}$ and energy $\epsilon_{uv}^{dd'}$. These depend on the data
  size and on where buffers live (pinned, pageable, shared).

**Decision variables.**
- An assignment $x_{v,d} \in \{0,1\}$ with $\sum_d x_{v,d} = 1$.
- A schedule: start times $s_v$, with a precedence constraint for every edge
  $(u,v)$:
  $s_v \ge s_u + t_{u} + \sum_{d \ne d'} x_{u,d} x_{v,d'} c_{uv}^{dd'}$.
- Optionally, a pipeline depth $k$: how many periods of latency are allowed,
  so that successive blocks overlap across devices.

**Objectives and constraints (variants).**
1. *Latency-constrained energy.* Minimise $\sum_v \sum_d x_{v,d} e_{v,d}$ plus
   the transfer energy, subject to:
   - makespan $\le k T$ (the real-time deadline);
   - $\sum_v x_{v,d} m_{v,d} \le M_d$ for every device (memory capacity).
2. *Throughput.* Minimise the initiation interval of the software pipeline:
   the maximum per-device load per period, under the same memory
   constraints.
3. *Tail latency.* Replace $t_{v,d}$ by a high quantile (p99) of its
   measured distribution, or bound it by a chance constraint. The mean is
   the wrong statistic for audio deadlines.

The quadratic terms $x_{u,d} x_{v,d'}$ can be linearised in the usual way,
giving a mixed-integer linear program. The problem contains
precedence-constrained multiprocessor scheduling, which is NP-hard (Garey &
Johnson, SS9), so heuristics matter for graphs beyond a few dozen nodes.

## 2. Related work

| Area | Representative work | What it covers | What it does not |
|---|---|---|---|
| Static DAG scheduling on heterogeneous processors | HEFT (Topcuoglu, Hariri, Wu, *IEEE TPDS* 2002); StarPU (Augonnet et al., *CCPE* 2011) | assignment and ordering with computation and communication costs | periodic real-time deadlines with tail latency; numerical equivalence of devices |
| Synchronous dataflow | Lee & Messerschmitt, *Proc. IEEE* 1987; Bhattacharyya et al. (buffer minimisation) | static schedules, buffer bounds, multirate graphs | GPU placement and transfer costs (in the classic work) |
| Stream languages | StreamIt (Thies, Karczmarek, Amarasinghe, *CC* 2002) and its fusion/fission work | fusion, partitioning across cores | GPUs with explicit host/device memory; deadline tails |
| Scheduling languages and auto-tuning | Halide (Ragan-Kelley et al., *PLDI* 2013); TVM/Ansor (Chen et al., *OSDI* 2018; Zheng et al., *OSDI* 2020) | operator fusion, learned cost models, search over schedules | streaming state (IIR, overlap-save) and real-time constraints |
| FFT planning | FFTW (Frigo & Johnson, *Proc. IEEE* 2005); SPIRAL (Püschel et al., *Proc. IEEE* 2005); VkFFT (Tolmachev, *IEEE Access* 2023) | measured or search-based choice of FFT algorithms per size and machine | whole pipelines; cross-device placement |
| Performance models | Roofline (Williams, Waterman, Patterson, *CACM* 2009) | bound by compute or bandwidth | per-call overheads and transfer latency, which dominate small DSP blocks (CPU and CUDA report §5.6) |
| Real-time audio graphs | JUCE/`AudioProcessorGraph`, PipeWire, the Faust compiler (Orlarey et al.) | CPU block processing, deterministic scheduling | heterogeneous placement |

## 3. What mdDSP already provides towards it

- **Measured costs per operator and device:**
  - the FFT cost model (ADR-0016), with transfers measured separately from
    kernels;
  - the FIR cost model, with structure from the algorithm and constants
    from measurement;
  - the graph's per-step profiler (ADR-0015).
- **Interchangeable devices without numerical revalidation:** the FFT gives
  bit-identical results on scalar, SIMD, threaded and CUDA paths (ADR-0012
  to ADR-0014). Moving a node between devices therefore cannot change the
  output, and placement is a pure performance decision.
- **Tail-latency measurement:** p50/p99/p99.9/max per block (the streaming and arbitrary-length FFT work and
  the execution-engine work reports).

## 4. Where a contribution could be, and how it would be tested

These are candidate directions, not results.

1. **Placement constrained by numerical equivalence.**
   - *The question:* most frameworks treat a CPU and a GPU implementation of
     an operator as interchangeable "up to rounding", so moving an operator
     changes results and needs numerical validation. Requiring bit identity
     makes placement free of that, at a measurable cost.
   - *The cost:* for the FFT, mdDSP's CUDA kernels take 1.0–2.0× cuFFT's
     time (CPU and CUDA report §5.6).
   - *Test:* quantify the cost across operators and devices, and compare
     with placements that allow non-identical kernels.
2. **Placement for deadline quantiles instead of means.**
   - *The question:* using measured per-device latency distributions in the
     variant 3 formulation.
   - *Test:* do the chosen placements miss fewer deadlines than mean-based
     HEFT-style placements, under realistic interference (other processes,
     GPU sharing)?
   - *Prerequisite:* this machine's measurements already show the variance
     such interference causes. For example, the same CPU benchmark took 30
     and 44 ms under different external load.
3. **Calibrated hybrid cost models for whole graphs.**
   - *The question:* extend the FIR model (analytic structure, measured
     constants) to every node type, and to edges.
   - *Test:* predict graph latency, and validate the prediction against
     measured graphs as the FFT model was validated (regret against the best
     measured choice).

Each needs a literature search beyond Section 2 before any claim is made.
That includes the real-time scheduling literature (e.g. Buttazzo) and
GPU-aware stream processing (e.g. work on StreamIt for GPUs).

## 5. What would be needed to run the experiments

- A second device class in the graph: GPU-resident nodes and explicit
  transfer edges. Today graphs run on the CPU only (ADR-0015).
- Energy measurement:
  - CPU: RAPL;
  - GPU: NVML's power readings.
  Neither is wired into the benchmarks yet.
- Hardware diversity: at least one integrated-GPU device (Jetson) and one
  more CPU architecture.
