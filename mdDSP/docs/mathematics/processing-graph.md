# Processing graph, buffer reuse, fusion and measured cost models

This note covers the algorithms of the execution-engine work execution engine
(ADR-0015, ADR-0016) and why each one leaves results unchanged.

## 1. Problem

A signal chain is a directed acyclic graph:
- **sources:** block inputs;
- **nodes:** filters and element-wise operations;
- **sinks:** block outputs.

Executing it naively costs:
- one buffer per edge;
- one pass over memory per node.

The engine has three goals:
1. use as few intermediate buffers as possible;
2. make as few memory passes as possible;
3. never allocate inside `process()`.

All of this without changing a single output bit.

## 2. Schedule

A node can only be created from existing nodes, so creation order is a
topological order and cycles cannot be expressed. Nodes that no output
depends on are removed (reverse reachability from the outputs).

## 3. Buffer assignment (liveness and interval colouring)

**Lifetimes.** In schedule order, value $v$ is live from the step that
produces it to its last reader $\ell(v)$. Lifetimes are intervals on the
step axis.

**Linear scan.** At step $s$:
1. release the buffers of values with $\ell(v) = s$;
2. give the produced value a released buffer if one exists, otherwise a new
   one.

Releasing *before* assigning lets an element-wise step or a filter write over
its own input. Both are safe:
- element-wise loops read $x_i$ before writing $y_i$, at the same index;
- every filter in the library accepts `in == out`.

**Optimality.** Values whose lifetimes are intervals form an interval graph.
A greedy colouring in order of start points is optimal for interval graphs:
it uses $\omega$ colours, the maximum number of values alive at once
(Golumbic 2004, ch. 8). Releasing at the last reader makes a chain of any
length use one buffer.

**Values in user memory.**
- *Graph outputs* are computed directly into the caller's output span and
  never reused.
- *Graph inputs* are read in place.
- A *copy step* is added only for an output that is a graph input, or a value
  output twice.

## 4. Fusion of element-wise expressions

**Expression trees.**
- *Criterion:* an element-wise node (gain, offset, clip, $|x|$, $x^2$, sum,
  product, mix) whose value has exactly one reader, which is itself
  element-wise, and which is not a graph output.
- *Merge:* such a node becomes part of its reader's tree.
- *Shape:* each absorbed node has one reader, so the result is a tree, not a
  DAG.
- *Size cap:* trees are capped at 16 operations, which bounds the scratch
  space.

**Evaluation.** A tree is evaluated over chunks of $C = 512$ samples:
- for each operation in post-order, one loop over the chunk writes a scratch
  row of $C$ values;
- the last operation writes the output instead.

**Correctness.** For each sample $i$, the value computed is the same
expression, built from the same IEEE operations applied to the same operands
in the same order, as when every node runs separately. Fusion changes only
where intermediates are stored: scratch rows of a chunk, which stay in L1,
instead of block-sized buffers. The tests compare fused and unfused graphs
with `memcmp`.

**Aliasing.** The output may share a buffer with a leaf whose last reader is
this tree. That is safe because of the order of accesses:
- chunk $[p, p + C)$ of the output is written only after all of that chunk's
  reads;
- later chunks read only later positions.

**Cost.** For a tree of $m$ operations over a block of $B$ samples:
- unfused: $m$ passes over $B$ samples in memory;
- fused: one pass over the leaves and the output, with the $m - 1$
  intermediates in L1.

## 5. Kernel changes driven by the profile

Each change below kept bit identity. The tests check each one against the
previous formulation. The speed-ups were measured on the reference machine
(Ryzen 9 7900, Windows 11, MSVC 19.44, one thread) in single runs that
report the minimum, without dispersion (methodology audit:
[the performance validation](../audit/performance-validation.md)).

**SOS recursion in registers.** The transposed direct form II recursion of a
section is
$y = b_0 x + s_1$, $s_1' = b_1 x - a_1 y + s_2$, $s_2' = b_2 x - a_2 y$.

- *Problem:* the old loop kept $s_1, s_2$ in memory. The compiler cannot
  prove that they do not alias the input or output, so each sample paid a
  store and a reload on the loop-carried chain. A 1-section filter cost as
  much as a 4-section one.
- *Fix:* sections are processed in groups of up to 4 with state in local
  variables. Groups run one after another over the whole block.
- *Correctness:* each section receives the same input sequence and performs
  the same operations as in the sample-major loop over all sections.
- *Effect:* 1.5–1.7× faster per filter.

**FIR: four outputs per kernel call.** The canonical dot product (8 lanes,
fixed reduction tree, ADR-0012) is evaluated for four consecutive outputs at
once.
- Each tap vector is loaded once for four products.
- The four accumulators are independent dependency chains.
- Each output still has its own lanes and its own order.
- *Effect:* up to 2.5× faster for 512 taps.

**Overlap-save FFT length.**
- *Old choice:* the smallest even 2/3/5-smooth $L \ge B + K - 1$.
- *Problem:* such $L$ are mostly mixed-radix sizes. Those run scalar and
  cost 4–7× more per sample than the next power of two, which uses the AVX2
  kernels, even though $L_{2} < 2 L_{\text{smooth}}$.
- *New choice:* $L = 2^{\lceil \log_2(B+K-1) \rceil}$.
- *Effect on results:* a different $L$ changes the rounding of the FFT
  convolution, within the same error bound
  ([convolution.md](convolution.md) §3). It is not bit-identical to the old
  filter.
- *Elsewhere:* the same change was applied to autocorrelation.

## 6. Cost models

### 6.1 FFT executors (calibrated per machine)

**Calibration.** For each executor $e$ the model measures $t_e(N, b)$ on the
grid $N \in \{2^6, 2^8, \dots, 2^{22}\}$, $b \in \{1, 2, 16, 256\}$,
$N b \le 2^{22}$.

**Prediction.** With $u = \log_2 N$, $w = \log_2 b$:
- along $w$, between measured batches: linear interpolation of
  $\log t_e$;
- beyond the last measured batch $b_m$:
  $t_e(N, b) = t_e(N, b_m)\, b / b_m$, since independent rows cost linearly;
- along $u$, between grid sizes: linear interpolation of $\log t_e$ (a power
  law locally);
- beyond $2^{22}$: scaling by $N\log_2 N$.

**Choice.** The model takes $\arg\min_e \hat t_e$.

**Why interpolate measurements instead of fitting a formula.** The functions
are not smooth:
- the pool is used only from $b = 2$, or from $N = 2^{15}$ when $b = 1$;
- cache capacity steps appear near 1 MiB (L2) and 32 MiB (L3);
- GPU transfer and launch overheads dominate small cases.

A batch-2 column was added after a check at grid points showed that
predictions at $b = 2$ were off by 7× (4 threads) to 100× (24 threads): the
pool regime starts at $b = 2$.

### 6.2 FIR method (fitted model with fixed constants)

Per output sample, with $K$ taps and blocks of $B$ samples:

$$t_\text{direct} = a + bK, \qquad
t_\text{ovl} = c + d\,\frac{L\log_2 L}{B}, \quad L = 2^{\lceil\log_2(B+K-1)\rceil}.$$

Where the terms come from:
- direct form costs $K$ multiply-adds per sample plus a per-call overhead;
- overlap-save runs two real FFTs of length $L$ per block of $B$ outputs.

The power-of-two rounding of $L$ makes $t_\text{ovl}$ jump whenever $B+K-1$
crosses a power of two. As a result, the faster method is not monotone in
$B$ or in $K$.

The constants are fitted by least squares with weights $1/t^2$ (relative
errors) to the reference machine's grid of 90 measurements per precision.

| Rule | geometric-mean regret | worst case |
|---|---:|---:|
| fitted model | 1.017 | 1.26× |
| former crossover table | 1.034 | 2.02× |

Both were measured at off-grid block lengths and tap counts (the table's
figures in a run under partial load). The table
chose the method per power-of-two block length and could not represent the
jumps.

The built-in constants are fixed so that results never depend on run-time
timing (ADR-0016). A per-machine fit is opt-in
(`calibrate_fir_cost_model`).

## 7. Complexity

| Part | Cost |
|---|---|
| `compile()` | $O(V + E)$ for liveness and fusion, plus filter construction (FFT plans) |
| `process()` per block | $\sum$ node costs, minus $(m - 1)$ memory passes per fused tree; no allocation |
| Memory | $\omega \cdot B$ samples of buffers + $16 \cdot 512$ scratch + filter state |
| FFT model calibration | 15–20 measurement points per executor and precision; about 3.5 s |

## 8. Limitations

- **Rates:** a single rate. Resampling and decimation nodes need FIFOs and
  latency accounting.
- **Topology:** no feedback loops (no cycles).
- **Fusion scope:** element-wise operations do not fuse into filters (a
  filter followed by a gain is two steps).
- **FIR method:** the cost model's constants were fitted to measurements on
  one machine and are fixed in the library (§6). The FFT model needs
  calibration on each machine, which costs 3.5 s unless cached.

## 9. References

- M. C. Golumbic, *Algorithmic Graph Theory and Perfect Graphs*, 2nd ed.,
  Elsevier, 2004, ch. 8 (interval graphs; optimal greedy colouring).
- M. Poletto and V. Sarkar, "Linear scan register allocation", *ACM TOPLAS*
  21(5), 1999.
- J. Ragan-Kelley et al., "Halide: a language and compiler for optimizing
  parallelism, locality, and recomputation in image processing pipelines",
  *PLDI* 2013 (fusion and scheduling of stage pipelines).
- A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd
  ed., 2010, §6.5 (transposed direct form II) and §8.7 (overlap-save).
