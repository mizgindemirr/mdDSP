# Processing graph

A `Graph` connects filters and element-wise operations over blocks of a fixed
length. When it is compiled, it:
- removes nodes that no output uses;
- fuses element-wise expression trees into single loops;
- assigns intermediate values to the fewest buffers.

`process()` does not allocate after `compile()` (checked by the allocation
test, see [Memory](memory.md)), and its output equals running the same
processors one by one, bit for bit:

- **SOS nodes** compute in float64 (coefficients and state) in float32 and
  float64 graphs alike. A float32 graph's SOS output therefore equals
  `mddsp.filter.sosfilt` on the same float32 input bit for bit (tested).
- **FIR nodes** compute in the graph's dtype: float32 taps and float32
  arithmetic in a float32 graph, as `FirFilter<float>` / `FftFirFilter<float>`.

```python
import numpy as np
import mddsp as dsp

g = dsp.graph.Graph(256, np.float32)
x = g.input()
wet = g.clip(g.gain(g.sos(g.fir(x, taps), sos), 0.8), -1.0, 1.0)
env = g.offset(g.sos(g.square(g.abs(x)), envelope_sos), 1e-6)
g.output(g.mix(g.product(wet, env), 0.7, x, 0.3))
g.compile()
print(g.describe())        # schedule and buffer assignment
y = g.process(block)       # one block in, one block out
```

The same graph in C++:

```cpp
mddsp::Graph<float> g(256);
auto x = g.input();
auto wet = g.add_clip(g.add_gain(g.add_sos(g.add_fir(x, taps), sos), 0.8f), -1.0f, 1.0f);
g.output(wet);
g.compile();
g.process(in_block, out_block);
```

- **FIR method.** `fir(..., method="auto")` chooses direct form or
  overlap-save from a cost model whose constants were fitted to measurements
  on the reference machine (`fir_cost_model.inc`). The constants are fixed, so the output never depends on
  the machine (ADR-0016).
- **Profiling.** `set_profiling(True)` records the time of every step, read
  back with `profile()`.
- **Limits.**
  - A graph has a single sample rate and no feedback.
  - A graph object is used by one thread: create one per stream.
