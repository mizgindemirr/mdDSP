"""Block-processing graph (ADR-0015).

Build a graph of filters and element-wise operations over blocks of a fixed
length, ``compile()`` it, then ``process()`` blocks. Compilation fuses chains
of element-wise operations and reuses intermediate buffers; the output is
bit-identical to applying the same processors one after another. SOS nodes
compute in float64 (coefficients and state) in float32 and float64 graphs
alike, so they equal :func:`mddsp.filter.sosfilt` on the same input bit
for bit (tested for float32 graphs). FIR nodes compute in the graph's
dtype, as the C++ ``FirFilter``/``FftFirFilter`` of that dtype do: float32
taps and float32 arithmetic in a float32 graph.

Example::

    g = mddsp.graph.Graph(256)
    x = g.input()
    y = g.clip(g.gain(g.fir(x, taps), 0.5), -1.0, 1.0)
    g.output(y)
    g.compile()
    out = g.process(block)          # one input, one output
"""

from __future__ import annotations

import numpy as np

from . import _common as c
from . import _layout as L
from . import _mddsp as _ext

__all__ = ["Graph", "choose_fir_method"]

_METHODS = {"auto": _ext.FirMethod.automatic, "direct": _ext.FirMethod.direct,
            "overlap_save": _ext.FirMethod.overlap_save}


def choose_fir_method(taps: int, block: int, dtype=np.float64) -> str:
    """The FIR method ``method="auto"`` selects (from the built-in cost model,
    whose constants were fitted to measurements on the reference machine)."""
    m = _ext.choose_fir_method(c.integer(taps, "taps"), c.integer(block, "block"), np.dtype(dtype) == np.float64)
    return "direct" if m == _ext.FirMethod.direct else "overlap_save"


class Graph:
    """A directed acyclic graph of block processors (float32 or float64)."""

    def __init__(self, block_size: int, dtype=np.float32):
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError("dtype must be float32 or float64")
        self._g = (_ext.GraphF32 if self.dtype == np.float32 else _ext.GraphF64)(c.integer(block_size, "block_size"))
        self._inputs = 0
        self._outputs = 0
        self._busy = L.Exclusive("Graph")

    @property
    def block_size(self) -> int:
        return self._g.block_size

    def input(self) -> int:
        self._inputs += 1
        return self._g.input()

    def output(self, value: int) -> None:
        self._g.output(value)
        self._outputs += 1   # after success: a rejected output was counted (Phase 9.1 audit, L4)

    def set_fir_cost_model(self, model) -> None:
        """Use ``model`` (from :func:`mddsp.tuning.calibrate_fir_cost_model`)
        for ``method="auto"`` in later :meth:`fir` calls."""
        self._g.set_fir_cost_model(model)

    def fir(self, value: int, taps, method: str = "auto") -> int:
        """FIR filter; ``method`` is "auto", "direct" or "overlap_save"."""
        if method not in _METHODS:
            raise ValueError(f"method must be one of {sorted(_METHODS)}")
        return self._g.add_fir(value, L.real_vector(taps, self.dtype, "taps"), _METHODS[method])

    def sos(self, value: int, sos) -> int:
        """Second-order sections, rows [b0, b1, b2, a0, a1, a2] as scipy.signal.
        They run in float64 also in a float32 graph (coefficients and state),
        as :func:`mddsp.filter.sosfilt`: the node's output equals sosfilt
        on the same float32 input bit for bit. Before Phase 9.6 a float32
        graph rounded them to float32 (DC gain 0.5 instead of 1 for
        butter(4, 1e-4)); see SosFilter in include/mddsp/filters/filter.hpp."""
        return self._g.add_sos(value, L.sos_array(sos, np.float64).ravel())

    def gain(self, value: int, gain: float) -> int:
        return self._g.add_gain(value, gain)

    def offset(self, value: int, offset: float) -> int:
        return self._g.add_offset(value, offset)

    def clip(self, value: int, low: float, high: float) -> int:
        return self._g.add_clip(value, low, high)

    def abs(self, value: int) -> int:
        return self._g.add_abs(value)

    def square(self, value: int) -> int:
        return self._g.add_square(value)

    def sum(self, a: int, b: int) -> int:
        return self._g.add_sum(a, b)

    def product(self, a: int, b: int) -> int:
        return self._g.add_product(a, b)

    def mix(self, a: int, weight_a: float, b: int, weight_b: float) -> int:
        return self._g.add_mix(a, weight_a, b, weight_b)

    def compile(self) -> None:
        self._g.compile()

    @property
    def buffer_count(self) -> int:
        return self._g.buffer_count

    def describe(self) -> str:
        return self._g.describe()

    # reset, set_profiling and clear_profile change state that process()
    # uses with the GIL released: they take the same guard, so a concurrent
    # call raises instead of racing (Phase 9.8, SC-023).
    def reset(self) -> None:
        with self._busy:
            self._g.reset()

    def set_profiling(self, enabled: bool) -> None:
        with self._busy:
            self._g.set_profiling(bool(enabled))

    def profile(self) -> list[tuple[str, int, float]]:
        """(step name, calls, total nanoseconds) for every scheduled step."""
        return self._g.profile()

    def clear_profile(self) -> None:
        with self._busy:
            self._g.clear_profile()

    def process(self, *inputs):
        """Processes one block per input; returns the output array (one output)
        or a tuple of arrays."""
        ins = [L.real_array(x, self.dtype) for x in inputs]
        outs = [np.empty(self.block_size, self.dtype) for _ in range(self._outputs)]
        with self._busy:
            self._g.process(ins, outs)
        return outs[0] if len(outs) == 1 else tuple(outs)

    def process_into(self, inputs, outputs) -> None:
        """Writes into preallocated ``outputs``: writeable, C-contiguous NumPy
        arrays of the graph's dtype in native byte order. No output arrays are
        allocated, but the call is not allocation-free: the binding builds
        small per-call vectors (about 1 kB peak over 1000 calls, Phase 9.1
        audit).

        Anything else raises: the binding would otherwise convert the array
        into a temporary, write the result there and drop it, leaving
        ``outputs`` unchanged without an error (Phase 9.1 audit, M10)."""
        outs = list(outputs)
        for i, o in enumerate(outs):
            if not isinstance(o, np.ndarray):
                raise TypeError(f"outputs[{i}] must be a NumPy array, got {type(o).__name__}")
            if o.dtype != self.dtype:
                raise TypeError(f"outputs[{i}] must have dtype {self.dtype} in native byte order, got {o.dtype.str}")
            if not (o.flags.c_contiguous and o.flags.writeable):
                raise ValueError(f"outputs[{i}] must be C-contiguous and writeable")
        ins = [L.real_array(x, self.dtype) for x in inputs]
        with self._busy:
            self._g.process(ins, outs)
