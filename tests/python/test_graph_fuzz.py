"""Randomized differential test of the processing graph: random DAGs (fan-out,
two inputs, repeated outputs, inputs passed through, both FIR methods, block
lengths that are not multiples of the 512-sample fusion chunk) against a
direct NumPy/SciPy evaluation of the same nodes, block by block."""

import numpy as np
import pytest
import scipy.signal as ss

import mddsp as dsp

UNARY = ["gain", "offset", "clip", "abs", "square", "fir", "sos"]
BINARY = ["sum", "product", "mix"]
SOS = np.array([[0.2, 0.4, 0.2, 1.0, -0.36, 0.16]])


def _build(rng, block):
    g = dsp.graph.Graph(block, np.float64)
    n_in = int(rng.integers(1, 3))
    vals = [("in", i) for i in range(n_in)]
    ids = [g.input() for _ in range(n_in)]
    spec = []
    for _ in range(int(rng.integers(1, 15))):
        if rng.random() < 0.65 or len(ids) < 2:
            op = UNARY[int(rng.integers(len(UNARY)))]
            a = int(rng.integers(len(ids)))
            if op == "gain":
                p = float(rng.normal()); ids.append(g.gain(ids[a], p))
            elif op == "offset":
                p = float(rng.normal()); ids.append(g.offset(ids[a], p))
            elif op == "clip":
                p = (-0.5, 0.7); ids.append(g.clip(ids[a], *p))
            elif op == "abs":
                p = None; ids.append(g.abs(ids[a]))
            elif op == "square":
                p = None; ids.append(g.square(ids[a]))
            elif op == "fir":
                taps = rng.normal(size=int(rng.integers(1, 40))) / 4
                method = "direct" if rng.random() < 0.5 else "overlap_save"
                p = (taps, method); ids.append(g.fir(ids[a], taps, method=method))
            else:
                p = SOS; ids.append(g.sos(ids[a], SOS))
            spec.append((op, (a,), p))
        else:
            op = BINARY[int(rng.integers(len(BINARY)))]
            a, b = (int(v) for v in rng.integers(len(ids), size=2))
            if op == "sum":
                p = None; ids.append(g.sum(ids[a], ids[b]))
            elif op == "product":
                p = None; ids.append(g.product(ids[a], ids[b]))
            else:
                p = (float(rng.normal()), float(rng.normal())); ids.append(g.mix(ids[a], p[0], ids[b], p[1]))
            spec.append((op, (a, b), p))
    outs = [int(v) for v in rng.integers(len(ids), size=int(rng.integers(1, 4)))]
    for o in outs:
        g.output(ids[o])
    g.compile()
    return g, n_in, spec, outs


def _reference(n_in, spec, outs, inputs):
    """Whole-signal evaluation (filters are linear time-invariant, so the
    block-wise graph must equal filtering the whole signal)."""
    vals = list(inputs)
    for op, args, p in spec:
        a = vals[args[0]]
        if op == "gain": v = a * p
        elif op == "offset": v = a + p
        elif op == "clip": v = np.where(a < p[0], p[0], np.where(a > p[1], p[1], a))
        elif op == "abs": v = np.abs(a)
        elif op == "square": v = a * a
        elif op == "fir": v = ss.lfilter(p[0], 1.0, a)
        elif op == "sos": v = ss.sosfilt(p, a)
        elif op == "sum": v = a + vals[args[1]]
        elif op == "product": v = a * vals[args[1]]
        else: v = p[0] * a + p[1] * vals[args[1]]
        vals.append(v)
    return [vals[o] for o in outs]


@pytest.mark.parametrize("seed", range(150))
def test_random_graphs_match_direct_evaluation(seed):
    rng = np.random.default_rng(seed)
    block = int(rng.choice([1, 7, 64, 511, 513, 1100]))
    g, n_in, spec, outs = _build(rng, block)
    blocks = 3
    inputs = [rng.normal(size=block * blocks) for _ in range(n_in)]
    got = [np.empty(block * blocks) for _ in outs]
    for b in range(blocks):
        res = g.process(*[x[b * block:(b + 1) * block] for x in inputs])
        res = res if isinstance(res, tuple) else (res,)
        for k, r in enumerate(res):
            got[k][b * block:(b + 1) * block] = r
    for k, ref in enumerate(_reference(n_in, spec, outs, inputs)):
        # Element-wise steps are exact; filters differ from SciPy only by
        # summation order (direct form) or FFT rounding (overlap-save), and the
        # chain can square values: relative 1e-9 of the output scale.
        scale = max(1.0, float(np.max(np.abs(ref))))
        np.testing.assert_allclose(got[k], ref, atol=1e-9 * scale, rtol=0, err_msg=g.describe())
