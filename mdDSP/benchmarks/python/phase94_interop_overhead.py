"""Phase 9.4: where the time of a small mddsp.torch call goes.

For rfft and fir_filter (63 taps) on small and medium inputs, the same
computation is timed through successively thicker layers:

  ext        - the compiled kernel through the NumPy API on a NumPy array
               (mddsp.rfft / mddsp.filter.fir_filter);
  numpy_api_on_tensor - the NumPy API given a torch.Tensor (DLPack import of
               the input, NumPy output);
  torch_api  - mddsp.torch.* on a tensor that does not require grad
               (custom-operator dispatch, DLPack in, torch.from_numpy out);
  torch_api_grad - the same with requires_grad=True (autograd node, saved
               tensors);
  torch_native - torch.fft.rfft / conv1d, PyTorch's own kernels, for
               reference only.

The difference between successive layers is the overhead of that layer.
Medians of interleaved rounds, one thread.

Usage: python phase94_interop_overhead.py --out docs/performance/data/phase94_interop_overhead.json
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time

import numpy as np
import torch

import mddsp as dsp
import mddsp.torch as tdsp


def timeit(fns: dict, rounds: int, inner: int) -> dict:
    samples = {k: [] for k in fns}
    for f in fns.values():
        for _ in range(3):
            f()
    for _ in range(rounds):
        for k, f in fns.items():
            t0 = time.perf_counter()
            for _ in range(inner):
                f()
            samples[k].append((time.perf_counter() - t0) / inner * 1e6)
    return {k: statistics.median(v) for k, v in samples.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=31)
    a = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    for shape in [(1, 256), (1, 4096), (16, 4096), (8, 48000)]:
        xn = np.random.default_rng(0).standard_normal(shape)
        xt = torch.from_numpy(xn.copy())
        xg = xt.clone().requires_grad_(True)
        inner = max(1, 20000 // (shape[0] * shape[1]) * 10)
        r = timeit({
            "ext": lambda: dsp.rfft(xn),
            "numpy_api_on_tensor": lambda: dsp.rfft(xt),
            "torch_api": lambda: tdsp.rfft(xt),
            "torch_api_grad": lambda: tdsp.rfft(xg),
            "torch_native": lambda: torch.fft.rfft(xt),
        }, a.rounds, inner)
        rows.append({"op": "rfft", "shape": list(shape), "us": r})
        print(json.dumps(rows[-1]), flush=True)

        h = np.random.default_rng(1).standard_normal(63)
        ht = torch.from_numpy(h.copy())
        hg = ht.clone().requires_grad_(True)
        w = ht.flip(0).reshape(1, 1, -1)
        r = timeit({
            "ext": lambda: dsp.filter.fir_filter(h, xn, workers=1),
            "numpy_api_on_tensor": lambda: dsp.filter.fir_filter(ht, xt, workers=1),
            "torch_api": lambda: tdsp.fir_filter(ht, xt, workers=1),
            "torch_api_grad": lambda: tdsp.fir_filter(hg, xg, workers=1),
            "torch_native": lambda: torch.nn.functional.conv1d(
                torch.nn.functional.pad(xt.reshape(-1, 1, shape[1]), (62, 0)), w),
        }, a.rounds, inner)
        rows.append({"op": "fir_filter_63", "shape": list(shape), "us": r})
        print(json.dumps(rows[-1]), flush=True)
    with open(a.out, "w") as fh:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M"), "python": sys.version.split()[0],
                   "numpy": np.__version__, "torch": torch.__version__, "machine": platform.processor(),
                   "threads": 1, "unit": "microseconds per call, median", "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
