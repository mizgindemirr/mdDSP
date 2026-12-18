"""Phase 9.3: memory and latency of LearnableFilterBank forward + backward,
before and after the broadcast-aware coefficient gradient.

"before" = mddsp.torch.filters._BROADCAST_TAP_GRAD = False (the general
path, which materialises the broadcast input once per filter); "after" =
True. Every configuration runs in its own subprocess. Allocations come from
torch.profiler (profile_memory=True: each op's own CPU allocations, and the
frees as "[memory]" events), replayed in time order to obtain the peak of
live PyTorch allocations during one forward + backward; NumPy buffers (the
mdDSP kernels' results) are measured with tracemalloc. The process working
set is not used: importing torch alone peaks higher than any configuration.
Usage:

    python benchmarks/python/phase93_filterbank_memory.py --out results.json

Measured quantities per configuration (filters F, batch B, taps M, signal n):
  torch_peak_bytes    peak of live PyTorch allocations made during the step
  torch_alloc_count / torch_alloc_bytes   allocations through PyTorch (each
                      allocation once: the op's own allocation, not its children's)
  numpy_peak_bytes    tracemalloc peak during forward+backward
  forward_ms / backward_ms   median of `repeats` runs
  natural_bytes       output + its gradient + the input gradient (B*F*n*8*3):
                      the memory the computation needs whatever the method
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

CONFIG_KEYS = ("filters", "batch", "taps", "n", "broadcast_path", "threads")


def run_one(cfg: dict, repeats: int) -> dict:
    import tracemalloc

    import torch

    import mddsp.torch as dsp
    import mddsp.torch.filters as filters

    torch.set_num_threads(cfg["threads"])
    filters._BROADCAST_TAP_GRAD = cfg["broadcast_path"]
    torch.manual_seed(0)
    bank = dsp.nn.LearnableFilterBank(cfg["filters"], cfg["taps"], 16000, dtype=torch.float64,
                                      workers=1 if cfg["threads"] == 1 else -1)
    x = torch.randn(cfg["batch"], cfg["n"], dtype=torch.float64)

    def step():
        bank.zero_grad(set_to_none=True)
        y = bank(x)
        loss = y.square().mean()
        loss.backward()
        return y

    # Warm-up with one filter and one signal of the same length and taps:
    # plans, caches and lazy imports are created, but the warm-up's own peak
    # stays far below that of the measured step (a full-size warm-up would
    # already reach the peak being measured).
    small = dsp.nn.LearnableFilterBank(1, cfg["taps"], 16000, dtype=torch.float64,
                                       workers=1 if cfg["threads"] == 1 else -1)
    small(x[:1]).square().mean().backward()
    tracemalloc.start()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        step()
    numpy_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    timeline = sorted((e.time_range.start, e.self_cpu_memory_usage) for e in prof.events()
                      if e.self_cpu_memory_usage != 0)
    live = peak = 0
    for _, d in timeline:
        live += d
        peak = max(peak, live)
    allocs = [d for _, d in timeline if d > 0]

    fwd, bwd = [], []
    for _ in range(repeats):
        bank.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        y = bank(x)
        loss = y.square().mean()
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        fwd.append((t1 - t0) * 1e3)
        bwd.append((t2 - t1) * 1e3)
    fwd.sort()
    bwd.sort()
    grads = {name: p.grad.detach().clone() for name, p in bank.named_parameters()}
    torch.save(grads, cfg["grad_file"])
    b, f, n = cfg["batch"], cfg["filters"], cfg["n"]
    return {
        **{k: cfg[k] for k in CONFIG_KEYS},
        "torch_peak_bytes": int(peak),
        "torch_alloc_count": len(allocs),
        "torch_alloc_bytes": int(sum(allocs)),
        "numpy_peak_bytes": int(numpy_peak),
        "input_bytes": b * n * 8,
        "natural_bytes": 3 * b * f * n * 8,
        "forward_ms_median": fwd[len(fwd) // 2],
        "backward_ms_median": bwd[len(bwd) // 2],
        "forward_ms_p95": fwd[min(len(fwd) - 1, int(0.95 * len(fwd)))],
        "backward_ms_p95": bwd[min(len(bwd) - 1, int(0.95 * len(bwd)))],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--filters", default="4,8,16,32,64")
    ap.add_argument("--batches", default="1,4,16")
    ap.add_argument("--taps", type=int, default=65)
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--threads", default="1,6")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        cfg = json.loads(a.child)
        print(json.dumps(run_one(cfg, a.repeats)))
        return
    import tempfile

    import torch
    results = []
    tmp = tempfile.mkdtemp(prefix="mddsp_fb_")
    for threads in [int(v) for v in a.threads.split(",")]:
        for b in [int(v) for v in a.batches.split(",")]:
            for f in [int(v) for v in a.filters.split(",")]:
                pair = {}
                for path in (False, True):
                    cfg = {"filters": f, "batch": b, "taps": a.taps, "n": a.n, "broadcast_path": path,
                           "threads": threads, "grad_file": os.path.join(tmp, f"g_{f}_{b}_{threads}_{path}.pt")}
                    out = subprocess.run([sys.executable, __file__, "--out", "-", "--repeats", str(a.repeats),
                                          "--child", json.dumps(cfg)], capture_output=True, text=True, check=True)
                    r = json.loads(out.stdout.strip().splitlines()[-1])
                    pair[path] = cfg["grad_file"]
                    results.append(r)
                    print(json.dumps(r), flush=True)
                g0, g1 = torch.load(pair[False]), torch.load(pair[True])
                same = all(torch.equal(g0[k], g1[k]) for k in g0)
                results[-1]["gradients_bitwise_equal_to_before"] = same
                results[-2]["gradients_bitwise_equal_to_before"] = same
    meta = {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
            "torch": torch.__version__, "cpu_count": os.cpu_count(), "date": time.strftime("%Y-%m-%d %H:%M")}
    with open(a.out, "w") as fh:
        json.dump({"meta": meta, "results": results}, fh, indent=1)


if __name__ == "__main__":
    main()
