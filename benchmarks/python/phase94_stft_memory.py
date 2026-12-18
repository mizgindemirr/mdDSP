"""Phase 9.4: memory of mddsp.torch.stft / istft under autograd.

Three quantities are kept apart, for each configuration:

* output_bytes      - the result tensor itself;
* saved_bytes       - what autograd keeps for the backward pass, counted with
                      torch.autograd.graph.saved_tensors_hooks (distinct
                      storages only, so a saved view of the input is counted
                      once, at its storage size);
* torch_*_peak      - peak of PyTorch's CPU allocator during the forward
                      call and during backward(), from the torch.profiler
                      memory timeline (self allocations, in time order),
                      relative to the start of that phase;
* numpy_*_peak      - peak of NumPy allocations in the same phases, from
                      tracemalloc. mdDSP's CPU kernels return NumPy arrays
                      that torch.from_numpy wraps without a copy, so their
                      outputs appear here and not in the torch figure. C++
                      workspaces (AlignedVector) are in neither.

istft uses a periodic Hamming window (nonzero everywhere), because
torch.istft with center=False rejects a window whose overlap-add has a zero
sample (the first sample of a periodic Hann window).

The same is measured for torch.stft / torch.istft (PyTorch's own, which
mdDSP does not use) as a point of reference only. Each configuration runs
in a fresh subprocess, so allocator caches of one do not hide another.

Usage: python phase94_stft_memory.py --out docs/performance/data/phase94_stft_memory.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

CONFIGS = [
    # op, impl, batch, length, nperseg, hop, grad (which inputs need a gradient)
    *[{"op": "stft", "impl": impl, "batch": b, "length": n, "nperseg": 512, "hop": 128, "grad": g}
      for impl in ("mddsp", "torch") for (b, n) in ((1, 160000), (16, 48000)) for g in ("x", "x+window")],
    *[{"op": "istft", "impl": impl, "batch": b, "length": n, "nperseg": 512, "hop": 128, "grad": "z"}
      for impl in ("mddsp", "torch") for (b, n) in ((1, 160000), (16, 48000))],
]


def run_one(cfg: dict) -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile

    import mddsp.torch as dsp

    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(0)
    b, n, m, hop = cfg["batch"], cfg["length"], cfg["nperseg"], cfg["hop"]
    if cfg["op"] == "stft":
        win = torch.hann_window(m, periodic=True, dtype=torch.float64)
    else:
        win = torch.hamming_window(m, periodic=True, dtype=torch.float64)

    if cfg["op"] == "stft":
        x = torch.randn(b, n, dtype=torch.float64, generator=g, requires_grad=True)
        w = win.clone().requires_grad_(cfg["grad"] == "x+window")
        inputs = (x, w)
        if cfg["impl"] == "mddsp":
            def fwd():
                return dsp.stft(x, nperseg=m, hop=hop, window=w)
        else:
            def fwd():
                return torch.stft(x, m, hop, window=w, center=False, return_complex=True).transpose(-1, -2)
    else:
        frames = 1 + (n - m) // hop
        z0 = torch.randn(b, frames, m // 2 + 1, dtype=torch.complex128, generator=g)
        z = z0.requires_grad_(True)
        inputs = (z,)
        if cfg["impl"] == "mddsp":
            def fwd():
                return dsp.istft(z, hop=hop, nperseg=m, window=win)
        else:
            def fwd():
                return torch.istft(z.transpose(-1, -2), m, hop, window=win, center=False,
                                   length=m + (frames - 1) * hop)

    def loss_of(y):
        return (y.real.square().sum() + y.imag.square().sum()) if y.is_complex() else y.square().sum()

    # Warm-up on the same shapes (plans, caches); then measure.
    loss_of(fwd()).backward()
    for t in inputs:
        t.grad = None

    saved: dict[int, int] = {}

    def pack(t):
        try:
            key = t.untyped_storage().data_ptr()
            saved[key] = max(saved.get(key, 0), t.untyped_storage().nbytes())
        except Exception:  # noqa: BLE001 - some tensors have no storage
            pass
        return t

    def peak_of(prof):
        timeline = sorted((e.time_range.start, e.self_cpu_memory_usage) for e in prof.events()
                          if e.self_cpu_memory_usage != 0)
        live = peak = 0
        for _, d in timeline:
            live += d
            peak = max(peak, live)
        return int(peak)

    import tracemalloc
    tracemalloc.start()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as p_fwd:
            y = fwd()
    np_fwd = tracemalloc.get_traced_memory()[1]
    loss = loss_of(y)
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as p_bwd:
        loss.backward()
    np_bwd = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()

    times_f, times_b = [], []
    for _ in range(7):
        for t in inputs:
            t.grad = None
        t0 = time.perf_counter()
        yy = fwd()
        t1 = time.perf_counter()
        loss_of(yy).backward()
        t2 = time.perf_counter()
        times_f.append((t1 - t0) * 1e3)
        times_b.append((t2 - t1) * 1e3)
    times_f.sort()
    times_b.sort()
    in_bytes = sum(t.numel() * t.element_size() for t in inputs)
    return {**cfg,
            "input_bytes": int(in_bytes),
            "output_bytes": int(y.numel() * y.element_size()),
            "saved_bytes": int(sum(saved.values())),
            "saved_tensors": len(saved),
            "torch_forward_peak_bytes": peak_of(p_fwd),
            "torch_backward_peak_bytes": peak_of(p_bwd),
            "numpy_forward_peak_bytes": int(np_fwd),
            "numpy_backward_peak_bytes": int(np_bwd),
            "forward_ms_median": times_f[3], "backward_ms_median": times_b[3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(json.dumps(run_one(json.loads(a.one))))
        return
    import torch
    rows = []
    for cfg in CONFIGS:
        r = subprocess.run([sys.executable, __file__, "--out", a.out, "--one", json.dumps(cfg)],
                           capture_output=True, text=True, env=os.environ.copy())
        if r.returncode:
            rows.append({**cfg, "error": r.stderr[-2000:]})
        else:
            rows.append(json.loads(r.stdout.strip().splitlines()[-1]))
        print(json.dumps(rows[-1]), flush=True)
    with open(a.out, "w") as fh:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M"), "python": sys.version.split()[0],
                   "torch": torch.__version__, "machine": platform.processor(), "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
