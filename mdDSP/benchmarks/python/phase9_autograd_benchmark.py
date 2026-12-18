"""Phase 9 benchmarks: forward/backward of the differentiable operators, and
the RFFT optimisation.

Sections (--section; default all):
  rfft       RFFT before (Phase 8 path: plan built per call, rows on one
             thread) and after (cached plan, rows on the pool, work gate) at
             equal thread counts; torch.fft.rfft for reference.
  autograd   forward, backward and total time for fft, rfft, irfft, stft, fir
             (shared and per-channel taps) and convolve against torch.fft /
             torch.stft / conv1d; saved-tensor memory; gradient error.
  plan       plan creation (first call at a new length) vs steady state.
  scaling    batch scaling of rfft forward+backward.
  cuda       fft/rfft forward+backward on CUDA tensors (CUDA events).

Timing: p50 over interleaved rounds after a warm-up call; one thread
(torch.set_num_threads(1), workers=1) unless the case says "mt"
(PyTorch's default threads, workers=-1). Backward time is
torch.autograd.grad of <W, f(x)> for a fixed random W, measured
separately from the forward that built the graph. Saved-tensor memory is
measured exactly with torch.autograd.graph.saved_tensors_hooks. CPU peak memory of
PyTorch allocations is not measured (its allocator is invisible to
tracemalloc); GPU peak memory is torch.cuda.max_memory_allocated.
"""

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np
import torch

import mddsp as npdsp
import mddsp.torch as dsp
from mddsp import _mddsp as E
from mddsp import transforms as T

RESULTS = []
CUDA = torch.cuda.is_available() and "cuda" in npdsp.backends.available()


class _FT(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]


def _times():
    if os.name != "nt":
        return None
    i, k, u = _FT(), _FT(), _FT()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    v = lambda f: (f.hi << 32) | f.lo  # noqa: E731
    return v(i), v(k), v(u)


def _busy(a, b):
    if a is None:
        return None
    idle, total = b[0] - a[0], (b[1] - a[1]) + (b[2] - a[2])
    return None if total <= 0 else 1 - idle / total


def measure(variants, min_rounds=5, max_rounds=40, budget=2.0):
    for f in variants.values():
        f()
    t0, times, start, rounds = _times(), {k: [] for k in variants}, time.perf_counter(), 0
    while rounds < max_rounds and (rounds < min_rounds or time.perf_counter() - start < budget):
        for k, f in variants.items():
            s = time.perf_counter()
            f()
            times[k].append(time.perf_counter() - s)
        rounds += 1
    return {k: float(np.median(v)) for k, v in times.items()}, _busy(t0, _times())


def record(section, case, timings, load, extra=None):
    RESULTS.append({"section": section, "case": case, "load": load, "p50_s": timings} | (extra or {}))
    ld = "n/a" if load is None else f"{load * 100:.0f}%"
    print(f"[{section}] {case}: " + " ".join(f"{k}={v * 1e3:.3f}ms" for k, v in timings.items())
          + "".join(f" {k}={v}" for k, v in (extra or {}).items()) + f" load={ld}", flush=True)


def threads(mt):
    torch.set_num_threads(DEFAULT_THREADS if mt else 1)
    return -1 if mt else 1


# ------------------------------------------------------------------ RFFT before/after


def old_rfft(a):
    """The Phase 8 NumPy path: plan built per call, rows looped on one thread."""
    n = a.shape[-1]
    plan = E.RealFftPlanF32(n) if a.dtype == np.float32 else E.RealFftPlanF64(n)
    out = np.empty(a.shape[:-1] + (n // 2 + 1,), np.complex64 if a.dtype == np.float32 else np.complex128)
    plan.forward(a, out, E.Normalization.backward)
    return out


def section_rfft():
    for b, n in ((1, 48000), (32, 48000), (256, 48000), (256, 160000), (32, 4096), (8, 1024)):
        x = torch.randn(b, n)
        a = x.numpy()
        assert np.array_equal(old_rfft(a), npdsp.rfft(a, workers=-1))
        for mt in (False, True):
            w = threads(mt)
            v = {"phase8": lambda: old_rfft(a), "phase9": lambda: npdsp.rfft(a, workers=w),
                 "torch": lambda: torch.fft.rfft(x)}
            t, load = measure(v)
            record("rfft", f"{b}x{n} {'mt' if mt else '1t'}", t, load,
                   {"speedup_vs_phase8": round(t["phase8"] / t["phase9"], 2), "torch_over_phase9": round(t["torch"] / t["phase9"], 3)})
    torch.set_num_threads(DEFAULT_THREADS)


# ------------------------------------------------------------------ forward / backward


def fwd_bwd(fn, inputs, seed=0):
    """(forward, backward) callables for loss <W, fn(*inputs)>."""
    leaves = [t.detach().clone().requires_grad_(True) for t in inputs]
    with torch.no_grad():
        shape_out = fn(*leaves)
    gen = torch.Generator().manual_seed(seed)
    if shape_out.is_complex():
        w = torch.complex(torch.randn(shape_out.shape, generator=gen), torch.randn(shape_out.shape, generator=gen)).to(shape_out.dtype)
    else:
        w = torch.randn(shape_out.shape, generator=gen).to(shape_out.dtype)
    w = w.to(shape_out.device)
    state = {}

    def forward():
        state["out"] = fn(*leaves)

    def backward():
        return torch.autograd.grad(state["out"], leaves, grad_outputs=w, retain_graph=True)

    return leaves, forward, backward, w


def saved_bytes(fn, inputs):
    """Bytes of the distinct storages autograd keeps (views counted once)."""
    storages = {}

    def pack(t):
        st = t.untyped_storage()
        storages[st.data_ptr()] = st.nbytes()
        return t

    leaves = [t.detach().clone().requires_grad_(True) for t in inputs]
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn(*leaves)
    return sum(storages.values())


def compare(case, ours, ref, inputs, mt=False):
    w = threads(mt)
    ol, of, ob, wgt = fwd_bwd(lambda *t: ours(w, *t), inputs)
    rl, rf, rb, _ = fwd_bwd(ref, inputs)
    of(), rf()
    go, gr = ob(), rb()
    err = max(float((a - b).norm() / b.norm()) for a, b in zip(go, gr) if b.norm() > 0)
    t, load = measure({"ours_fwd": of, "ref_fwd": rf, "ours_bwd": ob, "ref_bwd": rb})
    t["ours_total"] = t["ours_fwd"] + t["ours_bwd"]
    t["ref_total"] = t["ref_fwd"] + t["ref_bwd"]
    record("autograd", case + (" mt" if mt else " 1t"), t, load,
           {"grad_rel_diff": f"{err:.2e}", "saved_bytes_ours": saved_bytes(lambda *t: ours(w, *t), inputs),
            "saved_bytes_ref": saved_bytes(ref, inputs)})
    torch.set_num_threads(DEFAULT_THREADS)


def section_autograd():
    for b, n in ((32, 4096), (32, 48000)):
        z = torch.complex(torch.randn(b, n), torch.randn(b, n))
        x = torch.randn(b, n)
        for mt in (False, True):
            compare(f"fft {b}x{n} c64", lambda w, t: dsp.fft(t, workers=w), lambda t: torch.fft.fft(t), [z], mt)
            compare(f"rfft {b}x{n} f32", lambda w, t: dsp.rfft(t, workers=w), lambda t: torch.fft.rfft(t), [x], mt)
            zr = torch.fft.rfft(x)
            compare(f"irfft {b}x{n} c64", lambda w, t: dsp.irfft(t, n=n, workers=w), lambda t: torch.fft.irfft(t, n=n),
                    [zr], mt)
    win = torch.hann_window(512)
    x = torch.randn(32, 48000)
    for mt in (False, True):
        compare("stft 32x48000 n512 h128 (x)", lambda w, t: dsp.stft(t, nperseg=512, hop=128, window=win, workers=w),
                lambda t: torch.stft(t, 512, 128, window=win, center=False, return_complex=True).transpose(-1, -2), [x], mt)
        compare("stft 32x48000 n512 h128 (x, window)",
                lambda w, t, ww: dsp.stft(t, nperseg=512, hop=128, window=ww, workers=w),
                lambda t, ww: torch.stft(t, 512, 128, window=ww, center=False, return_complex=True).transpose(-1, -2),
                [x, win], mt)
    section_fir()
    a, k = torch.randn(32, 8000), torch.randn(127)
    for mt in (False, True):
        for method in ("direct", "fft"):
            compare(f"convolve full {method} 32x8000 * 127", lambda w, t, kk: dsp.convolve(t, kk, method=method, workers=w),
                    lambda t, kk: torch.nn.functional.conv1d(torch.nn.functional.pad(t[:, None], (126, 126)),
                                                             kk.flip(0)[None, None])[:, 0], [a, k], mt)


def section_fir():
    xs = torch.randn(16, 6, 16000)
    for m in (15, 63, 255):
        h = torch.randn(m) / m
        hc = torch.randn(6, m) / m

        def conv_ref(t, hh, per_channel):
            k = hh.flip(-1)
            if per_channel:
                return torch.nn.functional.conv1d(torch.nn.functional.pad(t, (m - 1, 0)), k[:, None, :], groups=6)
            return torch.nn.functional.conv1d(torch.nn.functional.pad(t.reshape(-1, 1, 16000), (m - 1, 0)),
                                              k[None, None]).reshape(16, 6, 16000)

        for mt in (False, True):
            compare(f"fir shared M={m} 16x6x16000", lambda w, t, hh: dsp.fir_filter(hh, t, workers=w),
                    lambda t, hh: conv_ref(t, hh, False), [xs, h], mt)
            compare(f"fir per-channel M={m} 16x6x16000", lambda w, t, hh: dsp.fir_filter(hh, t, workers=w),
                    lambda t, hh: conv_ref(t, hh, True), [xs, hc], mt)


def section_plan():
    for n in (4096, 48000, 160000, 65537):
        x = torch.randn(4, n)
        T._real_plan.cache_clear()
        s = time.perf_counter()
        dsp.rfft(x)
        first = time.perf_counter() - s
        t, load = measure({"steady": lambda: dsp.rfft(x)}, max_rounds=30)
        record("plan", f"rfft 4x{n}", {"first_call": first, "steady": t["steady"]}, load,
               {"plan_share_of_first_call": round((first - t["steady"]) / first, 3)})


def section_scaling():
    n = 48000
    base = None
    for b in (1, 8, 32, 128):
        x = torch.randn(b, n)
        leaves, fwd, bwd, _ = fwd_bwd(lambda t: dsp.rfft(t, workers=-1), [x])

        def step():
            fwd()
            bwd()

        t, load = measure({"step": step})
        per_signal = t["step"] / b
        base = base or per_signal
        record("scaling", f"rfft fwd+bwd {b}x{n} workers=-1", t, load,
               {"per_signal_ms": round(per_signal * 1e3, 4), "efficiency_vs_b1": round(base / per_signal, 2)})


def section_cuda():
    if not CUDA:
        RESULTS.append({"section": "cuda", "case": "not run", "reason": "no CUDA device"})
        return
    m = torch.randn(4096, 4096, device="cuda")
    t_end = time.perf_counter() + 1.5
    while time.perf_counter() < t_end:
        m = (m @ m).clamp_(-1, 1)
    del m
    for ours, ref, name, make in (
            (lambda t: dsp.fft(t), lambda t: torch.fft.fft(t), "fft c64 64x65536",
             lambda: torch.complex(torch.randn(64, 65536), torch.randn(64, 65536))),
            (lambda t: dsp.rfft(t), lambda t: torch.fft.rfft(t), "rfft f32 64x65536", lambda: torch.randn(64, 65536)),
            (lambda t: dsp.irfft(t, n=65536), lambda t: torch.fft.irfft(t, n=65536), "irfft c64 64x32769",
             lambda: torch.fft.rfft(torch.randn(64, 65536)))):
        x = make().cuda()
        out = {}
        for tag, fn in (("ours", ours), ("ref", ref)):
            leaves, fwd, bwd, _ = fwd_bwd(fn, [x])
            for part, f in (("fwd", fwd), ("bwd", bwd)):
                f()
                torch.cuda.synchronize()
                ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(20)]
                for a, b in ev:
                    a.record()
                    f()
                    b.record()
                torch.cuda.synchronize()
                out[f"{tag}_{part}"] = float(np.median([a.elapsed_time(b) for a, b in ev])) / 1e3
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            fwd()
            bwd()
            torch.cuda.synchronize()
            out[f"{tag}_peak_MiB"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
        timings = {k: v for k, v in out.items() if not k.endswith("MiB")}
        record("cuda", name, timings, None, {k: round(v, 1) for k, v in out.items() if k.endswith("MiB")})


def main():
    global DEFAULT_THREADS
    p = argparse.ArgumentParser()
    p.add_argument("--section", action="append", choices=["rfft", "autograd", "fir", "plan", "scaling", "cuda"])
    p.add_argument("--json", default="phase9_results.json")
    args = p.parse_args()
    DEFAULT_THREADS = torch.get_num_threads()
    meta = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "mddsp": npdsp.__version__, "logical_cpus": os.cpu_count(), "torch_default_threads": DEFAULT_THREADS,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(json.dumps(meta), flush=True)
    for s in args.section or ["rfft", "plan", "scaling", "autograd", "cuda"]:
        globals()[f"section_{s}"]()
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": RESULTS}, f, indent=1)


DEFAULT_THREADS = torch.get_num_threads()

if __name__ == "__main__":
    main()
