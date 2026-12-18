"""Phase 8 benchmarks: mdDSP in PyTorch pipelines.

Methods compared (where each exists for the operation):
  torch       native PyTorch (torch.fft, torch.stft, torch ops)
  torchaudio  torchaudio transforms / functional
  od_numpy    mdDSP NumPy API on .numpy() views (the Phase 7 path)
  od_torch    mddsp.torch CPU operators
  od_cuda     mddsp.torch on CUDA tensors (FFT family, powers of two)
  *_gpu       the same PyTorch / torchaudio operation on CUDA tensors

Sections (--section, default all): dispatch, audio, robotic, gpu.

Conditions recorded per case: thread configuration ("1t": torch.set_num_threads(1)
and workers=1; "mt": PyTorch's default intra-op threads and workers=-1),
system CPU utilisation during the case (GetSystemTimes; includes this process).
CPU variants are timed in rotation within each round; p50/p95/p99 are over
rounds. GPU kernel-side time is measured with CUDA events on the current
stream around the call on device-resident tensors (it includes the operator's
own output/workspace allocation from PyTorch's caching allocator and the
kernel launches); end-to-end time is host wall clock from a host tensor to a
host result (.cuda() -> op -> .cpu()), synchronised. Plans are created in a
warm-up call before timing (cached thereafter). GPU memory is
torch.cuda.max_memory_allocated per call. CPU memory is reported only where
it can be measured: tracemalloc peak for the mdDSP paths (NumPy buffers);
PyTorch's CPU allocator is not visible to tracemalloc.
"""

import argparse
import copy
import ctypes
import json
import os
import platform
import sys
import time
import tracemalloc

import numpy as np
import torch

import mddsp as npdsp
import mddsp.torch as dsp

try:
    import torchaudio
except ImportError:  # pragma: no cover
    torchaudio = None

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


def measure(variants, min_rounds=5, max_rounds=30, budget=3.0):
    for f in variants.values():
        f()
    t0, times, start, rounds = _times(), {k: [] for k in variants}, time.perf_counter(), 0
    while rounds < max_rounds and (rounds < min_rounds or time.perf_counter() - start < budget):
        for k, f in variants.items():
            s = time.perf_counter()
            f()
            times[k].append(time.perf_counter() - s)
        rounds += 1
    load = _busy(t0, _times())
    return {k: {q: float(np.percentile(v, p)) for q, p in (("p50", 50), ("p95", 95), ("p99", 99))} | {"rounds": rounds}
            for k, v in times.items()}, load


def gpu_measure(variants, rounds=20):
    """CUDA-event time per call on device-resident data (ms) and peak GPU memory (bytes)."""
    out = {}
    for k, f in variants.items():
        f()
        torch.cuda.synchronize()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(rounds)]
        for a, b in ev:
            a.record()
            f()
            b.record()
        torch.cuda.synchronize()
        ms = np.array([a.elapsed_time(b) for a, b in ev])
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        f()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        out[k] = {"p50": float(np.percentile(ms, 50)) / 1e3, "p95": float(np.percentile(ms, 95)) / 1e3,
                  "p99": float(np.percentile(ms, 99)) / 1e3, "rounds": rounds, "gpu_peak_bytes": int(peak)}
    return out


def tm_peak(f):
    f()
    tracemalloc.start()
    f()
    p = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return p


def record(section, case, timings, load, samples, extra=None):
    row = {"section": section, "case": case, "load": load, "samples": samples, "timings": timings} | (extra or {})
    RESULTS.append(row)
    parts = [f"{k}={t['p50'] * 1e3:.3f}ms" for k, t in timings.items()]
    ld = "n/a" if load is None else f"{load * 100:.0f}%"
    print(f"[{section}] {case}: " + " ".join(parts) + f" load={ld}", flush=True)


def threads(mode):
    torch.set_num_threads(1 if mode == "1t" else DEFAULT_THREADS)
    return 1 if mode == "1t" else -1


# ------------------------------------------------------------------ dispatch overhead


def section_dispatch():
    sos = npdsp.filter.butter(4, 0.2)
    sos_t = torch.from_numpy(sos)
    for n in (64, 1024, 48000):
        x = torch.randn(n)
        a = x.numpy()
        t, load = measure({"od_numpy": lambda: npdsp.filter.sosfilt(sos, a),
                           "od_torch": lambda: dsp.sosfilt(sos_t, x),
                           "od_torch_op_direct": lambda: torch.ops.mddsp.sosfilt(sos_t, x, -1, 1)},
                          min_rounds=300, max_rounds=5000, budget=1.5)
        record("dispatch", f"sosfilt n={n}", t, load, n,
               {"added_us": (t["od_torch"]["p50"] - t["od_numpy"]["p50"]) * 1e6})
        z = torch.randn(n, dtype=torch.complex64)
        t, load = measure({"od_numpy": lambda: npdsp.fft(z.numpy()), "od_torch": lambda: dsp.fft(z),
                           "torch": lambda: torch.fft.fft(z)}, min_rounds=300, max_rounds=5000, budget=1.5)
        record("dispatch", f"fft c64 n={n}", t, load, n,
               {"added_us": (t["od_torch"]["p50"] - t["od_numpy"]["p50"]) * 1e6})


# ------------------------------------------------------------------ Workload A: audio


def section_audio(batches, durations):
    fs, n_fft, hop, n_mels, n_mfcc = 16000, 512, 160, 80, 40
    win = torch.hann_window(n_fft)
    ta_mel = ta_mfcc = None
    if torchaudio is not None:
        mk = dict(n_fft=n_fft, hop_length=hop, n_mels=n_mels, f_min=0.0, f_max=fs / 2, power=2.0, center=True,
                  pad_mode="constant", norm="slaney", mel_scale="slaney")
        ta_mel = torchaudio.transforms.MelSpectrogram(sample_rate=fs, **mk)
        ta_mfcc = torchaudio.transforms.MFCC(sample_rate=fs, n_mfcc=n_mfcc, dct_type=2, norm="ortho", log_mels=False,
                                             melkwargs=mk)
    for seconds in durations:
        n = fs * seconds
        for b in batches:
            for mode in ("1t", "mt"):
                w = threads(mode)
                x = torch.randn(b, n)
                a = x.numpy()
                samples = b * n
                tag = f"{seconds}s batch={b} {mode}"
                # FFT along time (any length on the CPU; not a power of two, so no mdDSP CUDA).
                v = {"torch": lambda: torch.fft.rfft(x), "od_numpy": lambda: npdsp.rfft(a),
                     "od_torch": lambda: dsp.rfft(x)}
                t, load = measure(v)
                record("audio", f"rfft {tag}", t, load, samples)
                v = {"torch": lambda: torch.stft(x, n_fft, hop, window=win, center=False, return_complex=True),
                     "od_numpy": lambda: npdsp.stft(a, win.numpy(), nperseg=n_fft, hop=hop, workers=w),
                     "od_torch": lambda: dsp.stft(x, nperseg=n_fft, hop=hop, window=win, workers=w)}
                t, load = measure(v)
                record("audio", f"stft {tag}", t, load, samples,
                       {"od_numpy_tracemalloc_peak": tm_peak(v["od_numpy"]) if b <= 32 else None})
                v = {"od_numpy": lambda: npdsp.audio.mel_spectrogram(a, fs, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
                                                                     workers=w),
                     "od_torch": lambda: dsp.mel_spectrogram(x, fs, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
                                                            workers=w)}
                if ta_mel is not None:
                    v["torchaudio"] = lambda: ta_mel(x)
                t, load = measure(v)
                record("audio", f"mel {tag}", t, load, samples)
                v = {"od_numpy": lambda: npdsp.audio.mfcc(a, fs, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop,
                                                          n_mels=n_mels, workers=w),
                     "od_torch": lambda: dsp.mfcc(x, fs, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
                                                 workers=w)}
                if ta_mfcc is not None:
                    v["torchaudio"] = lambda: ta_mfcc(x)
                t, load = measure(v)
                record("audio", f"mfcc {tag}", t, load, samples)
                if CUDA and mode == "mt" and torchaudio is not None:
                    xg = x.cuda()
                    # nn.Module.cuda() moves in place: use copies, keep the CPU transforms on the CPU.
                    ta_mel_g, ta_mfcc_g = copy.deepcopy(ta_mel).cuda(), copy.deepcopy(ta_mfcc).cuda()
                    g = gpu_measure({"torch_gpu_stft": lambda: torch.stft(xg, n_fft, hop, window=win.cuda(),
                                                                          center=False, return_complex=True),
                                     "torchaudio_gpu_mel": lambda: ta_mel_g(xg),
                                     "torchaudio_gpu_mfcc": lambda: ta_mfcc_g(xg)})
                    record("audio", f"gpu-resident {seconds}s batch={b}", g, None, samples,
                           {"note": "no mdDSP CUDA kernel for STFT/mel/MFCC"})
    torch.set_num_threads(DEFAULT_THREADS)


# ------------------------------------------------------------------ Workload B: robotic


def section_robotic():
    seconds = 60
    for ch in (6, 9, 12, 32):
        for fs in (100, 500, 1000):
            n = fs * seconds
            x = torch.randn(ch, n)                                        # (channels, samples)
            a = x.numpy()
            sos = npdsp.filter.butter(4, fs / 10, fs=fs)
            sos_t = torch.from_numpy(sos)
            samples = ch * n

            def ta_sos(t=x):                                             # cascade of biquads, as torchaudio offers
                y = t
                for s in sos_t.to(t.dtype):
                    y = torchaudio.functional.lfilter(y, s[3:], s[:3], clamp=False)
                return y

            hann = torch.hann_window(fs, dtype=torch.float32)
            scale = 1.0 / (fs * hann.pow(2).sum())

            def torch_welch():                                           # same definition: hann, 50 %, density, mean removed
                seg = x.unfold(-1, fs, fs // 2)
                seg = seg - seg.mean(-1, keepdim=True)
                p = torch.fft.rfft(seg * hann).abs().pow(2) * scale
                p[..., 1:-1] *= 2 if fs % 2 == 0 else 1
                return p.mean(-2)

            for mode in ("1t", "mt"):
                w = threads(mode)
                tag = f"ch={ch} fs={fs} {mode}"
                v = {"od_numpy": lambda: npdsp.filter.sosfilt(sos, a, workers=w),
                     "od_torch": lambda: dsp.sosfilt(sos, x, workers=w)}
                if torchaudio is not None:
                    v["torchaudio_lfilter_cascade"] = ta_sos
                t, load = measure(v, budget=1.5)
                extra = {}
                if torchaudio is not None and mode == "1t":
                    extra["max_abs_diff_f64_vs_torchaudio"] = float(
                        (dsp.sosfilt(sos, x.double()) - ta_sos(x.double())).abs().max())
                record("robotic", f"lowpass {tag}", t, load, samples, extra)
                t, load = measure({"od_torch": lambda: dsp.normalize_rms(x, -20.0, workers=w),
                                   "torch": lambda: x * (0.1 / x.pow(2).mean(-1, keepdim=True).sqrt())}, budget=1.0)
                record("robotic", f"normalize_rms {tag}", t, load, samples)
                t, load = measure({"od_torch": lambda: dsp.welch(x, fs, nperseg=fs, workers=w)[1],
                                   "torch": torch_welch}, budget=1.0)
                extra = {}
                if mode == "1t":
                    ref = dsp.welch(x.double(), fs, nperseg=fs)[1]
                    extra["max_rel_diff_vs_torch_impl"] = float((ref - torch_welch().double()).abs().max() / ref.abs().max())
                record("robotic", f"welch {tag}", t, load, samples, extra)
            torch.set_num_threads(DEFAULT_THREADS)
            # Streaming: 10 ms blocks, one SosFilter(channels=ch), single thread.
            block = max(1, fs // 100)
            bank = npdsp.filter.SosFilter(sos, np.float32, channels=ch)
            out = np.empty((ch, block), np.float32)
            lat = []
            for i in range(0, min(n, 3000 * block) - block + 1, block):
                blk = a[:, i:i + block]
                s = time.perf_counter()
                bank.process(blk, out=out)
                lat.append(time.perf_counter() - s)
            RESULTS.append({"section": "robotic", "case": f"stream ch={ch} fs={fs} block={block}",
                            "latency": {q: float(np.percentile(lat, p)) for q, p in (("p50", 50), ("p95", 95), ("p99", 99))}
                            | {"max": float(max(lat))}})
            print(f"[robotic] stream ch={ch} fs={fs}: p50 {np.median(lat) * 1e6:.1f} us p99 "
                  f"{np.percentile(lat, 99) * 1e6:.1f} us", flush=True)


# ------------------------------------------------------------------ Workload C: GPU-resident


def section_gpu():
    if not CUDA:
        RESULTS.append({"section": "gpu", "case": "not run", "reason": "no CUDA device"})
        print("[gpu] not run: no CUDA device")
        return
    # Bring the GPU out of its idle clock state before timing (the first case
    # of an earlier run measured 4.4 ms for work that takes 0.15 ms warm).
    m = torch.randn(4096, 4096, device="cuda")
    t_end = time.perf_counter() + 1.5
    while time.perf_counter() < t_end:
        m = (m @ m).clamp_(-1, 1)
    torch.cuda.synchronize()
    del m
    for lg, batch in ((10, 4096), (14, 1024), (18, 64), (20, 16)):
        n = 1 << lg
        xh = torch.randn(batch, n, dtype=torch.complex64)
        xg = xh.cuda()
        g = gpu_measure({"od_cuda": lambda: dsp.fft(xg), "torch_gpu_cufft": lambda: torch.fft.fft(xg)})
        same = bool(torch.equal(dsp.fft(xg).cpu(), dsp.fft(xh)))
        # Layout: the same data stored (n, batch), transformed along dim 0: the
        # transform axis is strided, so mdDSP makes a device-side transposition copy.
        xt = xg.t().contiguous()
        g |= {k + "_dim0": v for k, v in gpu_measure({"od_cuda": lambda: dsp.fft(xt, dim=0),
                                                       "torch_gpu_cufft": lambda: torch.fft.fft(xt, dim=0)}).items()}
        # End to end from host memory, and the transfers alone.
        e2e, load = measure({
            "od_cuda_e2e": lambda: (dsp.fft(xh.cuda()).cpu(), torch.cuda.synchronize()),
            "torch_gpu_e2e": lambda: (torch.fft.fft(xh.cuda()).cpu(), torch.cuda.synchronize()),
            "transfers_only": lambda: (xh.cuda().cpu(), torch.cuda.synchronize()),
            "od_cpu_mt": lambda: dsp.fft(xh, workers=-1),
            "torch_cpu_mt": lambda: torch.fft.fft(xh),
        }, budget=2.0)
        record("gpu", f"fft c64 2^{lg} x {batch}", g | e2e, load, n * batch, {"od_cuda_bit_identical_to_cpu": same})
    # Two streams: two independent batches, serial on one stream vs concurrent on two.
    a, b = torch.randn(64, 1 << 16, dtype=torch.complex64, device="cuda"), torch.randn(64, 1 << 16, dtype=torch.complex64, device="cuda")
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()

    def serial():
        dsp.fft(a)
        dsp.fft(b)
        torch.cuda.synchronize()

    def two_streams():
        with torch.cuda.stream(s1):
            dsp.fft(a)
        with torch.cuda.stream(s2):
            dsp.fft(b)
        torch.cuda.synchronize()

    t, load = measure({"one_stream": serial, "two_streams": two_streams}, budget=2.0)
    record("gpu", "two batches 64 x 2^16: one stream vs two", t, load, 2 * 64 << 16)


def main():
    global DEFAULT_THREADS
    p = argparse.ArgumentParser()
    p.add_argument("--section", action="append", choices=["dispatch", "audio", "robotic", "gpu"])
    p.add_argument("--batches", default="1,8,32,128,256")
    p.add_argument("--durations", default="3,10")
    p.add_argument("--json", default="phase8_results.json")
    args = p.parse_args()
    DEFAULT_THREADS = torch.get_num_threads()
    meta = {"python": sys.version.split()[0], "torch": torch.__version__,
            "torchaudio": getattr(torchaudio, "__version__", None), "numpy": np.__version__,
            "mddsp": npdsp.__version__, "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
            "torch_default_threads": DEFAULT_THREADS,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(json.dumps(meta), flush=True)
    for s in args.section or ["dispatch", "audio", "robotic", "gpu"]:
        if s == "audio":
            section_audio([int(v) for v in args.batches.split(",")], [int(v) for v in args.durations.split(",")])
        else:
            globals()[f"section_{s}"]()
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": RESULTS}, f, indent=1)


DEFAULT_THREADS = torch.get_num_threads()

if __name__ == "__main__":
    main()
