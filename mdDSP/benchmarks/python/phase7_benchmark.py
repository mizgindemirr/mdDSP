"""Phase 7 workload benchmarks: batch / multichannel processing (ADR-0018).

Sections (``--section``; default all):

  overhead    single-signal calls: the Phase 7 Python layer against the
              previous 1-D path (the same compiled kernels called the way the
              0.9.0 package called them)
  audio       16 kHz, 3 s clips, batch 1/8/32/128, float32: low-pass, STFT,
              mel spectrogram, MFCC
  robotic     6/9/12/32 channels at 100/500/1000 Hz, 60 s, stored
              (samples, channels): low-pass, RMS normalisation, 2:1
              resampling, Welch PSD along axis 0; plus 10 ms streaming blocks
  scientific  FFT, Welch PSD, correlation and filtering of large batches
  gpu         batch FFT end to end on CUDA against the CPU

Every case is timed by running its variants in rotation (one call of each per
round) so that load from other processes affects all variants alike; the
system CPU utilisation during each case is recorded from GetSystemTimes
(Windows) and reported. Latency percentiles are over the rounds. Peak memory
is measured in a separate call under tracemalloc, which sees NumPy buffers and
Python objects but not allocations made inside the C++ kernels (those are
counted by benchmarks/phase7_benchmark.cpp). Results go to a JSON file.

Variants:
  new      Phase 7 API, one thread (workers=1)
  new_mt   Phase 7 API, all hardware threads (workers=-1)
  loop     Python loop over rows calling the previous 1-D path
  scipy    SciPy along the axis, where SciPy has the same operation
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import sys
import time
import tracemalloc

import numpy as np

import mddsp as dsp
from mddsp import _common as c
from mddsp import _mddsp as E

try:
    import scipy
    import scipy.fft
    import scipy.signal as ss
except ImportError:  # pragma: no cover
    scipy = None

# ------------------------------------------------------------------ system load


class _FILETIME(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]


def _system_times():
    if os.name != "nt":
        return None
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    v = lambda f: (f.hi << 32) | f.lo  # noqa: E731
    return v(idle), v(kernel), v(user)


def _busy(a, b):
    """System CPU utilisation (all processes, this one included) between two samples."""
    if a is None or b is None:
        return None
    idle = b[0] - a[0]
    total = (b[1] - a[1]) + (b[2] - a[2])          # kernel time includes idle time
    return None if total <= 0 else 1.0 - idle / total


# ------------------------------------------------------------------ timing


def measure(variants: dict, min_rounds=7, max_rounds=40, budget_s=4.0):
    """Interleaved timing. Returns {name: {p50, p95, p99, min, rounds}} in seconds and system load."""
    for f in variants.values():                    # warm-up (plans, caches, pools)
        f()
    t0 = _system_times()
    times = {k: [] for k in variants}
    start = time.perf_counter()
    rounds = 0
    while rounds < max_rounds and (rounds < min_rounds or time.perf_counter() - start < budget_s):
        for k, f in variants.items():
            s = time.perf_counter()
            f()
            times[k].append(time.perf_counter() - s)
        rounds += 1
    load = _busy(t0, _system_times())
    out = {}
    for k, t in times.items():
        a = np.array(t)
        out[k] = {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                  "p99": float(np.percentile(a, 99)), "min": float(a.min()), "rounds": rounds}
    return out, load


def peak_memory(f):
    """Peak bytes traced while running f once (NumPy buffers + Python objects)."""
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    f()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak - base


def rel_error(got, ref):
    got = np.asarray(got, dtype=np.complex128 if np.iscomplexobj(got) or np.iscomplexobj(ref) else np.float64)
    ref = np.asarray(ref, dtype=got.dtype)
    scale = np.max(np.abs(ref))
    return float(np.max(np.abs(got - ref)) / scale) if scale > 0 else float(np.max(np.abs(got)))


RESULTS: list[dict] = []


def record(section, case, timings, load, samples, extra=None):
    row = {"section": section, "case": case, "load": load, "samples": samples, "timings": timings}
    row.update(extra or {})
    RESULTS.append(row)
    base = timings.get("loop") or timings.get("new")
    parts = []
    for k, t in timings.items():
        thr = samples / t["p50"] / 1e6
        parts.append(f"{k}={t['p50'] * 1e3:.3f}ms({thr:.0f}MS/s)")
    if "loop" in timings and "new" in timings:
        parts.append(f"loop/new={timings['loop']['p50'] / timings['new']['p50']:.2f}")
    load_s = "n/a" if load is None else f"{load * 100:.0f}%"
    print(f"[{section}] {case}: " + " ".join(parts) + f" load={load_s}", flush=True)
    return base


# ------------------------------------------------------------------ previous 1-D path (0.9.0 package code)


def old_sosfilt(sos, x):
    """0.9.0 `filter.sosfilt`: SosFilter(sos, dtype).process(x)."""
    a = np.asarray(x)
    dtype = c.real_dtype(a.dtype)
    f = (E.SosFilterF32 if dtype == np.float32 else E.SosFilterF64)(np.ascontiguousarray(np.asarray(sos, dtype=dtype)))
    a = c.real_1d(a, "x", dtype)
    out = np.empty_like(a)
    f.process(a, out)
    return out


def old_welch(x, fs, w, noverlap):
    """0.9.0 `spectral.welch` (its `_setup` inlined), called with an array window."""
    dtype = c.real_dtype(np.asarray(x).dtype)
    a = c.real_1d(x, "x", dtype)
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError("window must be 1-D")
    p = getattr(E, f"welch_{c.suffix(dtype)}")(a, np.ascontiguousarray(w, dtype=dtype), int(noverlap), float(fs),
                                               E.Detrend.constant, E.Scaling.density)
    return np.arange(w.size // 2 + 1) * (fs / w.size), p


def old_stft(x, w, hop):
    """0.9.0 `stft` with an array window (`_stft_object` inlined)."""
    a = c.real_1d(x, "x")
    n = np.asarray(w).size
    if a.size < n:
        raise ValueError("signal shorter than one frame")
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError("window must be 1-D")
    cls = E.StftF32 if a.dtype == np.float32 else E.StftF64
    return cls(np.ascontiguousarray(w, dtype=a.dtype), int(hop)).analyze(a)


def old_mel(y, bank, n_fft, hop):
    a = np.ascontiguousarray(np.asarray(y, dtype=np.float64))   # 0.9.0 audio functions were float64-only
    return E.spectrogram_f64(a, n_fft, hop, True, 2.0, bank)


def old_mfcc(y, bank, n_fft, hop, n_mfcc):
    return E.cepstral_coefficients(old_mel(y, bank, n_fft, hop), n_mfcc, 80.0)


def old_resample(x, up, down):
    a = c.real_1d(x, "x", c.real_dtype(np.asarray(x).dtype))
    return getattr(E, f"resample_poly_{c.suffix(a.dtype)}")(a, up, down, 5.0)


def old_normalize_rms(y, rms_db=-20.0):
    a = np.asarray(y, dtype=np.float64)
    r = np.sqrt(np.mean(a * a)) if a.size else 0.0
    return a * (10 ** (rms_db / 20) / r) if r > 0 else a.copy()


def rows_loop(f, x, axis=-1):
    m = np.moveaxis(x, axis, -1)
    return [f(r) for r in m.reshape(-1, m.shape[-1])]


# ------------------------------------------------------------------ sections


def section_overhead():
    sos = dsp.filter.butter(4, 0.2)
    hann = dsp.windows.get_window("hann", 256)
    for n in (64, 256, 4096, 48000):
        x = np.random.default_rng(0).standard_normal(n)
        t, load = measure({"new": lambda: dsp.filter.sosfilt(sos, x), "loop": lambda: old_sosfilt(sos, x)},
                          min_rounds=200, max_rounds=3000, budget_s=1.5)
        record("overhead", f"sosfilt n={n}", t, load, n,
               {"delta_us": (t["new"]["p50"] - t["loop"]["p50"]) * 1e6})
        if n >= 256:
            t, load = measure({"new": lambda: dsp.spectral.welch(x, 1.0, hann, nperseg=256),
                               "loop": lambda: old_welch(x, 1.0, hann, 128)},
                              min_rounds=200, max_rounds=3000, budget_s=1.5)
            record("overhead", f"welch n={n}", t, load, n, {"delta_us": (t["new"]["p50"] - t["loop"]["p50"]) * 1e6})
            t, load = measure({"new": lambda: dsp.stft(x, hann, nperseg=256, hop=128),
                               "loop": lambda: old_stft(x, hann, 128)},
                              min_rounds=200, max_rounds=3000, budget_s=1.5)
            record("overhead", f"stft n={n}", t, load, n, {"delta_us": (t["new"]["p50"] - t["loop"]["p50"]) * 1e6})


def section_audio(batches):
    fs, n = 16000, 48000
    sos = dsp.filter.butter(4, 3000, fs=fs)
    n_fft, hop, n_mels, n_mfcc = 512, 160, 80, 40
    bank = dsp.audio.mel_filterbank(fs, n_fft, n_mels)
    hann = dsp.windows.get_window("hann", n_fft)
    for b in batches:
        x = np.random.default_rng(b).standard_normal((b, n)).astype(np.float32)
        samples = b * n
        # Low-pass.
        v = {"new": lambda: dsp.filter.sosfilt(sos, x, workers=1),
             "new_mt": lambda: dsp.filter.sosfilt(sos, x, workers=-1),
             "loop": lambda: rows_loop(lambda r: old_sosfilt(sos, r), x)}
        if scipy:
            v["scipy"] = lambda: ss.sosfilt(sos.astype(np.float32), x, axis=-1)
        t, load = measure(v)
        err = rel_error(dsp.filter.sosfilt(sos, x), ss.sosfilt(sos, x.astype(np.float64), axis=-1)) if scipy else None
        record("audio", f"lowpass batch={b}", t, load, samples,
               {"peak_bytes_new": peak_memory(v["new"]), "output_bytes": x.nbytes, "rel_error_vs_scipy_f64": err})
        # STFT (no padding; frames as scipy.signal.stft(boundary=None, padded=False)).
        v = {"new": lambda: dsp.stft(x, hann, nperseg=n_fft, hop=hop, workers=1),
             "new_mt": lambda: dsp.stft(x, hann, nperseg=n_fft, hop=hop, workers=-1),
             "loop": lambda: rows_loop(lambda r: old_stft(r, hann, hop), x)}
        if scipy:
            v["scipy"] = lambda: ss.stft(x, nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False,
                                         axis=-1)
        t, load = measure(v)
        err = None
        if scipy:
            ref = ss.stft(x.astype(np.float64), nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False)[2]
            err = rel_error(np.swapaxes(dsp.stft(x, hann, nperseg=n_fft, hop=hop), -1, -2) / hann.sum(), ref)
        out_bytes = dsp.stft(x[:1], hann, nperseg=n_fft, hop=hop).nbytes * b
        record("audio", f"stft batch={b}", t, load, samples,
               {"peak_bytes_new": peak_memory(v["new"]), "output_bytes": out_bytes, "rel_error_vs_scipy_f64": err})
        # Mel spectrogram and MFCC (no SciPy equivalent; librosa is not installed).
        mel = lambda w: dsp.audio.mel_spectrogram(x, fs, n_fft=n_fft, hop_length=hop, n_mels=n_mels, workers=w)  # noqa
        v = {"new": lambda: mel(1), "new_mt": lambda: mel(-1),
             "loop": lambda: rows_loop(lambda r: old_mel(r, bank, n_fft, hop), x)}
        t, load = measure(v)
        ref64 = old_mel(x[0].astype(np.float64), bank, n_fft, hop)
        record("audio", f"mel batch={b}", t, load, samples,
               {"peak_bytes_new": peak_memory(v["new"]), "output_bytes": mel(1).nbytes,
                "rel_error_f32_vs_f64": rel_error(mel(1)[0], ref64)})
        mf = lambda w: dsp.audio.mfcc(x, fs, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop, n_mels=n_mels, workers=w)  # noqa
        v = {"new": lambda: mf(1), "new_mt": lambda: mf(-1),
             "loop": lambda: rows_loop(lambda r: old_mfcc(r, bank, n_fft, hop, n_mfcc), x)}
        t, load = measure(v)
        record("audio", f"mfcc batch={b}", t, load, samples,
               {"peak_bytes_new": peak_memory(v["new"]), "output_bytes": mf(1).nbytes,
                "rel_error_f32_vs_f64": rel_error(mf(1)[0], old_mfcc(x[0].astype(np.float64), bank, n_fft, hop,
                                                                       n_mfcc))})


def section_robotic():
    seconds = 60
    for ch in (6, 9, 12, 32):
        for fs in (100, 500, 1000):
            n = fs * seconds
            x = np.random.default_rng(ch * fs).standard_normal((n, ch)).astype(np.float32)   # (samples, channels)
            xc = np.ascontiguousarray(x.T)                                                    # (channels, samples)
            sos = dsp.filter.butter(4, fs / 10, fs=fs)
            samples = n * ch
            v = {"new": lambda: dsp.filter.sosfilt(sos, x, axis=0),
                 "new_channels_last_layout": lambda: dsp.filter.sosfilt(sos, xc, axis=-1),
                 "loop": lambda: rows_loop(lambda r: old_sosfilt(sos, r), x, axis=0)}
            if scipy:
                v["scipy"] = lambda: ss.sosfilt(sos.astype(np.float32), x, axis=0)
            t, load = measure(v, budget_s=2.0)
            record("robotic", f"lowpass ch={ch} fs={fs}", t, load, samples,
                   {"would_copy": dsp.would_copy(x, axis=0),
                    "copy_overhead_ms": (t["new"]["p50"] - t["new_channels_last_layout"]["p50"]) * 1e3})
            v = {"new": lambda: dsp.audio.normalize_rms(x, axis=0),
                 "loop": lambda: rows_loop(old_normalize_rms, x, axis=0)}
            t, load = measure(v, budget_s=1.0)
            record("robotic", f"normalize_rms ch={ch} fs={fs}", t, load, samples)
            v = {"new": lambda: dsp.audio.resample_poly(x, 1, 2, axis=0),
                 "loop": lambda: rows_loop(lambda r: old_resample(r, 1, 2), x, axis=0)}
            if scipy:
                v["scipy"] = lambda: ss.resample_poly(x, 1, 2, axis=0)
            t, load = measure(v, budget_s=1.0)
            record("robotic", f"resample_1:2 ch={ch} fs={fs}", t, load, samples)
            w = dsp.windows.get_window("hann", fs)
            v = {"new": lambda: dsp.spectral.welch(x, fs, w, nperseg=fs, axis=0),
                 "loop": lambda: rows_loop(lambda r: old_welch(r, fs, w, fs // 2)[1], x, axis=0)}
            if scipy:
                v["scipy"] = lambda: ss.welch(x, fs, nperseg=fs, axis=0)
            t, load = measure(v, budget_s=1.0)
            record("robotic", f"welch ch={ch} fs={fs}", t, load, samples)
            # Streaming: 10 ms blocks through a stateful filter, one state per channel.
            block = max(1, fs // 100)
            blocks = [np.ascontiguousarray(x[i:i + block].T) for i in range(0, min(n, 2000 * block), block)]
            bank = dsp.filter.SosFilter(sos, np.float32, channels=ch)
            singles = [dsp.filter.SosFilter(sos, np.float32) for _ in range(ch)]
            lat_new, lat_old = [], []
            out = np.empty((ch, block), np.float32)
            for blk in blocks:                       # interleaved per block
                s = time.perf_counter()
                bank.process(blk, out=out)
                lat_new.append(time.perf_counter() - s)
                s = time.perf_counter()
                for k in range(ch):
                    singles[k].process(blk[k])
                lat_old.append(time.perf_counter() - s)
            pct = lambda a: {q: float(np.percentile(a, int(q[1:]))) for q in ("p50", "p95", "p99")}  # noqa
            RESULTS.append({"section": "robotic", "case": f"stream ch={ch} fs={fs} block={block}",
                            "new": pct(lat_new) | {"max": max(lat_new)}, "loop": pct(lat_old) | {"max": max(lat_old)}})
            print(f"[robotic] stream ch={ch} fs={fs} block={block}: new p50={np.median(lat_new) * 1e6:.1f}us "
                  f"p99={np.percentile(lat_new, 99) * 1e6:.1f}us; per-channel objects p50="
                  f"{np.median(lat_old) * 1e6:.1f}us p99={np.percentile(lat_old, 99) * 1e6:.1f}us", flush=True)


def section_scientific():
    rng = np.random.default_rng(3)
    z = (rng.standard_normal((64, 65536)) + 1j * rng.standard_normal((64, 65536))).astype(np.complex64)
    v = {"new": lambda: dsp.fft(z, axis=-1, workers=1), "new_mt": lambda: dsp.fft(z, axis=-1, workers=-1),
         "numpy": lambda: np.fft.fft(z, axis=-1)}
    if scipy:
        v["scipy"] = lambda: scipy.fft.fft(z, axis=-1, workers=1)
        v["scipy_mt"] = lambda: scipy.fft.fft(z, axis=-1, workers=-1)
    t, load = measure(v)
    record("scientific", "fft complex64 64x65536", t, load, z.size,
           {"rel_error_vs_numpy_f64": rel_error(dsp.fft(z), np.fft.fft(z.astype(np.complex128)))})
    x = rng.standard_normal((16, 1 << 20))
    w = dsp.windows.get_window("hann", 4096)
    v = {"new": lambda: dsp.spectral.welch(x, 1.0, w, nperseg=4096, workers=1),
         "new_mt": lambda: dsp.spectral.welch(x, 1.0, w, nperseg=4096, workers=-1),
         "loop": lambda: rows_loop(lambda r: old_welch(r, 1.0, w, 2048)[1], x)}
    if scipy:
        v["scipy"] = lambda: ss.welch(x, 1.0, nperseg=4096, axis=-1)
    t, load = measure(v)
    record("scientific", "welch float64 16x2^20", t, load, x.size,
           {"rel_error_vs_scipy": rel_error(dsp.spectral.welch(x, 1.0, w, nperseg=4096)[1],
                                            ss.welch(x, 1.0, nperseg=4096)[1]) if scipy else None})
    a = rng.standard_normal((8, 1 << 17))
    k = rng.standard_normal(4096)
    v = {"new": lambda: dsp.correlate(a, k, method="fft", workers=1),
         "new_mt": lambda: dsp.correlate(a, k, method="fft", workers=-1),
         "loop": lambda: [E.correlate_f64(r, k, E.ConvolutionMethod.fft) for r in a]}
    if scipy:
        v["scipy"] = lambda: ss.correlate(a, k[None, :], method="fft")
    t, load = measure(v)
    record("scientific", "correlate float64 8x2^17 by 4096", t, load, a.size,
           {"rel_error_vs_scipy": rel_error(dsp.correlate(a, k), ss.correlate(a, k[None, :])) if scipy else None})
    sos = dsp.filter.butter(8, 0.1)
    v = {"new": lambda: dsp.filter.sosfilt(sos, x, workers=1), "new_mt": lambda: dsp.filter.sosfilt(sos, x, workers=-1),
         "loop": lambda: rows_loop(lambda r: old_sosfilt(sos, r), x)}
    if scipy:
        v["scipy"] = lambda: ss.sosfilt(sos, x, axis=-1)
    t, load = measure(v)
    record("scientific", "sosfilt float64 16x2^20 order 8", t, load, x.size,
           {"rel_error_vs_scipy": rel_error(dsp.filter.sosfilt(sos, x), ss.sosfilt(sos, x)) if scipy else None})


def section_gpu():
    if "cuda" not in dsp.backends.available():
        print("[gpu] no CUDA device: not run", flush=True)
        RESULTS.append({"section": "gpu", "case": "not run", "reason": "no CUDA device"})
        return
    rng = np.random.default_rng(4)
    for rows, n in ((192, 16384), (32, 1 << 20)):
        z = (rng.standard_normal((rows, n)) + 1j * rng.standard_normal((rows, n))).astype(np.complex64)
        v = {"cpu": lambda: dsp.fft(z, workers=1), "cpu_mt": lambda: dsp.fft(z, workers=-1),
             "cuda_end_to_end": lambda: dsp.fft(z, backend="cuda")}
        t, load = measure(v)
        same = bool(np.array_equal(dsp.fft(z, backend="cuda"), dsp.fft(z)))
        record("gpu", f"fft complex64 {rows}x{n}", t, load, z.size, {"cuda_bit_identical_to_cpu": same})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--section", action="append", choices=["overhead", "audio", "robotic", "scientific", "gpu"])
    p.add_argument("--batches", default="1,8,32,128")
    p.add_argument("--json", default="phase7_results.json")
    a = p.parse_args()
    sections = a.section or ["overhead", "audio", "robotic", "scientific", "gpu"]
    meta = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": getattr(scipy, "__version__", None),
            "mddsp": dsp.__version__, "machine": platform.processor(), "cpus": os.cpu_count(),
            "platform": platform.platform(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(json.dumps(meta), flush=True)
    for s in sections:
        if s == "audio":
            section_audio([int(b) for b in a.batches.split(",")])
        else:
            globals()[f"section_{s}"]()
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": RESULTS}, f, indent=1)


if __name__ == "__main__":
    main()
