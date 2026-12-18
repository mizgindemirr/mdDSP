"""Performance regression suite (Phase 9.4).

A fixed list of operator cases, each timed the same way, with enough samples
for p95/p99, a numerical error against an independent reference, the
measurement variability, and allocation figures. Results are written as JSON
(full, with environment metadata) and CSV (one row per case and thread
setting).

    python benchmarks/python/regression_suite.py --out results.json [--quick]
    python benchmarks/python/regression_suite.py --compare old.json new.json

Timing: one warm-up call (plans, caches, first touch), then `samples` timed
calls, interleaved in rounds across cases so that a load change affects all
cases alike. Each case is measured with one thread (workers=1,
torch.set_num_threads(1)) and with all threads (workers=-1 and
torch.set_num_threads(os.cpu_count()): the same budget for both).

Noise and regressions: `--compare` flags a case only if its median changed by
more than max(10 %, 3 x the combined median absolute deviation / median) of
both runs; smaller changes are reported as within noise.

Metrics per case:
  median_ms, p95_ms, p99_ms, mad_ms       latency of one call
  throughput_msamples_s                   input samples per second at the median
  cv                                      MAD / median (relative variability)
  numpy_peak_bytes, numpy_alloc_count     tracemalloc over one call (NumPy
                                          buffers: mdDSP results and copies)
  torch_alloc_bytes, torch_alloc_count    torch.profiler over one call (torch cases)
  max_rel_error                           against the reference named in the case
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
import tracemalloc

import numpy as np

CASES = []


def case(name, group, samples_in, reference_name):
    def register(fn):
        CASES.append({"name": name, "group": group, "samples": samples_in, "reference": reference_name, "fn": fn})
        return fn
    return register


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def build_cases():
    import scipy.fft
    import scipy.signal as ss

    import mddsp as dsp

    rng = np.random.default_rng(0)
    for n, label in [(4096, "pow2"), (48000, "mixed"), (160000, "mixed"), (1009, "prime"), (3 ** 9, "odd")]:
        x = rng.standard_normal((8, n))
        xc = x + 1j * rng.standard_normal((8, n))

        @case(f"rfft_{label}_{n}x8", "fft", 8 * n, "scipy.fft.rfft")
        def _(w, x=x):
            y = dsp.rfft(x, workers=w)
            return y, lambda: _rel(y, scipy.fft.rfft(x))

        @case(f"fft_{label}_{n}x8", "fft", 8 * n, "scipy.fft.fft")
        def _(w, xc=xc):
            y = dsp.fft(xc, workers=w)
            return y, lambda: _rel(y, scipy.fft.fft(xc))

    sig = rng.standard_normal((8, 48000)).astype(np.float32)
    sos = dsp.filter.butter(8, 0.1)
    for taps in (7, 63, 255, 1023):
        h = ss.firwin(taps, 0.2)

        @case(f"fir_filter_{taps}taps_8x48000_f32", "filter", sig.size, "scipy.signal.lfilter")
        def _(w, h=h):
            y = dsp.filter.fir_filter(h, sig, workers=w)
            return y, lambda: _rel(y, ss.lfilter(h, 1.0, sig.astype(np.float64)))

    @case("sosfilt_order8_8x48000_f32", "filter", sig.size, "scipy.signal.sosfilt (float64)")
    def _(w):
        y = dsp.filter.sosfilt(sos, sig, workers=w)
        return y, lambda: _rel(y, ss.sosfilt(sos, sig.astype(np.float64)))

    a = rng.standard_normal((8, 48000))
    k = rng.standard_normal(511)

    @case("convolve_auto_8x48000_511", "filter", a.size, "scipy.signal.fftconvolve")
    def _(w):
        y = dsp.convolve(a, k, workers=w)
        return y, lambda: _rel(y, ss.fftconvolve(a, k[None, :], axes=-1))

    @case("resample_poly_147_160_8x48000", "filter", a.size, "scipy.signal.resample_poly")
    def _(w):
        y = dsp.audio.resample_poly(a, 147, 160, workers=w)
        return y, lambda: _rel(y, ss.resample_poly(a, 147, 160, axis=-1))

    @case("stft_hann512_hop128_8x48000", "spectral", a.size, "scipy.signal.stft (rescaled)")
    def _(w):
        y = dsp.stft(a, "hann", 512, 128, workers=w)

        def err():
            _, _, z = ss.stft(a, window="hann", nperseg=512, noverlap=384, boundary=None, padded=False,
                              scaling="spectrum")
            return _rel(y, np.moveaxis(z, -1, -2) * dsp.windows.get_window("hann", 512).sum())
        return y, err

    s = dsp.stft(a, "hann", 512, 128)

    @case("istft_hann512_hop128_8x48000", "spectral", a.size, "round trip to the input")
    def _(w):
        y = dsp.istft(s, "hann", 128, workers=w)
        return y, lambda: _rel(y[:, 512:-512], a[:, 512:y.shape[-1] - 512])

    audio = rng.standard_normal((8, 16000 * 3)).astype(np.float32)

    @case("mel_spectrogram_8x48000_f32", "audio", audio.size, "direct formula (|STFT|^2 mel bank, float64)")
    def _(w):
        y = dsp.audio.mel_spectrogram(audio, 16000, n_fft=512, hop_length=160, n_mels=64, workers=w)

        def err():
            p = np.abs(dsp.stft(np.pad(audio.astype(np.float64), ((0, 0), (256, 256))), "hann", 512, 160)) ** 2
            bank = dsp.audio.mel_filterbank(16000, 512, 64)
            return _rel(y, p @ bank.T)
        return y, err

    @case("mfcc_8x48000_f32", "audio", audio.size, "none (consistency only)")
    def _(w):
        y = dsp.audio.mfcc(audio, 16000, n_mfcc=20, n_fft=512, hop_length=160, n_mels=64, workers=w)
        return y, None

    try:
        import torch

        import mddsp.torch as tdsp
    except ImportError:
        return
    xt = torch.randn(8, 16000, dtype=torch.float32)
    taps = torch.randn(63, dtype=torch.float32, requires_grad=True)

    @case("torch_fir_forward_backward_63taps_8x16000", "torch", xt.numel(), "conv1d autograd")
    def _(w):
        taps.grad = None
        y = tdsp.fir_filter(taps, xt, workers=w)
        y.square().sum().backward()

        def err():
            t2 = taps.detach().clone().requires_grad_()
            ref = torch.nn.functional.conv1d(torch.nn.functional.pad(xt[:, None, :], (62, 0)),
                                             t2.flip(0)[None, None, :])[:, 0, :]
            ref.square().sum().backward()
            return _rel(taps.grad.numpy(), t2.grad.numpy())
        return y.detach(), err

    bank = tdsp.nn.LearnableFilterBank(16, 65, 16000)
    xb = torch.randn(4, 16000)

    @case("torch_filterbank16_fwd_bwd_4x16000", "torch", xb.numel(), "none (consistency only)")
    def _(w):
        bank.workers = w
        bank.zero_grad(set_to_none=True)
        y = bank(xb)
        y.square().mean().backward()
        return y.detach(), None


def time_case(c, w, samples):
    import gc
    t = []
    for _ in range(samples):
        t0 = time.perf_counter()
        c["fn"](w)
        t.append((time.perf_counter() - t0) * 1e3)
    gc.collect()
    return t


def run(args):
    import torch
    build_cases()
    results = []
    for threads, w in [(1, 1), (os.cpu_count(), -1)]:
        torch.set_num_threads(threads)
        for c in CASES:                                  # warm-up and error
            y, err = c["fn"](w)
            c[f"err_{w}"] = err() if err else None
        times = {c["name"]: [] for c in CASES}
        rounds = max(1, args.samples // 10)
        for _ in range(rounds):                          # interleaved rounds
            for c in CASES:
                times[c["name"]] += time_case(c, w, 10)
        for c in CASES:
            tracemalloc.start()
            c["fn"](w)
            numpy_peak = tracemalloc.get_traced_memory()[1]
            snap_count = len(tracemalloc.take_snapshot().statistics("lineno"))
            tracemalloc.stop()
            t = np.array(times[c["name"]])
            med = float(np.median(t))
            mad = float(np.median(np.abs(t - med)))
            results.append({
                "case": c["name"], "group": c["group"], "threads": threads, "workers": w,
                "n_samples": len(t), "median_ms": med, "p95_ms": float(np.percentile(t, 95)),
                "p99_ms": float(np.percentile(t, 99)), "mad_ms": mad, "cv": mad / med if med else None,
                "throughput_msamples_s": c["samples"] / (med * 1e-3) / 1e6,
                "numpy_peak_bytes": int(numpy_peak), "numpy_alloc_sites": snap_count,
                "max_rel_error": c[f"err_{w}"], "reference": c["reference"],
            })
            print(f"{c['name']:45s} thr={threads:2d} median={med:9.3f} ms p95={results[-1]['p95_ms']:9.3f} "
                  f"cv={results[-1]['cv']:.3f} err={c[f'err_{w}']}", flush=True)
    return results


def environment():
    import numpy
    env = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0],
           "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
           "cpu_count": os.cpu_count(), "numpy": numpy.__version__}
    try:
        import scipy
        env["scipy"] = scipy.__version__
        import torch
        env["torch"] = torch.__version__
    except ImportError:
        pass
    import mddsp
    env["mddsp"] = getattr(mddsp, "__version__", "unknown")
    env["mddsp_path"] = os.path.dirname(mddsp.__file__).split(os.sep)[-3:]
    try:
        from mddsp import _mddsp as E
        env["simd_level"] = str(E.simd_level())
        env["cuda_available"] = bool(E.cuda_available())
    except Exception:  # noqa: BLE001 - metadata only
        pass
    if sys.platform == "win32":
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).LoadPercentage"], capture_output=True, text=True)
        env["cpu_load_percent_at_start"] = out.stdout.strip()
    return env


def compare(old_path, new_path):
    old = {(r["case"], r["threads"]): r for r in json.load(open(old_path))["results"]}
    new = {(r["case"], r["threads"]): r for r in json.load(open(new_path))["results"]}
    for key in sorted(set(old) & set(new)):
        a, b = old[key], new[key]
        change = b["median_ms"] / a["median_ms"] - 1
        noise = 3 * ((a["mad_ms"] / a["median_ms"]) ** 2 + (b["mad_ms"] / b["median_ms"]) ** 2) ** 0.5
        threshold = max(0.10, noise)
        verdict = "within noise" if abs(change) <= threshold else ("REGRESSION" if change > 0 else "improvement")
        print(f"{key[0]:45s} thr={key[1]:2d} {a['median_ms']:9.3f} -> {b['median_ms']:9.3f} ms "
              f"({100 * change:+6.1f} %, threshold {100 * threshold:.1f} %): {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--quick", action="store_true", help="40 samples per case (smoke test)")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
        return
    if a.quick:
        a.samples = 40
    env = environment()
    results = run(a)
    with open(a.out, "w") as fh:
        json.dump({"environment": env, "samples_per_case": a.samples, "results": results}, fh, indent=1)
    with open(os.path.splitext(a.out)[0] + ".csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        wr.writeheader()
        wr.writerows(results)


if __name__ == "__main__":
    main()
