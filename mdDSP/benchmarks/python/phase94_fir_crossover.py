"""Phase 9.4: direct versus FFT FIR filtering, and what method="auto" picks.

For each filter length and signal configuration, `fir_filter(method="direct")`
and `fir_filter(method="fft")` are timed in interleaved rounds (each round times
5 calls of one method, then 5 of the other; median over `--rounds` rounds),
with one thread and with all threads (PyTorch and mdDSP given the same
count); the choice of `method="auto"` under the rule in force
(`mddsp.filter._FIR_FFT_MIN_TAPS`, recorded in the output; before Phase 9.4
the cost model of `mddsp.choose_convolution_method`) is compared with the
faster measured method. The torch coefficient gradient (rule
`_tap_grad_threshold`) is measured the same way.

The first run (Phase 9.4, before the methodology audit) timed the two methods
back to back; its data was kept as phase94_fir_crossover_sequential.json.

    python benchmarks/python/phase94_fir_crossover.py --out fir.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regression_suite import environment  # noqa: E402

TAPS = (7, 15, 31, 63, 127, 255, 511, 1023)
SIGNALS = {"1x48000": (1, 48000), "8x48000": (8, 48000), "64x4800": (64, 4800), "1x4800": (1, 4800)}


def median_times(fa, fb, rounds):
    """Medians (ms) of fa and fb, timed in alternating blocks of 5 calls."""
    fa()
    fb()
    ta, tb = [], []
    for _ in range(rounds):
        for f, t in ((fa, ta), (fb, tb)):
            t0 = time.perf_counter()
            for _ in range(5):
                f()
            t.append((time.perf_counter() - t0) / 5 * 1e3)
    return float(np.median(ta)), float(np.median(tb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=15)
    a = ap.parse_args()
    import torch

    import mddsp as dsp
    import mddsp.torch as tdsp
    from mddsp.torch import filters as tf
    rng = np.random.default_rng(0)
    rows = []
    for threads, w in [(1, 1), (os.cpu_count(), -1)]:
        torch.set_num_threads(threads)
        for sname, (b, n) in SIGNALS.items():
            x = rng.standard_normal((b, n)).astype(np.float32)
            for m in TAPS:
                h = rng.standard_normal(m)
                td, tfft = median_times(lambda: dsp.filter.fir_filter(h, x, workers=threads, method="direct"),
                                        lambda: dsp.filter.fir_filter(h, x, workers=threads, method="fft"), a.rounds)
                auto = "fft" if m >= dsp.filter._FIR_FFT_MIN_TAPS else "direct"
                best = "direct" if td <= tfft else "fft"
                rows.append({"op": "fir_filter", "threads": threads, "signal": sname, "taps": m,
                             "direct_ms": td, "fft_ms": tfft, "auto_choice": auto, "faster": best,
                             "auto_penalty": (max(td, tfft) / min(td, tfft)) if auto != best else 1.0})
                print(json.dumps(rows[-1]), flush=True)
        # Coefficient gradient of the torch FIR (shared taps): direct kernel vs FFT path.
        for sname, (b, n) in [("8x16000", (8, 16000)), ("1x16000", (1, 16000))]:
            g = torch.randn(b, n)
            xx = torch.randn(b, n)
            for m in TAPS:
                td, tfft = median_times(lambda: tf._tap_grad_op(g, xx, m, w),
                                        lambda: tf._tap_grad_fft(g, xx, m, w), a.rounds)
                thr = tf._tap_grad_threshold(w, b)
                choice = "fft" if m >= thr else "direct"
                best = "direct" if td <= tfft else "fft"
                rows.append({"op": "tap_grad", "threads": threads, "signal": sname, "taps": m, "direct_ms": td,
                             "fft_ms": tfft, "auto_choice": choice, "faster": best,
                             "auto_penalty": (max(td, tfft) / min(td, tfft)) if choice != best else 1.0})
                print(json.dumps(rows[-1]), flush=True)
    with open(a.out, "w") as fh:
        json.dump({"environment": environment(), "method": "interleaved blocks of 5 calls, median of rounds",
                   "rounds": a.rounds,
                   "rule": {"fir_filter_fft_min_taps": dsp.filter._FIR_FFT_MIN_TAPS,
                            "tap_grad_fft_min_taps": dict((str(k), v) for k, v in tf._TAP_GRAD_FFT_MIN_TAPS.items())},
                   "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
