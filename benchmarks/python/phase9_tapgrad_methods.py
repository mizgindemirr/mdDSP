"""FIR coefficient gradient: direct sum vs FFT correlation (Phase 9 report).

grad_h[k] = sum_n g[n] x[n-k], k < M, per row (docs/math/differentiable-dsp.md §6).

- direct: rows_fir_tap_grad, L*M multiply-adds per row, accumulated in double.
- fft: irfft(rfft(g_pad) * conj(rfft(x_pad)))[:M] with mdDSP's real FFT,
  padded to the next power of two >= L+M-1, accumulated in the signal's
  precision.

Reports time per call (p50) and the relative error of each against a float64
direct reference, for float32 data.
"""

import time

import numpy as np
import torch

import mddsp.torch as dsp
from mddsp.torch.filters import _tap_grad_op


def fft_tap_grad(g, x, m, workers):
    n = g.shape[-1] + m - 1
    size = 1 << (n - 1).bit_length()
    gp = torch.nn.functional.pad(g, (0, size - g.shape[-1]))
    xp = torch.nn.functional.pad(x, (0, size - x.shape[-1]))
    c = dsp.irfft(dsp.rfft(gp, workers=workers) * dsp.rfft(xp, workers=workers).conj(), n=size, workers=workers)
    return c[:, :m]


def p50(f, rounds=15):
    f()
    t = []
    for _ in range(rounds):
        s = time.perf_counter()
        f()
        t.append(time.perf_counter() - s)
    return float(np.median(t))


def main():
    rows, length = 96, 16000
    gen = torch.Generator().manual_seed(0)
    g = torch.randn(rows, length, generator=gen)
    x = torch.randn(rows, length, generator=gen)
    # Saved once: torch.get_num_threads() after a 1-thread pass would be 1,
    # so the "all" rows ran PyTorch's own operations on one thread before the
    # Phase 9.4 methodology audit found it.
    all_threads = torch.get_num_threads()
    print("M      threads  direct_ms   fft_ms   err_direct   err_fft")
    for m in (15, 63, 255, 1023, 4095):
        ref = _tap_grad_op(g.double(), x.double(), m, 1)
        for workers, label in ((1, "1"), (-1, "all")):
            torch.set_num_threads(1 if workers == 1 else all_threads)
            td = p50(lambda: _tap_grad_op(g, x, m, workers))
            tf = p50(lambda: fft_tap_grad(g, x, m, workers))
            ed = float((_tap_grad_op(g, x, m, 1).double() - ref).norm() / ref.norm())
            ef = float((fft_tap_grad(g, x, m, 1).double() - ref).norm() / ref.norm())
            print(f"{m:5d}  {label:7s}  {td * 1e3:8.2f}  {tf * 1e3:8.2f}   {ed:.2e}    {ef:.2e}", flush=True)


if __name__ == "__main__":
    main()
