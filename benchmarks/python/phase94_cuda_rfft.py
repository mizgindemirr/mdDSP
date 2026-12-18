"""Phase 9.4: mddsp.torch rfft/irfft on CUDA against torch.fft (cuFFT).

Times (CUDA events, median of 50 after 3 warm-up calls) rfft, irfft and
rfft forward+backward, and the peak CUDA allocator memory of one rfft, for
mdDSP's native kernels (through mddsp.torch) and for torch.fft. cuFFT is
used here as a reference only; mdDSP never calls it.

Phase 9.4 used this script twice: on the shipped path (full-size complex
transform of the real input, cropped; phase94_cuda_rfft_before.json) and on
an experimental half-size packing (N/2 complex transform plus a separation
step written with PyTorch element-wise operations) that was measured slower
for all but the largest batch and therefore removed again
(phase94_cuda_rfft_halfsize_rejected.json; see
docs/audit/phase9-performance-validation.md).

Usage: python phase94_cuda_rfft.py out.json
"""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regression_suite import environment  # noqa: E402
import mddsp.torch as t  # noqa: E402


def ev(f, k=50):
    for _ in range(3): f()
    torch.cuda.synchronize()
    es=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(k)]
    for a,b in es: a.record(); f(); b.record()
    torch.cuda.synchronize(); return float(np.median([a.elapsed_time(b) for a,b in es]))


res=[]
for (B,n) in [(64,65536),(256,4096),(8,32768),(1,2**20),(64,1024)]:
    x=torch.randn(B,n,device='cuda'); X=torch.fft.rfft(x)
    x.requires_grad_(True)
    r={"batch":B,"n":n,
       "rfft_ms":ev(lambda: t.rfft(x.detach())),"torch_rfft_ms":ev(lambda: torch.fft.rfft(x.detach())),
       "irfft_ms":ev(lambda: t.irfft(X,n=n)),"torch_irfft_ms":ev(lambda: torch.fft.irfft(X,n=n))}
    def fb(): t.rfft(x).abs().sum().backward()
    def fbt(): torch.fft.rfft(x).abs().sum().backward()
    r["rfft_fwd_bwd_ms"]=ev(fb,20); r["torch_rfft_fwd_bwd_ms"]=ev(fbt,20)
    torch.cuda.reset_peak_memory_stats(); base=torch.cuda.memory_allocated(); t.rfft(x.detach()); torch.cuda.synchronize()
    r["rfft_peak_MiB"]=(torch.cuda.max_memory_allocated()-base)/2**20
    torch.cuda.reset_peak_memory_stats(); base=torch.cuda.memory_allocated(); torch.fft.rfft(x.detach()); torch.cuda.synchronize()
    r["torch_rfft_peak_MiB"]=(torch.cuda.max_memory_allocated()-base)/2**20
    res.append(r); print(json.dumps(r))
with open(sys.argv[1], "w") as fh:
    json.dump({"environment": environment(), "gpu": torch.cuda.get_device_name(0), "unit": "ms (median of CUDA-event timings)", "rows": res}, fh, indent=1)
