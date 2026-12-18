"""Fourier transforms on tensors: fft, ifft, rfft, irfft, stft, istft.

CPU: the mdDSP batch transforms on zero-copy views of the tensors.

CUDA (fft, ifft, rfft, irfft): mdDSP's GPU FFT (cuda::FftPlan) runs directly
on the tensor's device memory, on PyTorch's current stream, without host
transfers or synchronisation. Lengths must be powers of two. fft and ifft
are bit-identical to the CPU fft and ifft. irfft builds the Hermitian
extension and runs the inverse complex FFT, so it agrees with the CPU irfft
within the FFT error bound, not bit for bit. On the GPU, rfft is the complex FFT of the
input promoted to complex, cut to n//2+1 bins: it is bit-identical to
``fft(x.to(complex))[..., :n//2+1]`` on the CPU, but not to the CPU rfft,
which uses a half-length packing algorithm (agreement within rounding).
"""

import functools
from typing import Optional

import numpy as np
import torch

from .. import _common as c
from .. import _layout as _L
from .. import _mddsp as _ext
from .. import transforms as _np_transforms
from ..windows import get_window
from . import _ops
from .interoperability import empty_result, from_numpy, to_numpy

__all__ = ["fft", "ifft", "irfft", "istft", "rfft", "stft"]

_NORMS = ("backward", "ortho", "forward")


def _norm(norm):
    n = "backward" if norm is None else norm
    if n not in _NORMS:
        raise ValueError(f"norm must be one of {_NORMS}, got {norm!r}")
    return n


def _workers(w):
    return _L.workers(w)


_COMPLEX_OF = {torch.float32: torch.complex64, torch.float16: torch.complex64, torch.complex64: torch.complex64}


def _complex_dtype(dtype):
    return _COMPLEX_OF.get(dtype, torch.complex128)


def _real_dtype(dtype):
    return torch.float32 if dtype in (torch.float32, torch.float16) else torch.float64


def _moved_empty(shape, dim, dtype, device):
    """Empty tensor laid out as mdDSP returns results: the transform axis
    last in memory, then moved back to `dim` (a view, as in the CPU kernels)."""
    dim = dim % len(shape)
    moved = list(shape)
    moved.append(moved.pop(dim))
    return torch.empty(moved, dtype=dtype, device=device).movedim(-1, dim)


# ------------------------------------------------------------------ CUDA FFT


@functools.lru_cache(maxsize=32)
def _cuda_plan(n: int, double: bool, device: int):
    cls = _ext.CudaFftPlanC128 if double else _ext.CudaFftPlanC64
    return cls(n, device)


def _cuda_fft(x: torch.Tensor, dim: int, norm: str, inverse: bool) -> torch.Tensor:
    if not _ext.cuda_built():
        raise RuntimeError("mdDSP was built without the CUDA backend")
    # Same dtype rule as the CPU (_complex_dtype): float16 -> complex64, other
    # non-float32 types -> complex128; the conversion is done on the device.
    # float16 raised TypeError here although the CPU accepted it (Phase 9.6, B8).
    ctype = _complex_dtype(x.dtype)
    device = x.device.index if x.device.index is not None else torch.cuda.current_device()
    # Transform axis last and contiguous: a device-side copy when it is not
    # (dim not last, strided, or real input promoted to complex).
    # resolve_conj/resolve_neg: `z.conj()` and negative views are lazy flags
    # on the same memory, which `.to()`/`.contiguous()` keep and the raw
    # pointer below cannot see; without them fft(z.conj()) computed fft(z)
    # (audit H4). They copy only when a flag is set.
    xc = x.movedim(dim, -1).to(ctype).resolve_conj().resolve_neg().contiguous()
    n = xc.shape[-1]
    if n == 0 or n & (n - 1):
        raise ValueError(f"mdDSP's CUDA FFT supports power-of-two lengths only, got {n}")
    out = torch.empty_like(xc)
    batch = xc.numel() // n
    if batch:
        plan = _cuda_plan(n, ctype == torch.complex128, device)
        ws_size = plan.workspace_size(batch)
        ws = torch.empty(ws_size, dtype=ctype, device=x.device) if ws_size else None
        stream = torch.cuda.current_stream(device).cuda_stream
        direction = _ext.Direction.inverse if inverse else _ext.Direction.forward
        # Enqueued on PyTorch's current stream; `xc`, `out` and `ws` are
        # tensors from PyTorch's caching allocator on that stream, so their
        # memory is not reused before these kernels complete.
        plan.execute_device(xc.data_ptr(), out.data_ptr(), batch, direction, c.norm(norm),
                            ws.data_ptr() if ws is not None else 0, stream)
    return out.movedim(-1, dim)


# ------------------------------------------------------------------ helpers for the VJPs
#
# Derivations: docs/math/differentiable-dsp.md. Every backward uses the
# mdDSP operators below (or PyTorch tensor operations), so it is itself
# differentiable: second derivatives are again transforms.

_SWAP = {"backward": "forward", "forward": "backward", "ortho": "ortho"}

# Relative floor of the ISTFT normaliser, as mddsp::nola_threshold in
# include/mddsp/transforms/stft.hpp.
_NOLA_THRESHOLD = 1e-10


def _bin_weights(n: int, bins: int, value: float, ndim: int, dim: int, dtype, device):
    """Weights along `dim` (length `bins`): `value` at DC and, for even n, at
    Nyquist; 1 elsewhere. Broadcastable against a tensor with `ndim` dims."""
    w = torch.ones(bins, dtype=dtype, device=device)
    w[0] = value
    if n % 2 == 0 and bins == n // 2 + 1:
        w[-1] = value
    shape = [1] * ndim
    shape[dim % ndim] = bins
    return w.reshape(shape)


def _resize_bins(z: torch.Tensor, dim: int, m: int) -> torch.Tensor:
    """Crop or zero-pad `z` along `dim` to m entries (differentiable)."""
    have = z.shape[dim]
    if have == m:
        return z
    if have > m:
        return z.narrow(dim, 0, m)
    pad_shape = list(z.shape)
    pad_shape[dim] = m - have
    return torch.cat([z, z.new_zeros(pad_shape)], dim=dim)


# ------------------------------------------------------------------ fft / ifft


def _fft_cpu(x: torch.Tensor, dim: int, norm: str, inverse: bool, workers: int) -> torch.Tensor:
    f = _np_transforms.ifft if inverse else _np_transforms.fft
    if x.dim() == 0:
        raise ValueError("expected a tensor with at least one dimension")
    out = empty_result(x.shape, dim, _complex_dtype(x.dtype))
    f(to_numpy(x), norm=norm, axis=dim, workers=workers, out=to_numpy(out))
    return out


def _fft_cuda(x: torch.Tensor, dim: int, norm: str, inverse: bool, workers: int) -> torch.Tensor:
    return _cuda_fft(x, dim, norm, inverse)


def _fft_fake(x, dim, norm, inverse, workers):
    return _moved_empty(x.shape, dim, _complex_dtype(x.dtype), x.device)


def _fft_setup(ctx, inputs, output):
    x, ctx.dim, ctx.norm, ctx.inverse, ctx.workers = inputs
    ctx.real_input = not x.is_complex()


def _fft_backward(ctx, g):
    # (s F)^H = ifft with the swapped normalisation, and vice versa (§2).
    grad = _fft_op(g, ctx.dim, _SWAP[ctx.norm], not ctx.inverse, ctx.workers)
    return (grad.real if ctx.real_input else grad), None, None, None, None


_fft_op = _ops.define("fft", _fft_cpu, _fft_fake, cuda=_fft_cuda, backward=_fft_backward, setup_context=_fft_setup)


# ------------------------------------------------------------------ rfft / irfft


def _rfft_cpu(x: torch.Tensor, dim: int, norm: str, workers: int) -> torch.Tensor:
    if x.dim() == 0:
        raise ValueError("expected a tensor with at least one dimension")
    shape = list(x.shape)
    shape[dim] = shape[dim] // 2 + 1
    out = empty_result(shape, dim, _complex_dtype(x.dtype))
    _np_transforms.rfft(to_numpy(x), norm=norm, axis=dim, workers=workers, out=to_numpy(out))
    return out


def _rfft_cuda(x: torch.Tensor, dim: int, norm: str, workers: int) -> torch.Tensor:
    # The full complex transform of the real input, cropped. A half-size
    # transform with the separation done by PyTorch element-wise operations
    # was measured in Phase 9.4 and rejected: it was 1.2-2x slower for all but
    # the largest batch (kernel launches dominate), and did not lower the peak
    # memory (docs/audit/phase9-performance-validation.md).
    if x.is_complex():
        raise TypeError("rfft needs real input")
    full = _cuda_fft(x, dim, norm, False)
    n = x.shape[dim]
    return full.narrow(dim, 0, n // 2 + 1).movedim(dim, -1).contiguous().movedim(-1, dim)


def _rfft_fake(x, dim, norm, workers):
    shape = list(x.shape)
    shape[dim] = shape[dim] // 2 + 1
    return _moved_empty(shape, dim, _complex_dtype(x.dtype), x.device)


def _rfft_setup(ctx, inputs, output):
    x, ctx.dim, ctx.norm, ctx.workers = inputs
    ctx.n = x.shape[ctx.dim]
    ctx.ndim = x.dim()


def _rfft_backward(ctx, g):
    # grad_x = 1/2 irfft_{swap(norm)}(g') with DC (and even Nyquist) doubled (§3.1).
    w = _bin_weights(ctx.n, ctx.n // 2 + 1, 2.0, ctx.ndim, ctx.dim, g.real.dtype, g.device)
    grad = _irfft_op(g * w, ctx.n, ctx.dim, _SWAP[ctx.norm], ctx.workers)
    return 0.5 * grad, None, None, None


_rfft_op = _ops.define("rfft", _rfft_cpu, _rfft_fake, cuda=_rfft_cuda, backward=_rfft_backward,
                       setup_context=_rfft_setup)


def _irfft_cpu(x: torch.Tensor, n: int, dim: int, norm: str, workers: int) -> torch.Tensor:
    shape = list(x.shape)
    shape[dim] = n
    # float16 input is computed in single precision, as the NumPy API does
    # (a float64 output made irfft of float16 raise; Phase 9.2).
    single = x.dtype in (torch.complex64, torch.float32, torch.float16)
    out = empty_result(shape, dim, torch.float32 if single else torch.float64)
    _np_transforms.irfft(to_numpy(x), n=n, norm=norm, axis=dim, workers=workers, out=to_numpy(out))
    return out


def _irfft_cuda(x: torch.Tensor, n: int, dim: int, norm: str, workers: int) -> torch.Tensor:
    # Hermitian extension built on the device (PyTorch tensor operations),
    # then mdDSP's complex inverse FFT on the device; nothing goes to the host.
    if n == 0 or n & (n - 1):
        raise ValueError(f"mdDSP's CUDA FFT supports power-of-two lengths only, got {n}")
    m = n // 2 + 1
    z = _resize_bins(x.movedim(dim, -1).to(_complex_dtype(x.dtype)), -1, m)
    dc = z[..., :1].real.to(z.dtype)
    if n % 2 == 0:   # DC, bins 1..m-2, Nyquist (real), mirrored 1..m-2
        ny = z[..., m - 1:m].real.to(z.dtype)
        full = torch.cat([dc, z[..., 1:m - 1], ny, z[..., 1:m - 1].flip(-1).conj()], dim=-1)
    else:            # odd n (only n = 1 among powers of two): no Nyquist bin.
        # Bin 0 was taken as both DC and Nyquist, giving 2 samples for n = 1
        # and a doubled rfft gradient (Phase 9.1 audit L31, Phase 9.2).
        full = torch.cat([dc, z[..., 1:m], z[..., 1:m].flip(-1).conj()], dim=-1)
    return _cuda_fft(full, -1, norm, True).real.contiguous().movedim(-1, dim)


def _irfft_fake(x, n, dim, norm, workers):
    shape = list(x.shape)
    shape[dim] = n
    real = torch.float32 if x.dtype in (torch.complex64, torch.float32, torch.float16) else torch.float64
    return _moved_empty(shape, dim, real, x.device)


def _irfft_setup(ctx, inputs, output):
    x, ctx.n, ctx.dim, ctx.norm, ctx.workers = inputs
    ctx.m = x.shape[ctx.dim]
    ctx.ndim = x.dim()


def _irfft_backward(ctx, g):
    # grad_z = c * rfft_{swap(norm)}(g), c = 1 at DC and even Nyquist, 2 elsewhere (§3.2);
    # bins dropped by the forward crop get zero gradient.
    spec = _rfft_op(g, ctx.dim, _SWAP[ctx.norm], ctx.workers)
    c = 2.0 * _bin_weights(ctx.n, ctx.n // 2 + 1, 0.5, ctx.ndim, ctx.dim, g.dtype, g.device)
    return _resize_bins(spec * c, ctx.dim, ctx.m), None, None, None, None


_irfft_op = _ops.define("irfft", _irfft_cpu, _irfft_fake, cuda=_irfft_cuda, backward=_irfft_backward,
                        setup_context=_irfft_setup)


# ------------------------------------------------------------------ stft / istft


def _stft_cpu(x: torch.Tensor, window: torch.Tensor, hop: int, dim: int, workers: int) -> torch.Tensor:
    return from_numpy(np.asarray(_np_transforms.stft(to_numpy(x), to_numpy(window), hop=hop, axis=dim,
                                                     workers=workers)))


def _check_frames(window, hop, name):
    """Checks shared by the real and the fake kernels: a fake kernel that
    skipped them gave torch.compile / FakeTensor shapes for calls the real
    kernel rejects (Phase 9.1 audit, L33)."""
    if window.dim() != 1 or window.shape[0] < 1:
        raise ValueError(f"{name}: window must be a non-empty 1-D tensor")
    if not 1 <= hop <= window.shape[0]:
        raise ValueError(f"{name}: hop must be in [1, {window.shape[0]}], got {hop}")


def _stft_fake(x, window, hop, dim, workers):
    _check_frames(window, hop, "stft")
    n = window.shape[0]
    length = x.shape[dim]
    if length < n:
        raise ValueError(f"stft: signal ({length} samples) is shorter than one frame ({n})")
    frames = 1 + (length - n) // hop
    lead = [s for i, s in enumerate(x.shape) if i != dim % x.dim()]
    return x.new_empty(lead + [frames, n // 2 + 1], dtype=_complex_dtype(x.dtype))


def _overlap_add(frames: torch.Tensor, hop: int, length: int) -> torch.Tensor:
    """sum_t P_t^T frames[..., t, :]: frame t added at offset t*hop (the
    adjoint of Tensor.unfold(-1, N, hop)); differentiable."""
    lead = frames.shape[:-2]
    t, n = frames.shape[-2], frames.shape[-1]
    cols = frames.reshape(-1, t, n).transpose(1, 2)                       # (B, N, T)
    out = torch.nn.functional.fold(cols, output_size=(1, length), kernel_size=(1, n), stride=(1, hop))
    return out.reshape(*lead, length)


def _stft_setup(ctx, inputs, output):
    # Saved only what the requested gradients need: the window for grad_x,
    # the signal for grad_w.
    x, window, ctx.hop, ctx.dim, ctx.workers = inputs
    ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, window if ctx.needs_input_grad[0] else None)
    ctx.length = x.shape[ctx.dim]
    ctx.n_frame = window.shape[0]


def _stft_backward(ctx, g):
    # r_t = 1/2 irfft_forward(G_t'), grad_x = OLA(w * r), grad_w = sum_t r_t * frame_t (§4).
    x, window = ctx.saved_tensors
    n = ctx.n_frame
    w2 = _bin_weights(n, g.shape[-1], 2.0, g.dim(), -1, g.real.dtype, g.device)
    r = 0.5 * _irfft_op(g * w2, n, -1, "forward", ctx.workers)                 # (lead..., T, N)
    grad_x = grad_w = None
    if ctx.needs_input_grad[0]:
        grad_x = _overlap_add(window * r, ctx.hop, ctx.length).movedim(-1, ctx.dim)
    if ctx.needs_input_grad[1]:
        frames = x.movedim(ctx.dim, -1).unfold(-1, n, ctx.hop)
        grad_w = (r * frames).reshape(-1, n).sum(0)
    return grad_x, grad_w, None, None, None


_stft_op = _ops.define("stft", _stft_cpu, _stft_fake, backward=_stft_backward, setup_context=_stft_setup)


def _istft_cpu(z: torch.Tensor, window: torch.Tensor, hop: int, workers: int) -> torch.Tensor:
    return from_numpy(np.asarray(_np_transforms.istft(to_numpy(z), to_numpy(window), hop=hop,
                                                      nperseg=window.shape[0], workers=workers)))


def _istft_fake(z, window, hop, workers):
    _check_frames(window, hop, "istft")
    frames = z.shape[-2]
    n = window.shape[0]
    if n // 2 + 1 != z.shape[-1]:
        raise ValueError(f"istft: {z.shape[-1]} bins do not match a frame length of {n}")
    length = n + (frames - 1) * hop if frames else 0
    # Same rule as the real kernel (complex_dtype of the input): single
    # precision for complex64 and for float32/float16 input.
    single = z.dtype in (torch.complex64, torch.float32, torch.float16)
    return z.new_empty(list(z.shape[:-2]) + [length], dtype=torch.float32 if single else torch.float64)


def _istft_setup(ctx, inputs, output):
    z, window, ctx.hop, ctx.workers = inputs
    ctx.save_for_backward(window)
    ctx.frames = z.shape[-2]


def _istft_backward(ctx, g):
    # grad_Z = c * rfft_forward(w * P_t (g / D)), zero where the forward sets the
    # sample to 0: D <= 1e-10 max(D) (mddsp::nola_threshold, §5). The mask
    # was D > 0, which gave gradients up to 5.5e4 for samples whose output is
    # identically 0 (Phase 9.2).
    (window,) = ctx.saved_tensors
    n = window.shape[0]
    length = g.shape[-1]
    d = _overlap_add((window * window).expand(ctx.frames, n), ctx.hop, length)
    covered = d > _NOLA_THRESHOLD * d.max()
    q = torch.where(covered, g / torch.where(covered, d, torch.ones_like(d)), torch.zeros_like(g))
    u = window * q.unfold(-1, n, ctx.hop)                                     # (lead..., T, N)
    spec = _rfft_op(u, -1, "forward", ctx.workers)
    c = 2.0 * _bin_weights(n, n // 2 + 1, 0.5, spec.dim(), -1, g.dtype, g.device)
    return spec * c, None, None, None


_istft_op = _ops.define("istft", _istft_cpu, _istft_fake, backward=_istft_backward, setup_context=_istft_setup)


# ------------------------------------------------------------------ public functions


@_ops.tensor_args('x')
def fft(x: torch.Tensor, dim: int = -1, norm: Optional[str] = "backward", workers: Optional[int] = None) -> torch.Tensor:
    """Discrete Fourier transform along ``dim`` (any length on the CPU;
    powers of two on CUDA). Real input is promoted to complex. Same values as
    :func:`mddsp.fft`; ``workers`` applies to the CPU. Differentiable (the
    backward is the inverse transform with the adjoint normalisation)."""
    return _fft_op(x, dim, _norm(norm), False, _workers(workers))


@_ops.tensor_args('x')
def ifft(x: torch.Tensor, dim: int = -1, norm: Optional[str] = "backward", workers: Optional[int] = None) -> torch.Tensor:
    """Inverse of :func:`fft`. Differentiable."""
    return _fft_op(x, dim, _norm(norm), True, _workers(workers))


@_ops.tensor_args('x')
def rfft(x: torch.Tensor, dim: int = -1, norm: Optional[str] = "backward", workers: Optional[int] = None) -> torch.Tensor:
    """FFT of real input, bins 0..n//2 along ``dim`` (see the module notes
    for CUDA). ``workers`` splits the rows between threads on the CPU.
    Differentiable."""
    if x.is_complex():
        raise TypeError("rfft needs real input")
    return _rfft_op(x, dim, _norm(norm), _workers(workers))


@_ops.tensor_args('x')
def irfft(x: torch.Tensor, n: Optional[int] = None, dim: int = -1, norm: Optional[str] = "backward",
          workers: Optional[int] = None) -> torch.Tensor:
    """Inverse of :func:`rfft`: real signal of length ``n`` (default
    2*(m-1) for m bins); bins are cropped or zero-padded to n//2+1. CPU any
    length; CUDA powers of two. Differentiable."""
    m = x.shape[dim]
    n = 2 * (m - 1) if n is None else c.integer(n, "n")
    if n < 1:   # as mddsp.irfft; torch.empty raised RuntimeError (Phase 9.6, B4)
        raise ValueError(f"output length must be positive, got {n}")
    return _irfft_op(x, n, dim, _norm(norm), _workers(workers))


def _window_tensor(window, nperseg, dtype, caller: str = "stft"):
    """Window as a tensor of the signal's precision. A tensor window keeps
    its autograd graph (a learnable STFT window); names and arrays become
    constants."""
    # nperseg: 256 for a named window, the length of an array or tensor
    # window; an explicit nperseg that differs from that length raises (it
    # was silently ignored, Phase 9.1 audit).
    if isinstance(window, torch.Tensor):
        if window.dim() != 1 or window.numel() < 1:
            raise ValueError("window must be a non-empty 1-D tensor")
        _ops.require_cpu(f"{caller} window", window)
        if nperseg is not None and c.integer(nperseg, "nperseg") != window.shape[0]:
            raise ValueError(f"window has {window.shape[0]} samples, but nperseg is {nperseg}")
        if window.is_complex():  # cast to real with only a warning (Phase 9.8, SC-022)
            raise TypeError(f"{caller}: the window must be real")
        return window.to(dtype)
    if isinstance(window, (str, tuple)):
        w = get_window(window, 256 if nperseg is None else c.integer(nperseg, "nperseg"))
    else:
        w = _L.real_array(window, np.float64, "window")  # complex was truncated with a ComplexWarning (Phase 9.8, SC-022)
        if w.ndim == 1 and nperseg is not None and c.integer(nperseg, "nperseg") != w.size:
            raise ValueError(f"window has {w.size} samples, but nperseg is {nperseg}")
    if w.ndim != 1 or w.size < 1:
        raise ValueError("window must be a non-empty 1-D array")
    return torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32 if dtype == torch.float32 else np.float64))


@_ops.tensor_args('x')
def stft(x: torch.Tensor, nperseg: Optional[int] = None, hop: Optional[int] = None, window="hann", dim: int = -1,
         workers: Optional[int] = None) -> torch.Tensor:
    """Short-time Fourier transform of every real signal along ``dim`` (CPU),
    mdDSP conventions: frame t covers samples [t*hop, t*hop + N), no
    padding, no centring; output (..., frames, N//2 + 1). ``torch.stft``
    with ``center=False`` and the same window computes the same transform
    but returns (..., bins, frames). Differentiable with respect to ``x``
    and to a tensor ``window`` (for a learnable window). Centring is a
    zero-padding: compose ``torch.nn.functional.pad`` with this function."""
    _ops.require_cpu("stft", x)
    if x.is_complex():
        raise TypeError("stft needs real input")
    w = _window_tensor(window, nperseg, _real_dtype(x.dtype))
    h = w.shape[0] // 2 if hop is None else c.integer(hop, "hop")
    if h < 1:
        raise ValueError("hop must be positive")
    if x.shape[dim] < w.shape[0]:
        raise ValueError(f"signal ({x.shape[dim]} samples) is shorter than one frame ({w.shape[0]})")
    return _stft_op(x, w, h, dim, _workers(workers))


@_ops.tensor_args('z')
def istft(z: torch.Tensor, hop: Optional[int] = None, nperseg: Optional[int] = None, window="hann",
          workers: Optional[int] = None) -> torch.Tensor:
    """Least-squares inverse of :func:`stft` for spectra (..., frames, bins)
    (CPU). Differentiable with respect to the spectra. The window is a
    constant here: a window that requires grad raises (its gradient through
    the normalisation is not provided)."""
    _ops.require_cpu("istft", z)
    if z.dim() < 2:
        raise ValueError("spectra must have shape (..., frames, bins)")
    if isinstance(window, torch.Tensor) and window.requires_grad and torch.is_grad_enabled():
        raise RuntimeError("istft: the window gradient is not provided; pass window.detach() for a fixed window")
    n = 2 * (z.shape[-1] - 1) if nperseg is None else c.integer(nperseg, "nperseg")
    if n // 2 + 1 != z.shape[-1]:
        raise ValueError(f"{z.shape[-1]} bins do not match a frame length of {n}")
    w = _window_tensor(window.detach() if isinstance(window, torch.Tensor) else window, n,
                       torch.float32 if z.dtype == torch.complex64 else torch.float64, "istft")
    if w.shape[0] != n:
        raise ValueError(f"window has {w.shape[0]} samples, but the spectra have frames of {n} samples")
    return _istft_op(z, w, n // 2 if hop is None else c.integer(hop, "hop"), _workers(workers))
