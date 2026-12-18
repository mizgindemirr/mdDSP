"""Tensor <-> NumPy bridge for the PyTorch integration (ADR-0019).

CPU tensors are handed to the mdDSP batch functions as NumPy views of the
same memory, and results come back as tensors over the NumPy arrays mdDSP
allocated. Neither direction copies, except in the documented cases below.

Ownership and lifetime
----------------------
- A tensor converted with :func:`to_numpy` stays owned by PyTorch. The NumPy
  view keeps the tensor's storage alive, through the reference NumPy holds
  on the tensor's array interface.
- A result converted with :func:`from_numpy` is owned by the NumPy array
  mdDSP allocated. The tensor keeps that array alive; freeing the tensor
  frees the memory.
- mdDSP never retains either buffer after a call returns.

Copies are made only when:

- the tensor has PyTorch's lazy conjugate or negative bit set
  (``x.conj()`` views): the bit is resolved into new memory;
- the dtype is float16, which mdDSP computes in float32, or an integer
  type, which it computes in float64;
- the mdDSP function needs one for the memory layout
  (``mddsp.would_copy``);
- real input is given to ``fft`` or ``ifft``: it is promoted to complex
  (complex64 for float32/float16, complex128 otherwise) in new memory.

bfloat16 has no NumPy equivalent and is rejected (convert with ``.float()``).
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["empty_result", "from_numpy", "no_gradient", "shares_memory", "to_numpy"]

_REJECTED = {torch.bfloat16: "bfloat16 has no NumPy equivalent; convert explicitly, e.g. x.float()"}


def to_numpy(t: torch.Tensor) -> np.ndarray:
    """NumPy view of a CPU tensor's memory (no copy; strides preserved).

    Raises TypeError for tensors that are not on the CPU, and for dtypes
    without a NumPy equivalent. The tensor is detached: gradients are the
    caller's concern (see :func:`no_gradient`).
    """
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"expected a torch.Tensor, got {type(t).__name__}")
    if t.device.type != "cpu":
        raise TypeError(f"expected a CPU tensor, got one on {t.device}")
    if t.dtype in _REJECTED:
        raise TypeError(_REJECTED[t.dtype])
    if t.is_conj():
        t = t.resolve_conj()
    if t.is_neg():
        t = t.resolve_neg()
    return (t.detach() if t.requires_grad else t).numpy()


def from_numpy(a: np.ndarray) -> torch.Tensor:
    """Tensor over the memory of a NumPy result (no copy).

    Read-only arrays are copied first: PyTorch tensors are always writable,
    and sharing read-only memory would let writes through the tensor change
    data that NumPy promised not to change.
    """
    if not a.flags.writeable:
        a = a.copy()
    return torch.from_numpy(a)


def empty_result(shape, dim: int, dtype: torch.dtype) -> torch.Tensor:
    """CPU output tensor allocated by PyTorch (on the CPU whatever the default
    device), laid out as mdDSP writes results
    (the processing axis last in memory, then moved back to `dim`), for the
    functions that take ``out=``. PyTorch's CPU allocator reuses freed
    blocks; a new NumPy array of the same size is first-touched on every call
    (about 0.9 ms for 7.7 MB on the development machine, Phase 8 report)."""
    nd = len(shape)
    if nd == 0 or not -nd <= dim < nd:
        raise ValueError(f"dim {dim} is out of range for a tensor of dimension {nd}")
    d = dim % nd
    if d == nd - 1:                      # already last: no movedim (~2 us per call)
        return torch.empty(tuple(shape), dtype=dtype, device="cpu")
    moved = list(shape[:d]) + list(shape[d + 1:]) + [shape[d]]
    return torch.empty(moved, dtype=dtype, device="cpu").movedim(-1, d)


def shares_memory(t: torch.Tensor, a: np.ndarray) -> bool:
    """True if a CPU tensor and a NumPy array overlap in memory."""
    return np.shares_memory(to_numpy(t), a)


def no_gradient(name: str, *tensors) -> None:
    """Raise if any input would need a gradient through `name`.

    For the operators without a backward pass (all but the FFT family,
    STFT/ISTFT, FIR and convolution, which have one since Phase 9), running
    one on a tensor that requires grad would silently cut the graph,
    so this is an error. Use the operator under ``torch.no_grad()`` or
    ``torch.inference_mode()``, or pass ``x.detach()`` to state that the
    step is not differentiated.
    """
    if not torch.is_grad_enabled():
        return
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.requires_grad:
            raise RuntimeError(
                f"mddsp.torch.{name} is not differentiable (no backward pass). Call it under torch.no_grad() "
                f"or torch.inference_mode(), or pass x.detach() to use it as a non-differentiable step.")
