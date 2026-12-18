"""One registration mechanism for every mdDSP operator (ADR-0019).

Each operator is a ``torch.library.custom_op`` in the ``mddsp`` namespace:

- a CPU kernel that calls the mdDSP batch function on zero-copy NumPy views
  (interoperability.py);
- a CUDA kernel only where mdDSP has a CUDA implementation (fft and ifft;
  rfft and irfft composed from the complex FFT, power-of-two lengths). Other
  operators have no CUDA kernel, and the dispatcher raises for
  CUDA tensors; the public wrappers check first and say so in plain words;
- a fake (meta) kernel computing the output shape, dtype and strides
  without data, used by torch.compile / FakeTensor tracing;
- an autograd registration: the analytic VJP for the differentiable
  operators (Phase 9, docs/math/differentiable-dsp.md), and a backward that
  raises for the others.

Reverse mode only. ``custom_op`` has no forward-mode formula, and a dual
tensor (``torch.func.jvp``, ``jacfwd``, ``torch.autograd.forward_ad``) went
through the kernel with its tangent silently dropped (Phase 9.1 audit, M12),
so every call checks for forward mode and raises. ``torch.func.grad`` and
``vjp`` raise inside PyTorch (the generated autograd.Function does not
support functorch transforms); ``vmap`` works through PyTorch's per-sample
fallback.
"""

from __future__ import annotations

import functools
import inspect

import torch
import torch.autograd.forward_ad as _fwad

NAMESPACE = "mddsp"


def _setup_context(ctx, inputs, output):  # nothing to save: backward only raises
    ctx.op_name = None


def _make_backward(name):
    def backward(ctx, *grads):
        raise RuntimeError(f"mddsp::{name} has no backward pass (this operator has no backward formula; "
                           "see docs/guide/torch.md, 'Gradients').")
    return backward


def _plain_eager(args) -> bool:
    """True when calling the kernel directly is equivalent to dispatching:
    no tracing/compilation, no dispatch, function or functorch mode, and only
    plain tensors (not FakeTensor or other subclasses) that need no gradient.
    TorchFunctionModes include ``torch.set_default_device`` and
    ``with torch.device(...)``; bypassing them broke CPU operators under a
    CUDA default device (Phase 9.1 audit, M13)."""
    if torch.compiler.is_compiling() or torch._C._len_torch_dispatch_stack() or \
            torch._C._len_torch_function_stack() or torch._C._are_functorch_transforms_active():
        return False
    # A tensor that requires grad needs the dispatcher only while autograd
    # records: under no_grad()/inference_mode the node would not be created
    # anyway, and evaluation-mode forwards of learnable layers paid the
    # dispatch on every call (Phase 9.1 audit Q10, fixed in Phase 9.6).
    grad = torch.is_grad_enabled()
    for a in args:
        if isinstance(a, torch.Tensor) and (type(a) is not torch.Tensor or (grad and a.requires_grad)):
            return False
    return True


def _jvp_transform_active() -> bool:
    if not torch._C._are_functorch_transforms_active():
        return False
    try:
        from torch._functorch.pyfunctorch import retrieve_all_functorch_interpreters
        jvp = torch._C._functorch.TransformType.Jvp
        return any(i.key() == jvp for i in retrieve_all_functorch_interpreters())
    except (ImportError, AttributeError):  # private API moved: assume the worst
        return True


def _forward_mode(args) -> bool:
    """True if any tensor argument carries a forward-mode tangent."""
    if _fwad._current_level >= 0:
        for a in args:
            if isinstance(a, torch.Tensor) and _fwad.unpack_dual(a).tangent is not None:
                return True
    return _jvp_transform_active()


class Operator:
    """An mddsp custom operator. In plain eager calls the registered kernel
    for the tensors' device is called directly: the dispatcher round trip of
    a Python custom operator costs ~20 us (Phase 8 report §6.1), while the
    result is the same. Under torch.compile, FakeTensor, dispatch modes or
    autograd the call goes through the dispatcher (``self.op``)."""

    def __init__(self, op, cpu, cuda, name):
        self.op = op
        self.name = name
        self._kernels = {"cpu": cpu, "cuda": cuda}

    def __call__(self, *args):
        if _forward_mode(args):
            raise RuntimeError(
                f"mddsp::{self.name} does not support forward-mode AD (torch.func.jvp, jacfwd, "
                "torch.autograd.forward_ad): it has no forward-mode formula, and the tangent would be lost. "
                "Use reverse mode (loss.backward() or torch.autograd.grad).")
        if _plain_eager(args):
            device = next(a.device.type for a in args if isinstance(a, torch.Tensor))
            kernel = self._kernels.get(device)
            if kernel is not None:
                return kernel(*args)
        return self.op(*args)


def define(name: str, cpu, fake, cuda=None, backward=None, setup_context=None):
    """Register mddsp::<name> with a CPU kernel, an optional CUDA kernel, a
    fake kernel and an autograd formula: `backward`/`setup_context` (the
    torch.library.register_autograd signatures), or a backward that raises.
    Returns the operator (callable).

    A backward must compute its VJP with mdDSP operators (or PyTorch
    operations), never through NumPy on detached tensors, so that it is
    itself differentiable for higher-order gradients."""
    op = torch.library.custom_op(f"{NAMESPACE}::{name}", mutates_args=(), device_types="cpu")(cpu)
    if cuda is not None:
        op.register_kernel("cuda")(cuda)
    op.register_fake(fake)
    if backward is None:
        op.register_autograd(_make_backward(name), setup_context=_setup_context)
    else:
        op.register_autograd(backward, setup_context=setup_context)
    return Operator(op, cpu, cuda, name)


def tensor_args(*names: str):
    """Decorator: the named signal arguments must be torch.Tensors. A NumPy
    array or a list raised StopIteration or AttributeError deep inside the
    wrapper (Phase 9.6, API audit B10); the NumPy API is mddsp.*."""
    def deco(fn):
        params = list(inspect.signature(fn).parameters)
        where = [(params.index(n), n) for n in names]

        @functools.wraps(fn)
        def checked(*args, **kwargs):
            for i, n in where:
                v = args[i] if i < len(args) else kwargs.get(n)
                if not isinstance(v, torch.Tensor):
                    raise TypeError(f"mddsp.torch.{fn.__name__}: {n} must be a torch.Tensor, got "
                                    f"{type(v).__name__} (use mddsp.{fn.__name__} for NumPy arrays)")
            return fn(*args, **kwargs)
        return checked
    return deco


def require_cpu(name: str, *tensors) -> None:
    """Explicit error for operators without a CUDA implementation."""
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.device.type != "cpu":
            raise NotImplementedError(
                f"mddsp.torch.{name} has no implementation for {t.device.type} tensors (mdDSP's GPU backend "
                "covers the complex FFT only). Move the data explicitly, e.g. x.cpu(); no automatic fallback is done.")
