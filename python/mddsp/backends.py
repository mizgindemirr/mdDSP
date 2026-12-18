"""Execution backends: what this build and machine provide.

``backend="cuda"`` in :func:`mddsp.fft` and :func:`mddsp.ifft` runs the
transform on the GPU (complex FFT, power-of-two lengths). Its results are
bit-identical to the CPU transform of the same build on the same machine
(ADR-0014): the GPU uses the twiddle factors the host computes with its own
sin/cos, so builds with another C runtime may differ in the last bits.
Tested on one GPU (RTX 5070) up to 2^22 points.
"""

from __future__ import annotations

from . import _mddsp as _ext

__all__ = ["available", "cuda_cached_memory", "cuda_device_info", "cuda_release_memory"]


def available() -> list[str]:
    """Backends usable in this process: always ``"cpu"``, plus ``"cuda"``
    when the library was built with CUDA and a device is present."""
    return ["cpu"] + (["cuda"] if _ext.cuda_available() else [])


def cuda_device_info() -> dict:
    """Properties of CUDA device 0 (raises RuntimeError without one)."""
    return dict(_ext.cuda_device_info())


def cuda_cached_memory() -> int:
    """Bytes of device memory mdDSP keeps cached between ``backend="cuda"``
    calls with host data (at most 64 MiB per device; 0 without CUDA).

    These calls stage the data through mdDSP's own memory pool, not the
    device's default pool, whose settings are left unchanged."""
    return int(_ext.cuda_host_path_cached_bytes())


def cuda_release_memory() -> None:
    """Return mdDSP's cached, unused device memory to the system."""
    _ext.cuda_release_host_path_cache()
