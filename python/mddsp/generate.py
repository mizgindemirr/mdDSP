"""Test signals.

Durations and frequencies follow the brief's target API::

    signal = mddsp.generate.sine(frequency=1000, sample_rate=16000, duration=3.0)

Every generator takes either ``duration`` (seconds) or ``num_samples``, and
returns float64 unless ``dtype=np.float32`` is given. Periodic waveforms are
evaluated from the phase in cycles, so their phase does not drift for long
signals (docs/mathematics/signal-generation.md).
"""

from __future__ import annotations

import numpy as np

from . import _common as c
from . import _mddsp as _ext

__all__ = ["chirp", "impulse", "pink_noise", "sawtooth", "sine", "square", "triangle", "white_noise"]

_CHIRP = {"linear": 0, "quadratic": 1, "logarithmic": 2}


def _count(sample_rate, duration, num_samples) -> int:
    if (duration is None) == (num_samples is None):
        raise ValueError("pass exactly one of duration and num_samples")
    if num_samples is not None:
        n = c.integer(num_samples, "num_samples")
    else:
        if not sample_rate or sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        n = int(round(float(duration) * float(sample_rate)))
    if n < 0:
        raise ValueError("the signal length must be non-negative")
    return n


def _cast(x: np.ndarray, dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise TypeError("dtype must be float32 or float64")
    return x if dtype == np.float64 else x.astype(dtype)


def sine(frequency, sample_rate, duration=None, *, num_samples=None, amplitude=1.0, phase=0.0, dtype=np.float64):
    """amplitude * sin(2 pi f t + phase), t = n / sample_rate."""
    n = _count(sample_rate, duration, num_samples)
    return _cast(_ext.gen_sine(n, float(frequency), float(sample_rate), float(amplitude), float(phase)), dtype)


def square(frequency, sample_rate, duration=None, *, num_samples=None, duty=0.5, amplitude=1.0, dtype=np.float64):
    """Square wave, +amplitude for the first ``duty`` of each period (as scipy.signal.square)."""
    n = _count(sample_rate, duration, num_samples)
    return _cast(_ext.gen_square(n, float(frequency), float(sample_rate), float(duty), float(amplitude)), dtype)


def sawtooth(frequency, sample_rate, duration=None, *, num_samples=None, width=1.0, amplitude=1.0, dtype=np.float64):
    """Sawtooth rising over ``width`` of the period (as scipy.signal.sawtooth)."""
    n = _count(sample_rate, duration, num_samples)
    return _cast(_ext.gen_sawtooth(n, float(frequency), float(sample_rate), float(width), float(amplitude)), dtype)


def triangle(frequency, sample_rate, duration=None, *, num_samples=None, amplitude=1.0, dtype=np.float64):
    """Symmetric triangle wave (sawtooth with width 0.5)."""
    return sawtooth(frequency, sample_rate, duration, num_samples=num_samples, width=0.5, amplitude=amplitude,
                    dtype=dtype)


def chirp(f0, f1, t1, sample_rate, duration=None, *, num_samples=None, method="linear", amplitude=1.0,
          dtype=np.float64):
    """Frequency sweep cos(2 pi integral f(t) dt), f(0) = f0, f(t1) = f1 (as scipy.signal.chirp)."""
    if method not in _CHIRP:
        raise ValueError(f"method must be one of {sorted(_CHIRP)}")
    n = _count(sample_rate, duration, num_samples)
    return _cast(_ext.gen_chirp(n, float(f0), float(f1), float(t1), float(sample_rate), _CHIRP[method],
                                float(amplitude)), dtype)


def impulse(num_samples: int, position: int = 0, dtype=np.float64):
    """Unit impulse at ``position``."""
    return _cast(_ext.gen_impulse(c.integer(num_samples, "num_samples"), c.integer(position, "position")), dtype)


def white_noise(sample_rate=None, duration=None, *, num_samples=None, std=1.0, seed=0, dtype=np.float64):
    """Gaussian white noise (xoshiro256++ and Box-Muller); reproducible for a seed."""
    n = _count(sample_rate, duration, num_samples)
    return _cast(_ext.gen_white_noise(n, c.integer(seed, "seed"), float(std)), dtype)


def pink_noise(sample_rate=None, duration=None, *, num_samples=None, std=1.0, seed=0, dtype=np.float64):
    """1/f noise by spectral shaping, scaled to sample standard deviation ``std``."""
    n = _count(sample_rate, duration, num_samples)
    return _cast(_ext.gen_pink_noise(n, c.integer(seed, "seed"), float(std)), dtype)
