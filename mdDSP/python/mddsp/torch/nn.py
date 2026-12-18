"""Learnable FIR filter layers (Phase 9).

All layers filter with mdDSP's differentiable FIR operator
(:func:`mddsp.torch.fir_filter`). They differ in what is learned:

- :class:`LearnableFIR` learns the coefficients themselves. They are free,
  or constrained to linear phase by a symmetric parametrisation.
- :class:`LearnableLowpass`, :class:`LearnableBandpass` and
  :class:`LearnableFilterBank` learn physical quantities: cutoff, centre
  frequency, bandwidth and gain. The coefficients are the window-method design of
  :func:`mddsp.filter.firwin`, evaluated with PyTorch operations so that
  the design is differentiable. The tests compare these coefficients with
  ``firwin``.

The parametrisations keep every quantity inside its valid domain by
construction (no clamping, no projection step). Derivations and the reasons
for each choice are in docs/math/differentiable-dsp.md, section 8.
"""

import math
from typing import Optional

import torch

from .. import _common as _c
from ..windows import get_window
from .filters import fir_filter

__all__ = ["LearnableBandpass", "LearnableFIR", "LearnableFilterBank", "LearnableLowpass"]


def _logit(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"value outside the parametrised range (fraction {p})")
    return math.log(p / (1.0 - p))


def _softplus_inverse(y: float) -> float:
    return y + math.log(-math.expm1(-y))           # log(exp(y) - 1), stable


def _bounds(sample_rate: float, num_taps: int, f_min: Optional[float], f_max: Optional[float]):
    nyquist = sample_rate / 2
    lo = sample_rate / num_taps if f_min is None else float(f_min)      # ~ one resolution cell
    hi = 0.98 * nyquist if f_max is None else float(f_max)
    if not 0.0 < lo < hi < nyquist:
        raise ValueError(f"need 0 < f_min < f_max < Nyquist ({nyquist}); got f_min={lo}, f_max={hi}")
    return lo, hi


def _window(name, num_taps: int, dtype) -> torch.Tensor:
    return torch.from_numpy(get_window(name, num_taps, fftbins=False)).to(dtype)


def _band_taps(low: torch.Tensor, high: torch.Tensor, window: torch.Tensor, sample_rate: float) -> torch.Tensor:
    """Window-method band-pass taps for edges (Hz) of shape (F,) -> (F, M):
    r sinc(r m) - l sinc(l m) times the window, unit gain at the band centre
    (exactly the formula of mddsp::design::fir_window; low = 0 gives the
    low-pass, normalised at DC)."""
    m_taps = window.shape[0]
    m = torch.arange(m_taps, dtype=window.dtype, device=window.device) - 0.5 * (m_taps - 1)
    l = (2.0 / sample_rate) * low.unsqueeze(-1)                         # normalised, 1 = Nyquist
    r = (2.0 / sample_rate) * high.unsqueeze(-1)
    h = (r * torch.sinc(r * m) - l * torch.sinc(l * m)) * window
    centre = torch.where(low.unsqueeze(-1) == 0, torch.zeros_like(l), 0.5 * (l + r))
    gain = (h * torch.cos(math.pi * m * centre)).sum(-1, keepdim=True)
    return h / gain


class _PhysicalConstants:
    """Saves the constants that give the parameters their meaning
    (sample_rate, f_min, f_max) in ``state_dict`` and checks them on load.
    They were not saved, so a state trained at 8 kHz loaded into a 16 kHz
    layer silently moved a 1 kHz centre to 2 kHz (Phase 9.1 audit)."""

    _CONSTANTS = ("sample_rate", "f_min", "f_max")

    def get_extra_state(self):
        return {k: float(getattr(self, k)) for k in self._CONSTANTS}

    def set_extra_state(self, state):
        for k in self._CONSTANTS:
            if k in state and float(state[k]) != float(getattr(self, k)):
                raise ValueError(f"{type(self).__name__}: the state was saved with {k} = {state[k]}, "
                                 f"this layer has {k} = {getattr(self, k)}")


class LearnableFIR(torch.nn.Module):
    """FIR filter with learnable coefficients.

    All layers also take ``workers``: threads for the FIR operator, -1 for
    all hardware threads. The forward pass does not depend on it; the
    coefficient gradient does, in the last bits, for 16 <= num_taps < 64 with
    4 or more signal rows, where one thread uses the FFT method and several
    the direct one.

    Args:
        num_taps: filter length M.
        channels: None for one coefficient set shared by all signals, or C for
            one set per channel (the channel is the last axis other than the
            filtered one, e.g. inputs (batch, C, n)).
        symmetric: constrain the coefficients to h = [p, reverse(p)] (type I
            for odd M, type II for even M): linear phase for every value of
            the ceil(M/2) parameters.
        init: "impulse" (a unit impulse at (M-1)//2: the identity up to a
            delay; for even M with ``symmetric=True``, 0.5 at both centre taps,
            unit DC gain) or "random" (N(0, 1/M)).
    """

    def __init__(self, num_taps: int, channels: Optional[int] = None, symmetric: bool = False, init: str = "impulse",
                 dtype=torch.float32, workers: Optional[int] = None):
        super().__init__()
        self.workers = workers
        if num_taps < 1:
            raise ValueError("num_taps must be positive")
        self.num_taps, self.channels, self.symmetric = _c.integer(num_taps, "num_taps"), channels, bool(symmetric)
        n_params = (self.num_taps + 1) // 2 if symmetric else self.num_taps
        shape = (n_params,) if channels is None else (_c.integer(channels, "channels"), n_params)
        if init == "impulse":
            p = torch.zeros(shape, dtype=dtype)
            if symmetric and self.num_taps % 2 == 0:
                # The last parameter is mirrored into both centre taps: 0.5 each
                # gives unit DC gain (1.0 gave two unit taps, DC gain 2; Phase
                # 9.1 audit L32). The response is then a delay of (M-1)/2 samples
                # with a half-sample average, the closest even-length symmetric
                # filter to an impulse.
                p[..., -1] = 0.5
            else:
                p[..., (self.num_taps - 1) // 2] = 1.0
        elif init == "random":
            p = torch.randn(shape, dtype=dtype) / math.sqrt(self.num_taps)
        else:
            raise ValueError("init must be 'impulse' or 'random'")
        self.weight = torch.nn.Parameter(p)

    def taps(self) -> torch.Tensor:
        p = self.weight
        if not self.symmetric:
            return p
        mirrored = p[..., : self.num_taps // 2].flip(-1)
        return torch.cat([p, mirrored], dim=-1)

    def forward(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return fir_filter(self.taps(), x, dim=dim, workers=self.workers)


class LearnableLowpass(_PhysicalConstants, torch.nn.Module):
    """Windowed-sinc low-pass with a learnable cutoff (and optionally gain).

    The cutoff is f_c = f_min + (f_max - f_min) * sigmoid(theta): it always
    lies in (f_min, f_max), where f_max < Nyquist. The gain, if learned, is
    softplus(gamma) > 0.
    """

    def __init__(self, num_taps: int, sample_rate: float, cutoff: float, learn_gain: bool = False,
                 window="hamming", f_min: Optional[float] = None, f_max: Optional[float] = None, dtype=torch.float32,
                 workers: Optional[int] = None):
        super().__init__()
        self.workers = workers
        self.sample_rate = float(sample_rate)
        self.f_min, self.f_max = _bounds(self.sample_rate, num_taps, f_min, f_max)
        self.register_buffer("window", _window(window, _c.integer(num_taps, "num_taps"), dtype))
        frac = (float(cutoff) - self.f_min) / (self.f_max - self.f_min)
        self.theta = torch.nn.Parameter(torch.tensor(_logit(frac), dtype=dtype))
        self.gamma = torch.nn.Parameter(torch.tensor(_softplus_inverse(1.0), dtype=dtype)) if learn_gain else None

    @property
    def cutoff(self) -> torch.Tensor:
        return self.f_min + (self.f_max - self.f_min) * torch.sigmoid(self.theta)

    @property
    def gain(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.gamma) if self.gamma is not None else torch.ones((), dtype=self.theta.dtype, device=self.theta.device)

    def taps(self) -> torch.Tensor:
        zero = torch.zeros(1, dtype=self.theta.dtype, device=self.theta.device)
        return self.gain * _band_taps(zero, self.cutoff.reshape(1), self.window, self.sample_rate)[0]

    def forward(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return fir_filter(self.taps(), x, dim=dim, workers=self.workers)


def _centre_bandwidth(alpha, beta, f_min, f_max, delta):
    """Centre and half-bandwidth with a floor delta (docs/math §8):

        f0  = (f_min + delta) + (f_max - f_min - 2 delta) s(alpha)
        B/2 = delta + a d / (a + d) s(beta),  a = f0 - f_min - delta, d = f_max - delta - f0

    Since a d / (a + d) <= min(a, d), f_min <= f0 - B/2 < f0 + B/2 <= f_max,
    and B >= 2 delta > 0 even when the sigmoids saturate in floating point."""
    lo, hi = f_min + delta, f_max - delta
    f0 = lo + (hi - lo) * torch.sigmoid(alpha)
    a, d = f0 - lo, hi - f0
    half = delta + a * d / (hi - lo) * torch.sigmoid(beta)
    return f0, half


def _centre_bandwidth_inverse(f0: float, bandwidth: float, f_min: float, f_max: float, delta: float,
                              fit: float = 1.0):
    lo, hi = f_min + delta, f_max - delta
    alpha = _logit((f0 - lo) / (hi - lo))
    capacity = (f0 - lo) * (hi - f0) / (hi - lo)
    extra = min(bandwidth / 2 - delta, fit * capacity)
    if extra <= 0:
        raise ValueError(f"bandwidth must exceed the minimum 2*delta = {2 * delta:.6g} Hz")
    return alpha, _logit(extra / capacity)


class LearnableBandpass(_PhysicalConstants, torch.nn.Module):
    """Windowed-sinc band-pass with a learnable centre frequency and
    bandwidth (and optionally gain), unit gain at the centre.

    The edges f0 -+ B/2 stay inside (f_min, f_max) up to one rounding unit of
    f_max (measured at saturated logits: 5.7e-14 Hz in float64 and 4.9e-4 Hz
    in float32 at f_max = 7840 Hz), the
    bandwidth is positive and the edges cannot swap, for every parameter
    value (§8).
    """

    def __init__(self, num_taps: int, sample_rate: float, center: float, bandwidth: float, learn_gain: bool = False,
                 window="hamming", f_min: Optional[float] = None, f_max: Optional[float] = None, dtype=torch.float32,
                 workers: Optional[int] = None):
        super().__init__()
        self.workers = workers
        self.sample_rate = float(sample_rate)
        self.f_min, self.f_max = _bounds(self.sample_rate, num_taps, f_min, f_max)
        self.register_buffer("window", _window(window, _c.integer(num_taps, "num_taps"), dtype))
        self.delta = 0.5 * self.sample_rate / _c.integer(num_taps, "num_taps")          # minimum half-bandwidth: half a resolution cell
        lo, hi = self.f_min + self.delta, self.f_max - self.delta
        if not lo < center < hi:
            raise ValueError(f"center must lie in ({lo:.6g}, {hi:.6g})")
        capacity = 2 * (self.delta + (center - lo) * (hi - center) / (hi - lo))
        if not 2 * self.delta < bandwidth < capacity:
            raise ValueError(f"bandwidth must lie in ({2 * self.delta:.6g}, {capacity:.6g}) Hz for this centre: the band "
                             f"edges must stay inside ({self.f_min}, {self.f_max})")
        a, b = _centre_bandwidth_inverse(float(center), float(bandwidth), self.f_min, self.f_max, self.delta)
        self.alpha = torch.nn.Parameter(torch.tensor(a, dtype=dtype))
        self.beta = torch.nn.Parameter(torch.tensor(b, dtype=dtype))
        self.gamma = torch.nn.Parameter(torch.tensor(_softplus_inverse(1.0), dtype=dtype)) if learn_gain else None

    @property
    def center(self) -> torch.Tensor:
        return _centre_bandwidth(self.alpha, self.beta, self.f_min, self.f_max, self.delta)[0]

    @property
    def bandwidth(self) -> torch.Tensor:
        return 2 * _centre_bandwidth(self.alpha, self.beta, self.f_min, self.f_max, self.delta)[1]

    def taps(self) -> torch.Tensor:
        f0, half = _centre_bandwidth(self.alpha, self.beta, self.f_min, self.f_max, self.delta)
        h = _band_taps((f0 - half).reshape(1), (f0 + half).reshape(1), self.window, self.sample_rate)[0]
        return h * torch.nn.functional.softplus(self.gamma) if self.gamma is not None else h

    def forward(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return fir_filter(self.taps(), x, dim=dim, workers=self.workers)


def _mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)


def _mel_inverse(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


class LearnableFilterBank(_PhysicalConstants, torch.nn.Module):
    """A bank of F learnable band-pass filters (centre, bandwidth and gain per
    filter), applied to every input signal: (..., n) -> (..., F, n).

    Initialisation "mel": centres equally spaced on the HTK mel scale
    between f_min and f_max, bandwidth equal to the spacing of neighbouring
    centres (reduced to 95 % of the admissible maximum where needed); "linear":
    the same in Hz.

    The input is broadcast to the F filters as a stride-0 view, which the
    FIR operator copies into F contiguous rows (an F-fold copy in the forward
    pass); the filtering uses one coefficient set per filter.
    """

    def __init__(self, n_filters: int, num_taps: int, sample_rate: float, init: str = "mel", learn_gain: bool = True,
                 window="hamming", f_min: Optional[float] = None, f_max: Optional[float] = None, dtype=torch.float32,
                 workers: Optional[int] = None):
        super().__init__()
        self.workers = workers
        self.sample_rate = float(sample_rate)
        self.n_filters = _c.integer(n_filters, "n_filters")
        self.f_min, self.f_max = _bounds(self.sample_rate, num_taps, f_min, f_max)
        self.register_buffer("window", _window(window, _c.integer(num_taps, "num_taps"), dtype))
        self.delta = 0.5 * self.sample_rate / _c.integer(num_taps, "num_taps")
        if init == "mel":
            pts = [_mel_inverse(v) for v in torch.linspace(_mel(self.f_min), _mel(self.f_max), n_filters + 2).tolist()]
        elif init == "linear":
            pts = torch.linspace(self.f_min, self.f_max, n_filters + 2).tolist()
        else:
            raise ValueError("init must be 'mel' or 'linear'")
        alphas, betas = [], []
        for i in range(1, n_filters + 1):
            lo, hi = self.f_min + self.delta, self.f_max - self.delta
            centre = min(max(pts[i], lo + 1e-6 * (hi - lo)), hi - 1e-6 * (hi - lo))
            bw = max(pts[i + 1] - pts[i - 1], 2.2 * self.delta)
            a, b = _centre_bandwidth_inverse(centre, bw, self.f_min, self.f_max, self.delta, fit=0.95)
            alphas.append(a)
            betas.append(b)
        self.alpha = torch.nn.Parameter(torch.tensor(alphas, dtype=dtype))
        self.beta = torch.nn.Parameter(torch.tensor(betas, dtype=dtype))
        self.gamma = torch.nn.Parameter(torch.full((n_filters,), _softplus_inverse(1.0), dtype=dtype)) if learn_gain else None

    @property
    def centers(self) -> torch.Tensor:
        return _centre_bandwidth(self.alpha, self.beta, self.f_min, self.f_max, self.delta)[0]

    @property
    def bandwidths(self) -> torch.Tensor:
        return 2 * _centre_bandwidth(self.alpha, self.beta, self.f_min, self.f_max, self.delta)[1]

    def taps(self) -> torch.Tensor:
        f0, half = _centre_bandwidth(self.alpha, self.beta, self.f_min, self.f_max, self.delta)
        h = _band_taps(f0 - half, f0 + half, self.window, self.sample_rate)
        return h * torch.nn.functional.softplus(self.gamma).unsqueeze(-1) if self.gamma is not None else h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xe = x.unsqueeze(-2).expand(*x.shape[:-1], self.n_filters, x.shape[-1])
        return fir_filter(self.taps(), xe, dim=-1, workers=self.workers)
