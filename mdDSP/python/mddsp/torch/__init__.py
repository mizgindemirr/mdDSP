"""mdDSP operators for PyTorch tensors (optional; ``pip install "mddsp[torch]"``).

``import mddsp`` never imports PyTorch; only ``import mddsp.torch`` does.

::

    import torch
    import mddsp.torch as dsp

    signals = torch.randn(32, 6, 48000)
    spectrum = dsp.fft(signals, dim=-1)                        # CPU, complex64
    features = dsp.mel_spectrogram(signals, sample_rate=16000, n_mels=128)

    gpu = torch.randn(128, 32768, device="cuda")   # CUDA: fft, ifft, rfft, irfft
    spectrum = dsp.rfft(gpu)                       # only, power-of-two lengths;
                                                   # 48000 samples raise ValueError

Every operator is a ``torch.library`` custom operator (``torch.ops.mddsp.*``)
with a CPU kernel that runs mdDSP's compiled batch functions on the tensors'
memory without copying, a fake kernel for shape propagation, and an autograd
registration: an analytic backward for the differentiable operators (FFT
family, STFT/ISTFT, FIR, convolution; Phase 9), and a backward that raises for
the others, so that calling one on a tensor that requires grad (with grad mode
on) is an error rather than a silent ``detach``. Reverse mode only: forward
mode raises. See docs/guide/torch.md.
"""

try:
    import torch as _torch  # noqa: F401
except ImportError as e:  # pragma: no cover - exercised only without torch
    raise ImportError('mddsp.torch needs PyTorch: pip install "mddsp[torch]" (or install torch separately)') from e

from . import audio, filters, interoperability, nn, spectral, transforms
from .audio import lfcc, mel_spectrogram, mfcc, normalize_peak, normalize_rms, power_to_db, spectrogram
from .filters import (bandpass, bandstop, convolve, correlate, fir_filter, highpass, lfilter, lowpass, resample_poly,
                      sosfilt)
from .interoperability import from_numpy, to_numpy
from .spectral import coherence, csd, periodogram, welch
from .transforms import fft, ifft, irfft, istft, rfft, stft

#: Operators with a CUDA kernel (mdDSP's GPU backend covers the complex FFT).
CUDA_OPERATORS = ("fft", "ifft", "rfft", "irfft")

#: Operators with an analytic backward (Phase 9, docs/math/differentiable-dsp.md).
DIFFERENTIABLE_OPERATORS = ("fft", "ifft", "rfft", "irfft", "stft", "istft", "fir_filter", "convolve", "correlate")

__all__ = [
    "CUDA_OPERATORS", "DIFFERENTIABLE_OPERATORS", "audio", "bandpass", "bandstop", "coherence", "convolve", "correlate", "csd", "fft", "filters",
    "fir_filter", "from_numpy", "highpass", "ifft", "interoperability", "irfft", "istft", "lfcc", "lfilter",
    "lowpass", "mel_spectrogram", "mfcc", "nn", "normalize_peak", "normalize_rms", "periodogram", "power_to_db",
    "resample_poly", "rfft", "sosfilt", "spectral", "spectrogram", "stft", "to_numpy", "transforms", "welch",
]
