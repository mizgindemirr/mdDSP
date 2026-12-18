"""mdDSP: digital signal processing implemented from first principles.

- Fourier transforms: ``fft``/``ifft`` (any length; threads with ``workers``;
  ``backend="cpu" | "cuda" | "auto"``), ``rfft``/``irfft``, ``dft``/``idft``,
  ``FftPlan``/``RealFftPlan``, ``stft``/``istft``, ``dct``/``idct``,
  ``hilbert``, ``goertzel``.
- ``windows``, ``convolve``/``correlate``/``circular_convolve``.
- ``filter``: IIR and FIR design, streaming FIR/SOS/IIR filtering, analysis.
- ``spectral``: periodogram, Welch, cross-spectral density, coherence.
- ``generate``: periodic waveforms, chirp, impulse, white and pink noise.
- ``audio``: mel/linear filter banks, spectrograms, MFCC/LFCC, spectral
  features, autocorrelation, YIN, voice activity, resampling.
- ``adaptive``: LMS, NLMS, RLS, Kalman filter, Wiener FIR, LPC.
- ``graph``: block-processing graphs with buffer reuse and fusion.
- ``backends`` and ``tuning``: available executors and the measured cost model.

Documentation: docs/ (``python -m sphinx -b html docs build/docs``).
"""

from . import adaptive, audio, backends, filter, generate, graph, spectral, tuning, windows
from ._layout import would_copy
from .convolution import choose_method as choose_convolution_method
from .convolution import circular_convolve, convolve, correlate
from .transforms import (FftPlan, RealFftPlan, dct, dft, fft, goertzel, hilbert, idct, idft, ifft, irfft, istft, rfft,
                         rfftfreq, stft)

__version__ = "0.9.0"

__all__ = [
    "FftPlan", "RealFftPlan", "adaptive", "audio", "backends", "graph", "tuning", "choose_convolution_method", "circular_convolve", "convolve", "correlate", "dct", "dft",
    "fft", "filter", "generate", "goertzel", "hilbert", "idct", "idft", "ifft", "irfft", "istft", "rfft", "rfftfreq",
    "spectral", "stft", "windows", "would_copy", "__version__",
]
