# ADR-0007: Real FFT by half-length packing, with an in-place mode

- Status: accepted
- Date: 2026-12-15

## Context

STFT, convolution, Welch and every audio feature transform real signals. A
complex FFT of real data wastes half its work. Two standard approaches exist:
a dedicated real-data algorithm (e.g. split-radix real FFT, Sorensen et al.
1987), or packing the even and odd samples into one complex sequence of half
length and separating the two spectra afterwards (Cooley, Lewis & Welch 1970).

## Decision

- `RealFftPlan` packs and separates, reusing `FftPlan` of size N/2 for the core.
  The separation is one pass with N/4 + 1 stored twiddles. Any future
  improvement of the complex kernel (SIMD, radix-4) benefits the real FFT
  automatically.
- Output is the N/2 + 1 bins 0..N/2 (the NumPy/FFTW "half-complex" layout as
  complex numbers), not a packed real array.
- **In-place mode**: the input may occupy the first N reals of the output
  buffer (which holds N + 2 reals). Any other overlap is rejected. The STFT
  writes each windowed frame straight into its output row and transforms it
  there, so analysis needs no frame buffer. It is allocation-free when the
  real FFT needs no workspace; odd frame sizes, and even sizes whose half
  length needs Bluestein, allocate one workspace per call (ADR-0010).
- `RealFftPlan` is a friend of `FftPlan` to call its unscaled interleaved
  kernel on a `T*` buffer; this avoids forming `std::complex` objects in a
  buffer the standard only lets us view the other way round.

## Consequences

- Measured: 0.45–0.64 of the complex FFT's time (DSP fundamentals report).
- The real transform inherits the power-of-two restriction of the complex
  kernel until the streaming and arbitrary-length FFT work.
