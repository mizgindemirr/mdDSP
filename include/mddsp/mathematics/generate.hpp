#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "mddsp/core/types.hpp"

namespace mddsp::generate {

// Test-signal generators. Periodic waveforms are evaluated from the phase in
// cycles, phi_n = frac(n * f / fs + phase/(2 pi)), so the argument of sin never
// grows with n: its absolute error is about u * n * f/fs cycles instead of
// 2 pi n f/fs radians as with sin(2 pi f n / fs).

/// amplitude * sin(2 pi f n / fs + phase)
template <Real T>
void sine(std::span<T> out, double frequency, double sample_rate, double amplitude = 1.0, double phase = 0.0);

/// +-amplitude square wave, high for the first `duty` fraction of each period.
template <Real T>
void square(std::span<T> out, double frequency, double sample_rate, double duty = 0.5, double amplitude = 1.0);

/// Sawtooth rising from -1 to 1 over the first `width` fraction of each period
/// and falling back over the rest (width 1: rising ramp; 0.5: triangle), as
/// scipy.signal.sawtooth.
template <Real T>
void sawtooth(std::span<T> out, double frequency, double sample_rate, double width = 1.0, double amplitude = 1.0);

/// Symmetric triangle wave between -amplitude and amplitude (sawtooth width 0.5).
template <Real T>
void triangle(std::span<T> out, double frequency, double sample_rate, double amplitude = 1.0);

enum class ChirpMethod { linear, quadratic, logarithmic };

/// cos of the integrated instantaneous frequency f(t), with f(0) = f0 and
/// f(t1) = f1, as scipy.signal.chirp (vertex at t = 0 for quadratic).
template <Real T>
void chirp(std::span<T> out, double f0, double f1, double t1, double sample_rate,
           ChirpMethod method = ChirpMethod::linear, double amplitude = 1.0);

/// Unit impulse at `position` (zero elsewhere).
template <Real T>
void impulse(std::span<T> out, std::size_t position = 0);

/// Gaussian white noise with standard deviation `std_dev`, from the xoshiro256++
/// generator (Blackman & Vigna 2021) and the Box-Muller transform. The sequence
/// is determined by the seed alone; it is identical across runs and threads on
/// one platform (across platforms it can differ in the last bits through the
/// log/sin/cos implementations of the C library).
template <Real T>
void white_noise(std::span<T> out, std::uint64_t seed, double std_dev = 1.0);

/// Pink (1/f) noise by spectral shaping: independent complex Gaussian bins
/// scaled by 1/sqrt(f), DC removed, transformed back with an inverse real FFT,
/// and the result scaled to sample standard deviation `std_dev`. The expected
/// power spectral density is exactly proportional to 1/f between fs/N and fs/2.
/// Block-based: the whole signal is generated at once.
template <Real T>
void pink_noise(std::span<T> out, std::uint64_t seed, double std_dev = 1.0);

}  // namespace mddsp::generate
