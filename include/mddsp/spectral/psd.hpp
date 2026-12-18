#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "mddsp/core/types.hpp"

namespace mddsp::spectral {

/// `density`: power spectral density in units^2/Hz, scaled by 1/(fs sum w^2),
/// so that integrating over frequency gives the power of the signal.
/// `spectrum`: power spectrum in units^2, scaled by 1/(sum w)^2, so that a
/// sinusoid centred on a bin reads its mean power A^2/2 there.
enum class Scaling { density, spectrum };

/// Detrending applied to each segment before windowing.
enum class Detrend { none, constant };

/// Welch's method (Welch 1967): the signal is cut into segments of
/// window.size() samples overlapping by `overlap` samples; each segment is
/// detrended, windowed and transformed; the squared magnitudes are averaged
/// (mean) and scaled. The result is one-sided: floor(N/2) + 1 bins at
/// frequencies k fs / N, every bin except DC (and, for even N, Nyquist)
/// doubled to account for negative frequencies. window.size() must be at most
/// x.size(), and overlap < window.size(). Segments are taken as in
/// scipy.signal.welch with its default (no padding): 1 + (L - N) / (N - overlap)
/// of them.
/// Allocates working buffers.
template <Real T>
void welch(std::span<const T> x, std::span<const T> window, std::size_t overlap, double sample_rate,
           Detrend detrend, Scaling scaling, std::span<T> out);

/// Cross-spectral density, conj(X) * Y averaged over segments, with the same
/// segmentation and scaling as welch.
template <Real T>
void cross_spectral_density(std::span<const T> x, std::span<const T> y, std::span<const T> window,
                            std::size_t overlap, double sample_rate, Detrend detrend, Scaling scaling,
                            std::span<Complex<T>> out);

/// Magnitude-squared coherence |Pxy|^2 / (Pxx Pyy) in [0, 1]; NaN where it is
/// undefined (Pxx Pyy = 0, or non-finite input).
template <Real T>
void coherence(std::span<const T> x, std::span<const T> y, std::span<const T> window, std::size_t overlap,
               double sample_rate, Detrend detrend, std::span<T> out);

/// Single-segment estimate: welch with window.size() == x.size().
template <Real T>
void periodogram(std::span<const T> x, std::span<const T> window, double sample_rate, Detrend detrend,
                 Scaling scaling, std::span<T> out);

/// Bin frequencies k * fs / N for k = 0..N/2.
std::vector<double> rfft_frequencies(std::size_t n, double sample_rate);

}  // namespace mddsp::spectral
