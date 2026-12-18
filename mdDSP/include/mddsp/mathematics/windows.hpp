#pragma once

#include <span>

#include "mddsp/core/types.hpp"

namespace mddsp::window {

/// Symmetric windows (w[n] = w[N-1-n]) are used for filter design. Periodic
/// windows are the first N samples of a symmetric window of length N+1; their
/// N-point DFT has only a few non-zero bins, which is what spectral analysis
/// and the STFT need ("DFT-even" windows, Harris 1978).
enum class Symmetry { symmetric, periodic };

/// Generalised cosine window w[n] = sum_k (-1)^k a_k cos(2*pi*k*n / L), with
/// L = N-1 (symmetric) or N (periodic). A window of length 1 is {1}.
template <Real T>
void general_cosine(std::span<T> out, std::span<const double> coefficients, Symmetry symmetry);

/// a = {0.5, 0.5}
template <Real T>
void hann(std::span<T> out, Symmetry symmetry);

/// a = {0.54, 0.46}
template <Real T>
void hamming(std::span<T> out, Symmetry symmetry);

/// a = {0.42, 0.50, 0.08}
template <Real T>
void blackman(std::span<T> out, Symmetry symmetry);

/// w[n] = I0(beta * sqrt(1 - r^2)) / I0(beta), r = 2n/(L) - 1, L = N-1
/// (symmetric) or N (periodic). Requires 0 <= beta <= 700 (I0 overflows double
/// precision near 713).
template <Real T>
void kaiser(std::span<T> out, double beta, Symmetry symmetry);

/// Modified Bessel function of the first kind, order 0, by its power series
/// sum_k ((x/2)^k / k!)^2. All terms are positive, so there is no cancellation;
/// the relative error is a few units of double rounding for |x| <= 700.
double bessel_i0(double x);

}  // namespace mddsp::window
