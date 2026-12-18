#pragma once

#include <complex>
#include <span>
#include <vector>

#include "mddsp/filters/design.hpp"

namespace mddsp::analysis {

using Complex = std::complex<double>;

/// H(e^{j w}) of b(z)/a(z) (coefficients of z^0, z^-1, ...) at each frequency
/// in Hz, with w = 2 pi f / fs. Numerator and denominator are evaluated by
/// Horner's rule in z^-1.
std::vector<Complex> frequency_response(std::span<const double> b, std::span<const double> a,
                                        std::span<const double> frequencies_hz, double sample_rate);

/// Frequency response of a cascade of sections (product of section responses).
std::vector<Complex> frequency_response(std::span<const design::Section> sos,
                                        std::span<const double> frequencies_hz, double sample_rate);

/// Frequency response from poles, zeros and gain.
std::vector<Complex> frequency_response(const design::Zpk& zpk, std::span<const double> frequencies_hz,
                                        double sample_rate);

/// Roots of c[0] x^n + c[1] x^(n-1) + ... + c[n] (numpy.roots ordering) by the
/// Aberth-Ehrlich simultaneous iteration. Leading zero coefficients are
/// dropped; trailing zeros give roots at 0 exactly.
std::vector<Complex> polynomial_roots(std::span<const double> coefficients);

/// Poles and zeros of a cascade, from the closed-form roots of each section.
design::Zpk sos_to_zpk(std::span<const design::Section> sos);

/// Stability of a(z) = a[0] + a[1] z^-1 + ... (all roots strictly inside the
/// unit circle) by the Schur-Cohn step-down recursion: no root finding.
bool is_stable(std::span<const double> a);

/// Stability of every section by the stability triangle |a2| < 1,
/// |a1| < 1 + a2 (after normalising by a0). Exact; no root finding.
bool is_stable(std::span<const design::Section> sos);

}  // namespace mddsp::analysis
