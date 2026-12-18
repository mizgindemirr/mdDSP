#pragma once

// Helpers for the C++ tests: reproducible random signals, error norms, and the
// a-priori error bounds that the tolerances are derived from.

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

#include "mddsp/core/types.hpp"
#include "mddsp/transforms/fft.hpp"

namespace mddsp::test {

/// Unit roundoff u = 2^-p (half the machine epsilon).
template <typename T>
constexpr double unit_roundoff() {
    return std::numeric_limits<T>::epsilon() / 2;
}

/// gamma_k = k*u / (1 - k*u) (Higham 2002, §3.1).
inline double gamma(double k, double u) {
    return k * u / (1.0 - k * u);
}

/// Bound on |w_hat - w| for the twiddle factors of a plan of type T.
/// Double-precision factors: the reduced angle carries a relative error of at
/// most 3u (two roundings and an inexact pi/4), i.e. at most 2.4u absolute, plus
/// about 1 ulp from sin/cos, per component: sqrt(2) * 3.4u < 5u.
/// Single-precision factors are the double values rounded once more.
template <typename T>
double twiddle_error_bound() {
    constexpr double u_double = unit_roundoff<double>();
    if constexpr (std::is_same_v<T, double>) {
        return 5 * u_double;
    } else {
        return unit_roundoff<float>() + 5 * u_double;
    }
}

/// Normwise relative error bound of the radix-2 Cooley-Tukey FFT,
/// Higham (2002), Theorem 24.2:
///   ||y_hat - y|| / ||y|| <= L*eta / (1 - L*eta),  L = log2(n),
///   eta = mu + gamma_4 * (sqrt(2) + mu),  mu = twiddle error bound.
template <typename T>
double fft_error_bound(std::size_t n) {
    const double u = unit_roundoff<T>();
    const double mu = twiddle_error_bound<T>();
    const double eta = mu + gamma(4, u) * (std::sqrt(2.0) + mu);
    const double levels = std::log2(static_cast<double>(n));
    return levels * eta / (1.0 - levels * eta);
}

/// First-order normwise bound for one mixed-radix stage of radix r
/// (docs/mathematics/fft-any-length.md §4): every output is a combination of
/// r twiddled inputs with coefficients of modulus <= 1 computed in at most
/// r + 3 rounding steps (radix 3, 7, 11, 13: twiddle product 2, product with
/// w_r 2 or c * sum 1 plus rotation, r - 1 additions; radix 2, 4, 5 need r + 2),
/// so |dy_q| <= (sqrt(2) gamma_{r+3} + 2 mu) sum_j |e_j|;
/// with sum_j |e_j| <= sqrt(r) ||e|| and ||y|| = sqrt(r) ||e|| the relative
/// stage error is at most sqrt(r) (sqrt(2) gamma_{r+3} + 2 mu). Stages add.
template <typename T>
double mixed_radix_error_bound(const std::vector<std::uint32_t>& radices) {
    const double u = unit_roundoff<T>();
    const double mu = twiddle_error_bound<T>();
    double b = 0;
    for (std::uint32_t r : radices) {
        const double rd = static_cast<double>(r);
        b += std::sqrt(rd) * (std::sqrt(2.0) * gamma(rd + 3, u) + 2 * mu);
    }
    return b / (1 - b);
}

/// Bound for Bluestein's algorithm (fft-any-length.md §4): the convolution of
/// a = x.c (||a||_2 = ||x||, ||a||_1 <= sqrt(N) ||x||) with the chirp filter
/// b (||b||_2 = sqrt(2N-1), ||b||_1 = 2N-1) through complex FFTs of length M
/// (bound B), plus the chirp products, relative to ||X|| = sqrt(N) ||x||.
template <typename T>
double bluestein_error_bound(std::size_t n, std::size_t m) {
    const double u = unit_roundoff<T>();
    const double mu = twiddle_error_bound<T>();
    const double b = fft_error_bound<T>(m);
    const double beta = fft_error_bound<double>(m) + u;  // precomputed filter spectrum
    const double nd = static_cast<double>(n);
    const double b2 = std::sqrt(2 * nd - 1), b1 = 2 * nd - 1, a1 = std::sqrt(nd);
    const double conv = b * (b1 + a1 * b2) + (std::sqrt(2.0) * gamma(2, u) + b + beta) * a1 * b2;
    return conv / std::sqrt(nd) + 2 * (std::sqrt(2.0) * gamma(2, u) + mu);
}

/// Bound of the complex FFT of length n for whichever algorithm FftPlan uses.
template <typename T, typename Plan>
double fft_bound_for(const Plan& plan) {
    switch (plan.algorithm()) {
        case mddsp::FftAlgorithm::radix2: return fft_error_bound<T>(plan.size());
        case mddsp::FftAlgorithm::mixed_radix: return mixed_radix_error_bound<T>(plan.factors());
        default: return bluestein_error_bound<T>(plan.size(), plan.workspace_size());
    }
}

/// Normwise relative error bound of RealFftPlan::forward over bins 0..N/2
/// (docs/mathematics/real-fft.md §4). The separation X = P Z satisfies
/// |X[k]| <= |Z[k]| + |Z[M-k]|, so ||P E|| <= 2||E||, and ||Z|| <= ||X_half||.
/// The half-length FFT therefore contributes 2*B(M); the separation itself
/// rounds each bin with an error of at most (8u + mu)*(|Z[k]| + |Z[M-k]|)
/// (two additions, one complex multiplication by a twiddle with error mu, one
/// final addition and the scaling), contributing 2*(8u + mu).
template <typename T>
double real_fft_error_bound(std::size_t n) {
    if (n <= 1) return unit_roundoff<T>();
    const double u = unit_roundoff<T>();
    return 2 * fft_error_bound<T>(n / 2) + 2 * (8 * u + twiddle_error_bound<T>());
}

/// Bound on |X_hat[k] - X[k]| / ||x||_1 for the direct-summation DFT:
/// complex products (error sqrt(2)*gamma_2 each, Higham Lemma 3.5), inexact
/// factors (mu), and recursive summation of n terms (gamma_{n-1}) per real
/// component, combined over both components.
template <typename T>
double dft_abs_error_bound(std::size_t n) {
    const double u = unit_roundoff<T>();
    const double mu = twiddle_error_bound<T>();
    return std::sqrt(2.0) * (gamma(static_cast<double>(n) + 1, u) + mu) * (1 + u);
}

/// Normwise relative bound implied by dft_abs_error_bound:
/// ||X_hat - X||_2 <= sqrt(n) * b * ||x||_1 <= n * b * ||x||_2, and
/// ||X||_2 = sqrt(n) * ||x||_2.
template <typename T>
double dft_error_bound(std::size_t n) {
    return std::sqrt(static_cast<double>(n)) * dft_abs_error_bound<T>(n);
}

/// Uniform random complex samples in [-1, 1)^2, deterministic for a seed.
template <Real T>
std::vector<Complex<T>> random_signal(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<Complex<T>> x(n);
    for (auto& z : x) {
        const double re = dist(rng);
        const double im = dist(rng);
        z = {static_cast<T>(re), static_cast<T>(im)};
    }
    return x;
}

template <Real From>
std::vector<Complex<double>> to_double(std::span<const Complex<From>> x) {
    std::vector<Complex<double>> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] = {static_cast<double>(x[i].real()), static_cast<double>(x[i].imag())};
    }
    return y;
}

/// Sum of |z|^2 in double with Neumaier compensation; relative error about 2u
/// for the summation, independent of the length.
template <Real T>
double squared_norm(std::span<const Complex<T>> x) {
    double sum = 0.0;
    double compensation = 0.0;
    for (const auto& z : x) {
        const double re = z.real();
        const double im = z.imag();
        for (const double term : {re * re, im * im}) {
            const double t = sum + term;
            compensation += std::abs(sum) >= std::abs(term) ? (sum - t) + term : (term - t) + sum;
            sum = t;
        }
    }
    return sum + compensation;
}

/// ||a - b||_2 / ||b||_2 with b as the reference.
template <Real A>
double relative_error(std::span<const Complex<A>> a, std::span<const Complex<double>> b) {
    std::vector<Complex<double>> diff(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff[i] = Complex<double>(a[i].real(), a[i].imag()) - b[i];
    }
    return std::sqrt(squared_norm<double>(diff) / squared_norm<double>(b));
}

}  // namespace mddsp::test
