#pragma once

// Jacobi elliptic functions with normalised argument, evaluated by Landen
// transformations, following S. J. Orfanidis, "Lecture Notes on Elliptic
// Filter Design" (2006). For modulus k with complete integral K = K(k):
//   cde(u, k) = cd(u K, k),  sne(u, k) = sn(u K, k),
// and asne is the inverse of sne. The descending Landen sequence
//   k_{n+1} = (k_n / (1 + k_n'))^2,   k_{n+1}' = 2 sqrt(k_n') / (1 + k_n')
// converges quadratically to zero; at a tiny modulus cd and sn reduce to cos
// and sin of (u * pi/2) (error O(k^2)), and the ascending recurrences carry the
// value back to modulus k.
//
// Every function takes the complementary modulus k' = sqrt(1 - k^2) as a
// separate, exactly known argument. Sharp filters have k close to 1 (or a
// discrimination k1 close to 0, whose complement is close to 1), and
// recomputing k' from a rounded k cancels catastrophically: with k' = 1e-6 it
// loses six digits. Carrying k' through the recursion with the second formula
// above avoids any cancellation.

#include <cmath>
#include <complex>
#include <numbers>
#include <utility>
#include <vector>

namespace mddsp::design::detail {

using Complex = std::complex<double>;

/// Modulus and its complement, both known to full relative precision.
struct Modulus {
    double k;
    double kp;
};

/// k_1, k_2, ... until k_n < 1e-9, where the O(k_n^2) error of the cos/sin
/// approximation is below double rounding.
inline std::vector<double> landen_sequence(Modulus m) {
    std::vector<double> v;
    double k = m.k, kp = m.kp;
    for (int i = 0; i < 64 && k >= 1e-9; ++i) {
        const double next_k = (k / (1.0 + kp)) * (k / (1.0 + kp));
        const double next_kp = 2.0 * std::sqrt(kp) / (1.0 + kp);
        k = next_k;
        kp = next_kp;
        v.push_back(k);
    }
    return v;
}

inline Complex ascend(Complex w, const std::vector<double>& v) {
    for (auto it = v.rbegin(); it != v.rend(); ++it) {
        w = (1.0 + *it) * w / (1.0 + *it * w * w);
    }
    return w;
}

inline Complex cde(Complex u, Modulus m) {
    return ascend(std::cos(u * (std::numbers::pi / 2)), landen_sequence(m));
}

inline Complex sne(Complex u, Modulus m) {
    return ascend(std::sin(u * (std::numbers::pi / 2)), landen_sequence(m));
}

/// u with sne(u, k) = w.
inline Complex asne(Complex w, Modulus m) {
    const auto v = landen_sequence(m);
    double previous = m.k;
    for (double kn : v) {
        w = w / (1.0 + std::sqrt(1.0 - w * w * previous * previous)) * (2.0 / (1.0 + kn));
        previous = kn;
    }
    return std::asin(w) * (2.0 / std::numbers::pi);
}

/// Solves the degree equation N K'(k)/K(k) = K'(k1)/K(k1) for the selectivity
/// k, given the order N and the discrimination k1, through the exact product
///   k' = (k1')^N * prod_{i=1}^{floor(N/2)} sn^4(u_i K', k1'),  u_i = (2i-1)/N,
/// which yields k' directly (sharp filters have k' << 1).
inline Modulus elliptic_degree(int n, Modulus k1) {
    const Modulus complement{k1.kp, k1.k};
    double kp = std::pow(k1.kp, n);
    for (int i = 1; i <= n / 2; ++i) {
        const double ui = (2.0 * i - 1.0) / n;
        const double s = sne(Complex(ui, 0.0), complement).real();
        kp *= s * s * s * s;
    }
    return {std::sqrt((1.0 - kp) * (1.0 + kp)), kp};
}

}  // namespace mddsp::design::detail
