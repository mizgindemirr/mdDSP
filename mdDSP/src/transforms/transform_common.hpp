#pragma once

#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "mddsp/core/types.hpp"

namespace mddsp::detail {

/// exp(-2*pi*i*k/n), computed in double precision.
///
/// The angle is reduced to [0, pi/4] with exact integer arithmetic before
/// calling sin/cos, so that
///   - no rounding error from a large angle reaches sin/cos,
///   - values at multiples of pi/2 are exact (cos(pi/2) is 0, not 6e-17),
///   - unit_root(n-k, n) == conj(unit_root(k, n)) and
///     unit_root(k + n/2, n) == -unit_root(k, n) hold bit for bit.
/// Requires 1 <= n <= 2^60.
/// sqrt(1/2) correctly rounded: cos and sin of pi/4.
inline constexpr double sqrt_half = 0.707106781186547524400844362104849039;

inline std::complex<double> unit_root(std::uint64_t k, std::uint64_t n) {
    constexpr double quarter_pi = 0.785398163397448309615660845819875721;
    k %= n;
    // theta = 2*pi*k/n = (pi/4) * (8k/n): octant index and remainder over n.
    const std::uint64_t scaled = 8 * k;
    const std::uint64_t octant = scaled / n;
    const std::uint64_t rem = scaled - octant * n;

    // (c, s) = (cos, sin) of alpha = theta - quadrant*pi/2, alpha in [0, pi/2).
    double c;
    double s;
    if (octant % 2 == 0) {
        const double phi = quarter_pi * (static_cast<double>(rem) / static_cast<double>(n));
        c = std::cos(phi);
        s = std::sin(phi);
    } else if (rem == 0) {
        // alpha = pi/4 exactly: cos = sin = sqrt(1/2). sin(fl(pi/4)) and
        // cos(fl(pi/4)) differ in the last bit when correctly rounded
        // (0.70710678118654746 vs ...757; MSVC's CRT happens to return ...757
        // for both), which would break the exact symmetries of the roots.
        c = sqrt_half;
        s = sqrt_half;
    } else {
        // alpha = pi/2 - phi with phi = (pi/4) * (n - rem)/n in (0, pi/4).
        const double phi = quarter_pi * (static_cast<double>(n - rem) / static_cast<double>(n));
        c = std::sin(phi);
        s = std::cos(phi);
    }

    double cos_theta;
    double sin_theta;
    switch (octant / 2) {
        case 0: cos_theta = c;  sin_theta = s;  break;
        case 1: cos_theta = -s; sin_theta = c;  break;
        case 2: cos_theta = -c; sin_theta = -s; break;
        default: cos_theta = s; sin_theta = -c; break;
    }
    return {cos_theta, -sin_theta};
}

/// Calls out(k, unit_root(k, n)) for k in [0, count), with bit-identical
/// results to unit_root but, when n is a multiple of 8, only n/8 + 1 sin/cos
/// evaluations: every reduced angle unit_root uses is then (pi/4) * 8j/n for
/// an integer j in [0, n/8], so the values can be tabulated once and mapped to
/// each octant by the same exact swaps and sign changes.
template <typename Out>
void generate_unit_roots(std::uint64_t n, std::uint64_t count, Out&& out) {
    if (n % 8 != 0) {
        for (std::uint64_t k = 0; k < count; ++k) out(static_cast<std::size_t>(k), unit_root(k, n));
        return;
    }
    constexpr double quarter_pi = 0.785398163397448309615660845819875721;
    const std::uint64_t eighth = n / 8;
    std::vector<double> cos_j(static_cast<std::size_t>(eighth + 1));
    std::vector<double> sin_j(static_cast<std::size_t>(eighth + 1));
    for (std::uint64_t j = 0; j <= eighth; ++j) {
        const double phi = quarter_pi * (static_cast<double>(8 * j) / static_cast<double>(n));
        cos_j[static_cast<std::size_t>(j)] = std::cos(phi);
        sin_j[static_cast<std::size_t>(j)] = std::sin(phi);
    }
    // j = n/8 is pi/4: the same exact value as unit_root (see there).
    cos_j[static_cast<std::size_t>(eighth)] = sqrt_half;
    sin_j[static_cast<std::size_t>(eighth)] = sqrt_half;
    // Octant and remainder of 8k over n, advanced incrementally (k -> k+1 adds
    // 8 to the remainder, at most one wrap since n >= 8): no division per root.
    std::uint64_t octant = 0;
    std::uint64_t rem = 0;
    for (std::uint64_t k = 0; k < count; ++k) {
        double c;
        double s;
        if (octant % 2 == 0) {
            const auto j = static_cast<std::size_t>(rem / 8);
            c = cos_j[j];
            s = sin_j[j];
        } else {
            const auto j = static_cast<std::size_t>((n - rem) / 8);
            c = sin_j[j];
            s = cos_j[j];
        }
        double cos_theta;
        double sin_theta;
        switch (octant / 2) {
            case 0: cos_theta = c;  sin_theta = s;  break;
            case 1: cos_theta = -s; sin_theta = c;  break;
            case 2: cos_theta = -c; sin_theta = -s; break;
            default: cos_theta = s; sin_theta = -c; break;
        }
        out(static_cast<std::size_t>(k), std::complex<double>(cos_theta, -sin_theta));
        rem += 8;
        if (rem >= n) {
            rem -= n;
            octant = (octant + 1) % 8;
        }
    }
}

/// Factor applied to the output of a transform of length n.
template <Real T>
T scale_factor(Direction direction, Normalization norm, std::size_t n) {
    const double nd = static_cast<double>(n);
    switch (norm) {
        case Normalization::ortho:
            return static_cast<T>(1.0 / std::sqrt(nd));
        case Normalization::forward:
            return direction == Direction::forward ? static_cast<T>(1.0 / nd) : T{1};
        case Normalization::backward:
        default:
            return direction == Direction::inverse ? static_cast<T>(1.0 / nd) : T{1};
    }
}

template <typename T>
bool ranges_overlap(std::span<const T> a, std::span<const T> b) {
    const std::less<const T*> before;
    return before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

/// True if the byte ranges [a, a + a_bytes) and [b, b + b_bytes) intersect;
/// for buffers of different element types (Phase 9.8, SC-006).
inline bool bytes_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    const auto* pa = static_cast<const unsigned char*>(a);
    const auto* pb = static_cast<const unsigned char*>(b);
    const std::less<const unsigned char*> before;
    return a_bytes != 0 && b_bytes != 0 && before(pa, pb + b_bytes) && before(pb, pa + a_bytes);
}

[[noreturn]] inline void throw_size_mismatch(const char* where, std::size_t expected, std::size_t got) {
    throw std::invalid_argument(std::string(where) + ": expected " + std::to_string(expected) +
                                " elements, got " + std::to_string(got));
}

}  // namespace mddsp::detail
