#include "mddsp/mathematics/windows.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

#include "transforms/transform_common.hpp"

namespace mddsp::window {
namespace {

std::size_t period(std::size_t n, Symmetry symmetry) {
    return symmetry == Symmetry::symmetric ? n - 1 : n;
}

}  // namespace

double bessel_i0(double x) {
    if (!(std::abs(x) <= 713.0)) {
        throw std::domain_error("bessel_i0: |x| must be at most 713 (the result overflows), got " +
                                std::to_string(x));
    }
    const double q = 0.25 * x * x;  // (x/2)^2
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k < 1000; ++k) {
        term *= q / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term < sum * (std::numeric_limits<double>::epsilon() / 16)) {
            break;
        }
    }
    return sum;
}

template <Real T>
void general_cosine(std::span<T> out, std::span<const double> coefficients, Symmetry symmetry) {
    const std::size_t n = out.size();
    if (n == 0) {
        return;
    }
    if (n == 1) {
        out[0] = T{1};
        return;
    }
    const std::size_t l = period(n, symmetry);
    for (std::size_t i = 0; i < n; ++i) {
        double w = 0.0;
        double sign = 1.0;
        for (std::size_t k = 0; k < coefficients.size(); ++k) {
            // cos(2*pi*k*i/L) from the exactly reduced root of unity (k*i mod L).
            w += sign * coefficients[k] * detail::unit_root((k * i) % l, l).real();
            sign = -sign;
        }
        out[i] = static_cast<T>(w);
    }
}

template <Real T>
void hann(std::span<T> out, Symmetry symmetry) {
    constexpr std::array<double, 2> a{0.5, 0.5};
    general_cosine<T>(out, a, symmetry);
}

template <Real T>
void hamming(std::span<T> out, Symmetry symmetry) {
    constexpr std::array<double, 2> a{0.54, 0.46};
    general_cosine<T>(out, a, symmetry);
}

template <Real T>
void blackman(std::span<T> out, Symmetry symmetry) {
    constexpr std::array<double, 3> a{0.42, 0.50, 0.08};
    general_cosine<T>(out, a, symmetry);
}

template <Real T>
void kaiser(std::span<T> out, double beta, Symmetry symmetry) {
    if (!(beta >= 0.0 && beta <= 700.0)) {
        throw std::invalid_argument("kaiser: beta must be in [0, 700], got " + std::to_string(beta));
    }
    const std::size_t n = out.size();
    if (n == 0) {
        return;
    }
    if (n == 1) {
        out[0] = T{1};
        return;
    }
    const double l = static_cast<double>(period(n, symmetry));
    const double denominator = bessel_i0(beta);
    for (std::size_t i = 0; i < n; ++i) {
        const double r = (2.0 * static_cast<double>(i) - l) / l;
        // 1 - r^2 as (1 - r)(1 + r): accurate near the edges where r -> +-1.
        const double arg = beta * std::sqrt(std::max(0.0, (1.0 - r) * (1.0 + r)));
        out[i] = static_cast<T>(bessel_i0(arg) / denominator);
    }
}

#define MDDSP_INSTANTIATE_WINDOWS(T)                                                       \
    template void general_cosine<T>(std::span<T>, std::span<const double>, Symmetry);        \
    template void hann<T>(std::span<T>, Symmetry);                                           \
    template void hamming<T>(std::span<T>, Symmetry);                                        \
    template void blackman<T>(std::span<T>, Symmetry);                                       \
    template void kaiser<T>(std::span<T>, double, Symmetry);

MDDSP_INSTANTIATE_WINDOWS(float)
MDDSP_INSTANTIATE_WINDOWS(double)
#undef MDDSP_INSTANTIATE_WINDOWS

}  // namespace mddsp::window
