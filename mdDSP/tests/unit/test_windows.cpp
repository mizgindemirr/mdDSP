#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mddsp/mathematics/windows.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

using window::Symmetry;

template <typename T>
class Windows : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(Windows, SampleTypes);

template <Real T, typename F>
std::vector<T> make(std::size_t n, Symmetry s, F&& f) {
    std::vector<T> w(n);
    f(std::span<T>(w), s);
    return w;
}

template <Real T>
auto all_windows() {
    using Fn = std::function<void(std::span<T>, Symmetry)>;
    return std::vector<std::pair<const char*, Fn>>{
        {"hann", [](std::span<T> o, Symmetry s) { window::hann<T>(o, s); }},
        {"hamming", [](std::span<T> o, Symmetry s) { window::hamming<T>(o, s); }},
        {"blackman", [](std::span<T> o, Symmetry s) { window::blackman<T>(o, s); }},
        {"kaiser", [](std::span<T> o, Symmetry s) { window::kaiser<T>(o, 8.6, s); }},
    };
}

// The cosines come from exactly reduced roots of unity whose real parts are
// symmetric bit for bit, so symmetric windows are exactly symmetric.
TYPED_TEST(Windows, SymmetricWindowsAreExactlySymmetric) {
    using T = TypeParam;
    for (const auto& [name, f] : all_windows<T>()) {
        for (std::size_t n = 1; n <= 129; ++n) {
            const auto w = make<T>(n, Symmetry::symmetric, f);
            for (std::size_t i = 0; i < n; ++i) {
                ASSERT_EQ(w[i], w[n - 1 - i]) << name << " n=" << n << " i=" << i;
            }
        }
    }
}

// A periodic window of length N is the symmetric window of length N+1 without
// its last sample; both evaluate the same expressions, so this holds exactly.
TYPED_TEST(Windows, PeriodicIsTruncatedSymmetric) {
    using T = TypeParam;
    for (const auto& [name, f] : all_windows<T>()) {
        for (std::size_t n : {1u, 2u, 7u, 64u, 255u}) {
            const auto p = make<T>(n, Symmetry::periodic, f);
            const auto s = make<T>(n + 1, Symmetry::symmetric, f);
            if (n == 1) continue;  // length-1 windows are {1} by definition
            for (std::size_t i = 0; i < n; ++i) {
                ASSERT_EQ(p[i], s[i]) << name << " n=" << n << " i=" << i;
            }
        }
    }
}

TYPED_TEST(Windows, HannHasExactZerosAndPeak) {
    using T = TypeParam;
    for (std::size_t n : {3u, 5u, 65u, 1025u}) {
        const auto w = make<T>(n, Symmetry::symmetric, [](std::span<T> o, Symmetry s) { window::hann<T>(o, s); });
        EXPECT_EQ(w[0], T{0});
        EXPECT_EQ(w[n - 1], T{0});
        EXPECT_EQ(w[(n - 1) / 2], T{1});
    }
}

// Equivalent noise bandwidth N*sum(w^2)/sum(w)^2 of periodic cosine windows is
// exact: sum cos(2*pi*k*n/N) = 0 and sum cos^2 = N/2 for 0 < k < N/2, so
// ENBW = (a0^2 + sum_{k>0} a_k^2 / 2) / a0^2. Hann 1.5, Hamming
// 1.36282578875..., Blackman 1.72675736961.... The sums are evaluated in double
// over n terms, so the tolerance is 4*gamma_n(double) plus the rounding of the
// window values to T (relative 2u each in sum(w) and sum(w^2), squared ratio).
TYPED_TEST(Windows, EquivalentNoiseBandwidthMatchesTheory) {
    using T = TypeParam;
    struct Case { const char* name; double enbw; std::function<void(std::span<T>, Symmetry)> f; };
    const std::vector<Case> cases{
        {"hann", 1.5, [](std::span<T> o, Symmetry s) { window::hann<T>(o, s); }},
        {"hamming", (0.54 * 0.54 + 0.46 * 0.46 / 2) / (0.54 * 0.54),
         [](std::span<T> o, Symmetry s) { window::hamming<T>(o, s); }},
        {"blackman", (0.42 * 0.42 + 0.25 / 2 + 0.0064 / 2) / (0.42 * 0.42),
         [](std::span<T> o, Symmetry s) { window::blackman<T>(o, s); }},
    };
    for (const auto& c : cases) {
        for (std::size_t n : {8u, 64u, 1000u, 4096u}) {
            const auto w = make<T>(n, Symmetry::periodic, c.f);
            double s1 = 0, s2 = 0;
            for (T v : w) {
                s1 += v;
                s2 += static_cast<double>(v) * v;
            }
            const double enbw = static_cast<double>(n) * s2 / (s1 * s1);
            const double tol = 4 * test::gamma(static_cast<double>(n), test::unit_roundoff<double>()) +
                               6 * test::unit_roundoff<T>();
            EXPECT_NEAR(enbw, c.enbw, tol * c.enbw) << c.name << " n=" << n;
        }
    }
}

// Reference values from mpmath at 30 digits; the series has positive terms
// only, so a few units of rounding are expected (tolerance 8u).
TEST(BesselI0, MatchesHighPrecisionValues) {
    constexpr double u = test::unit_roundoff<double>();
    EXPECT_EQ(window::bessel_i0(0.0), 1.0);
    const std::pair<double, double> cases[] = {
        {1.0, 1.26606587775200833559824462521},
        {5.0, 27.2398718236044468945442320759},
        {10.0, 2815.71662846625447146981115343},
        {50.0, 293255378384933632665.467507946},
    };
    for (const auto& [x, expected] : cases) {
        EXPECT_NEAR(window::bessel_i0(x), expected, 8 * u * expected) << "x=" << x;
        EXPECT_EQ(window::bessel_i0(-x), window::bessel_i0(x));
    }
    EXPECT_THROW(window::bessel_i0(800.0), std::domain_error);
    EXPECT_THROW(window::bessel_i0(std::nan("")), std::domain_error);
}

TYPED_TEST(Windows, KaiserLimitsAndValidation) {
    using T = TypeParam;
    std::vector<T> w(33);
    window::kaiser<T>(w, 0.0, Symmetry::symmetric);
    for (T v : w) EXPECT_EQ(v, T{1});  // beta = 0: rectangular
    window::kaiser<T>(w, 6.0, Symmetry::symmetric);
    EXPECT_EQ(w[16], T{1});
    EXPECT_NEAR(w[0], 1.0 / window::bessel_i0(6.0), 4 * test::unit_roundoff<T>());
    EXPECT_THROW(window::kaiser<T>(w, -1.0, Symmetry::symmetric), std::invalid_argument);
    EXPECT_THROW(window::kaiser<T>(w, 701.0, Symmetry::symmetric), std::invalid_argument);
}

}  // namespace
}  // namespace mddsp
