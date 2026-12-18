#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>

#include "test_support.hpp"
#include "transforms/transform_common.hpp"

namespace mddsp {
namespace {

using detail::unit_root;

TEST(UnitRoot, ExactAtQuadrantPoints) {
    for (std::uint64_t n = 4; n <= (1u << 20); n *= 2) {
        EXPECT_EQ(unit_root(0, n), std::complex<double>(1, 0));
        EXPECT_EQ(unit_root(n / 4, n), std::complex<double>(0, -1));
        EXPECT_EQ(unit_root(n / 2, n), std::complex<double>(-1, 0));
        EXPECT_EQ(unit_root(3 * n / 4, n), std::complex<double>(0, 1));
    }
    // Non-power-of-two sizes divisible by 4.
    for (std::uint64_t n : {12u, 20u, 100u, 1000u}) {
        EXPECT_EQ(unit_root(n / 4, n), std::complex<double>(0, -1)) << "n=" << n;
        EXPECT_EQ(unit_root(n / 2, n), std::complex<double>(-1, 0)) << "n=" << n;
    }
}

TEST(UnitRoot, ExactSymmetries) {
    for (std::uint64_t n : {6u, 8u, 15u, 64u, 1000u, 4096u, 65537u}) {
        for (std::uint64_t k = 1; k < n; ++k) {
            const auto w = unit_root(k, n);
            ASSERT_EQ(unit_root(n - k, n), std::conj(w)) << "n=" << n << " k=" << k;
            if (n % 2 == 0 && k < n / 2) {
                ASSERT_EQ(unit_root(k + n / 2, n), -w) << "n=" << n << " k=" << k;
            }
        }
    }
}

TEST(UnitRoot, ReducesIndexModuloN) {
    EXPECT_EQ(unit_root(7 + 3 * 16, 16), unit_root(7, 16));
}

// Agreement with std::polar evaluated at the unreduced angle. Neither is exact:
// polar's angle fl(fl(2*pi)*k/n) has a relative error up to 3u, i.e. up to
// 3u*2*pi < 19u absolute, and sin/cos add about one ulp per component
// (sqrt(2)*u combined); unit_root is within 5u (test_support.hpp). The
// tolerance is the sum, 26u; an octant-mapping mistake produces an O(1) error.
TEST(UnitRoot, AgreesWithDirectEvaluation) {
    constexpr double u = test::unit_roundoff<double>();
    std::mt19937_64 rng(42);
    for (std::uint64_t n : {3u, 7u, 8u, 1000u, 1u << 16, 1u << 20, 999983u}) {
        std::uniform_int_distribution<std::uint64_t> pick(0, n - 1);
        for (int trial = 0; trial < 2000; ++trial) {
            const std::uint64_t k = pick(rng);
            const double angle = -2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(n);
            const auto expected = std::polar(1.0, angle);
            ASSERT_LE(std::abs(unit_root(k, n) - expected), 26 * u) << "n=" << n << " k=" << k;
        }
    }
}

}  // namespace
}  // namespace mddsp

namespace mddsp {
namespace {

// The tabulated generator must reproduce unit_root bit for bit.
TEST(UnitRoot, GeneratorIsBitIdenticalToDirectEvaluation) {
    for (std::uint64_t n : {1u, 2u, 4u, 8u, 12u, 24u, 1000u, 1024u, 1u << 16, 3u << 12}) {
        std::uint64_t mismatches = 0;
        detail::generate_unit_roots(n, n, [&](std::size_t k, std::complex<double> w) {
            if (w != detail::unit_root(k, n)) ++mismatches;
        });
        EXPECT_EQ(mismatches, 0u) << "n=" << n;
    }
}

}  // namespace
}  // namespace mddsp

namespace mddsp::detail {
namespace {

// At theta = pi/4 + m*pi/2 the reduced angle is pi/4, where cos = sin =
// sqrt(1/2). Correctly rounded sin(fl(pi/4)) and cos(fl(pi/4)) differ in the
// last bit (found with MinGW GCC 14, whose libm rounds correctly), so the
// value must not come from sin/cos: both components are sqrt(1/2) rounded.
TEST(UnitRoot, PiOverFourIsExactlySqrtHalfOnEveryLibm) {
    constexpr double r = 0.707106781186547524400844362104849039;
    for (std::uint64_t n : {8u, 16u, 24u, 1000u, 4096u}) {
        for (std::uint64_t m = 0; m < 4; ++m) {
            const std::uint64_t k = n / 8 + m * (n / 4);
            const auto w = unit_root(k, n);
            EXPECT_EQ(std::abs(w.real()), r) << n << " " << k;
            EXPECT_EQ(std::abs(w.imag()), r) << n << " " << k;
        }
        generate_unit_roots(n, n, [&](std::size_t k, std::complex<double> w) {
            ASSERT_EQ(w, unit_root(k, n)) << n << " " << k;
        });
    }
}

}  // namespace
}  // namespace mddsp::detail
