#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mddsp/mathematics/convolution.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

template <typename T>
class Convolution : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(Convolution, SampleTypes);

constexpr ConvolutionMethod methods[] = {ConvolutionMethod::direct, ConvolutionMethod::fft,
                                         ConvolutionMethod::automatic};

template <Real T>
std::vector<T> integers(std::size_t n, int range, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> d(-range, range);
    std::vector<T> x(n);
    for (auto& v : x) v = static_cast<T>(d(rng));
    return x;
}

template <Real T>
std::vector<T> uniform(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> d(-1, 1);
    std::vector<T> x(n);
    for (auto& v : x) v = static_cast<T>(d(rng));
    return x;
}

/// Exact for integer inputs as long as partial sums stay below 2^53; also the
/// reference for float tests (its own error is negligible against float's).
template <Real T>
std::vector<double> reference(const std::vector<T>& a, const std::vector<T>& b) {
    std::vector<double> c(a.size() + b.size() - 1, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j) c[i + j] += static_cast<double>(a[i]) * b[j];
    return c;
}

template <Real T>
std::vector<T> run(const std::vector<T>& a, const std::vector<T>& b, ConvolutionMethod m) {
    std::vector<T> c(a.size() + b.size() - 1);
    convolve<T>(a, b, c, m);
    return c;
}

double norm1(const auto& x) { double s = 0; for (auto v : x) s += std::abs(static_cast<double>(v)); return s; }
double norm2(const auto& x) { double s = 0; for (auto v : x) s += static_cast<double>(v) * v; return std::sqrt(s); }

/// Normwise bound for FFT convolution (docs/mathematics/convolution.md §3):
/// with b_r the real-FFT bound at length L,
///   ||c_hat - c|| <= sqrt(2) * [ b_r (||a||_2 ||b||_1 + ||a||_1 ||b||_2)
///                               + (sqrt(2) gamma_2 + b_r) ||a||_1 ||b||_2 ].
template <Real T>
double fft_convolution_bound(const std::vector<T>& a, const std::vector<T>& b) {
    std::size_t len = 1;
    while (len < a.size() + b.size() - 1) len *= 2;
    const double br = test::real_fft_error_bound<T>(len);
    const double u = test::unit_roundoff<T>();
    return std::sqrt(2.0) * (br * (norm2(a) * norm1(b) + norm1(a) * norm2(b)) +
                             (std::sqrt(2.0) * test::gamma(2, u) + br) * norm1(a) * norm2(b));
}

// Small integers (|values| <= 8, length <= 300): every product and partial sum
// is an integer below 2^24, so the direct method is exact in both precisions.
TYPED_TEST(Convolution, DirectIsExactForSmallIntegers) {
    using T = TypeParam;
    for (auto [na, nb] : {std::pair{1u, 1u}, {1u, 7u}, {5u, 3u}, {64u, 64u}, {300u, 17u}}) {
        const auto a = integers<T>(na, 8, na);
        const auto b = integers<T>(nb, 8, nb + 1);
        const auto c = run(a, b, ConvolutionMethod::direct);
        const auto ref = reference(a, b);
        for (std::size_t k = 0; k < c.size(); ++k) ASSERT_EQ(static_cast<double>(c[k]), ref[k]);
    }
}

TYPED_TEST(Convolution, FftMethodWithinErrorBound) {
    using T = TypeParam;
    for (auto [na, nb] : {std::pair{1u, 1u}, {2u, 3u}, {100u, 100u}, {1000u, 31u}, {4096u, 4096u}, {5000u, 3u}}) {
        // Integer inputs make the reference exact for double; uniform inputs
        // exercise non-representable values (reference computed in double).
        for (bool use_integers : {true, false}) {
            const auto a = use_integers ? integers<T>(na, 100, na) : uniform<T>(na, na);
            const auto b = use_integers ? integers<T>(nb, 100, nb + 7) : uniform<T>(nb, nb + 7);
            const auto c = run(a, b, ConvolutionMethod::fft);
            const auto ref = reference(a, b);
            double err = 0;
            for (std::size_t k = 0; k < c.size(); ++k) err += std::pow(static_cast<double>(c[k]) - ref[k], 2);
            EXPECT_LE(std::sqrt(err), fft_convolution_bound(a, b)) << na << "x" << nb;
        }
    }
}

// Direct method: inner-product bound |c_hat_k - c_k| <= gamma_m (|a|*|b|)_k
// with m = number of terms (Higham 2002, eq. 3.5).
TYPED_TEST(Convolution, DirectWithinInnerProductBound) {
    using T = TypeParam;
    const auto a = uniform<T>(700, 1);
    const auto b = uniform<T>(300, 2);
    const auto c = run(a, b, ConvolutionMethod::direct);
    std::vector<T> abs_a(a.size()), abs_b(b.size());
    for (std::size_t i = 0; i < a.size(); ++i) abs_a[i] = std::abs(a[i]);
    for (std::size_t i = 0; i < b.size(); ++i) abs_b[i] = std::abs(b[i]);
    const auto ref = reference(a, b);
    const auto mag = reference(abs_a, abs_b);
    // The double-precision reference has its own error of at most
    // gamma_300(double) * mag, added to the tolerance.
    const double g = test::gamma(300, test::unit_roundoff<T>()) + test::gamma(300, test::unit_roundoff<double>());
    for (std::size_t k = 0; k < c.size(); ++k) {
        ASSERT_LE(std::abs(static_cast<double>(c[k]) - ref[k]), g * mag[k]) << "k=" << k;
    }
}

TYPED_TEST(Convolution, CircularConvolutionShiftsByImpulse) {
    using T = TypeParam;
    const std::size_t n = 37;
    const auto a = integers<T>(n, 50, 3);
    for (auto method : methods) {
        for (std::size_t shift : {0u, 1u, 36u}) {
            std::vector<T> delta(n, T{0});
            delta[shift] = T{1};
            std::vector<T> out(n);
            circular_convolve<T>(a, delta, out, method);
            for (std::size_t k = 0; k < n; ++k) {
                // FFT method: integer results within bound << 0.5 are recovered by rounding.
                ASSERT_EQ(std::round(out[k]), a[(k + n - shift) % n]) << "shift=" << shift << " k=" << k;
            }
        }
    }
}

// correlate(a, b)[Nb-1 + lag] = sum_n a[n + lag] b[n]: check against the
// definition with exact integer arithmetic; autocorrelation is symmetric.
TYPED_TEST(Convolution, CorrelationMatchesDefinition) {
    using T = TypeParam;
    const auto a = integers<T>(20, 9, 5);
    const auto b = integers<T>(7, 9, 6);
    std::vector<T> c(26);
    correlate<T>(a, b, c, ConvolutionMethod::direct);
    for (int lag = -6; lag <= 19; ++lag) {
        double expected = 0;
        for (int n = 0; n < 7; ++n) {
            const int i = n + lag;
            if (i >= 0 && i < 20) expected += static_cast<double>(a[static_cast<std::size_t>(i)]) * b[static_cast<std::size_t>(n)];
        }
        ASSERT_EQ(static_cast<double>(c[static_cast<std::size_t>(lag + 6)]), expected) << "lag=" << lag;
    }
    std::vector<T> auto_c(39);
    correlate<T>(a, a, auto_c, ConvolutionMethod::direct);
    for (std::size_t k = 0; k < 39; ++k) ASSERT_EQ(auto_c[k], auto_c[38 - k]);
}

TYPED_TEST(Convolution, AutomaticChoiceIsOneOfTheMethods) {
    EXPECT_EQ(choose_convolution_method(4, 4), ConvolutionMethod::direct);
    EXPECT_EQ(choose_convolution_method(1u << 16, 1u << 16), ConvolutionMethod::fft);
}

TYPED_TEST(Convolution, RejectsInvalidArguments) {
    using T = TypeParam;
    std::vector<T> a(4), b(3), empty, out(6), bad(5);
    EXPECT_THROW(convolve<T>(a, empty, bad), std::invalid_argument);
    EXPECT_THROW(convolve<T>(a, b, bad), std::invalid_argument);
    std::vector<T> shared(10);
    EXPECT_THROW(convolve<T>(std::span<const T>(shared.data(), 4), b, std::span<T>(shared.data() + 2, 6)),
                 std::invalid_argument);
    std::vector<T> c(4);
    EXPECT_THROW(circular_convolve<T>(a, b, c), std::invalid_argument);
    EXPECT_NO_THROW(convolve<T>(a, b, out));
}

}  // namespace
}  // namespace mddsp
