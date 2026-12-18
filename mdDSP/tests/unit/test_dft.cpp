#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "mddsp/transforms/dft.hpp"
#include "test_support.hpp"
#include "transforms/transform_common.hpp"

namespace mddsp {
namespace {

template <typename T>
class Dft : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(Dft, SampleTypes);

template <Real T>
std::vector<Complex<T>> run_dft(const std::vector<Complex<T>>& x, Direction dir,
                                Normalization norm = Normalization::backward) {
    std::vector<Complex<T>> y(x.size());
    dft<T>(x, y, dir, norm);
    return y;
}

// An impulse at n = 0 multiplies only w^0 = 1 (stored exactly), so every bin is
// exactly 1.
TYPED_TEST(Dft, ImpulseGivesFlatSpectrumExactly) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= 40; ++n) {
        std::vector<Complex<T>> x(n);
        x[0] = {1, 0};
        const auto y = run_dft(x, Direction::forward);
        for (std::size_t k = 0; k < n; ++k) {
            ASSERT_EQ(y[k], Complex<T>(1, 0)) << "n=" << n << " k=" << k;
        }
    }
}

// x[n] = exp(+2*pi*i*j*n/N) must give N at bin j and zero elsewhere (frequency
// localisation), for lengths that are not powers of two. The input itself is
// rounded (relative error <= mu per sample), which contributes at most mu*N to
// any bin, so the per-bin tolerance is (abs bound + mu) * ||x||_1 with
// ||x||_1 = N.
TYPED_TEST(Dft, ComplexExponentialLocalizesToOneBin) {
    using T = TypeParam;
    for (std::size_t n : {3u, 5u, 7u, 12u, 30u, 97u, 100u, 257u}) {
        const double tol = (test::dft_abs_error_bound<T>(n) + test::twiddle_error_bound<T>()) * static_cast<double>(n);
        for (std::size_t j : {std::size_t{0}, std::size_t{1}, n / 3, n - 1}) {
            std::vector<Complex<T>> x(n);
            for (std::size_t i = 0; i < n; ++i) {
                const auto w = std::conj(detail::unit_root(j * i, n));
                x[i] = {static_cast<T>(w.real()), static_cast<T>(w.imag())};
            }
            const auto y = run_dft(x, Direction::forward);
            for (std::size_t k = 0; k < n; ++k) {
                const std::complex<double> expected = k == j ? static_cast<double>(n) : 0.0;
                const std::complex<double> got(y[k].real(), y[k].imag());
                ASSERT_LE(std::abs(got - expected), tol) << "n=" << n << " j=" << j << " k=" << k;
            }
        }
    }
}

// For real input, X[N-k] = conj(X[k]). Because the root table satisfies
// w[N-i] = conj(w[i]) bit for bit, the computed spectrum is exactly Hermitian.
TYPED_TEST(Dft, RealInputGivesExactlyHermitianSpectrum) {
    using T = TypeParam;
    for (std::size_t n : {2u, 9u, 16u, 31u, 120u}) {
        auto x = test::random_signal<T>(n, 7 + n);
        for (auto& z : x) z = {z.real(), 0};
        const auto y = run_dft(x, Direction::forward);
        for (std::size_t k = 1; k < n; ++k) {
            ASSERT_EQ(y[n - k], std::conj(y[k])) << "n=" << n << " k=" << k;
        }
    }
}

// idft(dft(x)) = x. With b = dft_error_bound: the forward error E1 has
// ||E1|| <= b*||X|| = b*sqrt(N)*||x||, and the scaled inverse maps it to a
// vector of norm ||E1||/sqrt(N) <= b*||x||. The inverse adds its own error,
// at most b*||X_hat||/sqrt(N) <= b*(1+b)*||x||. The rounding of the constant 1/N
// adds up to 2u. Total: (2b + b^2 + 2u) * ||x||.
TYPED_TEST(Dft, RoundTripRecoversInput) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= 64; ++n) {
        const auto x = test::random_signal<T>(n, 100 + n);
        const auto back = run_dft(run_dft(x, Direction::forward), Direction::inverse);
        const auto xd = test::to_double<T>(x);
        const double bound = 2 * test::dft_error_bound<T>(n) + std::pow(test::dft_error_bound<T>(n), 2) +
                             2 * test::unit_roundoff<T>();
        EXPECT_LE(test::relative_error<T>(back, xd), bound) << "n=" << n;
    }
}

// Each normalisation differs from `backward` only by the final scale factor.
TYPED_TEST(Dft, NormalizationModesScaleConsistently) {
    using T = TypeParam;
    const std::size_t n = 24;
    const auto x = test::random_signal<T>(n, 5);
    const auto plain = test::to_double<T>(run_dft(x, Direction::forward, Normalization::backward));
    const auto ortho = run_dft(x, Direction::forward, Normalization::ortho);
    const auto fwd = run_dft(x, Direction::forward, Normalization::forward);
    std::vector<Complex<double>> plain_ortho(n), plain_fwd(n);
    for (std::size_t k = 0; k < n; ++k) {
        plain_ortho[k] = plain[k] / std::sqrt(24.0);
        plain_fwd[k] = plain[k] / 24.0;
    }
    // Two extra roundings: the scale constant and the multiplication.
    const double tol = 3 * test::unit_roundoff<T>();
    EXPECT_LE(test::relative_error<T>(ortho, plain_ortho), tol);
    EXPECT_LE(test::relative_error<T>(fwd, plain_fwd), tol);
}

TYPED_TEST(Dft, RejectsInvalidArguments) {
    using T = TypeParam;
    std::vector<Complex<T>> a(8), b(7), empty;
    EXPECT_THROW(dft<T>(a, b, Direction::forward), std::invalid_argument);
    EXPECT_THROW(dft<T>(empty, empty, Direction::forward), std::invalid_argument);
    EXPECT_THROW(dft<T>(a, a, Direction::forward), std::invalid_argument);
    std::vector<Complex<T>> big(16);
    EXPECT_THROW(dft<T>(std::span<const Complex<T>>(big.data(), 8), std::span<Complex<T>>(big.data() + 4, 8),
                        Direction::forward),
                 std::invalid_argument);
}

}  // namespace
}  // namespace mddsp
