#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "mddsp/transforms/fft.hpp"
#include "mddsp/transforms/real_fft.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

template <typename T>
class RealFft : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(RealFft, SampleTypes);

template <Real T>
std::vector<T> random_real(std::size_t n, std::uint64_t seed) {
    const auto c = test::random_signal<T>(n, seed);
    std::vector<T> x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = c[i].real();
    return x;
}

template <Real T>
std::vector<Complex<T>> rfft(const RealFftPlan<T>& plan, const std::vector<T>& x,
                             Normalization norm = Normalization::backward) {
    std::vector<Complex<T>> y(plan.spectrum_size());
    plan.forward(x, y, norm);
    return y;
}

// x = [1, 2, 3, 4]: every intermediate value is a small integer and w_1 = -i
// is exact, so the spectrum [10, -2+2i, -2] is produced exactly.
TYPED_TEST(RealFft, SmallCasesAreExact) {
    using T = TypeParam;
    const RealFftPlan<T> p4(4);
    const auto y = rfft(p4, std::vector<T>{1, 2, 3, 4});
    EXPECT_EQ(y[0], Complex<T>(10, 0));
    EXPECT_EQ(y[1], Complex<T>(-2, 2));
    EXPECT_EQ(y[2], Complex<T>(-2, 0));
    const RealFftPlan<T> p1(1);
    EXPECT_EQ(rfft(p1, std::vector<T>{T(2.5)})[0], Complex<T>(T(2.5), 0));
    const RealFftPlan<T> p2(2);
    const auto y2 = rfft(p2, std::vector<T>{3, 5});
    EXPECT_EQ(y2[0], Complex<T>(8, 0));
    EXPECT_EQ(y2[1], Complex<T>(-2, 0));
}

// Against the double-precision complex FFT of the same real input, bins 0..N/2.
TYPED_TEST(RealFft, MatchesComplexFftWithinBound) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= (1u << 16); n *= 2) {
        const auto x = random_real<T>(n, n + 5);
        std::vector<Complex<double>> xc(n);
        for (std::size_t i = 0; i < n; ++i) xc[i] = static_cast<double>(x[i]);
        const auto full = fft<double>(xc);
        const std::vector<Complex<double>> reference(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(n / 2 + 1));
        const auto y = rfft(RealFftPlan<T>(n), x);
        const double bound = test::real_fft_error_bound<T>(n) + test::fft_error_bound<double>(n);
        EXPECT_LE(test::relative_error<T>(y, reference), bound / (1 - bound)) << "n=" << n;
        EXPECT_EQ(y[0].imag(), T{0});
        EXPECT_EQ(y[n / 2].imag(), T{0});
    }
}

// irfft(rfft(x)) = x: forward and inverse errors each bounded by the same
// argument, so (2b + b^2)*||x|| as for the complex transform.
TYPED_TEST(RealFft, RoundTripRecoversInput) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= (1u << 16); n *= 2) {
        const RealFftPlan<T> plan(n);
        const auto x = random_real<T>(n, 3 * n);
        for (auto norm : {Normalization::backward, Normalization::ortho, Normalization::forward}) {
            const auto y = rfft(plan, x, norm);
            std::vector<T> back(n);
            plan.inverse(y, back, norm);
            std::vector<Complex<T>> back_c(n);
            std::vector<Complex<double>> ref(n);
            for (std::size_t i = 0; i < n; ++i) {
                back_c[i] = back[i];
                ref[i] = static_cast<double>(x[i]);
            }
            const double b = test::real_fft_error_bound<T>(n);
            const double extra = norm == Normalization::ortho ? 4 * test::unit_roundoff<T>() : 0.0;
            EXPECT_LE(test::relative_error<T>(back_c, ref), 2 * b + b * b + extra) << "n=" << n;
        }
    }
}

TYPED_TEST(RealFft, InPlaceModeMatchesOutOfPlaceBitwise) {
    using T = TypeParam;
    for (std::size_t n : {1u, 2u, 4u, 64u, 4096u}) {
        const RealFftPlan<T> plan(n);
        const auto x = random_real<T>(n, n);
        const auto expected = rfft(plan, x);
        std::vector<Complex<T>> buffer(plan.spectrum_size());
        T* reals = reinterpret_cast<T*>(buffer.data());
        std::copy(x.begin(), x.end(), reals);
        plan.forward(std::span<const T>(reals, n), buffer);
        EXPECT_EQ(std::memcmp(buffer.data(), expected.data(), buffer.size() * sizeof(Complex<T>)), 0) << "n=" << n;
    }
}

// A real signal's bins 0 and N/2 are real; whatever imaginary part is passed
// in is ignored, as in numpy.fft.irfft.
TYPED_TEST(RealFft, InverseIgnoresImaginaryPartsOfDcAndNyquist) {
    using T = TypeParam;
    const RealFftPlan<T> plan(16);
    auto y = rfft(plan, random_real<T>(16, 1));
    std::vector<T> a(16), b(16);
    plan.inverse(y, a);
    y[0] = {y[0].real(), T(7)};
    y[8] = {y[8].real(), T(-3)};
    plan.inverse(y, b);
    EXPECT_EQ(a, b);
}

TYPED_TEST(RealFft, RejectsInvalidArguments) {
    using T = TypeParam;
    EXPECT_THROW(RealFftPlan<T>{0}, std::invalid_argument);
    const RealFftPlan<T> plan(8);
    std::vector<T> x(8), short_x(7);
    std::vector<Complex<T>> y(5), short_y(4);
    EXPECT_THROW(plan.forward(short_x, y), std::invalid_argument);
    EXPECT_THROW(plan.forward(x, short_y), std::invalid_argument);
    EXPECT_THROW(plan.inverse(short_y, x), std::invalid_argument);
    EXPECT_THROW(plan.inverse(y, short_x), std::invalid_argument);
    // Input starting inside the output but not at its beginning.
    T* reals = reinterpret_cast<T*>(y.data());
    EXPECT_THROW(plan.forward(std::span<const T>(reals + 1, 8), y), std::invalid_argument);
}

}  // namespace
}  // namespace mddsp
