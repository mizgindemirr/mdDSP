#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "mddsp/transforms/dft.hpp"
#include "mddsp/transforms/fft.hpp"
#include "mddsp/transforms/real_fft.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

template <typename T>
class FftAnyLength : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(FftAnyLength, SampleTypes);

template <Real T>
double algorithm_bound(const FftPlan<T>& plan) {
    switch (plan.algorithm()) {
        case FftAlgorithm::radix2: return test::fft_error_bound<T>(plan.size());
        case FftAlgorithm::mixed_radix: return test::mixed_radix_error_bound<T>(plan.factors());
        default: return test::bluestein_error_bound<T>(plan.size(), plan.workspace_size());
    }
}

template <Real T>
std::vector<Complex<T>> run(const FftPlan<T>& plan, const std::vector<Complex<T>>& x, Direction dir) {
    std::vector<Complex<T>> y(x.size());
    plan.execute(x, y, dir);
    return y;
}

TEST(FftAnyLength, ChoosesAlgorithmBySize) {
    EXPECT_EQ(FftPlan<double>(1024).algorithm(), FftAlgorithm::radix2);
    const FftPlan<double> p12(12);
    EXPECT_EQ(p12.algorithm(), FftAlgorithm::mixed_radix);
    EXPECT_EQ(p12.factors(), (std::vector<std::uint32_t>{4, 3}));
    EXPECT_EQ(FftPlan<double>(1000).factors(), (std::vector<std::uint32_t>{4, 2, 5, 5, 5}));
    EXPECT_EQ(FftPlan<double>(7 * 11 * 13).algorithm(), FftAlgorithm::mixed_radix);
    EXPECT_EQ(FftPlan<double>(7 * 11 * 13).workspace_size(), 0u);
    const FftPlan<double> p17(17);
    EXPECT_EQ(p17.algorithm(), FftAlgorithm::bluestein);
    EXPECT_EQ(p17.workspace_size(), 64u);  // bit_ceil(2*17 - 1)
    EXPECT_EQ(FftPlan<double>(1009).workspace_size(), 2048u);
}

// Every length 1..300 (radix-2, all smooth factorisations, and primes and
// other lengths through Bluestein) against the double-precision DFT. The
// tolerance is the algorithm's bound plus the DFT's (both a-priori).
TYPED_TEST(FftAnyLength, MatchesDirectDftForEveryLength) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= 300; ++n) {
        const auto x = test::random_signal<T>(n, n + 1000);
        const auto xd = test::to_double<T>(x);
        std::vector<Complex<double>> reference(n);
        dft<double>(xd, reference, Direction::forward);
        const FftPlan<T> plan(n);
        const double bound = algorithm_bound(plan) + test::dft_error_bound<double>(n);
        ASSERT_LE(test::relative_error<T>(run(plan, x, Direction::forward), reference), bound)
            << "n=" << n << " algorithm=" << static_cast<int>(plan.algorithm());
    }
}

// Larger sizes: float against double for the same algorithm family; both
// errors bounded, so their distance is at most the sum of the two bounds.
TYPED_TEST(FftAnyLength, LargeSizesFloatAgreesWithDouble) {
    for (std::size_t n : {1000u, 1009u, 3u * 5 * 7 * 11 * 13, 65537u, 100000u, 3u * 65536}) {
        const auto xf = test::random_signal<float>(n, n);
        const auto xd = test::to_double<float>(xf);
        const FftPlan<float> pf(n);
        const FftPlan<double> pd(n);
        const auto yd = run(pd, xd, Direction::forward);
        const double bound = algorithm_bound(pf) + algorithm_bound(pd);
        EXPECT_LE(test::relative_error<float>(run(pf, xf, Direction::forward), yd), bound / (1 - bound)) << "n=" << n;
    }
}

TYPED_TEST(FftAnyLength, RoundTripAndNormalizations) {
    using T = TypeParam;
    for (std::size_t n : {3u, 6u, 12u, 15u, 17u, 97u, 360u, 1001u, 1013u}) {
        const FftPlan<T> plan(n);
        const auto x = test::random_signal<T>(n, 3 * n);
        const auto xd = test::to_double<T>(x);
        const double b = algorithm_bound(plan);
        for (auto norm : {Normalization::backward, Normalization::ortho, Normalization::forward}) {
            std::vector<Complex<T>> y(n), back(n);
            plan.execute(x, y, Direction::forward, norm);
            plan.execute(y, back, Direction::inverse, norm);
            // Scaling by 1/N is inexact for N not a power of two: two more roundings.
            EXPECT_LE(test::relative_error<T>(back, xd), 2 * b + b * b + 4 * test::unit_roundoff<T>()) << "n=" << n;
        }
    }
}

// The digit-reversal permutation is applied in place by following its cycles;
// in-place and out-of-place execution must agree bit for bit, with or without
// a caller-supplied workspace.
TYPED_TEST(FftAnyLength, InPlaceAndWorkspaceVariantsAreBitIdentical) {
    using T = TypeParam;
    for (std::size_t n : {6u, 12u, 45u, 1000u, 17u, 1009u}) {
        const FftPlan<T> plan(n);
        const auto x = test::random_signal<T>(n, n);
        const auto expected = run(plan, x, Direction::forward);
        auto inplace = x;
        plan.execute_inplace(inplace, Direction::forward);
        EXPECT_EQ(std::memcmp(inplace.data(), expected.data(), n * sizeof(Complex<T>)), 0) << "n=" << n;
        std::vector<Complex<T>> ws(plan.workspace_size()), y(n);
        plan.execute(x, y, Direction::forward, Normalization::backward, ws);
        EXPECT_EQ(std::memcmp(y.data(), expected.data(), n * sizeof(Complex<T>)), 0) << "n=" << n;
        if (plan.workspace_size() > 0) {
            std::vector<Complex<T>> small(plan.workspace_size() - 1);
            EXPECT_THROW(plan.execute(x, y, Direction::forward, Normalization::backward, small), std::invalid_argument);
        }
    }
}

// Mixed radix: an impulse passes through every stage exactly (products with
// zeros and sums with zeros are exact), giving an exactly flat spectrum.
TYPED_TEST(FftAnyLength, MixedRadixImpulseIsExact) {
    using T = TypeParam;
    for (std::size_t n : {3u, 5u, 6u, 7u, 12u, 30u, 1001u}) {
        std::vector<Complex<T>> x(n);
        x[0] = {1, 0};
        for (const auto& v : run(FftPlan<T>(n), x, Direction::forward)) ASSERT_EQ(v, Complex<T>(1, 0)) << "n=" << n;
    }
}

TYPED_TEST(FftAnyLength, RealFftForAnyLength) {
    using T = TypeParam;
    for (std::size_t n : {1u, 2u, 3u, 5u, 6u, 10u, 17u, 34u, 99u, 1000u, 1009u, 2018u}) {
        const RealFftPlan<T> plan(n);
        std::vector<T> x(n);
        const auto c = test::random_signal<T>(n, n);
        for (std::size_t i = 0; i < n; ++i) x[i] = c[i].real();
        std::vector<Complex<double>> xc(n);
        for (std::size_t i = 0; i < n; ++i) xc[i] = static_cast<double>(x[i]);
        const auto full = fft<double>(xc);
        std::vector<Complex<double>> reference(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(n / 2 + 1));
        std::vector<Complex<T>> y(plan.spectrum_size());
        plan.forward(x, y);
        // Even n: packing bound around the half-size plan; odd n: the plain
        // complex transform of length n.
        const FftPlan<T> inner(n % 2 == 0 ? n / 2 : n);
        const double b = n % 2 == 0 ? 2 * algorithm_bound(inner) + 2 * (8 * test::unit_roundoff<T>() + test::twiddle_error_bound<T>())
                                    : algorithm_bound(inner);
        const double bd = algorithm_bound(FftPlan<double>(n));
        EXPECT_LE(test::relative_error<T>(y, reference), (b + bd) / (1 - bd)) << "n=" << n;
        std::vector<T> back(n);
        plan.inverse(y, back);
        std::vector<Complex<T>> back_c(back.begin(), back.end());
        EXPECT_LE(test::relative_error<T>(back_c, xc), 2 * b + b * b + 4 * test::unit_roundoff<T>()) << "n=" << n;
    }
}

}  // namespace
}  // namespace mddsp
