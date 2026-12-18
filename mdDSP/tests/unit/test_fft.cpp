#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && defined(_DEBUG)
#include <crtdbg.h>
#endif

#include "mddsp/transforms/dft.hpp"
#include "mddsp/transforms/fft.hpp"
#include "test_support.hpp"
#include "transforms/transform_common.hpp"

namespace mddsp {
namespace {

template <typename T>
class Fft : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(Fft, SampleTypes);

constexpr FftTraversal traversals[] = {FftTraversal::iterative, FftTraversal::recursive};

template <Real T>
std::vector<Complex<T>> run(const FftPlan<T>& plan, const std::vector<Complex<T>>& x, Direction dir,
                            Normalization norm = Normalization::backward) {
    std::vector<Complex<T>> y(x.size());
    plan.execute(x, y, dir, norm);
    return y;
}

template <Real T>
bool bitwise_equal(const std::vector<Complex<T>>& a, const std::vector<Complex<T>>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(Complex<T>)) == 0;
}

TYPED_TEST(Fft, RejectsInvalidSizes) {
    using T = TypeParam;
    EXPECT_THROW(FftPlan<T>{0}, std::invalid_argument);
    EXPECT_THROW(FftPlan<T>{FftPlan<T>::max_size * 2}, std::invalid_argument);
}

TYPED_TEST(Fft, SizeOneIsIdentity) {
    using T = TypeParam;
    for (auto traversal : traversals) {
        const FftPlan<T> plan(1, traversal);
        const std::vector<Complex<T>> x{{T(0.25), T(-3)}};
        EXPECT_EQ(run(plan, x, Direction::forward), x);
        EXPECT_EQ(run(plan, x, Direction::inverse), x);
    }
}

// Impulse at n = 0: every butterfly adds the value to a zero or multiplies a
// zero, so the flat spectrum is produced exactly.
TYPED_TEST(Fft, ImpulseGivesFlatSpectrumExactly) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= (1u << 12); n *= 2) {
        std::vector<Complex<T>> x(n);
        x[0] = {1, 0};
        for (auto traversal : traversals) {
            const auto y = run(FftPlan<T>(n, traversal), x, Direction::forward);
            for (std::size_t k = 0; k < n; ++k) {
                ASSERT_EQ(y[k], Complex<T>(1, 0)) << "n=" << n << " k=" << k;
            }
        }
    }
}

// A delayed impulse delta[n - m] has spectrum exp(-2*pi*i*k*m/N): an exact
// statement of the shift theorem. Checked against the bound of Theorem 24.2.
TYPED_TEST(Fft, DelayedImpulseGivesLinearPhase) {
    using T = TypeParam;
    for (std::size_t n = 2; n <= (1u << 12); n *= 4) {
        for (std::size_t m : {std::size_t{1}, n / 2 - 1, n - 1}) {
            std::vector<Complex<T>> x(n);
            x[m] = {1, 0};
            std::vector<Complex<double>> expected(n);
            for (std::size_t k = 0; k < n; ++k) expected[k] = detail::unit_root(k * m, n);
            const auto y = run(FftPlan<T>(n), x, Direction::forward);
            const double bound = test::fft_error_bound<T>(n) + test::twiddle_error_bound<double>();
            EXPECT_LE(test::relative_error<T>(y, expected), bound) << "n=" << n << " m=" << m;
        }
    }
}

// x[n] = exp(+2*pi*i*j*n/N) concentrates all energy in bin j (frequency
// localisation). The input is rounded to T, a relative perturbation of at most
// mu that passes through the (scaled-unitary) transform unchanged in relative
// norm, so the tolerance is the FFT bound plus mu(1 + bound).
TYPED_TEST(Fft, ComplexExponentialLocalizesToOneBin) {
    using T = TypeParam;
    for (std::size_t n = 4; n <= (1u << 14); n *= 8) {
        for (std::size_t j : {std::size_t{0}, std::size_t{1}, n / 4 + 1, n - 1}) {
            std::vector<Complex<T>> x(n);
            for (std::size_t i = 0; i < n; ++i) {
                const auto w = std::conj(detail::unit_root(j * i, n));
                x[i] = {static_cast<T>(w.real()), static_cast<T>(w.imag())};
            }
            std::vector<Complex<double>> expected(n);
            expected[j] = static_cast<double>(n);
            const double b = test::fft_error_bound<T>(n);
            const double mu = test::twiddle_error_bound<T>();
            const auto y = run(FftPlan<T>(n), x, Direction::forward);
            EXPECT_LE(test::relative_error<T>(y, expected), b + mu * (1 + b)) << "n=" << n << " j=" << j;
        }
    }
}

// Float FFT against the double FFT of the same input. Both have errors bounded
// by Theorem 24.2, so their distance is at most (B_float + B_double)*||y||;
// dividing by the computed ||y_double|| >= (1 - B_double)*||y|| gives the bound.
TEST(FftAccuracy, FloatAgreesWithDoubleWithinErrorBounds) {
    for (std::size_t n = 1; n <= (1u << 16); n *= 2) {
        const auto xf = test::random_signal<float>(n, n);
        const auto xd = test::to_double<float>(xf);
        const auto yd = run(FftPlan<double>(n), xd, Direction::forward);
        const double bf = test::fft_error_bound<float>(n);
        const double bd = test::fft_error_bound<double>(n);
        for (auto traversal : traversals) {
            const auto yf = run(FftPlan<float>(n, traversal), xf, Direction::forward);
            EXPECT_LE(test::relative_error<float>(yf, yd), (bf + bd) / (1 - bd)) << "n=" << n;
        }
    }
}

// FFT against the direct-summation DFT, for both precisions. The tolerance is
// the sum of the two a-priori bounds; the DFT bound is much the looser one.
TYPED_TEST(Fft, AgreesWithDirectDft) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= 1024; n *= 2) {
        const auto x = test::random_signal<T>(n, 3 * n + 1);
        std::vector<Complex<T>> reference(n);
        dft<T>(x, reference, Direction::forward);
        const auto y = run(FftPlan<T>(n), x, Direction::forward);
        const double bound = test::fft_error_bound<T>(n) + test::dft_error_bound<T>(n);
        EXPECT_LE(test::relative_error<T>(y, test::to_double<T>(reference)), bound / (1 - bound)) << "n=" << n;
    }
}

// ifft(fft(x)) = x. Scaling by the power of two 1/N is exact, so (as for the
// DFT) the error is at most (2B + B^2)*||x||; `ortho` adds two roundings per
// direction for the inexact constant 1/sqrt(N).
TYPED_TEST(Fft, RoundTripRecoversInput) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= (1u << 16); n *= 2) {
        const auto x = test::random_signal<T>(n, 11 * n);
        const auto xd = test::to_double<T>(x);
        const double b = test::fft_error_bound<T>(n);
        for (auto traversal : traversals) {
            const FftPlan<T> plan(n, traversal);
            for (auto norm : {Normalization::backward, Normalization::ortho, Normalization::forward}) {
                const auto back = run(plan, run(plan, x, Direction::forward, norm), Direction::inverse, norm);
                const double extra = norm == Normalization::ortho ? 4 * test::unit_roundoff<T>() : 0.0;
                EXPECT_LE(test::relative_error<T>(back, xd), 2 * b + b * b + extra)
                    << "n=" << n << " norm=" << static_cast<int>(norm);
            }
        }
    }
}

// Parseval: with the unitary normalisation ||X|| = ||x||. Relative deviation of
// the squared norms is at most (1 + B')^2 - 1 with B' = B + 2u (ortho scaling),
// plus 4u_double for the compensated norm computation.
TYPED_TEST(Fft, ParsevalIdentityHolds) {
    using T = TypeParam;
    for (std::size_t n = 2; n <= (1u << 16); n *= 4) {
        const auto x = test::random_signal<T>(n, 17 * n);
        const auto y = run(FftPlan<T>(n), x, Direction::forward, Normalization::ortho);
        const double ex = test::squared_norm<T>(x);
        const double ey = test::squared_norm<T>(y);
        const double b = test::fft_error_bound<T>(n) + 2 * test::unit_roundoff<T>();
        EXPECT_LE(std::abs(ey - ex) / ex, (1 + b) * (1 + b) - 1 + 4 * test::unit_roundoff<double>()) << "n=" << n;
    }
}

// The iterative and recursive traversals evaluate identical operations on
// identical operands (ADR-0006), so their outputs must match bit for bit.
TYPED_TEST(Fft, TraversalsAreBitIdentical) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= (1u << 18); n *= 2) {
        const auto x = test::random_signal<T>(n, n + 99);
        const FftPlan<T> iterative(n, FftTraversal::iterative);
        const FftPlan<T> recursive(n, FftTraversal::recursive);
        for (auto dir : {Direction::forward, Direction::inverse}) {
            ASSERT_TRUE(bitwise_equal(run(iterative, x, dir), run(recursive, x, dir))) << "n=" << n;
        }
    }
}

// Out-of-place execution gathers with the cache-blocked bit reversal from
// N = 1024 on; in-place execution swaps pairs. Both must agree bit for bit.
TYPED_TEST(Fft, InPlaceMatchesOutOfPlaceBitwise) {
    using T = TypeParam;
    for (std::size_t n : {1u, 2u, 8u, 512u, 1024u, 4096u, 1u << 16, 1u << 20}) {
        const auto x = test::random_signal<T>(n, n);
        for (auto traversal : traversals) {
            const FftPlan<T> plan(n, traversal);
            auto inplace = x;
            plan.execute_inplace(inplace, Direction::forward);
            EXPECT_TRUE(bitwise_equal(inplace, run(plan, x, Direction::forward)));
            auto aliased = x;
            plan.execute(aliased, aliased, Direction::forward);
            EXPECT_TRUE(bitwise_equal(aliased, inplace));
        }
    }
}

// The `forward` and `ortho` normalisations multiply the unscaled result by a
// constant once; for `forward` the constant 1/N is a power of two, so the
// relation is exact.
TYPED_TEST(Fft, NormalizationsDifferOnlyByFinalScale) {
    using T = TypeParam;
    const std::size_t n = 512;
    const auto x = test::random_signal<T>(n, 1);
    const FftPlan<T> plan(n);
    const auto plain = run(plan, x, Direction::forward, Normalization::backward);
    const auto fwd = run(plan, x, Direction::forward, Normalization::forward);
    const auto ortho = run(plan, x, Direction::forward, Normalization::ortho);
    const T s = static_cast<T>(1.0 / std::sqrt(512.0));
    for (std::size_t k = 0; k < n; ++k) {
        ASSERT_EQ(fwd[k], plain[k] / static_cast<T>(n));
        ASSERT_EQ(ortho[k], Complex<T>(plain[k].real() * s, plain[k].imag() * s));
    }
}

TYPED_TEST(Fft, RejectsMismatchedOrOverlappingSpans) {
    using T = TypeParam;
    const FftPlan<T> plan(8);
    std::vector<Complex<T>> a(8), b(16), c(4);
    EXPECT_THROW(plan.execute(a, b, Direction::forward), std::invalid_argument);
    EXPECT_THROW(plan.execute(c, a, Direction::forward), std::invalid_argument);
    EXPECT_THROW(plan.execute_inplace(c, Direction::forward), std::invalid_argument);
    EXPECT_THROW(plan.execute(std::span<const Complex<T>>(b.data(), 8), std::span<Complex<T>>(b.data() + 3, 8),
                              Direction::forward),
                 std::invalid_argument);
}

// Every output depends on every input, so one NaN reaches every bin; an
// infinite sample makes every bin non-finite (Inf, or NaN from Inf*0).
TYPED_TEST(Fft, NonFiniteInputReachesEveryBin) {
    using T = TypeParam;
    const std::size_t n = 256;
    for (auto traversal : traversals) {
        const FftPlan<T> plan(n, traversal);
        for (std::size_t pos : {std::size_t{0}, std::size_t{37}, n - 1}) {
            auto x = test::random_signal<T>(n, pos);
            x[pos] = {std::numeric_limits<T>::quiet_NaN(), 0};
            for (const auto& z : run(plan, x, Direction::forward)) {
                ASSERT_TRUE(std::isnan(z.real()) || std::isnan(z.imag()));
            }
            x[pos] = {std::numeric_limits<T>::infinity(), 0};
            for (const auto& z : run(plan, x, Direction::forward)) {
                ASSERT_FALSE(std::isfinite(z.real()) && std::isfinite(z.imag()));
            }
        }
    }
}

TYPED_TEST(Fft, RepeatedAndCopiedPlansAreDeterministic) {
    using T = TypeParam;
    const std::size_t n = 8192;
    const auto x = test::random_signal<T>(n, 2024);
    const FftPlan<T> plan(n);
    const auto first = run(plan, x, Direction::forward);
    const FftPlan<T> copy = plan;
    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(bitwise_equal(run(plan, x, Direction::forward), first));
        ASSERT_TRUE(bitwise_equal(run(copy, x, Direction::forward), first));
    }
}

// Many threads execute one shared const plan; each result must equal the
// single-threaded result bit for bit.
TYPED_TEST(Fft, ConcurrentExecutionIsSafe) {
    using T = TypeParam;
    const std::size_t n = 4096;
    const unsigned threads = 8;
    const FftPlan<T> plan(n, FftTraversal::recursive);
    std::vector<std::vector<Complex<T>>> inputs, expected;
    for (unsigned t = 0; t < threads; ++t) {
        inputs.push_back(test::random_signal<T>(n, 500 + t));
        expected.push_back(run(plan, inputs.back(), Direction::forward));
    }
    std::vector<int> mismatches(threads, 0);
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            std::vector<Complex<T>> out(n);
            for (int iter = 0; iter < 200; ++iter) {
                plan.execute(inputs[t], out, Direction::forward);
                if (!bitwise_equal(out, expected[t])) ++mismatches[t];
            }
        });
    }
    for (auto& th : pool) th.join();
    for (unsigned t = 0; t < threads; ++t) EXPECT_EQ(mismatches[t], 0) << "thread " << t;
}

TYPED_TEST(Fft, ConvenienceFunctionsMatchPlan) {
    using T = TypeParam;
    const auto x = test::random_signal<T>(64, 9);
    const FftPlan<T> plan(64);
    const auto y = fft<T>(x);
    const auto expected = run(plan, x, Direction::forward);
    EXPECT_TRUE(std::equal(y.begin(), y.end(), expected.begin()));
    const auto back = ifft<T>(y);
    const auto expected_back = run(plan, std::vector<Complex<T>>(y.begin(), y.end()), Direction::inverse);
    EXPECT_TRUE(std::equal(back.begin(), back.end(), expected_back.begin()));
}

#if defined(_MSC_VER) && defined(_DEBUG)
// Debug CRT heap accounting: building, copying, executing and destroying plans
// must leave no live allocations behind.
TEST(FftMemory, PlansReleaseAllMemory) {
    _CrtMemState before, after, diff;
    _CrtMemCheckpoint(&before);
    {
        for (std::size_t n = 1; n <= (1u << 14); n *= 2) {
            FftPlan<double> plan(n, FftTraversal::recursive);
            FftPlan<double> copy = plan;
            std::vector<Complex<double>> x(n), y(n);
            copy.execute(x, y, Direction::forward);
            auto z = fft<double>(x);
        }
        // Mixed-radix and Bluestein plans (the latter shares an inner plan).
        for (std::size_t n : {12u, 1000u, 17u, 1009u}) {
            FftPlan<double> plan(n);
            FftPlan<double> copy = plan;
            std::vector<Complex<double>> x(n), y(n);
            copy.execute(x, y, Direction::forward);
            plan.execute_inplace(y, Direction::inverse);
        }
        EXPECT_THROW(FftPlan<float>{0}, std::invalid_argument);
    }
    _CrtMemCheckpoint(&after);
    EXPECT_FALSE(_CrtMemDifference(&diff, &before, &after)) << "heap blocks leaked";
}
#endif

}  // namespace
}  // namespace mddsp
