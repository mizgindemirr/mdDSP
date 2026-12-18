#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "mddsp/mathematics/windows.hpp"
#include "mddsp/transforms/stft.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

template <typename T>
class StftTest : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(StftTest, SampleTypes);

template <Real T>
std::vector<T> hann(std::size_t n, window::Symmetry s = window::Symmetry::periodic) {
    std::vector<T> w(n);
    window::hann<T>(w, s);
    return w;
}

template <Real T>
std::vector<T> noise(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> d(-1, 1);
    std::vector<T> x(n);
    for (auto& v : x) v = static_cast<T>(d(rng));
    return x;
}

TYPED_TEST(StftTest, FrameArithmetic) {
    using T = TypeParam;
    const auto w = hann<T>(16);
    const Stft<T> stft(w, 4);
    EXPECT_EQ(stft.bins(), 9u);
    EXPECT_EQ(stft.frame_count(15), 0u);
    EXPECT_EQ(stft.frame_count(16), 1u);
    EXPECT_EQ(stft.frame_count(19), 1u);
    EXPECT_EQ(stft.frame_count(20), 2u);
    EXPECT_EQ(stft.signal_length(0), 0u);
    EXPECT_EQ(stft.signal_length(1), 16u);
    EXPECT_EQ(stft.signal_length(5), 32u);
}

// Each row is the real FFT of the windowed frame; both paths execute the same
// operations, so the rows match bit for bit.
TYPED_TEST(StftTest, RowsAreRealFftsOfWindowedFrames) {
    using T = TypeParam;
    const std::size_t n = 64, hop = 24;
    const auto w = hann<T>(n);
    const auto x = noise<T>(300, 1);
    const Stft<T> stft(w, hop);
    const std::size_t frames = stft.frame_count(x.size());
    std::vector<Complex<T>> s(frames * stft.bins());
    stft.analyze(x, s);
    const RealFftPlan<T> plan(n);
    std::vector<T> frame(n);
    std::vector<Complex<T>> expected(stft.bins());
    for (std::size_t t = 0; t < frames; ++t) {
        for (std::size_t i = 0; i < n; ++i) frame[i] = w[i] * x[t * hop + i];
        plan.forward(frame, expected);
        ASSERT_EQ(std::memcmp(expected.data(), s.data() + t * stft.bins(), expected.size() * sizeof(Complex<T>)), 0)
            << "frame " << t;
    }
}

// Least-squares inverse of an unmodified STFT. With D(n) = sum_t w[n-tH]^2,
// the per-frame inverse errors e_t (||e_t|| <= (2b + b^2) ||w x_t||, b the
// real-FFT bound) enter the output as sum_t w e_t / D, whose norm over the
// fully overlapped interior is at most (2b + b^2) sqrt(D_max / D_min) ||x||
// (Cauchy-Schwarz). Windowing, the overlap sums of K = ceil(N/H) terms and
// the division add at most 2u + 2 gamma_{K+3}.
TYPED_TEST(StftTest, SynthesisInvertsAnalysis) {
    using T = TypeParam;
    struct Case { std::size_t n, hop; bool random_window; };
    for (const Case c : {Case{256, 128, false}, Case{256, 64, false}, Case{512, 100, false}, Case{128, 128, true},
                         Case{64, 7, true}}) {
        std::vector<T> w = c.random_window ? noise<T>(c.n, 9) : hann<T>(c.n);
        if (c.random_window) for (auto& v : w) v = static_cast<T>(0.1 + std::abs(v));  // positive: NOLA holds
        ASSERT_TRUE(satisfies_nola<T>(w, c.hop));
        const Stft<T> stft(w, c.hop);
        const auto x = noise<T>(20 * c.n + 3, c.n + c.hop);
        const std::size_t frames = stft.frame_count(x.size());
        std::vector<Complex<T>> s(frames * stft.bins());
        stft.analyze(x, s);
        std::vector<T> y(stft.signal_length(frames));
        stft.synthesize(s, y);

        std::vector<double> d(c.hop, 0.0);
        for (std::size_t i = 0; i < c.n; ++i) d[i % c.hop] += static_cast<double>(w[i]) * w[i];
        const double dmin = *std::min_element(d.begin(), d.end());
        const double dmax = *std::max_element(d.begin(), d.end());
        const double b = test::real_fft_error_bound<T>(c.n);
        const double u = test::unit_roundoff<T>();
        const double k = std::ceil(static_cast<double>(c.n) / static_cast<double>(c.hop));
        const double bound = (2 * b + b * b) * std::sqrt(dmax / dmin) + 2 * u + 2 * test::gamma(k + 3, u);

        double err = 0, ref = 0;
        for (std::size_t i = c.n; i + c.n < y.size(); ++i) {
            err += std::pow(static_cast<double>(y[i]) - x[i], 2);
            ref += static_cast<double>(x[i]) * x[i];
        }
        EXPECT_LE(std::sqrt(err / ref), bound) << "n=" << c.n << " hop=" << c.hop;
        for (T v : y) ASSERT_TRUE(std::isfinite(v));
    }
}

// The periodic Hann window is zero at n = 0, so the very first sample is
// covered only by a zero weight and cannot be recovered: it is set to 0.
TYPED_TEST(StftTest, UnrecoverableSamplesAreZero) {
    using T = TypeParam;
    const auto w = hann<T>(32);
    const Stft<T> stft(w, 16);
    const auto x = noise<T>(128, 4);
    std::vector<Complex<T>> s(stft.frame_count(128) * stft.bins());
    stft.analyze(x, s);
    std::vector<T> y(stft.signal_length(stft.frame_count(128)));
    stft.synthesize(s, y);
    EXPECT_EQ(y[0], T{0});
    EXPECT_NE(y[1], T{0});
}

TYPED_TEST(StftTest, ColaAndNolaConditions) {
    using T = TypeParam;
    const double tol = 1e-5;  // well above float rounding of the sums, far below the symmetric-Hann deviation 1/(N-1)
    const auto periodic = hann<T>(64);
    const auto symmetric = hann<T>(64, window::Symmetry::symmetric);
    EXPECT_TRUE(satisfies_cola<T>(periodic, 32, tol));
    EXPECT_TRUE(satisfies_cola<T>(periodic, 16, tol));
    EXPECT_FALSE(satisfies_cola<T>(periodic, 24, tol));
    EXPECT_FALSE(satisfies_cola<T>(symmetric, 32, tol));
    const std::vector<T> rect(16, T{1});
    EXPECT_TRUE(satisfies_cola<T>(rect, 16, tol));
    EXPECT_TRUE(satisfies_cola<T>(rect, 4, tol));
    EXPECT_FALSE(satisfies_cola<T>(rect, 5, tol));

    EXPECT_TRUE(satisfies_nola<T>(periodic, 32));
    EXPECT_TRUE(satisfies_nola<T>(periodic, 63));  // w[0] = 0, but w[63] > 0 has the same residue
    const std::vector<T> gappy{1, 0, 0, 0};
    EXPECT_FALSE(satisfies_nola<T>(gappy, 2));
    EXPECT_TRUE(satisfies_nola<T>(gappy, 1));
    EXPECT_FALSE(satisfies_nola<T>(periodic, 65));
}

TYPED_TEST(StftTest, RejectsInvalidArguments) {
    using T = TypeParam;
    const auto w = hann<T>(16);
    const std::vector<T> empty;
    EXPECT_THROW(Stft<T>(empty, 1), std::invalid_argument);
    EXPECT_THROW(Stft<T>(w, 0), std::invalid_argument);
    EXPECT_THROW(Stft<T>(w, 17), std::invalid_argument);
    const Stft<T> stft(w, 8);
    const auto x = noise<T>(40, 1);
    std::vector<Complex<T>> s(3 * 9 + 1);
    EXPECT_THROW(stft.analyze(x, s), std::invalid_argument);
    std::vector<T> y(10);
    EXPECT_THROW(stft.synthesize(std::span<const Complex<T>>(s.data(), 27), y), std::invalid_argument);
    EXPECT_THROW(stft.synthesize(std::span<const Complex<T>>(s.data(), 26), y), std::invalid_argument);
}

}  // namespace
}  // namespace mddsp
