#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "mddsp/mathematics/windows.hpp"
#include "mddsp/spectral/psd.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

using spectral::Detrend;
using spectral::Scaling;

template <typename T>
class Spectral : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(Spectral, SampleTypes);

template <Real T>
std::vector<T> noise(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> d(0, 1);
    std::vector<T> x(n);
    for (auto& v : x) v = static_cast<T>(d(rng));
    return x;
}

template <Real T>
std::vector<T> hann(std::size_t n) {
    std::vector<T> w(n);
    window::hann<T>(w, window::Symmetry::periodic);
    return w;
}

// Parseval for the one-sided periodogram with a rectangular window:
// sum_k P[k] * fs/N = (1/N) sum x^2. The real FFT perturbs ||X||^2 by at most
// (2b + b^2) relative (b: real-FFT bound); squaring, scaling and the sums
// (evaluated in double here) add a few u.
TYPED_TEST(Spectral, PeriodogramSatisfiesParseval) {
    using T = TypeParam;
    for (std::size_t n : {2u, 64u, 4096u}) {
        const auto x = noise<T>(n, n);
        const std::vector<T> rect(n, T{1});
        const double fs = 1000;
        std::vector<T> p(n / 2 + 1);
        spectral::periodogram<T>(x, rect, fs, Detrend::none, Scaling::density, p);
        double area = 0, power = 0;
        for (T v : p) area += static_cast<double>(v) * fs / static_cast<double>(n);
        for (T v : x) power += static_cast<double>(v) * v / static_cast<double>(n);
        const double b = test::real_fft_error_bound<T>(n);
        EXPECT_NEAR(area, power, (2 * b + b * b + 6 * test::unit_roundoff<T>()) * power) << "n=" << n;
    }
}

// A sinusoid of amplitude A centred on bin k0 reads A^2/2 at k0 with
// `spectrum` scaling; the periodic Hann window's DFT is non-zero only at
// bins 0 and +-1 (values N/2 and -N/4), so the neighbours read A^2/8 and all
// other bins zero.
TYPED_TEST(Spectral, CentredSinusoidReadsItsPower) {
    using T = TypeParam;
    const std::size_t n = 1024, k0 = 100;
    const double amplitude = 3.0;
    std::vector<T> x(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = static_cast<T>(amplitude * std::sin(2 * std::numbers::pi * static_cast<double>(k0 * i) / n));
    }
    std::vector<T> p(n / 2 + 1);
    spectral::periodogram<T>(x, hann<T>(n), 1.0, Detrend::none, Scaling::spectrum, p);
    const double peak = amplitude * amplitude / 2;
    // Relative error of the dominant bins: real-FFT bound plus the rounding of
    // the input samples and window values (a few u, squared magnitude: x2).
    const double tol = 2 * (test::real_fft_error_bound<T>(n) + 4 * test::unit_roundoff<T>()) * peak;
    EXPECT_NEAR(p[k0], peak, tol);
    EXPECT_NEAR(p[k0 - 1], peak / 4, tol);
    EXPECT_NEAR(p[k0 + 1], peak / 4, tol);
    for (std::size_t k = 0; k < p.size(); ++k) {
        if (k + 1 < k0 || k > k0 + 1) {
            ASSERT_LE(p[k], tol) << "k=" << k;
        }
    }
}

// The auto-spectrum path is the cross-spectrum of x with itself, so the two
// agree bit for bit and the imaginary parts are exactly zero.
TYPED_TEST(Spectral, WelchIsCrossSpectrumOfSignalWithItself) {
    using T = TypeParam;
    const auto x = noise<T>(10000, 3);
    const auto w = hann<T>(256);
    std::vector<T> pxx(129);
    std::vector<Complex<T>> pxy(129);
    spectral::welch<T>(x, w, 128, 8000, Detrend::constant, Scaling::density, pxx);
    spectral::cross_spectral_density<T>(x, x, w, 128, 8000, Detrend::constant, Scaling::density, pxy);
    for (std::size_t k = 0; k < 129; ++k) {
        ASSERT_EQ(pxy[k].real(), pxx[k]);
        ASSERT_EQ(pxy[k].imag(), T{0});
    }
}

// Welch averages segment periodograms: segments start every N - overlap
// samples, 1 + (L - N)/(N - overlap) of them.
TYPED_TEST(Spectral, WelchAveragesSegmentPeriodograms) {
    using T = TypeParam;
    const std::size_t n = 64, overlap = 16, step = n - overlap;
    const auto x = noise<T>(1000, 5);
    const auto w = hann<T>(n);
    std::vector<T> pw(n / 2 + 1);
    spectral::welch<T>(x, w, overlap, 1.0, Detrend::constant, Scaling::density, pw);
    const std::size_t segments = 1 + (1000 - n) / step;
    std::vector<double> mean(n / 2 + 1, 0.0);
    std::vector<T> ps(n / 2 + 1);
    for (std::size_t s = 0; s < segments; ++s) {
        spectral::periodogram<T>(std::span<const T>(x.data() + s * step, n), w, 1.0, Detrend::constant,
                                 Scaling::density, ps);
        for (std::size_t k = 0; k < ps.size(); ++k) mean[k] += static_cast<double>(ps[k]) / static_cast<double>(segments);
    }
    // Same products, different order of scaling and accumulation: relative
    // difference within gamma_{segments + 4}.
    const double tol = test::gamma(static_cast<double>(segments) + 4, test::unit_roundoff<T>());
    for (std::size_t k = 0; k < pw.size(); ++k) EXPECT_NEAR(pw[k], mean[k], tol * mean[k]) << "k=" << k;
}

TYPED_TEST(Spectral, CoherenceOfScaledCopyIsOne) {
    using T = TypeParam;
    const auto x = noise<T>(4096, 7);
    std::vector<T> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = T(3) * x[i];
    std::vector<T> c(129);
    spectral::coherence<T>(x, y, hann<T>(256), 128, 1.0, Detrend::constant, c);
    // y is x times 3 (exact): |Pxy|^2 = 9 Pxx^2 and Pyy = 9 Pxx up to the
    // rounding of a handful of operations per bin.
    for (T v : c) EXPECT_NEAR(v, T(1), 16 * test::unit_roundoff<T>());
}

TYPED_TEST(Spectral, RejectsInvalidArguments) {
    using T = TypeParam;
    const auto x = noise<T>(100, 1);
    const auto w = hann<T>(64);
    std::vector<T> p(33);
    EXPECT_NO_THROW(spectral::welch<T>(x, hann<T>(48), 0, 1.0, Detrend::none, Scaling::density,
                                       std::span<T>(p.data(), 25)));  // any segment length
    EXPECT_THROW(spectral::welch<T>(x, std::vector<T>{}, 0, 1.0, Detrend::none, Scaling::density, p),
                 std::invalid_argument);
    EXPECT_THROW(spectral::welch<T>(x, w, 64, 1.0, Detrend::none, Scaling::density, p), std::invalid_argument);
    EXPECT_THROW(spectral::welch<T>(std::span<const T>(x.data(), 50), w, 0, 1.0, Detrend::none, Scaling::density, p),
                 std::invalid_argument);
    EXPECT_THROW(spectral::welch<T>(x, w, 0, 0.0, Detrend::none, Scaling::density, p), std::invalid_argument);
    std::vector<T> short_p(10);
    EXPECT_THROW(spectral::welch<T>(x, w, 0, 1.0, Detrend::none, Scaling::density, short_p), std::invalid_argument);
}

}  // namespace
}  // namespace mddsp
