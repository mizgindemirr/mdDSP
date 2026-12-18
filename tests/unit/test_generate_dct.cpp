#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "mddsp/mathematics/generate.hpp"
#include "mddsp/mathematics/windows.hpp"
#include "mddsp/spectral/psd.hpp"
#include "mddsp/transforms/dct.hpp"
#include "transforms/transform_common.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

template <typename T>
class Phase3 : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(Phase3, SampleTypes);

constexpr double pi = std::numbers::pi;

// ---------------------------------------------------------------- generators

// f/fs = 1/8: the phase n/8 is exact in binary at any n, so the samples are
// sin of exactly the angles k*pi/4 even at n = 10^7. Evaluating
// sin(2 pi f n / fs) directly would carry an angle error near 2 pi n u = 7e-9.
TEST(Generate, SinePhaseDoesNotDrift) {
    const std::size_t n0 = 10'000'000;
    std::vector<double> x(n0 + 8);
    generate::sine<double>(x, 1000.0, 8000.0);
    constexpr double u = test::unit_roundoff<double>();
    for (std::size_t n = n0; n < n0 + 8; ++n) {
        EXPECT_NEAR(x[n], std::sin(pi / 4 * static_cast<double>(n % 8)), 4 * u) << "n=" << n;
    }
}

TEST(Generate, PeriodicWaveformsMatchTheirDefinitions) {
    std::vector<double> sq(16), saw(16), tri(16), imp(5);
    generate::square<double>(sq, 1.0, 16.0, 0.25);
    generate::sawtooth<double>(saw, 1.0, 16.0);
    generate::triangle<double>(tri, 1.0, 16.0);
    for (std::size_t n = 0; n < 16; ++n) {
        EXPECT_EQ(sq[n], n < 4 ? 1.0 : -1.0);
        EXPECT_DOUBLE_EQ(saw[n], -1.0 + 2.0 * static_cast<double>(n) / 16.0);
        const double p = static_cast<double>(n) / 16.0;
        EXPECT_DOUBLE_EQ(tri[n], p < 0.5 ? -1.0 + 4.0 * p : 1.0 - 4.0 * (p - 0.5));
    }
    generate::impulse<double>(imp, 3);
    EXPECT_EQ(imp, (std::vector<double>{0, 0, 0, 1, 0}));
    EXPECT_THROW(generate::impulse<double>(imp, 5), std::invalid_argument);
    EXPECT_THROW(generate::square<double>(sq, 1.0, 16.0, 1.5), std::invalid_argument);
}

// A linear chirp with f0 = f1 is a cosine at that frequency. Both evaluate the
// phase in cycles with a relative rounding error of about 3u (at most 50
// cycles here), so the two differ by at most 2 * 2 pi * 50 * 3u.
TEST(Generate, DegenerateChirpIsACosine) {
    std::vector<double> c(1000), s(1000);
    generate::chirp<double>(c, 50.0, 50.0, 1.0, 1000.0);
    generate::sine<double>(s, 50.0, 1000.0, 1.0, pi / 2);
    const double tol = 2 * 2 * pi * 50 * 3 * test::unit_roundoff<double>();
    for (std::size_t n = 0; n < c.size(); ++n) EXPECT_NEAR(c[n], s[n], tol) << n;
}

// Fixed seed, so the statistics are deterministic. Tolerances are five
// standard errors of the estimators for Gaussian samples: SE(mean) = s/sqrt(N),
// SE(variance) = s^2 sqrt(2/N).
TEST(Generate, WhiteNoiseIsDeterministicWithCorrectMoments) {
    const std::size_t n = 1'000'000;
    std::vector<double> a(n), b(n), c(n);
    generate::white_noise<double>(a, 42, 2.0);
    generate::white_noise<double>(b, 42, 2.0);
    generate::white_noise<double>(c, 43, 2.0);
    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
    double mean = 0, var = 0;
    for (double v : a) mean += v;
    mean /= static_cast<double>(n);
    for (double v : a) var += (v - mean) * (v - mean);
    var /= static_cast<double>(n - 1);
    EXPECT_NEAR(mean, 0.0, 5 * 2.0 / std::sqrt(static_cast<double>(n)));
    EXPECT_NEAR(var, 4.0, 5 * 4.0 * std::sqrt(2.0 / static_cast<double>(n)));
}

// Pink noise: exact sample standard deviation, and a PSD slope of -1 on a
// log-log scale. With 2^20 samples and 4096-point Welch segments (511
// averages, per-bin relative deviation about 4.4 %), the least-squares slope
// over 2000 bins has a standard error near 0.003; the tolerance is 0.03.
TEST(Generate, PinkNoiseHasOneOverFSpectrum) {
    const std::size_t n = 1u << 20;
    std::vector<double> x(n);
    generate::pink_noise<double>(x, 7, 0.5);
    double mean = 0, power = 0;
    for (double v : x) mean += v;
    mean /= static_cast<double>(n);
    for (double v : x) power += (v - mean) * (v - mean);
    EXPECT_NEAR(std::sqrt(power / static_cast<double>(n)), 0.5, 1e-12);
    std::vector<double> w(4096), p(2049);
    window::hann<double>(w, window::Symmetry::periodic);
    spectral::welch<double>(x, w, 2048, 1.0, spectral::Detrend::constant, spectral::Scaling::density, p);
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int count = 0;
    for (std::size_t k = 8; k < 2008; ++k) {
        const double lx = std::log(static_cast<double>(k)), ly = std::log(p[k]);
        sx += lx; sy += ly; sxx += lx * lx; sxy += lx * ly;
        ++count;
    }
    const double slope = (count * sxy - sx * sy) / (count * sxx - sx * sx);
    EXPECT_NEAR(slope, -1.0, 0.03);
}

// ---------------------------------------------------------------- DCT

template <Real T>
std::vector<double> dct_direct(const std::vector<T>& x) {
    const std::size_t n = x.size();
    std::vector<double> y(n);
    for (std::size_t k = 0; k < n; ++k) {
        double s = 0;
        // cos(pi k(2i+1)/(2N)) with the argument reduced exactly (mod 4N).
        for (std::size_t i = 0; i < n; ++i) s += x[i] * detail::unit_root((k * (2 * i + 1)) % (4 * n), 4 * n).real();
        y[k] = 2 * s;
    }
    return y;
}

// Against the defining sum, evaluated in double with exactly reduced cosine
// arguments (error about n*u_double, negligible for float, small for double).
// Bound: X = 2 Re(w o V) gives ||dX|| <= 2||dV|| + rounding, and
// ||X|| ~ sqrt(2)||V||, so the relative error is at most sqrt(2) b_r plus
// 2(mu + 3u) for the twiddle product and scaling, with b_r the real-FFT bound
// at length N; the double reference adds dft_error_bound<double>(N).
TYPED_TEST(Phase3, DctMatchesDefinitionAndInverts) {
    using T = TypeParam;
    for (std::size_t n : {1u, 2u, 3u, 5u, 8u, 12u, 17u, 64u, 100u, 1000u}) {
        std::vector<T> x(n);
        const auto c = test::random_signal<T>(n, n);
        for (std::size_t i = 0; i < n; ++i) x[i] = c[i].real();
        const DctPlan<T> plan(n);
        std::vector<T> y(n), back(n);
        plan.forward(x, y);
        const auto ref = dct_direct(x);
        double err = 0, nrm = 0;
        for (std::size_t k = 0; k < n; ++k) {
            err += std::pow(static_cast<double>(y[k]) - ref[k], 2);
            nrm += ref[k] * ref[k];
        }
        const FftPlan<T> inner(n % 2 == 0 && n > 1 ? n / 2 : n);
        const double u = test::unit_roundoff<T>();
        const double br = n % 2 == 0 && n > 1
                              ? 2 * test::fft_bound_for<T>(inner) + 2 * (8 * u + test::twiddle_error_bound<T>())
                              : test::fft_bound_for<T>(inner);
        const double b = std::sqrt(2.0) * br + 2 * (test::twiddle_error_bound<T>() + 3 * u) +
                         test::dft_error_bound<double>(n);
        EXPECT_LE(std::sqrt(err / nrm), b) << "n=" << n;
        for (auto norm : {Normalization::backward, Normalization::ortho}) {
            plan.forward(x, y, norm);
            plan.inverse(y, back, norm);
            double e2 = 0, x2 = 0;
            for (std::size_t i = 0; i < n; ++i) {
                e2 += std::pow(static_cast<double>(back[i]) - x[i], 2);
                x2 += static_cast<double>(x[i]) * x[i];
            }
            EXPECT_LE(std::sqrt(e2 / x2), 2 * b + 4 * test::unit_roundoff<T>()) << "n=" << n;
            if (norm == Normalization::ortho) {  // orthonormal: norms agree
                double y2 = 0;
                for (T v : y) y2 += static_cast<double>(v) * v;
                EXPECT_NEAR(std::sqrt(y2 / x2), 1.0, b) << "n=" << n;
            }
        }
    }
}

// ---------------------------------------------------------------- Hilbert

// For a bin-centred cosine the analytic signal is exp(i w n): the Hilbert
// transform of cos is sin.
TYPED_TEST(Phase3, AnalyticSignalOfCosineIsComplexExponential) {
    using T = TypeParam;
    for (std::size_t n : {64u, 100u, 101u}) {
        std::vector<T> x(n);
        for (std::size_t i = 0; i < n; ++i) x[i] = static_cast<T>(std::cos(2 * pi * 5.0 * static_cast<double>(i) / static_cast<double>(n)));
        std::vector<Complex<T>> a(n);
        analytic_signal<T>(x, a);
        // Forward error B||X|| with ||X|| = sqrt(n)||x||, doubled at most by
        // the spectral weighting, maps to 2B||x|| after the scaled inverse,
        // which adds B||a||; with ||x|| <= ||a||: at most 3B relative to ||a||.
        const FftPlan<T> p(n);
        const double b = 3 * test::fft_bound_for<T>(p);
        double err = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double ang = 2 * pi * 5.0 * static_cast<double>(i) / static_cast<double>(n);
            err += std::norm(std::complex<double>(a[i].real(), a[i].imag()) - std::polar(1.0, ang));
        }
        EXPECT_LE(std::sqrt(err / static_cast<double>(n)), b + 4 * test::unit_roundoff<T>()) << "n=" << n;
    }
}

// ---------------------------------------------------------------- Goertzel

// Error bound (docs/mathematics/dct-hilbert-goertzel.md): rounding in the
// resonator is amplified by up to 1/sin^2(w), and the rounded coefficient
// 2cos(w) shifts the frequency by about u|cot w|, giving
// |G - X| <= (3 N u / sin^2 w + N u |cot w| N) ||x||_1 + 4u|X|.
TYPED_TEST(Phase3, GoertzelMatchesDftBin) {
    using T = TypeParam;
    const std::size_t n = 1000;
    std::vector<T> x(n);
    const auto c = test::random_signal<T>(n, 11);
    double l1 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = c[i].real();
        l1 += std::abs(static_cast<double>(x[i]));
    }
    // The recursion runs in double for both T (Phase 9.2), so its bound uses
    // u = 2^-53; the result is rounded once to T, which adds 4 u_T |X|. The
    // float tolerance used u_T for the recursion too, 2^29 times too loose
    // (Phase 9.5 test audit). The reference sums the same (rounded) samples.
    const double u = test::unit_roundoff<double>();
    const double u_out = test::unit_roundoff<T>();
    for (double f : {100.0, 237.5, 250.0, 400.0}) {  // fs = 1000 Hz; 237.5 Hz is between bins
        const double w = 2 * pi * f / 1000.0;
        std::complex<double> ref(0, 0);
        for (std::size_t i = 0; i < n; ++i) ref += static_cast<double>(x[i]) * std::polar(1.0, -w * static_cast<double>(i));
        const auto g = goertzel<T>(x, f, 1000.0);
        const double sw = std::sin(w);
        const double bound = (3 * n * u / (sw * sw) + n * u * std::abs(std::cos(w) / sw) * n) * l1 + 4 * u_out * std::abs(ref);
        EXPECT_LE(std::abs(std::complex<double>(g.real(), g.imag()) - ref), bound) << "f=" << f;
    }
}

}  // namespace
}  // namespace mddsp
