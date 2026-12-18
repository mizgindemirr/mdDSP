#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "mddsp/filters/analysis.hpp"
#include "mddsp/filters/design.hpp"
#include "mddsp/filters/filter.hpp"
#include "mddsp/mathematics/windows.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

using design::IirFamily;
using design::Response;

template <typename T>
class Filters : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(Filters, SampleTypes);

template <Real T>
std::vector<T> noise(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> d(-1, 1);
    std::vector<T> x(n);
    for (auto& v : x) v = static_cast<T>(d(rng));
    return x;
}

/// Filters x in blocks of pseudo-random sizes (including empty blocks).
template <typename F, Real T>
std::vector<T> run_in_blocks(F& filter, const std::vector<T>& x, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> size(0, 97);
    std::vector<T> y(x.size());
    std::size_t pos = 0;
    while (pos < x.size()) {
        const std::size_t len = std::min(size(rng), x.size() - pos);
        filter.process(std::span<const T>(x.data() + pos, len), std::span<T>(y.data() + pos, len));
        pos += len;
    }
    return y;
}

template <typename F, Real T>
std::vector<T> run_whole(F& filter, const std::vector<T>& x) {
    std::vector<T> y(x.size());
    filter.process(x, y);
    return y;
}

template <Real T>
std::vector<T> to_t(const std::vector<design::Section>& sos) {
    std::vector<T> flat;
    for (const auto& s : sos)
        for (double v : s) flat.push_back(static_cast<T>(v));
    return flat;
}

// ---------------------------------------------------------------- application

TYPED_TEST(Filters, FirImpulseResponseIsTheTaps) {
    using T = TypeParam;
    const auto h = noise<T>(31, 1);
    FirFilter<T> f(h);
    std::vector<T> x(40, T{0});
    x[0] = T{1};
    const auto y = run_whole(f, x);
    for (std::size_t i = 0; i < 31; ++i) EXPECT_EQ(y[i], h[i]);
    for (std::size_t i = 31; i < 40; ++i) EXPECT_EQ(y[i], T{0});
}

// The streaming contract: any block partition gives bit-identical output, and
// in-place processing equals out-of-place processing.
// The grouped, register-resident SOS loop (Phase 5) must reproduce the plain
// sample-major recursion bit for bit, for any number of sections.
TYPED_TEST(Filters, SosMatchesThePlainRecursionBitForBit) {
    using T = TypeParam;
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> d(-0.4, 0.4);
    for (std::size_t sections = 1; sections <= 9; ++sections) {
        std::vector<T> sos;
        for (std::size_t s = 0; s < sections; ++s) {
            // Stable sections: poles inside the unit circle (|a2| < 1, |a1| < 1 + a2).
            sos.insert(sos.end(), {T(d(rng) + 0.5), T(d(rng)), T(d(rng)), T(1), T(d(rng)), T(0.5 * d(rng))});
        }
        std::vector<T> x(333);
        for (auto& v : x) v = static_cast<T>(d(rng));
        SosFilter<T> filter(sos);
        std::vector<T> got(x.size());
        filter.process(std::span<const T>(x).first(100), std::span<T>(got).first(100));
        filter.process(std::span<const T>(x).subspan(100), std::span<T>(got).subspan(100));
        // The plain recursion in double, rounded once to T: SosFilter keeps
        // coefficients and state in double for every T (Phase 9.6, B2; before,
        // SosFilter<float> matched the recursion in float arithmetic).
        std::vector<double> state(2 * sections, 0.0);
        std::vector<T> expected(x.size());
        for (std::size_t n = 0; n < x.size(); ++n) {
            double v = static_cast<double>(x[n]);
            for (std::size_t s = 0; s < sections; ++s) {
                const T* ct = sos.data() + 6 * s;  // a0 = 1
                const double c[6] = {double(ct[0]), double(ct[1]), double(ct[2]), double(ct[3]), double(ct[4]), double(ct[5])};
                const double y = c[0] * v + state[2 * s];
                state[2 * s] = c[1] * v - c[4] * y + state[2 * s + 1];
                state[2 * s + 1] = c[2] * v - c[5] * y;
                v = y;
            }
            expected[n] = static_cast<T>(v);
        }
        ASSERT_EQ(std::memcmp(got.data(), expected.data(), x.size() * sizeof(T)), 0) << sections << " sections";
    }
}

// Missing zeros are at infinity (Zpk definition), i.e. delays: a section with
// b0 = 0 must survive sos -> zpk -> sos (it came back advanced by one sample,
// z * H, before the audit). Conjugate pairs must match one to one.
TEST(FilterDesignAudit, ZpkToSosKeepsZerosAtInfinityAndMatchesPairsOneToOne) {
    const std::vector<design::Section> sos{{0.0, 1.0, 0.5, 1.0, -0.5, 0.1}};
    const auto zpk = analysis::sos_to_zpk(sos);
    ASSERT_EQ(zpk.zeros.size() + 1, zpk.poles.size());
    const auto back = design::zpk_to_sos(zpk);
    ASSERT_EQ(back.size(), 1u);
    for (std::size_t i = 0; i < 6; ++i) EXPECT_NEAR(back[0][i], sos[0][i], 1e-15) << i;
    // Two missing zeros in one section: b = [0, 0, k].
    design::Zpk two{{}, {{0.5, 0.2}, {0.5, -0.2}}, 3.0};
    const auto s2 = design::zpk_to_sos(two);
    EXPECT_EQ(s2[0][0], 0.0);
    EXPECT_EQ(s2[0][1], 0.0);
    EXPECT_EQ(s2[0][2], 3.0);
    const design::Complex a{0.3, 0.4}, b{-0.2, 0.6};
    design::Zpk bad{{a, b, std::conj(a), std::conj(a)}, {0.1, 0.2, 0.3, 0.4}, 1.0};
    EXPECT_THROW(design::zpk_to_sos(bad), std::invalid_argument);
    design::Zpk improper{{0.1, 0.2}, {0.3}, 1.0};
    EXPECT_THROW(design::zpk_to_sos(improper), std::invalid_argument);
}

TYPED_TEST(Filters, BlockProcessingIsBitIdentical) {
    using T = TypeParam;
    const auto x = noise<T>(5000, 2);
    const auto taps = noise<T>(57, 3);
    const auto sos = to_t<T>(design::iir_sos({IirFamily::elliptic, 7, Response::bandpass, {1000, 3000}, 16000, 0.5, 60}));
    const std::vector<T> b{T(0.2), T(0.3), T(-0.1)}, a{T(1), T(-0.6), T(0.25)};
    for (std::uint64_t seed : {1u, 2u, 3u}) {
        {
            FirFilter<T> whole(taps), blocks(taps);
            ASSERT_EQ(run_whole(whole, x), run_in_blocks(blocks, x, seed));
        }
        {
            SosFilter<T> whole(sos), blocks(sos);
            ASSERT_EQ(run_whole(whole, x), run_in_blocks(blocks, x, seed));
        }
        {
            IirFilter<T> whole(b, a), blocks(b, a);
            ASSERT_EQ(run_whole(whole, x), run_in_blocks(blocks, x, seed));
        }
    }
    SosFilter<T> f1(sos), f2(sos);
    auto inplace = x;
    f1.process(inplace, inplace);
    EXPECT_EQ(inplace, run_whole(f2, x));
    f1.reset();
    EXPECT_EQ(run_whole(f1, x), inplace);
}

// y[n] = x[n] + y[n-1]/2 has impulse response 2^-n, exact in floating point.
TYPED_TEST(Filters, FirstOrderRecursionIsExact) {
    using T = TypeParam;
    const std::vector<T> b{T(1)}, a{T(1), T(-0.5)};
    IirFilter<T> f(b, a);
    const std::vector<T> sos_row{T(1), T(0), T(0), T(1), T(-0.5), T(0)};
    SosFilter<T> s(sos_row);
    std::vector<T> x(30, T{0});
    x[0] = T{1};
    const auto y = run_whole(f, x);
    const auto ys = run_whole(s, x);
    for (std::size_t n = 0; n < 30; ++n) {
        EXPECT_EQ(y[n], std::ldexp(T{1}, -static_cast<int>(n)));
        EXPECT_EQ(ys[n], y[n]);
    }
}

TYPED_TEST(Filters, RejectsInvalidCoefficients) {
    using T = TypeParam;
    const std::vector<T> empty, five(5, T{1}), nan{T(1), std::numeric_limits<T>::quiet_NaN()};
    EXPECT_THROW(FirFilter<T>{empty}, std::invalid_argument);
    EXPECT_THROW(FirFilter<T>{nan}, std::invalid_argument);
    EXPECT_THROW(SosFilter<T>{five}, std::invalid_argument);
    const std::vector<T> zero_a0{1, 0, 0, 0, 0, 0};
    EXPECT_THROW(SosFilter<T>{zero_a0}, std::invalid_argument);
    const std::vector<T> one{T(1)}, a_zero{T(0), T(1)};
    EXPECT_THROW((IirFilter<T>{one, a_zero}), std::invalid_argument);
    FirFilter<T> f(five);
    std::vector<T> x(4), y(3);
    EXPECT_THROW(f.process(x, y), std::invalid_argument);
}

// ---------------------------------------------------------------- design

std::vector<double> linspace(double a, double b, std::size_t n) {
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = a + (b - a) * static_cast<double>(i) / static_cast<double>(n - 1);
    return v;
}

double magnitude(const std::vector<design::Section>& sos, double f, double fs) {
    const double freq[1] = {f};
    return std::abs(analysis::frequency_response(sos, freq, fs)[0]);
}

// Design arithmetic runs in double precision through a few dozen operations
// per pole; deviations from the defining properties are observed below 1e-12.
// The tolerance 1e-9 separates rounding from formula errors (which change the
// gain at an edge by 1e-3 or more).
constexpr double design_tol = 1e-9;

TEST(FilterDesign, ButterworthIsThreeDecibelsDownAtTheEdges) {
    const double fs = 48000;
    for (int order : {1, 2, 5, 8}) {
        const auto lp = design::iir_sos({IirFamily::butterworth, order, Response::lowpass, {3000}, fs});
        EXPECT_NEAR(magnitude(lp, 0, fs), 1.0, design_tol);
        EXPECT_NEAR(magnitude(lp, 3000, fs), std::sqrt(0.5), design_tol) << "order " << order;
        const auto hp = design::iir_sos({IirFamily::butterworth, order, Response::highpass, {3000}, fs});
        EXPECT_NEAR(magnitude(hp, fs / 2, fs), 1.0, design_tol);
        EXPECT_NEAR(magnitude(hp, 3000, fs), std::sqrt(0.5), design_tol);
        const auto bp = design::iir_sos({IirFamily::butterworth, order, Response::bandpass, {1000, 4000}, fs});
        EXPECT_NEAR(magnitude(bp, 1000, fs), std::sqrt(0.5), design_tol);
        EXPECT_NEAR(magnitude(bp, 4000, fs), std::sqrt(0.5), design_tol);
        const auto bs = design::iir_sos({IirFamily::butterworth, order, Response::bandstop, {1000, 4000}, fs});
        EXPECT_NEAR(magnitude(bs, 1000, fs), std::sqrt(0.5), design_tol);
        EXPECT_NEAR(magnitude(bs, 0, fs), 1.0, design_tol);
        EXPECT_TRUE(analysis::is_stable(lp) && analysis::is_stable(hp) && analysis::is_stable(bp) && analysis::is_stable(bs));
    }
}

// Chebyshev I: |H| oscillates between 1 and 10^(-rp/20) in the passband and
// equals 10^(-rp/20) at the edge. Chebyshev II: equals 10^(-rs/20) at the
// stopband edge and never exceeds it beyond. Elliptic: both.
TEST(FilterDesign, RippleLevelsMatchSpecification) {
    const double fs = 16000, rp = 0.5, rs = 50;
    const double lo = std::pow(10.0, -rp / 20), stop = std::pow(10.0, -rs / 20);
    for (int order : {3, 4, 7}) {
        const auto c1 = design::iir_sos({IirFamily::chebyshev1, order, Response::lowpass, {2000}, fs, rp, rs});
        EXPECT_NEAR(magnitude(c1, 2000, fs), lo, design_tol);
        double pmax = 0, pmin = 2;
        for (double f : linspace(0, 2000, 2001)) {
            pmax = std::max(pmax, magnitude(c1, f, fs));
            pmin = std::min(pmin, magnitude(c1, f, fs));
        }
        EXPECT_LE(pmax, 1.0 + design_tol);
        EXPECT_GE(pmin, lo - design_tol);

        const auto c2 = design::iir_sos({IirFamily::chebyshev2, order, Response::lowpass, {2000}, fs, rp, rs});
        EXPECT_NEAR(magnitude(c2, 2000, fs), stop, design_tol);
        for (double f : linspace(2000, fs / 2, 3001)) EXPECT_LE(magnitude(c2, f, fs), stop * (1 + design_tol));

        const auto el = design::iir_sos({IirFamily::elliptic, order, Response::lowpass, {2000}, fs, rp, rs});
        EXPECT_NEAR(magnitude(el, 2000, fs), lo, design_tol);
        double emax = 0, emin = 2;
        for (double f : linspace(0, 2000, 2001)) {
            emax = std::max(emax, magnitude(el, f, fs));
            emin = std::min(emin, magnitude(el, f, fs));
        }
        EXPECT_LE(emax, 1.0 + design_tol);
        EXPECT_GE(emin, lo - design_tol);
        EXPECT_TRUE(analysis::is_stable(c1) && analysis::is_stable(c2) && analysis::is_stable(el));
    }
}

// The elliptic stopband ripples down to exactly 10^(-rs/20) beyond the
// stopband edge, which for the prototype lies at 1/k rad/s.
TEST(FilterDesign, EllipticStopbandIsEquiripple) {
    const double fs = 16000, rp = 1, rs = 60;
    const auto zpk = design::iir_zpk({IirFamily::elliptic, 6, Response::lowpass, {2000}, fs, rp, rs});
    const auto sos = design::zpk_to_sos(zpk);
    const double stop = std::pow(10.0, -rs / 20);
    // Stopband edge: the first frequency above the passband edge where |H| falls to `stop`.
    double edge = 2000;
    while (magnitude(sos, edge, fs) > stop * (1 + 1e-6)) edge += 0.5;
    double peak = 0;
    for (double f : linspace(edge, fs / 2, 20001)) peak = std::max(peak, magnitude(sos, f, fs));
    EXPECT_LE(peak, stop * (1 + 1e-6));
    EXPECT_GE(peak, stop * (1 - 1e-3));  // attained (up to the sampling of the grid)
}

// A sharp specification (k' ~ 1e-4): the passband edge and stopband level must
// still be met. Before the complementary modulus was carried through the Landen
// recursion, this design was off by 1e-2 in gain (docs/performance/phase2-report.md).
TEST(FilterDesign, SharpEllipticMeetsSpecification) {
    const double fs = 2.0, rp = 0.01, rs = 120;
    const auto sos = design::iir_sos({IirFamily::elliptic, 12, Response::lowpass, {0.25}, fs, rp, rs});
    EXPECT_NEAR(magnitude(sos, 0.25, fs), std::pow(10.0, -rp / 20), design_tol);
    // Stopband edge: first frequency where |H| reaches the stopband level.
    const double stop = std::pow(10.0, -rs / 20);
    double edge = 0.25;
    while (magnitude(sos, edge, fs) > stop * (1 + 1e-6) && edge < 1.0) edge += 1e-4;
    ASSERT_LT(edge, 1.0);
    double peak = 0;
    for (double f : linspace(edge, 1.0, 20001)) peak = std::max(peak, magnitude(sos, f, fs));
    EXPECT_LE(peak, stop * (1 + 1e-6));
    EXPECT_TRUE(analysis::is_stable(sos));
}

TEST(FilterDesign, SosResponseEqualsZpkResponse) {
    const auto freqs = linspace(0, 8000, 513);
    for (auto family : {IirFamily::butterworth, IirFamily::chebyshev1, IirFamily::chebyshev2, IirFamily::elliptic}) {
        for (auto response : {Response::lowpass, Response::highpass, Response::bandpass, Response::bandstop}) {
            const bool band = response == Response::bandpass || response == Response::bandstop;
            design::IirSpec spec{family, 5, response, band ? std::vector<double>{1000, 3000} : std::vector<double>{2500},
                                 16000, 1.0, 40.0};
            const auto zpk = design::iir_zpk(spec);
            const auto sos = design::zpk_to_sos(zpk);
            const auto h1 = analysis::frequency_response(zpk, freqs, 16000);
            const auto h2 = analysis::frequency_response(sos, freqs, 16000);
            double err = 0, ref = 0;
            for (std::size_t i = 0; i < freqs.size(); ++i) {
                err += std::norm(h1[i] - h2[i]);
                ref += std::norm(h1[i]);
            }
            EXPECT_LE(std::sqrt(err / ref), design_tol) << static_cast<int>(family) << "/" << static_cast<int>(response);
            EXPECT_EQ(sos.size(), band ? 5u : 3u);
        }
    }
}

TEST(FilterDesign, FirWindowMethod) {
    std::vector<double> w(101);
    window::hamming<double>(w, window::Symmetry::symmetric);
    const auto lp = design::fir_window(w, std::vector<double>{1000}, Response::lowpass, 8000);
    for (std::size_t i = 0; i < lp.size(); ++i) ASSERT_EQ(lp[i], lp[lp.size() - 1 - i]);  // linear phase, exactly
    double dc = 0;
    for (double v : lp) dc += v;
    EXPECT_NEAR(dc, 1.0, test::gamma(101, test::unit_roundoff<double>()) * 4);
    const auto hp = design::fir_window(w, std::vector<double>{1000}, Response::highpass, 8000);
    double nyq = 0;
    for (std::size_t i = 0; i < hp.size(); ++i) nyq += hp[i] * ((i % 2 == 0) ? 1.0 : -1.0);
    EXPECT_NEAR(std::abs(nyq), 1.0, 1e-12);
    std::vector<double> even(100, 1.0);
    EXPECT_THROW(design::fir_window(even, std::vector<double>{1000}, Response::highpass, 8000), std::invalid_argument);
    EXPECT_THROW(design::fir_window(w, std::vector<double>{5000}, Response::lowpass, 8000), std::invalid_argument);
}

TEST(FilterDesign, RejectsInvalidSpecifications) {
    EXPECT_THROW(design::iir_sos({IirFamily::butterworth, 0, Response::lowpass, {100}, 1000}), std::invalid_argument);
    EXPECT_THROW(design::iir_sos({IirFamily::butterworth, 4, Response::lowpass, {600}, 1000}), std::invalid_argument);
    EXPECT_THROW(design::iir_sos({IirFamily::butterworth, 4, Response::bandpass, {100}, 1000}), std::invalid_argument);
    EXPECT_THROW(design::iir_sos({IirFamily::butterworth, 4, Response::bandpass, {300, 200}, 1000}), std::invalid_argument);
    EXPECT_THROW(design::iir_sos({IirFamily::elliptic, 4, Response::lowpass, {100}, 1000, 3, 2}), std::invalid_argument);
}

// ---------------------------------------------------------------- analysis

TEST(FilterAnalysis, PolynomialRoots) {
    auto sorted = [](std::vector<std::complex<double>> r) {
        std::sort(r.begin(), r.end(), [](auto a, auto b) { return a.real() != b.real() ? a.real() < b.real() : a.imag() < b.imag(); });
        return r;
    };
    const double cubic[] = {1, -6, 11, -6};  // (x-1)(x-2)(x-3)
    const auto r = sorted(analysis::polynomial_roots(cubic));
    ASSERT_EQ(r.size(), 3u);
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(std::abs(r[static_cast<std::size_t>(i)] - double(i + 1)), 0.0, 1e-13);
    const double unit[] = {1, 0, 1};  // x^2 + 1
    const auto ri = sorted(analysis::polynomial_roots(unit));
    EXPECT_NEAR(std::abs(ri[0] - std::complex<double>(0, -1)), 0.0, 1e-14);
    EXPECT_NEAR(std::abs(ri[1] - std::complex<double>(0, 1)), 0.0, 1e-14);
    const double trailing[] = {0, 2, -2, 0, 0};  // 2x^4 - 2x^3 = 2x^3 (x - 1), leading zero dropped
    const auto rt = sorted(analysis::polynomial_roots(trailing));
    ASSERT_EQ(rt.size(), 3u);
    EXPECT_EQ(rt[0], std::complex<double>(0, 0));
    EXPECT_EQ(rt[1], std::complex<double>(0, 0));
    EXPECT_NEAR(std::abs(rt[2] - 1.0), 0.0, 1e-14);
}

TEST(FilterAnalysis, StabilityTests) {
    const double stable[] = {1, -1.8, 0.81};    // double pole at 0.9
    const double unstable[] = {1, -2.5, 1};     // poles at 2 and 0.5
    const double marginal[] = {1, 0, -1};       // poles at +-1
    EXPECT_TRUE(analysis::is_stable(stable));
    EXPECT_FALSE(analysis::is_stable(unstable));
    EXPECT_FALSE(analysis::is_stable(marginal));
    const std::vector<design::Section> good{{1, 0, 0, 1, -1.8, 0.81}}, bad{{1, 0, 0, 1, -2.5, 1}};
    EXPECT_TRUE(analysis::is_stable(good));
    EXPECT_FALSE(analysis::is_stable(bad));
    // Agreement with root magnitudes for the poles of a designed filter.
    const auto zpk = design::iir_zpk({IirFamily::chebyshev1, 9, Response::lowpass, {100}, 1000, 0.1});
    for (const auto& p : zpk.poles) EXPECT_LT(std::abs(p), 1.0);
    // Odd order: the last section is padded with a pole and a zero at the
    // origin, which cancel; the round trip returns them (as scipy's sos2zpk).
    const auto back = analysis::sos_to_zpk(design::zpk_to_sos(zpk));
    ASSERT_EQ(back.poles.size(), 10u);
    ASSERT_EQ(back.zeros.size(), 10u);
    auto at_origin = [](const auto& v) { return std::count(v.begin(), v.end(), std::complex<double>(0, 0)); };
    EXPECT_EQ(at_origin(back.poles), 1);
    EXPECT_EQ(at_origin(back.zeros), 1);
    const auto freqs = linspace(0, 500, 101);
    const auto h1 = analysis::frequency_response(zpk, freqs, 1000);
    const auto h2 = analysis::frequency_response(back, freqs, 1000);
    for (std::size_t i = 0; i < freqs.size(); ++i) EXPECT_NEAR(std::abs(h1[i] - h2[i]), 0.0, design_tol * std::abs(h1[i]) + 1e-15);
}

// Phase 9.6 (B2): SosFilter<float> filters in double. Its output equals the
// double filter on the widened input, rounded once; float coefficients are
// widened (no float arithmetic anywhere), and double coefficients are used
// as they are.
TEST(SosFilterFloat, RunsInDoubleArithmetic) {
    const auto sos = to_t<double>(design::iir_sos({IirFamily::elliptic, 12, Response::lowpass, {300}, 16000, 0.5, 60}));
    const auto xf = noise<float>(20000, 9);
    const std::vector<double> xd(xf.begin(), xf.end());

    SosFilter<double> reference(sos);
    std::vector<double> yd(xd.size());
    reference.process(xd, yd);
    std::vector<float> expected(yd.size());
    for (std::size_t i = 0; i < yd.size(); ++i) expected[i] = static_cast<float>(yd[i]);

    SosFilter<float> from_double{std::span<const double>(sos)};
    EXPECT_EQ(run_in_blocks(from_double, xf, 4), expected);

    const auto sos_f = to_t<float>(design::iir_sos({IirFamily::elliptic, 12, Response::lowpass, {300}, 16000, 0.5, 60}));
    const std::vector<double> sos_widened(sos_f.begin(), sos_f.end());
    SosFilter<double> reference_f(sos_widened);
    std::vector<double> yf(xd.size());
    reference_f.process(xd, yf);
    SosFilter<float> from_float(sos_f);
    const auto got = run_whole(from_float, xf);
    for (std::size_t i = 0; i < got.size(); ++i) ASSERT_EQ(got[i], static_cast<float>(yf[i])) << i;
}

TEST(SosFilterFloat, NarrowBandLowpassKeepsItsDcGain) {
    // butter(4, 1e-4): rounded to float, the step response settled at 0.50.
    const auto sos = to_t<double>(design::iir_sos({IirFamily::butterworth, 4, Response::lowpass, {1e-4}, 2.0}));
    SosFilter<float> f{std::span<const double>(sos)};
    std::vector<float> x(300000, 1.0F), y(x.size());
    f.process(x, y);
    EXPECT_NEAR(y.back(), 1.0F, 1e-4F);
}

}  // namespace
}  // namespace mddsp
