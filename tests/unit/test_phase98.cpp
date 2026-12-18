// Phase 9.8 safety and correctness audit: one regression test per confirmed
// defect (docs/audit/phase9.8-safety-correctness.md, issue IDs SC-xxx). Each
// test was run against the unfixed code first; the expected behaviour is a
// documented exception or a correct result instead of an out-of-bounds
// access, undefined behaviour or a silently wrong value.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "mddsp/mddsp.hpp"
#include "mddsp/tuning/fft_cost_model.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

// SC-001: fs/fmin beyond the size_t range was converted to size_t (UB) and
// the computed search range read past the difference function.
TEST(Phase98, YinRejectsALagRangeLargerThanTheFrame) {
    const std::vector<double> x(4096, 0.25);
    EXPECT_THROW(static_cast<void>(audio::yin(x, 48000.0, 1e-16, 1000.0, 2048, 512, 0.1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(audio::yin(x, 48000.0, 1e-300, 1000.0, 2048, 512, 0.1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(audio::yin(x, 48000.0, 20.0, 1000.0, 2048, 512, 0.1)), std::invalid_argument);
    EXPECT_NO_THROW(static_cast<void>(audio::yin(x, 48000.0, 60.0, 1000.0, 2048, 512, 0.1)));
}

// SC-002: order + 1 wrapped to 0 for order = SIZE_MAX, so the size check
// passed and the code read r[0] of any span and wrote a[0] of an empty vector.
TEST(Phase98, LevinsonRejectsAnOrderWhoseSuccessorWraps) {
    const std::vector<double> r{2.0, 1.0, 0.5};
    EXPECT_THROW(static_cast<void>(adaptive::levinson_durbin(r, kMax)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(adaptive::levinson_durbin(std::span<const double>{}, kMax)), std::invalid_argument);
    EXPECT_NO_THROW(static_cast<void>(adaptive::levinson_durbin(r, 2)));
}

// SC-003: Graph::process dereferenced the null implementation of a moved-from
// graph; every other member already threw std::logic_error.
TEST(Phase98, MovedFromGraphProcessThrows) {
    Graph<float> g(16);
    g.output(g.add_gain(g.input(), 2.0));
    g.compile();
    Graph<float> h(std::move(g));
    std::vector<float> in(16, 1.0f), out(16);
    EXPECT_THROW(g.process(in, out), std::logic_error);  // NOLINT(bugprone-use-after-move): the point of the test
    h.process(in, out);
    EXPECT_EQ(out[0], 2.0f);
}

// SC-004: parameters were validated as double, then narrowed to float: a
// step above FLT_MAX became inf, a regularisation below the float range 0.
TEST(Phase98, AdaptiveFloatParametersAreValidatedAfterNarrowing) {
    EXPECT_THROW(adaptive::LmsFilter<float>(4, 1e39), std::invalid_argument);
    EXPECT_THROW(adaptive::NlmsFilter<float>(4, 0.5, 1e-50), std::invalid_argument);
    EXPECT_THROW(adaptive::NlmsFilter<float>(4, 0.5, 1e39), std::invalid_argument);
    EXPECT_THROW(adaptive::RlsFilter<float>(4, 0.99, 1e-50), std::invalid_argument);
    EXPECT_THROW(adaptive::RlsFilter<float>(4, 0.99, 1e39), std::invalid_argument);
    EXPECT_THROW(adaptive::RlsFilter<float>(4, 1e-50, 1.0), std::invalid_argument);
    EXPECT_NO_THROW(adaptive::NlmsFilter<float>(4, 0.5, 1e-6));
    EXPECT_NO_THROW(adaptive::NlmsFilter<double>(4, 0.5, 1e-50));  // representable in double
    // The previously accepted value 1e-50 made the first update 0/0.
    adaptive::NlmsFilter<double> f(4, 0.5, 1e-50);
    const std::vector<double> x(8, 0.0), d(8, 1.0);
    std::vector<double> y(8), e(8);
    f.process(x, d, y, e);
    for (double v : y) EXPECT_TRUE(std::isfinite(v));
}

// SC-005: up + filter size wrapped in the streaming resampler, leaving empty
// phase and history buffers that process() then wrote to.
TEST(Phase98, ResamplerRejectsRatiosItCannotRepresent) {
    const std::vector<double> h{0.5, 0.5};
    EXPECT_THROW(PolyphaseResampler<float>(kMax, 1, h), std::invalid_argument);
    EXPECT_THROW(PolyphaseResampler<float>(1, kMax, h), std::invalid_argument);
    EXPECT_THROW(PolyphaseResampler<float>(0, 1, h), std::invalid_argument);
    PolyphaseResampler<float> ok(3, 2, resample_filter(3, 2));
    EXPECT_GT(ok.max_output(1000), 1000u);
}

// SC-006: in/out partially overlapping were accepted and silently read
// already-filtered samples as input.
TEST(Phase98, StreamingProcessorsRejectPartialOverlap) {
    std::vector<double> buf(600, 1.0);
    const std::vector<double> taps(31, 1.0 / 31);
    FftFirFilter<double> ffir(taps, 64);
    EXPECT_THROW(ffir.process(std::span<const double>(buf).first(256), std::span<double>(buf).subspan(64, 256)),
                 std::invalid_argument);
    EXPECT_NO_THROW(ffir.process(std::span<const double>(buf).first(256), std::span<double>(buf).first(256)));  // in place

    PolyphaseResampler<double> rs(3, 2, resample_filter(3, 2));
    EXPECT_THROW(static_cast<void>(rs.process(std::span<const double>(buf).first(100),
                                              std::span<double>(buf).subspan(50, rs.max_output(100)))),
                 std::invalid_argument);

    adaptive::LmsFilter<double> lms(4, 0.01);
    std::vector<double> d(100, 0.0), e(100);
    EXPECT_THROW(lms.process(std::span<const double>(buf).first(100), d, std::span<double>(buf).subspan(1, 100), e),
                 std::invalid_argument);
    std::vector<double> y(100);
    EXPECT_THROW(lms.process(std::span<const double>(buf).first(100), d, y, std::span<double>(buf).subspan(10, 100)),
                 std::invalid_argument);
    EXPECT_NO_THROW(lms.process(std::span<const double>(buf).first(100), d, y, e));
}

// SC-006 (features): the workspace was not checked against the signal or the
// output, so overlapping them corrupted results without an error.
TEST(Phase98, FeaturePlansRejectAWorkspaceOverlappingTheirData) {
    audio::SpectrogramOptions o;
    o.n_fft = 64;
    o.hop = 16;
    const audio::SpectrogramPlan<double> plan(o);
    const std::size_t n = 256;
    std::vector<Complex<double>> ws(plan.workspace_size(n) + n);
    std::vector<double> out(plan.output_size(n));
    std::vector<double> x(n, 0.5);
    const std::span<double> aliased(reinterpret_cast<double*>(ws.data()), n);
    std::copy(x.begin(), x.end(), aliased.begin());
    EXPECT_THROW(plan.execute(aliased, out, std::span<Complex<double>>(ws).first(plan.workspace_size(n))),
                 std::invalid_argument);
    const std::span<double> out_aliased(reinterpret_cast<double*>(ws.data()), plan.output_size(n));
    EXPECT_THROW(plan.execute(x, out_aliased, std::span<Complex<double>>(ws).first(plan.workspace_size(n))),
                 std::invalid_argument);
    std::vector<Complex<double>> ws_ok(plan.workspace_size(n));
    EXPECT_NO_THROW(plan.execute(x, out, ws_ok));
}

// SC-007: for a tiny negative phase p - floor(p) rounds to exactly 1.0,
// outside [0, 1): sawtooth with width 1 returned NaN.
TEST(Phase98, GeneratorPhaseStaysBelowOne) {
    std::vector<double> y(4);
    generate::sawtooth<double>(y, -1e-12, 1e5);
    for (double v : y) EXPECT_TRUE(std::isfinite(v)) << v;
    std::vector<double> sq(4);
    generate::square<double>(sq, -1e-12, 1e5, 1.0);
    for (double v : sq) EXPECT_EQ(v, 1.0);  // duty 1: always high
}

// SC-008: a single non-finite coefficient was reported as a stable system.
TEST(Phase98, StabilityOfNonFiniteDenominatorsIsFalse) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(analysis::is_stable(std::vector<double>{nan}));
    EXPECT_FALSE(analysis::is_stable(std::vector<double>{inf}));
    EXPECT_FALSE(analysis::is_stable(std::vector<double>{1.0, nan}));
    EXPECT_TRUE(analysis::is_stable(std::vector<double>{2.0}));
    EXPECT_TRUE(analysis::is_stable(std::vector<double>{1.0, -0.5}));
}

// SC-009: a deserialised table with one batch column read log2_b[1] and
// ns[r * cols + 1] past their ends for batches below the first column.
TEST(Phase98, CostModelWithOneBatchColumnStaysInBounds) {
    const std::string text =
        "mddsp-fft-cost-model 1 0.5\n"
        "table 0 1 1 0 2 1\n6 10\n3\n100 2000\n";
    const FftCostModel m = FftCostModel::deserialize(text);
    const double t = m.predict_ns(FftExecutor::cpu, 1, 256, 1, true, DataLocation::host);
    EXPECT_TRUE(t > 0 && std::isfinite(t)) << t;
    const auto c = m.choose(1024, 1, true, DataLocation::host);
    EXPECT_EQ(c.executor, FftExecutor::cpu);
    // Unmeasured (negative) cells must not reach std::log.
    const std::string gaps =
        "mddsp-fft-cost-model 1 0.5\n"
        "table 0 1 1 0 1 3\n8\n0 2 4\n-1 50 -1\n";
    const FftCostModel g = FftCostModel::deserialize(gaps);
    for (std::size_t b : {1u, 2u, 4u, 16u, 64u}) {
        const double v = g.predict_ns(FftExecutor::cpu, 1, 256, b, true, DataLocation::host);
        EXPECT_FALSE(std::isnan(v)) << b;
    }
}

// SC-010: FftFirFilter computed bit_ceil(block + K - 1) before validating,
// which wraps (or is undefined) for huge block sizes.
TEST(Phase98, FftFirFilterRejectsBlockSizesItCannotPlan) {
    const std::vector<double> taps(8, 0.125);
    EXPECT_THROW(FftFirFilter<double>(taps, kMax - 5), std::invalid_argument);
    EXPECT_THROW(FftFirFilter<double>(taps, std::size_t{1} << 62), std::invalid_argument);
    EXPECT_THROW(FftFirFilter<double>(taps, 0), std::invalid_argument);
}

// SC-025 (found by fuzzing): at the real sample rate the bilinear gain's
// product over 78 poles overflowed and iir_sos returned NaN coefficients for
// Chebyshev band-pass designs of order >= 30. Every family and response, at
// every order the API accepts, must now give finite, stable sections.
TEST(Phase98, HighOrderIirDesignsAreFiniteAndStable) {
    const design::IirFamily families[] = {design::IirFamily::butterworth, design::IirFamily::chebyshev1,
                                          design::IirFamily::chebyshev2, design::IirFamily::elliptic};
    const design::Response responses[] = {design::Response::lowpass, design::Response::highpass,
                                          design::Response::bandpass, design::Response::bandstop};
    for (auto family : families) {
        for (auto response : responses) {
            for (int order : {1, 2, 10, 29, 30, 39, 50, 64}) {
                design::IirSpec spec;
                spec.family = family;
                spec.response = response;
                spec.order = order;
                spec.sample_rate = 61113.579404;
                const bool band = response == design::Response::bandpass || response == design::Response::bandstop;
                spec.edges_hz = band ? std::vector<double>{596.80465966976203, 22725.29839890531}
                                     : std::vector<double>{4000.0};
                spec.passband_ripple_db = 0.68695985;
                spec.stopband_attenuation_db = 60.0;
                std::vector<design::Section> sos;
                try {
                    sos = design::iir_sos(spec);
                } catch (const std::invalid_argument&) {
                    continue;  // documented: poles too close to the unit circle for double precision
                }
                for (const auto& sec : sos)
                    for (double v : sec) ASSERT_TRUE(std::isfinite(v)) << int(family) << ' ' << int(response) << ' ' << order;
                EXPECT_TRUE(analysis::is_stable(sos)) << int(family) << ' ' << int(response) << ' ' << order;
            }
        }
    }
}

// SC-026 (found by fuzzing): resample_poly(x, 2^32, 1) designed a 20 * 2^32
// tap filter (687 GB). Reduced ratios above 2^20 are rejected up front.
TEST(Phase98, ResampleRatiosThatNeedHugeFiltersAreRejected) {
    const std::vector<double> x(16, 1.0);
    EXPECT_THROW(static_cast<void>(resample_poly<double>(x, std::size_t{1} << 32, 1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(resample_filter((std::size_t{1} << 20) + 1, 1)), std::invalid_argument);
    EXPECT_NO_THROW(static_cast<void>(resample_filter(160, 147)));
    // Reduced first: 2^40 / 2^39 is 2 / 1.
    EXPECT_EQ(resample_poly<double>(x, std::size_t{1} << 40, std::size_t{1} << 39).size(), 32u);
}

// SC-027 (found by fuzzing): an n_fft above the FFT limit was rejected only
// after a window of n_fft samples (32 GB for 2^32) had been allocated and
// filled. It must fail at once.
TEST(Phase98, SpectrogramRejectsOversizedFramesBeforeAllocating) {
    audio::SpectrogramOptions o;
    o.n_fft = std::size_t{1} << 32;
    o.hop = 348;
    const auto start = std::chrono::steady_clock::now();
    EXPECT_THROW(audio::SpectrogramPlan<double>{o}, std::invalid_argument);
    EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 1.0);
}

// SC-028: matrix sizes are checked before allocation (taps * taps wrapped);
// Kalman predict leaves the state unchanged if it throws. The check must run
// before any member allocates: otherwise the constructors first asked for
// 32-96 GiB, which Windows granted (the test passed there) and Linux refused
// with std::bad_alloc. The time bound catches a regression on machines that
// can commit that much memory.
TEST(Phase98, MatrixSizesThatWrapAreRejected) {
    const auto start = std::chrono::steady_clock::now();
    EXPECT_THROW(adaptive::RlsFilter<double>(std::size_t{1} << 32, 0.99, 1.0), std::length_error);
    EXPECT_THROW(adaptive::KalmanFilter(std::size_t{1} << 32, 1), std::length_error);
    EXPECT_THROW(adaptive::KalmanFilter(1, std::size_t{1} << 32), std::length_error);
    EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 1.0);
}

// SC-030 (found by libFuzzer in CI): iir_sos returned second-order sections
// that were unstable as stored. A Chebyshev II design with a huge stopband
// attenuation puts a conjugate pole pair about 1e-10 from z = 1: inside the
// 2^-40 pole margin, but 1 + a1 + a2 = |1 - p|^2 ~ 1e-20 is below the
// rounding of a1 and a2, so whether the stored section was stable depended
// on the platform's libm. A design is now either stable as returned or
// rejected. The sweep covers the CI input (order 2, 397.642 dB) and enough
// neighbours to fail on any libm.
TEST(Phase98, IirSosIsStableAsReturnedOrRejected) {
    int rejected = 0;
    for (const auto family : {design::IirFamily::chebyshev2, design::IirFamily::elliptic}) {
        for (int order = 1; order <= 6; ++order) {
            for (double rs = 150.0; rs <= 700.0; rs += 7.25) {
                for (const double edge : {8468.2095601706933, 50.0, 3000.0}) {
                    design::IirSpec spec;
                    spec.family = family;
                    spec.order = order;
                    spec.response = design::Response::lowpass;
                    spec.sample_rate = 21846.340442000001;
                    spec.edges_hz = {edge};
                    spec.passband_ripple_db = 1.3730724200000002;
                    spec.stopband_attenuation_db = rs;
                    try {
                        const auto sos = design::iir_sos(spec);
                        EXPECT_TRUE(analysis::is_stable(sos))
                            << "family " << static_cast<int>(family) << " order " << order << " rs " << rs << " edge " << edge;
                    } catch (const std::invalid_argument&) {
                        ++rejected;
                    }
                }
            }
        }
    }
    EXPECT_GT(rejected, 0);  // the extreme end of the sweep is not realisable
}

// SC-030: the design decoded from the libFuzzer input of CI run 50086836825
// (tests/fuzz/corpus/filters/sc030-*.bin). Its pole pair is 1 - 6.2e-10
// +/- 6.2e-10 j (60-digit reference, docs/audit/data/phase98/sc030). With
// d = 1 - Re p, the stored a2 = 2 Re p - 1 + d^2 + (Im p)^2 rounds to
// 2 Re p - 1 because d^2 + (Im p)^2 = 7.7e-19 is far below 2^-53, so
// 1 + a1 + a2 is exactly 0 on any IEEE platform: a double pole at z = 1
// (SciPy returns that section). The design must be rejected everywhere.
TEST(Phase98, IirSosRejectsTheLibFuzzerDesignOfCiRun1) {
    design::IirSpec spec;
    spec.family = design::IirFamily::chebyshev2;
    spec.order = 2;
    spec.response = design::Response::lowpass;
    spec.sample_rate = 21846.340442000001;
    spec.edges_hz = {8468.2095601706933};
    spec.passband_ripple_db = 1.3730724200000002;
    spec.stopband_attenuation_db = 397.642;
    EXPECT_THROW(static_cast<void>(design::iir_sos(spec)), std::invalid_argument);
    // The poles themselves are accurate and inside the 2^-40 margin: the
    // zpk form is still returned.
    const design::Zpk z = design::iir_zpk(spec);
    ASSERT_EQ(z.poles.size(), 2u);
    for (const auto& p : z.poles) {
        EXPECT_NEAR(p.real(), 0.999999999378304012217125, 1e-15);
        EXPECT_NEAR(std::abs(p.imag()), 6.21696e-10, 1e-15);
    }
}

// SC-029: zero-energy windows gave NaN or inf results without an error.
TEST(Phase98, ZeroWindowsAreRejected) {
    const std::vector<double> zeros(16, 0.0), edges{100.0};
    EXPECT_THROW(static_cast<void>(design::fir_window(zeros, edges, design::Response::lowpass, 1000.0)),
                 std::invalid_argument);
    const std::vector<double> x(64, 1.0);
    std::vector<double> out(9);
    EXPECT_THROW(spectral::welch<double>(x, zeros, 0, 1000.0, spectral::Detrend::none, spectral::Scaling::density, out),
                 std::invalid_argument);
    const std::vector<double> alternating{1, -1, 1, -1, 1, -1, 1, -1};  // sum 0: spectrum scaling undefined
    std::vector<double> o2(5);
    EXPECT_THROW(spectral::welch<double>(x, alternating, 0, 1000.0, spectral::Detrend::none, spectral::Scaling::spectrum, o2),
                 std::invalid_argument);
    EXPECT_NO_THROW(spectral::welch<double>(x, alternating, 0, 1000.0, spectral::Detrend::none, spectral::Scaling::density, o2));
}

}  // namespace
}  // namespace mddsp
