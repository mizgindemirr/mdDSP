#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "mddsp/adaptive/adaptive.hpp"
#include "mddsp/audio/features.hpp"
#include "mddsp/audio/resample.hpp"
#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/transforms/dct.hpp"
#include "mddsp/filters/filter.hpp"
#include "mddsp/mathematics/generate.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {


// ---------------------------------------------------------------- mel scale

TEST(Audio, MelScalesMatchDefinitions) {
    using audio::MelScale;
    EXPECT_DOUBLE_EQ(audio::hz_to_mel(1000.0, MelScale::slaney), 15.0);  // break point
    EXPECT_DOUBLE_EQ(audio::hz_to_mel(500.0, MelScale::slaney), 7.5);    // linear part: 3f/200
    EXPECT_NEAR(audio::hz_to_mel(6400.0, MelScale::slaney), 15.0 + 27.0, 1e-12);  // one log step of 6.4x
    EXPECT_NEAR(audio::hz_to_mel(700.0, MelScale::htk), 2595.0 * std::log10(2.0), 1e-12);
    for (double hz : {0.0, 100.0, 999.0, 1000.0, 4000.0, 22050.0}) {
        for (auto s : {MelScale::htk, MelScale::slaney}) EXPECT_NEAR(audio::mel_to_hz(audio::hz_to_mel(hz, s), s), hz, 1e-9 * (1 + hz));
    }
}

// Each triangle peaks at 1 (unnormalised) at its centre edge, and adjacent
// triangles overlap so that inside the covered band their sum is 1 at every
// bin (partition of unity for linearly interpolated triangles on any scale is
// not exact on the Hz grid, but for the linear bank it is).
TEST(Audio, LinearFilterbankIsPartitionOfUnity) {
    const std::size_t n_fft = 512, filters = 20;
    const auto bank = audio::linear_filterbank(16000.0, n_fft, filters, 0.0, 8000.0, false);
    const std::size_t bins = n_fft / 2 + 1;
    const double spacing = 8000.0 / (filters + 1);
    for (std::size_t k = 0; k < bins; ++k) {
        const double f = static_cast<double>(k) * 16000.0 / static_cast<double>(n_fft);
        if (f < spacing || f > 8000.0 - spacing) continue;  // outside the first/last centres
        double sum = 0;
        for (std::size_t i = 0; i < filters; ++i) sum += bank[i * bins + k];
        EXPECT_NEAR(sum, 1.0, 1e-12) << "f=" << f;
    }
}

// ---------------------------------------------------------------- YIN, VAD

// A band-limited harmonic signal (10 harmonics, amplitudes 1/k, all below
// Nyquist), where autocorrelation methods are prone to octave errors; YIN with
// parabolic interpolation must be within 0.1 %. (A naive, aliased sawtooth has
// a V-shaped rather than parabolic difference minimum, which biases the
// interpolation by up to ~0.15 % depending on the fractional period; see
// docs/mathematics/audio-features.md.)
// The filter bank is applied over each filter's non-zero span only; the
// result must equal the full product (bank x power spectrum) bit for bit, also
// for frames holding inf/NaN, where the full sum is used so NaN propagates.
TEST(Audio, FilterBankProductEqualsTheFullSumExactly) {
    std::mt19937 rng(9);
    std::normal_distribution<float> d;
    std::vector<float> x(6000);
    for (float& v : x) v = d(rng);
    x[2500] = std::numeric_limits<float>::infinity();
    x[4100] = std::numeric_limits<float>::quiet_NaN();
    audio::SpectrogramOptions o;
    o.n_fft = 512;
    o.hop = 128;
    const std::size_t bins = 257, mels = 40;
    const auto bank = audio::mel_filterbank(16000, o.n_fft, mels, 0, 8000, audio::MelScale::slaney, true);
    const auto power = audio::spectrogram<float>(x, o, {}, 0);
    const auto mel = audio::spectrogram<float>(x, o, bank, mels);
    const std::size_t frames = power.size() / bins;
    ASSERT_EQ(mel.size(), frames * mels);
    std::size_t nonfinite_frames = 0;
    for (std::size_t t = 0; t < frames; ++t) {
        bool finite = true;
        for (std::size_t k = 0; k < bins; ++k) finite = finite && std::isfinite(power[t * bins + k]);
        nonfinite_frames += finite ? 0 : 1;
        for (std::size_t f = 0; f < mels; ++f) {
            double acc = 0.0;
            for (std::size_t k = 0; k < bins; ++k) acc += bank[f * bins + k] * static_cast<double>(power[t * bins + k]);
            const float expected = static_cast<float>(acc);
            const float got = mel[t * mels + f];
            if (std::isnan(expected)) {
                ASSERT_TRUE(std::isnan(got)) << t << " " << f;
            } else {
                ASSERT_EQ(std::bit_cast<std::uint32_t>(got), std::bit_cast<std::uint32_t>(expected)) << t << " " << f;
            }
        }
    }
    EXPECT_GE(nonfinite_frames, 2u);  // the non-finite path was exercised
}

// The plan forms reuse a workspace and give exactly the bits of the
// allocating functions, for every option combination used by the library.
TEST(Audio, PlansMatchAllocatingFunctionsExactly) {
    std::mt19937 rng(4);
    std::normal_distribution<double> d;
    for (std::size_t length : {1u, 300u, 4001u}) {
        std::vector<float> x(length);
        for (float& v : x) v = static_cast<float>(d(rng));
        for (auto [n_fft, hop, center] : {std::tuple{256u, 64u, true}, std::tuple{400u, 160u, false},
                                          std::tuple{64u, 100u, true}}) {
            audio::SpectrogramOptions o;
            o.n_fft = n_fft;
            o.hop = hop;
            o.center = center;
            if (!center && length < n_fft) continue;
            for (std::size_t mels : {0u, 20u}) {
                const auto bank = mels ? audio::mel_filterbank(16000, n_fft, mels, 0, 8000, audio::MelScale::slaney, true)
                                       : std::vector<double>{};
                const auto expected = audio::spectrogram<float>(x, o, bank, mels);
                const audio::SpectrogramPlan<float> plan(o, bank, mels);
                ASSERT_EQ(plan.output_size(x.size()), expected.size());
                std::vector<float> got(expected.size(), -1.0f);
                AlignedVector<Complex<float>> ws(plan.workspace_size(x.size()));
                plan.execute(x, got, ws);
                plan.execute(x, got, ws);  // reused workspace: same result
                EXPECT_EQ(got, expected) << length << " " << n_fft << " " << mels;
                if (mels > 0 && !expected.empty()) {
                    const std::size_t frames = expected.size() / mels;
                    const auto cc = audio::cepstral_coefficients<float>(expected, mels, 13, 80.0);
                    const audio::CepstralPlan<float> cplan(mels, 13, 80.0);
                    std::vector<float> cgot(frames * 13);
                    AlignedVector<Complex<float>> cws(cplan.workspace_size(frames));
                    cplan.execute(expected, cgot, cws);
                    EXPECT_EQ(cgot, cc);
                    EXPECT_THROW(cplan.execute(expected, cgot, std::span<Complex<float>>(cws).first(cws.size() - 1)),
                                 std::invalid_argument);
                }
                if (!ws.empty()) {
                    EXPECT_THROW(plan.execute(x, got, std::span<Complex<float>>(ws).first(ws.size() - 1)),
                                 std::invalid_argument);
                }
            }
        }
    }
    for (std::size_t n : {1u, 2u, 13u, 40u, 128u, 97u}) {
        const DctPlan<double> dct(n);
        std::vector<double> in(n), a(n), b(n);
        for (double& v : in) v = d(rng);
        AlignedVector<Complex<double>> ws(dct.workspace_size());
        dct.forward(in, a, Normalization::ortho);
        dct.forward(in, b, Normalization::ortho, ws);
        EXPECT_EQ(a, b) << n;
    }
}

// Audit H2: frame_count divided by the hop unchecked; the Python layer calls
// it before any plan validates the options, so hop 0 killed the process.
TEST(Audio, FrameCountRejectsZeroHopAndZeroLength) {
    audio::SpectrogramOptions o;
    o.n_fft = 16;
    o.hop = 0;
    EXPECT_THROW(static_cast<void>(audio::frame_count(100, o)), std::invalid_argument);
    o.hop = 4;
    o.n_fft = 0;
    EXPECT_THROW(static_cast<void>(audio::frame_count(100, o)), std::invalid_argument);
    o.n_fft = 16;
    o.center = false;
    EXPECT_EQ(audio::frame_count(100, o), 1u + (100u - 16u) / 4u);
    EXPECT_EQ(audio::frame_count(15, o), 0u);
}

TEST(Audio, YinFindsFundamentalOfHarmonicSignal) {
    const double fs = 16000;
    for (double f0 : {82.4, 110.0, 220.0, 441.3, 700.0}) {
        std::vector<double> x(8000, 0.0), h(8000);
        for (int k = 1; k <= 10 && k * f0 < fs / 2; ++k) {
            generate::sine<double>(h, k * f0, fs, 1.0 / k);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] += h[i];
        }
        const auto track = audio::yin(x, fs, 60.0, 1000.0, 1024, 512);
        ASSERT_FALSE(track.f0.empty());
        for (double f : track.f0) EXPECT_NEAR(f, f0, 1e-3 * f0) << "f0=" << f0;
    }
}

TEST(Audio, YinMarksNoiseUnvoiced) {
    std::vector<double> x(8000);
    generate::white_noise<double>(x, 3);
    const auto track = audio::yin(x, 16000.0, 60.0, 1000.0, 1024, 512);
    ASSERT_FALSE(track.f0.empty());   // the loop below passed vacuously on an empty track
    for (double f : track.f0) EXPECT_TRUE(std::isnan(f));
}

// Alternating 0.25 s of tone + noise and 0.25 s of noise only, 30 dB apart.
TEST(Audio, VoiceActivityFindsBursts) {
    const double fs = 16000;
    std::vector<double> x(4 * 8000), tone(x.size()), noise(x.size());
    generate::sine<double>(tone, 300.0, fs);
    generate::white_noise<double>(noise, 5, 0.01);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = noise[i] + ((i / 4000) % 2 == 1 ? 0.3 * tone[i] : 0.0);
    const std::size_t frame = 400, hop = 160;
    const auto active = audio::voice_activity(x, frame, hop, 12.0, 0.1, 0);
    std::size_t errors = 0;
    for (std::size_t t = 0; t < active.size(); ++t) {
        const std::size_t first = t * hop, last = first + frame - 1;
        if ((first / 4000) != (last / 4000)) continue;  // frame straddles a boundary
        errors += active[t] != ((first / 4000) % 2 == 1);
    }
    EXPECT_EQ(errors, 0u);
}

// ---------------------------------------------------------------- resampling

// The streaming resampler must produce upfirdn(h, x, up, down) exactly (same
// operations up to summation order; compared with a direct evaluation in double).
TEST(Resample, StreamingMatchesUpfirdnAndIsBlockInvariant) {
    for (auto [up, down] : {std::pair{3u, 2u}, {1u, 4u}, {160u, 147u}, {2u, 1u}}) {
        const auto h = resample_filter(up, down);
        std::vector<double> x(3000);
        generate::white_noise<double>(x, up * 1000 + down);
        PolyphaseResampler<double> whole(up, down, h), blocks(up, down, h);
        std::vector<double> a(whole.max_output(x.size()));
        a.resize(whole.process(x, a));
        std::vector<double> b;
        std::mt19937_64 rng(1);
        for (std::size_t pos = 0; pos < x.size();) {
            const std::size_t len = std::min<std::size_t>(rng() % 200, x.size() - pos);
            std::vector<double> chunk(blocks.max_output(len));
            chunk.resize(blocks.process(std::span<const double>(x.data() + pos, len), chunk));
            b.insert(b.end(), chunk.begin(), chunk.end());
            pos += len;
        }
        EXPECT_EQ(a, b);
        // upfirdn: y[i] = sum_k h[k] u[i*down - k], u zero-stuffed.
        double err = 0, ref_norm = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            double ref = 0;
            const std::size_t p = i * down;
            for (std::size_t k = p % up; k < h.size() && k <= p; k += up) ref += h[k] * x[(p - k) / up];
            err = std::max(err, std::abs(a[i] - ref));
            ref_norm = std::max(ref_norm, std::abs(ref));
        }
        // Same products, different summation order: gamma_(taps/up) of the l1 mass.
        double l1 = 0;
        for (double v : h) l1 += std::abs(v);
        EXPECT_LE(err, test::gamma(static_cast<double>(h.size()) / up + 1, test::unit_roundoff<double>()) * l1 * 4.0)
            << up << "/" << down;
    }
}

// SciPy's definition written out naively: upfirdn with the filter padded by
// n_pre_pad zeros, outputs n_pre_remove .. n_pre_remove + ceil(N up/down) - 1.
// Covers the whole output, including the tail where the filter leaves the
// signal.
TEST(Resample, PolyMatchesNaiveScipyDefinitionOverTheWholeOutput) {
    for (auto [up, down] : {std::pair{3u, 2u}, {1u, 4u}, {147u, 160u}, {2u, 1u}, {5u, 3u}}) {
        std::vector<double> x(701);
        generate::white_noise<double>(x, up * 31 + down);
        const auto y = resample_poly<double>(x, up, down);
        const auto h0 = resample_filter(up, down);
        const std::size_t half_len = (h0.size() - 1) / 2;
        const std::size_t pre_pad = down - half_len % down;
        const std::size_t pre_remove = (half_len + pre_pad) / down;
        const std::size_t n_out = (x.size() * up + down - 1) / down;
        ASSERT_EQ(y.size(), n_out);
        double l1 = 0;
        for (double v : h0) l1 += std::abs(v);
        double err = 0;
        for (std::size_t o = 0; o < n_out; ++o) {
            const std::size_t p = (o + pre_remove) * down;
            double ref = 0;
            for (std::size_t k = pre_pad; k < pre_pad + h0.size() && k <= p; ++k) {
                if ((p - k) % up != 0 || (p - k) / up >= x.size()) continue;
                ref += h0[k - pre_pad] * x[(p - k) / up];
            }
            err = std::max(err, std::abs(y[o] - ref));
        }
        EXPECT_LE(err, test::gamma(static_cast<double>(h0.size()) / up + 4, test::unit_roundoff<double>()) * l1 * 4.0)
            << up << "/" << down;
    }
}

// ---------------------------------------------------------------- adaptive

template <typename F>
double identify_system(F& filter, std::size_t taps, std::size_t n, std::uint64_t seed, std::vector<double>* weights = nullptr) {
    std::vector<double> h(taps), x(n), d(n), y(n), e(n);
    generate::white_noise<double>(h, seed);
    generate::white_noise<double>(x, seed + 1);
    FirFilter<double> plant(h);
    plant.process(x, d);
    filter.process(x, d, y, e);
    double misalignment = 0, norm = 0;
    const auto w = filter.weights();
    for (std::size_t i = 0; i < taps; ++i) {
        misalignment += (w[i] - h[i]) * (w[i] - h[i]);
        norm += h[i] * h[i];
    }
    if (weights) weights->assign(w.begin(), w.end());
    return 10 * std::log10(misalignment / norm);
}

// Noise-free system identification: every algorithm must converge to the
// plant. Thresholds: well inside each algorithm's expected convergence for
// this length (LMS slowest, RLS fastest).
TEST(Adaptive, FiltersIdentifyAnUnknownSystem) {
    adaptive::LmsFilter<double> lms(16, 0.02);
    adaptive::NlmsFilter<double> nlms(16, 0.5);
    adaptive::RlsFilter<double> rls(16, 1.0, 1e-3);
    EXPECT_LT(identify_system(lms, 16, 20000, 1), -100.0);
    EXPECT_LT(identify_system(nlms, 16, 5000, 1), -100.0);
    EXPECT_LT(identify_system(rls, 16, 200, 1), -100.0);
}

// Phase 9.1 audit H3: the anti-windup bound on trace(P) was absolute
// (1e6 K / delta), while the steady-state trace is about K (1 - lambda) /
// rms^2, so a quiet input never converged (-4 dB at RMS 1e-6). The plant
// and the input are scaled together; the misalignment must not depend on
// the scale. The initialisation P = I/delta biases the weights by about
// delta lambda^n / E (E the weighted input energy), so lambda = 0.99 keeps
// that bias below 1e-16 after 6000 samples even at RMS 1e-6 with delta = 1;
// a larger lambda would make the textbook recursion itself miss the
// thresholds. Thresholds: float32 RLS reaches about -120 dB at unit level
// (measured), double far below -200 dB.
template <typename T>
double rls_misalignment_db(double rms, double lambda, double delta) {
    const std::size_t taps = 8, n = 6000;
    std::vector<T> h(taps), x(n), d(n), y(n), e(n);
    generate::white_noise<T>(h, 21);
    generate::white_noise<T>(x, 22);
    for (T& v : x) v = static_cast<T>(static_cast<double>(v) * rms);
    FirFilter<T> plant(h);
    plant.process(x, d);
    adaptive::RlsFilter<T> rls(taps, lambda, delta);
    rls.process(x, d, y, e);
    double misalignment = 0, norm = 0;
    const auto w = rls.weights();
    for (std::size_t i = 0; i < taps; ++i) {
        const double diff = static_cast<double>(w[i]) - static_cast<double>(h[i]);
        misalignment += diff * diff;
        norm += static_cast<double>(h[i]) * static_cast<double>(h[i]);
    }
    return 10 * std::log10(misalignment / norm);
}

TEST(Adaptive, RlsConvergesForQuietInputs) {
    for (double rms : {1.0, 1e-3, 1e-6}) {
        for (auto [lambda, delta] : {std::pair{0.99, 1e-2}, std::pair{0.99, 1.0}, std::pair{0.98, 1e-2}}) {
            EXPECT_LT(rls_misalignment_db<float>(rms, lambda, delta), -80.0) << rms << " " << lambda << " " << delta;
            EXPECT_LT(rls_misalignment_db<double>(rms, lambda, delta), -200.0) << rms << " " << lambda << " " << delta;
        }
    }
    EXPECT_LT(rls_misalignment_db<double>(1e-8, 0.99, 1e-2), -200.0);
}

// Acoustic echo cancellation: far-end white noise x, echo path of 128 taps
// decaying exponentially, near-end silent (single talk). The NLMS echo
// canceller's echo-return-loss enhancement over the last second must exceed
// 30 dB.
TEST(Adaptive, EchoCancellerReachesThirtyDbErle) {
    const std::size_t n = 48000, taps = 128;
    std::vector<double> path(taps), x(n), echo(n), y(n), e(n);
    generate::white_noise<double>(path, 9);
    for (std::size_t i = 0; i < taps; ++i) path[i] *= std::exp(-static_cast<double>(i) / 30.0);
    generate::white_noise<double>(x, 10);
    FirFilter<double> room(path);
    room.process(x, echo);
    adaptive::NlmsFilter<double> aec(taps, 0.5);
    aec.process(x, echo, y, e);
    double pe = 0, pr = 0;
    for (std::size_t i = n - 16000; i < n; ++i) {
        pe += echo[i] * echo[i];
        pr += e[i] * e[i];
    }
    EXPECT_GT(10 * std::log10(pe / pr), 30.0);
}

// Constant-velocity tracking with position measurements. With exact model
// and known noise, the steady-state RMS position error must be below the
// measurement noise (the filter averages), and the innovation variance must
// match H P H^T + R (consistency), within statistical tolerance.
// Phase 9.1 audit M16: the matrices are public vectors indexed by the
// dimensions given at construction; a wrongly sized one was read past its end.
TEST(Adaptive, KalmanRejectsWronglySizedMatrices) {
    using M = std::vector<double> adaptive::KalmanFilter::*;
    for (M member : {&adaptive::KalmanFilter::F, &adaptive::KalmanFilter::H, &adaptive::KalmanFilter::Q,
                     &adaptive::KalmanFilter::R, &adaptive::KalmanFilter::x, &adaptive::KalmanFilter::P}) {
        adaptive::KalmanFilter kf(3, 2);
        (kf.*member).assign(1, 1.0);
        EXPECT_THROW(kf.predict(), std::invalid_argument);
        const std::vector<double> z{0.0, 0.0};
        EXPECT_THROW(static_cast<void>(kf.update(z)), std::invalid_argument);
    }
    adaptive::KalmanFilter kf(3, 2);
    kf.H.assign(6, 0.0);
    kf.R.assign(4, 0.0);
    kf.R[0] = kf.R[3] = 1.0;
    kf.predict();
    const std::vector<double> z{0.0, 0.0};
    EXPECT_NO_THROW(static_cast<void>(kf.update(z)));
}

TEST(Adaptive, KalmanTracksConstantVelocity) {
    adaptive::KalmanFilter kf(2, 1);
    const double dt = 0.1, q = 1e-4, r = 0.25;
    kf.F = {1, dt, 0, 1};
    kf.H = {1, 0};
    kf.Q = {q * dt * dt * dt / 3, q * dt * dt / 2, q * dt * dt / 2, q * dt};
    kf.R = {r};
    kf.P = {10, 0, 0, 10};
    std::mt19937_64 rng(4);
    std::normal_distribution<double> meas(0.0, std::sqrt(r));
    double pos = 0, vel = 1.5, se = 0, sm = 0, innov2 = 0, predicted = 0;
    const int steps = 5000;
    for (int k = 0; k < steps; ++k) {
        pos += vel * dt;
        const double z = pos + meas(rng);
        kf.predict();
        const double s = kf.P[0] + r;  // H P H^T + R before the update
        const auto innovation = kf.update(std::vector<double>{z});
        if (k >= 1000) {
            se += (kf.x[0] - pos) * (kf.x[0] - pos);
            sm += (z - pos) * (z - pos);
            innov2 += innovation[0] * innovation[0];
            predicted += s;
        }
    }
    EXPECT_LT(se, 0.25 * sm);
    EXPECT_NEAR(innov2 / predicted, 1.0, 0.1);  // 4000 samples: SE of the ratio ~ sqrt(2/4000) = 0.022
    EXPECT_NEAR(kf.x[1], vel, 0.05);
}

// The Toeplitz (Levinson) solution of the Wiener normal equations against a
// Gaussian-elimination solve of the same equations (built from the same
// biased correlation estimates): R is well conditioned for white input, so
// the two agree to rounding. Against the true plant they agree only up to the
// edge effect of the biased estimates, O(taps/N) = 2.5e-4 here (tolerance 1e-3).
TEST(Adaptive, LevinsonAndWienerSolveTheNormalEquations) {
    const std::size_t n = 20000, taps = 5;
    std::vector<double> x(n), d(n), h{0.5, -0.3, 0.2, 0.1, -0.05};
    generate::white_noise<double>(x, 2);
    FirFilter<double> sys(h);
    sys.process(x, d);
    const auto w = adaptive::wiener_fir(x, d, taps);
    auto corr = [&](const std::vector<double>& a, const std::vector<double>& b, std::size_t k) {
        double acc = 0;
        for (std::size_t i = 0; i + k < n; ++i) acc += a[i + k] * b[i];
        return acc / static_cast<double>(n);
    };
    std::vector<std::vector<double>> m(taps, std::vector<double>(taps + 1));
    for (std::size_t i = 0; i < taps; ++i) {
        for (std::size_t j = 0; j < taps; ++j) m[i][j] = corr(x, x, i > j ? i - j : j - i);
        m[i][taps] = corr(d, x, i);
    }
    for (std::size_t c = 0; c < taps; ++c)  // Gaussian elimination (SPD: no pivoting needed)
        for (std::size_t r = c + 1; r < taps; ++r) {
            const double f = m[r][c] / m[c][c];
            for (std::size_t k = c; k <= taps; ++k) m[r][k] -= f * m[c][k];
        }
    std::vector<double> direct(taps);
    for (std::size_t r = taps; r-- > 0;) {
        double v = m[r][taps];
        for (std::size_t k = r + 1; k < taps; ++k) v -= m[r][k] * direct[k];
        direct[r] = v / m[r][r];
    }
    for (std::size_t i = 0; i < taps; ++i) {
        EXPECT_NEAR(w[i], direct[i], 1e-12);
        EXPECT_NEAR(w[i], h[i], 1e-3);
    }
    // AR(2) process x[n] = 1.3 x[n-1] - 0.6 x[n-2] + e: LPC recovers a = [1, -1.3, 0.6].
    std::vector<double> e(200000), ar(200000);
    generate::white_noise<double>(e, 3);
    for (std::size_t i = 0; i < ar.size(); ++i) ar[i] = e[i] + (i > 0 ? 1.3 * ar[i - 1] : 0) - (i > 1 ? 0.6 * ar[i - 2] : 0);
    const auto res = adaptive::lpc(ar, 2);
    EXPECT_NEAR(res.a[1], -1.3, 0.01);  // estimation error ~ 1/sqrt(N) = 0.002
    EXPECT_NEAR(res.a[2], 0.6, 0.01);
    EXPECT_NEAR(res.error, 1.0, 0.02);
}

}  // namespace
}  // namespace mddsp

namespace mddsp {
namespace {

// For the optimal gain the Joseph-form covariance equals the textbook form
// P - P H^T S^-1 H P. One update with a 2-state, 2-measurement model, checked
// against that closed form evaluated directly (2x2 inverse); agreement to rounding.
TEST(Adaptive, KalmanUpdateMatchesClosedForm) {
    adaptive::KalmanFilter kf(2, 2);
    kf.P = {2.0, 0.3, 0.3, 1.0};
    kf.H = {1.0, 0.5, 0.0, 1.0};
    kf.R = {0.5, 0.1, 0.1, 0.4};
    const std::vector<double> p = kf.P, h = kf.H, r = kf.R;
    kf.update(std::vector<double>{1.0, -1.0});
    // S = H P H^T + R, then P - (P H^T) S^-1 (H P).
    double hp[4], s[4], pht[4];
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) {
            hp[i * 2 + j] = h[i * 2] * p[j] + h[i * 2 + 1] * p[2 + j];
            pht[i * 2 + j] = p[i * 2] * h[j * 2] + p[i * 2 + 1] * h[j * 2 + 1];
        }
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) s[i * 2 + j] = hp[i * 2] * h[j * 2] + hp[i * 2 + 1] * h[j * 2 + 1] + r[i * 2 + j];
    const double det = s[0] * s[3] - s[1] * s[2];
    const double si[4] = {s[3] / det, -s[1] / det, -s[2] / det, s[0] / det};
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) {
            double v = p[i * 2 + j];
            for (std::size_t a = 0; a < 2; ++a)
                for (std::size_t b = 0; b < 2; ++b) v -= pht[i * 2 + a] * si[a * 2 + b] * hp[b * 2 + j];
            EXPECT_NEAR(kf.P[static_cast<std::size_t>(i * 2 + j)], v, 1e-14) << i << "," << j;
        }
}

}  // namespace
}  // namespace mddsp
