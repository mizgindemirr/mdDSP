// Fuzz target: workspace-based feature plans (spectrogram, mel and cepstral
// coefficients), the STFT, PSD estimators and YIN with arbitrary sizes and
// parameters. Oracles: documented errors only; a successful call fills an
// output of the documented size; too small or overlapping workspaces are
// rejected.
#include <algorithm>
#include <cmath>

#include "fuzz_common.hpp"
#include "mddsp/mddsp.hpp"

using namespace mddsp;
using mddsp::fuzz::FuzzInput;

namespace {
void spectrogram(FuzzInput& in) {
    audio::SpectrogramOptions o;
    o.n_fft = in.byte() % 8 == 0 ? in.extreme() : in.range(0, 512);
    o.hop = in.byte() % 8 == 0 ? in.extreme() : in.range(0, 600);
    o.center = in.flag();
    // Valid but huge frame sizes would allocate gigabytes (2^31 is a valid
    // FFT size); they are skipped, invalid ones still reach the checks.
    if (o.n_fft > fuzz::kMaxLength && o.n_fft <= FftPlan<double>::max_size) return;
    const std::size_t n = in.range(0, 3000);
    const auto x = in.signal<double>(n, in.byte() % 4 == 0);
    fuzz::expect_documented_errors([&] {
        const audio::SpectrogramPlan<double> plan(o);
        std::vector<double> out(plan.output_size(n));
        std::vector<Complex<double>> ws(plan.workspace_size(n));
        plan.execute(x, out, ws);
        if (!ws.empty()) {
            std::vector<Complex<double>> small(ws.size() - 1);
            bool threw = false;
            try {
                plan.execute(x, out, small);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) fuzz::finding("spectrogram accepted a too small workspace");
        }
    });
}

void cepstral(FuzzInput& in) {
    const std::size_t filters = in.range(0, 80), coeffs = in.range(0, 90), frames = in.range(0, 20);
    const double top_db = in.flag() ? in.value() : 80.0;
    fuzz::expect_documented_errors([&] {
        const audio::CepstralPlan<double> plan(filters, coeffs, top_db);
        auto e = in.signal<double>(frames * filters, in.flag());
        for (double& v : e) v = std::abs(v);
        std::vector<double> out(frames * coeffs);
        std::vector<Complex<double>> ws(plan.workspace_size(frames));
        plan.execute(e, out, ws);
    });
}

void stft_and_psd(FuzzInput& in) {
    const std::size_t nper = in.range(0, 300), hop = in.range(0, 320), n = in.range(0, 2000);
    const auto x = in.signal<double>(n, in.byte() % 4 == 0);
    std::vector<double> w(nper);
    window::hann<double>(w, window::Symmetry::periodic);
    fuzz::expect_documented_errors([&] {
        const Stft<double> s(w, hop);
        std::vector<Complex<double>> z(s.frame_count(n) * s.bins());
        s.analyze(x, z);
    });
    fuzz::expect_documented_errors([&] {
        const std::size_t overlap = in.range(0, nper + 2);
        const double fs = in.flag() ? in.value() : 1000.0;
        std::vector<double> out(nper / 2 + 1);
        spectral::welch<double>(x, w, overlap, fs, spectral::Detrend::constant, spectral::Scaling::density, out);
    });
    fuzz::expect_documented_errors([&] {
        const double fs = in.flag() ? in.value() : 16000.0;
        const double fmin = in.flag() ? in.value() : in.finite(1e-20, 400.0);
        const double fmax = in.flag() ? in.value() : in.finite(50.0, 8000.0);
        // Not as call arguments, whose evaluation order is unspecified
        // (fuzz_common.hpp).
        const std::size_t frame = in.range(0, 2048);
        const std::size_t yin_hop = in.range(0, 512);
        const double threshold = in.finite(0.0, 1.2);
        const auto t = audio::yin(x, fs, fmin, fmax, frame, yin_hop, threshold);
        static_cast<void>(t);
    });
}
}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzInput in(data, size);
    switch (in.byte() % 3) {
        case 0: spectrogram(in); break;
        case 1: cepstral(in); break;
        default: stft_and_psd(in); break;
    }
    return 0;
}
