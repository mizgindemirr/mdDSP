// Designs an elliptic band-pass filter, applies it to a noisy two-tone signal
// in blocks of 256 samples (as an audio callback would), and compares the Welch
// power spectra before and after filtering.

#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <span>
#include <vector>

#include <mddsp/mddsp.hpp>

int main() {
    using namespace mddsp;
    constexpr double fs = 16000.0;
    constexpr std::size_t n = 1 << 16;

    // 1 kHz tone (in band), 5 kHz tone (out of band), white noise.
    std::mt19937_64 rng(1);
    std::normal_distribution<double> noise(0.0, 0.1);
    std::vector<float> x(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / fs;
        x[i] = static_cast<float>(std::sin(2 * std::numbers::pi * 1000 * t) +
                                  std::sin(2 * std::numbers::pi * 5000 * t) + noise(rng));
    }

    // Design in double precision, run in float32 (ADR-0008).
    const auto sections = design::iir_sos(
        {design::IirFamily::elliptic, 6, design::Response::bandpass, {700, 1500}, fs, 0.5, 60});
    std::vector<float> coefficients;
    for (const auto& s : sections)
        for (double v : s) coefficients.push_back(static_cast<float>(v));
    std::printf("designed %zu sections, stable: %s\n", sections.size(), analysis::is_stable(sections) ? "yes" : "no");

    // Streaming: state carries across blocks; output is identical to one call.
    SosFilter<float> filter(coefficients);
    std::vector<float> y(n);
    for (std::size_t pos = 0; pos < n; pos += 256) {
        filter.process(std::span<const float>(x.data() + pos, 256), std::span<float>(y.data() + pos, 256));
    }

    std::vector<float> window(1024);
    window::hann<float>(window, window::Symmetry::periodic);
    std::vector<float> before(513), after(513);
    spectral::welch<float>(x, window, 512, fs, spectral::Detrend::constant, spectral::Scaling::spectrum, before);
    spectral::welch<float>(y, window, 512, fs, spectral::Detrend::constant, spectral::Scaling::spectrum, after);
    const auto freqs = spectral::rfft_frequencies(1024, fs);
    for (double f : {1000.0, 5000.0}) {
        const auto k = static_cast<std::size_t>(f / fs * 1024);
        std::printf("%6.0f Hz: power before %.4f, after %.3g (%.1f dB)\n", freqs[k], before[k], after[k],
                    10 * std::log10(after[k] / before[k]));
    }
    return 0;
}
