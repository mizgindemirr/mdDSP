// Locates the frequencies of a two-tone signal with the FFT.
//
// A 1000 Hz tone and a weaker 3500 Hz tone, sampled at 16 kHz, are transformed
// with a 1024-point FFT. Both frequencies fall exactly on bins
// (bin spacing 16000/1024 = 15.625 Hz), so each tone appears as a single
// spectral line of height amplitude * N / 2.

#include <cmath>
#include <complex>
#include <cstdio>
#include <numbers>
#include <vector>

#include <mddsp/mddsp.hpp>

int main() {
    constexpr std::size_t n = 1024;
    constexpr double sample_rate = 16000.0;

    std::vector<std::complex<double>> x(n), spectrum(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / sample_rate;
        x[i] = std::sin(2 * std::numbers::pi * 1000.0 * t) + 0.25 * std::sin(2 * std::numbers::pi * 3500.0 * t);
    }

    const mddsp::FftPlan<double> plan(n);
    plan.execute(x, spectrum, mddsp::Direction::forward);

    std::printf("bin   frequency [Hz]   |X| / (N/2)\n");
    for (std::size_t k = 0; k < n / 2; ++k) {
        const double magnitude = std::abs(spectrum[k]) / (n / 2.0);
        if (magnitude > 1e-6) {
            std::printf("%3zu   %14.3f   %.12f\n", k, static_cast<double>(k) * sample_rate / n, magnitude);
        }
    }
    return 0;
}
