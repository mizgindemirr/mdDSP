// Profiling measurements for the technical audit (docs/performance/audit-report.md):
//   mixed     mixed-radix FFT: plan construction, permutation (replicated gather)
//             and stages, per size; compared with the radix-2 size nearby
//   pipeline  DCT-II, analytic signal and resample_poly: total time vs plan
//             construction and inner FFT time
// Times: minimum over 9 batches of >= 2 ms.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "mddsp/mddsp.hpp"

namespace {

using namespace mddsp;
using Clock = std::chrono::steady_clock;
volatile double g_sink = 0;

template <typename Call>
double best_ns(const Call& call) {
    std::size_t reps = 1;
    auto batch = [&](std::size_t r) {
        const auto t0 = Clock::now();
        for (std::size_t i = 0; i < r; ++i) call();
        return std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    };
    while (batch(reps) < 2e6) reps *= 2;
    double best = INFINITY;
    for (int s = 0; s < 9; ++s) best = std::min(best, batch(reps) / static_cast<double>(reps));
    return best;
}

template <Real T>
std::vector<Complex<T>> csignal(std::size_t n) {
    std::vector<double> r(2 * n);
    generate::white_noise<double>(r, n);
    std::vector<Complex<T>> x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = {static_cast<T>(r[2 * i]), static_cast<T>(r[2 * i + 1])};
    return x;
}

// Digit-reversal gather table of a mixed-radix plan, rebuilt from the factors
// exactly as FftPlan does (src/transforms/fft.cpp), to time the permutation.
std::vector<std::uint32_t> digit_reversal(std::size_t n, const std::vector<std::uint32_t>& factors) {
    std::vector<std::uint32_t> table(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t rem = i, block = n, position = 0;
        for (std::uint32_t r : factors) {
            block /= r;
            position += (rem % r) * block;
            rem /= r;
        }
        table[position] = static_cast<std::uint32_t>(i);
    }
    return table;
}

void mixed_section() {
    std::printf("\n## mixed-radix FFT, complex double, out of place (ns per point; plan construction in us)\n"
                "%8s %-20s %8s %8s %8s %8s %10s %12s\n", "N", "factors", "total", "gather", "stages", "gather%",
                "ns/NlogN", "plan (us)");
    for (std::size_t n : {std::size_t{1000}, std::size_t{1024}, std::size_t{4096}, std::size_t{6000},
                          std::size_t{44100}, std::size_t{48000}, std::size_t{65536}, std::size_t{1000000},
                          std::size_t{1} << 20}) {
        const auto x = csignal<double>(n);
        std::vector<Complex<double>> y(n);
        const FftPlan<double> plan(n);
        std::string f;
        for (auto r : plan.factors()) f += std::to_string(r) + " ";
        if (plan.algorithm() == FftAlgorithm::radix2) f = "radix-2";
        const double total = best_ns([&] { plan.execute(x, y, Direction::forward); g_sink = g_sink + y[1].real(); });
        double gather = 0;
        if (plan.algorithm() == FftAlgorithm::mixed_radix) {
            const auto table = digit_reversal(n, plan.factors());
            gather = best_ns([&] {
                for (std::size_t i = 0; i < n; ++i) y[i] = x[table[i]];
                g_sink = g_sink + y[1].real();
            });
        }
        const double build = best_ns([&] { FftPlan<double> p(n); g_sink = g_sink + static_cast<double>(p.size()); });
        const double nd = static_cast<double>(n);
        std::printf("%8zu %-20s %8.2f %8.2f %8.2f %7.1f%% %10.3f %12.1f\n", n, f.c_str(), total / nd, gather / nd,
                    (total - gather) / nd, 100 * gather / total, total / (nd * std::log2(nd)), build / 1e3);
    }
}

void pipeline_section() {
    std::printf("\n## pipelines, float64, N = 48000 (us per call)\n");
    const std::size_t n = 48000;
    std::vector<double> x(n), y(n);
    generate::white_noise<double>(x, 5);
    const double dct_total = best_ns([&] { DctPlan<double> p(n); p.forward(x, y); g_sink = g_sink + y[3]; });
    const DctPlan<double> dplan(n);
    const double dct_exec = best_ns([&] { dplan.forward(x, y); g_sink = g_sink + y[3]; });
    const RealFftPlan<double> rplan(n);
    std::vector<Complex<double>> spec(rplan.spectrum_size());
    const double rfft = best_ns([&] { rplan.forward(x, spec); g_sink = g_sink + spec[3].real(); });
    std::printf("DCT-II: plan+execute %9.1f   execute %9.1f   inner real FFT %9.1f\n", dct_total / 1e3,
                dct_exec / 1e3, rfft / 1e3);
    std::vector<Complex<double>> z(n), zz(n);
    const double hil = best_ns([&] { analytic_signal<double>(x, z); g_sink = g_sink + z[3].real(); });
    const FftPlan<double> cplan(n);
    const double two_ffts = best_ns([&] {
        for (std::size_t i = 0; i < n; ++i) zz[i] = {x[i], 0.0};
        cplan.execute_inplace(zz, Direction::forward);
        cplan.execute_inplace(zz, Direction::inverse);
        g_sink = g_sink + zz[3].real();
    });
    const double cbuild = best_ns([&] { FftPlan<double> p(n); g_sink = g_sink + static_cast<double>(p.size()); });
    std::printf("analytic signal: total %9.1f   two complex FFTs (plan reused) %9.1f   plan construction %9.1f\n",
                hil / 1e3, two_ffts / 1e3, cbuild / 1e3);
    const std::pair<std::size_t, std::size_t> ratios[] = {{147, 160}, {160, 147}, {2, 1}, {1, 2}};
    for (auto [up, down] : ratios) {
        const double rs = best_ns([&] {
            auto r = resample_poly<double>(x, up, down);
            g_sink = g_sink + r[3];
        });
        const auto h = resample_filter(up, down);
        const std::size_t outputs = (n * up + down - 1) / down;
        std::printf("resample_poly %zu/%zu: %9.1f us, %zu outputs, filter %zu taps (%zu per phase), %.2f ns/output\n",
                    up, down, rs / 1e3, outputs, h.size(), (h.size() + up - 1) / up, rs / static_cast<double>(outputs));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("# build: %s, flags: %s\n", MDDSP_BENCH_BUILD_TYPE, MDDSP_BENCH_FLAGS);
    std::vector<std::string> sections(argv + 1, argv + argc);
    if (sections.empty()) sections = {"mixed", "pipeline"};
    for (const auto& s : sections) {
        if (s == "mixed") mixed_section();
        if (s == "pipeline") pipeline_section();
    }
}
