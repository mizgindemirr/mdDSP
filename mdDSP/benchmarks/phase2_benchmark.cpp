// Phase 2 measurements:
//   twiddles    per-element unit_root() vs generate_unit_roots() (octant table)
//   rfft        RealFftPlan::forward vs FftPlan::execute on the same real data
//   convolve    direct vs FFT convolution over a grid of lengths, and the
//               method chosen by the `automatic` cost model
//   filters     FIR / SOS streaming throughput
// Each figure is the median per-call time over --samples batches of at least
// --min-batch-ms, after a warm-up batch.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "mddsp/mddsp.hpp"
#include "transforms/transform_common.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using namespace mddsp;

int g_samples = 15;
double g_min_batch_ms = 2.0;
volatile double g_sink = 0;

template <typename Call>
double time_batch(const Call& call, std::size_t reps) {
    const auto start = Clock::now();
    for (std::size_t r = 0; r < reps; ++r) call();
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

/// Median per-call time in ns.
template <typename Call>
double median_ns(const Call& call) {
    std::size_t reps = 1;
    while (time_batch(call, reps) < g_min_batch_ms * 1e6 && reps < (std::size_t{1} << 30)) reps *= 2;
    time_batch(call, reps);
    std::vector<double> t;
    for (int s = 0; s < g_samples; ++s) t.push_back(time_batch(call, reps) / static_cast<double>(reps));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

template <Real T>
AlignedVector<T> noise(std::size_t n) {
    std::mt19937_64 rng(n);
    std::uniform_real_distribution<double> d(-1, 1);
    AlignedVector<T> x(n);
    for (auto& v : x) v = static_cast<T>(d(rng));
    return x;
}

void twiddles() {
    std::printf("\n## twiddle generation (n/2 roots, double)\n%10s %14s %14s %8s\n", "n", "per-element", "octant table",
                "speed-up");
    for (int lg = 6; lg <= 22; lg += 2) {
        const std::size_t n = std::size_t{1} << lg;
        std::vector<std::complex<double>> out(n / 2);
        const double a = median_ns([&] {
            for (std::size_t k = 0; k < n / 2; ++k) out[k] = detail::unit_root(k, n);
            g_sink = g_sink + out[n / 3].real();
        });
        const double b = median_ns([&] {
            detail::generate_unit_roots(n, n / 2, [&](std::size_t k, std::complex<double> w) { out[k] = w; });
            g_sink = g_sink + out[n / 3].real();
        });
        std::printf("%10zu %12.1f us %12.1f us %7.2fx\n", n, a / 1e3, b / 1e3, a / b);
    }
}

template <Real T>
void real_fft(const char* name) {
    std::printf("\n## real vs complex FFT, %s\n%10s %14s %14s %8s\n", name, "n", "complex FFT", "real FFT", "ratio");
    for (int lg = 4; lg <= 20; lg += 2) {
        const std::size_t n = std::size_t{1} << lg;
        const auto x = noise<T>(n);
        AlignedVector<Complex<T>> xc(n), yc(n), yr(n / 2 + 1);
        for (std::size_t i = 0; i < n; ++i) xc[i] = x[i];
        const FftPlan<T> cplan(n);
        const RealFftPlan<T> rplan(n);
        const double tc = median_ns([&] { cplan.execute(xc, yc, Direction::forward); });
        const double tr = median_ns([&] { rplan.forward(x, yr); });
        std::printf("%10zu %12.2f us %12.2f us %7.2f\n", n, tc / 1e3, tr / 1e3, tr / tc);
    }
}

void convolution() {
    std::printf("\n## convolution (double): direct vs FFT, and the automatic choice\n");
    std::printf("%7s %7s %13s %13s %8s %10s %8s\n", "na", "nb", "direct", "fft", "faster", "automatic", "regret");
    const std::size_t lengths_a[] = {16, 64, 256, 1024, 4096, 16384, 65536};
    const std::size_t lengths_b[] = {4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536};
    double worst_regret = 1.0;
    for (std::size_t na : lengths_a) {
        for (std::size_t nb : lengths_b) {
            if (nb > na) continue;
            const auto a = noise<double>(na);
            const auto b = noise<double>(nb + 1);
            std::vector<double> out(na + nb - 1);
            const std::span<const double> sb(b.data(), nb);
            const double td = na * nb > (std::size_t{1} << 31)
                                  ? INFINITY
                                  : median_ns([&] { convolve<double>(a, sb, out, ConvolutionMethod::direct); });
            const double tf = median_ns([&] { convolve<double>(a, sb, out, ConvolutionMethod::fft); });
            const bool auto_fft = choose_convolution_method(na, nb) == ConvolutionMethod::fft;
            const double chosen = auto_fft ? tf : td;
            const double regret = chosen / std::min(td, tf);
            worst_regret = std::max(worst_regret, regret);
            std::printf("%7zu %7zu %11.2f us %11.2f us %8s %10s %7.2fx\n", na, nb, td / 1e3, tf / 1e3,
                        td <= tf ? "direct" : "fft", auto_fft ? "fft" : "direct", regret);
        }
    }
    std::printf("worst regret of the automatic choice: %.2fx\n", worst_regret);
}

template <Real T>
void filters(const char* name) {
    std::printf("\n## filter throughput, %s (block of 65536 samples)\n", name);
    const std::size_t n = 65536;
    const auto x = noise<T>(n);
    AlignedVector<T> y(n);
    for (std::size_t taps : {8u, 32u, 128u, 512u}) {
        const auto h = noise<T>(taps);
        FirFilter<T> f(h);
        const double t = median_ns([&] { f.process(x, y); });
        std::printf("FIR %4zu taps     %8.3f ns/sample  %8.1f Msamples/s\n", taps, t / n, n / t * 1e3);
    }
    for (int order : {2, 4, 8, 16}) {
        const auto sos_d = design::iir_sos({design::IirFamily::elliptic, order, design::Response::lowpass, {0.2}, 2.0, 0.5, 60});
        std::vector<T> flat;
        for (const auto& s : sos_d)
            for (double v : s) flat.push_back(static_cast<T>(v));
        SosFilter<T> f(flat);
        const double t = median_ns([&] { f.process(x, y); });
        std::printf("SOS %2zu sections   %8.3f ns/sample  %8.1f Msamples/s\n", sos_d.size(), t / n, n / t * 1e3);
    }
}

/// Time per point of the out-of-place iterative FFT for N = 2^11..2^15,
/// measured in alternating rounds (each round times every size once), so that
/// changes in machine conditions affect all sizes alike. Minimum over rounds.
template <Real T>
void fft_step(const char* name) {
    std::printf("\n## FFT time per point around N = 2^13, %s (interleaved rounds, min and median)\n", name);
    constexpr int lo = 11, hi = 15, rounds = 41;
    std::vector<std::vector<double>> per_point(hi - lo + 1);
    std::vector<FftPlan<T>> plans;
    std::vector<AlignedVector<Complex<T>>> in, out;
    std::vector<std::size_t> reps;
    for (int lg = lo; lg <= hi; ++lg) {
        const std::size_t n = std::size_t{1} << lg;
        plans.emplace_back(n);
        AlignedVector<Complex<T>> x(n);
        const auto r = noise<T>(2 * n);
        for (std::size_t i = 0; i < n; ++i) x[i] = {r[2 * i], r[2 * i + 1]};
        in.push_back(std::move(x));
        out.emplace_back(n);
        std::size_t k = 1;
        while (time_batch([&] { plans.back().execute(in.back(), out.back(), Direction::forward); }, k) < 2e6) k *= 2;
        reps.push_back(k);
    }
    for (int round = 0; round < rounds; ++round) {
        for (int i = 0; i <= hi - lo; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            const double t = time_batch([&] { plans[idx].execute(in[idx], out[idx], Direction::forward); }, reps[idx]);
            per_point[idx].push_back(t / static_cast<double>(reps[idx]) / static_cast<double>(std::size_t{1} << (lo + i)));
        }
    }
    for (int i = 0; i <= hi - lo; ++i) {
        auto v = per_point[static_cast<std::size_t>(i)];
        std::sort(v.begin(), v.end());
        std::printf("N = 2^%d   min %6.2f ns/point   median %6.2f ns/point\n", lo + i, v.front(), v[v.size() / 2]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> sections;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--samples" && i + 1 < argc) g_samples = std::atoi(argv[++i]);
        else if (a == "--min-batch-ms" && i + 1 < argc) g_min_batch_ms = std::atof(argv[++i]);
        else sections.push_back(a);
    }
    if (sections.empty()) sections = {"twiddles", "rfft", "convolve", "filters"};
    std::printf("# build: %s, flags: %s; %d batches of >= %.1f ms\n", MDDSP_BENCH_BUILD_TYPE, MDDSP_BENCH_FLAGS,
                g_samples, g_min_batch_ms);
    for (const auto& s : sections) {
        if (s == "twiddles") twiddles();
        if (s == "rfft") { real_fft<float>("float32"); real_fft<double>("float64"); }
        if (s == "convolve") convolution();
        if (s == "filters") { filters<float>("float32"); filters<double>("float64"); }
        if (s == "fft-step") { fft_step<float>("float32"); fft_step<double>("float64"); }
    }
    std::printf("# sink (ignore): %g\n", static_cast<double>(g_sink));
    return 0;
}
