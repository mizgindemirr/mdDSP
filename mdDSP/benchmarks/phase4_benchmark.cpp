// Phase 4 measurements:
//   decompose  share of the out-of-place radix-2 FFT spent in the bit-reversal
//              gather versus the butterfly passes (gather timed separately with
//              the same loop)
//   kernels    scalar versus SIMD butterfly kernels (same plan, forced kernel)
//   threads    batched transforms and single large transforms versus threads
// Figures: minimum per-call time over 15 batches of >= 2 ms.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "mddsp/mddsp.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using namespace mddsp;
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
    for (int s = 0; s < 15; ++s) best = std::min(best, batch(reps) / static_cast<double>(reps));
    return best;
}

template <Real T>
AlignedVector<Complex<T>> signal(std::size_t n) {
    std::vector<double> r(2 * n);
    generate::white_noise<double>(r, n);
    AlignedVector<Complex<T>> x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = {static_cast<T>(r[2 * i]), static_cast<T>(r[2 * i + 1])};
    return x;
}

template <Real T>
void decompose(const char* name) {
    std::printf("\n## radix-2 FFT time split, %s (ns per point)\n%9s %10s %10s %10s %9s\n", name, "N", "total",
                "gather", "butterfly", "gather %");
    for (int lg = 8; lg <= 22; lg += 2) {
        const std::size_t n = std::size_t{1} << lg;
        const auto x = signal<T>(n);
        AlignedVector<Complex<T>> y(n);
        std::vector<std::uint32_t> rev(n, 0);
        for (std::size_t i = 1; i < n; ++i) rev[i] = (rev[i >> 1] >> 1) | static_cast<std::uint32_t>((i & 1u) << (lg - 1));
        const FftPlan<T> plan(n);
        const double total = best_ns([&] { plan.execute(x, y, Direction::forward); });
        const double gather = best_ns([&] {
            for (std::size_t i = 0; i < n; ++i) y[i] = x[rev[i]];
        });
        g_sink = g_sink + y[n / 3].real();
        const double nd = static_cast<double>(n);
        std::printf("%9zu %10.2f %10.2f %10.2f %8.1f%%\n", n, total / nd, gather / nd, (total - gather) / nd,
                    100.0 * gather / total);
    }
}

template <Real T>
void kernels(const char* name) {
    std::printf("\n## radix-2 FFT by kernel, %s (ns per point; speed-up over scalar)\n%9s %10s %10s %10s %8s %8s\n", name,
                "N", "scalar", "avx2", "avx512", "avx2 x", "avx512 x");
    for (int lg = 6; lg <= 22; lg += 2) {
        const std::size_t n = std::size_t{1} << lg;
        const auto x = signal<T>(n);
        AlignedVector<Complex<T>> y(n);
        double t[3] = {NAN, NAN, NAN};
        const SimdLevel levels[3] = {SimdLevel::scalar, SimdLevel::avx2, SimdLevel::avx512};
        for (int i = 0; i < 3; ++i) {
            if (!simd_supported(levels[i])) continue;
            const FftPlan<T> plan(n, FftTraversal::iterative, levels[i]);
            t[i] = best_ns([&] { plan.execute(x, y, Direction::forward); }) / static_cast<double>(n);
        }
        std::printf("%9zu %10.2f %10.2f %10.2f %8.2f %8.2f\n", n, t[0], t[1], t[2], t[0] / t[1], t[0] / t[2]);
    }
}

void threads() {
    const std::size_t counts[] = {1, 2, 4, 8, 12, 24};
    std::printf("\n## threads: single complex float64 FFT (ms) and speed-up over 1 thread\n%9s", "N");
    for (auto t : counts) std::printf(" %9zu", t);
    std::printf("\n");
    for (int lg = 16; lg <= 22; lg += 2) {
        const std::size_t n = std::size_t{1} << lg;
        const auto x = signal<double>(n);
        AlignedVector<Complex<double>> y(n);
        const FftPlan<double> plan(n);
        double base = 0;
        std::printf("%9zu", n);
        for (auto t : counts) {
            ThreadPool pool(t);
            const double ns = best_ns([&] { plan.execute(x, y, Direction::forward, Normalization::backward, pool); });
            if (t == 1) base = ns;
            std::printf(" %5.2f/%3.1fx", ns / 1e6, base / ns);
        }
        std::printf("\n");
    }
    std::printf("\n## threads: batch of 1024 rows x 1024 complex float32 (ms) and speed-up\n%9s", "rows");
    for (auto t : counts) std::printf(" %9zu", t);
    std::printf("\n");
    const std::size_t n = 1024, rows = 1024;
    const auto x = signal<float>(n * rows);
    AlignedVector<Complex<float>> y(n * rows);
    const FftPlan<float> plan(n);
    double base = 0;
    std::printf("%9zu", rows);
    for (auto t : counts) {
        ThreadPool pool(t);
        const double ns = best_ns([&] { plan.execute_batch(x, y, Direction::forward, Normalization::backward, pool); });
        if (t == 1) base = ns;
        std::printf(" %5.2f/%3.1fx", ns / 1e6, base / ns);
    }
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> sections(argv + 1, argv + argc);
    if (sections.empty()) sections = {"decompose"};
    std::printf("# build: %s, flags: %s\n", MDDSP_BENCH_BUILD_TYPE, MDDSP_BENCH_FLAGS);
    for (const auto& s : sections) {
        if (s == "decompose") {
            decompose<float>("float32");
            decompose<double>("float64");
        }
        if (s == "threads") threads();
        if (s == "kernels") {
            kernels<float>("float32");
            kernels<double>("float64");
        }
    }
    std::printf("# sink (ignore): %g\n", static_cast<double>(g_sink));
}
