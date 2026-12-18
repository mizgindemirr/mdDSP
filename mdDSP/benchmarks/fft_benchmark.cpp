// Timing and memory measurements for the Phase 1 transforms.
//
// For every (type, algorithm, N) the harness
//   1. builds the plan, recording its wall time and the heap bytes it allocates;
//   2. calibrates a repetition count so one timed batch lasts >= --min-batch-ms;
//   3. runs one untimed warm-up batch, then --samples timed batches;
//   4. reports min / median / p95 of the per-call time (batch time / reps) and
//      the number of heap allocations per call while executing (expected: zero
//      for FFT plans; the reference DFT allocates its root table on each call).
//
// The p95 here describes variation between batches, not the latency
// distribution of individual calls; per-call latency is measured by the
// streaming benchmarks (Phase 3).
//
// Usage: mddsp_fft_benchmark [--min-log2 K] [--max-log2 K] [--dft-max-log2 K]
//                              [--samples S] [--min-batch-ms T] [--csv FILE]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

#include "counter/alloc_counter.hpp"
#include "mddsp/mddsp.hpp"

// ---------------------------------------------------------------------------
// Heap accounting: tests/alloc/counter counts every global allocation in this
// process (replaced operator new/delete; sanitizer malloc hooks under
// ThreadSanitizer). The benchmark used to replace only the throwing
// allocation forms, and clashed with ThreadSanitizer's runtime (CI-014).

// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;
using namespace mddsp;

struct Options {
    int min_log2 = 1;
    int max_log2 = 22;
    int dft_max_log2 = 12;
    int samples = 31;
    double min_batch_ms = 2.0;
    std::string csv_path;
};

struct Result {
    std::string type;
    std::string algorithm;
    std::size_t n = 0;
    std::size_t reps = 0;
    double plan_us = 0;
    std::size_t plan_bytes = 0;
    double allocs_per_call = 0;
    double min_ns = 0;
    double median_ns = 0;
    double p95_ns = 0;
};

std::string cpu_name() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
    unsigned int regs[12] = {};
    for (unsigned int i = 0; i < 3; ++i) {
#if defined(_MSC_VER)
        int r[4];
        __cpuid(r, static_cast<int>(0x80000002u + i));
        std::memcpy(regs + 4 * i, r, sizeof r);
#else
        __get_cpuid(0x80000002u + i, &regs[4 * i], &regs[4 * i + 1], &regs[4 * i + 2], &regs[4 * i + 3]);
#endif
    }
    std::string name(reinterpret_cast<const char*>(regs), sizeof regs);
    name.erase(name.find_last_not_of(std::string(" \0", 2)) + 1);
    name.erase(0, name.find_first_not_of(' '));
    return name;
#else
    return "unknown (non-x86)";
#endif
}

std::string compiler_name() {
#if defined(__clang__)
    return "Clang " __clang_version__;
#elif defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_FULL_VER);
#elif defined(__GNUC__)
    return "GCC " __VERSION__;
#else
    return "unknown";
#endif
}

std::string os_name() {
#if defined(_WIN32)
    return "Windows";
#elif defined(__APPLE__)
    return "macOS";
#elif defined(__linux__)
    return "Linux";
#else
    return "unknown";
#endif
}

double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    const double pos = q * static_cast<double>(v.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = static_cast<std::size_t>(std::ceil(pos));
    return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

template <typename Call>
double time_batch(const Call& call, std::size_t reps) {
    const auto start = Clock::now();
    for (std::size_t r = 0; r < reps; ++r) call();
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

template <typename Call>
void measure(Result& res, const Options& opt, const Call& call) {
    std::size_t reps = 1;
    while (time_batch(call, reps) < opt.min_batch_ms * 1e6 && reps < (std::size_t{1} << 30)) reps *= 2;
    res.reps = reps;
    time_batch(call, reps);  // warm-up

    const std::size_t allocs_before = mddsp::alloc_counter::count();
    std::vector<double> per_call;
    per_call.reserve(static_cast<std::size_t>(opt.samples));
    const std::size_t allocs_reserve = mddsp::alloc_counter::count() - allocs_before;
    for (int s = 0; s < opt.samples; ++s) {
        per_call.push_back(time_batch(call, reps) / static_cast<double>(reps));
    }
    const std::size_t allocs = mddsp::alloc_counter::count() - allocs_before - allocs_reserve;
    res.allocs_per_call = static_cast<double>(allocs) / static_cast<double>(reps * static_cast<std::size_t>(opt.samples));
    res.min_ns = *std::min_element(per_call.begin(), per_call.end());
    res.median_ns = percentile(per_call, 0.5);
    res.p95_ns = percentile(per_call, 0.95);
}

template <Real T>
void run_type(const char* type_name, const Options& opt, std::vector<Result>& results, double& checksum) {
    std::mt19937_64 rng(1234);
    std::uniform_real_distribution<double> dist(-1, 1);
    for (int lg = opt.min_log2; lg <= opt.max_log2; ++lg) {
        const std::size_t n = std::size_t{1} << lg;
        AlignedVector<Complex<T>> in(n), out(n);
        for (auto& z : in) z = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};

        for (auto traversal : {FftTraversal::iterative, FftTraversal::recursive}) {
            Result res;
            res.type = type_name;
            res.algorithm = traversal == FftTraversal::iterative ? "fft-iterative" : "fft-recursive";
            res.n = n;
            const std::size_t bytes_before = mddsp::alloc_counter::bytes();
            const auto t0 = Clock::now();
            const FftPlan<T> plan(n, traversal);
            res.plan_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            res.plan_bytes = mddsp::alloc_counter::bytes() - bytes_before;
            measure(res, opt, [&] { plan.execute(in, out, Direction::forward); });
            checksum += static_cast<double>(out[n / 3].real());
            results.push_back(res);
        }

        if (lg <= opt.dft_max_log2) {
            Result res;
            res.type = type_name;
            res.algorithm = "dft-naive";
            res.n = n;
            measure(res, opt, [&] { dft<T>(in, out, Direction::forward); });
            checksum += static_cast<double>(out[n / 3].real());
            results.push_back(res);
        }
        std::fprintf(stderr, "%s n=2^%d done\n", type_name, lg);
    }
}

Options parse(int argc, char** argv) {
    Options opt;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const char* value = argv[i + 1];
        if (key == "--min-log2") opt.min_log2 = std::atoi(value);
        else if (key == "--max-log2") opt.max_log2 = std::atoi(value);
        else if (key == "--dft-max-log2") opt.dft_max_log2 = std::atoi(value);
        else if (key == "--samples") opt.samples = std::atoi(value);
        else if (key == "--min-batch-ms") opt.min_batch_ms = std::atof(value);
        else if (key == "--csv") opt.csv_path = value;
        else {
            std::fprintf(stderr, "unknown option %s\n", key.c_str());
            std::exit(2);
        }
    }
    return opt;
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);

    std::printf("# cpu: %s\n", cpu_name().c_str());
    std::printf("# hardware threads: %u (benchmark is single-threaded)\n", std::thread::hardware_concurrency());
    std::printf("# os: %s\n", os_name().c_str());
    std::printf("# compiler: %s\n", compiler_name().c_str());
    std::printf("# build type: %s\n", MDDSP_BENCH_BUILD_TYPE);
    std::printf("# flags: %s\n", MDDSP_BENCH_FLAGS);
    std::printf("# samples: %d batches of >= %.1f ms\n", opt.samples, opt.min_batch_ms);

    std::vector<Result> results;
    double checksum = 0;
    run_type<float>("float32", opt, results, checksum);
    run_type<double>("float64", opt, results, checksum);

    std::printf("%-8s %-14s %9s %10s %12s %12s %12s %10s %10s %11s\n", "type", "algorithm", "n", "plan_us",
                "plan_bytes", "median_ns", "p95_ns", "ns/point", "MFLOPS*", "allocs/call");
    for (const auto& r : results) {
        const double nd = static_cast<double>(r.n);
        const double mflops = r.n > 1 ? 5 * nd * std::log2(nd) / r.median_ns * 1e3 : 0;
        std::printf("%-8s %-14s %9zu %10.2f %12zu %12.1f %12.1f %10.3f %10.0f %11.2f\n", r.type.c_str(),
                    r.algorithm.c_str(), r.n, r.plan_us, r.plan_bytes, r.median_ns, r.p95_ns, r.median_ns / nd,
                    mflops, r.allocs_per_call);
    }
    std::printf("# MFLOPS* = 5 N log2(N) / time, the conventional FFT figure (not an operation count)\n");
    std::printf("# checksum (ignore): %g\n", checksum);

    if (!opt.csv_path.empty()) {
        std::ofstream csv(opt.csv_path);
        csv << "type,algorithm,n,reps,plan_us,plan_bytes,min_ns,median_ns,p95_ns,allocs_per_call\n";
        for (const auto& r : results) {
            csv << r.type << ',' << r.algorithm << ',' << r.n << ',' << r.reps << ',' << r.plan_us << ','
                << r.plan_bytes << ',' << r.min_ns << ',' << r.median_ns << ',' << r.p95_ns << ',' << r.allocs_per_call
                << '\n';
        }
    }
    return 0;
}
