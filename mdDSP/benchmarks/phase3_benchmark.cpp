// Phase 3 measurements:
//   fft-sizes  time per point of FftPlan for power-of-two, smooth and prime sizes
//   latency    per-block processing time of streaming processors, as an audio
//              callback would see it: every block is timed individually and the
//              distribution (p50 .. max) is compared with the block period at 48 kHz
//   ring       SPSC ring-buffer throughput between two threads
// Usage: mddsp_phase3_benchmark [section ...]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "mddsp/mddsp.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using namespace mddsp;
volatile double g_sink = 0;

template <typename Call>
double best_per_call_ns(const Call& call) {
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

std::vector<double> noise(std::size_t n, std::uint64_t seed) {
    std::vector<double> x(n);
    generate::white_noise<double>(x, seed);
    return x;
}

void fft_sizes() {
    std::printf("\n## FftPlan time per point (complex double, out of place, min of 15 batches)\n");
    std::printf("%9s %-12s %-22s %10s %12s\n", "N", "algorithm", "factors", "ns/point", "ns/(N log2N)");
    for (std::size_t n : {441u, 480u, 1000u, 1009u, 1024u, 1200u, 4095u, 4096u, 4097u, 10007u, 16384u, 44100u,
                          65536u, 65537u, 1000000u, 1048576u}) {
        const FftPlan<double> plan(n);
        std::vector<Complex<double>> x(n), y(n), ws(plan.workspace_size());
        const auto r = noise(2 * n, n);
        for (std::size_t i = 0; i < n; ++i) x[i] = {r[2 * i], r[2 * i + 1]};
        const double t = best_per_call_ns([&] { plan.execute(x, y, Direction::forward, Normalization::backward, ws); });
        std::string factors;
        for (auto f : plan.factors()) factors += std::to_string(f) + " ";
        const char* alg = plan.algorithm() == FftAlgorithm::radix2 ? "radix2"
                          : plan.algorithm() == FftAlgorithm::mixed_radix ? "mixed" : "bluestein";
        std::printf("%9zu %-12s %-22s %10.2f %12.3f\n", n, alg, factors.c_str(), t / static_cast<double>(n), t / (static_cast<double>(n) * std::log2(static_cast<double>(n))));
        g_sink = g_sink + y[n / 3].real();
    }
}

template <typename Process>
void latency_case(const char* name, std::size_t block, Process&& process) {
    constexpr std::size_t blocks = 20000;
    std::vector<double> t(blocks);
    for (std::size_t b = 0; b < 200; ++b) process();  // warm-up
    for (std::size_t b = 0; b < blocks; ++b) {
        const auto t0 = Clock::now();
        process();
        t[b] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    }
    std::sort(t.begin(), t.end());
    auto q = [&](double p) { return t[static_cast<std::size_t>(p * static_cast<double>(blocks - 1))]; };
    const double period_us = static_cast<double>(block) / 48000.0 * 1e6;
    std::printf("%-34s %6zu %9.2f %9.2f %9.2f %9.2f %9.2f %9.1f %7.3f%%\n", name, block, q(0.5), q(0.95), q(0.99), q(0.999),
                t.back(), period_us, 100.0 * q(0.99) / period_us);
}

void latency() {
    std::printf("\n## Per-block processing time (us), 20000 blocks, float32; period = block length at 48 kHz\n");
    std::printf("%-34s %6s %9s %9s %9s %9s %9s %9s %8s\n", "processor", "block", "p50", "p95", "p99", "p99.9", "max",
                "period", "p99/per");
    for (std::size_t block : {64u, 256u, 1024u}) {
        std::vector<float> x(block), y(block);
        const auto r = noise(block, block);
        for (std::size_t i = 0; i < block; ++i) x[i] = static_cast<float>(r[i]);
        {
            const auto sd = design::iir_sos({design::IirFamily::elliptic, 8, design::Response::lowpass, {4000}, 48000, 0.5, 70});
            std::vector<float> c;
            for (const auto& s : sd)
                for (double v : s) c.push_back(static_cast<float>(v));
            SosFilter<float> f(c);
            latency_case("SOS elliptic order 8", block, [&] { f.process(x, y); });
        }
        for (std::size_t taps : {128u, 1024u}) {
            std::vector<float> h(taps);
            const auto hr = noise(taps, taps);
            for (std::size_t i = 0; i < taps; ++i) h[i] = static_cast<float>(hr[i] / static_cast<double>(taps));
            FirFilter<float> direct(h);
            FftFirFilter<float> fast(h, block);
            latency_case(("FIR direct " + std::to_string(taps) + " taps").c_str(), block, [&] { direct.process(x, y); });
            latency_case(("FIR overlap-save " + std::to_string(taps) + " taps").c_str(), block, [&] { fast.process(x, y); });
        }
        {
            std::vector<float> w(block);
            window::hann<float>(w, window::Symmetry::periodic);
            const Stft<float> stft(w, block);
            std::vector<Complex<float>> frame(stft.bins());
            latency_case("STFT frame (analysis)", block, [&] { stft.analyze(x, frame); });
        }
    }
}

void ring() {
    std::printf("\n## SPSC ring buffer: two threads, 2e8 floats in chunks of 256, capacity 4096\n");
    constexpr std::size_t total = 200'000'000, chunk = 256;
    SpscRingBuffer<float> rb(4096);
    const auto t0 = Clock::now();
    std::thread producer([&] {
        std::vector<float> c(chunk, 1.0f);
        std::size_t sent = 0;
        while (sent < total) {
            std::span<const float> p(c);
            while (!p.empty()) p = p.subspan(rb.write(p));
            sent += chunk;
        }
    });
    std::vector<float> c(chunk);
    std::size_t got = 0;
    double sum = 0;
    while (got < total) {
        const std::size_t n = rb.read(c);
        for (std::size_t i = 0; i < n; ++i) sum += c[i];
        got += n;
    }
    producer.join();
    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
    std::printf("%.0f Mitems/s (%.2f GB/s), checksum %s\n", total / s / 1e6, total * sizeof(float) / s / 1e9,
                sum == static_cast<double>(total) ? "ok" : "WRONG");
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> sections(argv + 1, argv + argc);
    if (sections.empty()) sections = {"fft-sizes", "latency", "ring"};
    std::printf("# build: %s, flags: %s\n", MDDSP_BENCH_BUILD_TYPE, MDDSP_BENCH_FLAGS);
    for (const auto& s : sections) {
        if (s == "fft-sizes") fft_sizes();
        if (s == "latency") latency();
        if (s == "ring") ring();
    }
    std::printf("# sink (ignore): %g\n", static_cast<double>(g_sink));
}
