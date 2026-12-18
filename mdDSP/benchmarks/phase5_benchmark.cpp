// Phase 5 measurements:
//   fir-crossover  direct form vs overlap-save per sample, for a grid of block
//                  lengths and tap counts; writes the crossover table used by
//                  choose_fir_method (src/graph/fir_crossover.inc) when given
//                  a path with --write
//   graph          a typical audio chain as a Graph vs the same processors
//                  called by hand, with and without fusion; per-step profile
//   latency        per-block latency distribution of the graph at 48 kHz
//   cost-model     FFT executor choice by the calibrated cost model vs fixed
//                  strategies (regret against the measured best)
// Times: minimum over repeated batches of >= 2 ms unless stated.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "mddsp/backends/cuda.hpp"
#include "mddsp/mddsp.hpp"
#include "mddsp/tuning/fft_cost_model.hpp"

#include <map>
#include <memory>
#include <thread>

namespace {

using namespace mddsp;
using Clock = std::chrono::steady_clock;
volatile double g_sink = 0;

template <typename Call>
double best_ns(const Call& call, int batches = 9) {
    std::size_t reps = 1;
    auto batch = [&](std::size_t r) {
        const auto t0 = Clock::now();
        for (std::size_t i = 0; i < r; ++i) call();
        return std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    };
    while (batch(reps) < 2e6) reps *= 2;
    double best = INFINITY;
    for (int s = 0; s < batches; ++s) best = std::min(best, batch(reps) / static_cast<double>(reps));
    return best;
}

template <Real T>
std::vector<T> noise(std::size_t n, std::uint64_t seed) {
    std::vector<T> x(n);
    generate::white_noise<T>(x, seed);
    return x;
}

constexpr std::size_t kBlocks[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
constexpr std::size_t kTaps[] = {8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
constexpr std::size_t kNever = std::size_t{1} << 30;

/// Smallest tap count of the grid from which overlap-save is faster for every
/// larger tap count of the grid as well.
template <Real T>
std::vector<std::size_t> fir_crossover(const char* name) {
    std::printf("\n## FIR per-sample time, %s (ns): direct / overlap-save, rows = block, columns = taps\n%6s", name,
                "B\\K");
    for (auto k : kTaps) std::printf(" %15zu", k);
    std::printf("\n");
    std::vector<std::size_t> limits;
    for (auto b : kBlocks) {
        const std::size_t total = std::max<std::size_t>(b * 16, 8192);
        const auto x = noise<T>(total, b);
        std::vector<T> y(total);
        std::vector<bool> fft_wins;
        std::printf("%6zu", b);
        for (auto k : kTaps) {
            const auto h = noise<T>(k, k + 1);
            FirFilter<T> direct(h);
            FftFirFilter<T> os(h, b);
            auto run = [&](auto& f) {
                return best_ns([&] {
                    for (std::size_t p = 0; p < total; p += b) {
                        f.process(std::span<const T>(x.data() + p, b), std::span<T>(y.data() + p, b));
                    }
                    g_sink = g_sink + static_cast<double>(y[total - 1]);
                }) / static_cast<double>(total);
            };
            const double td = run(direct), to = run(os);
            fft_wins.push_back(to < td);
            std::printf(" %7.2f/%7.2f", td, to);
        }
        std::size_t limit = kNever;
        for (std::size_t i = std::size(kTaps); i-- > 0;) {
            if (!fft_wins[i]) break;
            limit = kTaps[i];
        }
        limits.push_back(limit);
        std::printf("   -> overlap-save from %s taps\n", limit == kNever ? "never" : std::to_string(limit).c_str());
    }
    return limits;
}

// A two-branch audio chain: main path FIR -> SOS -> gain -> clip, envelope
// path abs -> square -> SOS -> offset, then product and dry/wet mix.
std::vector<float> chain_sos() {
    return {0.0675f, 0.135f, 0.0675f, 1.0f, -1.1429f, 0.4128f, 0.2f, 0.4f, 0.2f, 1.0f, -0.36f, 0.16f,
            0.3f, -0.2f, 0.1f, 1.0f, -0.5f, 0.25f, 0.1f, 0.2f, 0.1f, 1.0f, 0.2f, 0.05f};
}
std::vector<float> envelope_sos() { return {0.0009f, 0.0018f, 0.0009f, 1.0f, -1.9112f, 0.9150f}; }

Graph<float> make_chain(std::size_t block, const std::vector<float>& taps, bool fuse) {
    Graph<float> g(block);
    g.set_fusion(fuse);
    auto in = g.input();
    auto main = g.add_clip(g.add_gain(g.add_sos(g.add_fir(in, taps), chain_sos()), 0.8f), -1.0f, 1.0f);
    auto env = g.add_offset(g.add_sos(g.add_square(g.add_abs(in)), envelope_sos()), 1e-6f);
    g.output(g.add_mix(g.add_product(main, env), 0.7f, in, 0.3f));
    g.compile();
    return g;
}

struct HandChain {
    explicit HandChain(std::size_t block, const std::vector<float>& taps)
        : direct(taps), os(taps, block), main_sos(chain_sos()), env_sos(envelope_sos()), a(block), e(block),
          use_os(choose_fir_method(taps.size(), block, false) == FirMethod::overlap_save) {}
    void process(std::span<const float> x, std::span<float> y) {
        const std::size_t b = x.size();
        if (use_os) {
            os.process(x, a);
        } else {
            direct.process(x, a);
        }
        main_sos.process(a, a);
        for (std::size_t i = 0; i < b; ++i) {
            const float s = a[i] * 0.8f;
            a[i] = s < -1.0f ? -1.0f : (s > 1.0f ? 1.0f : s);
        }
        for (std::size_t i = 0; i < b; ++i) {
            const float m = std::abs(x[i]);
            e[i] = m * m;
        }
        env_sos.process(e, e);
        for (std::size_t i = 0; i < b; ++i) {
            const float p = a[i] * (e[i] + 1e-6f);
            const float u = 0.7f * p;
            const float v = 0.3f * x[i];
            y[i] = u + v;
        }
    }
    FirFilter<float> direct;
    FftFirFilter<float> os;
    SosFilter<float> main_sos, env_sos;
    std::vector<float> a, e;
    bool use_os;
};

void graph_section() {
    std::printf("\n## audio chain (FIR 128 taps -> 4 SOS -> gain -> clip; |x|^2 -> SOS -> offset; product; mix), float32,"
                " ns per sample\n%7s %12s %12s %12s %8s %8s\n", "block", "hand-written", "graph", "unfused", "g/hand",
                "buffers");
    const auto taps = noise<float>(128, 5);
    for (std::size_t block : {64u, 256u, 1024u, 4096u}) {
        const std::size_t total = std::max<std::size_t>(block * 32, 1 << 15);
        const auto x = noise<float>(total, 6);
        std::vector<float> y(total), y2(total);
        HandChain hand(block, taps);
        auto g = make_chain(block, taps, true);
        auto u = make_chain(block, taps, false);
        auto run = [&](auto& p, std::vector<float>& out) {
            return best_ns([&] {
                for (std::size_t q = 0; q < total; q += block) {
                    p.process(std::span<const float>(x.data() + q, block), std::span<float>(out.data() + q, block));
                }
                g_sink = g_sink + out[total - 1];
            }) / static_cast<double>(total);
        };
        const double th = run(hand, y), tg = run(g, y2), tu = run(u, y2);
        std::printf("%7zu %12.3f %12.3f %12.3f %8.2f %8zu\n", block, th, tg, tu, tg / th, g.buffer_count());
    }
    // Per-step profile at 256 samples per block.
    const std::size_t block = 256;
    auto g = make_chain(block, taps, true);
    std::printf("\n## schedule and profile, block %zu\n%s", block, g.describe().c_str());
    const auto x = noise<float>(block * 64, 7);
    std::vector<float> y(block * 64);
    g.set_profiling(true);
    for (int rep = 0; rep < 200; ++rep) {
        for (std::size_t q = 0; q < x.size(); q += block) {
            g.process(std::span<const float>(x.data() + q, block), std::span<float>(y.data() + q, block));
        }
    }
    double total_ns = 0;
    for (const auto& s : g.profile()) total_ns += s.total_ns;
    for (const auto& s : g.profile()) {
        std::printf("%-45s %8.1f ns/call %6.1f %%\n", s.name.c_str(), s.total_ns / static_cast<double>(s.calls), 100.0 * s.total_ns / total_ns);
    }
}

void latency_section() {
    std::printf("\n## graph latency per block (us), 20000 blocks, float32, 48 kHz period\n%6s %8s %8s %8s %8s %9s %9s\n",
                "block", "p50", "p99", "p99.9", "max", "period", "p99/per");
    const auto taps = noise<float>(128, 5);
    for (std::size_t block : {64u, 256u, 1024u}) {
        auto g = make_chain(block, taps, true);
        const auto x = noise<float>(block * 16, 8);
        std::vector<float> y(block);
        std::vector<double> t(20000);
        for (std::size_t i = 0; i < t.size(); ++i) {
            const std::span<const float> in(x.data() + (i % 16) * block, block);
            const auto t0 = Clock::now();
            g.process(in, y);
            t[i] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        }
        std::sort(t.begin(), t.end());
        auto q = [&](double p) { return t[static_cast<std::size_t>(p * static_cast<double>(t.size() - 1))]; };
        const double period = 1e6 * static_cast<double>(block) / 48000.0;
        std::printf("%6zu %8.2f %8.2f %8.2f %8.2f %9.1f %8.3f%%\n", block, q(0.5), q(0.99), q(0.999), t.back(), period,
                    100 * q(0.99) / period);
    }
}

// Long run of the audio-chain graph: 2e6 blocks of 64 samples, every block
// timed. Reports the distribution and deadline misses. This is a measurement
// on a general-purpose OS (soft real time), not a hard real-time guarantee.
void latency_long_section() {
    const std::size_t block = 64, blocks = 2000000;
    const auto taps = noise<float>(128, 5);
    auto g = make_chain(block, taps, true);
    const auto x = noise<float>(block * 64, 9);
    std::vector<float> y(block);
    std::vector<float> t(blocks);
    double sum = 0;
    for (std::size_t i = 0; i < blocks; ++i) {
        const std::span<const float> in(x.data() + (i % 64) * block, block);
        const auto t0 = Clock::now();
        g.process(in, y);
        t[i] = static_cast<float>(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        sum += t[i];
    }
    const double period = 1e6 * static_cast<double>(block) / 48000.0;
    std::size_t over_period = 0, over_tenth = 0;
    for (float v : t) {
        over_period += v > period;
        over_tenth += v > period / 10;
    }
    std::vector<float> s(t);
    std::sort(s.begin(), s.end());
    auto q = [&](double p) { return s[static_cast<std::size_t>(p * static_cast<double>(s.size() - 1))]; };
    std::printf("\n## long run: %zu blocks of %zu samples (%.1f min of audio at 48 kHz), float32 audio chain, us\n"
                "mean %.3f  p50 %.2f  p95 %.2f  p99 %.2f  p99.9 %.2f  p99.99 %.2f  max %.1f  period %.1f\n"
                "blocks over the period: %zu; over 10%% of the period: %zu\n",
                blocks, block, static_cast<double>(blocks * block) / 48000.0 / 60.0, sum / static_cast<double>(blocks),
                q(0.5), q(0.95), q(0.99), q(0.999), q(0.9999), static_cast<double>(s.back()), period, over_period,
                over_tenth);
}

void planner_section() {
    // Cost of the decisions themselves.
    FftCostModel::Options o;
    o.include_cuda = cuda::available();
    const auto model = FftCostModel::calibrate(o);
    volatile std::size_t sink = 0;
    const std::size_t calls = 200000;
    auto t0 = Clock::now();
    for (std::size_t i = 0; i < calls; ++i) {
        sink = sink + static_cast<std::size_t>(model.choose(64 + (i % 4096) * 37, 1 + i % 300, i % 2 == 0,
                                                            DataLocation::host).executor);
    }
    const double choose_ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / calls;
    t0 = Clock::now();
    for (std::size_t i = 0; i < calls; ++i) {
        sink = sink + static_cast<std::size_t>(choose_fir_method(8 + i % 4000, 16 + i % 4000, i % 2 == 0));
    }
    const double fir_ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / calls;
    std::printf("\n## planner cost\nFftCostModel::choose: %.1f ns per decision (calibration %.2f s once)\n"
                "choose_fir_method: %.1f ns per decision\n", choose_ns, model.calibration_seconds(), fir_ns);

    // FIR rule at block lengths and tap counts between the table's rows.
    std::printf("\n## FIR method rule off the calibration grid, float32: regret = chosen / best\n%6s %6s %9s %9s %7s %7s\n",
                "block", "taps", "direct", "ovl-save", "rule", "regret");
    std::vector<double> reg_rule, reg_direct, reg_os;
    for (std::size_t b : {48u, 96u, 192u, 384u, 768u, 1536u}) {
        const std::size_t total = std::max<std::size_t>(b * 16, 8192) / b * b;
        const auto x = noise<float>(total, b);
        std::vector<float> y(total);
        for (std::size_t k : {24u, 48u, 96u, 192u, 384u, 768u, 1536u, 3072u}) {
            const auto h = noise<float>(k, k);
            FirFilter<float> direct(h);
            FftFirFilter<float> os(h, b);
            auto run = [&](auto& f) {
                return best_ns([&] {
                    for (std::size_t q = 0; q < total; q += b) {
                        f.process(std::span<const float>(x.data() + q, b), std::span<float>(y.data() + q, b));
                    }
                }, 5) / static_cast<double>(total);
            };
            const double td = run(direct), to = run(os);
            const bool rule_os = choose_fir_method(k, b, false) == FirMethod::overlap_save;
            const double best = std::min(td, to);
            reg_rule.push_back((rule_os ? to : td) / best);
            reg_direct.push_back(td / best);
            reg_os.push_back(to / best);
            std::printf("%6zu %6zu %9.2f %9.2f %7s %7.2f\n", b, k, td, to, rule_os ? "ovl" : "dir", reg_rule.back());
        }
    }
    auto summary = [](const char* name, const std::vector<double>& r) {
        double lg = 0, mx = 0;
        for (double v : r) { lg += std::log(v); mx = std::max(mx, v); }
        std::printf("%-18s geo-mean %.3f  max %.2f\n", name, std::exp(lg / static_cast<double>(r.size())), mx);
    };
    summary("built-in rule", reg_rule);
    summary("always direct", reg_direct);
    summary("always ovl-save", reg_os);
}

struct Candidate {
    std::string name;
    FftExecutor executor;
    std::size_t threads;
};

template <Real T>
double measure(const Candidate& c, std::size_t n, std::size_t b, const std::vector<Complex<T>>& x,
               std::vector<Complex<T>>& y, std::map<std::size_t, std::unique_ptr<ThreadPool>>& pools) {
    const std::span<const Complex<T>> in(x.data(), n * b);
    const std::span<Complex<T>> out(y.data(), n * b);
    if (c.executor == FftExecutor::cuda) {
        const cuda::FftPlan<T> plan(n);
        return best_ns([&] { plan.execute(in, out, Direction::forward); }, 5);
    }
    const FftPlan<T> plan(n);
    if (c.executor == FftExecutor::cpu) {
        return best_ns([&] {
            for (std::size_t i = 0; i < b; ++i) plan.execute(in.subspan(i * n, n), out.subspan(i * n, n), Direction::forward);
        }, 5);
    }
    auto& pool = pools[c.threads];
    if (!pool) pool = std::make_unique<ThreadPool>(c.threads);
    return best_ns([&] {
        if (b == 1) {
            plan.execute(in, out, Direction::forward, Normalization::backward, *pool);
        } else {
            plan.execute_batch(in, out, Direction::forward, Normalization::backward, *pool);
        }
    }, 5);
}

template <Real T>
void cost_model_validation(const char* name, const FftCostModel& model) {
    const std::size_t hw = std::max(1u, std::thread::hardware_concurrency());
    std::vector<Candidate> cands{{"cpu", FftExecutor::cpu, 1}, {"threads(4)", FftExecutor::cpu_threads, 4},
                                 {"threads(" + std::to_string(hw) + ")", FftExecutor::cpu_threads, hw}};
    if (cuda::available()) cands.push_back({"cuda", FftExecutor::cuda, 1});
    std::map<std::size_t, std::unique_ptr<ThreadPool>> pools;
    const std::size_t total = std::size_t{1} << 22;
    std::vector<Complex<T>> x(total), y(total);
    {
        std::vector<double> r(2 * total);
        generate::white_noise<double>(r, 3);
        for (std::size_t i = 0; i < total; ++i) x[i] = {static_cast<T>(r[2 * i]), static_cast<T>(r[2 * i + 1])};
    }
    std::printf("\n## cost model validation, %s, host data: measured ms per call; '*' = model's choice; regret = "
                "chosen / best\n%9s %5s", name, "N", "batch");
    for (const auto& c : cands) std::printf(" %11s", c.name.c_str());
    std::printf(" %11s %8s %9s\n", "choice", "regret", "pred/meas");
    std::vector<std::vector<double>> regrets(cands.size() + 1);  // fixed strategies, then the model
    for (unsigned ln = 7; ln <= 21; ln += 2) {
        for (std::size_t b : {1u, 3u, 40u, 500u}) {
            const std::size_t n = std::size_t{1} << ln;
            if (n * b > total) continue;
            std::vector<double> t;
            for (const auto& c : cands) t.push_back(measure<T>(c, n, b, x, y, pools));
            const double best = *std::min_element(t.begin(), t.end());
            const FftChoice ch = model.choose(n, b, sizeof(T) == 8, DataLocation::host);
            std::size_t chosen = 0;
            for (std::size_t i = 0; i < cands.size(); ++i) {
                if (cands[i].executor == ch.executor && (ch.executor != FftExecutor::cpu_threads || cands[i].threads == ch.threads)) {
                    chosen = i;
                }
            }
            std::printf("%9zu %5zu", n, b);
            for (std::size_t i = 0; i < cands.size(); ++i) std::printf(" %10.4f%s", t[i] / 1e6, i == chosen ? "*" : " ");
            std::printf(" %11s %8.2f %9.2f\n", cands[chosen].name.c_str(), t[chosen] / best, ch.predicted_ns / t[chosen]);
            for (std::size_t i = 0; i < cands.size(); ++i) regrets[i].push_back(t[i] / best);
            regrets.back().push_back(t[chosen] / best);
        }
    }
    std::printf("\n%-14s %12s %10s %12s\n", "strategy", "geo-mean", "max", "within 10%");
    for (std::size_t s = 0; s < regrets.size(); ++s) {
        double lg = 0, mx = 0;
        int ok = 0;
        for (double r : regrets[s]) {
            lg += std::log(r);
            mx = std::max(mx, r);
            ok += r <= 1.10;
        }
        const std::string label = s < cands.size() ? "always " + cands[s].name : "cost model";
        std::printf("%-14s %12.3f %10.2f %9d/%zu\n", label.c_str(), std::exp(lg / static_cast<double>(regrets[s].size())), mx, ok,
                    regrets[s].size());
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("# build: %s, flags: %s\n", MDDSP_BENCH_BUILD_TYPE, MDDSP_BENCH_FLAGS);
    std::vector<std::string> args(argv + 1, argv + argc);
    std::string write_path;
    std::vector<std::string> sections;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--write-model" && i + 1 < args.size()) {
            write_path = args[++i];
        } else {
            sections.push_back(args[i]);
        }
    }
    if (sections.empty()) sections = {"fir-crossover"};
    for (const auto& s : sections) {
        if (s == "graph") graph_section();
        if (s == "planner") planner_section();
        if (s == "latency-long") latency_long_section();
        if (s == "latency") latency_section();
        if (s == "cost-model-grid") {
            // Self-consistency: predictions at calibration grid points against
            // an independent measurement with the validation harness.
            FftCostModel::Options o;
            o.include_cuda = false;
            const auto model = FftCostModel::calibrate(o);
            std::map<std::size_t, std::unique_ptr<ThreadPool>> pools;
            const std::size_t total = std::size_t{1} << 22;
            std::vector<Complex<float>> x(total, {0.5f, -0.25f}), y(total);
            std::printf("\n## pred/meas at grid points, float32\n%9s %5s %12s %12s %12s\n", "N", "batch", "cpu",
                        "threads(4)", "threads(24)");
            for (unsigned ln : {6u, 10u, 14u, 18u}) {
                for (std::size_t b : {1u, 2u, 16u, 256u}) {
                    const std::size_t n = std::size_t{1} << ln;
                    if (n * b > total) continue;
                    std::printf("%9zu %5zu", n, b);
                    for (std::size_t th : {1u, 4u, 24u}) {
                        const Candidate c{"", th == 1 ? FftExecutor::cpu : FftExecutor::cpu_threads, th};
                        const double meas = measure<float>(c, n, b, x, y, pools);
                        const double pred = model.predict_ns(c.executor, th, n, b, false, DataLocation::host);
                        std::printf(" %5.2f(%6.1fu)", pred / meas, meas / 1e3);
                    }
                    std::printf("\n");
                }
            }
        }
        if (s == "cost-model") {
            const auto model = FftCostModel::calibrate();
            std::printf("\n# calibration: %.2f s, executors: %s\n", model.calibration_seconds(), model.executors().c_str());
            cost_model_validation<float>("complex float32", model);
            cost_model_validation<double>("complex float64", model);
        }
        if (s == "fir-crossover") {
            fir_crossover<float>("float32");
            fir_crossover<double>("float64");
            if (!write_path.empty()) {
                // The library's own fit (calibrate_fir_cost_model) on the same grid.
                std::ofstream out(write_path);
                out.precision(17);
                out << "// Generated by mddsp_phase5_benchmark fir-crossover --write-model on the reference machine\n"
                       "// (weighted least-squares fit of calibrate_fir_cost_model over the grid above).\n"
                       "// {direct_base, direct_per_tap, os_base, os_per_point} for float32, float64\n";
                const std::vector<std::size_t> blocks(std::begin(kBlocks), std::end(kBlocks));
                for (bool dp : {false, true}) {
                    const auto m = calibrate_fir_cost_model(dp, blocks, 4096);
                    out << "{" << m.direct_base << ", " << m.direct_per_tap << ", " << m.os_base << ", " << m.os_per_point
                        << "},\n";
                }
                std::printf("# wrote %s\n", write_path.c_str());
        }
        }
    }
}
