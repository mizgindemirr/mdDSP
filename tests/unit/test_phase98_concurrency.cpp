// Phase 9.8 concurrency stress tests: mixed workloads, randomised schedules
// and repeated pool lifecycles, run in every build and under
// ThreadSanitizer in CI. Each test checks results against a single-threaded
// reference, so a race shows as a wrong value even without TSan.
//
// Contracts exercised (docs/audit/phase9.8-safety-correctness.md §7):
// - const plans (FftPlan, RealFftPlan, DctPlan, Stft, SpectrogramPlan) are
//   shareable between threads when each thread passes its own output and
//   workspace;
// - ThreadPool::parallel_for may be called from several threads at once (the
//   calls are serialised) and from inside a job (runs serially);
// - stateful processors (filters, resamplers, adaptive filters, Graph) are
//   not shareable: one instance per thread, or external synchronisation.

#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <latch>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mddsp/mddsp.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

constexpr int kThreads = 6;

// Several threads, each doing a random mix of transforms on shared const
// plans and private workspaces, some through a shared ThreadPool.
TEST(ConcurrencyStress, MixedTransformsOnSharedPlans) {
    const std::size_t sizes[] = {256, 1000, 1009, 4096, 1 << 15};
    std::vector<FftPlan<double>> plans;
    std::vector<std::vector<Complex<double>>> inputs, expect;
    for (std::size_t n : sizes) {
        plans.emplace_back(n);
        inputs.push_back(test::random_signal<double>(n, n));
        expect.emplace_back(n);
        std::vector<Complex<double>> ws(plans.back().workspace_size());
        plans.back().execute(inputs.back(), expect.back(), Direction::forward, Normalization::backward, ws);
    }
    const RealFftPlan<float> rplan(2048);
    const auto rx = [] {
        std::vector<float> v(2048);
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<float>(std::sin(0.01 * static_cast<double>(i)));
        return v;
    }();
    std::vector<Complex<float>> rexpect(rplan.spectrum_size());
    rplan.forward(rx, rexpect);
    ThreadPool pool(4);
    std::atomic<int> failures{0};
    std::latch start(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 rng(static_cast<unsigned>(t + 1));
            start.arrive_and_wait();
            for (int round = 0; round < 40; ++round) {
                const std::size_t k = rng() % std::size(sizes);
                std::vector<Complex<double>> y(sizes[k]), ws(plans[k].workspace_size());
                if (rng() % 3 == 0 && ws.empty()) {
                    plans[k].execute(inputs[k], y, Direction::forward, Normalization::backward, pool);
                } else {
                    plans[k].execute(inputs[k], y, Direction::forward, Normalization::backward, ws);
                }
                if (std::memcmp(y.data(), expect[k].data(), y.size() * sizeof(y[0])) != 0) ++failures;
                std::vector<Complex<float>> s(rplan.spectrum_size());
                rplan.forward(rx, s);
                if (std::memcmp(s.data(), rexpect.data(), s.size() * sizeof(s[0])) != 0) ++failures;
            }
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(failures.load(), 0);
}

// parallel_for from many threads at once, with nested calls and exceptions
// thrown from random items: every item of every call runs exactly once, and
// each call rethrows its own first exception.
TEST(ConcurrencyStress, ThreadPoolUnderContentionWithExceptions) {
    ThreadPool pool(4);
    std::atomic<int> wrong{0};
    std::latch start(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 rng(static_cast<unsigned>(100 + t));
            start.arrive_and_wait();
            for (int round = 0; round < 60; ++round) {
                const std::size_t count = 1 + rng() % 200;
                const std::size_t thrower = rng() % 2 ? rng() % count : count;  // count: no exception
                std::vector<std::atomic<int>> hits(count);
                bool threw = false;
                try {
                    pool.parallel_for(count, [&](std::size_t i) {
                        hits[i].fetch_add(1, std::memory_order_relaxed);
                        if (i % 17 == 0) {
                            std::atomic<int> inner{0};
                            pool.parallel_for(5, [&](std::size_t) { inner.fetch_add(1); });  // nested: serial
                            if (inner.load() != 5) throw std::logic_error("nested call skipped items");
                        }
                        if (i == thrower) throw std::runtime_error("item failed");
                    });
                } catch (const std::runtime_error&) {
                    threw = true;
                } catch (const std::logic_error&) {
                    ++wrong;
                }
                if (threw != (thrower < count)) ++wrong;
                for (auto& h : hits)
                    if (h.load() != 1) ++wrong;
            }
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(wrong.load(), 0);
}

// Pools created, used and destroyed repeatedly on several threads at once.
TEST(ConcurrencyStress, PoolLifecyclesInParallel) {
    std::atomic<int> wrong{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int round = 0; round < 25; ++round) {
                ThreadPool pool(static_cast<std::size_t>(1 + (t + round) % 5));
                std::vector<int> v(64, 0);
                pool.parallel_for(v.size(), [&](std::size_t i) { v[i] = static_cast<int>(i); });
                for (std::size_t i = 0; i < v.size(); ++i)
                    if (v[i] != static_cast<int>(i)) ++wrong;
            }  // destroyed with idle workers
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(wrong.load(), 0);
}

// One stateful processor per thread: filters, a resampler, an adaptive
// filter and a graph run concurrently without shared state; each thread's
// output equals the single-threaded one.
TEST(ConcurrencyStress, IndependentStatefulProcessorsPerThread) {
    const auto x = [] {
        std::vector<double> v(5000);
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = std::sin(0.013 * static_cast<double>(i)) + 0.1 * std::cos(0.7 * static_cast<double>(i));
        return v;
    }();
    const std::vector<double> taps(37, 1.0 / 37);
    const std::vector<double> sos{1, 2, 1, 1, -0.6, 0.2, 1, -2, 1, 1, -1.2, 0.5};
    auto run = [&](std::vector<double>& out) {
        FirFilter<double> fir(taps);
        SosFilter<double> s(sos);
        PolyphaseResampler<double> rs(3, 2, resample_filter(3, 2));
        adaptive::NlmsFilter<double> nlms(8, 0.3);
        Graph<double> g(500);
        const auto node = g.input();
        g.output(g.add_mix(g.add_fir(node, taps), 0.5, node, 0.5));
        g.compile();
        std::vector<double> a(x.size()), b(x.size()), r(rs.max_output(x.size())), y(x.size()), e(x.size()), gy(x.size());
        fir.process(x, a);
        s.process(a, b);
        r.resize(rs.process(b, r));
        nlms.process(x, b, y, e);
        for (std::size_t pos = 0; pos + 500 <= x.size(); pos += 500)
            g.process(std::span<const double>(x.data() + pos, 500), std::span<double>(gy.data() + pos, 500));
        out.clear();
        out.insert(out.end(), r.begin(), r.end());
        out.insert(out.end(), e.begin(), e.end());
        out.insert(out.end(), gy.begin(), gy.end());
    };
    std::vector<double> expect;
    run(expect);
    std::vector<std::vector<double>> got(kThreads);
    std::latch start(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            start.arrive_and_wait();
            for (int round = 0; round < 5; ++round) run(got[static_cast<std::size_t>(t)]);
        });
    }
    for (auto& th : threads) th.join();
    for (const auto& g : got) {
        ASSERT_EQ(g.size(), expect.size());
        EXPECT_EQ(std::memcmp(g.data(), expect.data(), g.size() * sizeof(double)), 0);
    }
}

}  // namespace
}  // namespace mddsp
