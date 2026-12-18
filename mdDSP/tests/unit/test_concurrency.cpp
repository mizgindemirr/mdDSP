// Concurrency contracts (Phase 9.3): plans are const and shareable between
// threads when each thread has its own workspace; a ThreadPool serialises
// concurrent parallel_for calls and runs nested calls serially. Each test
// compares every thread's result bit for bit with a single-threaded result.

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <latch>
#include <thread>
#include <vector>

#include "mddsp/core/thread_pool.hpp"
#include "mddsp/transforms/fft.hpp"
#include "mddsp/transforms/real_fft.hpp"
#include "mddsp/transforms/stft.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

constexpr int kThreads = 8;
constexpr int kRounds = 50;

TEST(Concurrency, SharedFftPlanWithPrivateWorkspaces) {
    for (std::size_t n : {4096u, 1000u, 1009u}) {  // radix-2, mixed radix, Bluestein
        const FftPlan<double> plan(n);
        const auto x = test::random_signal<double>(n, n);
        std::vector<Complex<double>> ref(n), ws0(plan.workspace_size());
        plan.execute(x, ref, Direction::forward, Normalization::backward, ws0);
        std::atomic<int> mismatches{0};
        std::latch start(kThreads);  // all threads enter the plan together (Phase 9.5 test audit)
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&] {
                std::vector<Complex<double>> y(n), ws(plan.workspace_size());
                start.arrive_and_wait();
                for (int r = 0; r < kRounds; ++r) {
                    plan.execute(x, y, Direction::forward, Normalization::backward, ws);
                    if (y != ref) mismatches.fetch_add(1);
                }
            });
        }
        for (auto& th : threads) th.join();
        EXPECT_EQ(mismatches.load(), 0) << n;
    }
}

TEST(Concurrency, SharedRealFftAndStftPlans) {
    const RealFftPlan<float> rplan(2048);
    const std::vector<float> w(512, 0.5f);
    const Stft<float> stft(w, 128);
    std::vector<float> x(8192);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.01f * static_cast<float>(i));
    std::vector<Complex<float>> rref(rplan.spectrum_size()), sref(stft.frame_count(x.size()) * stft.bins());
    rplan.forward(std::span<const float>(x).first(2048), rref);
    stft.analyze(x, sref);
    std::atomic<int> mismatches{0};
    std::latch start(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            std::vector<Complex<float>> r(rref.size()), s(sref.size());
            start.arrive_and_wait();
            for (int k = 0; k < kRounds; ++k) {
                rplan.forward(std::span<const float>(x).first(2048), r);
                stft.analyze(x, s);
                if (r != rref || s != sref) mismatches.fetch_add(1);
            }
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(mismatches.load(), 0);
}

TEST(Concurrency, OnePoolUsedFromSeveralThreadsAndNested) {
    ThreadPool pool(4);
    const std::size_t n = std::size_t{1} << 15;  // threaded FFT path
    const FftPlan<double> plan(n);
    const auto x = test::random_signal<double>(n, 3);
    std::vector<Complex<double>> ref(n);
    plan.execute(x, ref, Direction::forward);
    std::atomic<int> mismatches{0};
    std::latch start(4);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&] {
            std::vector<Complex<double>> y(n);
            start.arrive_and_wait();
            for (int r = 0; r < 10; ++r) {
                plan.execute(x, y, Direction::forward, Normalization::backward, pool);  // calls are serialised
                if (y != ref) mismatches.fetch_add(1);
            }
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(mismatches.load(), 0);
    // Nested use from inside a job runs serially in that thread: no deadlock.
    std::atomic<int> inner{0};
    pool.parallel_for(8, [&](std::size_t) {
        std::vector<Complex<double>> y(n);
        plan.execute(x, y, Direction::forward, Normalization::backward, pool);
        if (y == ref) inner.fetch_add(1);
    });
    EXPECT_EQ(inner.load(), 8);
}

}  // namespace
}  // namespace mddsp
