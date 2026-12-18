#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <vector>

#include "mddsp/core/thread_pool.hpp"
#include "mddsp/transforms/fft.hpp"
#include "test_support.hpp"
#include "transforms/parallel_split.hpp"

namespace mddsp {
namespace {

TEST(ThreadPool, VisitsEveryIndexExactlyOnce) {
    for (std::size_t threads : {1u, 2u, 7u}) {
        ThreadPool pool(threads);
        for (std::size_t count : {0u, 1u, 5u, 1000u}) {
            std::vector<std::atomic<int>> hits(count);
            pool.parallel_for(count, [&](std::size_t i) { hits[i].fetch_add(1); });
            for (std::size_t i = 0; i < count; ++i) ASSERT_EQ(hits[i].load(), 1) << threads << " " << count;
        }
    }
    EXPECT_THROW(ThreadPool(0), std::invalid_argument);
}

TEST(ThreadPool, PropagatesExceptionsAndRunsNestedCallsSerially) {
    ThreadPool pool(4);
    std::atomic<int> done{0};
    EXPECT_THROW(pool.parallel_for(100, [&](std::size_t i) {
        done.fetch_add(1);
        if (i == 37) throw std::runtime_error("boom");
    }), std::runtime_error);
    EXPECT_EQ(done.load(), 100);  // remaining items still processed
    std::atomic<int> inner{0};
    pool.parallel_for(8, [&](std::size_t) { pool.parallel_for(10, [&](std::size_t) { inner.fetch_add(1); }); });
    EXPECT_EQ(inner.load(), 80);
    pool.parallel_for(3, [](std::size_t) {});  // still usable afterwards
}

// Audit M2: with more than N/8 threads the last stage split each half into
// more pieces than k values; the piece size rounded to 0 and the next line
// divided by it (an integer division by zero, process killed). 4097 threads
// is the smallest pool that reaches it at the smallest threaded size, 2^15.
// Audit M2, arithmetic: the work split of the threaded FFT for any pool size,
// including sizes no machine can start (CI-015). For every stage the piece is
// a non-zero multiple of 16 and the pieces cover the k range exactly once.
TEST(ThreadPool, ParallelFftSplitCoversEveryStageForAnyPoolSize) {
    for (std::size_t n = std::size_t{1} << 15; n <= (std::size_t{1} << 22); n *= 2) {
        for (std::size_t threads : {std::size_t{2}, std::size_t{3}, std::size_t{8}, std::size_t{64}, std::size_t{4096},
                                    std::size_t{4097}, std::size_t{8193}, std::size_t{100000}, std::size_t{1} << 24}) {
            const std::size_t blocks = detail::parallel_fft_blocks(n, threads);
            ASSERT_GE(blocks, 1u);
            ASSERT_EQ(n % blocks, 0u);
            for (std::size_t half = n / blocks; half < n; half *= 2) {
                const std::size_t groups = n / (2 * half);
                const auto split = detail::parallel_fft_range_split(half, groups, threads);
                ASSERT_GE(split.piece, 16u) << n << ' ' << threads << ' ' << half;
                ASSERT_EQ(split.piece % 16, 0u);
                ASSERT_GE(split.per_group * split.piece, half);       // every k covered
                ASSERT_LT((split.per_group - 1) * split.piece, half);  // no empty item
            }
        }
    }
}

// Audit M2, end to end: a real pool of 4097 threads, so that pieces outnumber
// k values, must give the serial result bit for bit. Starting 4096 workers
// can exceed a per-process thread limit (macOS, CI run 50044315545:
// "thread constructor failed: Resource temporarily unavailable"); the
// constructor then reports it cleanly (ThreadPoolResources tests in
// tests/alloc), and this test is reported as skipped, never as passed. The
// split itself is covered for every pool size by the test above.
TEST(ThreadPool, ParallelFftWithMorePiecesThanValuesMatchesSerial) {
    const std::size_t n = std::size_t{1} << 15;  // FftPlan::parallel_min, the smallest threaded size
    const std::size_t threads = n / 8 + 1;
    std::unique_ptr<ThreadPool> pool_owner;
    try {
        pool_owner = std::make_unique<ThreadPool>(threads);
    } catch (const std::system_error& e) {
        if (e.code() != std::errc::resource_unavailable_try_again) throw;
        GTEST_SKIP() << "the platform refused to start " << threads - 1 << " worker threads (" << e.what()
                     << "); see the runner's thread limit in the CI log";
    }
    ThreadPool& pool = *pool_owner;
    const FftPlan<double> plan(n);
    const auto x = test::random_signal<double>(n, 17);
    std::vector<Complex<double>> serial(n), threaded(n);
    plan.execute(x, serial, Direction::forward, Normalization::backward);
    plan.execute(x, threaded, Direction::forward, Normalization::backward, pool);
    for (std::size_t i = 0; i < n; ++i) ASSERT_EQ(serial[i], threaded[i]) << i;
}

template <typename T>
class Threads : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(Threads, SampleTypes);

// The threaded execution performs exactly the serial butterflies (split by
// blocks and k-ranges), so the outputs must be bit-identical, for any number
// of threads and either kernel.
TYPED_TEST(Threads, ParallelTransformIsBitIdenticalToSerial) {
    using T = TypeParam;
    std::vector<SimdLevel> levels{SimdLevel::scalar};
    for (auto level : {SimdLevel::avx2, SimdLevel::avx512, SimdLevel::neon}) {
        if (simd_supported(level)) levels.push_back(level);
    }
    for (std::size_t threads : {2u, 3u, 8u}) {
        ThreadPool pool(threads);
        for (std::size_t n = 1u << 15; n <= (1u << 20); n *= 4) {
            const auto x = test::random_signal<T>(n, n + threads);
            for (auto level : levels) {
                const FftPlan<T> plan(n, FftTraversal::iterative, level);
                for (auto dir : {Direction::forward, Direction::inverse}) {
                    std::vector<Complex<T>> serial(n), parallel(n);
                    plan.execute(x, serial, dir);
                    plan.execute(x, parallel, dir, Normalization::backward, pool);
                    ASSERT_EQ(std::memcmp(serial.data(), parallel.data(), n * sizeof(Complex<T>)), 0)
                        << "n=" << n << " threads=" << threads;
                }
            }
        }
    }
}

TYPED_TEST(Threads, BatchIsBitIdenticalToRowByRow) {
    using T = TypeParam;
    ThreadPool pool(5);
    // 2^18: the path that splits each row between the threads.
    for (std::size_t n : {64u, 1000u, 1009u, 1u << 18}) {
        const std::size_t rows = n < 4096 ? 37 : 3;
        const auto x = test::random_signal<T>(n * rows, n);
        const FftPlan<T> plan(n);
        std::vector<Complex<T>> expected(n * rows), y(n * rows);
        for (std::size_t r = 0; r < rows; ++r) {
            plan.execute(std::span<const Complex<T>>(x).subspan(r * n, n), std::span<Complex<T>>(expected).subspan(r * n, n),
                         Direction::forward);
        }
        plan.execute_batch(x, y, Direction::forward, Normalization::backward, pool);
        ASSERT_EQ(std::memcmp(y.data(), expected.data(), y.size() * sizeof(Complex<T>)), 0) << "n=" << n;
    }
    const FftPlan<T> plan(8);
    std::vector<Complex<T>> bad(12), out(12);
    EXPECT_THROW(plan.execute_batch(bad, out, Direction::forward, Normalization::backward, pool), std::invalid_argument);
}

}  // namespace
}  // namespace mddsp
