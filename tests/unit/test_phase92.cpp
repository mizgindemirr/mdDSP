// Regression tests for the C++-only items fixed in Phase 9.2
// (docs/audit/phase9-numerical-validation.md; Low items of
// docs/audit/phase9-architecture-audit.md). Each fails on the code before
// its fix.

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mddsp/audio/features.hpp"
#include "mddsp/audio/resample.hpp"
#include "mddsp/backends/cuda.hpp"
#include "mddsp/core/thread_pool.hpp"
#include "mddsp/filters/fft_filter.hpp"
#include "mddsp/graph/graph.hpp"
#include "mddsp/transforms/dct.hpp"
#include "mddsp/transforms/fft.hpp"
#include "mddsp/transforms/real_fft.hpp"
#include "mddsp/transforms/stft.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

// L2: the serial path stopped at the first exception, the parallel path ran
// every item. Both now run every item and rethrow the first exception.
TEST(Phase92, ThreadPoolRunsEveryItemOnEveryPath) {
    for (std::size_t threads : {1u, 4u}) {
        ThreadPool pool(threads);
        std::atomic<int> done{0};
        EXPECT_THROW(pool.parallel_for(100, [&](std::size_t i) {
            done.fetch_add(1);
            if (i == 0) throw std::runtime_error("first");
        }), std::runtime_error);
        EXPECT_EQ(done.load(), 100) << threads;
    }
}

// L3: a moved-from Graph dereferenced a null pointer.
TEST(Phase92, MovedFromGraphIsEmptyAndThrows) {
    Graph<float> g(16);
    Graph<float> h(std::move(g));
    EXPECT_EQ(g.block_size(), 0u);  // NOLINT(bugprone-use-after-move): the behaviour under test
    EXPECT_FALSE(g.compiled());
    EXPECT_EQ(g.buffer_count(), 0u);
    g.reset();
    EXPECT_THROW(static_cast<void>(g.input()), std::logic_error);
    EXPECT_THROW(g.compile(), std::logic_error);
    EXPECT_EQ(h.block_size(), 16u);
}

// L6: workspaces and outputs overlapping the input were not detected.
TEST(Phase92, OverlappingWorkspacesAndOutputsAreRejected) {
    const RealFftPlan<double> plan(2018);  // half size 1009: Bluestein, needs a workspace
    ASSERT_GT(plan.workspace_size(), 0u);
    std::vector<Complex<double>> buf(plan.spectrum_size() + plan.workspace_size() + 8);
    const std::vector<double> x(2018, 1.0);
    const std::span<Complex<double>> out(buf.data(), plan.spectrum_size());
    const std::span<Complex<double>> ws(buf.data() + 4, plan.workspace_size());
    EXPECT_THROW(plan.forward(x, out, Normalization::backward, ws), std::invalid_argument);

    std::vector<Complex<double>> z(16);
    const std::span<const double> x_over_z(reinterpret_cast<const double*>(z.data()), 16);
    EXPECT_THROW(analytic_signal<double>(x_over_z, z), std::invalid_argument);

    const std::vector<double> w(16, 1.0);
    const Stft<double> stft(w, 8);
    std::vector<Complex<double>> spectra(3 * stft.bins());
    const std::span<double> y(reinterpret_cast<double*>(spectra.data()), stft.signal_length(3));
    EXPECT_THROW(stft.synthesize(spectra, y), std::invalid_argument);
}

// L8: the inner plan was built first and reported half the size.
TEST(Phase92, PlanSizesAreValidatedBeforeInnerPlans) {
    try {
        RealFftPlan<double> p(std::size_t{1} << 33);
        FAIL() << "no exception";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find(std::to_string(std::size_t{1} << 33)), std::string::npos) << e.what();
    }
    EXPECT_THROW(Stft<double>(std::vector<double>{}, 1), std::invalid_argument);
}

// L9, L10: plans report the traversal and SIMD level they actually use.
TEST(Phase92, FftPlanReportsWhatItRuns) {
    const FftPlan<double> mixed(12, FftTraversal::recursive);
    EXPECT_EQ(mixed.traversal(), FftTraversal::iterative);
    EXPECT_EQ(mixed.simd_level(), SimdLevel::scalar);
    const FftPlan<double> radix2(16, FftTraversal::recursive);
    EXPECT_EQ(radix2.traversal(), FftTraversal::recursive);
}

// L11: batch * size wrapped around to a small workspace size.
TEST(Phase92, CudaWorkspaceSizeDoesNotWrap) {
    if (!cuda::available()) GTEST_SKIP() << "no CUDA backend or device";
    const cuda::FftPlan<float> plan(std::size_t{1} << 20);
    if (plan.workspace_size(1) == 0) GTEST_SKIP() << "single-pass plan: no workspace";
    EXPECT_EQ(plan.workspace_size(std::size_t{1} << 62), std::numeric_limits<std::size_t>::max());
}

// L24: a filter bank with filters == 0 was ignored.
TEST(Phase92, SpectrogramBankNeedsFilters) {
    audio::SpectrogramOptions o;
    o.n_fft = 16;
    o.hop = 4;
    const std::vector<double> bank(9, 1.0);
    EXPECT_THROW(audio::SpectrogramPlan<double>(o, bank, 0), std::invalid_argument);
}

// L25: the filter length overflowed (1.8e18 gave 9 taps) and a padding loop
// did not finish for large ratios.
TEST(Phase92, ResampleRejectsAbsurdRatiosAndPadsInClosedForm) {
    EXPECT_THROW(static_cast<void>(resample_filter(1800000000000000000ull, 1)), std::invalid_argument);
    const std::vector<double> x(100, 1.0);
    // A large but valid ratio: the padding is computed, not searched.
    const auto y = resample_poly<double>(x, 1, 50000);
    EXPECT_EQ(y.size(), 1u);
}

// L26: next_smooth_size(SIZE_MAX) never returned.
TEST(Phase92, NextSmoothSizeTerminates) {
    EXPECT_THROW(static_cast<void>(next_smooth_size(std::numeric_limits<std::size_t>::max())), std::length_error);
    EXPECT_EQ(next_smooth_size(0), 1u);
    EXPECT_EQ(next_smooth_size(97), 100u);
    {  // near the top of the range: a smooth value >= the input, found without a search
        const std::size_t big = (std::size_t{1} << 62) + 1;
        std::size_t s = next_smooth_size(big), m = s;
        EXPECT_GE(s, big);
        for (std::size_t p : {2u, 3u, 5u}) {
            while (m % p == 0) m /= p;
        }
        EXPECT_EQ(m, 1u);
    }
    for (std::size_t n = 1; n < 2000; ++n) {
        const std::size_t s = next_smooth_size(n);
        std::size_t m = s;
        for (std::size_t p : {2u, 3u, 5u}) {
            while (m % p == 0) m /= p;
        }
        ASSERT_EQ(m, 1u) << n;
        ASSERT_GE(s, n);
        for (std::size_t k = n; k < s; ++k) {  // nothing smaller qualifies
            std::size_t r = k;
            for (std::size_t p : {2u, 3u, 5u}) {
                while (r % p == 0) r /= p;
            }
            ASSERT_NE(r, 1u) << n << " " << k;
        }
    }
}

}  // namespace
}  // namespace mddsp
