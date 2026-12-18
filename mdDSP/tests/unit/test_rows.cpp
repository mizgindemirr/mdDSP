// Row views and multichannel filter banks (ADR-0018).
//
// Every property here is exact: a batch is a loop of the 1-D kernels, so each
// row must be bit-identical to the 1-D call, with or without threads, and a
// filter bank fed block by block must equal one 1-D filter per channel fed the
// whole signal.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mddsp/core/rows.hpp"
#include "mddsp/core/thread_pool.hpp"
#include "mddsp/filters/design.hpp"
#include "mddsp/filters/filter.hpp"
#include "mddsp/filters/filter_bank.hpp"

namespace mddsp {
namespace {

std::vector<double> noise(std::size_t n, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> d;
    std::vector<double> v(n);
    for (double& x : v) x = d(rng);
    return v;
}

std::vector<double> lowpass_sos() {
    // 4th-order Butterworth low-pass at 0.2 * Nyquist, flattened sections.
    design::IirSpec spec;
    spec.order = 4;
    spec.response = design::Response::lowpass;
    spec.edges_hz = {0.2};
    const auto sos = design::iir_sos(spec);
    std::vector<double> flat;
    for (const auto& s : sos) flat.insert(flat.end(), s.begin(), s.end());
    return flat;
}

TEST(RowView, RejectsOverlappingRowsAndNullData) {
    std::vector<double> buf(100);
    EXPECT_THROW(RowView<double>(buf.data(), 3, 10, 9), std::invalid_argument);
    EXPECT_THROW(RowView<double>(nullptr, 2, 10, 10), std::invalid_argument);
    EXPECT_NO_THROW(RowView<double>(buf.data(), 1, 10, 0));  // one row: stride unused
    EXPECT_NO_THROW(RowView<double>(nullptr, 0, 10, 10));    // empty batch
    const RowView<double> v(buf.data(), 3, 10, 30);
    EXPECT_EQ(v.row(2).data(), buf.data() + 60);
    EXPECT_EQ(v.end_address(), buf.data() + 70);
}

TEST(RowView, OverlapRulesAllowOnlyExactInPlaceOrDisjoint) {
    std::vector<float> buf(400);
    const auto a = RowView<float>::contiguous(buf.data(), 4, 50);
    const auto b = RowView<float>::contiguous(buf.data() + 200, 4, 50);
    const auto shifted = RowView<float>::contiguous(buf.data() + 1, 4, 50);
    EXPECT_NO_THROW(require_same_or_disjoint(RowView<const float>(a), a, "t"));
    EXPECT_NO_THROW(require_same_or_disjoint(RowView<const float>(a), b, "t"));
    EXPECT_THROW(require_same_or_disjoint(RowView<const float>(a), shifted, "t"), std::invalid_argument);
    EXPECT_FALSE(ranges_intersect(a, b));
    EXPECT_TRUE(ranges_intersect(a, shifted));
}

TEST(RowView, ReadOnlyRowsMayOverlapWritableRowsMayNot) {
    std::vector<double> buf(100);
    // Sliding windows of 10 with hop 4: fine for reading, rejected for writing.
    EXPECT_NO_THROW(RowView<const double>(buf.data(), 23, 10, 4));
    EXPECT_NO_THROW(RowView<const double>(buf.data(), 5, 10, 0));  // broadcast row
    EXPECT_THROW(RowView<double>(buf.data(), 23, 10, 4), std::invalid_argument);
    const RowView<const double> w(buf.data(), 23, 10, 4);
    EXPECT_EQ(w.end_address(), buf.data() + 22 * 4 + 10);
}

TEST(RowView, RejectsExtentsThatOverflowTheAddressSpace) {
    std::vector<float> buf(4);
    const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2;
    EXPECT_THROW(RowView<float>(buf.data(), 3, 4, huge), std::invalid_argument);       // (r-1)*s wraps
    EXPECT_THROW(RowView<const float>(buf.data(), 1, huge, huge), std::invalid_argument);  // n*sizeof wraps
    EXPECT_THROW(RowView<float>(buf.data(), std::numeric_limits<std::size_t>::max(), 4, 4), std::invalid_argument);
}

TEST(RowView, EmptyRowsNeverOffsetANullPointer) {
    const RowView<double> v(nullptr, 7, 0, 12345);
    EXPECT_EQ(v.stride(), 0u);
    EXPECT_EQ(v.row(6).data(), nullptr);
    EXPECT_EQ(v.begin_address(), v.end_address());
    EXPECT_FALSE(ranges_intersect(v, v));
}

TEST(RowView, InPlaceMustMatchTypeLengthAndStride) {
    std::vector<float> buf(400);
    const auto a = RowView<float>::contiguous(buf.data(), 4, 50);
    // Same start, rows and stride, but shorter rows: not in-place, and overlapping.
    const RowView<float> shorter(buf.data(), 4, 40, 50);
    EXPECT_THROW(require_same_or_disjoint(RowView<const float>(a), shorter, "t"), std::invalid_argument);
    // Same start and row count, different stride.
    const RowView<float> wider(buf.data(), 4, 50, 100);
    EXPECT_THROW(require_same_or_disjoint(RowView<const float>(a), wider, "t"), std::invalid_argument);
    // Same bytes reinterpreted as another element type.
    const auto as_int = RowView<std::int32_t>::contiguous(reinterpret_cast<std::int32_t*>(buf.data()), 4, 50);
    EXPECT_THROW(require_same_or_disjoint(RowView<const float>(a), as_int, "t"), std::invalid_argument);
    EXPECT_NO_THROW(require_same_or_disjoint(RowView<const float>(a), a, "t"));
}

TEST(ForEachRow, VisitsEveryRowOnceSeriallyAndOnAPool) {
    ThreadPool pool(4);
    for (ThreadPool* p : {static_cast<ThreadPool*>(nullptr), &pool}) {
        std::vector<int> hits(1000, 0);
        for_each_row(hits.size(), p, [&](std::size_t i) { ++hits[i]; });
        for (int h : hits) EXPECT_EQ(h, 1);
    }
    EXPECT_THROW(for_each_row(8, &pool, [](std::size_t i) {
                     if (i == 5) throw std::runtime_error("row 5");
                 }),
                 std::runtime_error);
}

// A strided batch (row stride > length) filtered by a bank equals one 1-D
// filter per channel, block by block, bit for bit; also with threads.
TEST(FilterBank, StridedBlocksEqualPerChannelFiltersExactly) {
    constexpr std::size_t channels = 6, n = 1000, stride = 1037;
    const auto sos = lowpass_sos();
    const auto x = noise(channels * stride, 11);
    std::vector<std::vector<double>> expected(channels);
    for (std::size_t c = 0; c < channels; ++c) {
        SosFilter<double> f(sos);
        expected[c].resize(n);
        f.process(std::span<const double>(x.data() + c * stride, n), expected[c]);
    }
    ThreadPool pool(3);
    for (ThreadPool* p : {static_cast<ThreadPool*>(nullptr), &pool}) {
        FilterBank<SosFilter<double>> bank(SosFilter<double>(sos), channels);
        std::vector<double> y(channels * stride, -1.0);
        // Uneven blocks: 1, 137, 400, rest.
        const std::size_t cuts[] = {0, 1, 138, 538, n};
        for (std::size_t b = 0; b + 1 < std::size(cuts); ++b) {
            const std::size_t len = cuts[b + 1] - cuts[b];
            const RowView<const double> in(x.data() + cuts[b], channels, len, stride);
            const RowView<double> out(y.data() + cuts[b], channels, len, stride);
            bank.process(in, out, p);
        }
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t i = 0; i < n; ++i) ASSERT_EQ(y[c * stride + i], expected[c][i]) << c << " " << i;
            for (std::size_t i = n; i < stride; ++i) ASSERT_EQ(y[c * stride + i], -1.0);  // gaps untouched
        }
    }
}

TEST(FilterBank, InPlaceEqualsOutOfPlaceAndChannelsAreIndependent) {
    constexpr std::size_t channels = 3, n = 512;
    const std::vector<float> taps{0.25f, 0.5f, 0.25f, -0.125f};
    std::vector<float> x(channels * n);
    const auto d = noise(x.size(), 5);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(d[i]);
    // Channel 1 is silent: its output must stay exactly zero.
    std::fill(x.begin() + n, x.begin() + 2 * n, 0.0f);

    FilterBank<FirFilter<float>> a(FirFilter<float>(taps), channels);
    FilterBank<FirFilter<float>> b(FirFilter<float>(taps), channels);
    std::vector<float> y(x.size());
    a.process(RowView<const float>::contiguous(x.data(), channels, n), RowView<float>::contiguous(y.data(), channels, n));
    std::vector<float> z = x;
    b.process(RowView<const float>::contiguous(z.data(), channels, n), RowView<float>::contiguous(z.data(), channels, n));
    EXPECT_EQ(y, z);
    for (std::size_t i = n; i < 2 * n; ++i) ASSERT_EQ(y[i], 0.0f);
}

TEST(FilterBank, ValidatesShapesAndOverlap) {
    FilterBank<FirFilter<double>> bank(FirFilter<double>(std::vector<double>{1.0, 0.5}), 2);
    std::vector<double> buf(100);
    const auto in = RowView<const double>::contiguous(buf.data(), 2, 40);
    EXPECT_THROW(bank.process(in, RowView<double>::contiguous(buf.data() + 50, 3, 10)), std::invalid_argument);
    EXPECT_THROW(bank.process(in, RowView<double>::contiguous(buf.data() + 50, 2, 20)), std::invalid_argument);
    EXPECT_THROW(bank.process(in, RowView<double>::contiguous(buf.data() + 1, 2, 40)), std::invalid_argument);
    EXPECT_THROW((FilterBank<FirFilter<double>>(FirFilter<double>(std::vector<double>{1.0}), 0)), std::invalid_argument);
}

// Distinct banks used from distinct threads at the same time give the serial result.
TEST(FilterBank, ConcurrentBanksOnDistinctThreads) {
    constexpr std::size_t channels = 4, n = 4096;
    const auto sos = lowpass_sos();
    const auto x = noise(channels * n, 3);
    std::vector<double> reference(x.size());
    FilterBank<SosFilter<double>>(SosFilter<double>(sos), channels)
        .process(RowView<const double>::contiguous(x.data(), channels, n),
                 RowView<double>::contiguous(reference.data(), channels, n));
    std::vector<std::vector<double>> results(8, std::vector<double>(x.size()));
    std::vector<std::thread> threads;
    for (auto& r : results) {
        threads.emplace_back([&, out = r.data()] {
            FilterBank<SosFilter<double>> bank(SosFilter<double>(sos), channels);
            bank.process(RowView<const double>::contiguous(x.data(), channels, n),
                         RowView<double>::contiguous(out, channels, n));
        });
    }
    for (auto& t : threads) t.join();
    for (const auto& r : results) EXPECT_EQ(r, reference);
}

}  // namespace
}  // namespace mddsp
