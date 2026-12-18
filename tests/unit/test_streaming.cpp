#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "mddsp/filters/fft_filter.hpp"
#include "mddsp/filters/filter.hpp"
#include "mddsp/streaming/ring_buffer.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

// ---------------------------------------------------------------- ring buffer

TEST(SpscRingBuffer, PartialWritesAndReadsSignalBackpressure) {
    SpscRingBuffer<int> rb(5);
    const std::vector<int> a{1, 2, 3, 4, 5, 6, 7};
    EXPECT_EQ(rb.write(a), 5u);  // full after 5: the producer sees the short write
    EXPECT_EQ(rb.writable(), 0u);
    std::vector<int> out(3);
    EXPECT_EQ(rb.read(out), 3u);
    EXPECT_EQ(out, (std::vector<int>{1, 2, 3}));
    EXPECT_EQ(rb.write(std::span<const int>(a).subspan(5)), 2u);  // wraps around the end
    std::vector<int> rest(10);
    EXPECT_EQ(rb.read(rest), 4u);
    EXPECT_EQ(std::vector<int>(rest.begin(), rest.begin() + 4), (std::vector<int>{4, 5, 6, 7}));
    EXPECT_EQ(rb.read(rest), 0u);  // empty
    EXPECT_THROW(SpscRingBuffer<int>(0), std::invalid_argument);
}

// One producer and one consumer thread move 5 million consecutive integers in
// random chunk sizes through a small buffer; the consumer must see every
// value exactly once and in order.
TEST(SpscRingBuffer, TwoThreadsTransferEveryItemInOrder) {
    constexpr std::uint64_t total = 5'000'000;
    SpscRingBuffer<std::uint64_t> rb(1000);
    std::thread producer([&] {
        std::mt19937_64 rng(1);
        std::uniform_int_distribution<std::size_t> size(1, 300);
        std::vector<std::uint64_t> chunk;
        std::uint64_t next = 0;
        while (next < total) {
            chunk.resize(std::min<std::uint64_t>(size(rng), total - next));
            for (auto& v : chunk) v = next++;
            std::span<const std::uint64_t> pending(chunk);
            while (!pending.empty()) pending = pending.subspan(rb.write(pending));
        }
    });
    std::mt19937_64 rng(2);
    std::uniform_int_distribution<std::size_t> size(1, 300);
    std::vector<std::uint64_t> chunk(300);
    std::uint64_t expected = 0, errors = 0;
    while (expected < total) {
        const std::size_t n = rb.read(std::span<std::uint64_t>(chunk.data(), size(rng)));
        for (std::size_t i = 0; i < n; ++i) errors += chunk[i] != expected++;
    }
    producer.join();
    EXPECT_EQ(errors, 0u);
    EXPECT_EQ(rb.readable(), 0u);
}

// ---------------------------------------------------------------- overlap-save

TEST(FftFirFilter, ChoosesThePowerOfTwoAboveBlockPlusTaps) {
    EXPECT_EQ(next_smooth_size(7), 8u);  // still public API
    EXPECT_EQ(next_smooth_size(97), 100u);
    EXPECT_EQ(next_smooth_size(1001), 1024u);
    const std::vector<double> taps(129, 1.0), one(1, 1.0);
    EXPECT_EQ((FftFirFilter<double>(taps, 256).fft_size()), 512u);   // 384 -> 512
    EXPECT_EQ((FftFirFilter<double>(taps, 128).fft_size()), 256u);   // 256 exactly
    EXPECT_EQ((FftFirFilter<double>(one, 1).fft_size()), 2u);        // at least 2
}

template <typename T>
class FftFir : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(FftFir, SampleTypes);

// Each block's outputs are B samples of the circular convolution of the
// L-sample frame with the taps, which equal the linear convolution. Per block
// the error is bounded by the FFT-convolution bound (docs/mathematics/
// convolution.md §3) for the frame f and taps h, with b_r the real-FFT bound at
// length L, plus b_r||f||_1||h||_2 for the precomputed tap spectrum.
TYPED_TEST(FftFir, MatchesDirectFirWithinBound) {
    using T = TypeParam;
    for (auto [taps_n, block] : {std::pair{1u, 1u}, {16u, 64u}, {257u, 128u}, {1000u, 480u}}) {
        const auto hc = test::random_signal<T>(taps_n, taps_n);
        const auto xc = test::random_signal<T>(20 * block, block);
        std::vector<T> h(taps_n), x(20 * block);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] = hc[i].real();
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = xc[i].real();
        FftFirFilter<T> fast(h, block);
        std::vector<T> y(x.size());
        fast.process(x, y);

        const std::size_t l = fast.fft_size();
        const double u = test::unit_roundoff<T>();
        const FftPlan<T> half(l / 2);
        const double br = 2 * test::fft_bound_for<T>(half) + 2 * (8 * u + test::twiddle_error_bound<T>());
        double h1 = 0, h2 = 0;
        for (T v : h) { h1 += std::abs(static_cast<double>(v)); h2 += static_cast<double>(v) * v; }
        h2 = std::sqrt(h2);
        double err2 = 0, bound2 = 0;
        for (std::size_t b = 0; b < x.size() / block; ++b) {
            double f1 = 0, f2 = 0;
            const std::size_t end = (b + 1) * block;
            for (std::size_t i = end >= l ? end - l : 0; i < end; ++i) {
                f1 += std::abs(static_cast<double>(x[i]));
                f2 += static_cast<double>(x[i]) * x[i];
            }
            f2 = std::sqrt(f2);
            const double bb = std::sqrt(2.0) * (br * (f2 * h1 + f1 * h2) + (std::sqrt(2.0) * test::gamma(2, u) + br) * f1 * h2) +
                              br * f1 * h2;
            bound2 += bb * bb;
            for (std::size_t n = b * block; n < end; ++n) {
                double ref = 0;
                for (std::size_t k = 0; k < taps_n && k <= n; ++k) ref += static_cast<double>(h[k]) * x[n - k];
                err2 += std::pow(static_cast<double>(y[n]) - ref, 2);
            }
        }
        EXPECT_LE(std::sqrt(err2), std::sqrt(bound2)) << "taps " << taps_n << " block " << block;
    }
}

TYPED_TEST(FftFir, BlockInvariantInPlaceAndValidated) {
    using T = TypeParam;
    const auto hc = test::random_signal<T>(300, 1);
    std::vector<T> h(300), x(64 * 40);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] = hc[i].real();
    const auto xc = test::random_signal<T>(x.size(), 2);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = xc[i].real();
    FftFirFilter<T> whole(h, 64), pieces(h, 64), inplace(h, 64);
    std::vector<T> a(x.size()), b(x.size());
    whole.process(x, a);
    for (std::size_t pos = 0, len = 64; pos < x.size(); pos += len, len = (len % 320) + 64) {
        len = std::min(len, x.size() - pos);
        pieces.process(std::span<const T>(x.data() + pos, len), std::span<T>(b.data() + pos, len));
    }
    EXPECT_EQ(a, b);
    auto c = x;
    inplace.process(c, c);
    EXPECT_EQ(a, c);
    whole.reset();
    std::vector<T> again(x.size());
    whole.process(x, again);
    EXPECT_EQ(a, again);
    std::vector<T> odd(100), odd_out(100);
    EXPECT_THROW(whole.process(odd, odd_out), std::invalid_argument);
}

}  // namespace
}  // namespace mddsp
