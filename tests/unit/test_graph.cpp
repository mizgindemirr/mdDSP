// Processing graph (ADR-0015): identical output to the hand-written chain,
// fusion, buffer reuse, allocation-free processing, profiling, errors.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "mddsp/filters/fft_filter.hpp"
#include "mddsp/filters/filter.hpp"
#include "mddsp/graph/graph.hpp"

#if defined(_MSC_VER) && defined(_DEBUG)
#include <crtdbg.h>
#endif

namespace mddsp {
namespace {

template <Real T>
std::vector<T> noise(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    std::vector<T> x(n);
    for (auto& v : x) v = static_cast<T>(d(rng));
    return x;
}

// Two stable second-order sections (row layout b0 b1 b2 a0 a1 a2).
template <Real T>
std::vector<T> sections() {
    return {T(0.0675), T(0.135), T(0.0675), T(1), T(-1.1429), T(0.4128),
            T(0.25), T(-0.1), T(0.05), T(2), T(-0.6), T(0.3)};
}

template <Real T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <typename T>
class GraphTest : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(GraphTest, SampleTypes);

// in -> fir -> gain -> offset -> clip -> sos -> abs -> square -> out, against
// the same processors and loops written by hand, over several blocks (state
// carried across blocks), for both FIR methods.
TYPED_TEST(GraphTest, ChainMatchesHandWrittenProcessorsBitForBit) {
    using T = TypeParam;
    const std::size_t block = 96, blocks = 7;
    const auto taps = noise<T>(37, 1);
    const auto sos = sections<T>();
    const auto x = noise<T>(block * blocks, 2);
    for (auto method : {FirMethod::direct, FirMethod::overlap_save}) {
        Graph<T> g(block);
        auto in = g.input();
        auto v = g.add_fir(in, taps, method);
        v = g.add_gain(v, T(0.75));
        v = g.add_offset(v, T(-0.125));
        v = g.add_clip(v, T(-0.5), T(0.6));
        v = g.add_sos(v, sos);
        v = g.add_abs(v);
        v = g.add_square(v);
        g.output(v);
        g.compile();
        EXPECT_EQ(g.buffer_count(), 1u) << g.describe();
        EXPECT_NE(g.describe().find("gain+offset+clip"), std::string::npos) << g.describe();
        EXPECT_NE(g.describe().find("abs+square"), std::string::npos) << g.describe();

        FirFilter<T> fir_d(taps);
        FftFirFilter<T> fir_o(taps, block);
        SosFilter<T> iir(sos);
        std::vector<T> expected(x.size()), got(x.size()), tmp(block);
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::span<const T> xb(x.data() + b * block, block);
            if (method == FirMethod::direct) {
                fir_d.process(xb, tmp);
            } else {
                fir_o.process(xb, tmp);
            }
            for (auto& s : tmp) {
                s = s * T(0.75);
                s = s + T(-0.125);
                s = s < T(-0.5) ? T(-0.5) : (s > T(0.6) ? T(0.6) : s);
            }
            iir.process(tmp, tmp);
            for (std::size_t i = 0; i < block; ++i) {
                const T a = std::abs(tmp[i]);
                expected[b * block + i] = a * a;
            }
            g.process(xb, std::span<T>(got.data() + b * block, block));
        }
        EXPECT_TRUE(same_bits(expected, got)) << "method " << static_cast<int>(method);
    }
}

// Fusion changes memory traffic only: the unfused graph gives the same bits.
TYPED_TEST(GraphTest, FusionDoesNotChangeTheOutput) {
    using T = TypeParam;
    const std::size_t block = 200;
    const auto x = noise<T>(block * 4, 21);
    std::vector<T> fused(x.size()), plain(x.size());
    for (bool fuse : {true, false}) {
        Graph<T> g(block);
        g.set_fusion(fuse);
        auto v = g.add_gain(g.add_sos(g.input(), sections<T>()), T(3));
        v = g.add_square(g.add_abs(g.add_offset(g.add_clip(v, T(-0.7), T(0.7)), T(0.01))));
        g.output(g.add_sum(v, g.add_gain(v, T(-0.5))));
        g.compile();
        EXPECT_EQ(g.describe().find('+') != std::string::npos, fuse) << g.describe();
        auto& y = fuse ? fused : plain;
        for (std::size_t b = 0; b < 4; ++b) {
            g.process(std::span<const T>(x.data() + b * block, block), std::span<T>(y.data() + b * block, block));
        }
    }
    EXPECT_TRUE(same_bits(fused, plain));
}

// A diamond with fan-out, two inputs and two outputs (one of them an input
// passed through), against hand-written code.
TYPED_TEST(GraphTest, DiamondWithTwoInputsAndOutputs) {
    using T = TypeParam;
    const std::size_t block = 64;
    const auto h1 = noise<T>(9, 3), h2 = noise<T>(21, 4);
    const auto x = noise<T>(block * 3, 5), y = noise<T>(block * 3, 6);
    Graph<T> g(block);
    auto in_x = g.input(), in_y = g.input();
    auto a = g.add_fir(in_x, h1, FirMethod::direct);
    auto b = g.add_fir(in_x, h2, FirMethod::direct);
    auto c = g.add_mix(a, T(0.5), b, T(-0.25));
    auto d = g.add_product(c, in_y);
    auto e = g.add_sum(d, a);
    g.output(e);
    g.output(in_y);
    g.output(a);
    g.compile();
    EXPECT_LE(g.buffer_count(), 2u) << g.describe();

    FirFilter<T> f1(h1), f2(h2);
    std::vector<T> ta(block), tb(block);
    for (std::size_t blk = 0; blk < 3; ++blk) {
        const std::span<const T> xb(x.data() + blk * block, block), yb(y.data() + blk * block, block);
        f1.process(xb, ta);
        f2.process(xb, tb);
        std::vector<T> expected(block);
        for (std::size_t i = 0; i < block; ++i) {
            const T p = T(0.5) * ta[i];
            const T q = T(-0.25) * tb[i];
            const T mix = p + q;
            expected[i] = mix * yb[i] + ta[i];
        }
        std::vector<T> o0(block), o1(block), o2(block);
        const std::span<const T> ins[] = {xb, yb};
        const std::span<T> outs[] = {o0, o1, o2};
        g.process(ins, outs);
        EXPECT_TRUE(same_bits(expected, o0)) << "block " << blk;
        EXPECT_TRUE(same_bits(std::vector<T>(yb.begin(), yb.end()), o1));
        EXPECT_TRUE(same_bits(ta, o2));
    }
}

TYPED_TEST(GraphTest, ResetRestoresTheInitialState) {
    using T = TypeParam;
    const std::size_t block = 32;
    const auto x = noise<T>(block, 7);
    Graph<T> g(block);
    g.output(g.add_sos(g.add_fir(g.input(), noise<T>(5, 8)), sections<T>()));
    g.compile();
    std::vector<T> first(block), again(block);
    g.process(x, first);
    g.process(x, again);
    EXPECT_FALSE(same_bits(first, again));  // state carried over
    g.reset();
    g.process(x, again);
    EXPECT_TRUE(same_bits(first, again));
}

TYPED_TEST(GraphTest, ProfilesEveryStep) {
    using T = TypeParam;
    const std::size_t block = 128;
    Graph<T> g(block);
    g.output(g.add_gain(g.add_fir(g.input(), noise<T>(16, 9)), T(2)));
    g.compile();
    g.set_profiling(true);
    const auto x = noise<T>(block, 10);
    std::vector<T> y(block);
    for (int i = 0; i < 10; ++i) g.process(x, y);
    const auto p = g.profile();
    ASSERT_EQ(p.size(), 2u);
    for (const auto& s : p) {
        EXPECT_EQ(s.calls, 10u) << s.name;
        // >= 0, not > 0: ten calls of a 128-sample step can fit inside one
        // tick of the clock (100 ns on Windows), which made this flaky.
        EXPECT_GE(s.total_ns, 0.0) << s.name;
    }
    g.clear_profile();
    EXPECT_EQ(g.profile()[0].calls, 0u);
}

TEST(Graph, RejectsInvalidUse) {
    Graph<float> g(16);
    EXPECT_THROW(Graph<float>(0), std::invalid_argument);
    EXPECT_THROW(g.compile(), std::logic_error);  // no output
    auto in = g.input();
    EXPECT_THROW(g.add_gain(42, 1.0f), std::invalid_argument);
    // Audit H1: the internal "no operand" marker is not a node id either.
    constexpr Graph<float>::Node marker = 0xFFFFFFFFu;
    EXPECT_THROW(g.add_gain(marker, 1.0f), std::invalid_argument);
    EXPECT_THROW(g.add_fir(marker, std::vector<float>{1.0f}), std::invalid_argument);
    EXPECT_THROW(g.add_sum(in, marker), std::invalid_argument);
    EXPECT_THROW(g.add_product(marker, in), std::invalid_argument);
    EXPECT_THROW(g.add_mix(in, 1.0f, marker, 1.0f), std::invalid_argument);
    EXPECT_THROW(g.output(marker), std::invalid_argument);
    EXPECT_THROW(g.add_clip(in, 1.0f, -1.0f), std::invalid_argument);
    const std::vector<float> bad_sos(5, 1.0f);
    EXPECT_THROW(g.add_sos(in, bad_sos), std::invalid_argument);
    g.output(g.add_gain(in, 2.0f));
    std::vector<float> a(16), b(16), c(8);
    EXPECT_THROW(g.process(a, b), std::logic_error);  // not compiled
    g.compile();
    EXPECT_THROW(g.compile(), std::logic_error);
    EXPECT_THROW(g.add_gain(in, 1.0f), std::logic_error);
    EXPECT_THROW(g.process(a, c), std::invalid_argument);
    EXPECT_THROW(g.process(a, a), std::invalid_argument);  // output overlaps input
    g.process(a, b);
}

TEST(Graph, FirMethodChoiceFollowsTheBuiltinCostModel) {
    // Short blocks: direct form was faster for every measured tap count.
    EXPECT_EQ(choose_fir_method(4096, 16, false), FirMethod::direct);
    EXPECT_EQ(choose_fir_method(8, 1024, true), FirMethod::direct);
    EXPECT_EQ(choose_fir_method(4096, 1024, false), FirMethod::overlap_save);
    for (bool dp : {false, true}) {
        const auto model = builtin_fir_cost_model(dp);
        for (std::size_t block : {16u, 96u, 384u, 1000u, 4096u}) {
            for (std::size_t taps = 1; taps <= 8192; taps = taps * 3 / 2 + 1) {
                const auto expected = model.overlap_save_ns(taps, block) < model.direct_ns(taps) ? FirMethod::overlap_save
                                                                                                 : FirMethod::direct;
                EXPECT_EQ(choose_fir_method(taps, block, dp), expected) << block << " " << taps;
            }
        }
    }
}

#if defined(_MSC_VER) && defined(_DEBUG)
// Debug CRT accounting: process() must not allocate (lTotalCount is the
// cumulative number of bytes allocated).
TEST(Graph, ProcessDoesNotAllocate) {
    const std::size_t block = 256;
    Graph<float> g(block);
    auto in = g.input();
    auto a = g.add_fir(in, noise<float>(300, 11), FirMethod::overlap_save);
    auto b = g.add_fir(in, noise<float>(30, 12), FirMethod::direct);
    g.output(g.add_clip(g.add_mix(a, 0.5f, g.add_sos(b, sections<float>()), 0.5f), -1.0f, 1.0f));
    g.compile();
    g.set_profiling(true);
    const auto x = noise<float>(block, 13);
    std::vector<float> y(block);
    g.process(x, y);  // warm-up
    _CrtMemState before, after;
    _CrtMemCheckpoint(&before);
    for (int i = 0; i < 50; ++i) g.process(x, y);
    _CrtMemCheckpoint(&after);
    EXPECT_EQ(before.lTotalCount, after.lTotalCount);
}
#endif

}  // namespace
}  // namespace mddsp
