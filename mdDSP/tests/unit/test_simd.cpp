#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>

#include <cstring>
#include <limits>
#include <vector>

#include "mddsp/filters/filter.hpp"
#include "mddsp/transforms/fft.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

template <typename T>
class Simd : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(Simd, SampleTypes);

std::vector<SimdLevel> available_levels() {
    std::vector<SimdLevel> levels{SimdLevel::scalar};
    for (auto l : {SimdLevel::avx2, SimdLevel::avx512, SimdLevel::neon}) {
        if (simd_supported(l)) levels.push_back(l);
    }
    return levels;
}

TEST(Simd, AutomaticPicksASupportedLevel) {
    EXPECT_TRUE(simd_supported(SimdLevel::scalar));
    const FftPlan<double> p(1024);
    EXPECT_NE(p.simd_level(), SimdLevel::automatic);
    EXPECT_TRUE(simd_supported(p.simd_level()));
    std::printf("[ info ] SIMD levels available: scalar%s%s%s; automatic chooses %d\n",
                simd_supported(SimdLevel::avx2) ? ", avx2" : "", simd_supported(SimdLevel::avx512) ? ", avx512" : "",
                simd_supported(SimdLevel::neon) ? ", neon" : "", static_cast<int>(p.simd_level()));
}

// On AArch64 the NEON kernels are compiled in (src/CMakeLists.txt) and must be
// what automatic selection runs; this turns "NEON ran in CI" from an
// inference into an assertion (Phase 9.7). Skipped on other processors.
TEST(Simd, AArch64SelectsNeon) {
#if defined(__aarch64__) || defined(_M_ARM64)
    EXPECT_TRUE(simd_supported(SimdLevel::neon));
    EXPECT_EQ(FftPlan<float>(1024).simd_level(), SimdLevel::neon);
    EXPECT_EQ(FftPlan<double>(1024).simd_level(), SimdLevel::neon);
    std::printf("[ info ] AArch64: automatic SIMD level is NEON\n");
#else
    EXPECT_FALSE(simd_supported(SimdLevel::neon));
    GTEST_SKIP() << "not an AArch64 processor";
#endif
}

// ADR-0012: every vector kernel performs the scalar kernel's operations in the
// same order, so the outputs must be identical bit for bit, for every size
// (including the sizes where kernels fall back to narrower ones), both
// directions and both traversals.
TYPED_TEST(Simd, AllLevelsAreBitIdenticalToScalar) {
    using T = TypeParam;
    const auto levels = available_levels();
    for (std::size_t n = 1; n <= (1u << 18); n *= 2) {
        const auto x = test::random_signal<T>(n, n + 77);
        for (auto traversal : {FftTraversal::iterative, FftTraversal::recursive}) {
            const FftPlan<T> reference(n, traversal, SimdLevel::scalar);
            for (auto dir : {Direction::forward, Direction::inverse}) {
                std::vector<Complex<T>> expected(n);
                reference.execute(x, expected, dir);
                for (auto level : levels) {
                    const FftPlan<T> plan(n, traversal, level);
                    std::vector<Complex<T>> y(n);
                    plan.execute(x, y, dir);
                    ASSERT_EQ(std::memcmp(y.data(), expected.data(), n * sizeof(Complex<T>)), 0)
                        << "n=" << n << " level=" << static_cast<int>(level);
                }
            }
        }
    }
}

// Bluestein sizes run their convolution through a power-of-two inner plan with
// the same SIMD level: also bit-identical.
TYPED_TEST(Simd, BluesteinIsBitIdenticalAcrossLevels) {
    using T = TypeParam;
    for (std::size_t n : {17u, 1009u, 4097u}) {
        const auto x = test::random_signal<T>(n, n);
        std::vector<Complex<T>> expected(n), y(n);
        FftPlan<T>(n, FftTraversal::iterative, SimdLevel::scalar).execute(x, expected, Direction::forward);
        for (auto level : available_levels()) {
            FftPlan<T>(n, FftTraversal::iterative, level).execute(x, y, Direction::forward);
            ASSERT_EQ(std::memcmp(y.data(), expected.data(), n * sizeof(Complex<T>)), 0) << "n=" << n;
        }
    }
}

// The FIR dot product follows one canonical summation order in the scalar and
// the AVX2 kernel (ADR-0012): outputs must agree bit for bit for every tap
// count, including the partial last block of 8.
TYPED_TEST(Simd, FirKernelsAreBitIdentical) {
    using T = TypeParam;
    const SimdLevel level = simd_supported(SimdLevel::avx2)   ? SimdLevel::avx2
                            : simd_supported(SimdLevel::neon) ? SimdLevel::neon
                                                              : SimdLevel::scalar;
    if (level == SimdLevel::scalar) GTEST_SKIP() << "no vector FIR kernel on this processor";
    const auto xc = test::random_signal<T>(3000, 5);
    std::vector<T> x(xc.size());
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = xc[i].real();
    for (std::size_t taps = 1; taps <= 70; ++taps) {
        const auto hc = test::random_signal<T>(taps, taps);
        std::vector<T> h(taps);
        for (std::size_t i = 0; i < taps; ++i) h[i] = hc[i].real();
        FirFilter<T> scalar(h, SimdLevel::scalar), vector(h, level), pieces(h, level);
        std::vector<T> a(x.size()), b(x.size()), c(x.size());
        scalar.process(x, a);
        vector.process(x, b);
        // Odd piece lengths exercise the 4-output kernel's remainder path.
        for (std::size_t pos = 0, len = 1; pos < x.size(); pos += len, len = len % 13 + 2) {
            len = std::min(len, x.size() - pos);
            pieces.process(std::span<const T>(x).subspan(pos, len), std::span<T>(c).subspan(pos, len));
        }
        ASSERT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(T)), 0) << "taps=" << taps;
        ASSERT_EQ(std::memcmp(a.data(), c.data(), a.size() * sizeof(T)), 0) << "taps=" << taps << " (pieces)";
    }
}

}  // namespace
}  // namespace mddsp

namespace mddsp {
namespace {

// Subnormal inputs and outputs (no flush-to-zero anywhere): every level must
// still give the scalar bits (audit: previously untested).
template <typename T>
class SimdSubnormal : public ::testing::Test {};
using SubnormalTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(SimdSubnormal, SubnormalTypes);

TYPED_TEST(SimdSubnormal, KernelsAgreeOnSubnormalData) {
    using T = TypeParam;
    const T tiny = std::numeric_limits<T>::denorm_min() * T(64);
    for (std::size_t n : {std::size_t{64}, std::size_t{4096}}) {
        auto x = test::random_signal<T>(n, 31);
        for (auto& v : x) v = {v.real() * tiny, v.imag() * tiny};
        const FftPlan<T> scalar(n, FftTraversal::iterative, SimdLevel::scalar);
        std::vector<Complex<T>> ref(n);
        scalar.execute(x, ref, Direction::forward);
        for (auto level : {SimdLevel::avx2, SimdLevel::avx512, SimdLevel::neon}) {
            if (!simd_supported(level)) continue;
            const FftPlan<T> plan(n, FftTraversal::iterative, level);
            std::vector<Complex<T>> y(n);
            plan.execute(x, y, Direction::forward);
            ASSERT_EQ(std::memcmp(ref.data(), y.data(), n * sizeof(Complex<T>)), 0)
                << "n=" << n << " level=" << static_cast<int>(level);
        }
    }
}

}  // namespace
}  // namespace mddsp
