// Boundary tests with guard pages (Phase 9.8): buffers sit directly against an
// inaccessible page, so a read or write one element past either end faults,
// including accesses by SIMD instructions that sanitizers do not see. Every
// SIMD level the processor supports is tested, for lengths around each vector
// width, with data at the end and at the beginning of a page (the latter at
// several misalignments), and results are compared with the scalar path.

#include <gtest/gtest.h>

#include <complex>
#include <cstring>
#include <vector>

#include "filters/fir_kernels.hpp"
#include "guard_pages.hpp"
#include "mddsp/mddsp.hpp"
#include "test_support.hpp"

namespace mddsp {
namespace {

using test::GuardedBuffer;
using test::Placement;

template <typename T>
class GuardPages : public ::testing::Test {};
using SampleTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(GuardPages, SampleTypes);

std::vector<SimdLevel> levels() {
    std::vector<SimdLevel> l{SimdLevel::scalar};
    for (auto s : {SimdLevel::avx2, SimdLevel::avx512, SimdLevel::neon})
        if (simd_supported(s)) l.push_back(s);
    return l;
}

template <typename T>
std::vector<T> real_values(std::size_t n, std::uint64_t seed) {
    const auto c = test::random_signal<T>(n, seed);
    std::vector<T> r(n);
    for (std::size_t i = 0; i < n; ++i) r[i] = c[i].real();
    return r;
}

template <typename T>
struct Kernels {
    detail::BlockKernel<T> block;
    detail::DotKernel<T> dot;
    const char* name;
};

template <typename T>
std::vector<Kernels<T>> fir_kernels() {
    std::vector<Kernels<T>> k{{&detail::fir_block_scalar<T>, &detail::dot_canonical_scalar<T>, "scalar"}};
    if constexpr (sizeof(T) == 4) {
        if (detail::fir_block_avx2_f32() && simd_supported(SimdLevel::avx2))
            k.push_back({detail::fir_block_avx2_f32(), detail::dot_canonical_avx2_f32(), "avx2"});
        if (detail::fir_block_neon_f32() && simd_supported(SimdLevel::neon))
            k.push_back({detail::fir_block_neon_f32(), detail::dot_canonical_neon_f32(), "neon"});
    } else {
        if (detail::fir_block_avx2_f64() && simd_supported(SimdLevel::avx2))
            k.push_back({detail::fir_block_avx2_f64(), detail::dot_canonical_avx2_f64(), "avx2"});
        if (detail::fir_block_neon_f64() && simd_supported(SimdLevel::neon))
            k.push_back({detail::fir_block_neon_f64(), detail::dot_canonical_neon_f64(), "neon"});
    }
    return k;
}

// The FIR kernels themselves, called with taps, input and output each ending
// at (or starting right after) a no-access page: tails of every length 1..15
// for both vector widths (8 floats, 2x4 doubles), 1..9 outputs per call.
TYPED_TEST(GuardPages, FirKernelsStayInsideTheirBuffers) {
    using T = TypeParam;
    for (const auto& kern : fir_kernels<T>()) {
        for (std::size_t k = 1; k <= 33; ++k) {
            for (std::size_t count = 1; count <= 9; ++count) {
                const auto hv = real_values<T>(k, k);
                const auto xv = real_values<T>(count + k - 1, 100 + k + count);
                std::vector<T> expect(count);
                detail::fir_block_scalar<T>(hv.data(), k, xv.data(), expect.data(), count);
                for (Placement where : {Placement::end, Placement::begin}) {
                    for (std::size_t mis = 0; mis < (where == Placement::begin ? 3u : 1u); ++mis) {
                        GuardedBuffer<T> h(k, where, mis), x(count + k - 1, where, mis), y(count, where, mis);
                        h.assign(hv);
                        x.assign(xv);
                        kern.block(h.data(), k, x.data(), y.data(), count);
                        ASSERT_EQ(std::memcmp(y.data(), expect.data(), count * sizeof(T)), 0)
                            << kern.name << " k=" << k << " count=" << count;
                        const T d = kern.dot(h.data(), x.data(), k);
                        const T dref = detail::dot_canonical_scalar<T>(hv.data(), xv.data(), k);
                        ASSERT_EQ(std::memcmp(&d, &dref, sizeof(T)), 0) << kern.name << " dot k=" << k;
                    }
                }
            }
        }
    }
}

// FirFilter through its public API: blocks around the internal chunk (256),
// every SIMD level, data against guard pages, in place and out of place.
TYPED_TEST(GuardPages, FirFilterProcess) {
    using T = TypeParam;
    for (std::size_t k : {1u, 3u, 8u, 9u, 17u}) {
        const auto taps = real_values<T>(k, 7 * k);
        for (std::size_t n : {1u, 2u, 7u, 8u, 9u, 255u, 256u, 257u, 513u}) {
            const auto xv = real_values<T>(n, n + k);
            FirFilter<T> ref(taps, SimdLevel::scalar);
            std::vector<T> expect(n);
            ref.process(xv, expect);
            for (SimdLevel level : levels()) {
                for (Placement where : {Placement::end, Placement::begin}) {
                    FirFilter<T> f(taps, level);
                    GuardedBuffer<T> x(n, where, where == Placement::begin ? 1 : 0), y(n, where);
                    x.assign(xv);
                    f.process(x.span(), y.span());
                    ASSERT_EQ(std::memcmp(y.data(), expect.data(), n * sizeof(T)), 0) << "k=" << k << " n=" << n;
                    FirFilter<T> g(taps, level);
                    g.process(x.span(), x.span());  // in place
                    ASSERT_EQ(std::memcmp(x.data(), expect.data(), n * sizeof(T)), 0) << "in place k=" << k << " n=" << n;
                }
            }
        }
    }
}

// Complex FFT, every plan kind (radix-2, mixed radix, Bluestein), every SIMD
// level, out of place and in place, against the scalar plan bit for bit.
TYPED_TEST(GuardPages, FftExecute) {
    using T = TypeParam;
    std::vector<std::size_t> sizes;
    for (std::size_t n = 1; n <= 4096; n *= 2) sizes.push_back(n);
    for (std::size_t n : {3u, 5u, 6u, 7u, 12u, 15u, 17u, 100u, 1000u, 1009u}) sizes.push_back(n);
    for (std::size_t n : sizes) {
        const auto xv = test::random_signal<T>(n, n);
        const FftPlan<T> ref(n, FftTraversal::iterative, SimdLevel::scalar);
        std::vector<Complex<T>> expect(n), ws(ref.workspace_size());
        ref.execute(xv, expect, Direction::forward, Normalization::backward, ws);
        for (SimdLevel level : levels()) {
            for (FftTraversal tr : {FftTraversal::iterative, FftTraversal::recursive}) {
                const FftPlan<T> plan(n, tr, level);
                for (Placement where : {Placement::end, Placement::begin}) {
                    GuardedBuffer<Complex<T>> x(n, where), y(n, where), w(plan.workspace_size(), where);
                    x.assign(xv);
                    plan.execute(x.span(), y.span(), Direction::forward, Normalization::backward, w.span());
                    ASSERT_EQ(std::memcmp(y.data(), expect.data(), n * sizeof(Complex<T>)), 0) << "n=" << n;
                    plan.execute_inplace(x.span(), Direction::forward, Normalization::backward, w.span());
                    ASSERT_EQ(std::memcmp(x.data(), expect.data(), n * sizeof(Complex<T>)), 0) << "in place n=" << n;
                }
            }
        }
    }
}

// Real FFT and inverse, even and odd sizes, against a vector-held reference.
TYPED_TEST(GuardPages, RealFft) {
    using T = TypeParam;
    for (std::size_t n = 1; n <= 66; ++n) {
        const RealFftPlan<T> plan(n);
        const auto xv = real_values<T>(n, n);
        std::vector<Complex<T>> spec(plan.spectrum_size()), wsv(plan.workspace_size());
        plan.forward(xv, spec, Normalization::backward, wsv);
        std::vector<T> back(n);
        plan.inverse(spec, back, Normalization::backward, wsv);
        for (Placement where : {Placement::end, Placement::begin}) {
            GuardedBuffer<T> x(n, where, where == Placement::begin ? 1 : 0), y(n, where);
            GuardedBuffer<Complex<T>> s(plan.spectrum_size(), where), w(plan.workspace_size(), where);
            x.assign(xv);
            plan.forward(x.span(), s.span(), Normalization::backward, w.span());
            ASSERT_EQ(std::memcmp(s.data(), spec.data(), spec.size() * sizeof(Complex<T>)), 0) << n;
            plan.inverse(s.span(), y.span(), Normalization::backward, w.span());
            ASSERT_EQ(std::memcmp(y.data(), back.data(), n * sizeof(T)), 0) << n;
        }
    }
}

// Convolution (direct and FFT), DCT, SOS and the polyphase resampler.
TYPED_TEST(GuardPages, ConvolutionDctSosResampler) {
    using T = TypeParam;
    for (std::size_t na : {1u, 2u, 7u, 8u, 9u, 31u, 64u}) {
        for (std::size_t nb : {1u, 3u, 8u, 17u}) {
            const auto av = real_values<T>(na, na), bv = real_values<T>(nb, 50 + nb);
            for (auto method : {ConvolutionMethod::direct, ConvolutionMethod::fft}) {
                std::vector<T> expect(na + nb - 1);
                convolve<T>(av, bv, expect, method);
                for (Placement where : {Placement::end, Placement::begin}) {
                    GuardedBuffer<T> a(na, where), b(nb, where), y(na + nb - 1, where);
                    a.assign(av);
                    b.assign(bv);
                    convolve<T>(a.span(), b.span(), y.span(), method);
                    ASSERT_EQ(std::memcmp(y.data(), expect.data(), expect.size() * sizeof(T)), 0) << na << ' ' << nb;
                }
            }
        }
    }
    for (std::size_t n : {1u, 2u, 3u, 8u, 9u, 100u}) {
        const DctPlan<T> plan(n);
        const auto xv = real_values<T>(n, n);
        std::vector<T> expect(n);
        plan.forward(xv, expect);
        GuardedBuffer<T> x(n, Placement::end), y(n, Placement::end);
        x.assign(xv);
        plan.forward(x.span(), y.span());
        ASSERT_EQ(std::memcmp(y.data(), expect.data(), n * sizeof(T)), 0) << n;
    }
    const std::vector<T> sos{1, 2, 1, 1, T(-0.5), T(0.25)};
    for (std::size_t n : {1u, 7u, 511u, 512u, 513u}) {
        const auto xv = real_values<T>(n, n);
        std::vector<T> expect(n);
        SosFilter<T>(sos).process(xv, expect);
        GuardedBuffer<T> x(n, Placement::end), y(n, Placement::end);
        x.assign(xv);
        SosFilter<T>(sos).process(x.span(), y.span());
        ASSERT_EQ(std::memcmp(y.data(), expect.data(), n * sizeof(T)), 0) << n;
    }
    for (auto [up, down] : {std::pair<std::size_t, std::size_t>{3, 2}, {1, 4}, {5, 1}}) {
        const auto h = resample_filter(up, down);
        for (std::size_t n : {1u, 2u, 9u, 100u}) {
            const auto xv = real_values<T>(n, n + up);
            PolyphaseResampler<T> ref(up, down, h);
            std::vector<T> expect(ref.max_output(n));
            expect.resize(ref.process(xv, expect));
            PolyphaseResampler<T> rs(up, down, h);
            GuardedBuffer<T> x(n, Placement::end), y(rs.max_output(n), Placement::end);
            x.assign(xv);
            const std::size_t m = rs.process(x.span(), y.span());
            ASSERT_EQ(m, expect.size());
            ASSERT_EQ(std::memcmp(y.data(), expect.data(), m * sizeof(T)), 0) << up << '/' << down << ' ' << n;
            const auto once = resample_poly<T>(xv, up, down);
            ASSERT_FALSE(once.empty() && n > 0);
        }
    }
}

}  // namespace
}  // namespace mddsp
