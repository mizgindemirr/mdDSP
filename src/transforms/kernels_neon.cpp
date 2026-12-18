// AArch64 Advanced SIMD (NEON) radix-2 kernels (ADR-0012). Each lane performs
// exactly the operations of the scalar kernel (kernels_scalar.cpp):
//   tr = wr*br - wi*bi = wr*br + (-(wi*bi)),  ti = wr*bi + wi*br,
//   a' = a + t,  b' = a - t,
// with separate multiplications and additions (vmulq/vaddq are never fused:
// the build uses -ffp-contract=off) and exact sign flips, so the results are
// bit-identical to the scalar kernel for non-NaN outputs.
//
// Advanced SIMD is mandatory on AArch64, so no run-time detection is needed.
// Compiled only for AArch64 targets (src/CMakeLists.txt).

#include "transforms/kernels.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

#include <cstdint>

namespace mddsp::detail {
namespace {

// Lanes {0, 2} negated (the real parts): exact, as a sign-bit flip.
// (Masks are loaded from arrays: brace-initialised vector constants are not
// portable between GCC/Clang and MSVC's ARM64 NEON types.)
inline float32x4_t negate_even(float32x4_t v) {
    static constexpr std::uint32_t bits[4] = {0x80000000u, 0u, 0x80000000u, 0u};
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), vld1q_u32(bits)));
}

inline float64x2_t negate_even(float64x2_t v) {
    static constexpr std::uint64_t bits[2] = {0x8000000000000000ull, 0ull};
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(v), vld1q_u64(bits)));
}

// Two complex floats per register: [re0, im0, re1, im1].
void range_f32(float* a, float* b, const float* tw, std::size_t count, bool inverse) {
    std::size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const float32x4_t w = vld1q_f32(tw + 2 * k);
        const float32x4_t wr = vtrn1q_f32(w, w);  // [wr0, wr0, wr1, wr1]
        float32x4_t wi = vtrn2q_f32(w, w);        // [wi0, wi0, wi1, wi1]
        if (inverse) wi = vnegq_f32(wi);
        const float32x4_t bv = vld1q_f32(b + 2 * k);
        const float32x4_t bs = vrev64q_f32(bv);  // [bi0, br0, bi1, br1]
        const float32x4_t t = vaddq_f32(vmulq_f32(wr, bv), negate_even(vmulq_f32(wi, bs)));
        const float32x4_t av = vld1q_f32(a + 2 * k);
        vst1q_f32(a + 2 * k, vaddq_f32(av, t));
        vst1q_f32(b + 2 * k, vsubq_f32(av, t));
    }
    if (k < count) scalar_range_kernel<float>()(a + 2 * k, b + 2 * k, tw + 2 * k, count - k, inverse);
}

// One complex double per register: [re, im].
void range_f64(double* a, double* b, const double* tw, std::size_t count, bool inverse) {
    for (std::size_t k = 0; k < count; ++k) {
        const float64x2_t w = vld1q_f64(tw + 2 * k);
        const float64x2_t wr = vdupq_laneq_f64(w, 0);
        float64x2_t wi = vdupq_laneq_f64(w, 1);
        if (inverse) wi = vnegq_f64(wi);
        const float64x2_t bv = vld1q_f64(b + 2 * k);
        const float64x2_t bs = vextq_f64(bv, bv, 1);  // [bi, br]
        const float64x2_t t = vaddq_f64(vmulq_f64(wr, bv), negate_even(vmulq_f64(wi, bs)));
        const float64x2_t av = vld1q_f64(a + 2 * k);
        vst1q_f64(a + 2 * k, vaddq_f64(av, t));
        vst1q_f64(b + 2 * k, vsubq_f64(av, t));
    }
}

template <typename T, void (*Range)(T*, T*, const T*, std::size_t, bool)>
void stage(T* d, std::size_t len, std::size_t half, const T* tw, bool inverse) {
    if (half == 1) {
        // First stage (twiddle 1): sums and differences of pairs; the scalar
        // kernel's operations exactly.
        scalar_stage_kernel<T>()(d, len, half, tw, inverse);
        return;
    }
    for (std::size_t start = 0; start < len; start += 2 * half) {
        T* a = d + 2 * start;
        Range(a, a + 2 * half, tw, half, inverse);
    }
}

}  // namespace

StageKernel<float> neon_stage_kernel_f32() { return &stage<float, range_f32>; }
StageKernel<double> neon_stage_kernel_f64() { return &stage<double, range_f64>; }
RangeKernel<float> neon_range_kernel_f32() { return &range_f32; }
RangeKernel<double> neon_range_kernel_f64() { return &range_f64; }

}  // namespace mddsp::detail
#endif
