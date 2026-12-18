// AArch64 NEON canonical dot product (see fir_kernels.hpp): lanes 0-7 hold
// the partial sums for k = j (mod 8), accumulated in increasing k; the last
// partial group is padded with zeros on both operands, so the missing terms
// add 0*0 = +0 exactly as the scalar `T{0}`; the tree reduction is done in
// scalar code in the canonical order. Bit-identical to dot_canonical_scalar.
// Compiled only for AArch64 targets.

#include "filters/fir_kernels.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

namespace mddsp::detail {
namespace {

float dot_f32(const float* a, const float* b, std::size_t n) {
    float32x4_t lo = vdupq_n_f32(0.0f), hi = vdupq_n_f32(0.0f);  // lanes 0-3, 4-7
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        lo = vaddq_f32(lo, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        hi = vaddq_f32(hi, vmulq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
    }
    if (i < n) {
        float pa[8] = {}, pb[8] = {};
        for (std::size_t j = 0; i + j < n; ++j) {
            pa[j] = a[i + j];
            pb[j] = b[i + j];
        }
        lo = vaddq_f32(lo, vmulq_f32(vld1q_f32(pa), vld1q_f32(pb)));
        hi = vaddq_f32(hi, vmulq_f32(vld1q_f32(pa + 4), vld1q_f32(pb + 4)));
    }
    float l[8];
    vst1q_f32(l, lo);
    vst1q_f32(l + 4, hi);
    return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}

double dot_f64(const double* a, const double* b, std::size_t n) {
    float64x2_t acc[4] = {vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0)};
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int q = 0; q < 4; ++q) {
            acc[q] = vaddq_f64(acc[q], vmulq_f64(vld1q_f64(a + i + 2 * q), vld1q_f64(b + i + 2 * q)));
        }
    }
    if (i < n) {
        double pa[8] = {}, pb[8] = {};
        for (std::size_t j = 0; i + j < n; ++j) {
            pa[j] = a[i + j];
            pb[j] = b[i + j];
        }
        for (int q = 0; q < 4; ++q) {
            acc[q] = vaddq_f64(acc[q], vmulq_f64(vld1q_f64(pa + 2 * q), vld1q_f64(pb + 2 * q)));
        }
    }
    double l[8];
    for (int q = 0; q < 4; ++q) vst1q_f64(l + 2 * q, acc[q]);
    return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}

void block_f32(const float* h, std::size_t k, const float* x, float* y, std::size_t count) {
    for (std::size_t j = 0; j < count; ++j) y[j] = dot_f32(h, x + j, k);
}

void block_f64(const double* h, std::size_t k, const double* x, double* y, std::size_t count) {
    for (std::size_t j = 0; j < count; ++j) y[j] = dot_f64(h, x + j, k);
}

}  // namespace

BlockKernel<float> fir_block_neon_f32() { return &block_f32; }
BlockKernel<double> fir_block_neon_f64() { return &block_f64; }
DotKernel<float> dot_canonical_neon_f32() { return &dot_f32; }
DotKernel<double> dot_canonical_neon_f64() { return &dot_f64; }

}  // namespace mddsp::detail
#endif
