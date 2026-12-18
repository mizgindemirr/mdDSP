// AVX2 radix-2 stage kernel. Compiled with AVX2 enabled for this file only;
// called only after cpu_supports(SimdLevel::avx2).
//
// Bit identity with the scalar kernel (ADR-0012): the complex product
// t = w*b is formed as addsub(wr*b, wi*swap(b)), i.e. the even lanes compute
// (wr*br) - (wi*bi) and the odd lanes (wr*bi) + (wi*br), the same operations
// in the same order as the scalar code; a + t and a - t are lane-wise. The
// first stage computes a + b and a + (-b), which IEEE 754 defines to equal a - b.
// No FMA instructions are used.

#include "transforms/kernels.hpp"

#include <cstddef>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>

namespace mddsp::detail {
namespace {

void stage_f64(double* d, std::size_t len, std::size_t half, const double* tw, bool inverse) {
    if (half == 1) {
        const __m256d negate_hi = _mm256_set_pd(-0.0, -0.0, 0.0, 0.0);
        for (std::size_t i = 0; i < 2 * len; i += 4) {
            const __m256d v = _mm256_loadu_pd(d + i);              // [a, b]
            const __m256d x = _mm256_permute2f128_pd(v, v, 0x00);  // [a, a]
            const __m256d y = _mm256_xor_pd(_mm256_permute2f128_pd(v, v, 0x11), negate_hi);  // [b, -b]
            _mm256_storeu_pd(d + i, _mm256_add_pd(x, y));
        }
        return;
    }
    const __m256d conj = inverse ? _mm256_set1_pd(-0.0) : _mm256_setzero_pd();
    for (std::size_t start = 0; start < len; start += 2 * half) {
        double* a = d + 2 * start;
        double* b = a + 2 * half;
        for (std::size_t k = 0; k < half; k += 2) {
            const __m256d w = _mm256_loadu_pd(tw + 2 * k);
            const __m256d wr = _mm256_movedup_pd(w);                             // [wr0 wr0 wr1 wr1]
            const __m256d wi = _mm256_xor_pd(_mm256_permute_pd(w, 0xF), conj);   // [wi0 wi0 wi1 wi1]
            const __m256d bv = _mm256_loadu_pd(b + 2 * k);
            const __m256d bs = _mm256_permute_pd(bv, 0x5);                       // [bi br ...]
            const __m256d t = _mm256_addsub_pd(_mm256_mul_pd(wr, bv), _mm256_mul_pd(wi, bs));
            const __m256d av = _mm256_loadu_pd(a + 2 * k);
            _mm256_storeu_pd(a + 2 * k, _mm256_add_pd(av, t));
            _mm256_storeu_pd(b + 2 * k, _mm256_sub_pd(av, t));
        }
    }
}

void stage_f32(float* d, std::size_t len, std::size_t half, const float* tw, bool inverse) {
    if (half == 1 && len % 4 == 0) {
        // Two pairs per register: [a0 b0 | a1 b1] -> [a0+b0 a0-b0 | a1+b1 a1-b1].
        const __m256 negate_b = _mm256_set_ps(-0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f);
        for (std::size_t i = 0; i < 2 * len; i += 8) {
            const __m256 v = _mm256_loadu_ps(d + i);
            const __m256 x = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 1, 0));                       // [a a]
            const __m256 y = _mm256_xor_ps(_mm256_shuffle_ps(v, v, _MM_SHUFFLE(3, 2, 3, 2)), negate_b);  // [b -b]
            _mm256_storeu_ps(d + i, _mm256_add_ps(x, y));
        }
        return;
    }
    if (half < 4) {
        scalar_stage_kernel<float>()(d, len, half, tw, inverse);
        return;
    }
    const __m256 conj = inverse ? _mm256_set1_ps(-0.0f) : _mm256_setzero_ps();
    for (std::size_t start = 0; start < len; start += 2 * half) {
        float* a = d + 2 * start;
        float* b = a + 2 * half;
        for (std::size_t k = 0; k < half; k += 4) {
            const __m256 w = _mm256_loadu_ps(tw + 2 * k);
            const __m256 wr = _mm256_moveldup_ps(w);
            const __m256 wi = _mm256_xor_ps(_mm256_movehdup_ps(w), conj);
            const __m256 bv = _mm256_loadu_ps(b + 2 * k);
            const __m256 bs = _mm256_permute_ps(bv, 0xB1);
            const __m256 t = _mm256_addsub_ps(_mm256_mul_ps(wr, bv), _mm256_mul_ps(wi, bs));
            const __m256 av = _mm256_loadu_ps(a + 2 * k);
            _mm256_storeu_ps(a + 2 * k, _mm256_add_ps(av, t));
            _mm256_storeu_ps(b + 2 * k, _mm256_sub_ps(av, t));
        }
    }
}

void range_f64(double* a, double* b, const double* tw, std::size_t count, bool inverse) {
    const __m256d conj = inverse ? _mm256_set1_pd(-0.0) : _mm256_setzero_pd();
    std::size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const __m256d w = _mm256_loadu_pd(tw + 2 * k);
        const __m256d wr = _mm256_movedup_pd(w);
        const __m256d wi = _mm256_xor_pd(_mm256_permute_pd(w, 0xF), conj);
        const __m256d bv = _mm256_loadu_pd(b + 2 * k);
        const __m256d t = _mm256_addsub_pd(_mm256_mul_pd(wr, bv), _mm256_mul_pd(wi, _mm256_permute_pd(bv, 0x5)));
        const __m256d av = _mm256_loadu_pd(a + 2 * k);
        _mm256_storeu_pd(a + 2 * k, _mm256_add_pd(av, t));
        _mm256_storeu_pd(b + 2 * k, _mm256_sub_pd(av, t));
    }
    if (k < count) scalar_range_kernel<double>()(a + 2 * k, b + 2 * k, tw + 2 * k, count - k, inverse);
}

void range_f32(float* a, float* b, const float* tw, std::size_t count, bool inverse) {
    const __m256 conj = inverse ? _mm256_set1_ps(-0.0f) : _mm256_setzero_ps();
    std::size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m256 w = _mm256_loadu_ps(tw + 2 * k);
        const __m256 wr = _mm256_moveldup_ps(w);
        const __m256 wi = _mm256_xor_ps(_mm256_movehdup_ps(w), conj);
        const __m256 bv = _mm256_loadu_ps(b + 2 * k);
        const __m256 t = _mm256_addsub_ps(_mm256_mul_ps(wr, bv), _mm256_mul_ps(wi, _mm256_permute_ps(bv, 0xB1)));
        const __m256 av = _mm256_loadu_ps(a + 2 * k);
        _mm256_storeu_ps(a + 2 * k, _mm256_add_ps(av, t));
        _mm256_storeu_ps(b + 2 * k, _mm256_sub_ps(av, t));
    }
    if (k < count) scalar_range_kernel<float>()(a + 2 * k, b + 2 * k, tw + 2 * k, count - k, inverse);
}

}  // namespace

RangeKernel<double> avx2_range_kernel_f64() { return &range_f64; }
RangeKernel<float> avx2_range_kernel_f32() { return &range_f32; }

StageKernel<double> avx2_stage_kernel_f64() {
    return &stage_f64;
}
StageKernel<float> avx2_stage_kernel_f32() {
    return &stage_f32;
}

}  // namespace mddsp::detail
#endif
