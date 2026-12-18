// AVX-512 (F + DQ) radix-2 stage kernel. Compiled with AVX-512 enabled for
// this file only; called only after cpu_supports(SimdLevel::avx512).
//
// AVX-512 has no addsub instruction, so t = w*b is formed as
// wr*b + (wi*swap(b) with the even lanes negated): the even lanes compute
// (wr*br) + (-(wi*bi)), which IEEE 754 defines to equal (wr*br) - (wi*bi), and
// the odd lanes (wr*bi) + (wi*br): bit-identical to the scalar kernel
// (ADR-0012). Stages narrower than a register use the AVX2 kernel.

#include "transforms/kernels.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace mddsp::detail {
namespace {

void stage_f64(double* d, std::size_t len, std::size_t half, const double* tw, bool inverse) {
    if (half < 4) {
        avx2_stage_kernel<double>()(d, len, half, tw, inverse);
        return;
    }
    const __m512d negate_even = _mm512_castsi512_pd(_mm512_set_epi64(0, INT64_MIN, 0, INT64_MIN, 0, INT64_MIN, 0, INT64_MIN));
    const __m512d conj = inverse ? _mm512_set1_pd(-0.0) : _mm512_setzero_pd();
    for (std::size_t start = 0; start < len; start += 2 * half) {
        double* a = d + 2 * start;
        double* b = a + 2 * half;
        for (std::size_t k = 0; k < half; k += 4) {
            const __m512d w = _mm512_loadu_pd(tw + 2 * k);
            const __m512d wr = _mm512_movedup_pd(w);
            const __m512d wi = _mm512_xor_pd(_mm512_permute_pd(w, 0xFF), conj);
            const __m512d bv = _mm512_loadu_pd(b + 2 * k);
            const __m512d bs = _mm512_permute_pd(bv, 0x55);
            const __m512d t = _mm512_add_pd(_mm512_mul_pd(wr, bv), _mm512_xor_pd(_mm512_mul_pd(wi, bs), negate_even));
            const __m512d av = _mm512_loadu_pd(a + 2 * k);
            _mm512_storeu_pd(a + 2 * k, _mm512_add_pd(av, t));
            _mm512_storeu_pd(b + 2 * k, _mm512_sub_pd(av, t));
        }
    }
}

void stage_f32(float* d, std::size_t len, std::size_t half, const float* tw, bool inverse) {
    if (half < 8) {
        avx2_stage_kernel<float>()(d, len, half, tw, inverse);
        return;
    }
    const __m512 negate_even = _mm512_castsi512_ps(_mm512_set1_epi64(static_cast<long long>(0x80000000ull)));
    const __m512 conj = inverse ? _mm512_set1_ps(-0.0f) : _mm512_setzero_ps();
    for (std::size_t start = 0; start < len; start += 2 * half) {
        float* a = d + 2 * start;
        float* b = a + 2 * half;
        for (std::size_t k = 0; k < half; k += 8) {
            const __m512 w = _mm512_loadu_ps(tw + 2 * k);
            const __m512 wr = _mm512_moveldup_ps(w);
            const __m512 wi = _mm512_xor_ps(_mm512_movehdup_ps(w), conj);
            const __m512 bv = _mm512_loadu_ps(b + 2 * k);
            const __m512 bs = _mm512_permute_ps(bv, 0xB1);
            const __m512 t = _mm512_add_ps(_mm512_mul_ps(wr, bv), _mm512_xor_ps(_mm512_mul_ps(wi, bs), negate_even));
            const __m512 av = _mm512_loadu_ps(a + 2 * k);
            _mm512_storeu_ps(a + 2 * k, _mm512_add_ps(av, t));
            _mm512_storeu_ps(b + 2 * k, _mm512_sub_ps(av, t));
        }
    }
}

void range_f64(double* a, double* b, const double* tw, std::size_t count, bool inverse) {
    const __m512d negate_even = _mm512_castsi512_pd(_mm512_set_epi64(0, INT64_MIN, 0, INT64_MIN, 0, INT64_MIN, 0, INT64_MIN));
    const __m512d conj = inverse ? _mm512_set1_pd(-0.0) : _mm512_setzero_pd();
    std::size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m512d w = _mm512_loadu_pd(tw + 2 * k);
        const __m512d wr = _mm512_movedup_pd(w);
        const __m512d wi = _mm512_xor_pd(_mm512_permute_pd(w, 0xFF), conj);
        const __m512d bv = _mm512_loadu_pd(b + 2 * k);
        const __m512d t = _mm512_add_pd(_mm512_mul_pd(wr, bv),
                                        _mm512_xor_pd(_mm512_mul_pd(wi, _mm512_permute_pd(bv, 0x55)), negate_even));
        const __m512d av = _mm512_loadu_pd(a + 2 * k);
        _mm512_storeu_pd(a + 2 * k, _mm512_add_pd(av, t));
        _mm512_storeu_pd(b + 2 * k, _mm512_sub_pd(av, t));
    }
    if (k < count) avx2_range_kernel_f64()(a + 2 * k, b + 2 * k, tw + 2 * k, count - k, inverse);
}

void range_f32(float* a, float* b, const float* tw, std::size_t count, bool inverse) {
    const __m512 negate_even = _mm512_castsi512_ps(_mm512_set1_epi64(static_cast<long long>(0x80000000ull)));
    const __m512 conj = inverse ? _mm512_set1_ps(-0.0f) : _mm512_setzero_ps();
    std::size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const __m512 w = _mm512_loadu_ps(tw + 2 * k);
        const __m512 wr = _mm512_moveldup_ps(w);
        const __m512 wi = _mm512_xor_ps(_mm512_movehdup_ps(w), conj);
        const __m512 bv = _mm512_loadu_ps(b + 2 * k);
        const __m512 t = _mm512_add_ps(_mm512_mul_ps(wr, bv),
                                       _mm512_xor_ps(_mm512_mul_ps(wi, _mm512_permute_ps(bv, 0xB1)), negate_even));
        const __m512 av = _mm512_loadu_ps(a + 2 * k);
        _mm512_storeu_ps(a + 2 * k, _mm512_add_ps(av, t));
        _mm512_storeu_ps(b + 2 * k, _mm512_sub_ps(av, t));
    }
    if (k < count) avx2_range_kernel_f32()(a + 2 * k, b + 2 * k, tw + 2 * k, count - k, inverse);
}

}  // namespace

RangeKernel<double> avx512_range_kernel_f64() { return &range_f64; }
RangeKernel<float> avx512_range_kernel_f32() { return &range_f32; }

StageKernel<double> avx512_stage_kernel_f64() {
    return &stage_f64;
}
StageKernel<float> avx512_stage_kernel_f32() {
    return &stage_f32;
}

}  // namespace mddsp::detail
#endif
