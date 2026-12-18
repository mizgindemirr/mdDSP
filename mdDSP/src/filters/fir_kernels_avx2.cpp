// AVX2 canonical dot product (see fir_kernels.hpp). Lane j of the vector
// accumulator(s) is partial sum j; the final tree reduction is done in scalar
// code in the canonical order. No FMA.
//
// Tails (fewer than 8 remaining terms) are copied into zero-filled stack
// arrays, as the NEON kernels do, so every load stays inside the caller's
// buffers: the missing terms add 0*0 = +0 exactly as in the scalar version.
// Until Phase 9.8 the tails used 8-lane masked loads from the buffers
// themselves; masked-off lanes do not fault on Intel, AMD documents the
// behaviour as implementation dependent, and the pointer h + i + 4 could lie
// more than one element past the end (undefined behaviour) (SC-012).

#include "filters/fir_kernels.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>

#include <cstddef>

namespace mddsp::detail {
namespace {

inline float dot_f32(const float* a, const float* b, std::size_t n) {
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    if (i < n) {
        alignas(32) float ta[8] = {}, tb[8] = {};
        for (std::size_t j = 0; i + j < n; ++j) {
            ta[j] = a[i + j];
            tb[j] = b[i + j];
        }
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_load_ps(ta), _mm256_load_ps(tb)));
    }
    alignas(32) float l[8];
    _mm256_store_ps(l, acc);
    return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}

inline double dot_f64(const double* a, const double* b, std::size_t n) {
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();  // lanes 0-3, 4-7
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        lo = _mm256_add_pd(lo, _mm256_mul_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
        hi = _mm256_add_pd(hi, _mm256_mul_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4)));
    }
    if (i < n) {
        alignas(32) double ta[8] = {}, tb[8] = {};
        for (std::size_t j = 0; i + j < n; ++j) {
            ta[j] = a[i + j];
            tb[j] = b[i + j];
        }
        lo = _mm256_add_pd(lo, _mm256_mul_pd(_mm256_load_pd(ta), _mm256_load_pd(tb)));
        hi = _mm256_add_pd(hi, _mm256_mul_pd(_mm256_load_pd(ta + 4), _mm256_load_pd(tb + 4)));
    }
    alignas(32) double l[8];
    _mm256_store_pd(l, lo);
    _mm256_store_pd(l + 4, hi);
    return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}

inline float reduce(__m256 acc) {
    alignas(32) float l[8];
    _mm256_store_ps(l, acc);
    return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}

inline double reduce(__m256d lo, __m256d hi) {
    alignas(32) double l[8];
    _mm256_store_pd(l, lo);
    _mm256_store_pd(l + 4, hi);
    return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}

// Four consecutive outputs at once (Phase 5 report §5): each tap vector is
// loaded once for four products, and the four accumulators are independent
// dependency chains. Every output keeps its own lanes and its own canonical
// order, so the results equal four calls of dot_f32 / dot_f64.
void block_f32(const float* h, std::size_t k, const float* x, float* y, std::size_t count) {
    std::size_t j = 0;
    for (; j + 4 <= count; j += 4) {
        const float* xj = x + j;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        std::size_t i = 0;
        for (; i + 8 <= k; i += 8) {
            const __m256 hv = _mm256_loadu_ps(h + i);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(hv, _mm256_loadu_ps(xj + i)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(hv, _mm256_loadu_ps(xj + 1 + i)));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(hv, _mm256_loadu_ps(xj + 2 + i)));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(hv, _mm256_loadu_ps(xj + 3 + i)));
        }
        if (i < k) {
            // Lanes r..7 are zero in every operand (see the file comment).
            alignas(32) float ht[8] = {}, xt[4][8] = {};
            for (std::size_t q = 0; i + q < k; ++q) {
                ht[q] = h[i + q];
                for (std::size_t o = 0; o < 4; ++o) xt[o][q] = xj[o + i + q];
            }
            const __m256 hv = _mm256_load_ps(ht);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(hv, _mm256_load_ps(xt[0])));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(hv, _mm256_load_ps(xt[1])));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(hv, _mm256_load_ps(xt[2])));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(hv, _mm256_load_ps(xt[3])));
        }
        y[j] = reduce(a0);
        y[j + 1] = reduce(a1);
        y[j + 2] = reduce(a2);
        y[j + 3] = reduce(a3);
    }
    for (; j < count; ++j) y[j] = dot_f32(h, x + j, k);
}

void block_f64(const double* h, std::size_t k, const double* x, double* y, std::size_t count) {
    std::size_t j = 0;
    for (; j + 4 <= count; j += 4) {
        const double* xj = x + j;
        __m256d l0 = _mm256_setzero_pd(), l1 = l0, l2 = l0, l3 = l0, u0 = l0, u1 = l0, u2 = l0, u3 = l0;
        std::size_t i = 0;
        for (; i + 8 <= k; i += 8) {
            const __m256d hl = _mm256_loadu_pd(h + i), hu = _mm256_loadu_pd(h + i + 4);
            l0 = _mm256_add_pd(l0, _mm256_mul_pd(hl, _mm256_loadu_pd(xj + i)));
            u0 = _mm256_add_pd(u0, _mm256_mul_pd(hu, _mm256_loadu_pd(xj + i + 4)));
            l1 = _mm256_add_pd(l1, _mm256_mul_pd(hl, _mm256_loadu_pd(xj + 1 + i)));
            u1 = _mm256_add_pd(u1, _mm256_mul_pd(hu, _mm256_loadu_pd(xj + 1 + i + 4)));
            l2 = _mm256_add_pd(l2, _mm256_mul_pd(hl, _mm256_loadu_pd(xj + 2 + i)));
            u2 = _mm256_add_pd(u2, _mm256_mul_pd(hu, _mm256_loadu_pd(xj + 2 + i + 4)));
            l3 = _mm256_add_pd(l3, _mm256_mul_pd(hl, _mm256_loadu_pd(xj + 3 + i)));
            u3 = _mm256_add_pd(u3, _mm256_mul_pd(hu, _mm256_loadu_pd(xj + 3 + i + 4)));
        }
        if (i < k) {
            alignas(32) double ht[8] = {}, xt[4][8] = {};
            for (std::size_t q = 0; i + q < k; ++q) {
                ht[q] = h[i + q];
                for (std::size_t o = 0; o < 4; ++o) xt[o][q] = xj[o + i + q];
            }
            const __m256d hl = _mm256_load_pd(ht), hu = _mm256_load_pd(ht + 4);
            l0 = _mm256_add_pd(l0, _mm256_mul_pd(hl, _mm256_load_pd(xt[0])));
            u0 = _mm256_add_pd(u0, _mm256_mul_pd(hu, _mm256_load_pd(xt[0] + 4)));
            l1 = _mm256_add_pd(l1, _mm256_mul_pd(hl, _mm256_load_pd(xt[1])));
            u1 = _mm256_add_pd(u1, _mm256_mul_pd(hu, _mm256_load_pd(xt[1] + 4)));
            l2 = _mm256_add_pd(l2, _mm256_mul_pd(hl, _mm256_load_pd(xt[2])));
            u2 = _mm256_add_pd(u2, _mm256_mul_pd(hu, _mm256_load_pd(xt[2] + 4)));
            l3 = _mm256_add_pd(l3, _mm256_mul_pd(hl, _mm256_load_pd(xt[3])));
            u3 = _mm256_add_pd(u3, _mm256_mul_pd(hu, _mm256_load_pd(xt[3] + 4)));
        }
        y[j] = reduce(l0, u0);
        y[j + 1] = reduce(l1, u1);
        y[j + 2] = reduce(l2, u2);
        y[j + 3] = reduce(l3, u3);
    }
    for (; j < count; ++j) y[j] = dot_f64(h, x + j, k);
}

}  // namespace

BlockKernel<float> fir_block_avx2_f32() { return &block_f32; }
BlockKernel<double> fir_block_avx2_f64() { return &block_f64; }
DotKernel<float> dot_canonical_avx2_f32() { return &dot_f32; }
DotKernel<double> dot_canonical_avx2_f64() { return &dot_f64; }

}  // namespace mddsp::detail
#else
namespace mddsp::detail {
BlockKernel<float> fir_block_avx2_f32() { return nullptr; }
BlockKernel<double> fir_block_avx2_f64() { return nullptr; }
DotKernel<float> dot_canonical_avx2_f32() { return nullptr; }
DotKernel<double> dot_canonical_avx2_f64() { return nullptr; }
}  // namespace mddsp::detail
#endif
