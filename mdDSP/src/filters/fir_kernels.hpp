#pragma once

// Dot products for direct-form FIR filtering with one canonical summation
// order shared by the scalar and the vector implementation (ADR-0012), so the
// result does not depend on the processor:
//   eight partial sums, lane j accumulating the terms i = j, j+8, j+16, ...
//   in increasing i (terms past the end of the last block of 8 add +0), then
//   ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7)).

#include <cstddef>

namespace mddsp::detail {

template <typename T>
using DotKernel = T (*)(const T* a, const T* b, std::size_t n);

template <typename T>
T dot_canonical_scalar(const T* a, const T* b, std::size_t n) noexcept {
    T lane[8] = {};
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (std::size_t j = 0; j < 8; ++j) lane[j] += a[i + j] * b[i + j];
    }
    if (i < n) {
        for (std::size_t j = 0; j < 8; ++j) lane[j] += i + j < n ? a[i + j] * b[i + j] : T{0};
    }
    return ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
}

/// y[j] = dot_canonical(h, x + j, k) for j < count: all outputs of a block in
/// one call, so independent outputs can overlap in the pipeline.
template <typename T>
using BlockKernel = void (*)(const T* h, std::size_t k, const T* x, T* y, std::size_t count);

template <typename T>
void fir_block_scalar(const T* h, std::size_t k, const T* x, T* y, std::size_t count) noexcept {
    for (std::size_t j = 0; j < count; ++j) y[j] = dot_canonical_scalar(h, x + j, k);
}

/// AVX2 version, nullptr when not built for x86-64.
BlockKernel<float> fir_block_avx2_f32();
BlockKernel<double> fir_block_avx2_f64();
DotKernel<float> dot_canonical_avx2_f32();
DotKernel<double> dot_canonical_avx2_f64();
/// AArch64 NEON versions, nullptr on other targets.
BlockKernel<float> fir_block_neon_f32();
BlockKernel<double> fir_block_neon_f64();
DotKernel<float> dot_canonical_neon_f32();
DotKernel<double> dot_canonical_neon_f64();

/// The canonical dot product for the best available instruction set.
template <typename T>
DotKernel<T> canonical_dot();

}  // namespace mddsp::detail
