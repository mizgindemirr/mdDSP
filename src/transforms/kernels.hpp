#pragma once

// Radix-2 butterfly kernels and run-time selection of their instruction set
// (ADR-0012). Every vector kernel evaluates exactly the operations of the
// scalar kernel, in the same order, with separate multiplications and
// additions (no FMA), so all kernels give bit-identical results.

#include <cstddef>

#include "mddsp/transforms/fft.hpp"

namespace mddsp::detail {

/// Butterflies of one radix-2 stage over a block of `len` complex values
/// (interleaved re/im) in bit-reversed order: groups of 2*half values, each
/// combining a[k] and b[k] = a[k + half] with twiddle tw[k] (per-stage table,
/// conjugated when `inverse`). half == 1 is the first stage (twiddle 1).
template <typename T>
using StageKernel = void (*)(T* data, std::size_t len, std::size_t half, const T* tw, bool inverse);

template <typename T>
StageKernel<T> scalar_stage_kernel();

/// Butterflies for k in [0, count) of one group: a[k], b[k] with twiddle tw[k]
/// (same operations as the stage kernels; used to split large stages
/// between threads).
template <typename T>
using RangeKernel = void (*)(T* a, T* b, const T* tw, std::size_t count, bool inverse);

template <typename T>
RangeKernel<T> scalar_range_kernel();
RangeKernel<float> avx2_range_kernel_f32();
RangeKernel<double> avx2_range_kernel_f64();
RangeKernel<float> avx512_range_kernel_f32();
RangeKernel<double> avx512_range_kernel_f64();

RangeKernel<float> neon_range_kernel_f32();
RangeKernel<double> neon_range_kernel_f64();

template <typename T>
RangeKernel<T> range_kernel(SimdLevel level) {
    if constexpr (sizeof(T) == 4) {
        if (level == SimdLevel::avx512) return avx512_range_kernel_f32();
        if (level == SimdLevel::avx2) return avx2_range_kernel_f32();
        if (level == SimdLevel::neon) return neon_range_kernel_f32();
    } else {
        if (level == SimdLevel::avx512) return avx512_range_kernel_f64();
        if (level == SimdLevel::avx2) return avx2_range_kernel_f64();
        if (level == SimdLevel::neon) return neon_range_kernel_f64();
    }
    return scalar_range_kernel<T>();
}

// Vector kernels; nullptr when the build has no x86-64 vector support.
StageKernel<float> avx2_stage_kernel_f32();
StageKernel<double> avx2_stage_kernel_f64();
StageKernel<float> avx512_stage_kernel_f32();
StageKernel<double> avx512_stage_kernel_f64();

template <typename T>
StageKernel<T> avx2_stage_kernel() {
    if constexpr (sizeof(T) == 4) return avx2_stage_kernel_f32(); else return avx2_stage_kernel_f64();
}
template <typename T>
StageKernel<T> avx512_stage_kernel() {
    if constexpr (sizeof(T) == 4) return avx512_stage_kernel_f32(); else return avx512_stage_kernel_f64();
}

// AArch64 NEON kernels; nullptr on other targets.
StageKernel<float> neon_stage_kernel_f32();
StageKernel<double> neon_stage_kernel_f64();
template <typename T>
StageKernel<T> neon_stage_kernel() {
    if constexpr (sizeof(T) == 4) return neon_stage_kernel_f32(); else return neon_stage_kernel_f64();
}

/// Whether the processor and operating system support the instruction set.
bool cpu_supports(SimdLevel level) noexcept;


}  // namespace mddsp::detail
