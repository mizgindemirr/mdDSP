// Portable radix-2 stage kernel and run-time CPU feature detection.

#include "transforms/kernels.hpp"

#include <cstddef>

#if defined(_M_X64) || defined(__x86_64__)
#define MDDSP_X86_64 1
#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace mddsp::detail {
namespace {

template <typename T, bool Inverse>
void stage_impl(T* d, std::size_t len, std::size_t half, const T* tw) noexcept {
    if (half == 1) {
        // Length-2 DFTs on consecutive pairs: (a, b) -> (a + b, a - b).
        for (std::size_t i = 0; i < 2 * len; i += 4) {
            const T ar = d[i], ai = d[i + 1], br = d[i + 2], bi = d[i + 3];
            d[i] = ar + br;
            d[i + 1] = ai + bi;
            d[i + 2] = ar - br;
            d[i + 3] = ai - bi;
        }
        return;
    }
    for (std::size_t start = 0; start < len; start += 2 * half) {
        T* a = d + 2 * start;
        T* b = a + 2 * half;
        for (std::size_t k = 0; k < half; ++k) {
            const T wr = tw[2 * k];
            const T wi = Inverse ? -tw[2 * k + 1] : tw[2 * k + 1];
            const T br = b[2 * k], bi = b[2 * k + 1];
            const T tr = wr * br - wi * bi;
            const T ti = wr * bi + wi * br;
            const T ar = a[2 * k], ai = a[2 * k + 1];
            a[2 * k] = ar + tr;
            a[2 * k + 1] = ai + ti;
            b[2 * k] = ar - tr;
            b[2 * k + 1] = ai - ti;
        }
    }
}

template <typename T>
void scalar_stage(T* d, std::size_t len, std::size_t half, const T* tw, bool inverse) {
    inverse ? stage_impl<T, true>(d, len, half, tw) : stage_impl<T, false>(d, len, half, tw);
}

#if MDDSP_X86_64
struct CpuInfo {
    bool avx2 = false;
    bool avx512 = false;
};

CpuInfo detect() noexcept {
    auto cpuid = [](unsigned leaf, unsigned sub, unsigned out[4]) {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, static_cast<int>(leaf), static_cast<int>(sub));
        for (int i = 0; i < 4; ++i) out[i] = static_cast<unsigned>(r[i]);
#else
        __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
#endif
    };
    unsigned r[4];
    cpuid(0, 0, r);
    if (r[0] < 7) return {};
    cpuid(1, 0, r);
    const bool osxsave = (r[2] >> 27) & 1u, avx = (r[2] >> 28) & 1u;
    if (!osxsave || !avx) return {};
    // Which register states the operating system saves (XCR0).
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
    const bool ymm_state = (xcr0 & 0x6) == 0x6;     // SSE and AVX state
    const bool zmm_state = (xcr0 & 0xE6) == 0xE6;   // plus opmask and ZMM state
    cpuid(7, 0, r);
    CpuInfo info;
    info.avx2 = ymm_state && ((r[1] >> 5) & 1u);
    info.avx512 = info.avx2 && zmm_state && ((r[1] >> 16) & 1u) /* F */ && ((r[1] >> 17) & 1u) /* DQ */;
    return info;
}

const CpuInfo& cpu() noexcept {
    static const CpuInfo info = detect();
    return info;
}
#endif

}  // namespace

template <typename T>
void scalar_range(T* a, T* b, const T* tw, std::size_t count, bool inverse) {
    for (std::size_t k = 0; k < count; ++k) {
        const T wr = tw[2 * k];
        const T wi = inverse ? -tw[2 * k + 1] : tw[2 * k + 1];
        const T br = b[2 * k], bi = b[2 * k + 1];
        const T tr = wr * br - wi * bi;
        const T ti = wr * bi + wi * br;
        const T ar = a[2 * k], ai = a[2 * k + 1];
        a[2 * k] = ar + tr;
        a[2 * k + 1] = ai + ti;
        b[2 * k] = ar - tr;
        b[2 * k + 1] = ai - ti;
    }
}

template <typename T>
RangeKernel<T> scalar_range_kernel() {
    return &scalar_range<T>;
}
template RangeKernel<float> scalar_range_kernel<float>();
template RangeKernel<double> scalar_range_kernel<double>();

template <typename T>
StageKernel<T> scalar_stage_kernel() {
    return &scalar_stage<T>;
}
template StageKernel<float> scalar_stage_kernel<float>();
template StageKernel<double> scalar_stage_kernel<double>();

bool cpu_supports(SimdLevel level) noexcept {
    switch (level) {
        case SimdLevel::scalar:
        case SimdLevel::automatic:
            return true;
#if MDDSP_X86_64
        case SimdLevel::avx2:
            return cpu().avx2 && avx2_stage_kernel<double>() != nullptr;
        case SimdLevel::avx512:
            return cpu().avx512 && avx512_stage_kernel<double>() != nullptr;
#endif
        case SimdLevel::neon:
            // Advanced SIMD is architectural on AArch64: built means usable.
            return neon_stage_kernel<double>() != nullptr;
        default:
            return false;
    }
}

#if !(defined(__aarch64__) || defined(_M_ARM64))
StageKernel<float> neon_stage_kernel_f32() { return nullptr; }
StageKernel<double> neon_stage_kernel_f64() { return nullptr; }
RangeKernel<float> neon_range_kernel_f32() { return nullptr; }
RangeKernel<double> neon_range_kernel_f64() { return nullptr; }
#endif

#if !MDDSP_X86_64
StageKernel<float> avx2_stage_kernel_f32() { return nullptr; }
RangeKernel<float> avx2_range_kernel_f32() { return nullptr; }
RangeKernel<double> avx2_range_kernel_f64() { return nullptr; }
RangeKernel<float> avx512_range_kernel_f32() { return nullptr; }
RangeKernel<double> avx512_range_kernel_f64() { return nullptr; }
StageKernel<double> avx2_stage_kernel_f64() { return nullptr; }
StageKernel<float> avx512_stage_kernel_f32() { return nullptr; }
StageKernel<double> avx512_stage_kernel_f64() { return nullptr; }
#endif

}  // namespace mddsp::detail
