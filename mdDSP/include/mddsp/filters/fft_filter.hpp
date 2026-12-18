#pragma once

#include <cstddef>
#include <span>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/core/types.hpp"
#include "mddsp/transforms/real_fft.hpp"

namespace mddsp {

/// FIR filter by FFT overlap-save, for long filters in streaming use.
///
/// Each block of B new samples is filtered by transforming the last L inputs
/// (L - B of them from previous blocks), multiplying by the precomputed
/// spectrum of the taps and transforming back; the last B outputs are exact
/// linear-convolution samples because L - B >= K - 1 (docs/mathematics/
/// streaming.md). L is the smallest power of two >= B + K - 1 (at least 2), so no
/// FFT workspace is needed. Cost per sample O(log L) instead of O(K).
///
/// process() takes any multiple of the block size and produces the same
/// samples as FirFilter (up to the FFT rounding error), with no added latency.
/// It is allocation-free and block-invariant like the other filters.
template <Real T>
class FftFirFilter {
public:
    FftFirFilter(std::span<const T> taps, std::size_t block_size);

    [[nodiscard]] std::size_t block_size() const noexcept { return block_; }
    [[nodiscard]] std::size_t fft_size() const noexcept { return plan_.size(); }
    [[nodiscard]] std::size_t taps() const noexcept { return taps_; }

    /// in.size() must be a multiple of block_size(); in == out is allowed.
    void process(std::span<const T> in, std::span<T> out);
    void reset() noexcept;

private:
    std::size_t taps_;
    std::size_t block_;
    RealFftPlan<T> plan_;
    AlignedVector<Complex<T>> response_;  // spectrum of the taps, scaled by 1/L
    AlignedVector<T> frame_;              // last L inputs
    AlignedVector<Complex<T>> spectrum_;
    AlignedVector<T> output_;
};

/// Smallest n >= minimum whose prime factors are 2, 3 and 5.
std::size_t next_smooth_size(std::size_t minimum);

}  // namespace mddsp
