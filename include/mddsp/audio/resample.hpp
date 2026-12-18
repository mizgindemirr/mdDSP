#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "mddsp/core/types.hpp"

namespace mddsp {

/// Anti-aliasing filter used by resample_poly for rates up/down (after
/// reduction by their gcd): a Kaiser-windowed (beta) linear-phase low-pass with
/// 2*half_length + 1 taps, half_length = 10*max(up, down), cutoff at
/// 1/max(up, down) of the Nyquist frequency, scaled by `up` (as SciPy).
std::vector<double> resample_filter(std::size_t up, std::size_t down, double kaiser_beta = 5.0);

/// Rational resampling by up/down with a polyphase FIR, reproducing
/// scipy.signal.resample_poly (window ("kaiser", 5.0), zero padding): the
/// output has ceil(N*up/down) samples aligned with the input (the filter's
/// group delay is removed). Each output costs about (2*half_length+1)/up
/// multiply-adds.
template <Real T>
std::vector<T> resample_poly(std::span<const T> x, std::size_t up, std::size_t down, double kaiser_beta = 5.0);

/// Streaming rational resampler: the causal polyphase filter applied to the
/// zero-stuffed input and decimated, i.e. the output of scipy.signal.upfirdn
/// (h, x, up, down) produced block by block. Output sample i depends on the
/// input up to index floor(i*down/up), so the output is delayed by the
/// filter's group delay of (taps - 1)/2 upsampled samples. Block-invariant:
/// any split of the input gives the same output sequence.
template <Real T>
class PolyphaseResampler {
public:
    PolyphaseResampler(std::size_t up, std::size_t down, std::span<const double> filter);

    /// Upper bound on the outputs produced from `input_length` more samples.
    [[nodiscard]] std::size_t max_output(std::size_t input_length) const noexcept;

    /// Consumes `in`, writes the outputs that became available into `out`
    /// (out.size() >= max_output(in.size())) and returns their number.
    /// Allocation-free.
    std::size_t process(std::span<const T> in, std::span<T> out);
    void reset() noexcept;

private:
    std::size_t up_, down_;
    std::vector<T> phases_;    // filter split into `up` phases of length taps_per_phase_, reversed
    std::size_t taps_per_phase_;
    std::vector<T> history_;   // last taps_per_phase_ inputs, stored twice (contiguous window)
    std::size_t pos_ = 0;
    std::size_t consumed_ = 0;  // inputs seen so far
    std::size_t produced_ = 0;  // outputs produced so far
};

}  // namespace mddsp
