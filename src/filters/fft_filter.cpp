#include "mddsp/filters/fft_filter.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

#include "transforms/transform_common.hpp"

namespace mddsp {

std::size_t next_smooth_size(std::size_t minimum) {
    // The smallest 2^a 3^b 5^c >= minimum, by enumerating 3^b 5^c and
    // doubling, with overflow checks. The previous linear search never
    // returned for minimum near SIZE_MAX (Phase 9.1 audit, L26).
    if (minimum <= 1) return 1;
    constexpr std::size_t top = std::numeric_limits<std::size_t>::max();
    std::size_t best = 0;  // none yet
    for (std::size_t p5 = 1;;) {
        for (std::size_t p35 = p5;;) {
            std::size_t q = p35;
            while (q < minimum && q <= top / 2) q *= 2;
            if (q >= minimum && (best == 0 || q < best)) best = q;
            if (p35 >= minimum || p35 > top / 3) break;
            p35 *= 3;
        }
        if (p5 >= minimum || p5 > top / 5) break;
        p5 *= 5;
    }
    if (best == 0) throw std::length_error("next_smooth_size: no 5-smooth size >= minimum fits in size_t");
    return best;
}

namespace {
/// Transform length for blocks of `block` samples and `k` taps, validated
/// before any member is built: computing bit_ceil(block + k - 1) first
/// wrapped for huge blocks, gave a 2-point plan and a heap overflow in the
/// constructor (Phase 9.8, SC-010).
std::size_t fft_fir_plan_size(std::size_t block, std::size_t k) {
    if (k == 0) throw std::invalid_argument("FftFirFilter: at least one tap is required");
    if (block == 0) throw std::invalid_argument("FftFirFilter: block size must be positive");
    constexpr std::size_t limit = std::size_t{1} << 30;  // FftPlan's radix-2 maximum (2^31 points) with headroom
    if (block > limit || k > limit) {
        throw std::invalid_argument("FftFirFilter: block size and tap count must not exceed 2^30");
    }
    return std::max<std::size_t>(2, std::bit_ceil(block + k - 1));
}
}  // namespace

template <Real T>
FftFirFilter<T>::FftFirFilter(std::span<const T> taps, std::size_t block_size)
    // The smallest power of two >= B + K - 1 (at least 2): radix-2 transforms
    // use the vector kernels and were 4-7x faster per sample than the shorter
    // 2/3/5-smooth lengths used before Phase 5 (Phase 5 report §3).
    : taps_(taps.size()),
      block_(block_size),
      plan_(fft_fir_plan_size(block_size, taps.size())) {
    if (taps.empty()) throw std::invalid_argument("FftFirFilter: at least one tap is required");
    if (block_size == 0) throw std::invalid_argument("FftFirFilter: block size must be positive");
    for (T v : taps) {
        if (!std::isfinite(v)) throw std::invalid_argument("FftFirFilter: taps must be finite");
    }
    const std::size_t l = plan_.size();
    AlignedVector<T> padded(l, T{0});
    std::copy(taps.begin(), taps.end(), padded.begin());
    response_.resize(plan_.spectrum_size());
    plan_.forward(padded, response_);
    // Fold the inverse transform's 1/L into the response (one multiplication less per bin).
    const T scale = T{1} / static_cast<T>(l);
    for (auto& z : response_) z *= scale;
    frame_.assign(l, T{0});
    spectrum_.resize(plan_.spectrum_size());
    output_.resize(l);
}

template <Real T>
void FftFirFilter<T>::process(std::span<const T> in, std::span<T> out) {
    if (out.size() != in.size()) detail::throw_size_mismatch("FftFirFilter::process", in.size(), out.size());
    // in == out is safe (each block is copied before out is written); any
    // other overlap read filtered samples as input (Phase 9.8, SC-006).
    if (in.data() != out.data() && detail::ranges_overlap<T>(in, std::span<const T>(out.data(), out.size()))) {
        throw std::invalid_argument("FftFirFilter::process: input and output partially overlap");
    }
    if (in.size() % block_ != 0) {
        throw std::invalid_argument("FftFirFilter::process: length " + std::to_string(in.size()) +
                                    " is not a multiple of the block size " + std::to_string(block_));
    }
    const std::size_t l = plan_.size();
    const std::size_t keep = l - block_;
    for (std::size_t pos = 0; pos < in.size(); pos += block_) {
        // Slide the frame by one block and append the new samples (copied
        // before `out` is written, so in == out is safe).
        std::copy(frame_.begin() + static_cast<std::ptrdiff_t>(block_), frame_.end(), frame_.begin());
        std::copy_n(in.begin() + static_cast<std::ptrdiff_t>(pos), block_, frame_.begin() + static_cast<std::ptrdiff_t>(keep));
        plan_.forward(frame_, spectrum_);
        for (std::size_t k = 0; k < spectrum_.size(); ++k) {
            const T ar = spectrum_[k].real(), ai = spectrum_[k].imag();
            const T br = response_[k].real(), bi = response_[k].imag();
            spectrum_[k] = {ar * br - ai * bi, ar * bi + ai * br};
        }
        plan_.inverse(spectrum_, output_, Normalization::forward);  // unscaled: 1/L is in the response
        std::copy_n(output_.begin() + static_cast<std::ptrdiff_t>(keep), block_, out.begin() + static_cast<std::ptrdiff_t>(pos));
    }
}

template <Real T>
void FftFirFilter<T>::reset() noexcept {
    std::fill(frame_.begin(), frame_.end(), T{0});
}

template class FftFirFilter<float>;
template class FftFirFilter<double>;

}  // namespace mddsp
