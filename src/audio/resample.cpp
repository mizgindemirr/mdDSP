#include "mddsp/audio/resample.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "mddsp/filters/design.hpp"
#include "mddsp/mathematics/windows.hpp"
#include "filters/fir_kernels.hpp"

namespace mddsp {
namespace {

std::pair<std::size_t, std::size_t> reduce(std::size_t up, std::size_t down) {
    if (up == 0 || down == 0) throw std::invalid_argument("resampling factors must be positive");
    const std::size_t g = std::gcd(up, down);
    return {up / g, down / g};
}

/// Length of upfirdn(h, x, up, down) for len_h taps and n_in inputs.
std::size_t upfirdn_length(std::size_t len_h, std::size_t n_in, std::size_t up, std::size_t down) {
    return ((n_in - 1) * up + len_h - 1) / down + 1;
}

}  // namespace

std::vector<double> resample_filter(std::size_t up, std::size_t down, double kaiser_beta) {
    std::tie(up, down) = reduce(up, down);
    const std::size_t max_rate = std::max(up, down);
    // Ratio 1: no filtering, the identity (a cutoff at Nyquist was rejected,
    // so Resampler(1, 1) raised while resample_poly(x, 1, 1) worked; Phase 9.2).
    if (max_rate == 1) return {1.0};
    // The filter has 20 max_rate + 1 taps; 10 max_rate wrapped around for
    // absurd ratios (1.8e18 gave 9 taps, Phase 9.1 audit L25). Bounded at
    // 2^20 (a 21 M-tap, 168 MB filter): a ratio of 2^32 asked for 687 GB,
    // which throws bad_alloc at best and, with memory overcommit, can get the
    // process killed (Phase 9.8, fuzzing, SC-026).
    constexpr std::size_t max_reduced_rate = std::size_t{1} << 20;
    if (max_rate > max_reduced_rate) {
        throw std::invalid_argument("resample: the reduced ratio up/down must have up and down at most 2^20, got " +
                                    std::to_string(up) + "/" + std::to_string(down));
    }
    const std::size_t half_len = 10 * max_rate;
    std::vector<double> window(2 * half_len + 1);
    window::kaiser<double>(window, kaiser_beta, window::Symmetry::symmetric);
    // Cutoff 1/max_rate of Nyquist, i.e. edge 1/max_rate Hz at sample rate 2.
    const double edge[1] = {1.0 / static_cast<double>(max_rate)};
    auto h = design::fir_window(window, edge, design::Response::lowpass, 2.0);
    for (double& v : h) v *= static_cast<double>(up);
    return h;
}

template <Real T>
std::vector<T> resample_poly(std::span<const T> x, std::size_t up, std::size_t down, double kaiser_beta) {
    std::tie(up, down) = reduce(up, down);
    if (up == 1 && down == 1) return {x.begin(), x.end()};
    const std::size_t n_in = x.size();
    if (n_in == 0) return {};
    if (n_in > (std::numeric_limits<std::size_t>::max() - down) / up) {  // L25
        throw std::invalid_argument("resample_poly: the output length overflows");
    }
    const std::size_t n_out = (n_in * up + down - 1) / down;
    const auto h0 = resample_filter(up, down, kaiser_beta);
    const std::size_t half_len = (h0.size() - 1) / 2;
    // SciPy's alignment: pad the filter in front so the output samples fall on
    // its centre, then drop the leading outputs that precede the input.
    const std::size_t pre_pad = down - half_len % down;
    const std::size_t pre_remove = (half_len + pre_pad) / down;
    // Smallest post_pad with upfirdn_length(len + post_pad) >= n_out + pre_remove,
    // in closed form: ((n_in-1) up + len - 1)/down + 1 >= target  <=>
    // len >= (target - 1) down - (n_in - 1) up + 1. (A one-at-a-time loop
    // here did not finish for large ratios, Phase 9.1 audit L25.)
    const std::size_t target = n_out + pre_remove;
    const std::size_t len0 = h0.size() + pre_pad;
    std::size_t post_pad = 0;
    if (upfirdn_length(len0, n_in, up, down) < target) {
        const std::size_t need = (target - 1) * down + 1 - (n_in - 1) * up;  // > len0 here
        post_pad = need - len0;
    }
    std::vector<double> h(pre_pad, 0.0);
    h.insert(h.end(), h0.begin(), h0.end());
    h.insert(h.end(), post_pad, 0.0);

    // y[i] = sum_k h[k] u[i*down - k], u the zero-stuffed input: only taps with
    // k = r + j*up, r = (i*down mod up), meet a non-zero input x[(i*down)/up - j].
    // Each phase r is stored reversed, so output i is one contiguous dot
    // product of phase r with x[newest - taps + 1 .. newest] (x zero-padded at
    // both ends), evaluated by the canonical (vectorised) dot product.
    const std::size_t taps = (h.size() + up - 1) / up;
    std::vector<T> phases(up * taps, T{0});
    for (std::size_t r = 0; r < up; ++r)
        for (std::size_t j = 0; j < taps && r + j * up < h.size(); ++j)
            phases[r * taps + (taps - 1 - j)] = static_cast<T>(h[r + j * up]);
    std::vector<T> padded(taps - 1 + n_in + taps, T{0});
    std::copy(x.begin(), x.end(), padded.begin() + static_cast<std::ptrdiff_t>(taps - 1));
    const auto dot = detail::canonical_dot<T>();
    std::vector<T> y(n_out);
    for (std::size_t o = 0; o < n_out; ++o) {
        const std::size_t p = (o + pre_remove) * down;
        const std::size_t newest = p / up;  // padded index newest + taps - 1 holds x[newest]
        y[o] = newest >= n_in + taps - 1 ? T{0} : dot(phases.data() + (p % up) * taps, padded.data() + newest, taps);
    }
    return y;
}

template <Real T>
PolyphaseResampler<T>::PolyphaseResampler(std::size_t up, std::size_t down, std::span<const double> filter)
    : up_(up), down_(down) {
    std::tie(up_, down_) = reduce(up, down);
    if (filter.empty()) throw std::invalid_argument("PolyphaseResampler: the filter must not be empty");
    // Bounded so that no size or position product below can wrap: with up =
    // SIZE_MAX, filter.size() + up - 1 wrapped, the phase and history buffers
    // were empty and process() wrote past them (Phase 9.8, SC-005).
    constexpr std::size_t max_factor = std::size_t{1} << 31;
    if (up_ > max_factor || down_ > max_factor) {
        throw std::invalid_argument("PolyphaseResampler: the reduced ratio up/down must not exceed 2^31");
    }
    if (filter.size() > std::numeric_limits<std::size_t>::max() / 4 - up_) {
        throw std::invalid_argument("PolyphaseResampler: the filter is too long");
    }
    taps_per_phase_ = (filter.size() + up_ - 1) / up_;
    // Phase r holds taps h[r], h[r + up], h[r + 2 up], ... reversed, so that a
    // dot product with the contiguous input window (oldest first) applies them.
    phases_.assign(up_ * taps_per_phase_, T{0});
    for (std::size_t r = 0; r < up_; ++r) {
        for (std::size_t j = 0; j < taps_per_phase_; ++j) {
            const std::size_t k = r + j * up_;
            if (k < filter.size()) phases_[r * taps_per_phase_ + (taps_per_phase_ - 1 - j)] = static_cast<T>(filter[k]);
        }
    }
    history_.assign(2 * taps_per_phase_, T{0});
}

template <Real T>
std::size_t PolyphaseResampler<T>::max_output(std::size_t input_length) const noexcept {
    // Saturates instead of wrapping (a wrapped bound let a too-small output
    // pass the check in process(); Phase 9.8, SC-005).
    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    const std::size_t whole = input_length / down_, rest = input_length % down_;
    if (whole > (max - 1) / up_) return max;
    const std::size_t bound = whole * up_ + rest * up_ / down_;  // rest * up_ < 2^62
    return bound == max ? max : bound + 1;
}

template <Real T>
std::size_t PolyphaseResampler<T>::process(std::span<const T> in, std::span<T> out) {
    if (out.size() < max_output(in.size())) throw std::invalid_argument("PolyphaseResampler::process: output too small");
    // Output i is written after input floor(i*down/up) is read: in place works
    // only when outputs never run ahead of inputs (up <= down); any other
    // overlap overwrote inputs not yet read (Phase 9.8, SC-006).
    {
        const std::less<const T*> before;
        const bool overlap = !in.empty() && !out.empty() && before(in.data(), out.data() + out.size()) &&
                             before(out.data(), in.data() + in.size());
        if (overlap && !(in.data() == out.data() && up_ <= down_)) {
            throw std::invalid_argument("PolyphaseResampler::process: input and output overlap");
        }
    }
    const std::size_t taps = taps_per_phase_;
    std::size_t written = 0;
    for (const T sample : in) {
        history_[pos_] = sample;
        history_[pos_ + taps] = sample;
        pos_ = pos_ + 1 == taps ? 0 : pos_ + 1;
        ++consumed_;
        // Output i uses upsampled time p = i*down; its newest input is
        // floor(p/up) and it can be produced once that input has arrived.
        while (produced_ * down_ / up_ < consumed_) {
            const std::size_t p = produced_ * down_;
            const std::size_t newest = p / up_;        // index of the newest input used
            const std::size_t phase = p % up_;
            // The window holds inputs consumed_-taps .. consumed_-1; the newest
            // input needed may be older than the latest one received.
            const std::size_t back = consumed_ - 1 - newest;  // 0 if newest == last received
            const T* window = history_.data() + pos_;  // last `taps` inputs, oldest first
            const T* coeffs = phases_.data() + phase * taps;
            T acc{0};
            // window[taps - 1 - back - j] is input newest - j; coeffs[taps-1-j] is h[phase + j*up].
            for (std::size_t j = 0; j + back < taps; ++j) acc += coeffs[taps - 1 - j] * window[taps - 1 - back - j];
            out[written++] = acc;
            ++produced_;
        }
    }
    return written;
}

template <Real T>
void PolyphaseResampler<T>::reset() noexcept {
    std::fill(history_.begin(), history_.end(), T{0});
    pos_ = consumed_ = produced_ = 0;
}

template std::vector<float> resample_poly<float>(std::span<const float>, std::size_t, std::size_t, double);
template std::vector<double> resample_poly<double>(std::span<const double>, std::size_t, std::size_t, double);
template class PolyphaseResampler<float>;
template class PolyphaseResampler<double>;

}  // namespace mddsp
