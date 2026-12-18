#include "mddsp/transforms/stft.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <optional>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "transforms/transform_common.hpp"

namespace mddsp {
namespace {

/// sum_t f(w[r + tH]) for each residue r in [0, H): the overlap-add of f(w)
/// in the interior of a long signal, which is periodic with period H.
template <Real T, typename F>
std::vector<double> periodic_overlap_sum(std::span<const T> window, std::size_t hop, F&& f) {
    std::vector<double> sums(hop, 0.0);
    for (std::size_t n = 0; n < window.size(); ++n) {
        sums[n % hop] += f(static_cast<double>(window[n]));
    }
    return sums;
}

// Validated in hop_'s initialiser, before plan_ is built (Phase 9.1 audit, L8).
// A non-finite window value made synthesize() zero or skip samples silently
// (NaN is not ordered by max_element), so it is rejected (Phase 9.2).
template <Real T>
std::size_t checked_hop(std::span<const T> window, std::size_t hop) {
    const std::size_t window_size = window.size();
    if (window_size == 0) throw std::invalid_argument("Stft: window must not be empty");
    for (const T v : window) {
        if (!std::isfinite(v)) throw std::invalid_argument("Stft: window values must be finite");
    }
    if (hop == 0 || hop > window_size) {
        throw std::invalid_argument("Stft: hop must be in [1, window length], got " + std::to_string(hop));
    }
    return hop;
}

}  // namespace

template <Real T>
Stft<T>::Stft(std::span<const T> window, std::size_t hop)
    : window_(window.begin(), window.end()), hop_(checked_hop<T>(window, hop)), plan_(window.size()) {}

template <Real T>
std::size_t Stft<T>::frame_count(std::size_t signal_length) const noexcept {
    return signal_length < frame_size() ? 0 : 1 + (signal_length - frame_size()) / hop_;
}

template <Real T>
std::size_t Stft<T>::signal_length(std::size_t frames) const noexcept {
    return frames == 0 ? 0 : (frames - 1) * hop_ + frame_size();
}

template <Real T>
void Stft<T>::analyze(std::span<const T> x, std::span<Complex<T>> out) const {
    const std::size_t frames = frame_count(x.size());
    // frames * bins is formed only once it cannot wrap (Phase 9.8, SC-011).
    if (frames > out.size() / bins()) {
        throw std::invalid_argument("Stft::analyze: the output is too small for " + std::to_string(frames) + " frames");
    }
    if (out.size() != frames * bins()) {
        detail::throw_size_mismatch("Stft::analyze (output)", frames * bins(), out.size());
    }
    const std::span<const T> out_reals(reinterpret_cast<const T*>(out.data()), 2 * out.size());
    if (detail::ranges_overlap<T>(x, out_reals)) {
        throw std::invalid_argument("Stft::analyze: input and output must not overlap");
    }
    const std::size_t n = frame_size();
    // Frame sizes with a Bluestein factor need a workspace: one per call.
    // Other sizes construct no container at all: even an empty std::vector
    // allocates a debug proxy under MSVC's debug iterators, which made this
    // documented allocation-free path allocate in Debug builds (Phase 9.3).
    std::optional<AlignedVector<Complex<T>>> storage;
    if (plan_.workspace_size() > 0) storage.emplace(plan_.workspace_size());
    const std::span<Complex<T>> workspace = storage ? std::span<Complex<T>>(*storage) : std::span<Complex<T>>();
    for (std::size_t t = 0; t < frames; ++t) {
        const std::span<Complex<T>> row = out.subspan(t * bins(), bins());
        // A row of N/2+1 complex values has room for the N windowed samples;
        // the real FFT then transforms them in place.
        T* reals = reinterpret_cast<T*>(row.data());
        const T* frame = x.data() + t * hop_;
        for (std::size_t i = 0; i < n; ++i) {
            reals[i] = window_[i] * frame[i];
        }
        plan_.forward(std::span<const T>(reals, n), row, Normalization::backward, workspace);
    }
}

template <Real T>
void Stft<T>::synthesize(std::span<const Complex<T>> spectra, std::span<T> out) const {
    if (spectra.size() % bins() != 0) {
        throw std::invalid_argument("Stft::synthesize: input size " + std::to_string(spectra.size()) +
                                    " is not a multiple of bins() = " + std::to_string(bins()));
    }
    const std::size_t frames = spectra.size() / bins();
    if (out.size() != signal_length(frames)) {
        detail::throw_size_mismatch("Stft::synthesize (output)", signal_length(frames), out.size());
    }
    // The output is accumulated while the spectra are still being read
    // (Phase 9.1 audit, L6: an overlapping output gave an error of 1.9).
    if (detail::ranges_overlap<T>(std::span<const T>(reinterpret_cast<const T*>(spectra.data()), 2 * spectra.size()),
                                  std::span<const T>(out))) {
        throw std::invalid_argument("Stft::synthesize: spectra and output must not overlap");
    }
    const std::size_t n = frame_size();
    AlignedVector<T> frame(n);
    AlignedVector<Complex<T>> workspace(plan_.workspace_size());
    std::vector<T> denominator(out.size(), T{0});
    std::fill(out.begin(), out.end(), T{0});
    for (std::size_t t = 0; t < frames; ++t) {
        plan_.inverse(spectra.subspan(t * bins(), bins()), frame, Normalization::backward, workspace);
        T* dst = out.data() + t * hop_;
        T* den = denominator.data() + t * hop_;
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] += window_[i] * frame[i];
            den[i] += window_[i] * window_[i];
        }
    }
    // Relative threshold (as SciPy's 1e-10, made scale-free): where only a
    // window tail covers a sample, the least-squares inverse divides by w^2,
    // so a modified STFT gave edge errors of e / w, up to 1e5 times the
    // perturbation for a 2048-point Hann window (Phase 9.1 audit, M6).
    // Such samples are not recoverable in a useful sense and are set to 0.
    const T peak = denominator.empty() ? T{0} : *std::max_element(denominator.begin(), denominator.end());
    const T floor = static_cast<T>(nola_threshold) * peak;
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = denominator[i] > floor ? out[i] / denominator[i] : T{0};
    }
}

template <Real T>
bool satisfies_cola(std::span<const T> window, std::size_t hop, double tolerance) {
    if (window.empty() || hop == 0 || hop > window.size()) return false;
    if (!std::all_of(window.begin(), window.end(), [](T v) { return std::isfinite(v); })) return false;  // Phase 9.2
    const auto sums = periodic_overlap_sum<T>(window, hop, [](double v) { return v; });
    const auto [lo, hi] = std::minmax_element(sums.begin(), sums.end());
    const double scale = std::max(std::abs(*lo), std::abs(*hi));
    return scale > 0 && (*hi - *lo) <= tolerance * scale;
}

template <Real T>
bool satisfies_nola(std::span<const T> window, std::size_t hop) {
    if (window.empty() || hop == 0 || hop > window.size()) return false;
    if (!std::all_of(window.begin(), window.end(), [](T v) { return std::isfinite(v); })) return false;  // Phase 9.2
    const auto sums = periodic_overlap_sum<T>(window, hop, [](double v) { return v * v; });
    const auto [lo, hi] = std::minmax_element(sums.begin(), sums.end());
    return *lo > nola_threshold * *hi;  // the threshold Stft::synthesize uses
}

template class Stft<float>;
template class Stft<double>;
template bool satisfies_cola<float>(std::span<const float>, std::size_t, double);
template bool satisfies_cola<double>(std::span<const double>, std::size_t, double);
template bool satisfies_nola<float>(std::span<const float>, std::size_t);
template bool satisfies_nola<double>(std::span<const double>, std::size_t);

}  // namespace mddsp
