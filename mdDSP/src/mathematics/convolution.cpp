#include "mddsp/mathematics/convolution.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/transforms/real_fft.hpp"
#include "transforms/transform_common.hpp"

namespace mddsp {
namespace {

template <Real T>
void convolve_direct(std::span<const T> a, std::span<const T> b, std::span<T> out) noexcept {
    const std::size_t na = a.size();
    const std::size_t nb = b.size();
    for (std::size_t k = 0; k < na + nb - 1; ++k) {
        const std::size_t first = k + 1 > nb ? k + 1 - nb : 0;
        const std::size_t last = std::min(k, na - 1);
        T acc{0};
        for (std::size_t i = first; i <= last; ++i) {
            acc += a[i] * b[k - i];
        }
        out[k] = acc;
    }
}

template <Real T>
void convolve_fft(std::span<const T> a, std::span<const T> b, std::span<T> out) {
    const std::size_t n_out = a.size() + b.size() - 1;
    const std::size_t len = std::bit_ceil(n_out);
    const RealFftPlan<T> plan(len);
    AlignedVector<T> padded(len);
    AlignedVector<Complex<T>> fa(plan.spectrum_size());
    AlignedVector<Complex<T>> fb(plan.spectrum_size());

    std::copy(a.begin(), a.end(), padded.begin());
    plan.forward(padded, fa);
    std::fill(padded.begin(), padded.end(), T{0});
    std::copy(b.begin(), b.end(), padded.begin());
    plan.forward(padded, fb);
    for (std::size_t k = 0; k < fa.size(); ++k) {
        const T ar = fa[k].real();
        const T ai = fa[k].imag();
        const T br = fb[k].real();
        const T bi = fb[k].imag();
        fa[k] = {ar * br - ai * bi, ar * bi + ai * br};
    }
    plan.inverse(fa, padded);
    std::copy(padded.begin(), padded.begin() + static_cast<std::ptrdiff_t>(n_out), out.begin());
}

template <Real T>
void check(const char* where, std::span<const T> a, std::span<const T> b, std::span<T> out, std::size_t expected) {
    if (a.empty() || b.empty()) {
        throw std::invalid_argument(std::string(where) + ": inputs must not be empty");
    }
    if (out.size() != expected) {
        detail::throw_size_mismatch(where, expected, out.size());
    }
    const std::span<const T> o(out.data(), out.size());
    if (detail::ranges_overlap<T>(a, o) || detail::ranges_overlap<T>(b, o)) {
        throw std::invalid_argument(std::string(where) + ": output must not overlap the inputs");
    }
}

}  // namespace

// Cost model in nanoseconds: direct summation costs about c_direct per
// multiply-add; the FFT method about c_fft * L*log2(L) + c_fixed for its three
// real FFTs, spectrum product and buffer allocation. The constants are
// estimates from the Phase 1/2 timings on the reference machine; the
// `convolve` section of mddsp_phase2_benchmark checks the resulting
// decision against both methods (docs/performance/phase2-report.md: correct
// in all 58 measured cases). Only the ratio of the two costs matters.
ConvolutionMethod choose_convolution_method(std::size_t na, std::size_t nb) {
    constexpr double c_direct = 0.55;
    constexpr double c_fft = 2.3;
    constexpr double c_fixed = 1500.0;
    const double len = static_cast<double>(std::bit_ceil(na + nb - 1));
    const double direct = c_direct * static_cast<double>(na) * static_cast<double>(nb);
    const double fft = c_fft * len * std::log2(std::max(len, 2.0)) + c_fixed;
    return direct <= fft ? ConvolutionMethod::direct : ConvolutionMethod::fft;
}

template <Real T>
void convolve(std::span<const T> a, std::span<const T> b, std::span<T> out, ConvolutionMethod method) {
    check<T>("convolve", a, b, out, a.size() + b.size() - 1);
    if (method == ConvolutionMethod::automatic) {
        method = choose_convolution_method(a.size(), b.size());
    }
    if (method == ConvolutionMethod::fft) {
        convolve_fft<T>(a, b, out);
    } else {
        convolve_direct<T>(a, b, out);
    }
}

template <Real T>
void correlate(std::span<const T> a, std::span<const T> b, std::span<T> out, ConvolutionMethod method) {
    check<T>("correlate", a, b, out, a.size() + b.size() - 1);
    std::vector<T> reversed(b.rbegin(), b.rend());
    convolve<T>(a, reversed, out, method);
}

template <Real T>
void circular_convolve(std::span<const T> a, std::span<const T> b, std::span<T> out, ConvolutionMethod method) {
    if (a.size() != b.size()) {
        detail::throw_size_mismatch("circular_convolve (second input)", a.size(), b.size());
    }
    check<T>("circular_convolve", a, b, out, a.size());
    const std::size_t n = a.size();
    std::vector<T> linear(2 * n - 1);
    convolve<T>(a, b, linear, method);
    // Fold the linear result: index k + N wraps onto k.
    out[n - 1] = linear[n - 1];
    for (std::size_t k = 0; k + 1 < n; ++k) {
        out[k] = linear[k] + linear[k + n];
    }
}

#define MDDSP_INSTANTIATE_CONVOLUTION(T)                                                                        \
    template void convolve<T>(std::span<const T>, std::span<const T>, std::span<T>, ConvolutionMethod);           \
    template void correlate<T>(std::span<const T>, std::span<const T>, std::span<T>, ConvolutionMethod);          \
    template void circular_convolve<T>(std::span<const T>, std::span<const T>, std::span<T>, ConvolutionMethod);

MDDSP_INSTANTIATE_CONVOLUTION(float)
MDDSP_INSTANTIATE_CONVOLUTION(double)
#undef MDDSP_INSTANTIATE_CONVOLUTION

}  // namespace mddsp
