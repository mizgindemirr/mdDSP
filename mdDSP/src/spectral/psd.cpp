#include "mddsp/spectral/psd.hpp"

#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/transforms/real_fft.hpp"
#include "transforms/transform_common.hpp"

namespace mddsp::spectral {
namespace {

template <Real T>
void validate(std::span<const T> x, std::span<const T> window, std::size_t overlap, double sample_rate) {
    const std::size_t n = window.size();
    if (n == 0) {
        throw std::invalid_argument("segment (window) must not be empty");
    }
    if (overlap >= n) {
        throw std::invalid_argument("overlap must be smaller than the segment length");
    }
    if (x.size() < n) {
        throw std::invalid_argument("signal (" + std::to_string(x.size()) + " samples) is shorter than one segment (" +
                                    std::to_string(n) + ")");
    }
    if (!(sample_rate > 0.0) || !std::isfinite(sample_rate)) {  // Phase 9.1 audit, L27
        throw std::invalid_argument("sample rate must be positive and finite");
    }
}

/// Detrended, windowed copy of segment `seg` into `buf`.
template <Real T>
void prepare_segment(const T* seg, std::span<const T> window, Detrend detrend, T* buf) {
    const std::size_t n = window.size();
    // Sums in double: a float32 running sum of a long segment with a DC
    // offset left a residual mean that inflated the low bins (audit finding).
    T mean{0};
    if (detrend == Detrend::constant) {
        double sum = 0;
        for (std::size_t i = 0; i < n; ++i) sum += static_cast<double>(seg[i]);
        mean = static_cast<T>(sum / static_cast<double>(n));
    }
    for (std::size_t i = 0; i < n; ++i) buf[i] = (seg[i] - mean) * window[i];
}

/// Shared core: averaged, scaled, one-sided conj(X) * Y, in double. When y is
/// x, the second transform is skipped and the imaginary parts are exactly
/// zero. The products and the result stay in double whatever T is: forming
/// them in float made float32 coherence scale-dependent (products of spectra
/// underflowed at amplitude 1e-12 and overflowed to NaN at 1e12; Phase 9.1
/// audit, M8). Callers round to T only their final values.
template <Real T>
void averaged_cross_spectrum(std::span<const T> x, std::span<const T> y, bool same, std::span<const T> window,
                             std::size_t overlap, double sample_rate, Detrend detrend, Scaling scaling,
                             std::span<std::complex<double>> out) {
    const std::size_t n = window.size();
    const std::size_t bins = n / 2 + 1;
    if (out.size() != bins) detail::throw_size_mismatch("spectral estimate (output)", bins, out.size());
    const std::size_t step = n - overlap;
    const std::size_t segments = 1 + (x.size() - n) / step;

    const RealFftPlan<T> plan(n);
    AlignedVector<T> buf(n);
    AlignedVector<Complex<T>> fx(bins), fy(bins);
    AlignedVector<Complex<T>> workspace(plan.workspace_size());
    // Accumulated in double: a float32 running sum over many segments lost
    // accuracy linearly in the segment count (audit finding).
    std::vector<double> acc_re(bins, 0.0), acc_im(bins, 0.0);
    for (std::size_t s = 0; s < segments; ++s) {
        prepare_segment<T>(x.data() + s * step, window, detrend, buf.data());
        plan.forward(buf, fx, Normalization::backward, workspace);
        if (!same) {
            prepare_segment<T>(y.data() + s * step, window, detrend, buf.data());
            plan.forward(buf, fy, Normalization::backward, workspace);
        }
        const AlignedVector<Complex<T>>& g = same ? fx : fy;
        for (std::size_t k = 0; k < bins; ++k) {
            const double xr = fx[k].real(), xi = fx[k].imag();
            const double yr = g[k].real(), yi = g[k].imag();
            acc_re[k] += xr * yr + xi * yi;  // Re(conj(X) Y)
            acc_im[k] += xr * yi - xi * yr;  // Im(conj(X) Y)
        }
    }

    double sum_w = 0.0, sum_w2 = 0.0;
    for (T w : window) {
        sum_w += static_cast<double>(w);
        sum_w2 += static_cast<double>(w) * static_cast<double>(w);
    }
    const double scale = scaling == Scaling::density ? 1.0 / (sample_rate * sum_w2) : 1.0 / (sum_w * sum_w);
    // An all-zero window (or one summing to zero for spectrum scaling) made
    // the scale infinite and every estimate inf or NaN without an error
    // (Phase 9.8, SC-029).
    if (!std::isfinite(scale)) {
        throw std::invalid_argument("spectral estimate: the window has zero energy (density) or zero sum (spectrum)");
    }
    const double base = scale / static_cast<double>(segments);
    for (std::size_t k = 0; k < bins; ++k) {
        // One-sided: every bin except DC and Nyquist also stands for its
        // negative-frequency mirror.
        // (Odd N has no Nyquist bin: every bin but DC is doubled.)
        const double factor = (k == 0 || (n % 2 == 0 && k == n / 2)) ? base : 2.0 * base;
        out[k] = {acc_re[k] * factor, same ? 0.0 : acc_im[k] * factor};
    }
}

}  // namespace

template <Real T>
void cross_spectral_density(std::span<const T> x, std::span<const T> y, std::span<const T> window,
                            std::size_t overlap, double sample_rate, Detrend detrend, Scaling scaling,
                            std::span<Complex<T>> out) {
    validate<T>(x, window, overlap, sample_rate);
    if (y.size() != x.size()) detail::throw_size_mismatch("cross_spectral_density (y)", x.size(), y.size());
    std::vector<std::complex<double>> c(out.size());
    averaged_cross_spectrum<T>(x, y, x.data() == y.data(), window, overlap, sample_rate, detrend, scaling, c);
    for (std::size_t k = 0; k < c.size(); ++k) out[k] = {static_cast<T>(c[k].real()), static_cast<T>(c[k].imag())};
}

template <Real T>
void welch(std::span<const T> x, std::span<const T> window, std::size_t overlap, double sample_rate,
           Detrend detrend, Scaling scaling, std::span<T> out) {
    validate<T>(x, window, overlap, sample_rate);
    const std::size_t bins = window.size() / 2 + 1;
    if (out.size() != bins) detail::throw_size_mismatch("welch (output)", bins, out.size());
    std::vector<std::complex<double>> c(bins);
    averaged_cross_spectrum<T>(x, x, true, window, overlap, sample_rate, detrend, scaling, c);
    for (std::size_t k = 0; k < bins; ++k) out[k] = static_cast<T>(c[k].real());
}

template <Real T>
void coherence(std::span<const T> x, std::span<const T> y, std::span<const T> window, std::size_t overlap,
               double sample_rate, Detrend detrend, std::span<T> out) {
    validate<T>(x, window, overlap, sample_rate);
    if (y.size() != x.size()) detail::throw_size_mismatch("coherence (y)", x.size(), y.size());
    const std::size_t bins = window.size() / 2 + 1;
    if (out.size() != bins) detail::throw_size_mismatch("coherence (output)", bins, out.size());
    std::vector<std::complex<double>> pxy(bins), pxx(bins), pyy(bins);
    averaged_cross_spectrum<T>(x, y, false, window, overlap, sample_rate, detrend, Scaling::density, pxy);
    averaged_cross_spectrum<T>(x, x, true, window, overlap, sample_rate, detrend, Scaling::density, pxx);
    averaged_cross_spectrum<T>(y, y, true, window, overlap, sample_rate, detrend, Scaling::density, pyy);
    for (std::size_t k = 0; k < bins; ++k) {
        // |Pxy|^2 / (Pxx Pyy). A zero denominator (a bin without power in x or
        // y) is 0/0, undefined: NaN, as SciPy. NaN or Inf input propagates.
        // Both used to return 0 silently (Phase 9.2).
        // Formed as (|Pxy| / Pxx) (|Pxy| / Pyy): the product Pxx Pyy
        // underflowed or overflowed for inputs below about 1e-77 or above
        // 1e77 in float64 (coherence 0 or NaN; Phase 9.2). Each ratio is
        // scale-free, so the domain is now that of the spectra themselves.
        const double sx = pxx[k].real(), sy = pyy[k].real();
        const double a = std::abs(pxy[k]);
        const bool defined = sx > 0.0 && sy > 0.0 && std::isfinite(sx) && std::isfinite(sy) && std::isfinite(a);
        out[k] = defined ? static_cast<T>((a / sx) * (a / sy)) : std::numeric_limits<T>::quiet_NaN();
    }
}

template <Real T>
void periodogram(std::span<const T> x, std::span<const T> window, double sample_rate, Detrend detrend,
                 Scaling scaling, std::span<T> out) {
    if (window.size() != x.size()) {
        detail::throw_size_mismatch("periodogram (window)", x.size(), window.size());
    }
    welch<T>(x, window, 0, sample_rate, detrend, scaling, out);
}

std::vector<double> rfft_frequencies(std::size_t n, double sample_rate) {
    std::vector<double> f(n / 2 + 1);
    for (std::size_t k = 0; k < f.size(); ++k) f[k] = static_cast<double>(k) * sample_rate / static_cast<double>(n);
    return f;
}

#define MDDSP_INSTANTIATE_SPECTRAL(T)                                                                          \
    template void welch<T>(std::span<const T>, std::span<const T>, std::size_t, double, Detrend, Scaling,       \
                           std::span<T>);                                                                       \
    template void cross_spectral_density<T>(std::span<const T>, std::span<const T>, std::span<const T>,         \
                                            std::size_t, double, Detrend, Scaling, std::span<Complex<T>>);      \
    template void coherence<T>(std::span<const T>, std::span<const T>, std::span<const T>, std::size_t, double, \
                               Detrend, std::span<T>);                                                          \
    template void periodogram<T>(std::span<const T>, std::span<const T>, double, Detrend, Scaling, std::span<T>);

MDDSP_INSTANTIATE_SPECTRAL(float)
MDDSP_INSTANTIATE_SPECTRAL(double)
#undef MDDSP_INSTANTIATE_SPECTRAL

}  // namespace mddsp::spectral
