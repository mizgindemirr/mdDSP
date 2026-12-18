#include "mddsp/transforms/dct.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>

#include "mddsp/transforms/fft.hpp"
#include "transforms/transform_common.hpp"

namespace mddsp {

namespace {
std::size_t checked_dct_size(std::size_t size) {  // before plan_ is built (Phase 9.1 audit, L8)
    if (size == 0) throw std::invalid_argument("DctPlan: size must be positive");
    return size;
}
}  // namespace

template <Real T>
DctPlan<T>::DctPlan(std::size_t size) : size_(checked_dct_size(size)), plan_(size) {
    // exp(-i pi k/(2N)) = w_{4N}^k, from the exactly reduced roots of unity.
    twiddles_.resize(size);
    detail::generate_unit_roots(4 * static_cast<std::uint64_t>(size), size, [&](std::size_t k, std::complex<double> w) {
        twiddles_[k] = {static_cast<T>(w.real()), static_cast<T>(w.imag())};
    });
}

template <Real T>
std::size_t DctPlan<T>::workspace_size() const noexcept {
    return plan_.spectrum_size() + (size_ + 1) / 2 + plan_.workspace_size();
}

template <Real T>
void DctPlan<T>::forward(std::span<const T> in, std::span<T> out, Normalization norm) const {
    AlignedVector<Complex<T>> workspace(workspace_size());
    forward(in, out, norm, workspace);
}

template <Real T>
void DctPlan<T>::forward(std::span<const T> in, std::span<T> out, Normalization norm,
                         std::span<Complex<T>> workspace) const {
    const std::size_t n = size_;
    if (in.size() != n) detail::throw_size_mismatch("DctPlan::forward (input)", n, in.size());
    if (out.size() != n) detail::throw_size_mismatch("DctPlan::forward (output)", n, out.size());
    if (norm == Normalization::forward) throw std::invalid_argument("DctPlan: use backward or ortho normalisation");
    if (workspace.size() < workspace_size()) {
        detail::throw_size_mismatch("DctPlan::forward (workspace)", workspace_size(), workspace.size());
    }
    {  // Phase 9.1 audit, L6
        const std::span<const T> ws(reinterpret_cast<const T*>(workspace.data()), 2 * workspace_size());
        if (detail::ranges_overlap<T>(ws, in) || detail::ranges_overlap<T>(ws, std::span<const T>(out))) {
            throw std::invalid_argument("DctPlan::forward: the workspace overlaps the input or the output");
        }
    }
    // Layout: [spectrum: N/2+1][v: N reals in ceil(N/2) complex slots][FFT workspace].
    // Viewing complex values as pairs of reals is allowed by [complex.numbers].
    const std::span<Complex<T>> spectrum = workspace.first(plan_.spectrum_size());
    const std::span<T> v(reinterpret_cast<T*>(workspace.data() + plan_.spectrum_size()), n);
    const std::span<Complex<T>> fft_ws = workspace.subspan(plan_.spectrum_size() + (n + 1) / 2, plan_.workspace_size());
    for (std::size_t i = 0; 2 * i < n; ++i) v[i] = in[2 * i];
    for (std::size_t i = 0; 2 * i + 1 < n; ++i) v[n - 1 - i] = in[2 * i + 1];
    plan_.forward(v, spectrum, Normalization::backward, fft_ws);
    const T ortho0 = static_cast<T>(std::sqrt(1.0 / (4.0 * static_cast<double>(n))));
    const T ortho = static_cast<T>(std::sqrt(1.0 / (2.0 * static_cast<double>(n))));
    for (std::size_t k = 0; k < n; ++k) {
        // V[k] for k > N/2 from Hermitian symmetry of the real sequence v.
        const Complex<T> vk = k < spectrum.size() ? spectrum[k] : std::conj(spectrum[n - k]);
        const Complex<T> w = twiddles_[k];
        T x = T{2} * (w.real() * vk.real() - w.imag() * vk.imag());
        if (norm == Normalization::ortho) x *= k == 0 ? ortho0 : ortho;
        out[k] = x;
    }
}

template <Real T>
void DctPlan<T>::inverse(std::span<const T> in, std::span<T> out, Normalization norm) const {
    const std::size_t n = size_;
    if (in.size() != n) detail::throw_size_mismatch("DctPlan::inverse (input)", n, in.size());
    if (out.size() != n) detail::throw_size_mismatch("DctPlan::inverse (output)", n, out.size());
    if (norm == Normalization::forward) throw std::invalid_argument("DctPlan: use backward or ortho normalisation");
    // Undo the orthonormal scaling first, then invert the backward DCT-II:
    // V[k] = e^{i pi k/2N} (X[k] - i X[N-k]) / 2 with X[N] = 0, v = IRFFT(V).
    const double nd = static_cast<double>(n);
    const T un0 = norm == Normalization::ortho ? static_cast<T>(std::sqrt(4.0 * nd)) : T{1};
    const T un = norm == Normalization::ortho ? static_cast<T>(std::sqrt(2.0 * nd)) : T{1};
    auto coefficient = [&](std::size_t k) { return k == 0 ? in[0] * un0 : (k < n ? in[k] * un : T{0}); };
    AlignedVector<Complex<T>> spectrum(plan_.spectrum_size());
    for (std::size_t k = 0; k < spectrum.size(); ++k) {
        const T a = coefficient(k) / T{2};
        const T b = -coefficient(n - k) / T{2};  // -i X[N-k]/2 as (0, b)
        const Complex<T> w = std::conj(twiddles_[k]);
        spectrum[k] = {w.real() * a - w.imag() * b, w.real() * b + w.imag() * a};
    }
    AlignedVector<T> v(n);
    plan_.inverse(spectrum, v);
    for (std::size_t i = 0; 2 * i < n; ++i) out[2 * i] = v[i];
    for (std::size_t i = 0; 2 * i + 1 < n; ++i) out[2 * i + 1] = v[n - 1 - i];
}

template <Real T>
void analytic_signal(std::span<const T> x, std::span<Complex<T>> out) {
    if (x.empty()) throw std::invalid_argument("analytic_signal: input is empty");
    analytic_signal<T>(x, out, FftPlan<T>(x.size()));
}

template <Real T>
void analytic_signal(std::span<const T> x, std::span<Complex<T>> out, const FftPlan<T>& plan) {
    const std::size_t n = x.size();
    if (n == 0) throw std::invalid_argument("analytic_signal: input is empty");
    if (out.size() != n) detail::throw_size_mismatch("analytic_signal (output)", n, out.size());
    if (plan.size() != n) detail::throw_size_mismatch("analytic_signal (plan)", n, plan.size());
    // Writing out[i] overwrote x[2i], x[2i+1] before they were read when the
    // arrays overlapped (Phase 9.1 audit, L6).
    if (detail::ranges_overlap<T>(x, std::span<const T>(reinterpret_cast<const T*>(out.data()), 2 * n))) {
        throw std::invalid_argument("analytic_signal: input and output must not overlap");
    }
    for (std::size_t i = 0; i < n; ++i) out[i] = {x[i], T{0}};
    plan.execute_inplace(out, Direction::forward);
    // Keep DC (and Nyquist for even N), double positive, zero negative frequencies.
    const std::size_t positive_end = (n + 1) / 2;  // bins 1..positive_end-1 are doubled
    for (std::size_t k = 1; k < positive_end; ++k) out[k] *= T{2};
    for (std::size_t k = n / 2 + 1; k < n; ++k) out[k] = {T{0}, T{0}};
    plan.execute_inplace(out, Direction::inverse);
}

template <Real T>
Complex<T> goertzel(std::span<const T> x, double frequency, double sample_rate) {
    if (!(sample_rate > 0.0) || !std::isfinite(sample_rate)) {  // L27
        throw std::invalid_argument("goertzel: sample rate must be positive and finite");
    }
    if (!std::isfinite(frequency)) throw std::invalid_argument("goertzel: frequency must be finite");  // Phase 9.2
    const double w = 2.0 * std::numbers::pi * frequency / sample_rate;
    // The recursion runs in double for both sample types. In float, 2 cos w
    // rounded to exactly 2 for w < 2^-12 and the recursion ran at w = 0:
    // N = 1e5 samples at f/fs = 1e-5 gave a relative error of 6 (Phase 9.2).
    const double c = 2.0 * std::cos(w);
    double s1 = 0, s2 = 0;
    for (const T v : x) {
        const double s0 = static_cast<double>(v) + c * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    // X = e^{-i w (N-1)} (s[N-1] - e^{-i w} s[N-2]); the phase factor is applied in double.
    const std::complex<double> y = std::complex<double>(s1, 0.0) - std::polar(1.0, -w) * static_cast<double>(s2);
    const double n1 = static_cast<double>(x.empty() ? 0 : x.size() - 1);
    const std::complex<double> r = y * std::polar(1.0, -w * n1);
    return {static_cast<T>(r.real()), static_cast<T>(r.imag())};
}

template class DctPlan<float>;
template class DctPlan<double>;
template void analytic_signal<float>(std::span<const float>, std::span<Complex<float>>);
template void analytic_signal<double>(std::span<const double>, std::span<Complex<double>>);
template void analytic_signal<float>(std::span<const float>, std::span<Complex<float>>, const FftPlan<float>&);
template void analytic_signal<double>(std::span<const double>, std::span<Complex<double>>, const FftPlan<double>&);
template Complex<float> goertzel<float>(std::span<const float>, double, double);
template Complex<double> goertzel<double>(std::span<const double>, double, double);

}  // namespace mddsp
