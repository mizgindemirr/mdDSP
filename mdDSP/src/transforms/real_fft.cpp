#include "mddsp/transforms/real_fft.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

#include "transforms/transform_common.hpp"

namespace mddsp {

// Even N (docs/mathematics/real-fft.md): M = N/2, z[m] = x[2m] + i*x[2m+1],
// Z = FFT_M(z), w_k = exp(-2*pi*i*k/N),
//
//   X[k] = 1/2 * [ (Z[k] + conj Z[M-k]) - i*w_k*(Z[k] - conj Z[M-k]) ],  k = 0..M,
//
// with Z[M] = Z[0]. Bins k and M-k are computed together because each needs
// both Z[k] and Z[M-k]; this lets the separation run in place. The twiddle of
// the partner bin is w_{M-k} = -conj(w_k), so only w_0..w_{floor(M/2)} are
// stored. Odd N: a complex FFT of length N in the workspace.

namespace {
// Validated before the inner plan is built (members are initialised in
// declaration order, size_ first): the inner plan used to fail first, with
// a message about half the size (Phase 9.1 audit, L8).
template <Real T>
std::size_t checked_real_size(std::size_t size) {
    if (size == 0 || size > FftPlan<T>::max_size) {
        throw std::invalid_argument("RealFftPlan: size must be between 1 and 2^31, got " + std::to_string(size));
    }
    return size;
}

// The workspace must not overlap the input or the output (Phase 9.1 audit, L6).
template <Real T>
void require_workspace_disjoint(std::span<const T> a, std::span<const T> b, std::span<Complex<T>> workspace,
                                std::size_t used, const char* where) {
    if (used == 0) return;
    const std::span<const T> ws(reinterpret_cast<const T*>(workspace.data()), 2 * used);
    if (detail::ranges_overlap<T>(ws, a) || detail::ranges_overlap<T>(ws, b)) {
        throw std::invalid_argument(std::string(where) + ": the workspace overlaps the input or the output");
    }
}
}  // namespace

template <Real T>
RealFftPlan<T>::RealFftPlan(std::size_t size)
    : size_(checked_real_size<T>(size)), half_(size % 2 == 0 && size > 0 ? size / 2 : std::max<std::size_t>(size, 1)) {
    if (size == 0 || size > FftPlan<T>::max_size) {
        throw std::invalid_argument("RealFftPlan: size must be between 1 and 2^31, got " + std::to_string(size));
    }
    if (size % 2 == 0) {
        const std::size_t count = size / 4 + 1;
        twiddles_.resize(count);
        detail::generate_unit_roots(size, count, [&](std::size_t k, std::complex<double> w) {
            twiddles_[k] = {static_cast<T>(w.real()), static_cast<T>(w.imag())};
        });
    }
}

template <Real T>
std::size_t RealFftPlan<T>::workspace_size() const noexcept {
    if (size_ % 2 == 0) return half_.workspace_size();
    return size_ == 1 ? 0 : size_ + half_.workspace_size();
}

template <Real T>
void RealFftPlan<T>::forward(std::span<const T> in, std::span<Complex<T>> out, Normalization norm) const {
    if (workspace_size() == 0) {
        forward(in, out, norm, {});
        return;
    }
    AlignedVector<Complex<T>> ws(workspace_size());
    forward(in, out, norm, ws);
}

template <Real T>
void RealFftPlan<T>::inverse(std::span<const Complex<T>> in, std::span<T> out, Normalization norm) const {
    if (workspace_size() == 0) {
        inverse(in, out, norm, {});
        return;
    }
    AlignedVector<Complex<T>> ws(workspace_size());
    inverse(in, out, norm, ws);
}

template <Real T>
void RealFftPlan<T>::forward(std::span<const T> in, std::span<Complex<T>> out, Normalization norm,
                             std::span<Complex<T>> workspace) const {
    if (in.size() != size_) {
        detail::throw_size_mismatch("RealFftPlan::forward (input)", size_, in.size());
    }
    if (out.size() != spectrum_size()) {
        detail::throw_size_mismatch("RealFftPlan::forward (output)", spectrum_size(), out.size());
    }
    if (workspace.size() < workspace_size()) {
        detail::throw_size_mismatch("RealFftPlan::forward (workspace)", workspace_size(), workspace.size());
    }
    T* buf = reinterpret_cast<T*>(out.data());
    const std::span<const T> out_reals(buf, 2 * out.size());
    if (in.data() != buf && detail::ranges_overlap<T>(in, out_reals)) {
        throw std::invalid_argument("RealFftPlan::forward: input overlaps the output other than in place");
    }
    require_workspace_disjoint<T>(in, out_reals, workspace, workspace_size(), "RealFftPlan::forward");
    const T s = detail::scale_factor<T>(Direction::forward, norm, size_);
    T* ws = reinterpret_cast<T*>(workspace.data());

    if (size_ % 2 == 1) {
        if (size_ == 1) {
            out[0] = {in[0] * s, T{0}};
            return;
        }
        // Complex FFT of the real data in the workspace; keep bins 0..(N-1)/2.
        for (std::size_t i = 0; i < size_; ++i) {
            ws[2 * i] = in[i];
            ws[2 * i + 1] = T{0};
        }
        half_.transform_interleaved(ws, Direction::forward, ws + 2 * size_);
        for (std::size_t k = 0; k < out.size(); ++k) {
            out[k] = {ws[2 * k] * s, ws[2 * k + 1] * s};
        }
        out[0] = {out[0].real(), T{0}};
        return;
    }

    if (in.data() != buf) {
        std::copy(in.begin(), in.end(), buf);
    }
    const std::size_t m = size_ / 2;
    half_.transform_interleaved(buf, Direction::forward, ws);

    const T z0r = buf[0];
    const T z0i = buf[1];
    buf[0] = (z0r + z0i) * s;
    buf[1] = T{0};
    buf[2 * m] = (z0r - z0i) * s;
    buf[2 * m + 1] = T{0};

    const T h = s / T{2};
    const T* tw = reinterpret_cast<const T*>(twiddles_.data());
    for (std::size_t k = 1; k <= m / 2; ++k) {
        const std::size_t j = m - k;
        const T zkr = buf[2 * k];
        const T zki = buf[2 * k + 1];
        const T zjr = buf[2 * j];
        const T zji = buf[2 * j + 1];
        const T wr = tw[2 * k];
        const T wi = tw[2 * k + 1];
        // Bin k: A = Zk + conj Zj, B = Zk - conj Zj.
        {
            const T ar = zkr + zjr;
            const T ai = zki - zji;
            const T br = zkr - zjr;
            const T bi = zki + zji;
            buf[2 * k] = h * (ar + (wr * bi + wi * br));
            buf[2 * k + 1] = h * (ai - (wr * br - wi * bi));
        }
        if (j != k) {
            // Bin j: roles of Z[k] and Z[j] swapped, twiddle w_j = (-wr, wi).
            const T ar = zjr + zkr;
            const T ai = zji - zki;
            const T br = zjr - zkr;
            const T bi = zji + zki;
            buf[2 * j] = h * (ar + (-wr * bi + wi * br));
            buf[2 * j + 1] = h * (ai - (-wr * br - wi * bi));
        }
    }
}

template <Real T>
void RealFftPlan<T>::inverse(std::span<const Complex<T>> in, std::span<T> out, Normalization norm,
                             std::span<Complex<T>> workspace) const {
    if (in.size() != spectrum_size()) {
        detail::throw_size_mismatch("RealFftPlan::inverse (input)", spectrum_size(), in.size());
    }
    if (out.size() != size_) {
        detail::throw_size_mismatch("RealFftPlan::inverse (output)", size_, out.size());
    }
    if (workspace.size() < workspace_size()) {
        detail::throw_size_mismatch("RealFftPlan::inverse (workspace)", workspace_size(), workspace.size());
    }
    const std::span<const T> in_reals(reinterpret_cast<const T*>(in.data()), 2 * in.size());
    if (detail::ranges_overlap<T>(in_reals, out)) {
        throw std::invalid_argument("RealFftPlan::inverse: input and output must not overlap");
    }
    require_workspace_disjoint<T>(in_reals, out, workspace, workspace_size(), "RealFftPlan::inverse");
    const T s = detail::scale_factor<T>(Direction::inverse, norm, size_);
    const T* x = in_reals.data();
    T* ws = reinterpret_cast<T*>(workspace.data());

    if (size_ % 2 == 1) {
        if (size_ == 1) {
            out[0] = in[0].real() * s;
            return;
        }
        // Rebuild the full Hermitian spectrum (imaginary part of bin 0 ignored).
        ws[0] = x[0];
        ws[1] = T{0};
        for (std::size_t k = 1; k < in.size(); ++k) {
            ws[2 * k] = x[2 * k];
            ws[2 * k + 1] = x[2 * k + 1];
            ws[2 * (size_ - k)] = x[2 * k];
            ws[2 * (size_ - k) + 1] = -x[2 * k + 1];
        }
        half_.transform_interleaved(ws, Direction::inverse, ws + 2 * size_);
        for (std::size_t i = 0; i < size_; ++i) out[i] = ws[2 * i] * s;
        return;
    }

    // Rebuild 2*Z[k] = (X[k] + conj X[M-k]) + i*conj(w_k)*(X[k] - conj X[M-k]);
    // the factor 2 is absorbed because IFFT_M(2Z) = N*z, the unscaled inverse.
    const std::size_t m = size_ / 2;
    T* buf = out.data();
    const T x0 = x[0];
    const T xm = x[2 * m];
    buf[0] = x0 + xm;
    buf[1] = x0 - xm;

    const T* tw = reinterpret_cast<const T*>(twiddles_.data());
    auto rebuild = [&](std::size_t k, std::size_t j, T wr, T wi) {
        const T xkr = x[2 * k];
        const T xki = x[2 * k + 1];
        const T xjr = x[2 * j];
        const T xji = x[2 * j + 1];
        const T er = xkr + xjr;  // X[k] + conj X[j]
        const T ei = xki - xji;
        const T dr = xkr - xjr;  // X[k] - conj X[j]
        const T di = xki + xji;
        const T fr = dr * wr + di * wi;  // (X[k] - conj X[j]) * conj(w)
        const T fi = di * wr - dr * wi;
        buf[2 * k] = er - fi;
        buf[2 * k + 1] = ei + fr;
    };
    for (std::size_t k = 1; k <= m / 2; ++k) {
        const std::size_t j = m - k;
        const T wr = tw[2 * k];
        const T wi = tw[2 * k + 1];
        rebuild(k, j, wr, wi);
        if (j != k) {
            rebuild(j, k, -wr, wi);
        }
    }

    half_.transform_interleaved(buf, Direction::inverse, ws);
    if (s != T{1}) {
        for (T& v : out) v *= s;
    }
}

template class RealFftPlan<float>;
template class RealFftPlan<double>;

}  // namespace mddsp
