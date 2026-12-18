#include "mddsp/filters/filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "filters/fir_kernels.hpp"
#include "transforms/transform_common.hpp"

namespace mddsp {
namespace {

template <Real T>
void check_block(const char* where, std::span<const T> in, std::span<T> out) {
    if (out.size() != in.size()) {
        detail::throw_size_mismatch(where, in.size(), out.size());
    }
    const std::span<const T> o(out.data(), out.size());
    if (in.data() != out.data() && detail::ranges_overlap<T>(in, o)) {
        throw std::invalid_argument(std::string(where) + ": input and output partially overlap");
    }
}

template <Real T>
void require_finite(const char* where, std::span<const T> values) {
    for (T v : values) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument(std::string(where) + ": coefficients must be finite");
        }
    }
}

}  // namespace

namespace detail {
#if !(defined(__aarch64__) || defined(_M_ARM64))
BlockKernel<float> fir_block_neon_f32() { return nullptr; }
BlockKernel<double> fir_block_neon_f64() { return nullptr; }
DotKernel<float> dot_canonical_neon_f32() { return nullptr; }
DotKernel<double> dot_canonical_neon_f64() { return nullptr; }
#endif

template <typename T>
DotKernel<T> canonical_dot() {
    if (simd_supported(SimdLevel::avx2)) {
        if constexpr (sizeof(T) == 4) return dot_canonical_avx2_f32(); else return dot_canonical_avx2_f64();
    }
    if (simd_supported(SimdLevel::neon)) {
        if constexpr (sizeof(T) == 4) return dot_canonical_neon_f32(); else return dot_canonical_neon_f64();
    }
    return &dot_canonical_scalar<T>;
}
template DotKernel<float> canonical_dot<float>();
template DotKernel<double> canonical_dot<double>();
}  // namespace detail

// ---------------------------------------------------------------- FIR

template <Real T>
FirFilter<T>::FirFilter(std::span<const T> taps, SimdLevel simd)
    : taps_(taps.begin(), taps.end()), reversed_(taps.rbegin(), taps.rend()),
      buffer_(taps.empty() ? 0 : taps.size() - 1 + chunk, T{0}) {
    if (taps.empty()) {
        throw std::invalid_argument("FirFilter: at least one tap is required");
    }
    require_finite<T>("FirFilter", taps);
    if (!simd_supported(simd)) throw std::invalid_argument("FirFilter: SIMD level not supported");
    // FIR kernels exist for AVX2 (also used for avx512 requests) and NEON;
    // all of them reproduce dot_canonical_scalar bit for bit.
    const bool avx2 = simd != SimdLevel::scalar && simd != SimdLevel::neon && simd_supported(SimdLevel::avx2);
    const bool neon = (simd == SimdLevel::automatic || simd == SimdLevel::neon) && simd_supported(SimdLevel::neon);
    if constexpr (sizeof(T) == 4) {
        block_ = avx2 ? detail::fir_block_avx2_f32()
               : neon ? detail::fir_block_neon_f32()
                      : &detail::fir_block_scalar<float>;
    } else {
        block_ = avx2 ? detail::fir_block_avx2_f64()
               : neon ? detail::fir_block_neon_f64()
                      : &detail::fir_block_scalar<double>;
    }
}

template <Real T>
void FirFilter<T>::process(std::span<const T> in, std::span<T> out) {
    check_block<T>("FirFilter::process", in, out);
    const std::size_t k_taps = taps_.size();
    const std::size_t history = k_taps - 1;
    T* buf = buffer_.data();
    for (std::size_t pos = 0; pos < in.size(); pos += chunk) {
        const std::size_t count = std::min(chunk, in.size() - pos);
        // Append the new inputs after the history (read before `out` is
        // written, so in == out is safe), filter, then keep the last K-1.
        std::copy_n(in.begin() + static_cast<std::ptrdiff_t>(pos), count, buf + history);
        block_(reversed_.data(), k_taps, buf, out.data() + pos, count);
        std::copy(buf + count, buf + count + history, buf);
    }
}

template <Real T>
void FirFilter<T>::reset() noexcept {
    std::fill(buffer_.begin(), buffer_.end(), T{0});
}

// ---------------------------------------------------------------- SOS

template <Real T>
SosFilter<T>::SosFilter(std::span<const T> sos) {
    if constexpr (std::is_same_v<T, double>) {
        init(sos);
    } else {
        const std::vector<double> wide(sos.begin(), sos.end());
        init(wide);
    }
}

template <Real T>
SosFilter<T>::SosFilter(std::span<const double> sos)
    requires(!std::is_same_v<T, double>)
{
    init(sos);
}

template <Real T>
void SosFilter<T>::init(std::span<const double> sos) {
    if (sos.empty() || sos.size() % 6 != 0) {
        throw std::invalid_argument("SosFilter: expected 6 coefficients per section, got " +
                                    std::to_string(sos.size()));
    }
    require_finite<double>("SosFilter", sos);
    const std::size_t count = sos.size() / 6;
    coefficients_.resize(5 * count);
    state_.assign(2 * count, 0.0);
    for (std::size_t s = 0; s < count; ++s) {
        const double* row = sos.data() + 6 * s;
        const double a0 = row[3];
        if (a0 == 0.0) {
            throw std::invalid_argument("SosFilter: a0 of section " + std::to_string(s) + " is zero");
        }
        double* c = coefficients_.data() + 5 * s;
        c[0] = row[0] / a0;
        c[1] = row[1] / a0;
        c[2] = row[2] / a0;
        c[3] = row[4] / a0;
        c[4] = row[5] / a0;
    }
    // Dividing by a tiny a0 can overflow after the input check passed: the
    // filter then produced inf and NaN (Phase 9.1 audit, L28).
    require_finite<double>("SosFilter (after normalising by a0)", coefficients_);
}

namespace {

// S consecutive sections over a block, sample by sample, with coefficients
// and state in local variables: the loop-carried state then stays in
// registers instead of going through memory on every sample (a store and a
// reload on the recursion's critical path; Phase 5 report §5). Each section
// performs exactly the operations of the plain loop, in the same order.
template <typename T, std::size_t S>
void sos_group(const T* coefficients, T* state, const T* in, T* out, std::size_t len) noexcept {
    T c[S][5], s0[S], s1[S];
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t k = 0; k < 5; ++k) c[s][k] = coefficients[5 * s + k];
        s0[s] = state[2 * s];
        s1[s] = state[2 * s + 1];
    }
    for (std::size_t n = 0; n < len; ++n) {
        T x = in[n];
        for (std::size_t s = 0; s < S; ++s) {
            const T y = c[s][0] * x + s0[s];
            s0[s] = c[s][1] * x - c[s][3] * y + s1[s];
            s1[s] = c[s][2] * x - c[s][4] * y;
            x = y;
        }
        out[n] = x;
    }
    for (std::size_t s = 0; s < S; ++s) {
        state[2 * s] = s0[s];
        state[2 * s + 1] = s1[s];
    }
}


// Groups of up to four sections, one group after the other over the whole
// block: every section sees the same input sequence as in a sample-major loop
// over all sections, so the output is identical.
void sos_cascade(const double* coefficients, double* state, std::size_t count, const double* in, double* out,
                 std::size_t len) noexcept {
    const double* src = in;
    for (std::size_t first = 0; first < count; first += 4) {
        const double* c = coefficients + 5 * first;
        double* st = state + 2 * first;
        switch (std::min<std::size_t>(4, count - first)) {
            case 1: sos_group<double, 1>(c, st, src, out, len); break;
            case 2: sos_group<double, 2>(c, st, src, out, len); break;
            case 3: sos_group<double, 3>(c, st, src, out, len); break;
            default: sos_group<double, 4>(c, st, src, out, len); break;
        }
        src = out;
    }
}

}  // namespace

template <Real T>
void SosFilter<T>::process(std::span<const T> in, std::span<T> out) {
    check_block<T>("SosFilter::process", in, out);
    if constexpr (std::is_same_v<T, double>) {
        sos_cascade(coefficients_.data(), state_.data(), sections(), in.data(), out.data(), in.size());
    } else {
        // Widened in chunks, as the Python API's float32 path
        // (rows_sosfilt_widened_f32): the same operations in the same order,
        // so the outputs agree bit for bit. in == out is allowed: a chunk is
        // read completely before any of it is written.
        constexpr std::size_t chunk = 512;
        alignas(64) double buf[chunk];
        for (std::size_t i = 0; i < in.size(); i += chunk) {
            const std::size_t len = std::min(chunk, in.size() - i);
            for (std::size_t k = 0; k < len; ++k) buf[k] = static_cast<double>(in[i + k]);
            sos_cascade(coefficients_.data(), state_.data(), sections(), buf, buf, len);
            for (std::size_t k = 0; k < len; ++k) out[i + k] = static_cast<T>(buf[k]);
        }
    }
}

template <Real T>
void SosFilter<T>::reset() noexcept {
    std::fill(state_.begin(), state_.end(), 0.0);
}

// ---------------------------------------------------------------- IIR (b, a)

template <Real T>
IirFilter<T>::IirFilter(std::span<const T> b, std::span<const T> a) {
    if (b.empty() || a.empty()) {
        throw std::invalid_argument("IirFilter: b and a must not be empty");
    }
    if (a[0] == T{0}) {
        throw std::invalid_argument("IirFilter: a[0] must not be zero");
    }
    require_finite<T>("IirFilter", b);
    require_finite<T>("IirFilter", a);
    const std::size_t order = std::max(a.size(), b.size());
    b_.assign(order, T{0});
    a_.assign(order, T{0});
    for (std::size_t i = 0; i < b.size(); ++i) b_[i] = b[i] / a[0];
    for (std::size_t i = 0; i < a.size(); ++i) a_[i] = a[i] / a[0];
    // lfilter([1], [1e-310, .5], x) gave [inf nan nan ...] (Phase 9.1 audit, L28).
    require_finite<T>("IirFilter (after normalising by a[0])", b_);
    require_finite<T>("IirFilter (after normalising by a[0])", a_);
    state_.assign(order - 1, T{0});
}

template <Real T>
void IirFilter<T>::process(std::span<const T> in, std::span<T> out) {
    check_block<T>("IirFilter::process", in, out);
    const std::size_t m = state_.size();  // filter order
    T* z = state_.data();
    for (std::size_t n = 0; n < in.size(); ++n) {
        const T x = in[n];
        const T y = (m == 0 ? T{0} : z[0]) + b_[0] * x;
        for (std::size_t i = 0; i + 1 < m; ++i) {
            z[i] = z[i + 1] + b_[i + 1] * x - a_[i + 1] * y;
        }
        if (m > 0) {
            z[m - 1] = b_[m] * x - a_[m] * y;
        }
        out[n] = y;
    }
}

template <Real T>
void IirFilter<T>::reset() noexcept {
    std::fill(state_.begin(), state_.end(), T{0});
}

template class FirFilter<float>;
template class FirFilter<double>;
template class SosFilter<float>;
template class SosFilter<double>;
template class IirFilter<float>;
template class IirFilter<double>;

}  // namespace mddsp
