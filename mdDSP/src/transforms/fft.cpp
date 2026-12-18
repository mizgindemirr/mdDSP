#include "mddsp/transforms/fft.hpp"

#include <algorithm>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "transforms/kernels.hpp"
#include "transforms/parallel_split.hpp"
#include "transforms/transform_common.hpp"

namespace mddsp {
namespace {

// Kernels operate on the interleaved real view of std::complex<T> arrays,
// which [complex.numbers.general] permits. Complex multiplication is written
// out so the operation sequence does not depend on the standard library
// (see ADR-0002).

template <typename T>
void scale_in_place(std::span<Complex<T>> data, T scale) noexcept {
    if (scale == T{1}) {
        return;
    }
    for (Complex<T>& z : data) {
        z = {z.real() * scale, z.imag() * scale};
    }
}


// ---------------------------------------------------------------- mixed radix
//
// One stage combines r sub-transforms of length L into transforms of length
// L*r (docs/mathematics/fft-any-length.md §2). For every group and every
// k < L, the r inputs e_j = d[group + j*L + k] are multiplied by the twiddles
// w_N^{j*k*s} (s = N/(L*r)) and passed through an r-point DFT, whose outputs
// overwrite the same r positions. `tw` holds w_N^m for m in [0, N).

template <typename T>
struct Cx {
    T re, im;
};

template <typename T>
inline Cx<T> add(Cx<T> a, Cx<T> b) { return {a.re + b.re, a.im + b.im}; }
template <typename T>
inline Cx<T> sub(Cx<T> a, Cx<T> b) { return {a.re - b.re, a.im - b.im}; }
template <typename T>
inline Cx<T> mul(Cx<T> a, Cx<T> b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
template <typename T>
inline Cx<T> scaled(T c, Cx<T> a) { return {c * a.re, c * a.im}; }
/// i * c * a
template <typename T>
inline Cx<T> rotate(T c, Cx<T> a) { return {-c * a.im, c * a.re}; }

// Conjugate for the inverse transform (exact).
template <typename T, bool Inverse>
inline Cx<T> load_root(const T* p) {
    return {p[0], Inverse ? -p[1] : p[1]};
}

// One stage of radix R (R = 0: generic radix r at run time). `stw` holds the
// stage's twiddles [k][j-1] = w_N^{j k s}, `rtab` the r x r roots w_r^{jq mod r}
// (both copies of values of the full table `tw`, so the arithmetic is exactly
// that of the original strided version). The r-point butterflies are those
// of docs/mathematics/fft-any-length.md §2.
template <typename T, bool Inverse, std::size_t R>
void stage(T* d, std::size_t n, std::size_t r_runtime, std::size_t l, const T* stw, const T* rtab) noexcept {
    constexpr std::size_t max_radix = 13;
    const std::size_t r = R ? R : r_runtime;
    const std::size_t span = l * r;
    Cx<T> t[max_radix];
    Cx<T> y[max_radix];
    // Constants of the specialised butterflies: w_r and w_r^2 (row 1 of rtab).
    const Cx<T> w1 = (R == 3 || R == 5) ? load_root<T, Inverse>(rtab + 2 * (r + 1)) : Cx<T>{};
    const Cx<T> w2 = R == 5 ? load_root<T, Inverse>(rtab + 2 * (r + 2)) : Cx<T>{};
    const T sign4 = Inverse ? T{1} : T{-1};  // w_4 = -i (forward), +i (inverse)

    for (std::size_t group = 0; group < n; group += span) {
        for (std::size_t k = 0; k < l; ++k) {
            T* base = d + 2 * (group + k);
            const T* wk = stw + 2 * k * (r - 1);
            t[0] = {base[0], base[1]};
            for (std::size_t j = 1; j < r; ++j) {
                const Cx<T> e{base[2 * j * l], base[2 * j * l + 1]};
                t[j] = k == 0 ? e : mul(e, load_root<T, Inverse>(wk + 2 * (j - 1)));
            }
            if constexpr (R == 2) {
                y[0] = add(t[0], t[1]);
                y[1] = sub(t[0], t[1]);
            } else if constexpr (R == 3) {
                const Cx<T> sum = add(t[1], t[2]);
                const Cx<T> m = add(t[0], scaled(w1.re, sum));
                const Cx<T> d12 = rotate(w1.im, sub(t[1], t[2]));
                y[0] = add(t[0], sum);
                y[1] = add(m, d12);
                y[2] = sub(m, d12);
            } else if constexpr (R == 4) {
                const Cx<T> a = add(t[0], t[2]);
                const Cx<T> b = sub(t[0], t[2]);
                const Cx<T> c = add(t[1], t[3]);
                const Cx<T> e = rotate(sign4, sub(t[1], t[3]));
                y[0] = add(a, c);
                y[2] = sub(a, c);
                y[1] = add(b, e);
                y[3] = sub(b, e);
            } else if constexpr (R == 5) {
                const Cx<T> s14 = add(t[1], t[4]);
                const Cx<T> s23 = add(t[2], t[3]);
                const Cx<T> d14 = sub(t[1], t[4]);
                const Cx<T> d23 = sub(t[2], t[3]);
                const Cx<T> a1 = add(t[0], add(scaled(w1.re, s14), scaled(w2.re, s23)));
                const Cx<T> a2 = add(t[0], add(scaled(w2.re, s14), scaled(w1.re, s23)));
                const Cx<T> b1 = add(rotate(w1.im, d14), rotate(w2.im, d23));
                const Cx<T> b2 = sub(rotate(w2.im, d14), rotate(w1.im, d23));
                y[0] = add(t[0], add(s14, s23));
                y[1] = add(a1, b1);
                y[4] = sub(a1, b1);
                y[2] = add(a2, b2);
                y[3] = sub(a2, b2);
            } else {
                // Generic r-point DFT, O(r^2): y_q = sum_j t_j w_r^{jq}.
                for (std::size_t q = 0; q < r; ++q) {
                    Cx<T> acc = t[0];
                    const T* row = rtab + 2 * (q * r);
                    for (std::size_t j = 1; j < r; ++j) {
                        acc = add(acc, mul(t[j], load_root<T, Inverse>(row + 2 * j)));
                    }
                    y[q] = acc;
                }
            }
            for (std::size_t q = 0; q < r; ++q) {
                base[2 * q * l] = y[q].re;
                base[2 * q * l + 1] = y[q].im;
            }
        }
    }
}

template <typename T, bool Inverse>
void run_stage(T* d, std::size_t n, std::size_t r, std::size_t l, const T* stw, const T* rtab) noexcept {
    switch (r) {
        case 2: stage<T, Inverse, 2>(d, n, r, l, stw, rtab); break;
        case 3: stage<T, Inverse, 3>(d, n, r, l, stw, rtab); break;
        case 4: stage<T, Inverse, 4>(d, n, r, l, stw, rtab); break;
        case 5: stage<T, Inverse, 5>(d, n, r, l, stw, rtab); break;
        default: stage<T, Inverse, 0>(d, n, r, l, stw, rtab); break;
    }
}

/// Radices for a mixed-radix factorisation (4s first, then 2, 3, 5, 7, 11,
/// 13), or an empty vector if a prime factor above 13 remains.
std::vector<std::uint32_t> smooth_factors(std::size_t n) {
    std::vector<std::uint32_t> f;
    while (n % 4 == 0) {
        f.push_back(4);
        n /= 4;
    }
    for (std::uint32_t p : {2u, 3u, 5u, 7u, 11u, 13u}) {
        while (n % p == 0) {
            f.push_back(p);
            n /= p;
        }
    }
    return n == 1 ? f : std::vector<std::uint32_t>{};
}

}  // namespace

template <Real T>
FftPlan<T>::FftPlan(std::size_t size, FftTraversal traversal, SimdLevel simd)
    : size_(size), traversal_(traversal), algorithm_(FftAlgorithm::radix2) {
    if (!detail::cpu_supports(simd)) {
        throw std::invalid_argument("FftPlan: the requested SIMD level is not supported by this processor or build");
    }
    // Automatic selection prefers AVX2: on the reference machine (Zen 4, where
    // 512-bit operations run as two 256-bit halves) AVX-512 was not faster
    // (docs/performance/phase4-report.md). AVX-512 is used when requested.
    if (simd == SimdLevel::automatic) {
        simd = detail::cpu_supports(SimdLevel::avx2)   ? SimdLevel::avx2
               : detail::cpu_supports(SimdLevel::neon) ? SimdLevel::neon
                                                       : SimdLevel::scalar;
    }
    simd_ = simd;
    switch (simd_) {
        case SimdLevel::avx512: stage_ = detail::avx512_stage_kernel<T>(); break;
        case SimdLevel::avx2: stage_ = detail::avx2_stage_kernel<T>(); break;
        case SimdLevel::neon: stage_ = detail::neon_stage_kernel<T>(); break;
        default: stage_ = detail::scalar_stage_kernel<T>(); break;
    }
    if (size == 0 || size > max_size) {
        throw std::invalid_argument("FftPlan: size must be between 1 and 2^31, got " + std::to_string(size));
    }
    if (traversal != FftTraversal::iterative && traversal != FftTraversal::recursive) {
        throw std::invalid_argument("FftPlan: unknown traversal");
    }

    if (std::has_single_bit(size)) {
        // Per-stage tables: the stage of half-length h needs w_N^{k N/(2h)},
        // k < h; copying them contiguously (same values) removes the strided
        // reads of a single table. Total N - 2 entries.
        std::vector<Complex<T>> roots(size / 2);
        detail::generate_unit_roots(size, size / 2, [&](std::size_t k, std::complex<double> w) {
            roots[k] = {static_cast<T>(w.real()), static_cast<T>(w.imag())};
        });
        twiddles_.resize(size >= 4 ? size - 2 : 0);
        for (std::size_t h = 2; h < size; h *= 2) {
            const std::size_t stride = size / (2 * h);
            for (std::size_t k = 0; k < h; ++k) twiddles_[h - 2 + k] = roots[k * stride];
        }
        const int log2n = static_cast<int>(std::bit_width(size)) - 1;
        bit_reversed_.resize(size);
        bit_reversed_[0] = 0;
        for (std::size_t i = 1; i < size; ++i) {
            // reverse(i) = reverse(i / 2) / 2 with the low bit of i moved to the top.
            bit_reversed_[i] = static_cast<std::uint32_t>((bit_reversed_[i >> 1] >> 1) |
                                                          ((i & 1u) << (log2n - 1)));
        }
        return;
    }

    // The traversal choice applies to radix-2 only; other sizes reported
    // "recursive" without using it (Phase 9.1 audit, L9).
    traversal_ = FftTraversal::iterative;
    factors_ = smooth_factors(size);
    if (!factors_.empty()) {
        algorithm_ = FftAlgorithm::mixed_radix;
        // The mixed-radix butterflies are scalar code whatever the SIMD level;
        // simd() reported AVX2 for them (Phase 9.1 audit, L10).
        simd_ = SimdLevel::scalar;
        twiddles_.resize(size);
        detail::generate_unit_roots(size, size, [&](std::size_t k, std::complex<double> w) {
            twiddles_[k] = {static_cast<T>(w.real()), static_cast<T>(w.imag())};
        });
        // Per-stage contiguous copies (see stage_twiddles_): the stages used to
        // read twiddles_ with stride j*s, and the generic butterflies computed
        // (j q) mod r per element (audit report §4). Same values, same order of
        // operations: results are unchanged bit for bit.
        {
            std::size_t l = 1;
            for (auto it = factors_.rbegin(); it != factors_.rend(); ++it) {
                const std::size_t r = *it;
                const std::size_t s = size / (l * r);
                stage_offsets_.push_back(stage_twiddles_.size());
                for (std::size_t k = 0; k < l; ++k) {
                    for (std::size_t j = 1; j < r; ++j) stage_twiddles_.push_back(twiddles_[(j * k * s) % size]);
                }
                const std::size_t root_step = size / r;
                for (std::size_t q = 0; q < r; ++q) {
                    for (std::size_t j = 0; j < r; ++j) stage_twiddles_.push_back(twiddles_[((j * q) % r) * root_step]);
                }
                l *= r;
            }
        }
        // Digit reversal: input index n = j0 + r0 (j1 + r1 (j2 + ...)) goes to
        // position j0 N/r0 + j1 N/(r0 r1) + ...; store the inverse (gather) map.
        bit_reversed_.resize(size);
        // The in-place permutation follows cycles of this table and would not
        // terminate if it were not a permutation, so that is checked here.
        std::vector<bool> filled(size, false);
        // Mixed-radix odometer: the digits j_i of n and the weights
        // N/(r0...ri) advance incrementally, so no division per index (the
        // per-index divisions took most of the plan construction time,
        // audit report §4).
        const std::size_t nf = factors_.size();
        std::vector<std::size_t> digit(nf, 0), weight(nf);
        for (std::size_t i = 0, block = size; i < nf; ++i) {
            block /= factors_[i];
            weight[i] = block;
        }
        std::size_t position = 0;
        for (std::size_t n = 0; n < size; ++n) {
            if (position >= size || filled[position]) {
                throw std::logic_error("FftPlan: internal error, digit reversal is not a permutation");
            }
            filled[position] = true;
            bit_reversed_[position] = static_cast<std::uint32_t>(n);
            for (std::size_t i = 0; i < nf; ++i) {
                position += weight[i];
                if (++digit[i] < factors_[i]) break;
                position -= factors_[i] * weight[i];
                digit[i] = 0;
            }
        }
        std::vector<bool> visited(size, false);
        for (std::size_t i = 0; i < size; ++i) {
            if (visited[i] || bit_reversed_[i] == i) continue;
            cycle_leaders_.push_back(static_cast<std::uint32_t>(i));
            for (std::size_t j = i; !visited[j]; j = bit_reversed_[j]) visited[j] = true;
        }
        return;
    }

    algorithm_ = FftAlgorithm::bluestein;
    const std::size_t m = std::bit_ceil(2 * size - 1);
    if (m > max_size) {
        throw std::invalid_argument("FftPlan: size " + std::to_string(size) +
                                    " needs a Bluestein convolution longer than 2^31");
    }
    inner_ = std::make_shared<const FftPlan<T>>(m, FftTraversal::iterative, simd_);
    // Chirp c_n = exp(-pi i n^2 / N) = w_{2N}^{n^2 mod 2N}: the exponent is reduced
    // exactly in integers, so no large angle is ever rounded.
    const std::uint64_t two_n = 2 * static_cast<std::uint64_t>(size);
    std::vector<std::complex<double>> chirp(size);
    for (std::size_t i = 0; i < size; ++i) {
        const std::uint64_t ii = i;
        chirp[i] = detail::unit_root((ii * ii) % two_n, two_n);
    }
    chirp_.resize(size);
    for (std::size_t i = 0; i < size; ++i) {
        chirp_[i] = {static_cast<T>(chirp[i].real()), static_cast<T>(chirp[i].imag())};
    }
    // Filter b_m = conj(c_|m|) on the circle of length M, transformed in double
    // precision and scaled by 1/M (exact) so the inverse needs no scaling.
    std::vector<std::complex<double>> b(m, {0.0, 0.0});
    b[0] = std::conj(chirp[0]);
    for (std::size_t i = 1; i < size; ++i) {
        b[i] = std::conj(chirp[i]);
        b[m - i] = std::conj(chirp[i]);
    }
    const FftPlan<double> plan(m);
    plan.execute_inplace(b, Direction::forward);
    chirp_spectrum_.resize(m);
    const double inv_m = 1.0 / static_cast<double>(m);
    for (std::size_t i = 0; i < m; ++i) {
        chirp_spectrum_[i] = {static_cast<T>(b[i].real() * inv_m), static_cast<T>(b[i].imag() * inv_m)};
    }
}

bool simd_supported(SimdLevel level) noexcept {
    return detail::cpu_supports(level);
}

template <Real T>
std::size_t FftPlan<T>::workspace_size() const noexcept {
    return algorithm_ == FftAlgorithm::bluestein ? inner_->size() : 0;
}

template <Real T>
void FftPlan<T>::butterflies(T* d, Direction direction) const noexcept {
    const bool inverse = direction == Direction::inverse;
    if (size_ < 2) return;
    if (traversal_ == FftTraversal::recursive) {
        butterflies_recursive(d, size_, inverse);
        return;
    }
    const T* tw = reinterpret_cast<const T*>(twiddles_.data());
    for (std::size_t half = 1; half < size_; half *= 2) {
        stage_(d, size_, half, half == 1 ? nullptr : tw + 2 * (half - 2), inverse);
    }
}

/// Depth-first traversal (ADR-0006): both halves of a block are transformed
/// completely before the block is combined. Same operations as the
/// iterative order, so bit-identical results.
template <Real T>
void FftPlan<T>::butterflies_recursive(T* d, std::size_t block, bool inverse) const noexcept {
    if (block == 2) {
        stage_(d, 2, 1, nullptr, inverse);
        return;
    }
    const std::size_t half = block / 2;
    butterflies_recursive(d, half, inverse);
    butterflies_recursive(d + 2 * half, half, inverse);
    stage_(d, block, half, reinterpret_cast<const T*>(twiddles_.data()) + 2 * (half - 2), inverse);
}

template <Real T>
void FftPlan<T>::mixed_radix_stages(T* d, Direction direction) const noexcept {
    const T* st = reinterpret_cast<const T*>(stage_twiddles_.data());
    std::size_t l = 1;
    std::size_t s = 0;
    for (auto it = factors_.rbegin(); it != factors_.rend(); ++it, ++s) {
        const std::size_t r = *it;
        const T* stw = st + 2 * stage_offsets_[s];
        const T* rtab = stw + 2 * l * (r - 1);
        direction == Direction::inverse ? run_stage<T, true>(d, size_, r, l, stw, rtab)
                                        : run_stage<T, false>(d, size_, r, l, stw, rtab);
        l *= r;
    }
}

// Cache-blocked bit-reversal gather (Carter & Gatlin 1998). Write an index as
// i = a|b|c with a the top q bits, c the low q bits and b the middle bits;
// then rev(i) = rev(c)|rev(b)|rev(a). For each middle value b, a 2^q x 2^q tile
// is read row by row (c contiguous) into a small buffer indexed
// [rev(c)][rev(a)] and written out row by row (rev(a) contiguous), so neither
// the reads nor the writes stride through memory. A pure permutation: the
// result is identical to the plain gather.
template <Real T>
void FftPlan<T>::blocked_bit_reversal(const Complex<T>* in, Complex<T>* out, std::size_t first_tile,
                                      std::size_t end_tile) const noexcept {
    constexpr std::size_t q = blocked_gather_bits;
    constexpr std::size_t b = std::size_t{1} << q;
    const std::size_t log2n = static_cast<std::size_t>(std::bit_width(size_)) - 1;
    const std::size_t top = log2n - q;
    Complex<T> tile[b][b];
    for (std::size_t m = first_tile; m < end_tile; ++m) {
        const std::size_t rev_mid = bit_reversed_[m << q];
        for (std::size_t a = 0; a < b; ++a) {
            const Complex<T>* row = in + ((a << top) | (m << q));
            const std::size_t ra = bit_reversed_[a << top];
            for (std::size_t c = 0; c < b; ++c) tile[bit_reversed_[c] >> top][ra] = row[c];
        }
        for (std::size_t rc = 0; rc < b; ++rc) {
            Complex<T>* dst = out + ((rc << top) | rev_mid);
            for (std::size_t ra = 0; ra < b; ++ra) dst[ra] = tile[rc][ra];
        }
    }
}

template <Real T>
void FftPlan<T>::permute_in_place(T* d) const noexcept {
    if (algorithm_ == FftAlgorithm::radix2) {
        // Bit reversal is an involution: swap pairs.
        for (std::size_t i = 0; i < size_; ++i) {
            const std::size_t j = bit_reversed_[i];
            if (i < j) {
                std::swap(d[2 * i], d[2 * j]);
                std::swap(d[2 * i + 1], d[2 * j + 1]);
            }
        }
        return;
    }
    // General permutation: follow each cycle, out[p] = in[perm[p]].
    for (const std::uint32_t leader : cycle_leaders_) {
        const T keep_re = d[2 * leader];
        const T keep_im = d[2 * leader + 1];
        std::size_t p = leader;
        for (;;) {
            const std::size_t q = bit_reversed_[p];
            if (q == leader) {
                d[2 * p] = keep_re;
                d[2 * p + 1] = keep_im;
                break;
            }
            d[2 * p] = d[2 * q];
            d[2 * p + 1] = d[2 * q + 1];
            p = q;
        }
    }
}

template <Real T>
void FftPlan<T>::bluestein(T* d, Direction direction, T* ws) const {
    const std::size_t n = size_;
    const std::size_t m = inner_->size();
    const bool inverse = direction == Direction::inverse;
    const T* c = reinterpret_cast<const T*>(chirp_.data());
    const T* b = reinterpret_cast<const T*>(chirp_spectrum_.data());
    // The inverse transform is conj(forward(conj(x))).
    for (std::size_t i = 0; i < n; ++i) {
        const T xr = d[2 * i];
        const T xi = inverse ? -d[2 * i + 1] : d[2 * i + 1];
        ws[2 * i] = xr * c[2 * i] - xi * c[2 * i + 1];
        ws[2 * i + 1] = xr * c[2 * i + 1] + xi * c[2 * i];
    }
    std::fill(ws + 2 * n, ws + 2 * m, T{0});
    inner_->transform_interleaved(ws, Direction::forward, nullptr);
    for (std::size_t k = 0; k < m; ++k) {
        const T ar = ws[2 * k], ai = ws[2 * k + 1];
        ws[2 * k] = ar * b[2 * k] - ai * b[2 * k + 1];
        ws[2 * k + 1] = ar * b[2 * k + 1] + ai * b[2 * k];
    }
    inner_->transform_interleaved(ws, Direction::inverse, nullptr);
    for (std::size_t k = 0; k < n; ++k) {
        const T yr = ws[2 * k] * c[2 * k] - ws[2 * k + 1] * c[2 * k + 1];
        const T yi = ws[2 * k] * c[2 * k + 1] + ws[2 * k + 1] * c[2 * k];
        d[2 * k] = yr;
        d[2 * k + 1] = inverse ? -yi : yi;
    }
}

template <Real T>
void FftPlan<T>::transform_interleaved(T* d, Direction direction, T* workspace) const {
    switch (algorithm_) {
        case FftAlgorithm::radix2:
            permute_in_place(d);
            butterflies(d, direction);
            break;
        case FftAlgorithm::mixed_radix:
            permute_in_place(d);
            mixed_radix_stages(d, direction);
            break;
        case FftAlgorithm::bluestein:
            bluestein(d, direction, workspace);
            break;
    }
}

template <Real T>
void FftPlan<T>::execute_inplace(std::span<Complex<T>> data, Direction direction, Normalization norm) const {
    if (workspace_size() == 0) {
        execute_inplace(data, direction, norm, {});
        return;
    }
    AlignedVector<Complex<T>> ws(workspace_size());
    execute_inplace(data, direction, norm, ws);
}

template <Real T>
void FftPlan<T>::execute_inplace(std::span<Complex<T>> data, Direction direction, Normalization norm,
                                 std::span<Complex<T>> workspace) const {
    if (data.size() != size_) {
        detail::throw_size_mismatch("FftPlan::execute_inplace", size_, data.size());
    }
    if (workspace.size() < workspace_size()) {
        detail::throw_size_mismatch("FftPlan::execute_inplace (workspace)", workspace_size(), workspace.size());
    }
    if (!workspace.empty() && detail::ranges_overlap<Complex<T>>(data, workspace)) {
        throw std::invalid_argument("FftPlan::execute_inplace: workspace overlaps the data");
    }
    transform_interleaved(reinterpret_cast<T*>(data.data()), direction, reinterpret_cast<T*>(workspace.data()));
    scale_in_place(data, detail::scale_factor<T>(direction, norm, size_));
}

template <Real T>
void FftPlan<T>::execute(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                         Normalization norm) const {
    if (workspace_size() == 0) {
        execute(in, out, direction, norm, {});
        return;
    }
    AlignedVector<Complex<T>> ws(workspace_size());
    execute(in, out, direction, norm, ws);
}

template <Real T>
void FftPlan<T>::execute(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                         Normalization norm, std::span<Complex<T>> workspace) const {
    if (in.size() != size_) {
        detail::throw_size_mismatch("FftPlan::execute (input)", size_, in.size());
    }
    if (out.size() != size_) {
        detail::throw_size_mismatch("FftPlan::execute (output)", size_, out.size());
    }
    if (in.data() == out.data()) {
        execute_inplace(out, direction, norm, workspace);
        return;
    }
    if (detail::ranges_overlap<Complex<T>>(in, out)) {
        throw std::invalid_argument("FftPlan::execute: input and output partially overlap");
    }
    if (workspace.size() < workspace_size()) {
        detail::throw_size_mismatch("FftPlan::execute (workspace)", workspace_size(), workspace.size());
    }
    if (!workspace.empty() && (detail::ranges_overlap<Complex<T>>(in, workspace) ||
                               detail::ranges_overlap<Complex<T>>(out, workspace))) {
        throw std::invalid_argument("FftPlan::execute: workspace overlaps the input or output");
    }
    T* d = reinterpret_cast<T*>(out.data());
    if (algorithm_ == FftAlgorithm::radix2 && size_ >= blocked_gather_min) {
        const std::size_t tiles = size_ >> (2 * blocked_gather_bits);
        blocked_bit_reversal(in.data(), out.data(), 0, tiles);
        butterflies(d, direction);
    } else if (algorithm_ == FftAlgorithm::bluestein) {
        std::copy(in.begin(), in.end(), out.begin());
        bluestein(d, direction, reinterpret_cast<T*>(workspace.data()));
    } else {
        // Gathering through the permutation writes `out` sequentially.
        for (std::size_t i = 0; i < size_; ++i) {
            out[i] = in[bit_reversed_[i]];
        }
        algorithm_ == FftAlgorithm::radix2 ? butterflies(d, direction) : mixed_radix_stages(d, direction);
    }
    scale_in_place(out, detail::scale_factor<T>(direction, norm, size_));
}

template <Real T>
void FftPlan<T>::execute(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                         Normalization norm, ThreadPool& pool) const {
    if (algorithm_ != FftAlgorithm::radix2 || size_ < parallel_min || pool.size() == 1 || in.data() == out.data() ||
        in.size() != size_ || out.size() != size_) {
        execute(in, out, direction, norm);  // validates and handles the serial cases
        return;
    }
    if (detail::ranges_overlap<Complex<T>>(in, out)) {
        throw std::invalid_argument("FftPlan::execute: input and output partially overlap");
    }
    const bool inverse = direction == Direction::inverse;
    const std::size_t threads = pool.size();
    T* d = reinterpret_cast<T*>(out.data());
    const T* tw = reinterpret_cast<const T*>(twiddles_.data());
    auto table = [&](std::size_t half) { return half == 1 ? nullptr : tw + 2 * (half - 2); };

    // 1. Permutation: tiles split into contiguous ranges.
    const std::size_t tiles = size_ >> (2 * blocked_gather_bits);
    const std::size_t parts = std::min(tiles, 4 * threads);
    pool.parallel_for(parts, [&](std::size_t p) {
        blocked_bit_reversal(in.data(), out.data(), tiles * p / parts, tiles * (p + 1) / parts);
    });
    // 2. Stages with groups smaller than a block run block by block: blocks
    //    are independent sub-transforms (same operations as the serial order).
    const std::size_t blocks = detail::parallel_fft_blocks(size_, threads);
    const std::size_t block = size_ / blocks;
    pool.parallel_for(blocks, [&](std::size_t b) {
        T* base = d + 2 * b * block;
        for (std::size_t half = 1; half < block; half *= 2) stage_(base, block, half, table(half), inverse);
    });
    // 3. Remaining stages: each split into k-ranges across groups.
    const auto range = detail::range_kernel<T>(simd_);
    for (std::size_t half = block; half < size_; half *= 2) {
        const std::size_t groups = size_ / (2 * half);
        const detail::RangeSplit split = detail::parallel_fft_range_split(half, groups, threads);
        const std::size_t piece = split.piece;
        const std::size_t per_group = split.per_group;
        pool.parallel_for(groups * per_group, [&](std::size_t p) {
            const std::size_t g = p / per_group;
            const std::size_t k0 = (p % per_group) * piece;
            const std::size_t k1 = std::min(half, k0 + piece);
            T* a = d + 2 * (g * 2 * half + k0);
            range(a, a + 2 * half, table(half) + 2 * k0, k1 - k0, inverse);
        });
    }
    scale_in_place(out, detail::scale_factor<T>(direction, norm, size_));
}

template <Real T>
void FftPlan<T>::execute_batch(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                               Normalization norm, ThreadPool& pool) const {
    if (in.size() % size_ != 0 || out.size() != in.size()) {
        throw std::invalid_argument("FftPlan::execute_batch: input must hold whole rows and match the output size");
    }
    // Rows are checked one by one below; an offset of whole rows would pass
    // those checks and read rows already overwritten (audit finding).
    if (in.data() != out.data() && detail::ranges_overlap<Complex<T>>(in, out)) {
        throw std::invalid_argument("FftPlan::execute_batch: input and output partially overlap");
    }
    const std::size_t rows = in.size() / size_;
    // Rows of 2^18 points and more: one transform at a time, each split
    // between the threads. Concurrent rows of that size evict each other from
    // the L3 cache and ran slower than one thread (Phase 4 report §5.6).
    if (algorithm_ == FftAlgorithm::radix2 && size_ >= batch_row_parallel_min) {
        for (std::size_t r = 0; r < rows; ++r) {
            execute(in.subspan(r * size_, size_), out.subspan(r * size_, size_), direction, norm, pool);
        }
        return;
    }
    const std::size_t parts = std::min(rows, 4 * pool.size());
    pool.parallel_for(parts, [&](std::size_t p) {
        AlignedVector<Complex<T>> ws(workspace_size());
        for (std::size_t r = rows * p / parts; r < rows * (p + 1) / parts; ++r) {
            execute(in.subspan(r * size_, size_), out.subspan(r * size_, size_), direction, norm, ws);
        }
    });
}

template <Real T>
AlignedVector<Complex<T>> fft(std::span<const Complex<T>> in, Normalization norm) {
    AlignedVector<Complex<T>> out(in.size());
    FftPlan<T>(in.size()).execute(in, out, Direction::forward, norm);
    return out;
}

template <Real T>
AlignedVector<Complex<T>> ifft(std::span<const Complex<T>> in, Normalization norm) {
    AlignedVector<Complex<T>> out(in.size());
    FftPlan<T>(in.size()).execute(in, out, Direction::inverse, norm);
    return out;
}

template class FftPlan<float>;
template class FftPlan<double>;
template AlignedVector<Complex<float>> fft<float>(std::span<const Complex<float>>, Normalization);
template AlignedVector<Complex<double>> fft<double>(std::span<const Complex<double>>, Normalization);
template AlignedVector<Complex<float>> ifft<float>(std::span<const Complex<float>>, Normalization);
template AlignedVector<Complex<double>> ifft<double>(std::span<const Complex<double>>, Normalization);

}  // namespace mddsp
