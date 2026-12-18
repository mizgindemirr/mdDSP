#pragma once

#include <cstddef>
#include <span>
#include <type_traits>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/core/types.hpp"
#include "mddsp/transforms/fft.hpp"

namespace mddsp {

// Stateful filters for block (streaming) processing.
//
// All three classes share one contract:
//   - construction allocates the coefficient and state storage and may throw;
//   - process() is allocation-free, accepts in == out (in-place), and carries
//     the filter state across calls, so filtering a signal in blocks of any
//     sizes gives bit-identical output to filtering it in one call;
//   - reset() returns to the zero initial state.
// A filter object holds mutable state: share coefficients, not objects,
// between threads.

/// Finite impulse response filter, direct form: y[n] = sum_k h[k] x[n-k].
/// The products are summed in one canonical order (eight interleaved partial
/// sums and a fixed reduction tree, ADR-0012) by both the scalar and the AVX2
/// kernel, so the output is the same on every processor.
template <Real T>
class FirFilter {
public:
    explicit FirFilter(std::span<const T> taps, SimdLevel simd = SimdLevel::automatic);

    void process(std::span<const T> in, std::span<T> out);
    void reset() noexcept;
    [[nodiscard]] std::span<const T> taps() const noexcept { return taps_; }

private:
    static constexpr std::size_t chunk = 256;
    AlignedVector<T> taps_;
    AlignedVector<T> reversed_;  // taps_ in reverse order, aligned with the window
    /// [K-1 previous inputs | up to `chunk` new inputs], oldest first: the
    /// window of every output in a chunk is contiguous.
    AlignedVector<T> buffer_;
    void (*block_)(const T*, std::size_t, const T*, T*, std::size_t) = nullptr;
};

/// Cascade of second-order sections, each in transposed direct form II:
///   y = b0 x + s1;  s1 = b1 x - a1 y + s2;  s2 = b2 x - a2 y.
/// Coefficients use the row layout of scipy.signal: 6 values per section,
/// [b0, b1, b2, a0, a1, a2]; every row is divided by its a0.
///
/// Coefficients and state are kept in double for every T, and SosFilter<float>
/// filters in double arithmetic: each block is widened in chunks of 512
/// samples on the stack (no allocation) and only the output is rounded to
/// float. Rounding narrow-band coefficients and the state to float moved the
/// poles by about u32 / (2 sin theta): butter(4, 1e-4) settled at a DC gain of
/// 0.50 instead of 1 (Phase 9.2 for the Python API, Phase 9.6 here, B2). The
/// output for float equals mddsp.filter.sosfilt on float32 input, bit for
/// bit; SosFilter<double> is unchanged.
template <Real T>
class SosFilter {
public:
    explicit SosFilter(std::span<const T> sos);
    /// Double-precision coefficients for a float filter (not rounded to float).
    explicit SosFilter(std::span<const double> sos)
        requires(!std::is_same_v<T, double>);

    void process(std::span<const T> in, std::span<T> out);
    void reset() noexcept;
    [[nodiscard]] std::size_t sections() const noexcept { return coefficients_.size() / 5; }

private:
    void init(std::span<const double> sos);
    /// Per section: b0, b1, b2, a1, a2 (normalised by a0).
    AlignedVector<double> coefficients_;
    /// Per section: s1, s2.
    AlignedVector<double> state_;
};

/// General rational filter b(z)/a(z) in transposed direct form II, as
/// scipy.signal.lfilter. Coefficients are normalised by a[0]. For orders above
/// about 8, prefer SosFilter: the direct form is numerically sensitive to
/// coefficient rounding (docs/mathematics/digital-filters.md §5).
template <Real T>
class IirFilter {
public:
    IirFilter(std::span<const T> b, std::span<const T> a);

    void process(std::span<const T> in, std::span<T> out);
    void reset() noexcept;

private:
    AlignedVector<T> b_;
    AlignedVector<T> a_;
    AlignedVector<T> state_;
};

}  // namespace mddsp
