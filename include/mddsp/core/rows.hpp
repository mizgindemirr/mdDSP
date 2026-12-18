#pragma once

/// Batches of signals as rows (ADR-0018).
///
/// A RowView describes `rows` signals of `length` samples each. Samples within
/// a row are contiguous; consecutive rows start `stride` elements apart
/// (stride >= length for writable views; read-only rows may overlap, e.g.
/// sliding windows), so a [batch, channels, samples] array, a strided slice
/// of one, or a single signal are all row views without copying. A RowView
/// does not own its memory: the caller keeps the buffer alive while the view
/// is used. `T` may be const for read-only views.
///
/// for_each_row runs a function for every row, serially or on a ThreadPool.
/// The batch functions of the library are this loop around the 1-D kernels,
/// so the per-row result is exactly the 1-D result.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "mddsp/core/thread_pool.hpp"

namespace mddsp {

template <typename T>
class RowView {
public:
    using element_type = T;

    RowView() = default;
    /// `r` rows of `n` samples, row i starting at d + i*s. Throws
    /// std::invalid_argument if
    ///  - d is null while the view covers samples (r > 0 and n > 0);
    ///  - the view is writable (T not const), r > 1 and s < n: writable rows
    ///    must not overlap. Read-only rows may overlap (sliding windows);
    ///  - the last address d + (r-1)*s + n is not representable
    ///    (more than PTRDIFF_MAX bytes from d).
    /// With n == 0 the stride is irrelevant and stored as 0, so no pointer
    /// arithmetic is ever done on a null pointer.
    RowView(T* d, std::size_t r, std::size_t n, std::size_t s)
        : data_(d), rows_(r), length_(n), stride_(n == 0 ? 0 : s) {
        if (r > 0 && n > 0 && d == nullptr) throw std::invalid_argument("RowView: null data");
        if constexpr (!std::is_const_v<T>) {
            if (r > 1 && s < n) {
                throw std::invalid_argument("RowView: writable rows overlap (stride smaller than the row length)");
            }
        }
        if (r > 0 && n > 0) {
            constexpr std::size_t max_elements = static_cast<std::size_t>(PTRDIFF_MAX) / sizeof(T);
            if (n > max_elements || (r > 1 && stride_ > 0 && (r - 1) > (max_elements - n) / stride_)) {
                throw std::invalid_argument("RowView: extent overflows the address space");
            }
        }
    }
    /// One contiguous signal.
    explicit RowView(std::span<T> signal) : RowView(signal.data(), 1, signal.size(), signal.size()) {}
    /// Contiguous rows (stride = length).
    static RowView contiguous(T* d, std::size_t r, std::size_t n) { return RowView(d, r, n, n); }

    [[nodiscard]] T* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t length() const noexcept { return length_; }
    /// Elements between the first samples of consecutive rows (0 if length() == 0).
    [[nodiscard]] std::size_t stride() const noexcept { return stride_; }

    /// Row i < rows(). (Not checked: callers loop over [0, rows()).)
    [[nodiscard]] std::span<T> row(std::size_t i) const noexcept { return {data_ + i * stride_, length_}; }
    /// Address range [first, last) touched by the view; empty for an empty view.
    [[nodiscard]] const T* begin_address() const noexcept { return data_; }
    [[nodiscard]] const T* end_address() const noexcept {
        return rows_ == 0 || length_ == 0 ? data_ : data_ + (rows_ - 1) * stride_ + length_;
    }
    /// Read-only view of the same rows (no re-validation needed: the
    /// read-only invariants are weaker).
    operator RowView<const T>() const noexcept
        requires(!std::is_const_v<T>)
    {
        return RowView<const T>(typename RowView<const T>::unchecked{}, data_, rows_, length_, stride_);
    }

private:
    template <typename>
    friend class RowView;
    struct unchecked {};
    RowView(unchecked, T* d, std::size_t r, std::size_t n, std::size_t s) noexcept
        : data_(d), rows_(r), length_(n), stride_(s) {}

    T* data_ = nullptr;
    std::size_t rows_ = 0;
    std::size_t length_ = 0;
    std::size_t stride_ = 0;
};

/// True if the address ranges of two views intersect (conservative: rows of
/// interleaved strided views may still be disjoint).
template <typename A, typename B>
bool ranges_intersect(const RowView<A>& a, const RowView<B>& b) noexcept {
    const auto* a0 = reinterpret_cast<const unsigned char*>(a.begin_address());
    const auto* a1 = reinterpret_cast<const unsigned char*>(a.end_address());
    const auto* b0 = reinterpret_cast<const unsigned char*>(b.begin_address());
    const auto* b1 = reinterpret_cast<const unsigned char*>(b.end_address());
    const std::less<const unsigned char*> before;
    return a0 != a1 && b0 != b1 && before(a0, b1) && before(b0, a1);
}

/// Throws unless `in` and `out` are exactly the same rows (in-place: same
/// element type, address, row count, length and stride) or their address
/// ranges do not intersect at all. Anything in between (shifted rows, a
/// different stride or length over the same memory, a different element type
/// over the same bytes) would make the result depend on the order in which a
/// kernel reads and writes, so it is rejected.
template <typename A, typename B>
void require_same_or_disjoint(const RowView<A>& in, const RowView<B>& out, const char* where) {
    const bool same = std::is_same_v<std::remove_const_t<A>, std::remove_const_t<B>> &&
                      static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()) &&
                      in.rows() == out.rows() && in.length() == out.length() && in.stride() == out.stride();
    if (!same && ranges_intersect(in, out)) {
        throw std::invalid_argument(std::string(where) + ": input and output overlap (only exact in-place use is allowed)");
    }
}

/// Calls f(i) for i in [0, rows): serially when `pool` is null, otherwise
/// split between the pool's threads. f must only touch row i's data.
template <typename F>
void for_each_row(std::size_t rows, ThreadPool* pool, F&& f) {
    if (pool == nullptr || rows < 2 || pool->size() == 1) {
        for (std::size_t i = 0; i < rows; ++i) f(i);
        return;
    }
    pool->parallel_for(rows, [&](std::size_t i) { f(i); });
}

}  // namespace mddsp
