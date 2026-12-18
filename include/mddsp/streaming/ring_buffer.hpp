#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace mddsp {

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // the padding added by alignas(64) is the point
#endif

/// Lock-free ring buffer for one producer thread and one consumer thread
/// (e.g. an audio callback and a worker), carrying trivially copyable items.
///
/// write() and read() never block, never allocate and transfer as many items
/// as fit: a short write is the backpressure signal (the producer decides
/// whether to drop, retry or slow down), a short read means the buffer ran
/// dry. Positions are monotonic 64-bit counters; the producer publishes data
/// with a release store of its counter and the consumer acquires it (and
/// vice versa for freed space), so every item is read exactly once, in order.
/// Calling write() from more than one thread, or read() from more than one
/// thread, is not supported.
template <typename T>
class SpscRingBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "items are copied with plain assignment");

public:
    explicit SpscRingBuffer(std::size_t capacity) : storage_(capacity) {
        if (capacity == 0) throw std::invalid_argument("SpscRingBuffer: capacity must be positive");
    }

    [[nodiscard]] std::size_t capacity() const noexcept { return storage_.size(); }

    /// Items that can be read now (exact for the consumer, a lower bound for the producer).
    [[nodiscard]] std::size_t readable() const noexcept {
        return static_cast<std::size_t>(written_.load(std::memory_order_acquire) - read_.load(std::memory_order_acquire));
    }

    /// Free slots now (exact for the producer, a lower bound for the consumer).
    [[nodiscard]] std::size_t writable() const noexcept { return capacity() - readable(); }

    /// Producer: copies min(items.size(), free space) items; returns that count.
    std::size_t write(std::span<const T> items) noexcept {
        const std::uint64_t w = written_.load(std::memory_order_relaxed);
        const std::uint64_t r = read_.load(std::memory_order_acquire);
        const std::size_t n = std::min(items.size(), capacity() - static_cast<std::size_t>(w - r));
        copy_in(static_cast<std::size_t>(w % capacity()), items.first(n));
        written_.store(w + n, std::memory_order_release);
        return n;
    }

    /// Consumer: copies min(items.size(), available) items; returns that count.
    std::size_t read(std::span<T> items) noexcept {
        const std::uint64_t r = read_.load(std::memory_order_relaxed);
        const std::uint64_t w = written_.load(std::memory_order_acquire);
        const std::size_t n = std::min(items.size(), static_cast<std::size_t>(w - r));
        copy_out(static_cast<std::size_t>(r % capacity()), items.first(n));
        read_.store(r + n, std::memory_order_release);
        return n;
    }

private:
    void copy_in(std::size_t pos, std::span<const T> items) noexcept {
        const std::size_t first = std::min(items.size(), capacity() - pos);
        std::copy_n(items.begin(), first, storage_.begin() + static_cast<std::ptrdiff_t>(pos));
        std::copy(items.begin() + static_cast<std::ptrdiff_t>(first), items.end(), storage_.begin());
    }
    void copy_out(std::size_t pos, std::span<T> items) const noexcept {
        const std::size_t first = std::min(items.size(), capacity() - pos);
        std::copy_n(storage_.begin() + static_cast<std::ptrdiff_t>(pos), first, items.begin());
        std::copy_n(storage_.begin(), items.size() - first, items.begin() + static_cast<std::ptrdiff_t>(first));
    }

    std::vector<T> storage_;
    // On separate cache lines: each counter is written by one thread only.
    alignas(64) std::atomic<std::uint64_t> written_{0};
    alignas(64) std::atomic<std::uint64_t> read_{0};
};

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

}  // namespace mddsp
