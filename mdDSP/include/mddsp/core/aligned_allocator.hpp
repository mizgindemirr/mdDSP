#pragma once

#include <cstddef>
#include <limits>
#include <new>
#include <vector>

namespace mddsp {

/// 64 bytes covers a cache line on current x86-64 and Arm cores and the width
/// of an AVX-512 register.
inline constexpr std::size_t default_alignment = 64;

/// Standard allocator returning memory aligned to `Alignment` bytes.
template <typename T, std::size_t Alignment = default_alignment>
class AlignedAllocator {
    static_assert(Alignment >= alignof(T), "alignment weaker than the type requires");
    static_assert((Alignment & (Alignment - 1)) == 0, "alignment must be a power of two");

public:
    using value_type = T;

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    AlignedAllocator() noexcept = default;

    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        return static_cast<T*>(::operator new(count * sizeof(T), std::align_val_t{Alignment}));
    }

    void deallocate(T* ptr, std::size_t) noexcept {
        ::operator delete(ptr, std::align_val_t{Alignment});
    }

    template <typename U>
    friend bool operator==(const AlignedAllocator&, const AlignedAllocator<U, Alignment>&) noexcept {
        return true;
    }
};

template <typename T>
using AlignedVector = std::vector<T, AlignedAllocator<T>>;

}  // namespace mddsp
