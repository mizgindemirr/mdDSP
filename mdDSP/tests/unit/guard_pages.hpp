// Guard-page buffers for boundary tests (Phase 9.8). A GuardedBuffer places n
// elements directly against an inaccessible page, after them (Placement::end)
// or before them (Placement::begin), so any access one element beyond the
// valid range faults immediately, independent of sanitizers and of how the
// heap allocator rounds sizes. Unlike ASan it also catches accesses by SIMD
// instructions the sanitizer does not instrument.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>
#include <stdexcept>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace mddsp::test {

enum class Placement { begin, end };

inline std::size_t page_size() {
#if defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwPageSize;
#else
    return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
#endif
}

template <typename T>
class GuardedBuffer {
public:
    /// n elements of T; with Placement::end the last element ends exactly at a
    /// no-access page, with Placement::begin the first starts exactly after one.
    /// `misalign_bytes` (< alignof(T) is not allowed) shifts begin-placed data
    /// forward to test unaligned addresses.
    GuardedBuffer(std::size_t n, Placement where, std::size_t misalign_elements = 0) : n_(n) {
        const std::size_t page = page_size();
        const std::size_t bytes = (n + misalign_elements) * sizeof(T);
        const std::size_t data_pages = bytes / page + 1;
        total_ = (data_pages + 2) * page;
#if defined(_WIN32)
        base_ = static_cast<unsigned char*>(VirtualAlloc(nullptr, total_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (base_ == nullptr) throw std::bad_alloc();
        DWORD old = 0;
        if (!VirtualProtect(base_, page, PAGE_NOACCESS, &old) ||
            !VirtualProtect(base_ + total_ - page, page, PAGE_NOACCESS, &old)) {
            VirtualFree(base_, 0, MEM_RELEASE);
            throw std::runtime_error("VirtualProtect failed");
        }
#else
        void* p = mmap(nullptr, total_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        base_ = static_cast<unsigned char*>(p);
        if (mprotect(base_, page, PROT_NONE) != 0 || mprotect(base_ + total_ - page, page, PROT_NONE) != 0) {
            munmap(base_, total_);
            throw std::runtime_error("mprotect failed");
        }
#endif
        unsigned char* first_valid = base_ + page;
        unsigned char* end_valid = base_ + total_ - page;
        data_ = where == Placement::end ? reinterpret_cast<T*>(end_valid - n * sizeof(T))
                                        : reinterpret_cast<T*>(first_valid + misalign_elements * sizeof(T));
        std::memset(first_valid, 0, static_cast<std::size_t>(end_valid - first_valid));
    }
    ~GuardedBuffer() {
#if defined(_WIN32)
        VirtualFree(base_, 0, MEM_RELEASE);
#else
        munmap(base_, total_);
#endif
    }
    GuardedBuffer(const GuardedBuffer&) = delete;
    GuardedBuffer& operator=(const GuardedBuffer&) = delete;

    T* data() noexcept { return data_; }
    std::span<T> span() noexcept { return {data_, n_}; }
    std::size_t size() const noexcept { return n_; }
    template <typename Range>
    void assign(const Range& r) {
        std::size_t i = 0;
        for (const auto& v : r) data_[i++] = v;
    }

private:
    std::size_t n_;
    std::size_t total_ = 0;
    unsigned char* base_ = nullptr;
    T* data_ = nullptr;
};

}  // namespace mddsp::test
