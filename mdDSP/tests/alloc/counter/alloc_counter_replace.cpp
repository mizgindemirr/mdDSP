// Backend "replaced_operators" (see alloc_counter.hpp).
//
// Every replaceable allocation function of [new.delete] (C++20) is replaced:
// throwing and nothrow, scalar and array, with and without std::align_val_t,
// and every deallocation function, sized, unsized and nothrow. All use one
// allocator pair: malloc/free for the default alignment and the platform's
// aligned allocator for std::align_val_t. Replacing only some of them is wrong
// in two ways (CI-003): an allocation through a form that is not replaced is
// not counted, and its block, from the runtime's own operator new, reaches a
// replaced operator delete that frees it with free().

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>
#if defined(_WIN32)
#include <malloc.h>
#endif

#include "alloc_counter.hpp"

#include "alloc_counter_common.inc"

namespace {
std::atomic<std::size_t> g_count{0};
std::atomic<std::size_t> g_bytes{0};
std::atomic<std::size_t> g_fail_in{0};  // 0: no failure pending; k: the k-th attempt from now fails
std::atomic<std::size_t> g_refuse_above{0};  // 0: no limit
std::atomic<std::size_t> g_largest{0};

void note_request(std::size_t n) noexcept {
    std::size_t seen = g_largest.load(std::memory_order_relaxed);
    while (n > seen && !g_largest.compare_exchange_weak(seen, n, std::memory_order_relaxed)) {
    }
}

bool injected_failure() noexcept {
    std::size_t k = g_fail_in.load(std::memory_order_relaxed);
    while (k != 0) {
        if (g_fail_in.compare_exchange_weak(k, k - 1, std::memory_order_relaxed)) return k == 1;
    }
    return false;
}

void* raw_allocate(std::size_t n, std::size_t alignment) noexcept {
    if (injected_failure()) return nullptr;
    if (n == 0) n = 1;  // a zero-size request still returns a unique pointer
    if (alignment == 0) return std::malloc(n);
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
#if defined(_WIN32)
    return _aligned_malloc(n, alignment);
#else
    return std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment);
#endif
}

void raw_free(void* p, bool aligned) noexcept {
#if defined(_WIN32)
    if (aligned) {
        _aligned_free(p);
        return;
    }
#else
    static_cast<void>(aligned);  // aligned_alloc memory is released by free()
#endif
    std::free(p);
}

// [new.delete.single]/3: on failure call the new_handler and retry; without a
// handler report failure (the throwing forms throw std::bad_alloc). Each
// request counts once, however often it is retried.
void* allocate(std::size_t n, std::size_t alignment) {
    g_count.fetch_add(1, std::memory_order_relaxed);
    g_bytes.fetch_add(n, std::memory_order_relaxed);
    note_request(n);
    const std::size_t limit = g_refuse_above.load(std::memory_order_relaxed);
    if (limit != 0 && n > limit) return nullptr;  // refused: no new_handler, no malloc
    for (;;) {
        if (void* p = raw_allocate(n, alignment)) return p;
        const std::new_handler handler = std::get_new_handler();
        if (handler == nullptr) return nullptr;
        handler();  // may throw std::bad_alloc
    }
}

void* allocate_or_throw(std::size_t n, std::size_t alignment) {
    if (void* p = allocate(n, alignment)) return p;
    throw std::bad_alloc();
}

void* allocate_nothrow(std::size_t n, std::size_t alignment) noexcept {
    try {
        return allocate(n, alignment);
    } catch (...) {  // a new_handler that throws
        return nullptr;
    }
}

std::size_t align(std::align_val_t a) { return static_cast<std::size_t>(a); }
}  // namespace

namespace mddsp::alloc_counter {
Backend backend() noexcept { return Backend::replaced_operators; }
const char* backend_name() noexcept { return "replaced global operator new/delete"; }
std::size_t count() noexcept { return g_count.load(std::memory_order_relaxed); }
std::size_t bytes() noexcept { return g_bytes.load(std::memory_order_relaxed); }
bool supports_failure_injection() noexcept { return true; }
void fail_nth(std::size_t n) noexcept { g_fail_in.store(n, std::memory_order_relaxed); }
bool failure_pending() noexcept { return g_fail_in.load(std::memory_order_relaxed) != 0; }
void refuse_larger_than(std::size_t bytes) noexcept { g_refuse_above.store(bytes, std::memory_order_relaxed); }
std::size_t largest_request() noexcept { return g_largest.load(std::memory_order_relaxed); }
void reset_largest_request() noexcept { g_largest.store(0, std::memory_order_relaxed); }
}  // namespace mddsp::alloc_counter

// Allocation: throwing and nothrow, scalar and array, default and extended alignment.
void* operator new(std::size_t n) { return allocate_or_throw(n, 0); }
void* operator new[](std::size_t n) { return allocate_or_throw(n, 0); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_or_throw(n, align(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_or_throw(n, align(a)); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return allocate_nothrow(n, 0); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return allocate_nothrow(n, 0); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return allocate_nothrow(n, align(a));
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return allocate_nothrow(n, align(a));
}

// Deallocation: unsized, sized and nothrow forms, default and extended alignment.
void operator delete(void* p) noexcept { raw_free(p, false); }
void operator delete[](void* p) noexcept { raw_free(p, false); }
void operator delete(void* p, std::size_t) noexcept { raw_free(p, false); }
void operator delete[](void* p, std::size_t) noexcept { raw_free(p, false); }
void operator delete(void* p, const std::nothrow_t&) noexcept { raw_free(p, false); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { raw_free(p, false); }
void operator delete(void* p, std::align_val_t) noexcept { raw_free(p, true); }
void operator delete[](void* p, std::align_val_t) noexcept { raw_free(p, true); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { raw_free(p, true); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { raw_free(p, true); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { raw_free(p, true); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { raw_free(p, true); }
