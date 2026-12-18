// Backend "sanitizer_hooks" (see alloc_counter.hpp), for ThreadSanitizer
// builds, whose runtime defines the global operator new/delete. The malloc
// hook is called by the sanitizer allocator for every user allocation:
// operator new (all forms), malloc, calloc, realloc, aligned_alloc.

#include <sanitizer/allocator_interface.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>

#include "alloc_counter.hpp"

#include "alloc_counter_common.inc"

namespace {
std::atomic<std::size_t> g_count{0};
std::atomic<std::size_t> g_bytes{0};
std::atomic<std::size_t> g_largest{0};

// Called inside the sanitizer allocator: must not allocate. Called only for
// allocations that succeeded.
void on_malloc(const volatile void*, std::size_t size) {
    g_count.fetch_add(1, std::memory_order_relaxed);
    g_bytes.fetch_add(size, std::memory_order_relaxed);
    std::size_t seen = g_largest.load(std::memory_order_relaxed);
    while (size > seen && !g_largest.compare_exchange_weak(seen, size, std::memory_order_relaxed)) {
    }
}
void on_free(const volatile void*) {}

// Installed before main(); fails loudly if the runtime refuses the hooks, so a
// missing counter can never look like "zero allocations".
[[maybe_unused]] const bool g_installed = [] {
    if (__sanitizer_install_malloc_and_free_hooks(on_malloc, on_free) == 0) std::abort();
    return true;
}();
}  // namespace

namespace mddsp::alloc_counter {
Backend backend() noexcept { return Backend::sanitizer_hooks; }
const char* backend_name() noexcept { return "sanitizer malloc/free hooks"; }
std::size_t count() noexcept { return g_count.load(std::memory_order_relaxed); }
std::size_t bytes() noexcept { return g_bytes.load(std::memory_order_relaxed); }
bool supports_failure_injection() noexcept { return false; }
void fail_nth(std::size_t) noexcept {}
bool failure_pending() noexcept { return false; }
void refuse_larger_than(std::size_t) noexcept {}
std::size_t largest_request() noexcept { return g_largest.load(std::memory_order_relaxed); }
void reset_largest_request() noexcept { g_largest.store(0, std::memory_order_relaxed); }
}  // namespace mddsp::alloc_counter
