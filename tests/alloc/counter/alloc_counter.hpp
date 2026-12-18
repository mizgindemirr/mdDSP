// Heap-allocation counter shared by the allocation tests (tests/alloc) and the
// FFT benchmark. Two backends, chosen by CMake (tests/alloc/CMakeLists.txt):
//
// - replaced_operators: this program replaces every replaceable global
//   operator new/delete of [new.delete] and counts each allocation request.
//   Supports failure injection. Used in normal, optimised and AddressSanitizer
//   builds.
// - sanitizer_hooks: under ThreadSanitizer the sanitizer runtime defines the
//   global operator new/delete itself, so a second definition is a duplicate
//   symbol (CI run 50044315545). The counter then registers the sanitizer's
//   malloc/free hooks (__sanitizer_install_malloc_and_free_hooks), which see
//   every allocation made through the sanitizer allocator: operator new,
//   malloc, calloc, realloc. It therefore counts at least as much as the
//   other backend. Failure injection is not available.
//
// A note on what is counted: C++ allows a compiler to omit the allocation of
// a new-expression whose result does not escape ([expr.new]/10), and Clang
// does so at -O1 and above. The counter counts allocations that happen at run
// time, which is what an allocation-free claim is about; tests that must see an
// allocation (positive controls) pass the pointer through escape() so that it
// cannot be omitted. tools/alloc-elision-probe.sh shows the effect in the
// generated code.
#pragma once

#include <cstddef>

namespace mddsp::alloc_counter {

enum class Backend { replaced_operators, sanitizer_hooks };

[[nodiscard]] Backend backend() noexcept;
[[nodiscard]] const char* backend_name() noexcept;

/// Allocation requests and requested bytes since program start, all threads.
[[nodiscard]] std::size_t count() noexcept;
[[nodiscard]] std::size_t bytes() noexcept;

/// True if fail_nth() works (replaced_operators only).
[[nodiscard]] bool supports_failure_injection() noexcept;
/// Makes the n-th allocation attempt from now fail as if the heap were
/// exhausted (n >= 1; 0 cancels). Only with supports_failure_injection().
void fail_nth(std::size_t n) noexcept;
/// True while an injected failure is still pending.
[[nodiscard]] bool failure_pending() noexcept;
/// Makes every request above `bytes` fail at once, as if the heap were
/// exhausted, without calling the new_handler and without reaching malloc
/// (0 cancels). Only with supports_failure_injection(). Size-validation
/// tests use it so that a regression which asks for tens of GiB fails with
/// std::bad_alloc instead of allocating them (Phase 9.8, CI run 50086836825).
void refuse_larger_than(std::size_t bytes) noexcept;
/// The largest single request since the last reset_largest_request(),
/// including refused ones. Counted by both backends.
[[nodiscard]] std::size_t largest_request() noexcept;
void reset_largest_request() noexcept;

/// Stores p where the compiler must assume it is observed, and returns it
/// re-read: an allocation whose pointer passes through here cannot be omitted.
void* escape_raw(void* p) noexcept;
template <typename T>
T* escape(T* p) noexcept {
    return static_cast<T*>(escape_raw(const_cast<void*>(static_cast<const void*>(p))));
}

}  // namespace mddsp::alloc_counter
