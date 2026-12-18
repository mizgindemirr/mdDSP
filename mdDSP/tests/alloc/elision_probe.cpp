// Allocation-elision probe (Phase 9.7, CI-013, CI-021), compiled by
// tools/alloc-elision-probe.sh with the project's optimisation level. Each
// function performs one new-expression; the script reports which global
// allocation functions each one still references. C++ allows the allocation of a
// new-expression whose pointer does not escape to be omitted
// ([expr.new]/10): the *_unescaped probes show whether this compiler does so;
// the *_escaped probes, written like the positive controls of
// tests/alloc/test_allocations.cpp, must keep their call.
#include <new>

namespace {
[[maybe_unused]] void* volatile g_escaped = nullptr;
template <typename T>
[[maybe_unused]] T* escape(T* p) noexcept {
    g_escaped = p;
    return static_cast<T*>(g_escaped);
}
struct alignas(64) Overaligned {
    unsigned char bytes[64];
};
}  // namespace

// Built once per probe with -DPROBE=1..8 (one function per object file), so
// that the object's undefined symbols tell which allocation functions that
// function calls; without PROBE all eight are built (assembly listing).
#ifndef PROBE
#define PROBE 0
#endif
extern "C" {
#if PROBE == 0 || PROBE == 1
void probe_scalar_unescaped() { delete new int(1); }
#endif
#if PROBE == 0 || PROBE == 2
void probe_array_unescaped() { delete[] new int[7]; }
#endif
#if PROBE == 0 || PROBE == 3
void probe_aligned_unescaped() { delete new Overaligned{}; }
#endif
#if PROBE == 0 || PROBE == 4
void probe_nothrow_unescaped() { delete new (std::nothrow) int(1); }
#endif
#if PROBE == 0 || PROBE == 5
void probe_scalar_escaped() { delete escape(new int(1)); }
#endif
#if PROBE == 0 || PROBE == 6
void probe_array_escaped() { delete[] escape(new int[7]); }
#endif
#if PROBE == 0 || PROBE == 7
void probe_aligned_escaped() { delete escape(new Overaligned{}); }
#endif
#if PROBE == 0 || PROBE == 8
void probe_nothrow_escaped() { delete escape(new (std::nothrow) int(1)); }
#endif
}
