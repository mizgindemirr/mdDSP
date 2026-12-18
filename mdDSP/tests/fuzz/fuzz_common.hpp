// Shared helpers for the mdDSP fuzz targets (Phase 9.8).
//
// Every target defines LLVMFuzzerTestOneInput. Built with Clang and
// MDDSP_FUZZ_ENGINE=libfuzzer it is linked with -fsanitize=fuzzer; with any
// other compiler it is linked with fuzz_driver.cpp, a deterministic driver
// that replays corpus files and then runs a fixed number of inputs from a
// seeded generator, so the same targets run under MSVC ASan and GCC UBSan.
//
// Inputs are decoded with FuzzInput: every size the decoder produces is
// bounded (kMaxLength), so no input can request an uncontrolled allocation.
// A target may throw the documented error types (invalid_argument,
// length_error, logic_error); any other exception, a crash or a sanitizer
// report is a finding. Correctness oracles abort with a message.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mddsp::fuzz {

constexpr std::size_t kMaxLength = 4096;

/// The input being executed, so that a finding can save its reproducer.
struct CurrentInput {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
};
inline CurrentInput& current_input() {
    static CurrentInput c;
    return c;
}

/// Reads a fuzz input as a stream of values. Every read consumes bytes, so a
/// target must make at most one read per full-expression (or use only
/// sequenced forms: the condition of ?:, separate declarators, braced
/// initialiser lists). The operands of binary operators and the arguments of
/// a call are evaluated in an unspecified order: MSVC decoded the libFuzzer
/// input of CI run 50086836825 as a different case from Clang and GCC, so the
/// corpus did not reproduce across compilers (Phase 9.8).
class FuzzInput {
public:
    FuzzInput(const std::uint8_t* data, std::size_t size) : p_(data), n_(size) { current_input() = {data, size}; }

    std::uint64_t u64() {
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v = (v << 8) | byte();
        return v;
    }
    std::uint8_t byte() { return i_ < n_ ? p_[i_++] : 0; }
    bool flag() { return (byte() & 1) != 0; }
    /// Uniform-ish in [lo, hi].
    std::size_t range(std::size_t lo, std::size_t hi) {
        if (hi <= lo) return lo;
        const std::uint64_t span = hi - lo + 1;
        const std::uint64_t v = span <= 256 ? byte() : span <= 65536 ? (std::uint64_t{byte()} << 8 | byte()) : u64();
        return lo + static_cast<std::size_t>(v % span);
    }
    /// A size that is usually small, sometimes near a SIMD width or a power
    /// of two, and occasionally a huge or extreme value (to reach validation).
    std::size_t size_like(std::size_t max = kMaxLength) {
        switch (byte() % 8) {
            case 0: return range(0, 17);
            case 1: return std::size_t{1} << range(0, 12);
            case 2: return (std::size_t{1} << range(1, 12)) + range(0, 2) - 1;
            case 3: return range(0, max);
            case 4: return extreme();
            default: return range(1, 300);
        }
    }
    std::size_t extreme() {
        constexpr std::size_t m = std::numeric_limits<std::size_t>::max();
        const std::size_t table[] = {0, 1, m, m - 1, m / 2, m / 2 + 1, std::size_t{1} << 31, std::size_t{1} << 32,
                                     (std::size_t{1} << 61) + 1, std::size_t{1} << 62};
        return table[byte() % (sizeof(table) / sizeof(table[0]))];
    }
    /// Finite values mostly; NaN, infinities, subnormals and extremes sometimes.
    double value() {
        switch (byte() % 16) {
            case 0: return std::numeric_limits<double>::quiet_NaN();
            case 1: return std::numeric_limits<double>::infinity();
            case 2: return -std::numeric_limits<double>::infinity();
            case 3: return std::numeric_limits<double>::denorm_min();
            case 4: return std::numeric_limits<double>::max();
            case 5: return 0.0;
            case 6: return -0.0;
            default: {
                const auto bits = u64();
                return (static_cast<double>(bits % 2000001) - 1000000.0) / 1000.0;
            }
        }
    }
    /// A finite value in [lo, hi].
    double finite(double lo, double hi) { return lo + (hi - lo) * static_cast<double>(u64() % 1000001) / 1000000.0; }
    template <typename T>
    std::vector<T> signal(std::size_t n, bool allow_special) {
        std::vector<T> v(n);
        for (auto& x : v) x = static_cast<T>(allow_special ? value() : finite(-4.0, 4.0));
        return v;
    }
    std::size_t remaining() const { return n_ - i_; }

private:
    const std::uint8_t* p_;
    std::size_t n_;
    std::size_t i_ = 0;
};

/// Runs f; documented error types are accepted, anything else escapes.
template <typename F>
void expect_documented_errors(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
    } catch (const std::length_error&) {
    } catch (const std::logic_error&) {
    }
}

/// Reports a finding, writes the input to fuzz-finding.bin (a reproducer
/// for the corpus) and aborts.
[[noreturn]] inline void finding(const char* what) {
    std::fprintf(stderr, "FUZZ FINDING: %s\n", what);
    const CurrentInput c = current_input();
    {
        std::ofstream f("fuzz-finding.bin", std::ios::binary);
        if (c.size) f.write(reinterpret_cast<const char*>(c.data), static_cast<std::streamsize>(c.size));
    }
    std::fprintf(stderr, "input (%zu bytes) written to fuzz-finding.bin\n", c.size);
    std::fflush(stderr);
    std::abort();
}

}  // namespace mddsp::fuzz
