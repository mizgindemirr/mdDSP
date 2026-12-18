// Fuzz target: filter design and streaming filters. Oracles: a successful
// design has finite coefficients and is stable; streaming FIR, SOS, IIR and
// FFT-FIR filters give the same output (FFT-FIR within an error bound)
// whatever the block split, including resets between runs.
#include <algorithm>
#include <cmath>

#include "fuzz_common.hpp"
#include "mddsp/mddsp.hpp"

using namespace mddsp;
using mddsp::fuzz::FuzzInput;

namespace {
void design_case(FuzzInput& in) {
    design::IirSpec spec;
    spec.family = static_cast<design::IirFamily>(in.byte() % 4);
    // One input read per full-expression: the evaluation order of the
    // operands of '-' is unspecified, and MSVC read the flag first, so the
    // libFuzzer input of CI run 50086836825 gave order 2 on Clang and GCC
    // but order 0 on MSVC. See fuzz_common.hpp.
    const int order = static_cast<int>(in.range(0, 70));
    spec.order = order - (in.flag() ? 3 : 0);
    spec.response = static_cast<design::Response>(in.byte() % 4);
    spec.sample_rate = in.flag() ? in.value() : in.finite(1.0, 96000.0);
    const std::size_t edges = in.range(0, 3);
    for (std::size_t i = 0; i < edges; ++i)
        spec.edges_hz.push_back(in.flag() ? in.value() : in.finite(0.0, spec.sample_rate / 2.0));
    spec.passband_ripple_db = in.flag() ? in.value() : in.finite(0.01, 6.0);
    spec.stopband_attenuation_db = in.flag() ? in.value() : in.finite(10.0, 120.0);
    fuzz::expect_documented_errors([&] {
        const auto sos = design::iir_sos(spec);
        for (const auto& s : sos)
            for (double v : s)
                if (!std::isfinite(v)) fuzz::finding("iir_sos returned a non-finite coefficient");
        if (!analysis::is_stable(sos)) fuzz::finding("iir_sos returned an unstable filter");
    });
}

template <typename T, typename F>
void block_invariance(FuzzInput& in, F make, double tol) {
    const std::size_t n = in.range(0, 1200);
    const auto x = in.signal<T>(n, false);
    fuzz::expect_documented_errors([&] {
        auto whole = make();
        std::vector<T> a(n);
        whole.process(x, a);
        auto split = make();
        std::vector<T> b(n);
        std::size_t pos = 0;
        while (pos < n) {
            // Empty blocks are allowed and must not change the state.
            std::size_t len = std::min(n - pos, in.range(0, 300));
            if (len == 0 && in.remaining() == 0) len = n - pos;  // input exhausted: the rest in one block
            split.process(std::span<const T>(x.data() + pos, len), std::span<T>(b.data() + pos, len));
            pos += len;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            if (!(d <= tol * (1.0 + std::abs(static_cast<double>(a[i]))))) fuzz::finding("streaming output depends on the block split");
        }
        whole.reset();
        std::vector<T> c(n);
        whole.process(x, c);
        // n > 0: memcmp on the null data() of empty vectors is undefined even
        // for size 0 (GCC UBSan trapped here; a harness defect).
        if (n > 0 && std::memcmp(a.data(), c.data(), n * sizeof(T)) != 0) fuzz::finding("reset() does not restore the initial state");
    });
}

template <typename T>
void streaming(FuzzInput& in) {
    const std::size_t k = in.range(1, 80);
    const auto taps = in.signal<T>(k, false);
    switch (in.byte() % 4) {
        case 0: block_invariance<T>(in, [&] { return FirFilter<T>(taps); }, 0.0); break;
        case 1: {
            const std::size_t sections = in.range(1, 6);
            std::vector<T> sos;
            for (std::size_t s = 0; s < sections; ++s) {
                const T r = static_cast<T>(in.finite(0.0, 0.95)), th = static_cast<T>(in.finite(0.0, 3.14));
                const T row[6] = {1, static_cast<T>(in.finite(-2, 2)), static_cast<T>(in.finite(-1, 1)), 1,
                                  static_cast<T>(-2 * r * std::cos(th)), r * r};
                sos.insert(sos.end(), row, row + 6);
            }
            block_invariance<T>(in, [&] { return SosFilter<T>(sos); }, 0.0);
            break;
        }
        case 2: {
            std::vector<T> a{1, static_cast<T>(in.finite(-0.9, 0.9))};
            block_invariance<T>(in, [&] { return IirFilter<T>(taps, a); }, 0.0);
            break;
        }
        default: {
            const std::size_t block = in.range(1, 256);
            const std::size_t n = block * in.range(0, 6);
            const auto x = in.signal<T>(n, false);
            fuzz::expect_documented_errors([&] {
                FftFirFilter<T> f(taps, block);
                FirFilter<T> direct(taps);
                std::vector<T> a(n), b(n);
                f.process(x, a);
                direct.process(x, b);
                double scale = 0;
                for (T v : taps) scale += std::abs(static_cast<double>(v));
                for (std::size_t i = 0; i < n; ++i) {
                    const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
                    if (d > 64 * std::numeric_limits<T>::epsilon() * std::log2(2.0 * static_cast<double>(block + k)) * 4 * scale)
                        fuzz::finding("FftFirFilter differs from the direct form beyond the error bound");
                }
            });
        }
    }
}
}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzInput in(data, size);
    switch (in.byte() % 3) {
        case 0: design_case(in); break;
        case 1: streaming<float>(in); break;
        default: streaming<double>(in); break;
    }
    return 0;
}
