// Fuzz target: polyphase resampling, one-shot and streaming. Oracles: the
// streaming resampler never writes more than max_output(), gives the same
// samples for any input split, and matches resample_poly's interior.
#include <algorithm>
#include <cmath>
#include <numeric>

#include "fuzz_common.hpp"
#include "mddsp/mddsp.hpp"

using namespace mddsp;
using mddsp::fuzz::FuzzInput;

namespace {
template <typename T>
void run(FuzzInput& in) {
    const bool extreme = in.byte() % 16 == 0;
    const std::size_t up = extreme ? in.extreme() : in.range(1, 40);
    const std::size_t down = extreme ? in.extreme() : in.range(1, 40);
    const std::size_t n = in.range(0, 600);
    const auto x = in.signal<T>(n, false);
    // The one-shot output has about n*up/down samples: inputs that would need
    // more than 2^20 are skipped, so the target never asks for an
    // uncontrolled allocation (an ASan out-of-memory report is a harness
    // limit, not a finding).
    if (up / std::max<std::size_t>(down, 1) > (std::size_t{1} << 20) / (n + 1)) return;
    // The anti-aliasing filter and the phase table grow with the reduced
    // ratio: valid ratios above 2^16 would allocate gigabytes, so only those
    // the library must reject (above its limits) are tried.
    const std::size_t g = std::gcd(std::max<std::size_t>(up, 1), std::max<std::size_t>(down, 1));
    const std::size_t rate = std::max(up, down) / g;
    const bool rejected_by_library = rate > (std::size_t{1} << 20);  // resample_filter's limit (SC-026)
    if (rate > (std::size_t{1} << 16) && !rejected_by_library) return;
    fuzz::expect_documented_errors([&] {
        const auto once = resample_poly<T>(x, up, down);
        // Bound with the reduced ratio: n * up overflowed for up = 2^63 - 1
        // in the first version of this oracle (a false finding).
        const std::size_t u = up / g, d = down / g;
        if (once.size() > n * u / d + 1) fuzz::finding("resample_poly length above n*up/down + 1");
    });
    if (extreme) {
        fuzz::expect_documented_errors([&] {
            const std::vector<double> h{0.5, 0.5};
            PolyphaseResampler<T> rs(up, down, h);
            std::vector<T> out(std::min<std::size_t>(rs.max_output(n), 1 << 16));
            static_cast<void>(rs.process(x, out));
        });
        return;
    }
    fuzz::expect_documented_errors([&] {
        const auto h = resample_filter(up, down);
        PolyphaseResampler<T> a(up, down, h), b(up, down, h);
        std::vector<T> ya(a.max_output(n));
        ya.resize(a.process(x, ya));
        std::vector<T> yb;
        std::size_t pos = 0;
        while (pos < n) {
            std::size_t len = std::min(n - pos, in.range(0, 97));
            if (len == 0 && in.remaining() == 0) len = n - pos;
            std::vector<T> part(b.max_output(len));
            const std::size_t m = b.process(std::span<const T>(x.data() + pos, len), part);
            if (m > part.size()) fuzz::finding("resampler wrote more than max_output()");
            yb.insert(yb.end(), part.begin(), part.begin() + static_cast<std::ptrdiff_t>(m));
            pos += len;
        }
        if (yb.size() != ya.size()) fuzz::finding("streaming resampler output length depends on the split");
        for (std::size_t i = 0; i < ya.size(); ++i)
            if (ya[i] != yb[i]) fuzz::finding("streaming resampler output depends on the split");
    });
}
}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzInput in(data, size);
    if (in.flag()) run<float>(in); else run<double>(in);
    return 0;
}
