// Fuzz target: RowView construction from arbitrary (rows, length, stride,
// offset) and FilterBank processing of strided, in-place and overlapping
// layouts. Oracles: the checked constructor either throws or describes rows
// inside the buffer; each row of the bank output equals the single-channel
// filter applied to that row.
#include <algorithm>

#include "fuzz_common.hpp"
#include "mddsp/mddsp.hpp"

using namespace mddsp;
using mddsp::fuzz::FuzzInput;

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzInput in(data, size);
    const std::size_t buffer = in.range(0, 4096);
    std::vector<double> mem(buffer, 0.0), dst(buffer, 0.0);
    for (std::size_t i = 0; i < buffer; ++i) mem[i] = static_cast<double>(i % 97) * 0.01;
    const bool extreme = in.byte() % 8 == 0;
    const std::size_t rows = extreme ? in.extreme() : in.range(0, 16);
    const std::size_t len = extreme ? in.extreme() : in.range(0, 300);
    std::size_t stride = 0;  // reads in source order, one per statement (fuzz_common.hpp)
    if (extreme) {
        stride = in.extreme();
    } else {
        const std::size_t extra = in.range(0, 20);
        const std::size_t shrink = in.flag() ? in.range(0, len) : 0;
        stride = len + extra - shrink;
    }
    // The view must fit the buffer: the constructor checks the extent for
    // overflow; whether it fits the buffer is the caller's contract, so the
    // target only builds views it can prove fit.
    try {
        const RowView<const double> probe(mem.data(), rows, len, stride);
        if (rows > 0 && len > 0) {
            const std::size_t extent = (rows - 1) * probe.stride() + len;
            if (extent > buffer) return 0;
        }
        if (rows > 4096) return 0;  // bounded allocations in the target itself
        const std::vector<double> taps{0.25, 0.5, 0.25};
        FilterBank<FirFilter<double>> bank(FirFilter<double>(taps), std::max<std::size_t>(rows, 1));
        const std::size_t out_stride = in.flag() ? probe.stride() : len;
        const bool in_place = in.flag();
        double* out_base = in_place ? mem.data() : dst.data();
        const RowView<double> out(out_base, rows, len, out_stride);
        if (rows > 0 && len > 0 && (rows - 1) * out.stride() + len > buffer) return 0;
        // With rows = 0 nothing bounds len (up to 2^62): the prototype row
        // would still be allocated, 16-32 GiB for len = 2^31 or 2^32, which
        // Windows granted slowly and Linux refused (std::bad_alloc).
        std::vector<std::vector<double>> expect(rows, std::vector<double>(rows > 0 ? len : 0));
        for (std::size_t r = 0; r < rows && len > 0; ++r) {
            FirFilter<double> f(taps);
            f.process(std::span<const double>(probe.row(r).data(), len), expect[r]);
        }
        fuzz::expect_documented_errors([&] {
            if (rows == 0) return;
            bank.process(probe, out);
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t i = 0; i < len; ++i)
                    if (out.row(r)[i] != expect[r][i]) fuzz::finding("FilterBank row differs from the single filter");
        });
    } catch (const std::invalid_argument&) {
    } catch (const std::length_error&) {
    }
    return 0;
}
