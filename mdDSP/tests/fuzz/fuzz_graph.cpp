// Fuzz target: processing graphs built from arbitrary operation sequences,
// including invalid node ids, graphs without outputs, recompilation, with
// and without fusion. Oracle: a compiled graph's output equals a direct
// evaluation of the same operations (bit-identical: the graph performs the
// same floating-point operations in the same order, ADR-0015).
#include <algorithm>
#include <cmath>
#include <vector>

#include "fuzz_common.hpp"
#include "mddsp/mddsp.hpp"

using namespace mddsp;
using mddsp::fuzz::FuzzInput;

namespace {
struct Op {
    int kind;
    std::uint32_t a, b;
    double p, q;
    std::vector<double> taps;
};
}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzInput in(data, size);
    const std::size_t block = in.byte() % 8 == 0 ? in.extreme() % 100000 : in.range(1, 256);
    try {
        Graph<double> g(block);
        g.set_fusion(in.flag());
        const std::size_t n_inputs = in.range(1, 3);
        std::vector<std::vector<double>> values;  // reference evaluation of every node
        std::vector<std::vector<double>> inputs(n_inputs);
        for (std::size_t i = 0; i < n_inputs; ++i) {
            const auto node = g.input();
            if (node != values.size()) fuzz::finding("node ids are not sequential");
            inputs[i] = in.signal<double>(block, false);
            values.push_back(inputs[i]);
        }
        const std::size_t ops = in.range(0, 24);
        for (std::size_t o = 0; o < ops; ++o) {
            const std::uint32_t count = static_cast<std::uint32_t>(values.size());
            const bool bad = in.byte() % 32 == 0;  // sometimes an invalid id
            const std::uint32_t a = bad ? count + static_cast<std::uint32_t>(in.range(0, 5)) : static_cast<std::uint32_t>(in.range(0, count - 1));
            const std::uint32_t b = static_cast<std::uint32_t>(in.range(0, count - 1));
            const double p = in.finite(-2, 2), q = in.finite(-2, 2);
            std::vector<double> v(block);
            Graph<double>::Node node = 0;
            const int kind = static_cast<int>(in.byte() % 8);
            try {
                switch (kind) {
                    case 0: node = g.add_gain(a, p); break;
                    case 1: node = g.add_offset(a, p); break;
                    case 2: node = g.add_abs(a); break;
                    case 3: node = g.add_sum(a, b); break;
                    case 4: node = g.add_product(a, b); break;
                    case 5: node = g.add_mix(a, p, b, q); break;
                    case 6: node = g.add_clip(a, std::min(p, q), std::max(p, q)); break;
                    default: {
                        const auto taps = in.signal<double>(in.range(1, 40), false);
                        node = g.add_fir(a, taps);
                        if (a < count) {
                            FirFilter<double> f(taps);
                            f.process(values[a], v);
                        }
                    }
                }
            } catch (const std::invalid_argument&) {
                if (!bad) fuzz::finding("a valid node id was rejected");
                continue;
            }
            if (bad) fuzz::finding("an invalid node id was accepted");
            const auto& x = values[a];
            const auto& y = values[b];
            for (std::size_t i = 0; i < block && kind < 7; ++i) {
                switch (kind) {
                    case 0: v[i] = x[i] * p; break;
                    case 1: v[i] = x[i] + p; break;
                    case 2: v[i] = std::abs(x[i]); break;
                    case 3: v[i] = x[i] + y[i]; break;
                    case 4: v[i] = x[i] * y[i]; break;
                    case 5: v[i] = p * x[i] + q * y[i]; break;
                    default: v[i] = x[i] < std::min(p, q) ? std::min(p, q) : (x[i] > std::max(p, q) ? std::max(p, q) : x[i]);
                }
            }
            if (node != values.size()) fuzz::finding("node ids are not sequential");
            values.push_back(std::move(v));
        }
        const std::uint32_t out_node = static_cast<std::uint32_t>(in.range(0, values.size() - 1));
        if (in.byte() % 16 != 0) g.output(out_node);
        g.compile();
        std::vector<std::span<const double>> ins;
        for (auto& x : inputs) ins.emplace_back(x);
        std::vector<double> y(block);
        std::vector<std::span<double>> outs{std::span<double>(y)};
        g.process(ins, outs);
        for (std::size_t i = 0; i < block; ++i)
            if (y[i] != values[out_node][i] && !(std::isnan(y[i]) && std::isnan(values[out_node][i])))
                fuzz::finding("graph output differs from direct evaluation");
    } catch (const std::invalid_argument&) {
    } catch (const std::length_error&) {
    } catch (const std::logic_error&) {
    }
    return 0;
}
