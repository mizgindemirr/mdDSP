// A block-processing graph: a band-limited "wet" path and an envelope follower,
// multiplied and mixed with the dry signal, processed block by block as an
// audio callback would. Prints the compiled schedule and a per-step profile.

#include <cstdio>
#include <span>
#include <vector>

#include "mddsp/mddsp.hpp"

int main() {
    using namespace mddsp;
    constexpr double fs = 48000.0;
    constexpr std::size_t block = 256;

    // Filters designed with the library (double precision), used in float.
    design::IirSpec spec;
    spec.order = 4;
    spec.edges_hz = {3000.0};
    spec.sample_rate = fs;
    auto to_float = [](const std::vector<design::Section>& sections) {
        std::vector<float> out;  // rows b0 b1 b2 a0 a1 a2
        for (const auto& row : sections) {
            for (double c : row) out.push_back(static_cast<float>(c));
        }
        return out;
    };
    const auto lowpass = to_float(design::iir_sos(spec));
    spec.order = 1;
    spec.edges_hz = {20.0};
    const auto smooth = to_float(design::iir_sos(spec));
    std::vector<float> taps(63, 0.0f);
    taps[0] = 1.0f;
    taps[31] = 0.5f;  // a simple comb (echo at 31 samples)

    Graph<float> g(block);
    auto in = g.input();
    auto wet = g.add_clip(g.add_gain(g.add_sos(g.add_fir(in, taps), lowpass), 0.8f), -1.0f, 1.0f);
    auto env = g.add_offset(g.add_sos(g.add_square(g.add_abs(in)), smooth), 1e-6f);
    g.output(g.add_mix(g.add_product(wet, env), 0.7f, in, 0.3f));
    g.compile();
    std::printf("schedule (%zu intermediate buffers):\n%s\n", g.buffer_count(), g.describe().c_str());

    std::vector<float> x(block * 200), y(x.size());
    generate::chirp<float>(x, 100.0, 8000.0, static_cast<double>(x.size()) / fs, fs);
    g.set_profiling(true);
    for (std::size_t pos = 0; pos < x.size(); pos += block) {
        g.process(std::span<const float>(x.data() + pos, block), std::span<float>(y.data() + pos, block));
    }
    for (const auto& s : g.profile()) {
        std::printf("%-40s %8.1f ns per block\n", s.name.c_str(), s.total_ns / static_cast<double>(s.calls));
    }
    double energy = 0;
    for (float v : y) energy += static_cast<double>(v) * v;
    std::printf("output energy %.4f over %zu samples\n", energy, y.size());
}
