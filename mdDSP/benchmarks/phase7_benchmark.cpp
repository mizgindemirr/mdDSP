// Phase 7 measurements of the row layer (ADR-0018), C++ side.
//
//   allocations  heap allocations per call of the operations the batch
//                bindings run once per row (counted by tests/alloc/counter)
//   overhead     FilterBank / for_each_row against a hand-written loop over
//                the same 1-D filters, for real-time block sizes
//   scaling      a (rows x n) batch filtered serially and on 2..T threads
//
// Output: whitespace-separated tables on stdout. Timings are the median of
// `samples` repetitions, each repeated until it lasts >= 2 ms.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "counter/alloc_counter.hpp"
#include "mddsp/mddsp.hpp"

// Heap accounting through tests/alloc/counter (all allocation forms; sanitizer
// hooks under ThreadSanitizer, whose runtime owns operator new: CI-014).

namespace {

using namespace mddsp;
using Clock = std::chrono::steady_clock;

constexpr int samples = 31;

template <typename F>
double median_ns(F&& f) {
    std::size_t reps = 1;
    for (;;) {
        const auto t0 = Clock::now();
        for (std::size_t i = 0; i < reps; ++i) f();
        if (std::chrono::duration<double, std::milli>(Clock::now() - t0).count() >= 2.0) break;
        reps *= 2;
    }
    std::vector<double> t(samples);
    for (double& v : t) {
        const auto t0 = Clock::now();
        for (std::size_t i = 0; i < reps; ++i) f();
        v = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / static_cast<double>(reps);
    }
    std::nth_element(t.begin(), t.begin() + samples / 2, t.end());
    return t[samples / 2];
}

template <typename F>
std::size_t allocations(F&& f) {
    f();  // warm-up: lazily created tables
    const std::size_t before = mddsp::alloc_counter::count();
    f();
    return mddsp::alloc_counter::count() - before;
}

std::vector<float> noise(std::size_t n) {
    std::mt19937 rng(7);
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

std::vector<float> lowpass_sos() {
    design::IirSpec spec;
    spec.order = 4;
    spec.edges_hz = {3000.0};
    spec.sample_rate = 16000.0;
    std::vector<float> flat;
    for (const auto& s : design::iir_sos(spec))
        for (double c : s) flat.push_back(static_cast<float>(c));
    return flat;
}

void allocations_table() {
    std::printf("# allocations: heap allocations per call (after one warm-up call)\n");
    std::printf("operation length allocations\n");
    const auto sos = lowpass_sos();
    const std::size_t n = 48000;
    const auto x = noise(n);
    std::vector<float> y(n);
    const SosFilter<float> proto(sos);
    std::printf("sosfilt_row(prototype_copy+process) %zu %zu\n", n, allocations([&] {
                    SosFilter<float> f = proto;
                    f.process(x, y);
                }));
    const FirFilter<float> fir_proto(std::vector<float>(31, 1.0f / 31));
    std::printf("fir_row(prototype_copy+process) %zu %zu\n", n, allocations([&] {
                    FirFilter<float> f = fir_proto;
                    f.process(x, y);
                }));
    const auto bank = audio::mel_filterbank(16000, 2048, 128, 0, 8000, audio::MelScale::slaney, true);
    audio::SpectrogramOptions opt;
    std::printf("mel_spectrogram_row %zu %zu\n", n, allocations([&] {
                    const auto s = audio::spectrogram<float>(x, opt, bank, 128);
                    (void)s;
                }));
    const auto mel = audio::spectrogram<float>(x, opt, bank, 128);
    std::printf("cepstral_row(94x128->40) %zu %zu\n", mel.size(), allocations([&] {
                    const auto c = audio::cepstral_coefficients<float>(mel, 128, 40, 80.0);
                    (void)c;
                }));
    {
        const audio::SpectrogramPlan<float> splan(opt, bank, 128);
        std::vector<float> sout(splan.output_size(n));
        AlignedVector<Complex<float>> sws(splan.workspace_size(n));
        std::printf("SpectrogramPlan::execute(mel,workspace) %zu %zu\n", n, allocations([&] { splan.execute(x, sout, sws); }));
        const audio::CepstralPlan<float> cplan(128, 40, 80.0);
        const std::size_t frames = mel.size() / 128;
        std::vector<float> cout(frames * 40);
        AlignedVector<Complex<float>> cws(cplan.workspace_size(frames));
        std::printf("CepstralPlan::execute(94x128->40,workspace) %zu %zu\n", mel.size(),
                    allocations([&] { cplan.execute(mel, cout, cws); }));
        const DctPlan<float> dct(128);
        std::vector<float> din(128, 1.0f), dout(128);
        AlignedVector<Complex<float>> dws(dct.workspace_size());
        std::printf("DctPlan::forward(128) %zu %zu\n", std::size_t{128},
                    allocations([&] { dct.forward(din, dout, Normalization::ortho); }));
        std::printf("DctPlan::forward(128,workspace) %zu %zu\n", std::size_t{128},
                    allocations([&] { dct.forward(din, dout, Normalization::ortho, dws); }));
    }
    {
        // Phase 9: the batch rfft/irfft path (one plan, per-thread workspace).
        const RealFftPlan<float> rplan(n);
        std::vector<Complex<float>> spec(rplan.spectrum_size());
        std::vector<float> back(n);
        AlignedVector<Complex<float>> rws(std::max<std::size_t>(rplan.workspace_size(), 1));
        std::printf("RealFftPlan::forward(48000,workspace) %zu %zu\n", n,
                    allocations([&] { rplan.forward(x, spec, Normalization::backward, rws); }));
        std::printf("RealFftPlan::inverse(48000,workspace) %zu %zu\n", n,
                    allocations([&] { rplan.inverse(spec, back, Normalization::backward, rws); }));
    }
    std::printf("resample_poly_row(147/160) %zu %zu\n", n, allocations([&] {
                    const auto r = resample_poly<float>(x, 147, 160, 5.0);
                    (void)r;
                }));
    const std::size_t channels = 32;
    const std::size_t block = 160;
    const auto xb = noise(channels * block);
    std::vector<float> yb(xb.size());
    FilterBank<SosFilter<float>> fb(proto, channels);
    std::printf("FilterBank::process(32ch,160) %zu %zu\n", channels * block, allocations([&] {
                    fb.process(RowView<const float>::contiguous(xb.data(), channels, block),
                               RowView<float>::contiguous(yb.data(), channels, block));
                }));
}

void overhead_table() {
    std::printf("\n# overhead: FilterBank::process vs a hand-written loop over the same filters (ns per call)\n");
    std::printf("channels block loop_ns bank_ns ratio\n");
    const auto sos = lowpass_sos();
    for (std::size_t channels : {1u, 6u, 32u}) {
        for (std::size_t block : {1u, 16u, 160u, 1024u}) {
            const auto x = noise(channels * block);
            std::vector<float> y(x.size());
            std::vector<SosFilter<float>> filters(channels, SosFilter<float>(sos));
            FilterBank<SosFilter<float>> bank(SosFilter<float>(sos), channels);
            const double loop = median_ns([&] {
                for (std::size_t c = 0; c < channels; ++c) {
                    filters[c].process(std::span<const float>(x.data() + c * block, block),
                                       std::span<float>(y.data() + c * block, block));
                }
            });
            const double viabank = median_ns([&] {
                bank.process(RowView<const float>::contiguous(x.data(), channels, block),
                             RowView<float>::contiguous(y.data(), channels, block));
            });
            std::printf("%zu %zu %.1f %.1f %.3f\n", channels, block, loop, viabank, viabank / loop);
        }
    }
}

void scaling_table() {
    std::printf("\n# scaling: (rows x 48000) float32 sosfilt via FilterBank, serial and on a pool (ms per batch)\n");
    std::printf("rows threads ms speedup\n");
    const auto sos = lowpass_sos();
    const std::size_t n = 48000;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    for (std::size_t rows : {1u, 8u, 32u, 128u}) {
        const auto x = noise(rows * n);
        std::vector<float> y(x.size());
        double serial = 0;
        for (unsigned t : {1u, 2u, 4u, 8u, hw}) {
            if (t > hw) continue;
            ThreadPool pool(t);
            FilterBank<SosFilter<float>> bank(SosFilter<float>(sos), rows);
            const double ns = median_ns([&] {
                bank.reset();
                bank.process(RowView<const float>::contiguous(x.data(), rows, n),
                             RowView<float>::contiguous(y.data(), rows, n), t > 1 ? &pool : nullptr);
            });
            if (t == 1) serial = ns;
            std::printf("%zu %u %.3f %.2f\n", rows, t, ns / 1e6, serial / ns);
            if (t == hw) break;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string which = argc > 1 ? argv[1] : "all";
    std::printf("# hardware threads: %u\n", std::thread::hardware_concurrency());
    if (which == "all" || which == "allocations") allocations_table();
    if (which == "all" || which == "overhead") overhead_table();
    if (which == "all" || which == "scaling") scaling_table();
    return 0;
}
