#include "mddsp/mathematics/generate.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/transforms/real_fft.hpp"

namespace mddsp::generate {
namespace {

constexpr double two_pi = 2.0 * std::numbers::pi;

void require_rate(double fs) {
    if (!(fs > 0.0) || !std::isfinite(fs)) throw std::invalid_argument("sample rate must be positive");
}

/// frac(n * cycles_per_sample + offset), in [0, 1).
double cycle_phase(std::size_t n, double cycles_per_sample, double offset) {
    const double p = static_cast<double>(n) * cycles_per_sample + offset;
    const double f = p - std::floor(p);
    // For a tiny negative p, p - floor(p) rounds to exactly 1.0 (sawtooth then
    // gave NaN); the largest double below 1 is the nearest value in [0, 1)
    // (Phase 9.8, SC-007).
    return f < 1.0 ? f : std::nextafter(1.0, 0.0);
}

/// xoshiro256++ (D. Blackman, S. Vigna, "Scrambled linear pseudorandom number
/// generators", ACM TOMS 47(4), 2021), seeded through splitmix64.
class Xoshiro256pp {
public:
    explicit Xoshiro256pp(std::uint64_t seed) {
        for (auto& s : state_) {
            seed += 0x9e3779b97f4a7c15ull;
            std::uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            s = z ^ (z >> 31);
        }
    }
    std::uint64_t next() noexcept {
        const std::uint64_t result = rotl(state_[0] + state_[3], 23) + state_[0];
        const std::uint64_t t = state_[1] << 17;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= t;
        state_[3] = rotl(state_[3], 45);
        return result;
    }
    /// Uniform in (0, 1]: the top 53 bits, shifted away from zero for log().
    double uniform_open_zero() noexcept {
        return (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53;
    }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) noexcept { return (x << k) | (x >> (64 - k)); }
    std::uint64_t state_[4];
};

/// Pairs of independent standard normal values (Box-Muller).
template <typename F>
void gaussian_pairs(std::size_t count, std::uint64_t seed, F&& emit) {
    Xoshiro256pp rng(seed);
    for (std::size_t i = 0; i < count; i += 2) {
        const double r = std::sqrt(-2.0 * std::log(rng.uniform_open_zero()));
        const double theta = two_pi * (rng.uniform_open_zero() - 1.0);  // [ -2 pi, 0)
        emit(i, r * std::cos(theta), r * std::sin(theta));
    }
}

}  // namespace

template <Real T>
void sine(std::span<T> out, double frequency, double sample_rate, double amplitude, double phase) {
    require_rate(sample_rate);
    const double c = frequency / sample_rate;
    const double offset = phase / two_pi;
    for (std::size_t n = 0; n < out.size(); ++n) {
        out[n] = static_cast<T>(amplitude * std::sin(two_pi * cycle_phase(n, c, offset)));
    }
}

template <Real T>
void square(std::span<T> out, double frequency, double sample_rate, double duty, double amplitude) {
    require_rate(sample_rate);
    if (!(duty >= 0.0 && duty <= 1.0)) throw std::invalid_argument("square: duty must be in [0, 1]");
    const double c = frequency / sample_rate;
    for (std::size_t n = 0; n < out.size(); ++n) {
        out[n] = static_cast<T>(cycle_phase(n, c, 0.0) < duty ? amplitude : -amplitude);
    }
}

template <Real T>
void sawtooth(std::span<T> out, double frequency, double sample_rate, double width, double amplitude) {
    require_rate(sample_rate);
    if (!(width >= 0.0 && width <= 1.0)) throw std::invalid_argument("sawtooth: width must be in [0, 1]");
    const double c = frequency / sample_rate;
    for (std::size_t n = 0; n < out.size(); ++n) {
        const double p = cycle_phase(n, c, 0.0);
        const double v = p < width ? -1.0 + 2.0 * p / width : 1.0 - 2.0 * (p - width) / (1.0 - width);
        out[n] = static_cast<T>(amplitude * v);
    }
}

template <Real T>
void triangle(std::span<T> out, double frequency, double sample_rate, double amplitude) {
    sawtooth<T>(out, frequency, sample_rate, 0.5, amplitude);
}

template <Real T>
void chirp(std::span<T> out, double f0, double f1, double t1, double sample_rate, ChirpMethod method,
           double amplitude) {
    require_rate(sample_rate);
    if (!(t1 > 0.0)) throw std::invalid_argument("chirp: t1 must be positive");
    if (method == ChirpMethod::logarithmic && !(f0 > 0.0 && f1 > 0.0)) {
        throw std::invalid_argument("chirp: logarithmic sweeps need positive frequencies");
    }
    for (std::size_t n = 0; n < out.size(); ++n) {
        const double t = static_cast<double>(n) / sample_rate;
        double cycles;  // integral of f(t) dt, in cycles
        switch (method) {
            case ChirpMethod::linear:
                cycles = f0 * t + 0.5 * (f1 - f0) / t1 * t * t;
                break;
            case ChirpMethod::quadratic:
                cycles = f0 * t + (f1 - f0) / (3.0 * t1 * t1) * t * t * t;
                break;
            default:
                if (f0 == f1) {
                    cycles = f0 * t;
                } else {
                    const double beta = t1 / std::log(f1 / f0);
                    cycles = f0 * beta * (std::pow(f1 / f0, t / t1) - 1.0);
                }
                break;
        }
        out[n] = static_cast<T>(amplitude * std::cos(two_pi * (cycles - std::floor(cycles))));
    }
}

template <Real T>
void impulse(std::span<T> out, std::size_t position) {
    if (position >= out.size()) throw std::invalid_argument("impulse: position outside the output");
    for (auto& v : out) v = T{0};
    out[position] = T{1};
}

template <Real T>
void white_noise(std::span<T> out, std::uint64_t seed, double std_dev) {
    // A negative std gave negated noise (Phase 9.2).
    if (!(std_dev >= 0.0) || !std::isfinite(std_dev)) throw std::invalid_argument("white_noise: std must be finite and >= 0");
    gaussian_pairs(out.size(), seed, [&](std::size_t i, double a, double b) {
        out[i] = static_cast<T>(std_dev * a);
        if (i + 1 < out.size()) out[i + 1] = static_cast<T>(std_dev * b);
    });
}

template <Real T>
void pink_noise(std::span<T> out, std::uint64_t seed, double std_dev) {
    if (!(std_dev >= 0.0) || !std::isfinite(std_dev)) throw std::invalid_argument("pink_noise: std must be finite and >= 0");
    const std::size_t n = out.size();
    if (n < 2) {
        for (auto& v : out) v = T{0};
        return;
    }
    const RealFftPlan<double> plan(n);
    std::vector<Complex<double>> spectrum(plan.spectrum_size());
    gaussian_pairs(2 * spectrum.size(), seed, [&](std::size_t i, double a, double b) {
        const std::size_t k = i / 2;
        spectrum[k] = k == 0 ? Complex<double>(0.0, 0.0) : Complex<double>(a, b) / std::sqrt(static_cast<double>(k));
    });
    if (n % 2 == 0) spectrum.back() = {spectrum.back().real(), 0.0};  // Nyquist bin is real
    std::vector<double> x(n);
    plan.inverse(spectrum, x);
    double mean = 0.0, power = 0.0;
    for (double v : x) mean += v;
    mean /= static_cast<double>(n);
    for (double v : x) power += (v - mean) * (v - mean);
    const double scale = std_dev / std::sqrt(power / static_cast<double>(n));
    for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<T>((x[i] - mean) * scale);
}

#define MDDSP_INSTANTIATE_GENERATORS(T)                                                     \
    template void sine<T>(std::span<T>, double, double, double, double);                      \
    template void square<T>(std::span<T>, double, double, double, double);                    \
    template void sawtooth<T>(std::span<T>, double, double, double, double);                  \
    template void triangle<T>(std::span<T>, double, double, double);                          \
    template void chirp<T>(std::span<T>, double, double, double, double, ChirpMethod, double); \
    template void impulse<T>(std::span<T>, std::size_t);                                      \
    template void white_noise<T>(std::span<T>, std::uint64_t, double);                        \
    template void pink_noise<T>(std::span<T>, std::uint64_t, double);

MDDSP_INSTANTIATE_GENERATORS(float)
MDDSP_INSTANTIATE_GENERATORS(double)
#undef MDDSP_INSTANTIATE_GENERATORS

}  // namespace mddsp::generate
