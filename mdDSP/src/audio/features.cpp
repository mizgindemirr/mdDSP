#include "mddsp/audio/features.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/mathematics/windows.hpp"
#include "mddsp/transforms/dct.hpp"
#include "mddsp/transforms/real_fft.hpp"
#include "mddsp/transforms/stft.hpp"

#include "transforms/transform_common.hpp"

namespace mddsp::audio {
namespace {

// Slaney's auditory-toolbox scale: linear below 1 kHz (200/3 Hz per mel),
// logarithmic above (27 mels per factor 6.4).
constexpr double slaney_hz_per_mel = 200.0 / 3.0;
constexpr double slaney_break_hz = 1000.0;
constexpr double slaney_break_mel = slaney_break_hz / slaney_hz_per_mel;  // 15
const double slaney_log_step = std::log(6.4) / 27.0;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

std::vector<double> rfft_frequencies(double sample_rate, std::size_t n_fft) {
    std::vector<double> f(n_fft / 2 + 1);
    for (std::size_t k = 0; k < f.size(); ++k) f[k] = static_cast<double>(k) * sample_rate / static_cast<double>(n_fft);
    return f;
}

/// Triangles with corners at edges[i], edges[i+1], edges[i+2] (Hz), evaluated
/// on the rfft bin frequencies as max(0, min(rising, falling)).
std::vector<double> triangular_filterbank(const std::vector<double>& edges, double sample_rate, std::size_t n_fft,
                                          bool area_normalize) {
    const std::size_t filters = edges.size() - 2;
    const auto freqs = rfft_frequencies(sample_rate, n_fft);
    std::vector<double> w(filters * freqs.size(), 0.0);
    for (std::size_t i = 0; i < filters; ++i) {
        const double lo = edges[i], mid = edges[i + 1], hi = edges[i + 2];
        const double norm = area_normalize ? 2.0 / (hi - lo) : 1.0;
        for (std::size_t k = 0; k < freqs.size(); ++k) {
            const double rising = (freqs[k] - lo) / (mid - lo);
            const double falling = (hi - freqs[k]) / (hi - mid);
            w[i * freqs.size() + k] = std::max(0.0, std::min(rising, falling)) * norm;
        }
    }
    return w;
}

void check_bank(double sample_rate, std::size_t n_fft, std::size_t n, double fmin, double fmax) {
    require(sample_rate > 0.0 && std::isfinite(sample_rate), "filter bank: sample rate must be positive and finite");
    require(n_fft >= 2, "filter bank: n_fft must be at least 2");
    require(n >= 1, "filter bank: at least one filter is required");
    require(fmin >= 0.0 && fmax > fmin && fmax <= sample_rate / 2, "filter bank: need 0 <= fmin < fmax <= fs/2");
    // The bank is n x (n_fft/2 + 1) values, built from n + 2 edges. Neither
    // was checked: n = SIZE_MAX wrapped n + 2, and the product could wrap to a
    // small vector that the loop then wrote past, after the edge and
    // frequency vectors had been allocated (Phase 9.8, SC-031). Both are
    // checked here, before any allocation.
    const std::size_t limit = std::vector<double>().max_size();
    const std::size_t bins = n_fft / 2 + 1;
    if (n > limit - 2 || n > limit / bins) {
        throw std::length_error("filter bank: " + std::to_string(n) + " filters x " + std::to_string(bins) +
                                " bins do not fit in memory");
    }
}

}  // namespace

double hz_to_mel(double hz, MelScale scale) {
    if (scale == MelScale::htk) return 2595.0 * std::log10(1.0 + hz / 700.0);
    return hz < slaney_break_hz ? hz / slaney_hz_per_mel
                                : slaney_break_mel + std::log(hz / slaney_break_hz) / slaney_log_step;
}

double mel_to_hz(double mel, MelScale scale) {
    if (scale == MelScale::htk) return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
    return mel < slaney_break_mel ? mel * slaney_hz_per_mel
                                  : slaney_break_hz * std::exp(slaney_log_step * (mel - slaney_break_mel));
}

std::vector<double> mel_filterbank(double sample_rate, std::size_t n_fft, std::size_t n_mels, double fmin, double fmax,
                                   MelScale scale, bool area_normalize) {
    check_bank(sample_rate, n_fft, n_mels, fmin, fmax);
    const double m0 = hz_to_mel(fmin, scale), m1 = hz_to_mel(fmax, scale);
    std::vector<double> edges(n_mels + 2);
    for (std::size_t i = 0; i < edges.size(); ++i) {
        edges[i] = mel_to_hz(m0 + (m1 - m0) * static_cast<double>(i) / static_cast<double>(n_mels + 1), scale);
    }
    return triangular_filterbank(edges, sample_rate, n_fft, area_normalize);
}

std::vector<double> linear_filterbank(double sample_rate, std::size_t n_fft, std::size_t n_filters, double fmin,
                                      double fmax, bool area_normalize) {
    check_bank(sample_rate, n_fft, n_filters, fmin, fmax);
    std::vector<double> edges(n_filters + 2);
    for (std::size_t i = 0; i < edges.size(); ++i) {
        edges[i] = fmin + (fmax - fmin) * static_cast<double>(i) / static_cast<double>(n_filters + 1);
    }
    return triangular_filterbank(edges, sample_rate, n_fft, area_normalize);
}

template <Real T>
void power_to_db(std::span<T> s, double ref, double amin, double top_db) {
    require(amin > 0.0, "power_to_db: amin must be positive");
    require(top_db >= 0.0, "power_to_db: top_db must be non-negative (infinity disables the floor)");
    require(!std::isnan(ref), "power_to_db: ref must not be NaN");
    // |ref| as librosa: max(amin, ref) turned ref = -2 into +100 dB instead of
    // +3 dB (Phase 9.1 audit, L16).
    const double offset = 10.0 * std::log10(std::max(amin, std::abs(ref)));
    double peak = -std::numeric_limits<double>::infinity();
    for (T& v : s) {
        const double p = static_cast<double>(v);
        // NaN stays NaN (std::max(amin, NaN) would return amin and hide it).
        const double db = std::isnan(p) ? p : 10.0 * std::log10(std::max(amin, p)) - offset;
        v = static_cast<T>(db);
        if (!std::isnan(db)) peak = std::max(peak, db);
    }
    if (std::isfinite(top_db)) {
        const T floor = static_cast<T>(peak - top_db);
        for (T& v : s) v = std::max(v, floor);
    }
}

std::size_t frame_count(std::size_t length, const SpectrogramOptions& o) {
    // Validated here, not only in SpectrogramPlan: callers (the Python layer)
    // size their output with this function before any plan exists, and a hop
    // of 0 used to be a hardware division by zero (audit H2).
    require(o.n_fft >= 1 && o.hop >= 1, "spectrogram: n_fft and hop must be positive");
    const std::size_t padded = length + (o.center ? 2 * (o.n_fft / 2) : 0);
    return padded < o.n_fft ? 0 : 1 + (padded - o.n_fft) / o.hop;
}

namespace {

template <Real T>
std::vector<T> cast_window(std::size_t n) {
    std::vector<T> w(n);
    window::hann<T>(w, window::Symmetry::periodic);
    return w;
}

template <Real T>
std::span<T> as_reals(std::span<Complex<T>> c, std::size_t offset_complex, std::size_t count_reals) {
    // Viewing complex values as pairs of reals is allowed by [complex.numbers].
    return {reinterpret_cast<T*>(c.data() + offset_complex), count_reals};
}

}  // namespace

template <Real T>
SpectrogramPlan<T>::SpectrogramPlan(const SpectrogramOptions& o, std::span<const double> filterbank, std::size_t filters)
    : options_(o), filters_(filters), stft_(cast_window<T>(validated(o).n_fft), std::min(o.hop, o.n_fft)) {
    const std::size_t bins = o.n_fft / 2 + 1;
    if (filters > 0) require(filterbank.size() == filters * bins, "spectrogram: filter bank shape does not match n_fft");
    // A bank with filters == 0 was ignored silently (Phase 9.1 audit, L24).
    if (filters == 0) require(filterbank.empty(), "spectrogram: a filter bank needs filters > 0");
    bank_.assign(filterbank.begin(), filterbank.end());
    // Each filter is summed over [first, last), the span of its non-zero
    // coefficients, in the same order as the full sum. The terms left out are
    // coefficient zero times a finite magnitude, i.e. +-0, and adding +-0 to
    // an accumulator that starts at +0 never changes it (round to nearest
    // never produces -0 from such sums), so the result is bit-identical to the
    // full product. A frame with a non-finite magnitude (0 * inf = NaN) uses
    // the full sum so that NaN propagates exactly as before.
    // Mel filters have ~1.5 % non-zero coefficients (128 x 1025 at n_fft 2048).
    first_.resize(filters);
    last_.resize(filters);
    for (std::size_t f = 0; f < filters; ++f) {
        const double* row = bank_.data() + f * bins;
        std::size_t a = 0, b = bins;
        while (a < bins && row[a] == 0.0) ++a;
        while (b > a && row[b - 1] == 0.0) --b;
        first_[f] = a;
        last_[f] = b;
    }
}

template <Real T>
const SpectrogramOptions& SpectrogramPlan<T>::validated(const SpectrogramOptions& o) {
    require(o.n_fft >= 1 && o.hop >= 1, "spectrogram: n_fft and hop must be positive");
    // Checked before the window is built: n_fft = 2^32, above the FFT limit,
    // first allocated and filled a 32 GB window and only then failed in the
    // FFT plan (Phase 9.8, fuzzing, SC-027).
    require(o.n_fft <= FftPlan<T>::max_size, "spectrogram: n_fft must not exceed 2^31");
    require(o.power > 0.0, "spectrogram: power must be positive");
    return o;
}

template <Real T>
std::size_t SpectrogramPlan<T>::output_size(std::size_t length) const noexcept {
    return frame_count(length, options_) * width();
}

template <Real T>
std::size_t SpectrogramPlan<T>::workspace_size(std::size_t length) const noexcept {
    const std::size_t bins = options_.n_fft / 2 + 1;
    const std::size_t pad = options_.center ? options_.n_fft / 2 : 0;
    const std::size_t cells = frame_count(length, options_) * bins;
    // [STFT: frames x bins][padded signal][magnitudes, only with a filter bank]
    return cells + (length + 2 * pad + 1) / 2 + (filters_ > 0 ? (cells + 1) / 2 : 0);
}

template <Real T>
void SpectrogramPlan<T>::execute(std::span<const T> x, std::span<T> out, std::span<Complex<T>> workspace) const {
    const SpectrogramOptions& o = options_;
    const std::size_t bins = o.n_fft / 2 + 1;
    const std::size_t frames = frame_count(x.size(), o);
    require(out.size() == frames * width(), "SpectrogramPlan::execute: output size must be frames x width()");
    require(workspace.size() >= workspace_size(x.size()), "SpectrogramPlan::execute: workspace too small");
    // The workspace is written before x is fully read and before out is
    // written: it must be disjoint from both (Phase 9.8, SC-006).
    require(!detail::bytes_overlap(workspace.data(), workspace.size_bytes(), x.data(), x.size_bytes()) &&
                !detail::bytes_overlap(workspace.data(), workspace.size_bytes(), out.data(), out.size_bytes()),
            "SpectrogramPlan::execute: the workspace overlaps the input or the output");
    require(!detail::bytes_overlap(x.data(), x.size_bytes(), out.data(), out.size_bytes()),
            "SpectrogramPlan::execute: input and output overlap");
    const std::size_t pad = o.center ? o.n_fft / 2 : 0;
    const std::size_t cells = frames * bins;
    const std::span<Complex<T>> s = workspace.first(cells);
    const std::span<T> padded = as_reals<T>(workspace, cells, x.size() + 2 * pad);
    std::fill_n(padded.begin(), pad, T{0});
    std::copy(x.begin(), x.end(), padded.begin() + static_cast<std::ptrdiff_t>(pad));
    std::fill(padded.begin() + static_cast<std::ptrdiff_t>(pad + x.size()), padded.end(), T{0});
    // Frames every `hop` samples, also when hop > n_fft (then the STFT object
    // is given one frame at a time).
    if (o.hop <= o.n_fft) {
        stft_.analyze(std::span<const T>(padded.data(), (frames == 0 ? 0 : (frames - 1) * o.hop + o.n_fft)), s);
    } else {
        for (std::size_t t = 0; t < frames; ++t) {
            stft_.analyze(std::span<const T>(padded.data() + t * o.hop, o.n_fft), s.subspan(t * bins, bins));
        }
    }
    const std::span<T> mag =
        filters_ == 0 ? out : as_reals<T>(workspace, cells + (x.size() + 2 * pad + 1) / 2, cells);
    if (o.power == 2.0) {
        // |X|^2 = re^2 + im^2 in double: for float32 spectra the products are
        // exact in double and the sum is rounded once, so the stored value is
        // |X|^2 correctly rounded up to a double rounding; for float64 the
        // error is at most 2 ulp. (Before Phase 8 this was hypot(re, im)^2:
        // the same accuracy class and slower; Phase 8 report.)
        for (std::size_t i = 0; i < cells; ++i) {
            const double re = s[i].real(), im = s[i].imag();
            mag[i] = static_cast<T>(re * re + im * im);
        }
    } else {
        for (std::size_t i = 0; i < cells; ++i) {
            const double a = std::abs(std::complex<double>(s[i].real(), s[i].imag()));
            mag[i] = static_cast<T>(o.power == 1.0 ? a : std::pow(a, o.power));
        }
    }
    if (filters_ == 0) return;
    for (std::size_t t = 0; t < frames; ++t) {
        const T* m = mag.data() + t * bins;
        const bool finite = std::all_of(m, m + bins, [](T v) { return std::isfinite(v); });
        for (std::size_t f = 0; f < filters_; ++f) {
            const double* row = bank_.data() + f * bins;
            const std::size_t a = finite ? first_[f] : 0, b = finite ? last_[f] : bins;
            double acc = 0.0;
            for (std::size_t k = a; k < b; ++k) acc += row[k] * static_cast<double>(m[k]);
            out[t * filters_ + f] = static_cast<T>(acc);
        }
    }
}

template <Real T>
std::vector<T> spectrogram(std::span<const T> x, const SpectrogramOptions& o, std::span<const double> filterbank,
                           std::size_t filters) {
    const SpectrogramPlan<T> plan(o, filterbank, filters);
    std::vector<T> out(plan.output_size(x.size()));
    AlignedVector<Complex<T>> workspace(plan.workspace_size(x.size()));
    plan.execute(x, out, workspace);
    return out;
}

template <Real T>
CepstralPlan<T>::CepstralPlan(std::size_t filters, std::size_t n_coefficients, double top_db)
    : filters_(filters), n_coefficients_(n_coefficients), top_db_(top_db), dct_(validated(filters, n_coefficients)) {}

template <Real T>
std::size_t CepstralPlan<T>::validated(std::size_t filters, std::size_t n_coefficients) {
    require(filters >= 1, "cepstral_coefficients: energies must be frames x filters");
    require(n_coefficients >= 1 && n_coefficients <= filters, "cepstral_coefficients: need 1 <= n_coefficients <= filters");
    return filters;
}

template <Real T>
std::size_t CepstralPlan<T>::workspace_size(std::size_t frames) const noexcept {
    // [dB energies: frames x filters reals][one DCT row: filters reals][DCT workspace]
    return (frames * filters_ + 1) / 2 + (filters_ + 1) / 2 + dct_.workspace_size();
}

template <Real T>
void CepstralPlan<T>::execute(std::span<const T> energies, std::span<T> out, std::span<Complex<T>> workspace) const {
    require(energies.size() % filters_ == 0, "cepstral_coefficients: energies must be frames x filters");
    const std::size_t frames = energies.size() / filters_;
    require(out.size() == frames * n_coefficients_, "CepstralPlan::execute: output size must be frames x n_coefficients");
    require(workspace.size() >= workspace_size(frames), "CepstralPlan::execute: workspace too small");
    require(!detail::bytes_overlap(workspace.data(), workspace.size_bytes(), energies.data(), energies.size_bytes()) &&
                !detail::bytes_overlap(workspace.data(), workspace.size_bytes(), out.data(), out.size_bytes()),
            "CepstralPlan::execute: the workspace overlaps the input or the output");  // Phase 9.8, SC-006
    const std::size_t db_slots = (frames * filters_ + 1) / 2;
    const std::span<T> db = as_reals<T>(workspace, 0, energies.size());
    const std::span<T> row = as_reals<T>(workspace, db_slots, filters_);
    const std::span<Complex<T>> dct_ws = workspace.subspan(db_slots + (filters_ + 1) / 2, dct_.workspace_size());
    std::copy(energies.begin(), energies.end(), db.begin());
    power_to_db<T>(db, 1.0, 1e-10, top_db_);
    for (std::size_t t = 0; t < frames; ++t) {
        dct_.forward(db.subspan(t * filters_, filters_), row, Normalization::ortho, dct_ws);
        std::copy_n(row.begin(), n_coefficients_, out.begin() + static_cast<std::ptrdiff_t>(t * n_coefficients_));
    }
}

template <Real T>
std::vector<T> cepstral_coefficients(std::span<const T> energies, std::size_t filters, std::size_t n_coefficients,
                                     double top_db) {
    require(filters >= 1 && energies.size() % filters == 0, "cepstral_coefficients: energies must be frames x filters");
    const CepstralPlan<T> plan(filters, n_coefficients, top_db);
    const std::size_t frames = energies.size() / filters;
    std::vector<T> out(frames * n_coefficients);
    AlignedVector<Complex<T>> workspace(plan.workspace_size(frames));
    plan.execute(energies, out, workspace);
    return out;
}

// ---------------------------------------------------------------- spectral features

template <Real T>
std::vector<T> spectral_centroid(std::span<const T> s, std::size_t bins, double sample_rate, std::size_t n_fft) {
    require(bins >= 1 && s.size() % bins == 0, "spectral_centroid: shape");
    // Phase 9.1 audit, L19: n_fft = 0 gave NaN; a wrong n_fft or rate wrong Hz.
    require(n_fft >= 1 && bins == n_fft / 2 + 1, "spectral_centroid: bins must equal n_fft/2 + 1");
    require(sample_rate > 0.0 && std::isfinite(sample_rate), "spectral_centroid: sample rate must be positive and finite");
    std::vector<T> out(s.size() / bins);
    for (std::size_t t = 0; t < out.size(); ++t) {
        double num = 0, den = 0;
        for (std::size_t k = 0; k < bins; ++k) {
            const double v = s[t * bins + k];
            num += v * static_cast<double>(k) * sample_rate / static_cast<double>(n_fft);
            den += v;
        }
        // 0 for a silent frame (librosa's convention); NaN input propagates
        // (den > 0 is false for NaN and returned 0, Phase 9.2).
        out[t] = static_cast<T>(std::isnan(den) || std::isnan(num) ? std::numeric_limits<double>::quiet_NaN()
                                : den > 0                          ? num / den
                                                                   : 0.0);
    }
    return out;
}

template <Real T>
std::vector<T> spectral_rolloff(std::span<const T> s, std::size_t bins, double sample_rate, std::size_t n_fft,
                                double fraction) {
    require(bins >= 1 && s.size() % bins == 0, "spectral_rolloff: shape");
    require(n_fft >= 1 && bins == n_fft / 2 + 1, "spectral_rolloff: bins must equal n_fft/2 + 1");  // L19
    require(sample_rate > 0.0 && std::isfinite(sample_rate), "spectral_rolloff: sample rate must be positive and finite");
    require(fraction > 0.0 && fraction < 1.0, "spectral_rolloff: fraction must be in (0, 1)");
    std::vector<T> out(s.size() / bins);
    for (std::size_t t = 0; t < out.size(); ++t) {
        double total = 0;
        for (std::size_t k = 0; k < bins; ++k) total += s[t * bins + k];
        if (!std::isfinite(total)) {  // NaN never stopped the scan: Nyquist was reported (Phase 9.2)
            out[t] = std::numeric_limits<T>::quiet_NaN();
            continue;
        }
        double acc = 0;
        std::size_t k = 0;
        for (; k < bins; ++k) {
            acc += s[t * bins + k];
            if (acc >= fraction * total) break;
        }
        out[t] = static_cast<T>(static_cast<double>(std::min(k, bins - 1)) * sample_rate / static_cast<double>(n_fft));
    }
    return out;
}

template <Real T>
std::vector<T> spectral_flux(std::span<const T> s, std::size_t bins) {
    require(bins >= 1 && s.size() % bins == 0, "spectral_flux: shape");
    std::vector<T> out(s.size() / bins, T{0});
    for (std::size_t t = 1; t < out.size(); ++t) {
        double acc = 0;
        for (std::size_t k = 0; k < bins; ++k) {
            const double d = static_cast<double>(s[t * bins + k]) - s[(t - 1) * bins + k];
            acc += std::isnan(d) ? d : std::max(0.0, d);  // max(0, NaN) is 0: NaN was hidden (Phase 9.2)
        }
        out[t] = static_cast<T>(acc);
    }
    return out;
}

template <Real T>
std::vector<T> spectral_entropy(std::span<const T> s, std::size_t bins) {
    require(bins >= 2 && s.size() % bins == 0, "spectral_entropy: shape (at least 2 bins)");
    std::vector<T> out(s.size() / bins);
    for (std::size_t t = 0; t < out.size(); ++t) {
        // p_k = (s_k / m)^2 / sum_j (s_j / m)^2 with m = max |s_j|: the same
        // distribution, without the overflow or underflow of s^2 that made
        // the entropy 0 for magnitudes scaled by 1e160 or 1e-170 (Phase 9.2).
        double m = 0;
        bool nan = false;
        for (std::size_t k = 0; k < bins; ++k) {
            const double a = std::abs(static_cast<double>(s[t * bins + k]));
            nan = nan || std::isnan(a);
            m = std::max(m, a);
        }
        if (nan || std::isinf(m)) {
            out[t] = std::numeric_limits<T>::quiet_NaN();
            continue;
        }
        double total = 0;
        if (m > 0) {
            for (std::size_t k = 0; k < bins; ++k) {
                const double q = static_cast<double>(s[t * bins + k]) / m;
                total += q * q;
            }
        }
        double h = 0;  // a silent frame: 0 by convention
        if (total > 0) {
            for (std::size_t k = 0; k < bins; ++k) {
                const double q = static_cast<double>(s[t * bins + k]) / m;
                const double p = q * q / total;
                if (p > 0) h -= p * std::log(p);
            }
        }
        out[t] = static_cast<T>(h / std::log(static_cast<double>(bins)));
    }
    return out;
}

template <Real T>
std::vector<T> spectral_flatness(std::span<const T> s, std::size_t bins) {
    require(bins >= 1 && s.size() % bins == 0, "spectral_flatness: shape");
    std::vector<T> out(s.size() / bins);
    std::vector<double> log_powers;
    for (std::size_t t = 0; t < out.size(); ++t) {
        // Power p = max(1e-10, s^2) (librosa's amin floor, which by design
        // makes very quiet frames flat), in the log domain: log p = 2 log|s|
        // does not overflow, and the arithmetic mean is a log-sum-exp. The
        // sum of p overflowed for magnitudes near 1e160 (NaN), and a NaN
        // input was replaced by the floor (Phase 9.2).
        constexpr double log_amin = -23.025850929940457;  // log(1e-10)
        double log_sum = 0, log_max = -std::numeric_limits<double>::infinity();
        bool nan = false;
        std::vector<double>& lp = log_powers;
        lp.resize(bins);
        for (std::size_t k = 0; k < bins; ++k) {
            const double a = std::abs(static_cast<double>(s[t * bins + k]));
            nan = nan || std::isnan(a);
            lp[k] = a > 0 ? std::max(log_amin, 2.0 * std::log(a)) : log_amin;
            log_sum += lp[k];
            log_max = std::max(log_max, lp[k]);
        }
        if (nan || std::isinf(log_max)) {
            out[t] = std::numeric_limits<T>::quiet_NaN();
            continue;
        }
        double scaled = 0;  // sum exp(lp - log_max), in [1, bins]
        for (std::size_t k = 0; k < bins; ++k) scaled += std::exp(lp[k] - log_max);
        const double log_arith = log_max + std::log(scaled / static_cast<double>(bins));
        out[t] = static_cast<T>(std::exp(log_sum / static_cast<double>(bins) - log_arith));
    }
    return out;
}

template <Real T>
std::vector<T> autocorrelation(std::span<const T> x, AutocorrelationScaling scaling) {
    const std::size_t n = x.size();
    require(n >= 1, "autocorrelation: input is empty");
    // Power of two >= 2N - 1: no circular wrap, and the radix-2 kernels
    // (faster than the shorter smooth lengths, Phase 5 report §3).
    const std::size_t len = std::max<std::size_t>(2, std::bit_ceil(2 * n - 1));
    const RealFftPlan<T> plan(len);
    AlignedVector<T> buf(len, T{0});
    std::copy(x.begin(), x.end(), buf.begin());
    AlignedVector<Complex<T>> spec(plan.spectrum_size());
    plan.forward(buf, spec);
    for (auto& z : spec) z = {z.real() * z.real() + z.imag() * z.imag(), T{0}};  // |X|^2
    plan.inverse(spec, buf);
    std::vector<T> r(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(n));
    for (std::size_t k = 0; k < n; ++k) {
        if (scaling == AutocorrelationScaling::biased) r[k] /= static_cast<T>(n);
        if (scaling == AutocorrelationScaling::unbiased) r[k] /= static_cast<T>(n - k);
    }
    return r;
}

// ---------------------------------------------------------------- YIN and VAD

PitchTrack yin(std::span<const double> x, double fs, double fmin, double fmax, std::size_t frame_length,
               std::size_t hop, double threshold) {
    require(std::isfinite(fs) && fs > 0 && fmin > 0 && fmax > fmin && fmax <= fs / 2, "yin: need 0 < fmin < fmax <= fs/2, fs finite");
    require(hop >= 1, "yin: hop must be positive");
    // NaN or <= 0 made every frame unvoiced silently (Phase 9.2).
    require(threshold > 0.0 && threshold <= 1.0, "yin: threshold must be in (0, 1]");
    // The lag range is checked in floating point before it is converted:
    // fs/fmin beyond the size_t range (fmin = 1e-16) made the conversion
    // undefined; GCC and Clang gave 0 and the search read past the difference
    // function (Phase 9.8, SC-001).
    const double lag_min = std::floor(fs / fmax);
    const double lag_max = std::ceil(fs / fmin);
    require(lag_min >= 1.0 && std::isfinite(lag_max) && lag_max + 2.0 < static_cast<double>(frame_length),
            "yin: frame_length must exceed fs/fmin + 2");
    const auto tau_min = static_cast<std::size_t>(lag_min);
    const auto tau_max = static_cast<std::size_t>(lag_max);
    const std::size_t w = frame_length - tau_max - 1;  // integration window
    PitchTrack track;
    if (x.size() < frame_length) return track;
    const std::size_t frames = 1 + (x.size() - frame_length) / hop;
    std::vector<double> d(tau_max + 2), dn(tau_max + 2), scaled;
    for (std::size_t t = 0; t < frames; ++t) {
        const double* f = x.data() + t * hop;
        // d(tau) sums squares: it overflowed for amplitudes near 1e155 and
        // lost everything below about 1e-160, so such frames came out
        // unvoiced. d' is invariant under scaling, so frames whose peak lies
        // outside [1e-100, 1e100] are scaled by a power of two (exact) first
        // (Phase 9.2). Other frames are computed exactly as before.
        {
            double peak = 0;
            for (std::size_t j = 0; j < frame_length; ++j) peak = std::max(peak, std::abs(f[j]));
            if (std::isfinite(peak) && peak > 0 && (peak > 1e100 || peak < 1e-100)) {
                const int e = std::ilogb(peak);
                scaled.resize(frame_length);
                for (std::size_t j = 0; j < frame_length; ++j) scaled[j] = std::ldexp(f[j], -e);
                f = scaled.data();
            }
        }
        // Difference function d(tau) = sum_j (x_j - x_{j+tau})^2 over the window.
        for (std::size_t tau = 0; tau <= tau_max + 1; ++tau) {
            double acc = 0;
            for (std::size_t j = 0; j < w; ++j) {
                const double e = f[j] - f[j + tau];
                acc += e * e;
            }
            d[tau] = acc;
        }
        // Cumulative mean normalised difference d'(tau) = d(tau) tau / sum_{1..tau} d.
        dn[0] = 1.0;
        double running = 0;
        for (std::size_t tau = 1; tau <= tau_max + 1; ++tau) {
            running += d[tau];
            dn[tau] = running > 0 ? d[tau] * static_cast<double>(tau) / running : 1.0;
        }
        // First dip below the threshold, followed to its local minimum; else the global minimum.
        std::size_t best = tau_min;
        bool voiced = false;
        for (std::size_t tau = tau_min; tau <= tau_max; ++tau) {
            if (dn[tau] < threshold) {
                while (tau + 1 <= tau_max && dn[tau + 1] < dn[tau]) ++tau;
                best = tau;
                voiced = true;
                break;
            }
        }
        if (!voiced) {
            for (std::size_t tau = tau_min; tau <= tau_max; ++tau) if (dn[tau] < dn[best]) best = tau;
        }
        // Parabolic interpolation of d' around the chosen lag. d' is computed
        // for 1..tau_max+1, so the neighbours exist also at the ends of the
        // search range (dn[0] is a convention, not a value of d'). Before the
        // audit the ends were not interpolated and the estimate locked to
        // fs/tau_min or fs/tau_max (up to 3 % error near fmax).
        double shift = 0;
        if (best >= 2 && best <= tau_max) {
            const double a = dn[best - 1], b = dn[best], c = dn[best + 1];
            const double den = a - 2 * b + c;
            if (den > 0) shift = std::clamp(0.5 * (a - c) / den, -0.5, 0.5);
        }
        track.aperiodicity.push_back(dn[best]);
        // A vertex beyond the searched lags means a period outside the range:
        // f0 above fmax (1046 Hz was reported as 1048.9 Hz with fmax = 1000,
        // and became an octave error above about 1080 Hz) or below fmin. Such
        // frames are unvoiced (Phase 9.1 audit, L20).
        const double f0 = fs / (static_cast<double>(best) + shift);
        const bool in_range = f0 >= fmin && f0 <= fmax;
        track.f0.push_back(voiced && in_range ? f0 : std::numeric_limits<double>::quiet_NaN());
    }
    return track;
}

std::vector<bool> voice_activity(std::span<const double> x, std::size_t frame_length, std::size_t hop,
                                 double threshold_db, double floor_percentile, std::size_t hangover) {
    require(frame_length >= 1 && hop >= 1, "voice_activity: frame length and hop must be positive");
    require(floor_percentile >= 0.0 && floor_percentile <= 1.0, "voice_activity: percentile must be in [0, 1]");
    require(std::isfinite(threshold_db), "voice_activity: threshold_db must be finite");  // Phase 9.2
    if (x.size() < frame_length) return {};
    // Non-finite samples would make the sort below undefined behaviour.
    require(std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); }),
            "voice_activity: input must be finite");
    const std::size_t frames = 1 + (x.size() - frame_length) / hop;
    std::vector<double> db(frames);
    for (std::size_t t = 0; t < frames; ++t) {
        double e = 0;
        for (std::size_t j = 0; j < frame_length; ++j) e += x[t * hop + j] * x[t * hop + j];
        db[t] = 10.0 * std::log10(e / static_cast<double>(frame_length) + 1e-20);
    }
    std::vector<double> sorted = db;
    std::sort(sorted.begin(), sorted.end());
    const double floor = sorted[static_cast<std::size_t>(floor_percentile * static_cast<double>(frames - 1))];
    std::vector<bool> active(frames, false);
    std::size_t remaining = 0;
    for (std::size_t t = 0; t < frames; ++t) {
        if (db[t] > floor + threshold_db) {
            active[t] = true;
            remaining = hangover;
        } else if (remaining > 0) {
            active[t] = true;
            --remaining;
        }
    }
    return active;
}

#define MDDSP_INSTANTIATE_AUDIO(T)                                                                               \
    template void power_to_db<T>(std::span<T>, double, double, double);                                            \
    template std::vector<T> spectrogram<T>(std::span<const T>, const SpectrogramOptions&, std::span<const double>, \
                                           std::size_t);                                                           \
    template std::vector<T> cepstral_coefficients<T>(std::span<const T>, std::size_t, std::size_t, double);        \
    template class SpectrogramPlan<T>;                                                                             \
    template class CepstralPlan<T>;                                                                                \
    template std::vector<T> spectral_centroid<T>(std::span<const T>, std::size_t, double, std::size_t);            \
    template std::vector<T> spectral_rolloff<T>(std::span<const T>, std::size_t, double, std::size_t, double);     \
    template std::vector<T> spectral_flux<T>(std::span<const T>, std::size_t);                                     \
    template std::vector<T> spectral_entropy<T>(std::span<const T>, std::size_t);                                  \
    template std::vector<T> spectral_flatness<T>(std::span<const T>, std::size_t);                                 \
    template std::vector<T> autocorrelation<T>(std::span<const T>, AutocorrelationScaling);

MDDSP_INSTANTIATE_AUDIO(float)
MDDSP_INSTANTIATE_AUDIO(double)
#undef MDDSP_INSTANTIATE_AUDIO

}  // namespace mddsp::audio
