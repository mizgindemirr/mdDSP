#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "mddsp/core/types.hpp"
#include "mddsp/transforms/dct.hpp"
#include "mddsp/transforms/stft.hpp"

namespace mddsp::audio {

// Conventions follow librosa's documented definitions (docs/mathematics/
// audio-features.md): Slaney mel scale and area-normalised filters by default,
// power spectrogram, dB with ref 1 / amin 1e-10 / top_db 80, orthonormal DCT-II.
// Feature matrices are row-major with one row per frame (the transpose of
// librosa's layout).

enum class MelScale { htk, slaney };

double hz_to_mel(double hz, MelScale scale);
double mel_to_hz(double mel, MelScale scale);

/// Triangular filters on the rfft bins of an n_fft-point transform:
/// n_filters rows of n_fft/2 + 1 weights (row-major). Edges are n_filters + 2
/// points equally spaced on the mel scale (`mel_filterbank`) or in Hz
/// (`linear_filterbank`) between fmin and fmax. With `area_normalize`, each
/// filter is scaled by 2 / (upper edge - lower edge) (librosa norm="slaney").
std::vector<double> mel_filterbank(double sample_rate, std::size_t n_fft, std::size_t n_mels, double fmin,
                                   double fmax, MelScale scale, bool area_normalize);
std::vector<double> linear_filterbank(double sample_rate, std::size_t n_fft, std::size_t n_filters, double fmin,
                                      double fmax, bool area_normalize);

/// 10 log10(max(amin, S)) - 10 log10(max(amin, ref)), then floored at
/// (maximum - top_db) over the whole array; top_db = infinity disables the floor,
/// negative values are rejected, NaN inputs stay NaN. In place.
template <Real T>
void power_to_db(std::span<T> s, double ref = 1.0, double amin = 1e-10, double top_db = 80.0);

struct SpectrogramOptions {
    std::size_t n_fft = 2048;
    std::size_t hop = 512;
    /// Pad n_fft/2 samples on both sides (zeros) so frame t is centred on t*hop.
    bool center = true;
    /// Exponent applied to the magnitude: 2 = power, 1 = magnitude.
    double power = 2.0;
};

/// Number of frames for a signal of `length` samples. Throws
/// std::invalid_argument if options.n_fft or options.hop is 0.
std::size_t frame_count(std::size_t length, const SpectrogramOptions& options);

/// |STFT|^power with a periodic Hann window of n_fft samples, frames x
/// (n_fft/2 + 1), then optionally multiplied by `filterbank` (rows x bins)
/// giving frames x rows. Allocates its result.
template <Real T>
std::vector<T> spectrogram(std::span<const T> x, const SpectrogramOptions& options,
                           std::span<const double> filterbank = {}, std::size_t filters = 0);

/// Plan form of spectrogram() (ADR-0003): the window, the STFT plan, a copy
/// of the filter bank and the non-zero span of every filter are prepared
/// once. execute() writes output_size(x.size()) values and allocates nothing
/// when given a workspace of workspace_size(x.size()) complex values (unless
/// n_fft needs a Bluestein FFT, prime factors above 13). The result is
/// identical to spectrogram(). const and thread-safe: one plan may serve
/// many threads, each with its own workspace.
template <Real T>
class SpectrogramPlan {
public:
    SpectrogramPlan(const SpectrogramOptions& options, std::span<const double> filterbank = {}, std::size_t filters = 0);

    /// Values per frame: the number of filters, or n_fft/2 + 1 without a bank.
    [[nodiscard]] std::size_t width() const noexcept { return filters_ > 0 ? filters_ : options_.n_fft / 2 + 1; }
    [[nodiscard]] std::size_t output_size(std::size_t length) const noexcept;
    [[nodiscard]] std::size_t workspace_size(std::size_t length) const noexcept;
    /// `workspace` must not overlap `x` or `out`.
    void execute(std::span<const T> x, std::span<T> out, std::span<Complex<T>> workspace) const;

private:
    static const SpectrogramOptions& validated(const SpectrogramOptions& o);
    SpectrogramOptions options_;
    std::size_t filters_;
    Stft<T> stft_;
    std::vector<double> bank_;
    std::vector<std::size_t> first_, last_;
};

/// Plan form of cepstral_coefficients(): the DCT plan is built once and
/// execute() allocates nothing with a workspace of workspace_size(frames)
/// complex values. Identical results; const and thread-safe.
template <Real T>
class CepstralPlan {
public:
    CepstralPlan(std::size_t filters, std::size_t n_coefficients, double top_db = 80.0);

    [[nodiscard]] std::size_t filters() const noexcept { return filters_; }
    [[nodiscard]] std::size_t n_coefficients() const noexcept { return n_coefficients_; }
    [[nodiscard]] std::size_t workspace_size(std::size_t frames) const noexcept;
    /// energies: frames x filters; out: frames x n_coefficients.
    void execute(std::span<const T> energies, std::span<T> out, std::span<Complex<T>> workspace) const;

private:
    static std::size_t validated(std::size_t filters, std::size_t n_coefficients);
    std::size_t filters_;
    std::size_t n_coefficients_;
    double top_db_;
    DctPlan<T> dct_;
};

/// MFCC (or LFCC with a linear filter bank): orthonormal DCT-II over the
/// filter axis of power_to_db(filter-bank energies), first n_coefficients.
/// `energies` is frames x filters; the result is frames x n_coefficients.
template <Real T>
std::vector<T> cepstral_coefficients(std::span<const T> energies, std::size_t filters, std::size_t n_coefficients,
                                     double top_db = 80.0);

// ---------------------------------------------------------------- per-frame spectral features
// All take a magnitude spectrogram (frames x bins, bins = n_fft/2 + 1) and
// return one value per frame.

/// sum f_k S_k / sum S_k (Hz); 0 for an all-zero frame.
template <Real T>
std::vector<T> spectral_centroid(std::span<const T> magnitude, std::size_t bins, double sample_rate, std::size_t n_fft);

/// Lowest bin frequency at which the cumulative magnitude reaches
/// `fraction` of the frame total.
template <Real T>
std::vector<T> spectral_rolloff(std::span<const T> magnitude, std::size_t bins, double sample_rate, std::size_t n_fft,
                                double fraction = 0.85);

/// Half-wave rectified flux sum_k max(0, S_t,k - S_{t-1},k); 0 for frame 0.
template <Real T>
std::vector<T> spectral_flux(std::span<const T> magnitude, std::size_t bins);

/// Normalised Shannon entropy of the power distribution p_k = S_k^2 / sum S^2,
/// in [0, 1] (divided by log(bins)); 0 for an all-zero frame.
template <Real T>
std::vector<T> spectral_entropy(std::span<const T> magnitude, std::size_t bins);

/// Geometric over arithmetic mean of the power S^2 (Wiener entropy), with
/// amin 1e-10 as in librosa.
template <Real T>
std::vector<T> spectral_flatness(std::span<const T> magnitude, std::size_t bins);

/// Autocorrelation r[k] = sum_n x[n] x[n+k], k = 0..N-1, by FFT of length
/// >= 2N - 1 (no circular wrap). Divided by N if `biased`, by N - k if
/// unbiased, not at all otherwise.
enum class AutocorrelationScaling { none, biased, unbiased };
template <Real T>
std::vector<T> autocorrelation(std::span<const T> x, AutocorrelationScaling scaling = AutocorrelationScaling::none);

// ---------------------------------------------------------------- pitch and voice activity

struct PitchTrack {
    std::vector<double> f0;          // Hz, NaN where unvoiced
    std::vector<double> aperiodicity;  // minimum of the cumulative mean normalised difference
};

/// YIN fundamental-frequency estimate (de Cheveigne & Kawahara 2002) per frame
/// of `frame_length` samples taken every `hop` samples (no padding). Lags from
/// fs/fmax to fs/fmin are searched with integration window frame_length - fs/fmin.
/// A frame is voiced if the normalised difference dips below `threshold`, and
/// its interpolated f0 lies in [fmin, fmax]; an estimate outside the searched
/// range is reported unvoiced (NaN) rather than extrapolated (Phase 9.1
/// audit, L20).
PitchTrack yin(std::span<const double> x, double sample_rate, double fmin, double fmax, std::size_t frame_length,
               std::size_t hop, double threshold = 0.1);

/// Energy-based voice activity per frame: frame energy in dB is compared with
/// a noise floor (the `floor_percentile` of all frame energies) plus
/// `threshold_db`; detections are extended by `hangover` frames.
std::vector<bool> voice_activity(std::span<const double> x, std::size_t frame_length, std::size_t hop,
                                 double threshold_db = 12.0, double floor_percentile = 0.1, std::size_t hangover = 4);

}  // namespace mddsp::audio
