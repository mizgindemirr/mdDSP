#pragma once

#include <cstddef>
#include <span>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/core/types.hpp"
#include "mddsp/transforms/real_fft.hpp"

namespace mddsp {

/// Short-time Fourier transform of real signals and its least-squares inverse.
///
/// Frame t covers samples [t*H, t*H + N) of the input, where N is the window
/// length (also the FFT size) and H the hop. Each frame is multiplied by the
/// window and transformed with a real FFT, giving floor(N/2) + 1 bins:
///   S[t, k] = sum_n w[n] x[t*H + n] exp(-2*pi*i*k*n/N).
/// No padding is applied: a signal of length L >= N has 1 + (L - N)/H frames
/// (integer division), and samples after the last full frame are not analysed.
/// Callers who want centred frames pad the signal themselves.
///
/// The inverse is the weighted overlap-add of Griffin & Lim (1984), which is
/// the least-squares signal for a given (possibly modified) STFT:
///   x[n] = sum_t w[n - tH] y_t[n - tH] / sum_t w[n - tH]^2,  y_t = IRFFT(S[t]).
/// It reconstructs the input exactly (up to rounding) wherever the denominator
/// exceeds nola_threshold times its largest value; samples below that (at
/// most the few under the extreme window tails at the signal ends, when NOLA
/// holds) are set to 0. The window/hop pair must satisfy the NOLA condition
/// for reconstruction away from the signal ends.
/// Relative floor on the overlap-added window energy sum_t w[n - tH]^2 below
/// which a sample counts as not covered (as SciPy's absolute 1e-10, made
/// relative to the largest sum). Used by Stft::synthesize and satisfies_nola.
inline constexpr double nola_threshold = 1e-10;

template <Real T>
class Stft {
public:
    /// Throws std::invalid_argument unless the window is non-empty and
    /// 1 <= hop <= window.size().
    Stft(std::span<const T> window, std::size_t hop);

    [[nodiscard]] std::size_t frame_size() const noexcept { return window_.size(); }
    [[nodiscard]] std::size_t hop() const noexcept { return hop_; }
    [[nodiscard]] std::size_t bins() const noexcept { return frame_size() / 2 + 1; }
    /// Frames produced for a signal of `signal_length` samples (0 if shorter
    /// than one frame).
    [[nodiscard]] std::size_t frame_count(std::size_t signal_length) const noexcept;
    /// Length of the signal synthesised from `frames` frames: (frames-1)*H + N.
    [[nodiscard]] std::size_t signal_length(std::size_t frames) const noexcept;

    /// Writes frame_count(x.size()) rows of bins() values, row-major (one row
    /// per frame). Allocation-free when the real FFT of the frame size needs
    /// no workspace (RealFftPlan::workspace_size() == 0). Otherwise (odd frame
    /// sizes above 1, or an even size whose half length needs Bluestein, i.e.
    /// a prime factor above 13) one workspace is allocated per call.
    void analyze(std::span<const T> x, std::span<Complex<T>> out) const;

    /// Least-squares inverse of `frames` rows of bins() values into
    /// signal_length(frames) samples. Samples whose window-energy denominator
    /// is at most nola_threshold times its largest value (e.g. under a
    /// zero-valued window end, or the extreme tail of a Hann window) cannot
    /// be recovered usefully and are set to 0. Allocates on every call: a
    /// frame of N values, the real FFT's workspace (if any) and a
    /// denominator of L values.
    void synthesize(std::span<const Complex<T>> spectra, std::span<T> out) const;

private:
    AlignedVector<T> window_;
    std::size_t hop_;
    RealFftPlan<T> plan_;
};

/// Constant overlap-add: sum_t w[n - tH] is the same for every n (relative
/// deviation at most `tolerance`). Under COLA, overlap-adding the windowed
/// frames reproduces the signal times a constant.
template <Real T>
bool satisfies_cola(std::span<const T> window, std::size_t hop, double tolerance);

/// Nonzero overlap-add: sum_t w[n - tH]^2 > nola_threshold * max_n (same sum)
/// for every n. Necessary and sufficient for the least-squares inverse to
/// recover every sample covered by complete overlap.
template <Real T>
bool satisfies_nola(std::span<const T> window, std::size_t hop);

}  // namespace mddsp
