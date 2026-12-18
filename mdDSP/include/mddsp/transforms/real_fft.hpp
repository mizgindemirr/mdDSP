#pragma once

#include <cstddef>
#include <span>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/core/types.hpp"
#include "mddsp/transforms/fft.hpp"

namespace mddsp {

/// FFT of real input, for any size N >= 1.
///
/// A real signal has a conjugate-symmetric spectrum, X[N-k] = conj(X[k]), so
/// only the floor(N/2) + 1 bins 0..floor(N/2) are computed and stored. For even
/// N the transform packs the even and odd samples into one complex signal of
/// length N/2, applies a complex FFT of that length, and separates the two
/// half-spectra with one pass of twiddle multiplications: about half the work
/// of a complex FFT of length N (docs/mathematics/real-fft.md). Odd N uses a
/// complex FFT of length N in the workspace.
///
/// Execution is const and thread-safe, and allocation-free when
/// workspace_size() is 0 or a workspace is passed in (as for FftPlan).
template <Real T>
class RealFftPlan {
public:
    explicit RealFftPlan(std::size_t size);

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    /// Number of complex bins: size() / 2 + 1.
    [[nodiscard]] std::size_t spectrum_size() const noexcept { return size_ / 2 + 1; }
    /// Complex values of scratch memory needed (0 for even sizes whose half
    /// transform is radix-2 or mixed radix).
    [[nodiscard]] std::size_t workspace_size() const noexcept;

    /// Spectrum bins 0..N/2 of real input `in` (N samples) into `out`
    /// (N/2 + 1 bins). `in` may be the first N reals of `out` viewed as real
    /// numbers (in-place mode); any other overlap is rejected.
    void forward(std::span<const T> in, std::span<Complex<T>> out,
                 Normalization norm = Normalization::backward) const;
    void forward(std::span<const T> in, std::span<Complex<T>> out, Normalization norm,
                 std::span<Complex<T>> workspace) const;

    /// Real signal of N samples from spectrum bins 0..N/2. The imaginary parts
    /// of bin 0 and bin N/2, which must be zero for a real signal, are ignored.
    void inverse(std::span<const Complex<T>> in, std::span<T> out,
                 Normalization norm = Normalization::backward) const;
    void inverse(std::span<const Complex<T>> in, std::span<T> out, Normalization norm,
                 std::span<Complex<T>> workspace) const;

private:
    std::size_t size_;
    /// Even sizes: plan of size N/2. Odd sizes: plan of size N.
    FftPlan<T> half_;
    /// Even sizes: exp(-2*pi*i*k/N) for k in [0, N/4].
    AlignedVector<Complex<T>> twiddles_;
};

}  // namespace mddsp
