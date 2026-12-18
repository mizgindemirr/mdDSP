#pragma once

#include <cstddef>
#include <span>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/core/types.hpp"
#include "mddsp/transforms/real_fft.hpp"

namespace mddsp {

/// Discrete cosine transform of type II and its inverse (type III), any N.
///
///   forward:  X[k] = 2 sum_n x[n] cos(pi k (2n+1) / (2N))        (scipy.fft.dct, type 2)
///   inverse:  the exact inverse of `forward` (scipy.fft.idct, type 2)
///
/// With Normalization::ortho both are scaled to be orthonormal (X[0] by
/// sqrt(1/(4N)), the others by sqrt(1/(2N))), as norm="ortho" in SciPy;
/// `backward` is SciPy's default. `forward` normalisation is not offered.
///
/// Computed through one real FFT of length N (Makhoul 1980): the input is
/// reordered as v = (x0, x2, x4, ..., x5, x3, x1), and X[k] = 2 Re(e^{-i pi k/2N} V[k]).
/// The forward transform without a workspace allocates one buffer per call;
/// with a caller workspace of workspace_size() complex values it allocates
/// nothing. Both give identical results.
template <Real T>
class DctPlan {
public:
    explicit DctPlan(std::size_t size);

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    /// Complex values of scratch memory used by forward(): N/2+1 spectrum
    /// bins, N reals (stored in ceil(N/2) complex slots) and the real FFT's
    /// own workspace.
    [[nodiscard]] std::size_t workspace_size() const noexcept;

    void forward(std::span<const T> in, std::span<T> out, Normalization norm = Normalization::backward) const;
    /// Allocation-free; `workspace` must not overlap `in` or `out`.
    void forward(std::span<const T> in, std::span<T> out, Normalization norm, std::span<Complex<T>> workspace) const;
    void inverse(std::span<const T> in, std::span<T> out, Normalization norm = Normalization::backward) const;

private:
    std::size_t size_;
    RealFftPlan<T> plan_;
    /// exp(-i pi k / (2N)) for k in [0, N).
    AlignedVector<Complex<T>> twiddles_;
};

/// Analytic signal x + i H{x} by the FFT, as scipy.signal.hilbert: the
/// negative-frequency half of the spectrum is set to zero and the positive
/// half doubled (DC and, for even N, Nyquist kept). The imaginary part is the
/// discrete Hilbert transform of x. Any N >= 1; allocates.
template <Real T>
void analytic_signal(std::span<const T> x, std::span<Complex<T>> out);

/// Same, reusing `plan` (size x.size()): no plan construction per call.
template <Real T>
void analytic_signal(std::span<const T> x, std::span<Complex<T>> out, const FftPlan<T>& plan);

/// One DFT coefficient sum_n x[n] exp(-2 pi i f n / fs) by the Goertzel
/// recursion s[n] = x[n] + 2 cos(w) s[n-1] - s[n-2], with w = 2 pi f / fs (any
/// real frequency, not only bin centres). O(N) operations and O(1) memory per
/// frequency. Its worst-case rounding error grows like N^3 u for the lowest bin
/// near f = 0 and f = fs/2 (observed: about N^2 u)
/// (docs/mathematics/dct-hilbert-goertzel.md); use the FFT for many bins.
template <Real T>
Complex<T> goertzel(std::span<const T> x, double frequency, double sample_rate);

}  // namespace mddsp
