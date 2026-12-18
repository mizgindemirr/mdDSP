#pragma once

#include <cstddef>
#include <span>

#include "mddsp/core/types.hpp"

namespace mddsp {

enum class ConvolutionMethod {
    /// Chosen per call by a cost model calibrated on measurements
    /// (choose_convolution_method).
    automatic,
    /// Direct summation, O(Na*Nb).
    direct,
    /// Zero-padded real FFTs of a power-of-two length L >= Na+Nb-1,
    /// O(L log L).
    fft,
};

/// Full linear convolution: out[k] = sum_i a[i]*b[k-i], k = 0..Na+Nb-2.
/// `out` must have a.size() + b.size() - 1 elements and must not overlap the
/// inputs. The FFT method allocates temporary buffers.
template <Real T>
void convolve(std::span<const T> a, std::span<const T> b, std::span<T> out,
              ConvolutionMethod method = ConvolutionMethod::automatic);

/// Full cross-correlation in the convention of scipy.signal.correlate:
/// out[k] = sum_n a[n + k - (Nb-1)] * b[n], k = 0..Na+Nb-2, i.e. the
/// convolution of a with b reversed. Lag zero is at index Nb-1.
template <Real T>
void correlate(std::span<const T> a, std::span<const T> b, std::span<T> out,
               ConvolutionMethod method = ConvolutionMethod::automatic);

/// Circular convolution of two length-N sequences:
/// out[k] = sum_i a[i]*b[(k-i) mod N]. All three spans have N elements.
template <Real T>
void circular_convolve(std::span<const T> a, std::span<const T> b, std::span<T> out,
                       ConvolutionMethod method = ConvolutionMethod::automatic);

/// The method `automatic` resolves to for inputs of these lengths.
ConvolutionMethod choose_convolution_method(std::size_t na, std::size_t nb);

}  // namespace mddsp
