#pragma once

#include <span>

#include "mddsp/core/types.hpp"

namespace mddsp {

/// Discrete Fourier transform by direct summation.
///
///   out[k] = scale * sum_{n=0}^{N-1} in[n] * exp(-+2*pi*i*n*k/N)
///
/// Works for every N >= 1 and costs O(N^2) operations. It is the reference
/// against which the fast algorithms are checked, not a production path. The
/// factor exp(-2*pi*i*n*k/N) is taken from a table of the N roots of unity at
/// index (n*k mod N), so no angle larger than 2*pi is ever rounded.
///
/// Allocates a table of N complex values per call.
///
/// Throws std::invalid_argument if the spans are empty, differ in size, or
/// overlap.
template <Real T>
void dft(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
         Normalization norm = Normalization::backward);

}  // namespace mddsp
