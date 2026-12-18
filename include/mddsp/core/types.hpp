#pragma once

#include <complex>
#include <concepts>

namespace mddsp {

/// Sample types for which mdDSP algorithms are instantiated.
template <typename T>
concept Real = std::same_as<T, float> || std::same_as<T, double>;

template <Real T>
using Complex = std::complex<T>;

enum class Direction { forward, inverse };

/// Scaling convention for a transform pair, matching NumPy's `norm` argument.
///   backward: forward unscaled, inverse scaled by 1/N (default)
///   ortho:    both scaled by 1/sqrt(N), making the transform unitary
///   forward:  forward scaled by 1/N, inverse unscaled
enum class Normalization { backward, ortho, forward };

}  // namespace mddsp
