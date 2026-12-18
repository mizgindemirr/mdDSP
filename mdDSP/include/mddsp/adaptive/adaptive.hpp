#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "mddsp/core/types.hpp"

namespace mddsp::adaptive {

// Adaptive FIR filters: given an input x and a desired signal d, each step
// computes y = w^T x_n (x_n = [x[n], x[n-1], ..., x[n-K+1]]), the error
// e = d - y, and updates the weights. They are streaming objects like the
// other filters (state across calls, allocation-free process(), block-invariant).
// Adaptive noise cancellation and acoustic echo cancellation are
// configurations of these filters (docs/mathematics/adaptive-filters.md).

/// Least mean squares (Widrow-Hoff): w += mu e x_n. Converges in the mean for
/// 0 < mu < 2 / (K * input power).
template <Real T>
class LmsFilter {
public:
    LmsFilter(std::size_t taps, double step);
    void process(std::span<const T> x, std::span<const T> d, std::span<T> y, std::span<T> e);
    [[nodiscard]] std::span<const T> weights() const noexcept { return w_; }
    void reset() noexcept;

private:
    std::vector<T> w_, line_;
    std::size_t pos_ = 0;
    T mu_;
};

/// Normalised LMS: w += mu e x_n / (eps + ||x_n||^2); stable for 0 < mu < 2
/// independently of the input power.
template <Real T>
class NlmsFilter {
public:
    NlmsFilter(std::size_t taps, double step, double regularization = 1e-6);
    void process(std::span<const T> x, std::span<const T> d, std::span<T> y, std::span<T> e);
    [[nodiscard]] std::span<const T> weights() const noexcept { return w_; }
    void reset() noexcept;

private:
    std::vector<T> w_, line_;
    std::size_t pos_ = 0;
    T mu_, eps_;
};

/// Recursive least squares with forgetting factor lambda: minimises
/// sum_m lambda^(n-m) e_m^2 exactly at every step. O(K^2) per sample.
/// P starts at I/delta. The inverse-correlation matrix is kept symmetric.
///
/// With lambda < 1, every update divides P by lambda, so in directions the
/// input does not excite (silence, a pure tone) P grows as lambda^-n until it
/// overflows ("estimator windup"). P's trace is therefore bounded; when an
/// update exceeds the bound, P is scaled back to it. The bound is
///   1e6 * K / min(delta, E_peak),
/// where E_n = lambda E_{n-1} + x_n^2 is the exponentially weighted input
/// energy and E_peak its largest value since reset() (delta alone before any
/// non-zero input), and it never exceeds sqrt(max<T>) / K. In steady state
/// trace(P) is about K / E_n, so for a stationary input of any level the
/// bound stays a factor 1e6 above it and the filter is exact RLS. The bound
/// acts only when E_n falls below min(delta, E_peak) / 1e6: excitation
/// missing for about 14 / (1 - lambda) samples, or an input more than 60 dB
/// below both delta and its loudest stretch. (Until the Phase 9.1 audit, H3,
/// the bound was 1e6 * K / delta alone, which stopped convergence for inputs
/// with an RMS below about sqrt((1 - lambda) delta) * 1e-3.)
template <Real T>
class RlsFilter {
public:
    RlsFilter(std::size_t taps, double forgetting = 0.999, double delta = 1e-2);
    void process(std::span<const T> x, std::span<const T> d, std::span<T> y, std::span<T> e);
    [[nodiscard]] std::span<const T> weights() const noexcept { return w_; }
    void reset() noexcept;

private:
    std::size_t k_;
    std::vector<T> w_, line_, p_, px_, gain_;
    std::size_t pos_ = 0;
    T lambda_, delta_;
    double energy_ = 0, peak_energy_ = 0;  // weighted input energy E_n, max_n E_n
};

/// Linear Kalman filter (double precision, small dense matrices, row-major):
///   x_k = F x_{k-1} + w,  w ~ N(0, Q);   z_k = H x_k + v,  v ~ N(0, R).
/// predict() propagates the state and covariance; update(z) applies a
/// measurement with the Joseph-form covariance update, which keeps P
/// symmetric positive semi-definite under rounding.
class KalmanFilter {
public:
    KalmanFilter(std::size_t states, std::size_t measurements);

    /// May be assigned freely; predict() and update() throw
    /// std::invalid_argument if any has the wrong size, a non-finite value,
    /// or is not a covariance where one is required: Q, R and P must be
    /// symmetric (relative tolerance 1e-9) with non-negative diagonals; the
    /// innovation covariance H P H^T + R must be positive definite (update()
    /// checks it during the Cholesky factorisation).
    std::vector<double> F, H, Q, R;  // n x n, m x n, n x n, m x m
    std::vector<double> x, P;        // n, n x n

    void predict();
    /// Returns the innovation z - H x (before the update). z must be finite.
    std::vector<double> update(std::span<const double> z);
    /// Restores the state of a new filter, x = 0 and P = I; F, H, Q and R
    /// are kept.
    void reset();

private:
    void check_sizes(const char* where) const;
    std::size_t n_, m_;
};

/// Levinson-Durbin solution of the Toeplitz system with autocorrelation r:
/// the prediction-error filter a (a[0] = 1, length order+1), the reflection
/// coefficients k (length order) and the final prediction-error power.
struct LevinsonResult {
    std::vector<double> a, reflection;
    double error = 0;
};
LevinsonResult levinson_durbin(std::span<const double> r, std::size_t order);

/// FIR Wiener filter of `taps` coefficients estimating d from x: solves the
/// normal equations R w = p with biased auto- and cross-correlation estimates
/// (R Toeplitz) by a Levinson-type recursion.
std::vector<double> wiener_fir(std::span<const double> x, std::span<const double> d, std::size_t taps);

/// Linear-prediction coefficients of `order` from the biased autocorrelation
/// (autocorrelation method): x[n] ~ -sum_{k=1..order} a[k] x[n-k].
LevinsonResult lpc(std::span<const double> x, std::size_t order);

}  // namespace mddsp::adaptive
