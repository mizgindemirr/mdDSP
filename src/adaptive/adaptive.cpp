#include "mddsp/adaptive/adaptive.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstddef>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mddsp::adaptive {
namespace {

template <Real T>
bool detail_overlap(std::span<const T> a, std::span<const T> b) {
    const std::less<const T*> before;
    return !a.empty() && !b.empty() && before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

template <Real T>
void check_spans(std::span<const T> x, std::span<const T> d, std::span<T> y, std::span<T> e) {
    if (d.size() != x.size() || y.size() != x.size() || e.size() != x.size()) {
        throw std::invalid_argument("adaptive filter: x, d, y and e must have the same length");
    }
    // Sample n of y and e is written after x[n] and d[n] are read, so an output
    // may be identical to an input (in place); any other overlap read written
    // values as inputs, and y and e must be distinct (Phase 9.8, SC-006).
    const std::span<const T> yc(y.data(), y.size()), ec(e.data(), e.size());
    auto partial = [](std::span<const T> a, std::span<const T> b) {
        return a.data() != b.data() && detail_overlap(a, b);
    };
    if (partial(x, yc) || partial(d, yc) || partial(x, ec) || partial(d, ec) || (!x.empty() && detail_overlap(yc, ec))) {
        throw std::invalid_argument("adaptive filter: outputs must be disjoint from each other and either equal to or disjoint from the inputs");
    }
}

/// Pushes a sample into a doubled delay line and returns the window of the
/// last K samples, oldest first (window[K-1] is the newest).
template <Real T>
const T* push(std::vector<T>& line, std::size_t& pos, T sample) {
    const std::size_t k = line.size() / 2;
    line[pos] = sample;
    line[pos + k] = sample;
    pos = pos + 1 == k ? 0 : pos + 1;
    return line.data() + pos;
}

/// NaN or Inf input used to surface as "r[0] must be positive" or "zero
/// power" from the solver (Phase 9.1 audit, L21).
void require_finite_input(std::span<const double> v, const char* what) {
    for (const double x : v) {
        if (!std::isfinite(x)) throw std::invalid_argument(std::string(what) + " contains NaN or Inf");
    }
}

/// For data whose peak lies outside [1e-100, 1e100]: a copy scaled by
/// 2^-e (exact) into `scaled`, returning e; otherwise 0 and `scaled` empty, so
/// ordinary data is processed exactly as before.
int power_of_two_scale(std::span<const double> v, std::vector<double>& scaled) {
    double peak = 0;
    for (const double x : v) peak = std::max(peak, std::abs(x));
    if (!(peak > 0) || (peak >= 1e-100 && peak <= 1e100)) return 0;
    const int e = std::ilogb(peak);
    scaled.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) scaled[i] = std::ldexp(v[i], -e);
    return e;
}

}  // namespace

// ---------------------------------------------------------------- LMS

template <Real T>
LmsFilter<T>::LmsFilter(std::size_t taps, double step) : w_(taps, T{0}), line_(2 * taps, T{0}), mu_(static_cast<T>(step)) {
    if (taps == 0) throw std::invalid_argument("LmsFilter: at least one tap is required");
    // Finite: mu = inf was accepted (Phase 9.1 audit, L23).
    if (!(step > 0.0) || !std::isfinite(step)) throw std::invalid_argument("LmsFilter: step must be positive and finite");
    // Checked again after narrowing to T: 1e39 became inf in float (Phase 9.8, SC-004).
    if (!(mu_ > T{0}) || !std::isfinite(mu_)) throw std::invalid_argument("LmsFilter: step is not representable in this precision");
}

template <Real T>
void LmsFilter<T>::process(std::span<const T> x, std::span<const T> d, std::span<T> y, std::span<T> e) {
    check_spans<T>(x, d, y, e);
    const std::size_t k = w_.size();
    for (std::size_t n = 0; n < x.size(); ++n) {
        const T* win = push(line_, pos_, x[n]);
        T acc{0};
        for (std::size_t i = 0; i < k; ++i) acc += w_[i] * win[k - 1 - i];
        const T err = d[n] - acc;
        const T g = mu_ * err;
        for (std::size_t i = 0; i < k; ++i) w_[i] += g * win[k - 1 - i];
        y[n] = acc;
        e[n] = err;
    }
}

template <Real T>
void LmsFilter<T>::reset() noexcept {
    std::fill(w_.begin(), w_.end(), T{0});
    std::fill(line_.begin(), line_.end(), T{0});
    pos_ = 0;
}

// ---------------------------------------------------------------- NLMS

template <Real T>
NlmsFilter<T>::NlmsFilter(std::size_t taps, double step, double regularization)
    : w_(taps, T{0}), line_(2 * taps, T{0}), mu_(static_cast<T>(step)), eps_(static_cast<T>(regularization)) {
    if (taps == 0) throw std::invalid_argument("NlmsFilter: at least one tap is required");
    if (!(step > 0.0 && step < 2.0)) throw std::invalid_argument("NlmsFilter: step must be in (0, 2)");
    if (!(regularization > 0.0) || !std::isfinite(regularization)) {
        throw std::invalid_argument("NlmsFilter: regularization must be positive and finite");
    }
    // In float 1e-50 became 0, so a zero input gave 0/0 (Phase 9.8, SC-004).
    if (!(eps_ > T{0}) || !std::isfinite(eps_) || !(mu_ > T{0})) {
        throw std::invalid_argument("NlmsFilter: regularization is not representable in this precision");
    }
}

template <Real T>
void NlmsFilter<T>::process(std::span<const T> x, std::span<const T> d, std::span<T> y, std::span<T> e) {
    check_spans<T>(x, d, y, e);
    const std::size_t k = w_.size();
    for (std::size_t n = 0; n < x.size(); ++n) {
        const T* win = push(line_, pos_, x[n]);
        T acc{0}, energy{0};
        for (std::size_t i = 0; i < k; ++i) {
            acc += w_[i] * win[k - 1 - i];
            energy += win[i] * win[i];
        }
        const T err = d[n] - acc;
        const T g = mu_ * err / (eps_ + energy);
        for (std::size_t i = 0; i < k; ++i) w_[i] += g * win[k - 1 - i];
        y[n] = acc;
        e[n] = err;
    }
}

template <Real T>
void NlmsFilter<T>::reset() noexcept {
    std::fill(w_.begin(), w_.end(), T{0});
    std::fill(line_.begin(), line_.end(), T{0});
    pos_ = 0;
}

// ---------------------------------------------------------------- RLS

namespace {
/// a * b elements, or std::length_error if a std::vector<T> cannot hold that
/// many: taps * taps wrapped for taps = 2^32, giving an empty matrix that
/// reset() then wrote past (Phase 9.8, SC-028). Comparing with max_size()
/// also covers the byte count (max_size() * sizeof(T) fits in size_t) and
/// products that do not wrap but no vector can hold (taps = 2^31: 2^62
/// doubles), which would otherwise reach the allocator after the linear
/// members had been allocated.
template <typename T>
std::size_t matrix_size(std::size_t a, std::size_t b, const char* where) {
    const std::size_t limit = std::vector<T>().max_size();
    if (a > 0 && b > limit / a) {
        throw std::length_error(std::string(where) + ": a " + std::to_string(a) + " x " + std::to_string(b) +
                                " matrix does not fit in memory");
    }
    return a * b;
}

/// taps, after checking that the taps x taps matrix fits. Used by the first
/// member initialiser, so the check runs before any member allocates: w_ and
/// line_ come first and asked for 96 GiB at taps = 2^32 before the matrix
/// check threw (std::bad_alloc on Linux instead of std::length_error).
template <typename T>
std::size_t rls_taps(std::size_t taps) {
    matrix_size<T>(taps, taps, "RlsFilter");  // also bounds 2 * taps (line_)
    return taps;
}
}  // namespace

template <Real T>
RlsFilter<T>::RlsFilter(std::size_t taps, double forgetting, double delta)
    : k_(rls_taps<T>(taps)), w_(taps, T{0}), line_(2 * taps, T{0}), p_(taps * taps, T{0}), px_(taps), gain_(taps),
      lambda_(static_cast<T>(forgetting)), delta_(static_cast<T>(delta)) {
    if (taps == 0) throw std::invalid_argument("RlsFilter: at least one tap is required");
    if (!(forgetting > 0.0 && forgetting <= 1.0)) throw std::invalid_argument("RlsFilter: forgetting must be in (0, 1]");
    if (!(delta > 0.0) || !std::isfinite(delta)) throw std::invalid_argument("RlsFilter: delta must be positive and finite");
    // After narrowing to T: lambda 1e-50 became 0 (division by lambda), delta
    // 0 or inf made P infinite or zero (Phase 9.8, SC-004).
    if (!(lambda_ > T{0}) || !(delta_ > T{0}) || !std::isfinite(delta_) || !std::isfinite(T{1} / delta_)) {
        throw std::invalid_argument("RlsFilter: forgetting or delta is not representable in this precision");
    }
    reset();
}

template <Real T>
void RlsFilter<T>::process(std::span<const T> x, std::span<const T> d, std::span<T> y, std::span<T> e) {
    check_spans<T>(x, d, y, e);
    const std::size_t k = k_;
    for (std::size_t n = 0; n < x.size(); ++n) {
        const T* win = push(line_, pos_, x[n]);
        auto xv = [&](std::size_t i) { return win[k - 1 - i]; };  // x[n - i]
        // pi = P x, denominator lambda + x^T pi, gain g = pi / denominator.
        T denom = lambda_;
        for (std::size_t i = 0; i < k; ++i) {
            T acc{0};
            for (std::size_t j = 0; j < k; ++j) acc += p_[i * k + j] * xv(j);
            px_[i] = acc;
            denom += xv(i) * acc;
        }
        T out{0};
        for (std::size_t i = 0; i < k; ++i) out += w_[i] * xv(i);
        const T err = d[n] - out;
        for (std::size_t i = 0; i < k; ++i) {
            gain_[i] = px_[i] / denom;
            w_[i] += gain_[i] * err;
        }
        // P = (P - g pi^T) / lambda, computed on the upper triangle and mirrored
        // so that P stays exactly symmetric.
        T trace{0};
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t j = i; j < k; ++j) {
                const T v = (p_[i * k + j] - gain_[i] * px_[j]) / lambda_;
                p_[i * k + j] = v;
                p_[j * k + i] = v;
            }
            trace += p_[i * k + i];
        }
        // Anti-windup (see the header): bound the trace relative to the
        // input's own scale, so that the bound never acts on a stationary
        // input whatever its level.
        const double x2 = static_cast<double>(x[n]) * static_cast<double>(x[n]);
        energy_ = static_cast<double>(lambda_) * energy_ + x2;
        peak_energy_ = std::max(peak_energy_, energy_);
        const double reference = peak_energy_ > 0 ? std::min(static_cast<double>(delta_), peak_energy_)
                                                   : static_cast<double>(delta_);
        const double limit = std::sqrt(static_cast<double>(std::numeric_limits<T>::max())) / static_cast<double>(k);
        const T max_trace = static_cast<T>(std::min(1e6 * static_cast<double>(k) / reference, limit));
        if (trace > max_trace) {
            const T scale = max_trace / trace;
            for (auto& v : p_) v *= scale;
        }
        y[n] = out;
        e[n] = err;
    }
}

template <Real T>
void RlsFilter<T>::reset() noexcept {
    std::fill(w_.begin(), w_.end(), T{0});
    std::fill(line_.begin(), line_.end(), T{0});
    std::fill(p_.begin(), p_.end(), T{0});
    for (std::size_t i = 0; i < k_; ++i) p_[i * k_ + i] = T{1} / delta_;
    pos_ = 0;
    energy_ = 0;
    peak_energy_ = 0;
}

// ---------------------------------------------------------------- Kalman

namespace {

/// C (r x c) = A (r x n) * B (n x c), optionally with B transposed (B is c x n).
std::vector<double> matmul(const std::vector<double>& a, const std::vector<double>& b, std::size_t r, std::size_t n,
                           std::size_t c, bool b_transposed = false) {
    std::vector<double> out(r * c, 0.0);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j) {
            double acc = 0;
            for (std::size_t l = 0; l < n; ++l) acc += a[i * n + l] * (b_transposed ? b[j * n + l] : b[l * c + j]);
            out[i * c + j] = acc;
        }
    return out;
}

/// Solves S X = B for symmetric positive definite S (m x m), B m x c, by Cholesky.
std::vector<double> spd_solve(std::vector<double> s, std::vector<double> b, std::size_t m, std::size_t c) {
    for (std::size_t j = 0; j < m; ++j) {
        double d = s[j * m + j];
        for (std::size_t l = 0; l < j; ++l) d -= s[j * m + l] * s[j * m + l];
        if (!(d > 0.0)) throw std::runtime_error("KalmanFilter: innovation covariance is not positive definite");
        s[j * m + j] = std::sqrt(d);
        for (std::size_t i = j + 1; i < m; ++i) {
            double v = s[i * m + j];
            for (std::size_t l = 0; l < j; ++l) v -= s[i * m + l] * s[j * m + l];
            s[i * m + j] = v / s[j * m + j];
        }
    }
    for (std::size_t col = 0; col < c; ++col) {
        for (std::size_t i = 0; i < m; ++i) {  // L y = b
            double v = b[i * c + col];
            for (std::size_t l = 0; l < i; ++l) v -= s[i * m + l] * b[l * c + col];
            b[i * c + col] = v / s[i * m + i];
        }
        for (std::size_t i = m; i-- > 0;) {  // L^T x = y
            double v = b[i * c + col];
            for (std::size_t l = i + 1; l < m; ++l) v -= s[l * m + i] * b[l * c + col];
            b[i * c + col] = v / s[i * m + i];
        }
    }
    return b;
}

/// states * states, after checking every matrix size: F is the first member,
/// so this runs before any allocation (H's m x n elements were allocated
/// before R's m x m size was checked).
std::size_t kalman_states_squared(std::size_t states, std::size_t measurements) {
    matrix_size<double>(measurements, states, "KalmanFilter");
    matrix_size<double>(measurements, measurements, "KalmanFilter");
    return matrix_size<double>(states, states, "KalmanFilter");
}

}  // namespace

KalmanFilter::KalmanFilter(std::size_t states, std::size_t measurements)
    : F(kalman_states_squared(states, measurements), 0.0), H(measurements * states, 0.0),
      Q(states * states, 0.0), R(measurements * measurements, 0.0), x(states, 0.0),
      P(states * states, 0.0), n_(states), m_(measurements) {
    if (states == 0 || measurements == 0) throw std::invalid_argument("KalmanFilter: dimensions must be positive");
    for (std::size_t i = 0; i < states; ++i) F[i * states + i] = P[i * states + i] = 1.0;
}

void KalmanFilter::check_sizes(const char* where) const {
    // The matrices are public members: a caller may assign any size. Indexing
    // them by n_ and m_ without this check read past the end (Phase 9.1
    // audit, M16).
    const auto check = [&](const std::vector<double>& v, std::size_t want, const char* name) {
        if (v.size() != want) {
            throw std::invalid_argument(std::string(where) + ": " + name + " has " + std::to_string(v.size()) +
                                        " values, expected " + std::to_string(want));
        }
    };
    check(F, n_ * n_, "F");
    check(H, m_ * n_, "H");
    check(Q, n_ * n_, "Q");
    check(R, m_ * m_, "R");
    check(x, n_, "x");
    check(P, n_ * n_, "P");
    // Values: R = -0.5 was accepted and gave a negative variance P[0,0] = -1
    // (Phase 9.1 audit, L22).
    const auto finite = [&](const std::vector<double>& v, const char* name) {
        for (const double e : v) {
            if (!std::isfinite(e)) throw std::invalid_argument(std::string(where) + ": " + name + " is not finite");
        }
    };
    finite(F, "F");
    finite(H, "H");
    finite(x, "x");
    const auto covariance = [&](const std::vector<double>& a, std::size_t k, bool positive, const char* name) {
        finite(a, name);
        double scale = 0;
        for (const double e : a) scale = std::max(scale, std::abs(e));
        for (std::size_t i = 0; i < k; ++i) {
            const double d = a[i * k + i];
            if (positive ? !(d > 0) : !(d >= 0)) {
                throw std::invalid_argument(std::string(where) + ": " + name +
                                            (positive ? " needs a positive diagonal" : " needs a non-negative diagonal"));
            }
            for (std::size_t j = i + 1; j < k; ++j) {
                if (std::abs(a[i * k + j] - a[j * k + i]) > 1e-9 * scale) {
                    throw std::invalid_argument(std::string(where) + ": " + name + " is not symmetric");
                }
            }
        }
    };
    covariance(Q, n_, false, "Q");
    covariance(R, m_, false, "R");  // R = 0 (exact measurements) is valid while H P H^T is positive definite
    covariance(P, n_, false, "P");
}

void KalmanFilter::reset() {
    x.assign(n_, 0.0);
    P.assign(n_ * n_, 0.0);
    for (std::size_t i = 0; i < n_; ++i) P[i * n_ + i] = 1.0;
}

void KalmanFilter::predict() {
    check_sizes("KalmanFilter::predict");
    // Both products are computed before either member changes, so an
    // allocation failure leaves x and P as they were (strong guarantee;
    // x was assigned before P was computed, Phase 9.8, SC-028).
    auto new_x = matmul(F, x, n_, n_, 1);
    auto fp = matmul(F, P, n_, n_, n_);
    auto new_p = matmul(fp, F, n_, n_, n_, true);
    for (std::size_t i = 0; i < n_ * n_; ++i) new_p[i] += Q[i];
    x = std::move(new_x);
    P = std::move(new_p);
}

std::vector<double> KalmanFilter::update(std::span<const double> z) {
    check_sizes("KalmanFilter::update");
    if (z.size() != m_) throw std::invalid_argument("KalmanFilter::update: measurement has the wrong size");
    for (const double v : z) {
        if (!std::isfinite(v)) throw std::invalid_argument("KalmanFilter::update: z must be finite");  // L22
    }
    auto hx = matmul(H, x, m_, n_, 1);
    std::vector<double> innovation(m_);
    for (std::size_t i = 0; i < m_; ++i) innovation[i] = z[i] - hx[i];
    auto hp = matmul(H, P, m_, n_, n_);          // m x n
    auto s = matmul(hp, H, m_, n_, m_, true);    // H P H^T
    for (std::size_t i = 0; i < m_ * m_; ++i) s[i] += R[i];
    const auto kt = spd_solve(s, hp, m_, n_);    // S K^T = H P  ->  K^T (m x n)
    for (std::size_t i = 0; i < n_; ++i)
        for (std::size_t j = 0; j < m_; ++j) x[i] += kt[j * n_ + i] * innovation[j];
    // Joseph form: P = (I - K H) P (I - K H)^T + K R K^T.
    std::vector<double> a(n_ * n_, 0.0);  // I - K H
    for (std::size_t i = 0; i < n_; ++i)
        for (std::size_t j = 0; j < n_; ++j) {
            double kh = 0;
            for (std::size_t l = 0; l < m_; ++l) kh += kt[l * n_ + i] * H[l * n_ + j];
            a[i * n_ + j] = (i == j ? 1.0 : 0.0) - kh;
        }
    auto ap = matmul(a, P, n_, n_, n_);
    P = matmul(ap, a, n_, n_, n_, true);
    std::vector<double> k(n_ * m_);
    for (std::size_t i = 0; i < n_; ++i)
        for (std::size_t j = 0; j < m_; ++j) k[i * m_ + j] = kt[j * n_ + i];
    auto kr = matmul(k, R, n_, m_, m_);
    auto krk = matmul(kr, k, n_, m_, n_, true);
    for (std::size_t i = 0; i < n_ * n_; ++i) P[i] += krk[i];
    for (std::size_t i = 0; i < n_; ++i)  // exact symmetry
        for (std::size_t j = i + 1; j < n_; ++j) P[i * n_ + j] = P[j * n_ + i] = 0.5 * (P[i * n_ + j] + P[j * n_ + i]);
    return innovation;
}

// ---------------------------------------------------------------- Levinson, Wiener, LPC

LevinsonResult levinson_durbin(std::span<const double> r, std::size_t order) {
    // Written without order + 1, which wraps to 0 for order = SIZE_MAX and let
    // an empty r through (Phase 9.8, SC-002).
    if (r.empty() || order > r.size() - 1) {
        throw std::invalid_argument("levinson_durbin: need order + 1 autocorrelation values");
    }
    require_finite_input(r.first(order + 1), "levinson_durbin: r");
    if (!(r[0] > 0.0)) throw std::invalid_argument("levinson_durbin: r[0] must be positive");
    LevinsonResult res;
    res.a.assign(order + 1, 0.0);
    res.a[0] = 1.0;
    res.error = r[0];
    std::vector<double> prev(order + 1);
    for (std::size_t i = 1; i <= order; ++i) {
        double acc = r[i];
        for (std::size_t j = 1; j < i; ++j) acc += res.a[j] * r[i - j];
        const double k = -acc / res.error;
        prev = res.a;
        for (std::size_t j = 1; j < i; ++j) res.a[j] = prev[j] + k * prev[i - j];
        res.a[i] = k;
        res.reflection.push_back(k);
        res.error *= (1.0 - k * k);
        if (!(res.error > 0.0)) throw std::runtime_error("levinson_durbin: autocorrelation is not positive definite");
    }
    return res;
}

namespace {

/// Solves the symmetric Toeplitz system T w = b, T = toeplitz(r[0..n-1]), by the
/// Levinson recursion (Golub & Van Loan, Algorithm 4.7.3), O(n^2).
std::vector<double> toeplitz_solve(std::span<const double> r, std::span<const double> b) {
    const std::size_t n = b.size();
    if (!(r[0] > 0.0)) throw std::invalid_argument("wiener_fir: input has zero power");
    std::vector<double> t(n), rhs(n);
    for (std::size_t i = 0; i < n; ++i) {
        t[i] = r[i] / r[0];
        rhs[i] = b[i] / r[0];
    }
    std::vector<double> x(n), y(n), v(n), z(n);
    x[0] = rhs[0];
    if (n == 1) return x;
    y[0] = -t[1];
    double beta = 1.0, alpha = -t[1];
    for (std::size_t k = 1; k < n; ++k) {
        beta *= (1.0 - alpha * alpha);
        if (!(beta > 0.0)) throw std::runtime_error("wiener_fir: autocorrelation matrix is not positive definite");
        double mu = rhs[k];
        for (std::size_t i = 0; i < k; ++i) mu -= t[i + 1] * x[k - 1 - i];
        mu /= beta;
        for (std::size_t i = 0; i < k; ++i) v[i] = x[i] + mu * y[k - 1 - i];
        for (std::size_t i = 0; i < k; ++i) x[i] = v[i];
        x[k] = mu;
        if (k + 1 < n) {
            double a = -t[k + 1];
            for (std::size_t i = 0; i < k; ++i) a -= t[i + 1] * y[k - 1 - i];
            alpha = a / beta;
            for (std::size_t i = 0; i < k; ++i) z[i] = y[i] + alpha * y[k - 1 - i];
            for (std::size_t i = 0; i < k; ++i) y[i] = z[i];
            y[k] = alpha;
        }
    }
    return x;
}

std::vector<double> biased_correlation(std::span<const double> a, std::span<const double> b, std::size_t lags) {
    // c[k] = (1/N) sum_n a[n + k] b[n]
    std::vector<double> c(lags, 0.0);
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t k = 0; k < lags && k < n; ++k) {
        double acc = 0;
        for (std::size_t i = 0; i + k < n; ++i) acc += a[i + k] * b[i];
        c[k] = acc / static_cast<double>(n);
    }
    return c;
}

}  // namespace

std::vector<double> wiener_fir(std::span<const double> x, std::span<const double> d, std::size_t taps) {
    if (taps == 0) throw std::invalid_argument("wiener_fir: at least one tap is required");
    if (x.size() != d.size() || x.size() < taps) throw std::invalid_argument("wiener_fir: x and d need equal length >= taps");
    require_finite_input(x, "wiener_fir: x");
    require_finite_input(d, "wiener_fir: d");
    // w solves R w = p, with R quadratic in x and p bilinear in (d, x):
    // scaling x by 2^-ex and d by 2^-ed scales w by 2^(ex-ed), exactly. The
    // correlations overflowed (or vanished) for amplitudes near 1e154 (1e-162)
    // and gave "not positive definite" / "zero power" (Phase 9.2).
    std::vector<double> xs, ds;
    const int ex = power_of_two_scale(x, xs), ed = power_of_two_scale(d, ds);
    const auto r = biased_correlation(xs.empty() ? x : std::span<const double>(xs), xs.empty() ? x : std::span<const double>(xs), taps);
    const auto p = biased_correlation(ds.empty() ? d : std::span<const double>(ds), xs.empty() ? x : std::span<const double>(xs), taps);
    auto w = toeplitz_solve(r, p);
    for (double& v : w) v = std::ldexp(v, ed - ex);
    return w;
}

LevinsonResult lpc(std::span<const double> x, std::size_t order) {
    if (x.size() <= order) throw std::invalid_argument("lpc: signal must be longer than the order");
    require_finite_input(x, "lpc: x");
    // Prediction coefficients are scale-invariant; the error power scales
    // with the square (same reason as in wiener_fir).
    std::vector<double> xs;
    const int e = power_of_two_scale(x, xs);
    const auto r = biased_correlation(xs.empty() ? x : std::span<const double>(xs), xs.empty() ? x : std::span<const double>(xs), order + 1);
    auto result = levinson_durbin(r, order);
    result.error = std::ldexp(result.error, 2 * e);
    return result;
}

template class LmsFilter<float>;
template class LmsFilter<double>;
template class NlmsFilter<float>;
template class NlmsFilter<double>;
template class RlsFilter<float>;
template class RlsFilter<double>;

}  // namespace mddsp::adaptive
