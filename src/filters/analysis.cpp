#include "mddsp/filters/analysis.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mddsp::analysis {
namespace {

void require_rate(double fs) {
    if (!(fs > 0.0) || !std::isfinite(fs)) throw std::invalid_argument("sample rate must be positive and finite");  // L27
}

/// sum_k c[k] q^k by Horner's rule, q = z^-1.
Complex horner_inverse(std::span<const double> c, Complex q) {
    Complex acc(0.0, 0.0);
    for (auto it = c.rbegin(); it != c.rend(); ++it) acc = acc * q + *it;
    return acc;
}

Complex unit_point(double f, double fs) {
    const double w = 2.0 * std::numbers::pi * f / fs;
    return {std::cos(w), std::sin(w)};
}

/// Roots of a x^2 + b x + c with real coefficients, avoiding cancellation:
/// q = -(b + sign(b) sqrt(b^2 - 4ac))/2, roots q/a and c/q.
void quadratic_roots(double a, double b, double c, std::vector<Complex>& out) {
    if (a == 0.0) {
        if (b != 0.0) out.emplace_back(-c / b, 0.0);
        return;
    }
    const double disc = b * b - 4.0 * a * c;
    if (disc >= 0.0) {
        const double q = -0.5 * (b + std::copysign(std::sqrt(disc), b));
        if (q == 0.0) {  // b = 0 and c = 0: double root at 0
            out.emplace_back(0.0, 0.0);
            out.emplace_back(0.0, 0.0);
            return;
        }
        out.emplace_back(q / a, 0.0);
        out.emplace_back(c / q, 0.0);
    } else {
        const double re = -b / (2.0 * a);
        const double im = std::sqrt(-disc) / (2.0 * a);
        out.emplace_back(re, im);
        out.emplace_back(re, -im);
    }
}

}  // namespace

std::vector<Complex> frequency_response(std::span<const double> b, std::span<const double> a,
                                        std::span<const double> frequencies_hz, double sample_rate) {
    require_rate(sample_rate);
    if (b.empty() || a.empty()) throw std::invalid_argument("frequency_response: empty coefficients");
    std::vector<Complex> h;
    h.reserve(frequencies_hz.size());
    for (double f : frequencies_hz) {
        const Complex q = std::conj(unit_point(f, sample_rate));  // z^-1 on the unit circle
        h.push_back(horner_inverse(b, q) / horner_inverse(a, q));
    }
    return h;
}

std::vector<Complex> frequency_response(std::span<const design::Section> sos, std::span<const double> frequencies_hz,
                                        double sample_rate) {
    require_rate(sample_rate);
    std::vector<Complex> h(frequencies_hz.size(), Complex(1.0, 0.0));
    for (const auto& s : sos) {
        const double num[3] = {s[0], s[1], s[2]};
        const double den[3] = {s[3], s[4], s[5]};
        for (std::size_t i = 0; i < frequencies_hz.size(); ++i) {
            const Complex q = std::conj(unit_point(frequencies_hz[i], sample_rate));
            h[i] *= horner_inverse(num, q) / horner_inverse(den, q);
        }
    }
    return h;
}

std::vector<Complex> frequency_response(const design::Zpk& zpk, std::span<const double> frequencies_hz,
                                        double sample_rate) {
    require_rate(sample_rate);
    std::vector<Complex> h;
    h.reserve(frequencies_hz.size());
    for (double f : frequencies_hz) {
        const Complex z = unit_point(f, sample_rate);
        Complex v(zpk.gain, 0.0);
        for (const Complex& r : zpk.zeros) v *= z - r;
        for (const Complex& p : zpk.poles) v /= z - p;
        h.push_back(v);
    }
    return h;
}

std::vector<Complex> polynomial_roots(std::span<const double> coefficients) {
    std::size_t first = 0;
    while (first < coefficients.size() && coefficients[first] == 0.0) ++first;
    std::size_t last = coefficients.size();
    std::size_t zero_roots = 0;
    while (last > first && coefficients[last - 1] == 0.0) {
        --last;
        ++zero_roots;
    }
    for (const double v : coefficients) {
        if (!std::isfinite(v)) throw std::invalid_argument("roots: coefficients must be finite");  // Phase 9.2
    }
    std::vector<Complex> roots(zero_roots, Complex(0.0, 0.0));
    if (last <= first + 1) return roots;

    // Monic polynomial p(x) = x^n + c1 x^(n-1) + ... + cn.
    std::vector<double> c(coefficients.begin() + static_cast<std::ptrdiff_t>(first),
                          coefficients.begin() + static_cast<std::ptrdiff_t>(last));
    const double lead = c[0];
    for (double& v : c) v /= lead;
    const std::size_t n = c.size() - 1;

    // Initial guesses on a circle inside the Cauchy bound 1 + max|c_i|, with
    // an angular offset that breaks the symmetry of real-coefficient polynomials.
    double bound = 0.0;
    for (std::size_t i = 1; i <= n; ++i) bound = std::max(bound, std::abs(c[i]));
    const double radius = 0.5 * (1.0 + bound);
    std::vector<Complex> z(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double angle = 2.0 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(n) + 0.4;
        z[i] = std::polar(radius, angle);
    }

    constexpr double eps = std::numeric_limits<double>::epsilon();
    std::vector<bool> converged(n, false);
    for (int iteration = 0; iteration < 500; ++iteration) {
        bool all = true;
        for (std::size_t i = 0; i < n; ++i) {
            if (converged[i]) continue;
            // p(z) and p'(z) by Horner's rule.
            Complex p(1.0, 0.0), dp(0.0, 0.0);
            for (std::size_t k = 1; k <= n; ++k) {
                dp = dp * z[i] + p;
                p = p * z[i] + c[k];
            }
            if (p == Complex(0.0, 0.0)) {
                converged[i] = true;
                continue;
            }
            const Complex ratio = p / dp;
            Complex repulsion(0.0, 0.0);
            for (std::size_t k = 0; k < n; ++k) {
                if (k != i) repulsion += 1.0 / (z[i] - z[k]);
            }
            const Complex step = ratio / (1.0 - ratio * repulsion);
            z[i] -= step;
            if (std::abs(step) <= 4.0 * eps * std::abs(z[i])) {
                converged[i] = true;
            } else {
                all = false;
            }
        }
        if (all) break;
    }
    // Horner's rule in double overflows once the roots span more than about
    // sqrt(DBL_MAX) (e.g. x^2 + 1e155 x + 1): the iteration then produced NaN,
    // which was returned silently (Phase 9.2). Report it instead.
    for (const Complex& r : z) {
        if (!std::isfinite(r.real()) || !std::isfinite(r.imag())) {
            throw std::runtime_error("roots: the iteration overflowed; the coefficients span too wide a range "
                                     "for double precision");
        }
    }
    roots.insert(roots.end(), z.begin(), z.end());
    return roots;
}

design::Zpk sos_to_zpk(std::span<const design::Section> sos) {
    design::Zpk f;
    f.gain = 1.0;
    for (const auto& s : sos) {
        if (s[3] == 0.0) throw std::invalid_argument("sos_to_zpk: a0 must not be zero");
        if (s[0] == 0.0 && s[1] == 0.0 && s[2] == 0.0) {
            throw std::invalid_argument("sos_to_zpk: a section has an all-zero numerator");
        }
        // H(z) = (b0 z^2 + b1 z + b2) / (a0 z^2 + a1 z + a2). Vanishing leading
        // numerator coefficients lower the number of finite zeros; the gain is
        // the first non-zero numerator coefficient over a0.
        std::size_t lead_b = 0;
        while (s[lead_b] == 0.0) ++lead_b;
        if (lead_b == 0) {
            quadratic_roots(s[0], s[1], s[2], f.zeros);
        } else if (lead_b == 1) {
            f.zeros.emplace_back(-s[2] / s[1], 0.0);
        }
        quadratic_roots(s[3], s[4], s[5], f.poles);
        f.gain *= s[lead_b] / s[3];
    }
    return f;
}

bool is_stable(std::span<const double> a) {
    // A non-finite coefficient is not a stable system; {NaN} returned true
    // because the order-0 case skipped every test (Phase 9.8, SC-008).
    for (double v : a) {
        if (!std::isfinite(v)) return false;
    }
    std::size_t m = a.size();
    while (m > 0 && a[m - 1] == 0.0) --m;  // trailing zeros are poles at the origin
    if (m == 0 || a[0] == 0.0) throw std::invalid_argument("is_stable: a[0] must not be zero");
    std::vector<double> c(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(m));
    for (double& v : c) v /= a[0];
    // Step-down: with reflection coefficient k = c[p], the polynomial of order
    // p-1 is (c[i] - k c[p-i]) / (1 - k^2); all roots are inside the unit circle
    // iff |k| < 1 at every order (Schur-Cohn).
    for (std::size_t p = m - 1; p >= 1; --p) {
        const double k = c[p];
        if (!(std::abs(k) < 1.0)) return false;
        std::vector<double> next(p);
        for (std::size_t i = 0; i < p; ++i) next[i] = (c[i] - k * c[p - i]) / (1.0 - k * k);
        c = std::move(next);
    }
    return true;
}

bool is_stable(std::span<const design::Section> sos) {
    for (const auto& s : sos) {
        if (s[3] == 0.0) throw std::invalid_argument("is_stable: a0 must not be zero");
        const double a1 = s[4] / s[3];
        const double a2 = s[5] / s[3];
        if (!(std::abs(a2) < 1.0 && std::abs(a1) < 1.0 + a2)) return false;
    }
    return true;
}

}  // namespace mddsp::analysis
