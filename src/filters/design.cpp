#include "mddsp/filters/design.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "filters/elliptic.hpp"

namespace mddsp::design {
namespace {

constexpr double pi = std::numbers::pi;
const Complex j(0.0, 1.0);

void require_order(int order) {
    if (order < 1 || order > 64) {
        throw std::invalid_argument("filter order must be in [1, 64], got " + std::to_string(order));
    }
}

void require_positive_db(const char* what, double db) {
    if (!(db > 0.0) || !std::isfinite(db)) {
        throw std::invalid_argument(std::string(what) + " must be a positive number of dB");
    }
}

Complex product_of_negatives(const std::vector<Complex>& roots) {
    Complex p(1.0, 0.0);
    for (const Complex& r : roots) p *= -r;
    return p;
}

/// Number of poles minus number of zeros.
std::size_t relative_degree(const Zpk& f) {
    if (f.zeros.size() > f.poles.size()) {
        throw std::invalid_argument("improper transfer function: more zeros than poles");
    }
    return f.poles.size() - f.zeros.size();
}

}  // namespace

// ------------------------------------------------------------------ prototypes

Zpk butterworth_prototype(int order) {
    require_order(order);
    Zpk f;
    for (int m = -order + 1; m < order; m += 2) {
        f.poles.push_back(-std::exp(j * (pi * m / (2.0 * order))));
    }
    f.gain = 1.0;
    return f;
}

Zpk chebyshev1_prototype(int order, double passband_ripple_db) {
    require_order(order);
    require_positive_db("passband ripple", passband_ripple_db);
    const double eps = std::sqrt(std::pow(10.0, 0.1 * passband_ripple_db) - 1.0);
    const double mu = std::asinh(1.0 / eps) / order;
    Zpk f;
    for (int m = -order + 1; m < order; m += 2) {
        const double theta = pi * m / (2.0 * order);
        f.poles.push_back(-std::sinh(Complex(mu, theta)));
    }
    f.gain = product_of_negatives(f.poles).real();
    if (order % 2 == 0) {
        f.gain /= std::sqrt(1.0 + eps * eps);  // even order: H(0) sits at the bottom of the ripple
    }
    return f;
}

Zpk chebyshev2_prototype(int order, double stopband_attenuation_db) {
    require_order(order);
    require_positive_db("stopband attenuation", stopband_attenuation_db);
    const double de = 1.0 / std::sqrt(std::pow(10.0, 0.1 * stopband_attenuation_db) - 1.0);
    const double mu = std::asinh(1.0 / de) / order;
    Zpk f;
    for (int m = -order + 1; m < order; m += 2) {
        if (m == 0) continue;  // odd order: no zero at infinity's mirror
        f.zeros.push_back(-std::conj(j / std::sin(m * pi / (2.0 * order))));
    }
    for (int m = -order + 1; m < order; m += 2) {
        const Complex p = -std::exp(j * (pi * m / (2.0 * order)));
        f.poles.push_back(1.0 / Complex(std::sinh(mu) * p.real(), std::cosh(mu) * p.imag()));
    }
    f.gain = (product_of_negatives(f.poles) / product_of_negatives(f.zeros)).real();
    return f;
}

Zpk elliptic_prototype(int order, double passband_ripple_db, double stopband_attenuation_db) {
    require_order(order);
    require_positive_db("passband ripple", passband_ripple_db);
    require_positive_db("stopband attenuation", stopband_attenuation_db);
    if (stopband_attenuation_db <= passband_ripple_db) {
        throw std::invalid_argument("stopband attenuation must exceed the passband ripple");
    }
    const double ep = std::sqrt(std::pow(10.0, 0.1 * passband_ripple_db) - 1.0);
    const double es = std::sqrt(std::pow(10.0, 0.1 * stopband_attenuation_db) - 1.0);
    // Discrimination k1 = ep/es and its complement, sqrt(1 - k1^2) computed as
    // sqrt((es - ep)(es + ep))/es to keep full precision when k1 is tiny.
    const detail::Modulus k1{ep / es, std::sqrt((es - ep) * (es + ep)) / es};
    const detail::Modulus k = detail::elliptic_degree(order, k1);

    Zpk f;
    // Zeros j/(k*cd(u_i K, k)) and poles j*cd((u_i - j v0) K, k), with v0 from
    // the passband ripple: sn(j v0 N K1, k1) = j/ep.
    const Complex v0 = -j * detail::asne(j / ep, k1) / static_cast<double>(order);
    for (int i = 1; i <= order / 2; ++i) {
        const double ui = (2.0 * i - 1.0) / order;
        const Complex zeta = detail::cde(Complex(ui, 0.0), k);
        const Complex z = j / (k.k * zeta);
        f.zeros.push_back(z);
        f.zeros.push_back(std::conj(z));
        const Complex p = j * detail::cde(ui - j * v0, k);
        f.poles.push_back(p);
        f.poles.push_back(std::conj(p));
    }
    if (order % 2 == 1) {
        f.poles.push_back(Complex((j * detail::sne(j * v0, k)).real(), 0.0));
    }
    const double h0 = order % 2 == 1 ? 1.0 : 1.0 / std::sqrt(1.0 + ep * ep);
    f.gain = h0 * (product_of_negatives(f.poles) / product_of_negatives(f.zeros)).real();
    return f;
}

// ------------------------------------------------------- frequency transforms

Zpk lowpass_to_lowpass(const Zpk& p, double cutoff) {
    const std::size_t degree = relative_degree(p);
    Zpk f;
    for (const Complex& z : p.zeros) f.zeros.push_back(z * cutoff);
    for (const Complex& q : p.poles) f.poles.push_back(q * cutoff);
    f.gain = p.gain * std::pow(cutoff, static_cast<double>(degree));
    return f;
}

Zpk lowpass_to_highpass(const Zpk& p, double cutoff) {
    const std::size_t degree = relative_degree(p);
    Zpk f;
    for (const Complex& z : p.zeros) f.zeros.push_back(cutoff / z);
    for (const Complex& q : p.poles) f.poles.push_back(cutoff / q);
    f.zeros.insert(f.zeros.end(), degree, Complex(0.0, 0.0));
    f.gain = p.gain * (product_of_negatives(p.zeros) / product_of_negatives(p.poles)).real();
    return f;
}

Zpk lowpass_to_bandpass(const Zpk& p, double center, double bandwidth) {
    const std::size_t degree = relative_degree(p);
    Zpk f;
    auto split = [&](const Complex& r, std::vector<Complex>& out) {
        const Complex s = r * (bandwidth / 2.0);
        const Complex d = std::sqrt(s * s - center * center);
        out.push_back(s + d);
        out.push_back(s - d);
    };
    for (const Complex& z : p.zeros) split(z, f.zeros);
    for (const Complex& q : p.poles) split(q, f.poles);
    f.zeros.insert(f.zeros.end(), degree, Complex(0.0, 0.0));
    f.gain = p.gain * std::pow(bandwidth, static_cast<double>(degree));
    return f;
}

Zpk lowpass_to_bandstop(const Zpk& p, double center, double bandwidth) {
    const std::size_t degree = relative_degree(p);
    Zpk f;
    auto split = [&](const Complex& r, std::vector<Complex>& out) {
        const Complex s = (bandwidth / 2.0) / r;
        const Complex d = std::sqrt(s * s - center * center);
        out.push_back(s + d);
        out.push_back(s - d);
    };
    for (const Complex& z : p.zeros) split(z, f.zeros);
    for (const Complex& q : p.poles) split(q, f.poles);
    for (std::size_t i = 0; i < degree; ++i) {
        f.zeros.push_back(Complex(0.0, center));
        f.zeros.push_back(Complex(0.0, -center));
    }
    f.gain = p.gain * (product_of_negatives(p.zeros) / product_of_negatives(p.poles)).real();
    return f;
}

Zpk bilinear(const Zpk& analog, double sample_rate) {
    if (!(sample_rate > 0.0) || !std::isfinite(sample_rate)) {  // Phase 9.1 audit, L27
        throw std::invalid_argument("sample rate must be positive and finite");
    }
    const std::size_t degree = relative_degree(analog);
    const double fs2 = 2.0 * sample_rate;
    Zpk f;
    Complex num(1.0, 0.0);
    Complex den(1.0, 0.0);
    for (const Complex& z : analog.zeros) {
        f.zeros.push_back((fs2 + z) / (fs2 - z));
        num *= fs2 - z;
    }
    for (const Complex& p : analog.poles) {
        f.poles.push_back((fs2 + p) / (fs2 - p));
        den *= fs2 - p;
    }
    // Zeros at infinity map to z = -1 (Nyquist).
    f.zeros.insert(f.zeros.end(), degree, Complex(-1.0, 0.0));
    f.gain = analog.gain * (num / den).real();
    return f;
}

// ------------------------------------------------------------- zpk -> sos

namespace {

struct RootSet {
    std::vector<double> real;
    /// One representative (imag > 0) per conjugate pair.
    std::vector<Complex> complex;
};

RootSet split_conjugates(const std::vector<Complex>& roots, const char* what) {
    RootSet set;
    std::vector<Complex> lower;
    for (const Complex& r : roots) {
        const double tol = 1e-10 * std::max(1.0, std::abs(r));
        if (std::abs(r.imag()) <= tol) {
            set.real.push_back(r.real());
        } else if (r.imag() > 0) {
            set.complex.push_back(r);
        } else {
            lower.push_back(r);
        }
    }
    if (lower.size() != set.complex.size()) {
        throw std::invalid_argument(std::string("zpk_to_sos: ") + what + " are not in conjugate pairs");
    }
    // One-to-one matching: each upper-half root is consumed by one lower-half
    // root (otherwise {a, b, conj(a), conj(a)} passed and built (b, conj(b))).
    std::vector<Complex> unmatched = set.complex;
    for (const Complex& r : lower) {
        const auto match = std::min_element(unmatched.begin(), unmatched.end(), [&](const Complex& a, const Complex& b) {
            return std::abs(a - std::conj(r)) < std::abs(b - std::conj(r));
        });
        if (match == unmatched.end() || std::abs(*match - std::conj(r)) > 1e-8 * std::max(1.0, std::abs(r))) {
            throw std::invalid_argument(std::string("zpk_to_sos: ") + what + " are not in conjugate pairs");
        }
        unmatched.erase(match);
    }
    return set;
}

struct Pair {
    double c1;  // -(r1 + r2)
    double c2;  // r1 * r2
};

Pair pair_of(Complex r) { return {-2.0 * r.real(), std::norm(r)}; }
Pair pair_of(double r1, double r2) { return {-(r1 + r2), r1 * r2}; }

template <typename V>
std::size_t nearest_index(const std::vector<V>& values, Complex target) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (std::abs(Complex(values[i]) - target) < std::abs(Complex(values[best]) - target)) best = i;
    }
    return best;
}

/// Removes and returns the two real roots closest to `target` (padding with a
/// root at the origin if only one is left).
std::pair<double, double> take_two_real(std::vector<double>& reals, Complex target) {
    const std::size_t i = nearest_index(reals, target);
    const double r1 = reals[i];
    reals.erase(reals.begin() + static_cast<std::ptrdiff_t>(i));
    if (reals.empty()) return {r1, 0.0};
    const std::size_t k = nearest_index(reals, target);
    const double r2 = reals[k];
    reals.erase(reals.begin() + static_cast<std::ptrdiff_t>(k));
    return {r1, r2};
}

}  // namespace

std::vector<Section> zpk_to_sos(const Zpk& f) {
    if (f.zeros.size() > f.poles.size()) {
        throw std::invalid_argument("zpk_to_sos: more zeros than poles (not a causal digital filter)");
    }
    RootSet poles = split_conjugates(f.poles, "poles");
    RootSet zeros = split_conjugates(f.zeros, "zeros");
    const std::size_t n = std::max(f.poles.size(), f.zeros.size());
    const std::size_t sections = std::max<std::size_t>(1, (n + 1) / 2);
    // Pad with roots at the origin so both sides have 2*sections roots; the
    // real counts are then even, so real roots can always be paired.
    poles.real.insert(poles.real.end(), 2 * sections - f.poles.size(), 0.0);
    zeros.real.insert(zeros.real.end(), 2 * sections - f.zeros.size(), 0.0);

    auto distance_to_circle = [](Complex p) { return std::abs(1.0 - std::abs(p)); };
    std::vector<Section> reversed;
    while (!poles.real.empty() || !poles.complex.empty()) {
        // The remaining pole closest to the unit circle.
        bool complex_pole = false;
        Complex p(0.0, 0.0);
        double best = INFINITY;
        std::size_t index = 0;
        for (std::size_t i = 0; i < poles.complex.size(); ++i) {
            if (distance_to_circle(poles.complex[i]) < best) {
                best = distance_to_circle(poles.complex[i]);
                p = poles.complex[i];
                index = i;
                complex_pole = true;
            }
        }
        for (std::size_t i = 0; i < poles.real.size(); ++i) {
            if (distance_to_circle(poles.real[i]) < best) {
                best = distance_to_circle(poles.real[i]);
                p = poles.real[i];
                index = i;
                complex_pole = false;
            }
        }
        Pair a;
        if (complex_pole) {
            poles.complex.erase(poles.complex.begin() + static_cast<std::ptrdiff_t>(index));
            a = pair_of(p);
        } else {
            poles.real.erase(poles.real.begin() + static_cast<std::ptrdiff_t>(index));
            // Partner: the remaining real pole nearest to p.
            const std::size_t k = nearest_index(poles.real, p);
            const double partner = poles.real[k];
            poles.real.erase(poles.real.begin() + static_cast<std::ptrdiff_t>(k));
            a = pair_of(p.real(), partner);
        }

        // Nearest zero group: a conjugate pair, or the two nearest real zeros.
        Pair b;
        const bool have_complex = !zeros.complex.empty();
        const bool have_real = zeros.real.size() >= 2;
        double d_complex = INFINITY, d_real = INFINITY;
        std::size_t ic = 0;
        if (have_complex) {
            ic = nearest_index(zeros.complex, p);
            d_complex = std::abs(zeros.complex[ic] - p);
        }
        if (have_real) {
            d_real = std::abs(Complex(zeros.real[nearest_index(zeros.real, p)]) - p);
        }
        if (have_complex && d_complex <= d_real) {
            b = pair_of(zeros.complex[ic]);
            zeros.complex.erase(zeros.complex.begin() + static_cast<std::ptrdiff_t>(ic));
        } else {
            const auto [z1, z2] = take_two_real(zeros.real, p);
            b = pair_of(z1, z2);
        }
        reversed.push_back({1.0, b.c1, b.c2, 1.0, a.c1, a.c2});
    }
    std::vector<Section> sos(reversed.rbegin(), reversed.rend());
    // Zeros missing relative to the poles are at infinity (Zpk definition:
    // H(z) = k prod(z - z_i) / prod(z - p_i)), i.e. one sample of delay each.
    // They were paired as zeros at the origin above, which leaves an exact 0 as
    // last numerator coefficient of the sections that received them; each
    // delay shifts one such numerator: [b0, b1, 0] -> [0, b0, b1]. Delays
    // commute, so which section takes them does not matter. (scipy.signal.
    // zpk2sos instead keeps the zeros at the origin, i.e. returns z^m H.)
    std::size_t delays = f.poles.size() - f.zeros.size();
    for (auto it = sos.rbegin(); it != sos.rend() && delays > 0; ++it) {
        while (delays > 0 && (*it)[2] == 0.0 && ((*it)[0] != 0.0 || (*it)[1] != 0.0)) {
            (*it)[2] = (*it)[1];
            (*it)[1] = (*it)[0];
            (*it)[0] = 0.0;
            --delays;
        }
    }
    for (int i = 0; i < 3; ++i) sos.front()[static_cast<std::size_t>(i)] *= f.gain;
    return sos;
}

// ------------------------------------------------------------- IIR designs

Zpk iir_zpk(const IirSpec& spec) {
    const double fs = spec.sample_rate;
    if (!(fs > 0.0) || !std::isfinite(fs)) {  // Phase 9.1 audit, L27
        throw std::invalid_argument("sample rate must be positive and finite");
    }
    const bool band = spec.response == Response::bandpass || spec.response == Response::bandstop;
    if (spec.edges_hz.size() != (band ? 2u : 1u)) {
        throw std::invalid_argument(band ? "band filters need two edge frequencies" : "low/high-pass filters need one edge frequency");
    }
    for (double e : spec.edges_hz) {
        if (!(e > 0.0 && e < fs / 2)) {
            throw std::invalid_argument("edge frequencies must lie strictly between 0 and fs/2, got " + std::to_string(e));
        }
    }
    if (band && !(spec.edges_hz[0] < spec.edges_hz[1])) {
        throw std::invalid_argument("band edges must be ascending");
    }

    Zpk proto;
    switch (spec.family) {
        case IirFamily::butterworth: proto = butterworth_prototype(spec.order); break;
        case IirFamily::chebyshev1: proto = chebyshev1_prototype(spec.order, spec.passband_ripple_db); break;
        case IirFamily::chebyshev2: proto = chebyshev2_prototype(spec.order, spec.stopband_attenuation_db); break;
        case IirFamily::elliptic:
            proto = elliptic_prototype(spec.order, spec.passband_ripple_db, spec.stopband_attenuation_db);
            break;
    }

    // Pre-warp: the bilinear transform maps analog frequency W to digital
    // frequency f with W = 2 fs tan(pi f / fs).
    //
    // The analog design runs at a normalised rate of 2 (Nyquist = 1), as in
    // SciPy: the digital filter does not depend on the rate used here, since
    // scaling the analog frequencies and the bilinear rate together cancels.
    // With the real rate, the bilinear gain's product of 2 fs - p over all
    // poles reached ~1e397 for a 78-pole Chebyshev band-pass at 61 kHz and
    // overflowed: iir_sos returned NaN coefficients for orders >= 30 without
    // an error (Phase 9.8, fuzzing, SC-025).
    constexpr double design_rate = 2.0;
    std::vector<double> warped;
    for (double e : spec.edges_hz) warped.push_back(2.0 * design_rate * std::tan(pi * e / fs));

    Zpk analog;
    switch (spec.response) {
        case Response::lowpass: analog = lowpass_to_lowpass(proto, warped[0]); break;
        case Response::highpass: analog = lowpass_to_highpass(proto, warped[0]); break;
        case Response::bandpass:
            analog = lowpass_to_bandpass(proto, std::sqrt(warped[0] * warped[1]), warped[1] - warped[0]);
            break;
        case Response::bandstop:
            analog = lowpass_to_bandstop(proto, std::sqrt(warped[0] * warped[1]), warped[1] - warped[0]);
            break;
    }
    Zpk z = bilinear(analog, design_rate);
    // A result that is not finite is an error, never a filter (SC-025).
    auto finite = [](const Complex& c) { return std::isfinite(c.real()) && std::isfinite(c.imag()); };
    if (!std::isfinite(z.gain) || !std::all_of(z.poles.begin(), z.poles.end(), finite) ||
        !std::all_of(z.zeros.begin(), z.zeros.end(), finite)) {
        throw std::invalid_argument("iir design: the design is not representable in double precision (non-finite result)");
    }
    // Stability margin. A pole at radius 1 - d makes the gain near its angle
    // about 1/d, and rounding the coefficients to double changes d by O(u):
    // the realised response then deviates from the design by about u/d
    // relative there. Poles with d <= 2^-40 (u/d >= 1.2e-4) are rejected.
    // The previous check, |p| < 1, accepted d = 1.1e-16: elliptic(48, 0.5,
    // 20, 0.95) then peaked at |H| = 1.8e5 against a design maximum of 1, and
    // elliptic(64, 1, 60, 0.3) at +0.66 dB; the zpk output had no check at
    // all (Phase 9.2).
    constexpr double margin = 0x1p-40;
    for (const Complex& p : z.poles) {
        if (!(std::abs(p) < 1.0 - margin)) {
            throw std::invalid_argument("iir design: a pole lies within 2^-40 of the unit circle (or outside it), "
                                        "too close to be realised in double precision; lower the order or widen "
                                        "the band");
        }
    }
    return z;
}

std::vector<Section> iir_sos(const IirSpec& spec) {
    std::vector<Section> sos = zpk_to_sos(iir_zpk(spec));  // iir_zpk applies the pole margin
    // The poles can pass that margin and still not be realisable as
    // sections. A conjugate pair close to z = 1 (or -1) makes the quadratic
    // ill-conditioned: rounding a1 and a2 by u moves its roots by about
    // sqrt(u), far more than their distance to the circle. Chebyshev II of
    // order 2 at 397 dB put the pair 1e-10 from z = 1, so 1 + a1 + a2 =
    // |1 - p|^2 ~ 1e-20 was below the rounding, and the stored section was
    // unstable or not depending on the libm. 190 such designs were returned
    // (found by libFuzzer in CI, Phase 9.8, SC-030). Each section is checked
    // as stored, with the test analysis::is_stable uses.
    for (const Section& s : sos) {
        const double a1 = s[4] / s[3];
        const double a2 = s[5] / s[3];
        if (!(std::abs(a2) < 1.0 && std::abs(a1) < 1.0 + a2)) {
            throw std::invalid_argument("iir_sos: a second-order section is not stable once rounded to double precision "
                                        "(poles too close to z = 1 or -1); lower the order or the stopband attenuation, "
                                        "or move the band edges away from 0 and fs/2");
        }
    }
    return sos;
}

// ------------------------------------------------------------- FIR window method

std::vector<double> fir_window(std::span<const double> window, std::span<const double> edges_hz, Response response,
                               double sample_rate) {
    const std::size_t taps = window.size();
    if (taps == 0) {
        throw std::invalid_argument("fir_window: at least one tap is required");
    }
    if (!(sample_rate > 0.0) || !std::isfinite(sample_rate)) {  // Phase 9.1 audit, L27
        throw std::invalid_argument("sample rate must be positive and finite");
    }
    const bool band = response == Response::bandpass || response == Response::bandstop;
    if (edges_hz.size() != (band ? 2u : 1u)) {
        throw std::invalid_argument(band ? "band filters need two edge frequencies" : "low/high-pass filters need one edge frequency");
    }
    const double nyquist = sample_rate / 2;
    std::vector<double> edges;
    for (double e : edges_hz) {
        if (!(e > 0.0 && e < nyquist)) {
            throw std::invalid_argument("edge frequencies must lie strictly between 0 and fs/2");
        }
        edges.push_back(e / nyquist);
    }
    if (band && !(edges[0] < edges[1])) {
        throw std::invalid_argument("band edges must be ascending");
    }
    const bool passes_nyquist = response == Response::highpass || response == Response::bandstop;
    if (passes_nyquist && taps % 2 == 0) {
        throw std::invalid_argument("high-pass and band-stop FIR filters need an odd number of taps");
    }

    // Passbands as [left, right] intervals of normalised frequency (1 = Nyquist).
    std::vector<std::pair<double, double>> bands;
    switch (response) {
        case Response::lowpass: bands = {{0.0, edges[0]}}; break;
        case Response::highpass: bands = {{edges[0], 1.0}}; break;
        case Response::bandpass: bands = {{edges[0], edges[1]}}; break;
        case Response::bandstop: bands = {{0.0, edges[0]}, {edges[1], 1.0}}; break;
    }

    // Ideal response of a band [l, r]: r*sinc(r m) - l*sinc(l m), m = n - (N-1)/2.
    auto sinc = [](double x) { return x == 0.0 ? 1.0 : std::sin(pi * x) / (pi * x); };
    const double alpha = 0.5 * static_cast<double>(taps - 1);
    std::vector<double> h(taps, 0.0);
    for (std::size_t i = 0; i < taps; ++i) {
        const double m = static_cast<double>(i) - alpha;
        for (const auto& [l, r] : bands) {
            h[i] += r * sinc(r * m) - l * sinc(l * m);
        }
        h[i] *= window[i];
    }

    // Unit gain at DC (first band starts at 0), at Nyquist (it ends at 1), or
    // at the centre of the first band.
    const auto [l, r] = bands.front();
    const double f = l == 0.0 ? 0.0 : (r == 1.0 ? 1.0 : 0.5 * (l + r));
    double gain = 0.0;
    for (std::size_t i = 0; i < taps; ++i) {
        gain += h[i] * std::cos(pi * (static_cast<double>(i) - alpha) * f);
    }
    // A window that is all zero (or non-finite) gave h /= 0 and NaN taps
    // without an error (Phase 9.8, SC-029).
    if (!(std::isfinite(gain) && gain != 0.0)) {
        throw std::invalid_argument("fir_window: the windowed response has zero or non-finite gain (check the window)");
    }
    for (double& v : h) v /= gain;
    return h;
}

}  // namespace mddsp::design
