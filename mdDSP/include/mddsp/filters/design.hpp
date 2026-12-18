#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace mddsp::design {

// Filter design is done in double precision; the resulting coefficients can be
// rounded to float for filtering. Design is separate from application
// (filter.hpp): a design function returns coefficients, never a filter object.
//
// IIR designs follow the classical route
//   analog low-pass prototype (cutoff 1 rad/s)
//   -> analog frequency transformation (with pre-warped edges)
//   -> bilinear transformation
//   -> pairing into second-order sections,
// keeping poles and zeros explicit (zero-pole-gain form) until the last step,
// because expanding a high-order filter into polynomial coefficients b, a is
// ill-conditioned. See docs/mathematics/digital-filters.md.

using Complex = std::complex<double>;

/// H(s) = gain * prod(s - z) / prod(s - p), or the same in z for digital filters.
struct Zpk {
    std::vector<Complex> zeros;
    std::vector<Complex> poles;
    double gain = 1.0;
};

/// One second-order section in scipy row layout [b0, b1, b2, a0, a1, a2], a0 = 1.
using Section = std::array<double, 6>;

enum class Response { lowpass, highpass, bandpass, bandstop };

// ---- analog prototypes, passband edge at 1 rad/s

Zpk butterworth_prototype(int order);
/// Equiripple passband with peak-to-peak ripple `passband_ripple_db`.
Zpk chebyshev1_prototype(int order, double passband_ripple_db);
/// Equiripple stopband at least `stopband_attenuation_db` below the passband;
/// the stopband edge is at 1 rad/s.
Zpk chebyshev2_prototype(int order, double stopband_attenuation_db);
/// Equiripple passband and stopband (Cauer); passband edge at 1 rad/s.
Zpk elliptic_prototype(int order, double passband_ripple_db, double stopband_attenuation_db);

// ---- analog frequency transformations (angular frequencies in rad/s)

Zpk lowpass_to_lowpass(const Zpk& prototype, double cutoff);
Zpk lowpass_to_highpass(const Zpk& prototype, double cutoff);
Zpk lowpass_to_bandpass(const Zpk& prototype, double center, double bandwidth);
Zpk lowpass_to_bandstop(const Zpk& prototype, double center, double bandwidth);

/// Bilinear transformation s = 2 fs (z - 1)/(z + 1).
Zpk bilinear(const Zpk& analog, double sample_rate);

/// Pairs poles and zeros into real second-order sections. Poles closest to the
/// unit circle are paired with their nearest zeros and placed in the last
/// sections, the ordering recommended to limit intermediate gain and noise
/// (Jackson 1996).
/// Requires the zeros and poles to come in complex-conjugate pairs.
std::vector<Section> zpk_to_sos(const Zpk& digital);

enum class IirFamily { butterworth, chebyshev1, chebyshev2, elliptic };

struct IirSpec {
    IirFamily family = IirFamily::butterworth;
    int order = 4;
    Response response = Response::lowpass;
    /// Band edges in Hz: one for low/high-pass, two (ascending) for band filters.
    /// For chebyshev2 the edges are stopband edges, otherwise passband edges.
    std::vector<double> edges_hz;
    double sample_rate = 2.0;
    double passband_ripple_db = 1.0;
    double stopband_attenuation_db = 40.0;
};

/// Digital IIR filter in zero-pole-gain form. Band filters have twice the
/// prototype order. Edges are pre-warped so that they map exactly onto the
/// requested digital frequencies.
Zpk iir_zpk(const IirSpec& spec);
std::vector<Section> iir_sos(const IirSpec& spec);

/// Window-method linear-phase FIR (as scipy.signal.firwin): the ideal
/// impulse response of the requested bands, truncated to `window.size()` taps
/// centred at (N-1)/2, multiplied by `window` (normally symmetric), and scaled
/// to unit gain at the centre of the first passband. High-pass and band-stop
/// responses need an odd number of taps (a type II filter is zero at Nyquist).
std::vector<double> fir_window(std::span<const double> window, std::span<const double> edges_hz,
                               Response response, double sample_rate);

}  // namespace mddsp::design
