// Batch (row) bindings, ADR-0018. Every function takes 2-D arrays whose rows
// are signals (contiguous samples, any row stride: no copy is made here) and
// runs the 1-D C++ kernel for every row in C++, with the GIL released and,
// when `workers` > 1, rows split between threads. The Python package moves
// the requested axis last and reshapes to rows (python/mddsp/_layout.py).

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "mddsp/mddsp.hpp"

namespace py = pybind11;
using namespace mddsp;

namespace mddsp_bind {
std::shared_ptr<ThreadPool> pool_or_null(std::size_t workers);  // module.cpp
}

namespace {

template <typename V>
using Arr = py::array_t<V, 0>;

/// Enum arguments of the private bindings arrive as ints from the Python
/// layer; values outside the enum were cast unchecked (Phase 9.1 audit, L13).
template <typename E>
E enum_arg(int value, int count, const char* name) {
    if (value < 0 || value >= count) {
        throw py::value_error(std::string(name) + ": invalid value " + std::to_string(value));
    }
    return static_cast<E>(value);
}

/// RowView over a 2-D array without copying: inner stride must be one
/// element, the row stride a non-negative multiple of the element size.
template <typename V, typename A>
RowView<V> rows_of_array(A& a, const char* name, bool writable) {
    if (a.ndim() != 2) throw py::value_error(std::string(name) + ": expected a 2-D array (rows, samples)");
    const auto rows = static_cast<std::size_t>(a.shape(0));
    const auto n = static_cast<std::size_t>(a.shape(1));
    const auto item = static_cast<py::ssize_t>(sizeof(V));
    if (writable && !a.writeable()) throw py::value_error(std::string(name) + ": array is read-only");
    if (rows == 0 || n == 0) {  // nothing is read or written; strides of empty arrays are arbitrary
        return RowView<V>(static_cast<V*>(const_cast<void*>(static_cast<const void*>(a.data()))), rows, n, n);
    }
    if (n > 1 && a.strides(1) != item) throw py::value_error(std::string(name) + ": samples must be contiguous");
    const py::ssize_t rs = a.strides(0);
    // Read-only rows may overlap or repeat (sliding windows, broadcasting):
    // reading them is safe. Writable rows must not overlap.
    if (rows > 1 && (rs < 0 || rs % item != 0 || (writable && static_cast<std::size_t>(rs / item) < n))) {
        throw py::value_error(std::string(name) + (writable ? ": rows overlap or have an unsupported stride"
                                                            : ": unsupported row stride"));
    }
    if (writable && !a.writeable()) throw py::value_error(std::string(name) + ": array is read-only");
    const std::size_t stride = rows > 1 ? static_cast<std::size_t>(rs / item) : n;
    auto* data = static_cast<V*>(const_cast<void*>(static_cast<const void*>(a.data())));
    return RowView<V>(data, rows, n, stride);
}

/// The whole of a coefficient array (taps, sections, window, kernel, bank) as
/// a span. These private bindings take py::array_t without c_style, so a
/// strided view used to be read as if it were contiguous: an out-of-bounds
/// read (Phase 9.1 audit, L12). Non-contiguous arrays are rejected.
template <typename V, int Flags>
std::span<const V> contiguous(const py::array_t<V, Flags>& a, const char* name) {
    if (a.size() > 1 && !(a.flags() & py::array::c_style)) {
        throw py::value_error(std::string(name) + ": array must be C-contiguous");
    }
    return {a.data(), static_cast<std::size_t>(a.size())};
}

template <typename T>
RowView<const T> in_rows(const Arr<T>& a, const char* name) {
    return rows_of_array<const T>(a, name, false);
}
template <typename T>
RowView<T> out_rows(Arr<T>& a, const char* name) {
    return rows_of_array<T>(a, name, true);
}

/// Per-thread scratch memory of at least `size` values, reused across calls
/// (grows, never shrinks; freed when the thread ends). Each pool thread and
/// the calling thread have their own, so rows run in parallel without
/// sharing it.
template <typename V>
std::span<V> scratch(std::size_t size) {
    thread_local AlignedVector<V> buffer;
    if (buffer.size() < size) buffer.resize(size);
    return {buffer.data(), size};
}

template <typename A, typename B>
void require_disjoint(const RowView<A>& in, const RowView<B>& out, const char* where) {
    if (ranges_intersect(in, out)) throw py::value_error(std::string(where) + ": input and output overlap");
}

void require_rows(std::size_t got, std::size_t want, const char* name) {
    if (got != want) throw py::value_error(std::string(name) + ": row count mismatch");
}

template <typename T>
void run_rows(std::size_t rows, std::size_t workers, const std::function<void(std::size_t)>& f) {
    const auto pool = mddsp_bind::pool_or_null(workers);
    py::gil_scoped_release release;
    for_each_row(rows, pool.get(), f);
}

template <Real T>
void bind_type(py::module_& m, const char* type_suffix) {
    using C = Complex<T>;
    auto name = [&](const char* base) { return std::string(base) + "_" + type_suffix; };

    // ---- filtering, zero initial state per row (in == out allowed)
    m.def(name("rows_sosfilt").c_str(), [](const Arr<T>& sos, const Arr<T>& x, Arr<T>& y, std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<T>(y, "out");
        require_rows(out.rows(), in.rows(), "out");
        require_same_or_disjoint(in, out, "sosfilt");
        const std::span<const T> coeffs = contiguous(sos, "sos");
        const SosFilter<T> prototype(coeffs);
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            SosFilter<T> f = prototype;
            f.process(in.row(r), out.row(r));
        });
    });
    if constexpr (std::is_same_v<T, float>) {
        // Recursive filters on float32 signals in double arithmetic: float64
        // coefficients and state, samples widened in chunks of 512 through
        // per-thread scratch and rounded back on output, so no copy of the
        // signal is made (Phase 9.2: rounding narrow-band coefficients and
        // state to float halved a low-pass DC gain).
        auto widened = [](auto prototype, const RowView<const float>& in, const RowView<float>& out,
                          std::size_t workers) {
            run_rows<float>(in.rows(), workers, [&](std::size_t r) {
                auto f = prototype;
                const auto src = in.row(r);
                const auto dst = out.row(r);
                constexpr std::size_t chunk = 512;
                const std::span<double> buf = scratch<double>(chunk);
                for (std::size_t i = 0; i < src.size(); i += chunk) {
                    const std::size_t len = std::min(chunk, src.size() - i);
                    for (std::size_t k = 0; k < len; ++k) buf[k] = static_cast<double>(src[i + k]);
                    f.process(buf.first(len), buf.first(len));
                    for (std::size_t k = 0; k < len; ++k) dst[i + k] = static_cast<float>(buf[k]);
                }
            });
        };
        m.def("rows_sosfilt_widened_f32", [widened](const Arr<double>& sos, const Arr<float>& x, Arr<float>& y,
                                                     std::size_t workers) {
            const auto in = in_rows<float>(x, "x");
            const auto out = out_rows<float>(y, "out");
            require_rows(out.rows(), in.rows(), "out");
            require_same_or_disjoint(in, out, "sosfilt");
            widened(SosFilter<double>(contiguous(sos, "sos")), in, out, workers);
        });
        m.def("rows_lfilter_widened_f32", [widened](const Arr<double>& b, const Arr<double>& a, const Arr<float>& x,
                                                     Arr<float>& y, std::size_t workers) {
            const auto in = in_rows<float>(x, "x");
            const auto out = out_rows<float>(y, "out");
            require_rows(out.rows(), in.rows(), "out");
            require_same_or_disjoint(in, out, "lfilter");
            widened(IirFilter<double>(contiguous(b, "b"), contiguous(a, "a")), in, out, workers);
        });
    }
    m.def(name("rows_lfilter").c_str(), [](const Arr<T>& b, const Arr<T>& a, const Arr<T>& x, Arr<T>& y,
                                           std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<T>(y, "out");
        require_rows(out.rows(), in.rows(), "out");
        require_same_or_disjoint(in, out, "lfilter");
        const IirFilter<T> prototype(contiguous(b, "b"),
                                     contiguous(a, "a"));
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            IirFilter<T> f = prototype;
            f.process(in.row(r), out.row(r));
        });
    });
    m.def(name("rows_fir").c_str(), [](const Arr<T>& taps, const Arr<T>& x, Arr<T>& y, std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<T>(y, "out");
        require_rows(out.rows(), in.rows(), "out");
        require_same_or_disjoint(in, out, "fir_filter");
        const FirFilter<T> prototype(contiguous(taps, "taps"));
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            FirFilter<T> f = prototype;
            f.process(in.row(r), out.row(r));
        });
    });

    // ---- convolution / correlation with one kernel for every row (full mode)
    m.def(name("rows_convolve").c_str(), [](const Arr<T>& x, const Arr<T>& kernel, Arr<T>& y, int method,
                                            bool correlate_, std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<T>(y, "out");
        require_rows(out.rows(), in.rows(), "out");
        const std::span<const T> k = contiguous(kernel, "kernel");
        if (out.length() != in.length() + k.size() - 1) throw py::value_error("out: wrong length");
        if (ranges_intersect(in, out)) throw py::value_error("convolve: input and output overlap");
        const auto meth = enum_arg<ConvolutionMethod>(method, 3, "method");
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            correlate_ ? correlate<T>(in.row(r), k, out.row(r), meth) : convolve<T>(in.row(r), k, out.row(r), meth);
        });
    });

    // ---- resampling
    m.def(name("rows_resample_poly").c_str(), [](const Arr<T>& x, std::size_t up, std::size_t down, double beta,
                                                 Arr<T>& y, std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<T>(y, "out");
        require_rows(out.rows(), in.rows(), "out");
        if (ranges_intersect(in, out)) throw py::value_error("resample_poly: input and output overlap");
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            const auto v = resample_poly<T>(in.row(r), up, down, beta);
            if (v.size() != out.length()) throw std::logic_error("resample_poly: unexpected output length");
            std::copy(v.begin(), v.end(), out.row(r).begin());
        });
    });

    // ---- spectral estimation (one window for every row)
    m.def(name("rows_welch").c_str(), [](const Arr<T>& x, const Arr<T>& window, std::size_t overlap, double fs,
                                         int detrend, int scaling, Arr<T>& y, std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<T>(y, "out");
        require_rows(out.rows(), in.rows(), "out");
        require_disjoint(in, out, "welch");
        const std::span<const T> w = contiguous(window, "window");
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            spectral::welch<T>(in.row(r), w, overlap, fs, enum_arg<spectral::Detrend>(detrend, 2, "detrend"), enum_arg<spectral::Scaling>(scaling, 2, "scaling"), out.row(r));
        });
    });
    m.def(name("rows_csd").c_str(), [](const Arr<T>& x, const Arr<T>& yv, const Arr<T>& window, std::size_t overlap,
                                       double fs, int detrend, int scaling, Arr<C>& o, std::size_t workers) {
        const auto ix = in_rows<T>(x, "x");
        const auto iy = in_rows<T>(yv, "y");
        const auto out = out_rows<C>(o, "out");
        require_rows(iy.rows(), ix.rows(), "y");
        require_rows(out.rows(), ix.rows(), "out");
        require_disjoint(ix, out, "csd");
        require_disjoint(iy, out, "csd");
        const std::span<const T> w = contiguous(window, "window");
        run_rows<T>(ix.rows(), workers, [&](std::size_t r) {
            spectral::cross_spectral_density<T>(ix.row(r), iy.row(r), w, overlap, fs, enum_arg<spectral::Detrend>(detrend, 2, "detrend"),
                                      enum_arg<spectral::Scaling>(scaling, 2, "scaling"), out.row(r));
        });
    });
    m.def(name("rows_coherence").c_str(), [](const Arr<T>& x, const Arr<T>& yv, const Arr<T>& window,
                                             std::size_t overlap, double fs, int detrend, Arr<T>& o, std::size_t workers) {
        const auto ix = in_rows<T>(x, "x");
        const auto iy = in_rows<T>(yv, "y");
        const auto out = out_rows<T>(o, "out");
        require_rows(iy.rows(), ix.rows(), "y");
        require_rows(out.rows(), ix.rows(), "out");
        require_disjoint(ix, out, "coherence");
        require_disjoint(iy, out, "coherence");
        const std::span<const T> w = contiguous(window, "window");
        run_rows<T>(ix.rows(), workers, [&](std::size_t r) {
            spectral::coherence<T>(ix.row(r), iy.row(r), w, overlap, fs, enum_arg<spectral::Detrend>(detrend, 2, "detrend"), out.row(r));
        });
    });

    // ---- STFT: output rows hold frames x bins complex values
    m.def(name("rows_stft").c_str(), [](const Arr<T>& x, const Arr<T>& window, std::size_t hop, Arr<C>& o,
                                        std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<C>(o, "out");
        require_rows(out.rows(), in.rows(), "out");
        require_disjoint(in, out, "stft");
        const Stft<T> stft(contiguous(window, "window"), hop);
        if (out.length() != stft.frame_count(in.length()) * stft.bins()) throw py::value_error("out: wrong length");
        run_rows<T>(in.rows(), workers, [&](std::size_t r) { stft.analyze(in.row(r), out.row(r)); });
    });
    m.def(name("rows_istft").c_str(), [](const Arr<C>& z, const Arr<T>& window, std::size_t hop, Arr<T>& o,
                                         std::size_t workers) {
        const auto in = in_rows<C>(z, "spectra");
        const auto out = out_rows<T>(o, "out");
        require_rows(out.rows(), in.rows(), "out");
        require_disjoint(in, out, "istft");
        const Stft<T> stft(contiguous(window, "window"), hop);
        run_rows<T>(in.rows(), workers, [&](std::size_t r) { stft.synthesize(in.row(r), out.row(r)); });
    });

    // ---- audio features: (mel) spectrogram rows hold frames x filters
    m.def(name("rows_spectrogram").c_str(), [](const Arr<T>& x, std::size_t n_fft, std::size_t hop, bool center,
                                               double power, const py::array_t<double, py::array::c_style>& bank,
                                               std::size_t filters, Arr<T>& o, std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<T>(o, "out");
        require_rows(out.rows(), in.rows(), "out");
        require_disjoint(in, out, "spectrogram");
        audio::SpectrogramOptions opt;
        opt.n_fft = n_fft;
        opt.hop = hop;
        opt.center = center;
        opt.power = power;
        const std::span<const double> fb = contiguous(bank, "bank");
        // One plan for all rows; each thread reuses its own scratch memory and
        // writes straight into its output row (no per-row allocation or copy).
        const audio::SpectrogramPlan<T> plan(opt, fb, filters);
        if (out.length() != plan.output_size(in.length())) throw py::value_error("out: wrong length");
        const std::size_t ws_size = plan.workspace_size(in.length());
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            plan.execute(in.row(r), out.row(r), scratch<Complex<T>>(ws_size));
        });
    });
    m.def(name("rows_cepstral").c_str(), [](const Arr<T>& energies, std::size_t filters, std::size_t n, double top_db,
                                            Arr<T>& o, std::size_t workers) {
        const auto in = in_rows<T>(energies, "energies");
        const auto out = out_rows<T>(o, "out");
        require_rows(out.rows(), in.rows(), "out");
        require_disjoint(in, out, "cepstral");
        const audio::CepstralPlan<T> plan(filters, n, top_db);
        if (in.length() % filters != 0 || out.length() != in.length() / filters * n) {
            throw py::value_error("cepstral: energies must be frames x filters and out frames x n");
        }
        const std::size_t ws_size = plan.workspace_size(in.length() / filters);
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            plan.execute(in.row(r), out.row(r), scratch<Complex<T>>(ws_size));
        });
    });

    // ---- real FFT of rows with a cached plan, rows split between threads
    // (Phase 9: the 0.9 binding looped over rows on one thread). Each thread
    // reuses its own workspace; results are those of RealFftPlan per row.
    m.def(name("rows_rfft").c_str(), [](const RealFftPlan<T>& plan, const Arr<T>& x, Arr<C>& o, Normalization norm,
                                        std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<C>(o, "out");
        require_rows(out.rows(), in.rows(), "out");
        if (in.length() != plan.size() || out.length() != plan.spectrum_size()) {
            throw py::value_error("rfft: rows must have size() samples and out spectrum_size() bins");
        }
        require_disjoint(in, out, "rfft");
        const std::size_t ws = plan.workspace_size();
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            plan.forward(in.row(r), out.row(r), norm, scratch<C>(ws));
        });
    });
    m.def(name("rows_irfft").c_str(), [](const RealFftPlan<T>& plan, const Arr<C>& z, Arr<T>& o, Normalization norm,
                                         std::size_t workers) {
        const auto in = in_rows<C>(z, "spectra");
        const auto out = out_rows<T>(o, "out");
        require_rows(out.rows(), in.rows(), "out");
        if (in.length() != plan.spectrum_size() || out.length() != plan.size()) {
            throw py::value_error("irfft: rows must have spectrum_size() bins and out size() samples");
        }
        require_disjoint(in, out, "irfft");
        const std::size_t ws = plan.workspace_size();
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            plan.inverse(in.row(r), out.row(r), norm, scratch<C>(ws));
        });
    });

    // ---- FIR with one coefficient set per channel: row r uses taps[r % C]
    // (rows of a (..., C, n) array in C order cycle through the channels).
    m.def(name("rows_fir_bank").c_str(), [](const py::array_t<T, py::array::c_style>& taps, const Arr<T>& x, Arr<T>& y,
                                            std::size_t workers) {
        if (taps.ndim() != 2 || taps.shape(0) < 1 || taps.shape(1) < 1) {
            throw py::value_error("taps must have shape (channels, num_taps)");
        }
        const auto in = in_rows<T>(x, "x");
        const auto out = out_rows<T>(y, "out");
        require_rows(out.rows(), in.rows(), "out");
        require_same_or_disjoint(in, out, "fir_filter");
        const auto channels = static_cast<std::size_t>(taps.shape(0));
        const auto m_taps = static_cast<std::size_t>(taps.shape(1));
        if (in.rows() % channels != 0) throw py::value_error("rows must be a multiple of the number of channels");
        const std::span<const T> all_taps = contiguous(taps, "taps");
        std::vector<FirFilter<T>> prototypes;
        prototypes.reserve(channels);
        for (std::size_t c = 0; c < channels; ++c) {
            prototypes.emplace_back(all_taps.subspan(c * m_taps, m_taps));
        }
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            FirFilter<T> f = prototypes[r % channels];
            f.process(in.row(r), out.row(r));
        });
    });

    // ---- coefficient gradient of FIR filtering / convolution, per row:
    // out[r, k] = sum_n g[r, n] x[r, n - k], k < M, over the n where both
    // exist. Direct sum in double (L*M multiply-adds per row);
    // docs/math/differentiable-dsp.md section 6.
    m.def(name("rows_fir_tap_grad").c_str(), [](const Arr<T>& gr, const Arr<T>& xr, Arr<T>& o, std::size_t workers) {
        const auto g = in_rows<T>(gr, "grad");
        const auto x = in_rows<T>(xr, "x");
        const auto out = out_rows<T>(o, "out");
        require_rows(x.rows(), g.rows(), "x");
        require_rows(out.rows(), g.rows(), "out");
        require_disjoint(g, out, "fir_tap_grad");
        require_disjoint(x, out, "fir_tap_grad");
        const std::size_t ng = g.length(), nx = x.length(), m_taps = out.length();
        run_rows<T>(g.rows(), workers, [&](std::size_t r) {
            const T* gp = g.row(r).data();
            const T* xp = x.row(r).data();
            T* op = out.row(r).data();
            for (std::size_t k = 0; k < m_taps; ++k) {
                const std::size_t end = std::min(ng, nx + k);
                double acc = 0.0;
                for (std::size_t n = k; n < end; ++n) acc += static_cast<double>(gp[n]) * static_cast<double>(xp[n - k]);
                op[k] = static_cast<T>(acc);
            }
        });
    });

    // ---- per-row sum of squares accumulated in double (RMS normalisation)
    // Per row (m, s) with sum of squares = m^2 * s. Normally m = 1 and s the
    // plain double sum. When that sum overflows or loses its smallest terms
    // to underflow (|x| beyond about 1e154 or below about 1e-140), the row is
    // summed again as (x/m)^2 with m = max|x|: normalize_rms returned zeros
    // for inputs scaled by 1e160 and left 1e-170 inputs unscaled (Phase 9.2).
    m.def(name("rows_scaled_sum_squares").c_str(), [](const Arr<T>& x, std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        py::array_t<double> out({static_cast<py::ssize_t>(in.rows()), py::ssize_t{2}});
        double* o = out.mutable_data();
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            const std::span<const T> v = in.row(r);
            double acc[8] = {};
            std::size_t i = 0;
            for (; i + 8 <= v.size(); i += 8) {
                for (std::size_t k = 0; k < 8; ++k) acc[k] += static_cast<double>(v[i + k]) * static_cast<double>(v[i + k]);
            }
            for (std::size_t k = 0; i < v.size(); ++i, ++k) acc[k] += static_cast<double>(v[i]) * static_cast<double>(v[i]);
            const double s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            double m = 1.0, scaled = s;
            if (!(s >= 1e-280 && s <= 1e300)) {  // zero, tiny, huge, inf or NaN: recompute scaled
                double peak = 0;
                bool nan = false;
                for (const T e : v) {
                    const double a = std::abs(static_cast<double>(e));
                    nan = nan || std::isnan(a);
                    peak = std::max(peak, a);
                }
                if (nan) {
                    scaled = std::numeric_limits<double>::quiet_NaN();
                } else if (peak == 0 || std::isinf(peak)) {
                    m = 1.0;
                    scaled = peak == 0 ? 0.0 : std::numeric_limits<double>::infinity();
                } else {
                    m = peak;
                    double t = 0;
                    for (const T e : v) {
                        const double q = static_cast<double>(e) / peak;
                        t += q * q;
                    }
                    scaled = t;
                }
            }
            o[2 * r] = m;
            o[2 * r + 1] = scaled;
        });
        return out;
    });
    m.def(name("rows_sum_squares").c_str(), [](const Arr<T>& x, std::size_t workers) {
        const auto in = in_rows<T>(x, "x");
        py::array_t<double> out(static_cast<py::ssize_t>(in.rows()));
        double* o = out.mutable_data();
        run_rows<T>(in.rows(), workers, [&](std::size_t r) {
            // Eight independent double accumulators: the additions no longer
            // wait for each other (one chain was latency-bound, ~1 ns per
            // sample). Error bound of a double sum, n * 2^-53 relative.
            const std::span<const T> v = in.row(r);
            double acc[8] = {};
            std::size_t i = 0;
            for (; i + 8 <= v.size(); i += 8) {
                for (std::size_t k = 0; k < 8; ++k) acc[k] += static_cast<double>(v[i + k]) * static_cast<double>(v[i + k]);
            }
            for (std::size_t k = 0; i < v.size(); ++i, ++k) acc[k] += static_cast<double>(v[i]) * static_cast<double>(v[i]);
            o[r] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        });
        return out;
    });

    // ---- per-frame features of (frames, bins) arrays, native precision
    // (sums accumulated in double inside the kernels)
    auto frames_bins = [](const py::array_t<T, py::array::c_style>& s) {
        if (s.ndim() != 2) throw py::value_error("expected a 2-D (frames, bins) array");
        return std::pair{contiguous(s, "s"),
                         static_cast<std::size_t>(s.shape(1))};
    };
    auto vec = [](std::vector<T>&& v) {
        auto* heap = new std::vector<T>(std::move(v));
        py::capsule owner(heap, [](void* p) { delete static_cast<std::vector<T>*>(p); });
        return py::array_t<T>(static_cast<py::ssize_t>(heap->size()), heap->data(), owner);
    };
    using CArr = py::array_t<T, py::array::c_style>;
    m.def(name("spectral_centroid").c_str(), [=](const CArr& s, double fs, std::size_t n_fft) {
        auto [d, b] = frames_bins(s);
        return vec(audio::spectral_centroid<T>(d, b, fs, n_fft));
    });
    m.def(name("spectral_rolloff").c_str(), [=](const CArr& s, double fs, std::size_t n_fft, double fraction) {
        auto [d, b] = frames_bins(s);
        return vec(audio::spectral_rolloff<T>(d, b, fs, n_fft, fraction));
    });
    m.def(name("spectral_flux").c_str(), [=](const CArr& s) {
        auto [d, b] = frames_bins(s);
        return vec(audio::spectral_flux<T>(d, b));
    });
    m.def(name("spectral_entropy").c_str(), [=](const CArr& s) {
        auto [d, b] = frames_bins(s);
        return vec(audio::spectral_entropy<T>(d, b));
    });
    m.def(name("spectral_flatness").c_str(), [=](const CArr& s) {
        auto [d, b] = frames_bins(s);
        return vec(audio::spectral_flatness<T>(d, b));
    });
    m.def(name("autocorrelation").c_str(), [=](const CArr& x, int scaling) {
        if (x.ndim() != 1) throw py::value_error("x must be 1-D");
        return vec(audio::autocorrelation<T>(contiguous(x, "x"),
                                             enum_arg<audio::AutocorrelationScaling>(scaling, 3, "scaling")));
    });
    // in place on a C-contiguous array the caller owns (Python passes a copy)
    m.def(name("power_to_db_inplace").c_str(), [](CArr& s, double ref, double amin, double top_db) {
        if (!s.writeable()) throw py::value_error("array is read-only");
        audio::power_to_db<T>(std::span<T>(s.mutable_data(), static_cast<std::size_t>(s.size())), ref, amin, top_db);
    });

    // ---- multichannel streaming filters: one state per channel
    auto bank = [&](auto tag, const char* cls) {
        using F = decltype(tag);
        py::class_<FilterBank<F>>(m, (std::string(cls) + "_" + type_suffix).c_str())
            .def_property_readonly("channels", &FilterBank<F>::channels)
            .def("reset", &FilterBank<F>::reset)
            .def("process", [](FilterBank<F>& b, const Arr<T>& x, Arr<T>& y, std::size_t workers) {
                const auto in = in_rows<T>(x, "x");
                const auto out = out_rows<T>(y, "out");
                const auto pool = mddsp_bind::pool_or_null(workers);
                py::gil_scoped_release release;
                b.process(in, out, pool.get());
            });
    };
    bank(FirFilter<T>(std::vector<T>{T{1}}), "FirBank");
    bank(SosFilter<T>(std::vector<T>{T{1}, T{0}, T{0}, T{1}, T{0}, T{0}}), "SosBank");
    bank(IirFilter<T>(std::vector<T>{T{1}}, std::vector<T>{T{1}}), "IirBank");
    m.def(name("make_fir_bank").c_str(), [](const Arr<T>& taps, std::size_t channels) {
        return FilterBank<FirFilter<T>>(FirFilter<T>(contiguous(taps, "taps")),
                                        channels);
    });
    m.def(name("make_sos_bank").c_str(), [](const Arr<T>& sos, std::size_t channels) {
        return FilterBank<SosFilter<T>>(SosFilter<T>(contiguous(sos, "sos")),
                                        channels);
    });
    m.def(name("make_iir_bank").c_str(), [](const Arr<T>& b, const Arr<T>& a, std::size_t channels) {
        return FilterBank<IirFilter<T>>(
            IirFilter<T>(contiguous(b, "b"),
                         contiguous(a, "a")),
            channels);
    });
}

}  // namespace

namespace mddsp_bind {
void bind_batch(py::module_& m) {
    m.def("spectrogram_frames", [](std::size_t length, std::size_t n_fft, std::size_t hop, bool center) {
        audio::SpectrogramOptions opt;
        opt.n_fft = n_fft;
        opt.hop = hop;
        opt.center = center;
        return audio::frame_count(length, opt);
    });
    bind_type<float>(m, "f32");
    bind_type<double>(m, "f64");
}
}  // namespace mddsp_bind
