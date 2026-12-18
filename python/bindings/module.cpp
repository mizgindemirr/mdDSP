// pybind11 bindings for the mdDSP C++ library.
//
// Classes and functions exist once per sample type (suffix F32/F64 for real,
// C64/C128 for complex data). The Python package in python/mddsp chooses the
// type, converts arguments and documents the user-facing API; this module only
// adapts NumPy arrays to spans. It releases the GIL around the batch kernels,
// transforms and filters, but not around every function (about 15 short ones
// keep it; Phase 9.1 audit, Q9).

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <functional>
#include <cstdint>
#include <memory>
#include <mutex>

#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "mddsp/backends/cuda.hpp"
#include "mddsp/mddsp.hpp"
#include "mddsp/tuning/fft_cost_model.hpp"

namespace py = pybind11;
using namespace mddsp;

namespace {

/// A std::vector result as a NumPy array without copying through Python
/// objects: the vector is moved into a capsule that owns the memory. (The
/// former to_array(v) built one Python float per element, which
/// cost 13x the computation for resample_poly, audit report §4.)
template <typename V>
py::array_t<V> to_array(std::vector<V> v) {
    auto* owned = new std::vector<V>(std::move(v));
    py::capsule owner(owned, [](void* q) { delete static_cast<std::vector<V>*>(q); });
    return py::array_t<V>({static_cast<py::ssize_t>(owned->size())}, {static_cast<py::ssize_t>(sizeof(V))},
                          owned->data(), owner);
}


/// Inputs: converted (copied) only if not already C-contiguous with dtype V.
template <typename V>
using In = py::array_t<V, py::array::c_style | py::array::forcecast>;

/// Outputs supplied by the caller are never converted (no forcecast, and bound
/// with noconvert()): a conversion would write into a temporary.
template <typename V>
using Out = py::array_t<V, 0>;

template <typename V>
std::span<const V> flat(const In<V>& a) {
    return {a.data(), static_cast<std::size_t>(a.size())};
}

template <typename V>
std::span<const V> vector_1d(const In<V>& a, const char* name) {
    if (a.ndim() != 1) {
        throw py::value_error(std::string(name) + " must be a 1-D array, got " + std::to_string(a.ndim()) +
                              " dimensions");
    }
    return flat(a);
}

template <typename V>
std::span<V> writable(Out<V>& a) {
    if (!(a.flags() & py::array::c_style) || !a.writeable()) {
        throw py::value_error("out must be a writeable, C-contiguous array");
    }
    return {a.mutable_data(), static_cast<std::size_t>(a.size())};
}

template <typename V>
Out<V> empty(std::vector<py::ssize_t> shape) {
    return Out<V>(shape);
}

std::vector<design::Section> sections_from(const In<double>& sos) {
    if (sos.ndim() != 2 || sos.shape(1) != 6) {
        throw py::value_error("sos must have shape (n_sections, 6)");
    }
    std::vector<design::Section> out(static_cast<std::size_t>(sos.shape(0)));
    const double* d = sos.data();
    for (std::size_t s = 0; s < out.size(); ++s)
        for (std::size_t i = 0; i < 6; ++i) out[s][i] = d[6 * s + i];
    return out;
}

Out<double> sections_to_array(const std::vector<design::Section>& sos) {
    auto out = empty<double>({static_cast<py::ssize_t>(sos.size()), 6});
    double* d = out.mutable_data();
    for (std::size_t s = 0; s < sos.size(); ++s)
        for (std::size_t i = 0; i < 6; ++i) d[6 * s + i] = sos[s][i];
    return out;
}

py::tuple zpk_to_tuple(const design::Zpk& f) {
    return py::make_tuple(to_array(f.zeros), to_array(f.poles), f.gain);
}

/// Thread pool for `threads` threads, clamped to the hardware threads.
/// Pools are created on first use and cached (creating threads per call would
/// cost about a millisecond). The cached pools hold at most twice the hardware
/// threads in total: the least recently used are dropped first, so a program
/// that alternates two sizes keeps both. A dropped pool that another call is
/// still using lives until that call returns. Before this bound, every
/// distinct `workers` value kept its own pool for the life of the process
/// (audit M1).
std::shared_ptr<ThreadPool> pool_for(std::size_t threads) {
    static std::mutex mutex;
    static std::vector<std::pair<std::size_t, std::shared_ptr<ThreadPool>>> pools;  // most recent last
    const std::size_t hardware = std::max(1u, std::thread::hardware_concurrency());
    threads = std::clamp<std::size_t>(threads, 1, hardware);
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = pools.begin(); it != pools.end(); ++it) {
        if (it->first == threads) {
            std::rotate(it, it + 1, pools.end());
            return pools.back().second;
        }
    }
    auto pool = std::make_shared<ThreadPool>(threads);
    pools.emplace_back(threads, pool);
    std::size_t total = 0;
    for (const auto& p : pools) total += p.first;
    while (total > 2 * hardware && pools.size() > 1) {
        total -= pools.front().first;
        pools.erase(pools.begin());
    }
    return pool;
}

/// The most recently used plans of type P by size (at most 16 per type, as
/// the Python-level FFT plan cache). Plans are immutable and thread-safe.
template <typename P>
std::shared_ptr<const P> cached_plan(std::size_t size) {
    static std::mutex mutex;
    static std::vector<std::pair<std::size_t, std::shared_ptr<const P>>> cache;  // most recent last
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = cache.begin(); it != cache.end(); ++it) {
        if (it->first == size) {
            auto entry = *it;
            cache.erase(it);
            cache.push_back(entry);
            return entry.second;
        }
    }
    auto plan = std::make_shared<const P>(size);
    if (cache.size() == 16) cache.erase(cache.begin());
    cache.emplace_back(size, plan);
    return plan;
}

/// Checks that `total` values form whole rows of length `row`.
std::size_t rows_of(std::size_t total, std::size_t row, const char* name) {
    if (row == 0 || total % row != 0) {
        throw py::value_error(std::string(name) + ": size " + std::to_string(total) + " is not a multiple of " +
                              std::to_string(row));
    }
    return total / row;
}

// ------------------------------------------------------------------ transforms

template <Real T>
void bind_fft(py::module_& m, const char* name) {
    py::class_<FftPlan<T>>(m, name)
        .def(py::init<std::size_t, FftTraversal>(), py::arg("size"), py::arg("traversal"))
        .def_property_readonly("size", &FftPlan<T>::size)
        .def_property_readonly("traversal", &FftPlan<T>::traversal)
        .def_property_readonly("algorithm", &FftPlan<T>::algorithm)
        .def(
            "execute",
            [](const FftPlan<T>& plan, const In<Complex<T>>& x, Out<Complex<T>>& out, Direction dir,
               Normalization norm, std::size_t workers) {
                const auto in = flat(x);
                const auto dst = writable(out);
                if (dst.size() != in.size()) throw py::value_error("out must have the same size as x");
                const std::size_t n = plan.size();
                const std::size_t rows = rows_of(in.size(), n, "FftPlan.execute");
                if (workers == 0) throw py::value_error("workers must be at least 1");
                // Row-by-row execution checks each row only: reject arrays that
                // overlap by whole rows (same array = in place, allowed).
                const std::less<const Complex<T>*> before;
                if (in.data() != dst.data() && before(in.data(), dst.data() + dst.size()) &&
                    before(dst.data(), in.data() + in.size())) {
                    throw py::value_error("FftPlan.execute: x and out overlap");
                }
                py::gil_scoped_release release;
                if (workers > 1 && rows > 1) {
                    plan.execute_batch(in, dst, dir, norm, *pool_for(workers));
                } else if (workers > 1) {
                    plan.execute(in, dst, dir, norm, *pool_for(workers));
                } else {
                    for (std::size_t r = 0; r < rows; ++r) plan.execute(in.subspan(r * n, n), dst.subspan(r * n, n), dir, norm);
                }
            },
            py::arg("x"), py::arg("out").noconvert(), py::arg("direction"), py::arg("norm"), py::arg("workers") = 1);
}

template <Real T>
void bind_cuda_fft(py::module_& m, const char* name) {
    py::class_<cuda::FftPlan<T>>(m, name)
        .def(py::init<std::size_t>(), py::arg("size"))
        .def(py::init([](std::size_t size, int device) {
                 const cuda::DeviceGuard guard(device);
                 return cuda::FftPlan<T>(size);
             }),
             py::arg("size"), py::arg("device"))
        .def_property_readonly("size", &cuda::FftPlan<T>::size)
        .def_property_readonly("passes", &cuda::FftPlan<T>::passes)
        .def_property_readonly("device", &cuda::FftPlan<T>::device)
        .def("workspace_size", &cuda::FftPlan<T>::workspace_size, py::arg("batch"))
        .def(
            "execute_device",
            // Raw device addresses (integers) from DLPack / __cuda_array_interface__ /
            // torch.Tensor.data_ptr(); `stream` is a cudaStream_t as an integer.
            // Makes the plan's device current in mdDSP's runtime for the call.
            [](const cuda::FftPlan<T>& plan, std::uintptr_t in, std::uintptr_t out, std::size_t batch, Direction dir,
               Normalization norm, std::uintptr_t workspace, std::uintptr_t stream) {
                py::gil_scoped_release release;
                const cuda::DeviceGuard guard(plan.device());
                plan.execute_device(reinterpret_cast<const Complex<T>*>(in), reinterpret_cast<Complex<T>*>(out), batch,
                                    dir, norm, reinterpret_cast<Complex<T>*>(workspace), reinterpret_cast<void*>(stream));
            },
            py::arg("input"), py::arg("output"), py::arg("batch"), py::arg("direction"), py::arg("norm"),
            py::arg("workspace"), py::arg("stream"))
        .def(
            "execute",
            [](const cuda::FftPlan<T>& plan, const In<Complex<T>>& x, Out<Complex<T>>& out, Direction dir,
               Normalization norm) {
                const auto in = flat(x);
                const auto dst = writable(out);
                if (dst.size() != in.size()) throw py::value_error("out must have the same size as x");
                rows_of(in.size(), plan.size(), "CudaFftPlan.execute");
                py::gil_scoped_release release;
                // As execute_device: the plan's device is made current, so a
                // plan built for device 1 is not run with device 0's pool
                // and stream (Phase 9.8, SC-015).
                const cuda::DeviceGuard guard(plan.device());
                plan.execute(in, dst, dir, norm);
            },
            py::arg("x"), py::arg("out").noconvert(), py::arg("direction"), py::arg("norm"));
}

template <Real T>
void bind_graph(py::module_& m, const char* name) {
    using G = Graph<T>;
    py::class_<G>(m, name)
        .def(py::init<std::size_t>(), py::arg("block_size"))
        .def_property_readonly("block_size", &G::block_size)
        .def("input", &G::input)
        .def("output", &G::output, py::arg("value"))
        .def("add_fir", [](G& g, typename G::Node in, const In<T>& taps, FirMethod method) {
            return g.add_fir(in, flat(taps), method);
        }, py::arg("value"), py::arg("taps"), py::arg("method"))
        // Sections always in double: a float32 graph filters in double (B2).
        .def("add_sos", [](G& g, typename G::Node in, const In<double>& sos) { return g.add_sos(in, flat(sos)); },
             py::arg("value"), py::arg("sos"))
        .def("add_gain", &G::add_gain)
        .def("add_offset", &G::add_offset)
        .def("add_clip", &G::add_clip)
        .def("add_abs", &G::add_abs)
        .def("add_square", &G::add_square)
        .def("add_sum", &G::add_sum)
        .def("add_product", &G::add_product)
        .def("add_mix", &G::add_mix)
        .def("set_fir_cost_model", &G::set_fir_cost_model)
        .def("compile", &G::compile)
        .def_property_readonly("compiled", &G::compiled)
        .def_property_readonly("buffer_count", &G::buffer_count)
        .def("describe", &G::describe)
        .def("reset", &G::reset)
        .def("set_profiling", &G::set_profiling)
        .def("clear_profile", &G::clear_profile)
        .def("profile", [](const G& g) {
            py::list out;
            for (const auto& s : g.profile()) out.append(py::make_tuple(s.name, s.calls, s.total_ns));
            return out;
        })
        .def("process", [](G& g, const std::vector<In<T>>& inputs, std::vector<Out<T>>& outputs) {
            std::vector<std::span<const T>> ins;
            std::vector<std::span<T>> outs;
            for (const auto& a : inputs) ins.push_back(flat(a));
            for (auto& a : outputs) outs.push_back(writable(a));
            py::gil_scoped_release release;
            g.process(std::span<const std::span<const T>>(ins), std::span<const std::span<T>>(outs));
        }, py::arg("inputs"), py::arg("outputs"));
}

template <Real T>
void bind_real_fft(py::module_& m, const char* name) {
    py::class_<RealFftPlan<T>>(m, name)
        .def(py::init<std::size_t>(), py::arg("size"))
        .def_property_readonly("size", &RealFftPlan<T>::size)
        .def(
            "forward",
            [](const RealFftPlan<T>& plan, const In<T>& x, Out<Complex<T>>& out, Normalization norm) {
                const auto in = flat(x);
                const auto dst = writable(out);
                const std::size_t n = plan.size(), b = plan.spectrum_size();
                const std::size_t rows = rows_of(in.size(), n, "RealFftPlan.forward");
                if (dst.size() != rows * b) throw py::value_error("out has the wrong size");
                py::gil_scoped_release release;
                for (std::size_t r = 0; r < rows; ++r) plan.forward(in.subspan(r * n, n), dst.subspan(r * b, b), norm);
            },
            py::arg("x"), py::arg("out").noconvert(), py::arg("norm"))
        .def(
            "inverse",
            [](const RealFftPlan<T>& plan, const In<Complex<T>>& x, Out<T>& out, Normalization norm) {
                const auto in = flat(x);
                const auto dst = writable(out);
                const std::size_t n = plan.size(), b = plan.spectrum_size();
                const std::size_t rows = rows_of(in.size(), b, "RealFftPlan.inverse");
                if (dst.size() != rows * n) throw py::value_error("out has the wrong size");
                py::gil_scoped_release release;
                for (std::size_t r = 0; r < rows; ++r) plan.inverse(in.subspan(r * b, b), dst.subspan(r * n, n), norm);
            },
            py::arg("x"), py::arg("out").noconvert(), py::arg("norm"));
}

template <Real T>
Out<Complex<T>> py_dft(const In<Complex<T>>& x, Direction direction, Normalization norm) {
    const auto in = vector_1d(x, "x");
    auto result = empty<Complex<T>>({static_cast<py::ssize_t>(in.size())});
    const auto dst = writable(result);
    py::gil_scoped_release release;
    dft<T>(in, dst, direction, norm);
    return result;
}

template <Real T>
void bind_stft(py::module_& m, const char* name) {
    py::class_<Stft<T>>(m, name)
        .def(py::init([](const In<T>& window, std::size_t hop) { return Stft<T>(vector_1d(window, "window"), hop); }),
             py::arg("window"), py::arg("hop"))
        .def_property_readonly("frame_size", &Stft<T>::frame_size)
        .def_property_readonly("hop", &Stft<T>::hop)
        .def("analyze",
             [](const Stft<T>& s, const In<T>& x) {
                 const auto in = vector_1d(x, "x");
                 const std::size_t frames = s.frame_count(in.size());
                 auto out = empty<Complex<T>>({static_cast<py::ssize_t>(frames), static_cast<py::ssize_t>(s.bins())});
                 const auto dst = writable(out);
                 py::gil_scoped_release release;
                 s.analyze(in, dst);
                 return out;
             })
        .def("synthesize", [](const Stft<T>& s, const In<Complex<T>>& spectra) {
            if (spectra.ndim() != 2 || static_cast<std::size_t>(spectra.shape(1)) != s.bins()) {
                throw py::value_error("expected an array of shape (frames, " + std::to_string(s.bins()) + ")");
            }
            const auto in = flat(spectra);
            auto out = empty<T>({static_cast<py::ssize_t>(s.signal_length(static_cast<std::size_t>(spectra.shape(0))))});
            const auto dst = writable(out);
            py::gil_scoped_release release;
            s.synthesize(in, dst);
            return out;
        });
    m.def((std::string("satisfies_cola_") + (sizeof(T) == 4 ? "f32" : "f64")).c_str(),
          [](const In<T>& w, std::size_t hop, double tol) { return satisfies_cola<T>(vector_1d(w, "window"), hop, tol); });
    m.def((std::string("satisfies_nola_") + (sizeof(T) == 4 ? "f32" : "f64")).c_str(),
          [](const In<T>& w, std::size_t hop) { return satisfies_nola<T>(vector_1d(w, "window"), hop); });
}

// ------------------------------------------------------------------ convolution

template <Real T>
void bind_convolution(py::module_& m, const char* suffix) {
    using Fn = void (*)(std::span<const T>, std::span<const T>, std::span<T>, ConvolutionMethod);
    auto full = [](Fn f) {
        return [f](const In<T>& a, const In<T>& b, ConvolutionMethod method) {
            const auto sa = vector_1d(a, "a");
            const auto sb = vector_1d(b, "b");
            if (sa.empty() || sb.empty()) throw py::value_error("inputs must not be empty");
            auto out = empty<T>({static_cast<py::ssize_t>(sa.size() + sb.size() - 1)});
            const auto dst = writable(out);
            py::gil_scoped_release release;
            f(sa, sb, dst, method);
            return out;
        };
    };
    m.def((std::string("convolve_") + suffix).c_str(), full(&convolve<T>));
    m.def((std::string("correlate_") + suffix).c_str(), full(&correlate<T>));
    m.def((std::string("circular_convolve_") + suffix).c_str(),
          [](const In<T>& a, const In<T>& b, ConvolutionMethod method) {
              const auto sa = vector_1d(a, "a");
              const auto sb = vector_1d(b, "b");
              auto out = empty<T>({static_cast<py::ssize_t>(sa.size())});
              const auto dst = writable(out);
              py::gil_scoped_release release;
              circular_convolve<T>(sa, sb, dst, method);
              return out;
          });
}

// ------------------------------------------------------------------ filters

template <typename F, Real T>
void bind_process(py::class_<F>& cls) {
    cls.def(
           "process",
           [](F& f, const In<T>& x, Out<T>& out) {
               const auto in = vector_1d(x, "x");
               const auto dst = writable(out);
               py::gil_scoped_release release;
               f.process(in, dst);
           },
           py::arg("x"), py::arg("out").noconvert())
        .def("reset", &F::reset);
}

template <Real T>
void bind_filters(py::module_& m, const char* suffix) {
    py::class_<FirFilter<T>> fir(m, (std::string("FirFilter") + suffix).c_str());
    fir.def(py::init([](const In<T>& taps) { return FirFilter<T>(vector_1d(taps, "taps")); }));
    bind_process<FirFilter<T>, T>(fir);

    py::class_<SosFilter<T>> sos(m, (std::string("SosFilter") + suffix).c_str());
    sos.def(py::init([](const In<T>& s) {
        if (s.ndim() != 2 || s.shape(1) != 6) throw py::value_error("sos must have shape (n_sections, 6)");
        return SosFilter<T>(flat(s));
    }));
    sos.def_property_readonly("sections", &SosFilter<T>::sections);
    bind_process<SosFilter<T>, T>(sos);

    py::class_<IirFilter<T>> iir(m, (std::string("IirFilter") + suffix).c_str());
    iir.def(py::init([](const In<T>& b, const In<T>& a) { return IirFilter<T>(vector_1d(b, "b"), vector_1d(a, "a")); }));
    bind_process<IirFilter<T>, T>(iir);
}

// ------------------------------------------------------------------ spectral

template <Real T>
void bind_spectral(py::module_& m, const char* suffix) {
    using spectral::Detrend;
    using spectral::Scaling;
    m.def((std::string("welch_") + suffix).c_str(),
          [](const In<T>& x, const In<T>& w, std::size_t overlap, double fs, Detrend d, Scaling s) {
              const auto sw = vector_1d(w, "window");
              auto out = empty<T>({static_cast<py::ssize_t>(sw.size() / 2 + 1)});
              const auto dst = writable(out);
              const auto sx = vector_1d(x, "x");
              py::gil_scoped_release release;
              spectral::welch<T>(sx, sw, overlap, fs, d, s, dst);
              return out;
          });
    m.def((std::string("csd_") + suffix).c_str(),
          [](const In<T>& x, const In<T>& y, const In<T>& w, std::size_t overlap, double fs, Detrend d, Scaling s) {
              const auto sw = vector_1d(w, "window");
              auto out = empty<Complex<T>>({static_cast<py::ssize_t>(sw.size() / 2 + 1)});
              const auto dst = writable(out);
              const auto sx = vector_1d(x, "x");
              const auto sy = vector_1d(y, "y");
              py::gil_scoped_release release;
              spectral::cross_spectral_density<T>(sx, sy, sw, overlap, fs, d, s, dst);
              return out;
          });
    m.def((std::string("coherence_") + suffix).c_str(),
          [](const In<T>& x, const In<T>& y, const In<T>& w, std::size_t overlap, double fs, Detrend d) {
              const auto sw = vector_1d(w, "window");
              auto out = empty<T>({static_cast<py::ssize_t>(sw.size() / 2 + 1)});
              const auto dst = writable(out);
              const auto sx = vector_1d(x, "x");
              const auto sy = vector_1d(y, "y");
              py::gil_scoped_release release;
              spectral::coherence<T>(sx, sy, sw, overlap, fs, d, dst);
              return out;
          });
}

}  // namespace

namespace mddsp_bind {
/// Thread pool for `workers` threads (cached, see pool_for), or null for one
/// thread. The caller keeps the pointer for the duration of its call.
std::shared_ptr<ThreadPool> pool_or_null(std::size_t workers) {
    if (workers == 0) throw py::value_error("workers must be at least 1");
    return workers > 1 ? pool_for(workers) : nullptr;
}
void bind_batch(py::module_& m);  // batch.cpp
}  // namespace mddsp_bind

PYBIND11_MODULE(_mddsp, m) {
    mddsp_bind::bind_batch(m);
    m.doc() = "Compiled core of mdDSP. Use the `mddsp` package instead of importing this module.";

    py::enum_<Direction>(m, "Direction").value("forward", Direction::forward).value("inverse", Direction::inverse);
    py::enum_<Normalization>(m, "Normalization")
        .value("backward", Normalization::backward)
        .value("ortho", Normalization::ortho)
        .value("forward", Normalization::forward);
    py::enum_<FftTraversal>(m, "FftTraversal")
        .value("iterative", FftTraversal::iterative)
        .value("recursive", FftTraversal::recursive);
    py::enum_<SimdLevel>(m, "SimdLevel")
        .value("automatic", SimdLevel::automatic)
        .value("scalar", SimdLevel::scalar)
        .value("avx2", SimdLevel::avx2)
        .value("neon", SimdLevel::neon)
        .value("avx512", SimdLevel::avx512);
    m.def("simd_supported", &simd_supported);
    m.def("simd_level", []() { return FftPlan<double>(1024).simd_level(); });
    m.def("hardware_threads", []() { return std::thread::hardware_concurrency(); });
    py::enum_<FftAlgorithm>(m, "FftAlgorithm")
        .value("radix2", FftAlgorithm::radix2)
        .value("mixed_radix", FftAlgorithm::mixed_radix)
        .value("bluestein", FftAlgorithm::bluestein);
    py::enum_<ConvolutionMethod>(m, "ConvolutionMethod")
        .value("automatic", ConvolutionMethod::automatic)
        .value("direct", ConvolutionMethod::direct)
        .value("fft", ConvolutionMethod::fft);
    py::enum_<spectral::Detrend>(m, "Detrend")
        .value("none", spectral::Detrend::none)
        .value("constant", spectral::Detrend::constant);
    py::enum_<spectral::Scaling>(m, "Scaling")
        .value("density", spectral::Scaling::density)
        .value("spectrum", spectral::Scaling::spectrum);
    py::enum_<design::Response>(m, "Response")
        .value("lowpass", design::Response::lowpass)
        .value("highpass", design::Response::highpass)
        .value("bandpass", design::Response::bandpass)
        .value("bandstop", design::Response::bandstop);
    py::enum_<design::IirFamily>(m, "IirFamily")
        .value("butterworth", design::IirFamily::butterworth)
        .value("chebyshev1", design::IirFamily::chebyshev1)
        .value("chebyshev2", design::IirFamily::chebyshev2)
        .value("elliptic", design::IirFamily::elliptic);

    // transforms
    m.def("dft_c64", &py_dft<float>);
    m.def("dft_c128", &py_dft<double>);
    bind_fft<float>(m, "FftPlanC64");
    bind_cuda_fft<float>(m, "CudaFftPlanC64");
    py::enum_<FirMethod>(m, "FirMethod")
        .value("automatic", FirMethod::automatic)
        .value("direct", FirMethod::direct)
        .value("overlap_save", FirMethod::overlap_save);
    m.def("choose_fir_method", py::overload_cast<std::size_t, std::size_t, bool>(&choose_fir_method), py::arg("taps"),
          py::arg("block"), py::arg("double_precision"));
    py::class_<FirCostModel>(m, "FirCostModel")
        .def(py::init([](double db, double dk, double ob, double ow) { return FirCostModel{db, dk, ob, ow}; }),
             py::arg("direct_base"), py::arg("direct_per_tap"), py::arg("os_base"), py::arg("os_per_point"))
        .def_readonly("direct_base", &FirCostModel::direct_base)
        .def_readonly("direct_per_tap", &FirCostModel::direct_per_tap)
        .def_readonly("os_base", &FirCostModel::os_base)
        .def_readonly("os_per_point", &FirCostModel::os_per_point)
        .def("direct_ns", &FirCostModel::direct_ns)
        .def("overlap_save_ns", &FirCostModel::overlap_save_ns)
        .def("choose", &FirCostModel::choose);
    m.def("builtin_fir_cost_model", &builtin_fir_cost_model, py::arg("double_precision"));
    m.def("calibrate_fir_cost_model", [](bool dp, std::vector<std::size_t> blocks, std::size_t max_taps) {
        py::gil_scoped_release release;
        return calibrate_fir_cost_model(dp, blocks, max_taps);
    }, py::arg("double_precision"), py::arg("blocks"), py::arg("max_taps"));
    bind_graph<float>(m, "GraphF32");
    bind_graph<double>(m, "GraphF64");
    py::enum_<FftExecutor>(m, "FftExecutor")
        .value("cpu", FftExecutor::cpu)
        .value("cpu_threads", FftExecutor::cpu_threads)
        .value("cuda", FftExecutor::cuda);
    py::enum_<DataLocation>(m, "DataLocation").value("host", DataLocation::host).value("device", DataLocation::device);
    py::class_<FftCostModel>(m, "FftCostModel")
        .def_static("calibrate", [](std::vector<std::size_t> pool_sizes, bool include_cuda, unsigned max_log2_points) {
            FftCostModel::Options o;
            o.pool_sizes = std::move(pool_sizes);
            o.include_cuda = include_cuda;
            o.max_log2_points = max_log2_points;
            py::gil_scoped_release release;
            return FftCostModel::calibrate(o);
        }, py::arg("pool_sizes"), py::arg("include_cuda"), py::arg("max_log2_points"))
        .def("predict_ns", &FftCostModel::predict_ns)
        .def("choose", [](const FftCostModel& model, std::size_t n, std::size_t batch, bool dp, DataLocation where) {
            const auto c = model.choose(n, batch, dp, where);
            return py::make_tuple(c.executor, c.threads, c.predicted_ns);
        })
        .def_property_readonly("executors", &FftCostModel::executors)
        .def_property_readonly("calibration_seconds", &FftCostModel::calibration_seconds)
        .def("serialize", &FftCostModel::serialize)
        .def_static("deserialize", &FftCostModel::deserialize);
    bind_cuda_fft<double>(m, "CudaFftPlanC128");
    m.def("cuda_built", &cuda::built);
    m.def("cuda_available", &cuda::available);
    m.def("cuda_host_path_cached_bytes", &cuda::host_path_cached_bytes);
    m.def("cuda_release_host_path_cache", []() {
        py::gil_scoped_release release;
        cuda::release_host_path_cache();
    });
    m.def("cuda_device_count", &cuda::device_count);
    m.def("cuda_device_info", []() {
        const auto i = cuda::device_info();
        py::dict d;
        d["name"] = i.name;
        d["compute_capability"] = py::make_tuple(i.compute_major, i.compute_minor);
        d["multiprocessors"] = i.multiprocessors;
        d["global_memory"] = i.global_memory;
        d["l2_cache"] = i.l2_cache;
        d["memory_bus_width"] = i.memory_bus_width;
        d["driver_version"] = i.driver_version;
        d["runtime_version"] = i.runtime_version;
        d["integrated"] = i.integrated;
        return d;
    });
    bind_fft<double>(m, "FftPlanC128");
    bind_real_fft<float>(m, "RealFftPlanF32");
    bind_real_fft<double>(m, "RealFftPlanF64");
    bind_stft<float>(m, "StftF32");
    bind_stft<double>(m, "StftF64");

    // windows (computed in double precision)
    using WindowFn = void (*)(std::span<double>, window::Symmetry);
    auto cosine_window = [](WindowFn f) {
        return [f](std::size_t n, bool symmetric) {
            auto out = empty<double>({static_cast<py::ssize_t>(n)});
            f(writable(out), symmetric ? window::Symmetry::symmetric : window::Symmetry::periodic);
            return out;
        };
    };
    m.def("hann", cosine_window(&window::hann<double>));
    m.def("hamming", cosine_window(&window::hamming<double>));
    m.def("blackman", cosine_window(&window::blackman<double>));
    m.def("kaiser", [](std::size_t n, double beta, bool symmetric) {
        auto out = empty<double>({static_cast<py::ssize_t>(n)});
        window::kaiser<double>(writable(out), beta, symmetric ? window::Symmetry::symmetric : window::Symmetry::periodic);
        return out;
    });
    m.def("general_cosine", [](std::size_t n, const In<double>& a, bool symmetric) {
        auto out = empty<double>({static_cast<py::ssize_t>(n)});
        window::general_cosine<double>(writable(out), vector_1d(a, "coefficients"),
                                       symmetric ? window::Symmetry::symmetric : window::Symmetry::periodic);
        return out;
    });
    m.def("bessel_i0", &window::bessel_i0);

    // convolution
    bind_convolution<float>(m, "f32");
    bind_convolution<double>(m, "f64");
    m.def("choose_convolution_method", &choose_convolution_method);

    // filter application
    bind_filters<float>(m, "F32");
    bind_filters<double>(m, "F64");

    // filter design and analysis (double precision)
    m.def("iir_zpk", [](design::IirFamily family, int order, design::Response response, std::vector<double> edges,
                        double fs, double rp, double rs) {
        return zpk_to_tuple(design::iir_zpk({family, order, response, std::move(edges), fs, rp, rs}));
    });
    m.def("iir_sos", [](design::IirFamily family, int order, design::Response response, std::vector<double> edges,
                        double fs, double rp, double rs) {
        return sections_to_array(design::iir_sos({family, order, response, std::move(edges), fs, rp, rs}));
    });
    m.def("fir_window", [](const In<double>& window, std::vector<double> edges, design::Response response, double fs) {
        const auto h = design::fir_window(vector_1d(window, "window"), edges, response, fs);
        return to_array(h);
    });
    m.def("frequency_response_ba", [](const In<double>& b, const In<double>& a, const In<double>& f, double fs) {
        return to_array(analysis::frequency_response(vector_1d(b, "b"), vector_1d(a, "a"), vector_1d(f, "frequencies"), fs));
    });
    m.def("frequency_response_sos", [](const In<double>& sos, const In<double>& f, double fs) {
        const auto s = sections_from(sos);
        return to_array(analysis::frequency_response(s, vector_1d(f, "frequencies"), fs));
    });
    m.def("polynomial_roots", [](const In<double>& c) {
        return to_array(analysis::polynomial_roots(vector_1d(c, "coefficients")));
    });
    m.def("sos_to_zpk", [](const In<double>& sos) { return zpk_to_tuple(analysis::sos_to_zpk(sections_from(sos))); });
    m.def("is_stable_ba", [](const In<double>& a) { return analysis::is_stable(vector_1d(a, "a")); });
    m.def("is_stable_sos", [](const In<double>& sos) {
        const auto s = sections_from(sos);
        return analysis::is_stable(std::span<const design::Section>(s));
    });

    // spectral estimation
    bind_spectral<float>(m, "f32");
    bind_spectral<double>(m, "f64");

    // signal generation (double precision; the Python layer casts)
    auto vec = [](std::size_t n) { return empty<double>({static_cast<py::ssize_t>(n)}); };
    m.def("gen_sine", [vec](std::size_t n, double f, double fs, double a, double p) {
        auto o = vec(n); generate::sine<double>(writable(o), f, fs, a, p); return o; });
    m.def("gen_square", [vec](std::size_t n, double f, double fs, double d, double a) {
        auto o = vec(n); generate::square<double>(writable(o), f, fs, d, a); return o; });
    m.def("gen_sawtooth", [vec](std::size_t n, double f, double fs, double w, double a) {
        auto o = vec(n); generate::sawtooth<double>(writable(o), f, fs, w, a); return o; });
    m.def("gen_chirp", [vec](std::size_t n, double f0, double f1, double t1, double fs, int method, double a) {
        auto o = vec(n);
        if (method < 0 || method > 2) throw py::value_error("chirp: invalid method");  // Phase 9.1 audit, L13
        generate::chirp<double>(writable(o), f0, f1, t1, fs, static_cast<generate::ChirpMethod>(method), a);
        return o; });
    m.def("gen_impulse", [vec](std::size_t n, std::size_t pos) {
        auto o = vec(n); generate::impulse<double>(writable(o), pos); return o; });
    m.def("gen_white_noise", [vec](std::size_t n, std::uint64_t seed, double sd) {
        auto o = vec(n); generate::white_noise<double>(writable(o), seed, sd); return o; });
    m.def("gen_pink_noise", [vec](std::size_t n, std::uint64_t seed, double sd) {
        auto o = vec(n); generate::pink_noise<double>(writable(o), seed, sd); return o; });

    // DCT, analytic signal, Goertzel
    // DCT and analytic-signal plans are reused across calls (as scipy.fft
    // caches its plans): building one cost more than the transform itself
    // for N = 48000 (audit report §4).
    auto dct = [](auto tag, bool inverse) {
        using T = decltype(tag);
        return [inverse](const In<T>& x, Normalization norm) {
            const auto in = vector_1d(x, "x");
            auto out = empty<T>({static_cast<py::ssize_t>(in.size())});
            const auto dst = writable(out);
            if (in.empty()) throw py::value_error("dct: input is empty");
            const auto plan = cached_plan<DctPlan<T>>(in.size());
            py::gil_scoped_release release;
            inverse ? plan->inverse(in, dst, norm) : plan->forward(in, dst, norm);
            return out;
        };
    };
    m.def("dct_f32", dct(float{}, false));
    m.def("dct_f64", dct(double{}, false));
    m.def("idct_f32", dct(float{}, true));
    m.def("idct_f64", dct(double{}, true));
    auto analytic = [](auto tag) {
        using T = decltype(tag);
        return [](const In<T>& x) {
            const auto in = vector_1d(x, "x");
            auto out = empty<Complex<T>>({static_cast<py::ssize_t>(in.size())});
            const auto dst = writable(out);
            if (in.empty()) throw py::value_error("hilbert: input is empty");
            const auto plan = cached_plan<FftPlan<T>>(in.size());
            py::gil_scoped_release release;
            analytic_signal<T>(in, dst, *plan);
            return out;
        };
    };
    m.def("analytic_f32", analytic(float{}));
    m.def("analytic_f64", analytic(double{}));
    m.def("goertzel_f64", [](const In<double>& x, double f, double fs) { return goertzel<double>(vector_1d(x, "x"), f, fs); });
    m.def("goertzel_f32", [](const In<float>& x, double f, double fs) { return goertzel<float>(vector_1d(x, "x"), f, fs); });

    // audio features
    py::enum_<audio::MelScale>(m, "MelScale").value("htk", audio::MelScale::htk).value("slaney", audio::MelScale::slaney);
    m.def("hz_to_mel", &audio::hz_to_mel);
    m.def("mel_to_hz", &audio::mel_to_hz);
    auto bank_array = [](std::vector<double> w, std::size_t rows) {
        auto out = empty<double>({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(w.size() / rows)});
        std::copy(w.begin(), w.end(), out.mutable_data());
        return out;
    };
    m.def("mel_filterbank", [bank_array](double fs, std::size_t n_fft, std::size_t n_mels, double fmin, double fmax,
                                         audio::MelScale scale, bool area) {
        return bank_array(audio::mel_filterbank(fs, n_fft, n_mels, fmin, fmax, scale, area), n_mels);
    });
    m.def("linear_filterbank", [bank_array](double fs, std::size_t n_fft, std::size_t n, double fmin, double fmax, bool area) {
        return bank_array(audio::linear_filterbank(fs, n_fft, n, fmin, fmax, area), n);
    });
    m.def("spectrogram_f64", [](const In<double>& x, std::size_t n_fft, std::size_t hop, bool center, double power,
                                const In<double>& bank) {
        const audio::SpectrogramOptions o{n_fft, hop, center, power};
        const std::size_t filters = bank.ndim() == 2 ? static_cast<std::size_t>(bank.shape(0)) : 0;
        const auto sx = vector_1d(x, "x");
        std::vector<double> r;
        {
            py::gil_scoped_release release;
            r = audio::spectrogram<double>(sx, o, flat(bank), filters);
        }
        const std::size_t cols = filters > 0 ? filters : n_fft / 2 + 1;
        auto out = empty<double>({static_cast<py::ssize_t>(r.size() / cols), static_cast<py::ssize_t>(cols)});
        std::copy(r.begin(), r.end(), out.mutable_data());
        return out;
    });
    m.def("power_to_db", [](const In<double>& s, double ref, double amin, double top_db) {
        auto out = empty<double>(std::vector<py::ssize_t>(s.shape(), s.shape() + s.ndim()));
        std::copy(s.data(), s.data() + s.size(), out.mutable_data());
        audio::power_to_db<double>(writable(out), ref, amin, top_db);
        return out;
    });
    m.def("cepstral_coefficients", [](const In<double>& e, std::size_t n, double top_db) {
        if (e.ndim() != 2) throw py::value_error("energies must be 2-D (frames, filters)");
        const auto filters = static_cast<std::size_t>(e.shape(1));
        const auto r = audio::cepstral_coefficients<double>(flat(e), filters, n, top_db);
        auto out = empty<double>({e.shape(0), static_cast<py::ssize_t>(n)});
        std::copy(r.begin(), r.end(), out.mutable_data());
        return out;
    });
    m.def("spectral_centroid", [](const In<double>& s, double fs, std::size_t n_fft) {
        if (s.ndim() != 2) throw py::value_error("expected a 2-D (frames, bins) array");
        return to_array(audio::spectral_centroid<double>(flat(s), static_cast<std::size_t>(s.shape(1)), fs, n_fft));
    });
    m.def("spectral_rolloff", [](const In<double>& s, double fs, std::size_t n_fft, double fraction) {
        if (s.ndim() != 2) throw py::value_error("expected a 2-D (frames, bins) array");
        return to_array(audio::spectral_rolloff<double>(flat(s), static_cast<std::size_t>(s.shape(1)), fs, n_fft, fraction));
    });
    m.def("spectral_flux", [](const In<double>& s) {
        if (s.ndim() != 2) throw py::value_error("expected a 2-D (frames, bins) array");
        return to_array(audio::spectral_flux<double>(flat(s), static_cast<std::size_t>(s.shape(1))));
    });
    m.def("spectral_entropy", [](const In<double>& s) {
        if (s.ndim() != 2) throw py::value_error("expected a 2-D (frames, bins) array");
        return to_array(audio::spectral_entropy<double>(flat(s), static_cast<std::size_t>(s.shape(1))));
    });
    m.def("spectral_flatness", [](const In<double>& s) {
        if (s.ndim() != 2) throw py::value_error("expected a 2-D (frames, bins) array");
        return to_array(audio::spectral_flatness<double>(flat(s), static_cast<std::size_t>(s.shape(1))));
    });
    m.def("autocorrelation", [](const In<double>& x, int scaling) {
        if (scaling < 0 || scaling > 2) throw py::value_error("autocorrelation: invalid scaling");  // Phase 9.1 audit, L13
        return to_array(audio::autocorrelation<double>(vector_1d(x, "x"), static_cast<audio::AutocorrelationScaling>(scaling)));
    });
    m.def("yin", [](const In<double>& x, double fs, double fmin, double fmax, std::size_t frame, std::size_t hop, double thr) {
        const auto t = audio::yin(vector_1d(x, "x"), fs, fmin, fmax, frame, hop, thr);
        return py::make_tuple(to_array(t.f0), to_array(t.aperiodicity));
    });
    m.def("voice_activity", [](const In<double>& x, std::size_t frame, std::size_t hop, double thr, double pct, std::size_t hang) {
        const auto v = audio::voice_activity(vector_1d(x, "x"), frame, hop, thr, pct, hang);
        std::vector<std::uint8_t> b(v.begin(), v.end());
        return py::array(py::cast(b)).attr("astype")("bool");
    });

    // resampling
    m.def("resample_filter", [](std::size_t up, std::size_t down, double beta) { return to_array(resample_filter(up, down, beta)); });
    m.def("resample_poly_f64", [](const In<double>& x, std::size_t up, std::size_t down, double beta) {
        return to_array(resample_poly<double>(vector_1d(x, "x"), up, down, beta));
    });
    m.def("resample_poly_f32", [](const In<float>& x, std::size_t up, std::size_t down, double beta) {
        return to_array(resample_poly<float>(vector_1d(x, "x"), up, down, beta));
    });
    py::class_<PolyphaseResampler<double>>(m, "PolyphaseResamplerF64")
        .def(py::init([](std::size_t up, std::size_t down, const In<double>& h) { return PolyphaseResampler<double>(up, down, vector_1d(h, "filter")); }))
        .def("process", [](PolyphaseResampler<double>& r, const In<double>& x) {
            const auto in = vector_1d(x, "x");
            std::vector<double> out(r.max_output(in.size()));
            out.resize(r.process(in, out));
            return to_array(out);
        })
        .def("reset", &PolyphaseResampler<double>::reset);
    py::class_<PolyphaseResampler<float>>(m, "PolyphaseResamplerF32")
        .def(py::init([](std::size_t up, std::size_t down, const In<double>& h) { return PolyphaseResampler<float>(up, down, vector_1d(h, "filter")); }))
        .def("process", [](PolyphaseResampler<float>& r, const In<float>& x) {
            const std::span<const float> in(x.data(), static_cast<std::size_t>(x.size()));
            if (x.ndim() != 1) throw py::value_error("x must be 1-D");
            std::vector<float> out(r.max_output(in.size()));
            out.resize(r.process(in, out));
            return to_array(out);
        })
        .def("reset", &PolyphaseResampler<float>::reset);

    // adaptive filters (double precision)
    auto bind_adaptive = [&](auto tag, const char* name) {
        using F = decltype(tag);
        py::class_<F>(m, name)
            .def("process", [](F& f, const In<double>& x, const In<double>& d) {
                const auto sx = vector_1d(x, "x");
                const auto sd = vector_1d(d, "d");
                if (sd.size() != sx.size()) throw py::value_error("x and d must have the same length");
                auto y = empty<double>({static_cast<py::ssize_t>(sx.size())});
                auto e = empty<double>({static_cast<py::ssize_t>(sx.size())});
                const auto sy = writable(y);
                const auto se = writable(e);
                {
                    py::gil_scoped_release release;
                    f.process(sx, sd, sy, se);
                }
                return py::make_tuple(y, e);
            })
            .def_property_readonly("weights", [](const F& f) { auto w = f.weights(); return to_array(std::vector<double>(w.begin(), w.end())); })
            .def("reset", &F::reset);
    };
    bind_adaptive(adaptive::LmsFilter<double>(1, 1.0), "LmsFilter");
    bind_adaptive(adaptive::NlmsFilter<double>(1, 1.0), "NlmsFilter");
    bind_adaptive(adaptive::RlsFilter<double>(1), "RlsFilter");
    m.def("make_lms", [](std::size_t taps, double mu) { return adaptive::LmsFilter<double>(taps, mu); });
    m.def("make_nlms", [](std::size_t taps, double mu, double eps) { return adaptive::NlmsFilter<double>(taps, mu, eps); });
    m.def("make_rls", [](std::size_t taps, double lam, double delta) { return adaptive::RlsFilter<double>(taps, lam, delta); });
    py::class_<adaptive::KalmanFilter>(m, "KalmanFilter")
        .def(py::init<std::size_t, std::size_t>())
        .def_readwrite("F", &adaptive::KalmanFilter::F)
        .def_readwrite("H", &adaptive::KalmanFilter::H)
        .def_readwrite("Q", &adaptive::KalmanFilter::Q)
        .def_readwrite("R", &adaptive::KalmanFilter::R)
        .def_readwrite("x", &adaptive::KalmanFilter::x)
        .def_readwrite("P", &adaptive::KalmanFilter::P)
        .def("predict", &adaptive::KalmanFilter::predict)
        .def("reset", &adaptive::KalmanFilter::reset)
        .def("update", [](adaptive::KalmanFilter& k, const In<double>& z) { return to_array(k.update(flat(z))); });
    m.def("levinson_durbin", [](const In<double>& r, std::size_t order) {
        const auto res = adaptive::levinson_durbin(vector_1d(r, "r"), order);
        return py::make_tuple(to_array(res.a), to_array(res.reflection), res.error);
    });
    m.def("lpc", [](const In<double>& x, std::size_t order) {
        const auto res = adaptive::lpc(vector_1d(x, "x"), order);
        return py::make_tuple(to_array(res.a), to_array(res.reflection), res.error);
    });
    m.def("wiener_fir", [](const In<double>& x, const In<double>& d, std::size_t taps) {
        return to_array(adaptive::wiener_fir(vector_1d(x, "x"), vector_1d(d, "d"), taps));
    });
}
