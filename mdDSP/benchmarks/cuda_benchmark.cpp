// CUDA backend measurements (ADR-0014). cuFFT appears here only as a
// reference for timing and accuracy; the library does not use it.
//
//   kernel    device-resident batches: mdDSP passes vs cuFFT (CUDA events)
//   e2e       host -> device -> host with pinned and pageable memory, against
//             the CPU (AVX2, 1 thread and a thread pool) on the same work
//   accuracy  relative RMS error of float transforms against a double CPU
//             reference: mdDSP GPU (= CPU float, bit for bit) and cuFFT
// Times: minimum over 15 batches, each >= 2 ms (events on the device).

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "mddsp/backends/cuda.hpp"
#include "mddsp/mddsp.hpp"

namespace {

using namespace mddsp;
using Clock = std::chrono::steady_clock;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
void check(cufftResult e, const char* what) {
    if (e != CUFFT_SUCCESS) {
        std::fprintf(stderr, "%s: cufft error %d\n", what, static_cast<int>(e));
        std::exit(1);
    }
}

/// Minimum device time (ms) of one call, measured with events on `s`.
template <typename Call>
double device_ms(cudaStream_t s, const Call& call) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "event");
    check(cudaEventCreate(&b), "event");
    auto run = [&](int reps) {
        check(cudaEventRecord(a, s), "record");
        for (int i = 0; i < reps; ++i) call();
        check(cudaEventRecord(b, s), "record");
        check(cudaEventSynchronize(b), "sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, a, b), "elapsed");
        return static_cast<double>(ms);
    };
    run(3);  // warm-up
    int reps = 1;
    while (run(reps) < 2.0 && reps < (1 << 20)) reps *= 2;
    double best = INFINITY;
    for (int i = 0; i < 15; ++i) best = std::min(best, run(reps) / reps);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}

/// Minimum wall time (ms) of one host call.
template <typename Call>
double host_ms(const Call& call) {
    auto run = [&](int reps) {
        const auto t0 = Clock::now();
        for (int i = 0; i < reps; ++i) call();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    run(1);
    int reps = 1;
    while (run(reps) < 2.0 && reps < (1 << 20)) reps *= 2;
    double best = INFINITY;
    for (int i = 0; i < 15; ++i) best = std::min(best, run(reps) / reps);
    return best;
}

template <Real T>
std::vector<Complex<T>> signal(std::size_t n, std::uint64_t seed) {
    std::vector<double> r(2 * n);
    generate::white_noise<double>(r, seed);
    std::vector<Complex<T>> x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = {static_cast<T>(r[2 * i]), static_cast<T>(r[2 * i + 1])};
    return x;
}

template <Real T>
cufftType cufft_type() {
    return sizeof(T) == 4 ? CUFFT_C2C : CUFFT_Z2Z;
}

template <Real T>
void cufft_exec(cufftHandle h, Complex<T>* in, Complex<T>* out) {
    if constexpr (sizeof(T) == 4) {
        check(cufftExecC2C(h, reinterpret_cast<cufftComplex*>(in), reinterpret_cast<cufftComplex*>(out), CUFFT_FORWARD),
              "cufftExec");
    } else {
        check(cufftExecZ2Z(h, reinterpret_cast<cufftDoubleComplex*>(in), reinterpret_cast<cufftDoubleComplex*>(out),
                           CUFFT_FORWARD),
              "cufftExec");
    }
}

template <Real T>
void kernel_section(const char* name, std::size_t total) {
    std::printf("\n## device-resident %s FFT, batch = 2^%d / N (ms per batch; ns per point)\n",
                name, static_cast<int>(std::log2(total)));
    std::printf("%9s %7s %7s %10s %10s %9s %9s %8s\n", "N", "batch", "passes", "mddsp", "cufft", "od ns/pt",
                "cu ns/pt", "od/cu");
    cuda::Stream stream;
    const auto s = static_cast<cudaStream_t>(stream.native());
    cuda::DeviceBuffer<Complex<T>> in(total), out(total), ws(total);
    in.upload(signal<T>(total, 1));
    for (int lg = 4; lg <= 24; lg += 2) {
        const std::size_t n = std::size_t{1} << lg;
        if (n > total) break;
        const std::size_t batch = total / n;
        const cuda::FftPlan<T> plan(n);
        const double od = device_ms(s, [&] {
            plan.execute(in, out, batch, Direction::forward, Normalization::backward, ws, stream);
        });
        cufftHandle h;
        int dims[1] = {static_cast<int>(n)};
        check(cufftPlanMany(&h, 1, dims, nullptr, 1, 0, nullptr, 1, 0, cufft_type<T>(), static_cast<int>(batch)),
              "cufftPlanMany");
        check(cufftSetStream(h, s), "cufftSetStream");
        const double cu = device_ms(s, [&] { cufft_exec<T>(h, in.data(), out.data()); });
        cufftDestroy(h);
        std::printf("%9zu %7zu %7zu %10.4f %10.4f %9.4f %9.4f %8.2f\n", n, batch, plan.passes(), od, cu,
                    od * 1e6 / static_cast<double>(total), cu * 1e6 / static_cast<double>(total), od / cu);
    }
}

template <Real T>
void e2e_section(const char* name) {
    std::printf("\n## end to end, %s, one call (ms): GPU incl. both transfers (pinned / pageable host memory) vs CPU "
                "AVX2 (1 thread / pool of %u)\n",
                name, std::thread::hardware_concurrency());
    std::printf("%9s %7s %10s %10s %10s %10s %10s %10s\n", "N", "batch", "gpu kern", "gpu pinned", "gpu pageable",
                "h2d+d2h", "cpu 1 thr", "cpu pool");
    ThreadPool pool(std::thread::hardware_concurrency());
    cuda::Stream stream;
    const auto s = static_cast<cudaStream_t>(stream.native());
    struct Case {
        std::size_t n, batch;
    };
    for (Case c : {Case{1024, 1}, Case{1024, 64}, Case{1024, 4096}, Case{65536, 1}, Case{65536, 64},
                   Case{std::size_t{1} << 20, 1}, Case{std::size_t{1} << 20, 16}, Case{std::size_t{1} << 22, 1},
                   Case{16384, 192}, Case{std::size_t{1} << 20, 32}}) {  // last two: Phase 7 batch shapes
        const std::size_t total = c.n * c.batch;
        const auto x = signal<T>(total, c.n);
        cuda::PinnedBuffer<Complex<T>> hin(total), hout(total);
        std::copy(x.begin(), x.end(), hin.span().begin());
        std::vector<Complex<T>> y(total);
        const cuda::FftPlan<T> gplan(c.n);
        cuda::DeviceBuffer<Complex<T>> din(total), dout(total), ws(gplan.workspace_size(c.batch));
        const double kern = device_ms(s, [&] {
            gplan.execute(din, dout, c.batch, Direction::forward, Normalization::backward, ws, stream);
        });
        const double pinned = host_ms([&] {
            din.upload(hin.span(), &stream);
            gplan.execute(din, dout, c.batch, Direction::forward, Normalization::backward, ws, stream);
            dout.download(hout.span(), &stream);
            stream.synchronize();
        });
        const double copies = host_ms([&] {
            din.upload(hin.span(), &stream);
            dout.download(hout.span(), &stream);
            stream.synchronize();
        });
        const double pageable = host_ms([&] { gplan.execute(x, y, Direction::forward); });
        const FftPlan<T> cplan(c.n);
        const double cpu1 = host_ms([&] {
            for (std::size_t r = 0; r < c.batch; ++r) {
                cplan.execute(std::span<const Complex<T>>(x).subspan(r * c.n, c.n),
                              std::span<Complex<T>>(y).subspan(r * c.n, c.n), Direction::forward);
            }
        });
        const double cpup = host_ms([&] {
            if (c.batch > 1) {
                cplan.execute_batch(x, y, Direction::forward, Normalization::backward, pool);
            } else {
                cplan.execute(x, y, Direction::forward, Normalization::backward, pool);
            }
        });
        std::printf("%9zu %7zu %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f\n", c.n, c.batch, kern, pinned, pageable,
                    copies, cpu1, cpup);
    }
}

/// Interleaved A/B of the host convenience path: "per call" rebuilds what the
/// 0.9.0 implementation did (a new stream and cudaMalloc'd buffers per call)
/// from the public API; "pooled" is FftPlan::execute(span, span). Rounds
/// alternate, so the ratio is robust to external load.
template <Real T>
void hostpath_section(const char* name) {
    std::printf("\n## host convenience path, %s: per-call allocation vs stream-ordered pool (us per call, min of "
                "rounds; interleaved)\n%9s %7s %12s %12s %8s\n", name, "N", "batch", "per call", "pooled", "ratio");
    struct Case { std::size_t n, batch; };
    for (Case c : {Case{256, 1}, Case{1024, 1}, Case{1024, 64}, Case{65536, 1}, Case{std::size_t{1} << 20, 1}}) {
        const std::size_t total = c.n * c.batch;
        const auto x = signal<T>(total, 9);
        std::vector<Complex<T>> y(total);
        const cuda::FftPlan<T> plan(c.n);
        auto old_path = [&] {
            cuda::Stream stream;
            cuda::DeviceBuffer<Complex<T>> din(total), dout(total), ws(plan.workspace_size(c.batch));
            din.upload(x, &stream);
            plan.execute(din, dout, c.batch, Direction::forward, Normalization::backward, ws, stream);
            dout.download(y, &stream);
            stream.synchronize();
        };
        auto new_path = [&] { plan.execute(x, y, Direction::forward); };
        old_path();
        new_path();
        double best_old = INFINITY, best_new = INFINITY;
        for (int round = 0; round < 41; ++round) {
            for (int which = 0; which < 2; ++which) {
                const auto t0 = Clock::now();
                for (int i = 0; i < 5; ++i) (which == 0 ? old_path() : new_path());
                const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / 5;
                (which == 0 ? best_old : best_new) = std::min(which == 0 ? best_old : best_new, us);
            }
        }
        std::printf("%9zu %7zu %12.1f %12.1f %8.2f\n", c.n, c.batch, best_old, best_new, best_old / best_new);
    }
}

template <Real T>
void accuracy_section(const char* name) {
    std::printf("\n## accuracy, %s forward transform, relative RMS error against the CPU float64 FFT\n", name);
    std::printf("%9s %14s %14s %14s\n", "N", "mddsp gpu", "mddsp cpu", "cufft");
    for (int lg : {10, 16, 20}) {
        const std::size_t n = std::size_t{1} << lg;
        const auto xd = signal<double>(n, static_cast<std::uint64_t>(77 + lg));
        std::vector<Complex<T>> x(n);
        for (std::size_t i = 0; i < n; ++i) x[i] = {static_cast<T>(xd[i].real()), static_cast<T>(xd[i].imag())};
        // Reference: the rounded input transformed in double.
        std::vector<Complex<double>> xr(n), ref(n);
        for (std::size_t i = 0; i < n; ++i) xr[i] = {x[i].real(), x[i].imag()};
        FftPlan<double>(n).execute(xr, ref, Direction::forward);
        std::vector<Complex<T>> gpu(n), cpu(n), cu(n);
        cuda::FftPlan<T>(n).execute(x, gpu, Direction::forward);
        FftPlan<T>(n).execute(x, cpu, Direction::forward);
        cuda::DeviceBuffer<Complex<T>> din(n), dout(n);
        din.upload(x);
        cufftHandle h;
        check(cufftPlan1d(&h, static_cast<int>(n), cufft_type<T>(), 1), "cufftPlan1d");
        cufft_exec<T>(h, din.data(), dout.data());
        check(cudaDeviceSynchronize(), "sync");
        cufftDestroy(h);
        dout.download(cu);
        auto rms = [&](const std::vector<Complex<T>>& v) {
            double e = 0, r = 0;
            for (std::size_t i = 0; i < n; ++i) {
                e += std::norm(Complex<double>(v[i].real(), v[i].imag()) - ref[i]);
                r += std::norm(ref[i]);
            }
            return std::sqrt(e / r);
        };
        std::printf("%9zu %14.3e %14.3e %14.3e\n", n, rms(gpu), rms(cpu), rms(cu));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (!cuda::available()) {
        std::printf("no CUDA device\n");
        return 0;
    }
    const auto info = cuda::device_info();
    std::printf("# %s, compute %d.%d, %d SMs, %.1f GiB, L2 %zu KiB, bus %d bit, driver %d, runtime %d\n",
                info.name.c_str(), info.compute_major, info.compute_minor, info.multiprocessors,
                static_cast<double>(info.global_memory) / 1073741824.0, info.l2_cache / 1024, info.memory_bus_width, info.driver_version,
                info.runtime_version);
    std::printf("# host build: %s, flags: %s\n", MDDSP_BENCH_BUILD_TYPE, MDDSP_BENCH_FLAGS);
    std::vector<std::string> sections(argv + 1, argv + argc);
    if (sections.empty()) sections = {"kernel", "e2e", "accuracy"};
    for (const auto& sec : sections) {
        if (sec == "kernel") {
            kernel_section<float>("complex float32", std::size_t{1} << 24);
            kernel_section<double>("complex float64", std::size_t{1} << 23);
        } else if (sec == "e2e") {
            e2e_section<float>("complex float32");
            e2e_section<double>("complex float64");
        } else if (sec == "hostpath") {
            hostpath_section<float>("complex float32");
            hostpath_section<double>("complex float64");
        } else if (sec == "accuracy") {
            accuracy_section<float>("complex float32");
        }
    }
}
