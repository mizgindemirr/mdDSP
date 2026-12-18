// Host side of the CUDA backend (ADR-0014). Compiled by the C++ compiler; the
// kernels live in cuda_kernels.cu. Without MDDSP_HAVE_CUDA every entry
// point reports that the backend is missing.

#include "mddsp/backends/cuda.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#if MDDSP_HAVE_CUDA
#include <cuda_runtime.h>

#include "backends/cuda_kernels.cuh"
#include "transforms/transform_common.hpp"
#endif

namespace mddsp::cuda {

#if MDDSP_HAVE_CUDA

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA: ") + what + ": " + cudaGetErrorString(status));
    }
}

void require_available() {
    if (!available()) throw std::runtime_error("CUDA: no usable CUDA device (driver missing or no GPU)");
}

/// mdDSP's own stream-ordered memory pools for the host-data path of
/// FftPlan::execute, one per device, created on first use. Freed blocks up
/// to host_path_cache_bytes stay mapped between calls (re-mapping cost about
/// 1 ms per call with a threshold of 0); above that, memory goes back to the
/// system at the end of each call. Until the Phase 9.1 audit (M11) the
/// *default* pool of device 0 was configured to keep everything, which held
/// 368 MiB after one large transform for the life of the process and changed
/// the behaviour of every other library using the default pool.
struct HostPathPools {
    std::mutex mutex;
    std::vector<cudaMemPool_t> pools;  // by device index; null until used
};

HostPathPools& host_path_pools() {
    static HostPathPools p;
    return p;
}

cudaMemPool_t host_path_pool(int device) {
    auto& hp = host_path_pools();
    std::lock_guard<std::mutex> lock(hp.mutex);
    if (hp.pools.size() <= static_cast<std::size_t>(device)) hp.pools.resize(static_cast<std::size_t>(device) + 1, nullptr);
    cudaMemPool_t& pool = hp.pools[static_cast<std::size_t>(device)];
    if (!pool) {
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device;
        check(cudaMemPoolCreate(&pool, &props), "cudaMemPoolCreate");
        std::uint64_t threshold = host_path_cache_bytes;
        check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold), "cudaMemPoolSetAttribute");
    }
    return pool;
}

}  // namespace

std::size_t host_path_cached_bytes() {
    auto& hp = host_path_pools();
    std::lock_guard<std::mutex> lock(hp.mutex);
    std::size_t total = 0;
    for (cudaMemPool_t pool : hp.pools) {
        if (!pool) continue;
        std::uint64_t reserved = 0;
        check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved), "cudaMemPoolGetAttribute");
        total += static_cast<std::size_t>(reserved);
    }
    return total;
}

void release_host_path_cache() {
    auto& hp = host_path_pools();
    std::lock_guard<std::mutex> lock(hp.mutex);
    for (cudaMemPool_t pool : hp.pools) {
        if (pool) check(cudaMemPoolTrimTo(pool, 0), "cudaMemPoolTrimTo");
    }
}

bool built() noexcept { return true; }

bool available() noexcept {
    static const bool ok = [] {
        int count = 0;
        const bool found = cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
        cudaGetLastError();  // clear a sticky "no device" error
        return found;
    }();
    return ok;
}

int device_count() noexcept {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count;
}

int current_device() {
    require_available();
    int device = -1;
    check(cudaGetDevice(&device), "cudaGetDevice");
    return device;
}

DeviceGuard::DeviceGuard(int device) {
    require_available();
    if (device < 0 || device >= device_count()) {
        throw std::invalid_argument("cuda::DeviceGuard: no device " + std::to_string(device));
    }
    check(cudaGetDevice(&previous_), "cudaGetDevice");
    check(cudaSetDevice(device), "cudaSetDevice");
}

DeviceGuard::~DeviceGuard() {
    if (previous_ >= 0) cudaSetDevice(previous_);
}

DeviceInfo device_info() {
    require_available();
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
    DeviceInfo info;
    info.name = p.name;
    info.compute_major = p.major;
    info.compute_minor = p.minor;
    info.multiprocessors = p.multiProcessorCount;
    info.global_memory = p.totalGlobalMem;
    info.l2_cache = static_cast<std::size_t>(p.l2CacheSize);
    info.memory_bus_width = p.memoryBusWidth;
    info.integrated = p.integrated != 0;
    check(cudaDriverGetVersion(&info.driver_version), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&info.runtime_version), "cudaRuntimeGetVersion");
    return info;
}

Stream::Stream() {
    require_available();
    cudaStream_t s = nullptr;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate");
    handle_ = s;
}

Stream::~Stream() {
    if (handle_) cudaStreamDestroy(static_cast<cudaStream_t>(handle_));
}

Stream& Stream::operator=(Stream&& other) noexcept {
    if (this != &other) {
        if (handle_) cudaStreamDestroy(static_cast<cudaStream_t>(handle_));
        handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
}

void Stream::synchronize() const { check(cudaStreamSynchronize(static_cast<cudaStream_t>(handle_)), "synchronize"); }

namespace detail {

void* device_alloc(std::size_t bytes) {
    require_available();
    void* p = nullptr;
    check(cudaMalloc(&p, bytes), "cudaMalloc");
    return p;
}

void device_free(void* p) noexcept {
    // A failed cudaFree also sets the last-error state, which the next kernel
    // launch's cudaGetLastError() then reported as its own failure; it is
    // cleared here, since a destructor cannot report it (Phase 9.8, SC-019).
    if (p && cudaFree(p) != cudaSuccess) static_cast<void>(cudaGetLastError());
}

void* pinned_alloc(std::size_t bytes) {
    require_available();
    void* p = nullptr;
    check(cudaMallocHost(&p, bytes), "cudaMallocHost");
    return p;
}

void pinned_free(void* p) noexcept {
    if (p && cudaFreeHost(p) != cudaSuccess) static_cast<void>(cudaGetLastError());
}

void copy_to_device(void* dst, const void* src, std::size_t bytes, const Stream* stream) {
    if (stream) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream->native())),
              "cudaMemcpyAsync");
    } else {
        check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
        // From pageable memory cudaMemcpy may return before the last DMA has
        // reached the device; work on a non-blocking stream is not ordered
        // after it. Synchronising the default stream makes the copy complete
        // on return, as documented (plan twiddles, upload without a stream;
        // Phase 9.8, SC-016).
        check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
    }
}

void copy_to_host(void* dst, const void* src, std::size_t bytes, const Stream* stream) {
    if (stream) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream->native())),
              "cudaMemcpyAsync");
    } else {
        check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
    }
}

}  // namespace detail

template <typename T>
void DeviceBuffer<T>::check(std::size_t n) const {
    if (n != size_) {
        throw std::invalid_argument("DeviceBuffer: host span has " + std::to_string(n) + " elements, buffer " +
                                    std::to_string(size_));
    }
}

template class DeviceBuffer<float>;
template class DeviceBuffer<double>;
template class DeviceBuffer<Complex<float>>;
template class DeviceBuffer<Complex<double>>;

template <Real T>
struct FftPlan<T>::Impl {
    std::vector<cuda::detail::Pass> passes;
    DeviceBuffer<Complex<T>> twiddles;
    int device = 0;
};

template <Real T>
FftPlan<T>::FftPlan(std::size_t size) : size_(size) {
    if (size == 0 || !std::has_single_bit(size) || size > (std::size_t{1} << 30)) {
        throw std::invalid_argument("cuda::FftPlan: size must be a power of two between 1 and 2^30, got " +
                                    std::to_string(size));
    }
    require_available();
    auto impl = std::make_unique<Impl>();
    check(cudaGetDevice(&impl->device), "cudaGetDevice");
    // The CPU plan's per-stage twiddle tables, value for value
    // (src/transforms/fft.cpp): stage h at offset h - 2 holds w_{2h}^k, k < h.
    if (size >= 4) {
        std::vector<Complex<T>> roots(size / 2);
        mddsp::detail::generate_unit_roots(size, size / 2, [&](std::size_t k, std::complex<double> w) {
            roots[k] = {static_cast<T>(w.real()), static_cast<T>(w.imag())};
        });
        std::vector<Complex<T>> table(size - 2);
        for (std::size_t h = 2; h < size; h *= 2) {
            const std::size_t stride = size / (2 * h);
            for (std::size_t k = 0; k < h; ++k) table[h - 2 + k] = roots[k * stride];
        }
        impl->twiddles = DeviceBuffer<Complex<T>>(table.size());
        impl->twiddles.upload(table);
    }
    // Pass plan (measured on an RTX 5070, docs/performance/phase4-report.md
    // §5.6): one pass when the transform fits a tile; otherwise the fewest
    // passes that keep at least 32 contiguous bytes per memory row (4 complex
    // floats, 2 complex doubles), stages spread evenly, and as many groups per
    // block as make a tile of about 2048 values (at most 16 groups): smaller
    // tiles let more blocks share a multiprocessor.
    const unsigned log2n = static_cast<unsigned>(std::bit_width(size)) - 1;
    const unsigned tile_bits = static_cast<unsigned>(std::bit_width(cuda::detail::max_tile<T>())) - 1;
    constexpr unsigned min_group_bits = sizeof(T) == 4 ? 2u : 1u;
    constexpr unsigned target_tile_bits = 11;
    if (log2n > 0) {
        const unsigned per_pass = log2n <= tile_bits ? log2n : tile_bits - min_group_bits;
        const unsigned count = (log2n + per_pass - 1) / per_pass;
        unsigned long long l_in = 1;
        for (unsigned p = 0; p < count; ++p) {
            cuda::detail::Pass pass;
            pass.stages = log2n / count + (p < log2n % count ? 1u : 0u);
            pass.l_in = l_in;
            const auto want_bits = static_cast<unsigned>(std::clamp(
                static_cast<int>(target_tile_bits) - static_cast<int>(pass.stages), static_cast<int>(min_group_bits), 4));
            const unsigned long long groups_total = size >> pass.stages;
            const unsigned long long fit = cuda::detail::max_tile<T>() >> pass.stages;
            pass.groups = static_cast<unsigned>(std::min<unsigned long long>({1ull << want_bits, groups_total, fit}));
            const unsigned long long m_out = size / (l_in << pass.stages);
            pass.contiguous = static_cast<unsigned>(std::min<unsigned long long>(m_out, pass.groups));
            impl->passes.push_back(pass);
            l_in <<= pass.stages;
        }
    }
    impl_ = impl.release();
}

template <Real T>
FftPlan<T>::~FftPlan() {
    delete impl_;
}

template <Real T>
FftPlan<T>::FftPlan(FftPlan&& o) noexcept : size_(std::exchange(o.size_, 0)), impl_(std::exchange(o.impl_, nullptr)) {}

template <Real T>
FftPlan<T>& FftPlan<T>::operator=(FftPlan&& o) noexcept {
    if (this != &o) {
        delete impl_;
        size_ = std::exchange(o.size_, 0);
        impl_ = std::exchange(o.impl_, nullptr);
    }
    return *this;
}

template <Real T>
std::size_t FftPlan<T>::passes() const noexcept {
    return impl_ ? impl_->passes.size() : 0;
}

template <Real T>
std::size_t FftPlan<T>::workspace_size(std::size_t batch) const noexcept {
    if (passes() <= 1) return 0;
    // batch * size overflowed (1 << 62 gave 0, Phase 9.1 audit L11): the
    // largest value makes any allocation of it fail instead.
    if (size_ != 0 && batch > std::numeric_limits<std::size_t>::max() / size_) {
        return std::numeric_limits<std::size_t>::max();
    }
    return batch * size_;
}

template <Real T>
int FftPlan<T>::device() const noexcept {
    return impl_ ? impl_->device : -1;
}

namespace {

// True if `p` is device or managed memory of `device` (any address inside an
// allocation qualifies; the extent is the caller's responsibility, as for
// any device pointer).
bool is_device_memory_of(const void* p, int device) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return (a.type == cudaMemoryTypeDevice || a.type == cudaMemoryTypeManaged) && a.device == device;
}

bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    return a_bytes > 0 && b_bytes > 0 && x < y + b_bytes && y < x + a_bytes;
}

}  // namespace

namespace {
/// Throws for a moved-from plan (impl_ null, size 0), which the execute paths
/// used to dereference or divide by (Phase 9.8, SC-018), and for a calling
/// thread whose current device is not the plan's (twiddles and pool memory
/// would come from different devices; Phase 9.8, SC-015).
void require_plan_device(const void* impl, int plan_device, const char* where) {
    if (impl == nullptr) throw std::logic_error(std::string(where) + ": use of a moved-from plan");
    int current = -1;
    check(cudaGetDevice(&current), "cudaGetDevice");
    if (current != plan_device) {
        throw std::invalid_argument(std::string(where) + ": the current device (" + std::to_string(current) +
                                    ") is not the plan's device (" + std::to_string(plan_device) + ")");
    }
}
}  // namespace

template <Real T>
void FftPlan<T>::execute_device(const Complex<T>* in, Complex<T>* out, std::size_t batch, Direction direction,
                                Normalization norm, Complex<T>* workspace, void* stream) const {
    if (impl_ == nullptr) throw std::logic_error("cuda::FftPlan::execute_device: use of a moved-from plan");
    if (batch == 0) return;
    int current = -1;
    check(cudaGetDevice(&current), "cudaGetDevice");
    if (current != impl_->device) {
        throw std::invalid_argument("cuda::FftPlan::execute_device: the current device (" + std::to_string(current) +
                                    ") is not the plan's device (" + std::to_string(impl_->device) + ")");
    }
    if (batch > (std::numeric_limits<std::size_t>::max() / sizeof(Complex<T>)) / size_) {
        throw std::invalid_argument("cuda::FftPlan::execute_device: batch * size() overflows");
    }
    const std::size_t bytes = batch * size_ * sizeof(Complex<T>);
    const std::size_t ws_bytes = workspace_size(batch) * sizeof(Complex<T>);
    if (in == nullptr || out == nullptr || (ws_bytes > 0 && workspace == nullptr)) {
        throw std::invalid_argument("cuda::FftPlan::execute_device: null buffer");
    }
    for (const void* p : {static_cast<const void*>(in), static_cast<const void*>(out),
                          ws_bytes > 0 ? static_cast<const void*>(workspace) : nullptr}) {
        if (p != nullptr && !is_device_memory_of(p, impl_->device)) {
            throw std::invalid_argument("cuda::FftPlan::execute_device: a buffer is not device memory of device " +
                                        std::to_string(impl_->device));
        }
    }
    if (ranges_overlap(in, bytes, out, bytes) || ranges_overlap(in, bytes, workspace, ws_bytes) ||
        ranges_overlap(out, bytes, workspace, ws_bytes)) {
        throw std::invalid_argument("cuda::FftPlan::execute_device: input, output and workspace must not overlap");
    }
    launch(in, out, batch, direction, norm, workspace, stream);
}

template <Real T>
void FftPlan<T>::execute(const DeviceBuffer<Complex<T>>& in, DeviceBuffer<Complex<T>>& out, std::size_t batch,
                         Direction direction, Normalization norm, DeviceBuffer<Complex<T>>& workspace,
                         const Stream& stream) const {
    require_plan_device(impl_, impl_ ? impl_->device : -1, "cuda::FftPlan::execute");
    // batch * size_ wrapped for single-pass plans, whose workspace_size() is 0
    // before its own saturation check, so a 2^61 + 1 batch passed every check
    // and the kernels wrote far past the buffers (Phase 9.8, SC-013).
    if (batch > std::numeric_limits<std::size_t>::max() / size_) {
        throw std::invalid_argument("cuda::FftPlan::execute: batch * size() overflows");
    }
    const std::size_t total = batch * size_;
    if (in.size() < total || out.size() < total) {
        throw std::invalid_argument("cuda::FftPlan::execute: buffers hold fewer than batch * size() elements");
    }
    if (workspace.size() < workspace_size(batch)) {
        throw std::invalid_argument("cuda::FftPlan::execute: workspace smaller than workspace_size(batch)");
    }
    if (in.data() == out.data()) {
        throw std::invalid_argument("cuda::FftPlan::execute: input and output must be different buffers");
    }
    if (workspace_size(batch) > 0 && (workspace.data() == in.data() || workspace.data() == out.data())) {
        throw std::invalid_argument("cuda::FftPlan::execute: the workspace must be a separate buffer");
    }
    if (batch == 0) return;
    launch(in.data(), out.data(), batch, direction, norm, workspace.data(), stream.native());
}

template <Real T>
void FftPlan<T>::launch(const Complex<T>* in, Complex<T>* out, std::size_t batch, Direction direction,
                        Normalization norm, Complex<T>* workspace, void* s) const {
    const std::size_t total = batch * size_;
    const T scale = mddsp::detail::scale_factor<T>(direction, norm, size_);
    if (impl_->passes.empty()) {  // size 1: the transform is the (scaled) identity
        check(static_cast<cudaError_t>(cuda::detail::launch_scale_copy<T>(in, out, total, scale, s)), "scale kernel");
        return;
    }
    const bool inverse = direction == Direction::inverse;
    const std::size_t count = impl_->passes.size();
    const void* src = in;
    for (std::size_t p = 0; p < count; ++p) {
        // Alternate so that the last pass writes `out`.
        void* dst = (count - 1 - p) % 2 == 0 ? static_cast<void*>(out) : static_cast<void*>(workspace);
        const bool last = p + 1 == count;
        cuda::detail::Pass pass = impl_->passes[p];
        if (count == 1) {
            // Small transforms: several batch rows per block, so blocks have
            // enough threads (a power of two, filling at most one tile).
            pass.rows = static_cast<unsigned>(
                std::min<std::size_t>(std::bit_floor(batch), cuda::detail::max_tile<T>() / size_));
        }
        check(static_cast<cudaError_t>(cuda::detail::launch_pass<T>(src, dst, impl_->twiddles.data(), size_, batch,
                                                                    pass, inverse, scale, last && scale != T{1}, s)),
              "FFT pass");
        src = dst;
    }
}

template <Real T>
void FftPlan<T>::execute(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                         Normalization norm) const {
    require_plan_device(impl_, impl_ ? impl_->device : -1, "cuda::FftPlan::execute");
    if (in.size() % size_ != 0 || out.size() != in.size()) {
        throw std::invalid_argument("cuda::FftPlan::execute: input must hold whole rows and match the output size");
    }
    const std::size_t batch = in.size() / size_;
    if (batch == 0) return;
    // The calling thread's default stream and a stream-ordered memory pool:
    // no stream creation and no cudaMalloc/cudaFree per call, which cost
    // about 30 us of a 52 us small transform (audit report §6). The pool is
    // mdDSP's own (host_path_pool), not the device's default pool.
    const cudaStream_t s = cudaStreamPerThread;
    const cudaMemPool_t pool = host_path_pool(impl_->device);
    const std::size_t bytes = in.size() * sizeof(Complex<T>);
    const std::size_t ws_bytes = workspace_size(batch) * sizeof(Complex<T>);
    // The pool blocks are owned by a guard: if an allocation, a pass or a copy
    // throws, the blocks already taken are returned and the stream is
    // synchronised, so no block leaks and no copy into `in`/`out` is still
    // pending when the exception leaves (Phase 9.8, SC-017).
    struct PoolBlocks {
        cudaStream_t stream;
        void* p[3] = {nullptr, nullptr, nullptr};
        ~PoolBlocks() {
            for (void* b : p) {
                if (b != nullptr) static_cast<void>(cudaFreeAsync(b, stream));
            }
            static_cast<void>(cudaStreamSynchronize(stream));
            static_cast<void>(cudaGetLastError());
        }
    } blocks{s};
    check(cudaMallocFromPoolAsync(&blocks.p[0], bytes, pool, s), "cudaMallocFromPoolAsync");
    check(cudaMallocFromPoolAsync(&blocks.p[1], bytes, pool, s), "cudaMallocFromPoolAsync");
    if (ws_bytes) check(cudaMallocFromPoolAsync(&blocks.p[2], ws_bytes, pool, s), "cudaMallocFromPoolAsync");
    check(cudaMemcpyAsync(blocks.p[0], in.data(), bytes, cudaMemcpyHostToDevice, s), "cudaMemcpyAsync");
    launch(static_cast<const Complex<T>*>(blocks.p[0]), static_cast<Complex<T>*>(blocks.p[1]), batch, direction, norm,
           static_cast<Complex<T>*>(blocks.p[2]), s);
    check(cudaMemcpyAsync(out.data(), blocks.p[1], bytes, cudaMemcpyDeviceToHost, s), "cudaMemcpyAsync");
    for (void*& b : blocks.p) {
        if (b != nullptr) check(cudaFreeAsync(std::exchange(b, nullptr), s), "cudaFreeAsync");
    }
    check(cudaStreamSynchronize(s), "synchronize");
}

template class FftPlan<float>;
template class FftPlan<double>;

#else  // !MDDSP_HAVE_CUDA

namespace {
[[noreturn]] void missing() { throw std::runtime_error("mdDSP was built without the CUDA backend"); }
}  // namespace

bool built() noexcept { return false; }
bool available() noexcept { return false; }
std::size_t host_path_cached_bytes() { return 0; }
void release_host_path_cache() {}
DeviceInfo device_info() { missing(); }
Stream::Stream() { missing(); }
Stream::~Stream() = default;
Stream& Stream::operator=(Stream&& other) noexcept {
    handle_ = std::exchange(other.handle_, nullptr);
    return *this;
}
void Stream::synchronize() const { missing(); }
namespace detail {
void* device_alloc(std::size_t) { missing(); }
void device_free(void*) noexcept {}
void* pinned_alloc(std::size_t) { missing(); }
void pinned_free(void*) noexcept {}
void copy_to_device(void*, const void*, std::size_t, const Stream*) { missing(); }
void copy_to_host(void*, const void*, std::size_t, const Stream*) { missing(); }
}  // namespace detail
template <typename T>
void DeviceBuffer<T>::check(std::size_t) const {
    missing();
}
// Only check() is defined out of line. Instantiating the whole class here, as
// the CUDA build does, would inline upload()/download() next to a check()
// that never returns and make their copy calls unreachable (MSVC C4702 under
// /O2); the inline members are instantiated where they are used.
template void DeviceBuffer<float>::check(std::size_t) const;
template void DeviceBuffer<double>::check(std::size_t) const;
template void DeviceBuffer<Complex<float>>::check(std::size_t) const;
template void DeviceBuffer<Complex<double>>::check(std::size_t) const;
template <Real T>
struct FftPlan<T>::Impl {};
template <Real T>
FftPlan<T>::FftPlan(std::size_t size) : size_(size) {
    missing();
}
template <Real T>
FftPlan<T>::~FftPlan() = default;
template <Real T>
FftPlan<T>::FftPlan(FftPlan&& o) noexcept : size_(std::exchange(o.size_, 0)), impl_(std::exchange(o.impl_, nullptr)) {}
template <Real T>
FftPlan<T>& FftPlan<T>::operator=(FftPlan&& o) noexcept {
    size_ = std::exchange(o.size_, 0);
    impl_ = std::exchange(o.impl_, nullptr);
    return *this;
}
template <Real T>
std::size_t FftPlan<T>::passes() const noexcept {
    return 0;
}
template <Real T>
std::size_t FftPlan<T>::workspace_size(std::size_t) const noexcept {
    return 0;
}
template <Real T>
void FftPlan<T>::execute(const DeviceBuffer<Complex<T>>&, DeviceBuffer<Complex<T>>&, std::size_t, Direction,
                         Normalization, DeviceBuffer<Complex<T>>&, const Stream&) const {
    missing();
}
template <Real T>
void FftPlan<T>::execute(std::span<const Complex<T>>, std::span<Complex<T>>, Direction, Normalization) const {
    missing();
}
template <Real T>
int FftPlan<T>::device() const noexcept {
    return -1;
}
template <Real T>
void FftPlan<T>::execute_device(const Complex<T>*, Complex<T>*, std::size_t, Direction, Normalization, Complex<T>*,
                                void*) const {
    missing();
}
// Private and unreachable here (no constructor succeeds without the backend),
// but the explicit instantiations below instantiate every member, so it needs
// a definition (MSVC C4661); it throws like every other entry point.
template <Real T>
void FftPlan<T>::launch(const Complex<T>*, Complex<T>*, std::size_t, Direction, Normalization, Complex<T>*,
                        void*) const {
    missing();
}
template class FftPlan<float>;
template class FftPlan<double>;

int device_count() noexcept { return 0; }
int current_device() { missing(); }
DeviceGuard::DeviceGuard(int) { missing(); }
DeviceGuard::~DeviceGuard() = default;

#endif

}  // namespace mddsp::cuda
