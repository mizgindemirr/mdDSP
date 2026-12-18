#pragma once

/// CUDA backend (ADR-0014).
///
/// The header is always installed; whether the library was built with the
/// backend is reported by cuda::built(), whether a usable device exists by
/// cuda::available(). Without either, constructors throw std::runtime_error.
///
/// Memory model: DeviceBuffer owns device memory; transfers are explicit
/// (upload/download) and ordered on a Stream. FftPlan::execute on device
/// buffers is asynchronous with respect to the host; the host convenience
/// overload transfers, computes and synchronises.

#include <complex>
#include <cstddef>
#include <stdexcept>
#include <limits>
#include <span>
#include <string>
#include <utility>

#include "mddsp/core/types.hpp"

namespace mddsp::cuda {

/// True when the library was compiled with the CUDA backend.
bool built() noexcept;

/// True when built() and at least one CUDA device is usable (driver present).
bool available() noexcept;

struct DeviceInfo {
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    int multiprocessors = 0;
    std::size_t global_memory = 0;  ///< bytes
    std::size_t l2_cache = 0;       ///< bytes
    int memory_bus_width = 0;       ///< bits
    int driver_version = 0;         ///< e.g. 13050 for 13.5
    int runtime_version = 0;
    /// True for GPUs that share DRAM with the CPU (NVIDIA Jetson, other
    /// integrated parts): "transfers" are then copies within the same memory,
    /// and the FFT cost model must be calibrated on the device (ADR-0017).
    bool integrated = false;
};

/// Properties of device 0. Throws std::runtime_error when !available().
DeviceInfo device_info();

/// Number of CUDA devices (0 without the backend or a driver).
int device_count() noexcept;

/// FftPlan::execute with host data stages it through device memory taken
/// from mdDSP's own stream-ordered pool (one per device; the device's
/// default pool is not touched). Up to this many freed bytes per device stay
/// mapped between calls; the rest is returned at the end of each call.
inline constexpr std::size_t host_path_cache_bytes = std::size_t{64} << 20;

/// Device memory currently held by those pools (0 without the backend).
std::size_t host_path_cached_bytes();

/// Returns all cached, unused memory of those pools to the system.
void release_host_path_cache();

/// The calling thread's current device in mdDSP's CUDA runtime. Other
/// libraries in the same process (e.g. PyTorch) may link their own runtime
/// with its own current device: pass device indices explicitly across
/// library boundaries and use DeviceGuard.
int current_device();

/// Makes `device` current for the calling thread for the guard's lifetime
/// and restores the previous device afterwards. Throws std::invalid_argument
/// for an index outside [0, device_count()).
class DeviceGuard {
public:
    explicit DeviceGuard(int device);
    ~DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    // Read by the destructor of CUDA builds only. A CPU-only build's
    // constructor throws, so the member is unused there; it stays declared
    // in both builds because MDDSP_HAVE_CUDA is private to the library and
    // the class layout must not depend on it.
    [[maybe_unused]] int previous_ = -1;
};

/// An ordered queue of device work (a cudaStream_t). Move-only.
class Stream {
public:
    Stream();
    ~Stream();
    Stream(Stream&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Stream& operator=(Stream&& other) noexcept;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    /// Blocks until all work queued on the stream has finished.
    void synchronize() const;
    /// The underlying cudaStream_t, for interoperation.
    [[nodiscard]] void* native() const noexcept { return handle_; }

private:
    void* handle_ = nullptr;
};

namespace detail {
void* device_alloc(std::size_t bytes);
void device_free(void* p) noexcept;
void* pinned_alloc(std::size_t bytes);
void pinned_free(void* p) noexcept;
void copy_to_device(void* dst, const void* src, std::size_t bytes, const Stream* stream);
void copy_to_host(void* dst, const void* src, std::size_t bytes, const Stream* stream);
/// size * sizeof(T), or std::length_error if that does not fit in size_t:
/// size * sizeof(T) used to wrap, allocating a few bytes for a buffer that
/// reported 2^61 elements (Phase 9.8, SC-014).
template <typename T>
std::size_t checked_bytes(std::size_t size) {
    if (size > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        throw std::length_error("cuda: buffer of " + std::to_string(size) + " elements exceeds the address space");
    }
    return size * sizeof(T);
}
}  // namespace detail

/// Device memory for `size` elements of T (uninitialised). Move-only.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t size)
        : data_(static_cast<T*>(size ? detail::device_alloc(detail::checked_bytes<T>(size)) : nullptr)), size_(size) {}
    ~DeviceBuffer() { detail::device_free(data_); }
    DeviceBuffer(DeviceBuffer&& o) noexcept : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            detail::device_free(data_);
            data_ = std::exchange(o.data_, nullptr);
            size_ = std::exchange(o.size_, 0);
        }
        return *this;
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    /// Copies host -> device. With a stream the copy is queued on it (and is
    /// asynchronous only if `host` is pinned memory). Without a stream it is
    /// complete when the call returns, and it is ordered only with work on the
    /// default stream: work queued on a Stream (or any non-blocking stream)
    /// must be synchronised first, e.g. before a stream-less download() of its
    /// results (Phase 9.8, SC-016).
    void upload(std::span<const T> host, const Stream* stream = nullptr) {
        check(host.size());
        detail::copy_to_device(data_, host.data(), host.size() * sizeof(T), stream);
    }
    /// Copies device -> host (see upload()).
    void download(std::span<T> host, const Stream* stream = nullptr) const {
        check(host.size());
        detail::copy_to_host(host.data(), data_, host.size() * sizeof(T), stream);
    }

private:
    void check(std::size_t n) const;
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

/// Page-locked host memory, which the GPU can copy asynchronously and at
/// full PCIe bandwidth. Move-only.
template <typename T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(std::size_t size)
        : data_(static_cast<T*>(size ? detail::pinned_alloc(detail::checked_bytes<T>(size)) : nullptr)), size_(size) {}
    ~PinnedBuffer() { detail::pinned_free(data_); }
    PinnedBuffer(PinnedBuffer&& o) noexcept : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(PinnedBuffer&&) = delete;

    [[nodiscard]] std::span<T> span() noexcept { return {data_, size_}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data_, size_}; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

/// Radix-2 complex FFT on the GPU, bit-identical to mddsp::FftPlan<T> on
/// the CPU (same twiddle values, same butterfly operations, no FMA;
/// docs/mathematics/gpu-fft.md). Sizes: powers of two from 1 to 2^30.
/// Executes a batch of contiguous rows. Plans are immutable after
/// construction and may be used from several host threads and streams.
template <Real T>
class FftPlan {
public:
    explicit FftPlan(std::size_t size);
    ~FftPlan();
    FftPlan(FftPlan&&) noexcept;
    FftPlan& operator=(FftPlan&&) noexcept;
    FftPlan(const FftPlan&) = delete;
    FftPlan& operator=(const FftPlan&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    /// Number of kernel launches (passes) per transform.
    [[nodiscard]] std::size_t passes() const noexcept;
    /// Elements of workspace needed by execute() for `batch` rows.
    [[nodiscard]] std::size_t workspace_size(std::size_t batch) const noexcept;
    /// Device holding the plan's tables: the current device at construction.
    /// The plan executes only on this device.
    [[nodiscard]] int device() const noexcept;

    /// Queues the transform of `batch` rows of size() on `stream`. `in` and
    /// `out` must hold batch * size() elements and must not overlap;
    /// `workspace` at least workspace_size(batch). Does not allocate.
    void execute(const DeviceBuffer<Complex<T>>& in, DeviceBuffer<Complex<T>>& out, std::size_t batch,
                 Direction direction, Normalization norm, DeviceBuffer<Complex<T>>& workspace,
                 const Stream& stream) const;

    /// Host convenience: transforms the rows of `in` (a multiple of size()
    /// values) into `out`, including both transfers, and waits for the result.
    /// Uses the calling thread's default stream and takes device memory from
    /// CUDA's stream-ordered pool (no cudaMalloc per call after warm-up).
    void execute(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                 Normalization norm = Normalization::backward) const;

    /// Interoperability form for memory owned by another library (DLPack,
    /// __cuda_array_interface__, PyTorch tensors): `batch` contiguous rows
    /// of size() values at device pointer `in`, transformed into `out`,
    /// using `workspace` (workspace_size(batch) values; may be null when that
    /// is 0). Kernels are enqueued on `stream` (a cudaStream_t; null is the
    /// legacy default stream) and the call returns without synchronising:
    /// the caller orders later work on the same stream, keeps the three
    /// buffers alive until that work completes, and may not reuse them on
    /// other streams before synchronising. `in` is only read.
    /// Checks, each throwing std::invalid_argument: the calling thread's
    /// current device is device(); every non-empty buffer is device (or
    /// managed) memory of device() per cudaPointerGetAttributes; the three
    /// address ranges are pairwise disjoint.
    void execute_device(const Complex<T>* in, Complex<T>* out, std::size_t batch, Direction direction,
                        Normalization norm, Complex<T>* workspace, void* stream) const;

private:
    struct Impl;
    void launch(const Complex<T>* in, Complex<T>* out, std::size_t batch, Direction direction, Normalization norm,
                Complex<T>* workspace, void* stream) const;
    std::size_t size_ = 0;
    Impl* impl_ = nullptr;
};

}  // namespace mddsp::cuda
