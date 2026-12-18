#pragma once
// Interface between the host code (cuda.cpp, compiled by the C++ compiler)
// and the device kernels (cuda_kernels.cu, compiled by nvcc). Plain types
// only, so neither side needs the other's headers.

#include <cstddef>

namespace mddsp::cuda::detail {

/// One Stockham pass: `stages` radix-2 stages starting at sub-transform
/// length `l_in`, processing `groups` independent groups per thread block, of
/// which `contiguous` are adjacent in memory (docs/mathematics/gpu-fft.md).
struct Pass {
    unsigned long long l_in = 1;
    unsigned stages = 0;
    unsigned groups = 1;
    unsigned contiguous = 1;
    unsigned rows = 1;  ///< batch rows per block (single-pass plans of small sizes)
};

/// Launches one pass on `stream` (a cudaStream_t). Returns a cudaError_t.
template <typename T>
int launch_pass(const void* in, void* out, const void* twiddles, unsigned long long n, std::size_t batch,
                const Pass& pass, bool inverse, T scale, bool apply_scale, void* stream);

/// out[i] = in[i] * scale for `count` complex values (N = 1 transforms).
template <typename T>
int launch_scale_copy(const void* in, void* out, std::size_t count, T scale, void* stream);

/// Largest tile (complex values) a block holds in shared memory: 32 KiB, so
/// that several blocks fit on one multiprocessor. A tile is at most
/// 8 butterflies x 256 threads x 2 values, the largest launch configuration.
template <typename T>
constexpr unsigned max_tile() {
    return sizeof(T) == 4 ? 4096u : 2048u;
}

}  // namespace mddsp::cuda::detail
