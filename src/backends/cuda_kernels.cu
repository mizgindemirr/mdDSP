// Stockham radix-2 FFT passes (docs/mathematics/gpu-fft.md).
//
// Every butterfly evaluates exactly the operations of the CPU kernels
// (src/transforms/kernels_scalar.cpp) with the same twiddle values, using
// the round-to-nearest intrinsics so that no multiply-add can be contracted.
// The data layout differs from the CPU's (self-sorting instead of
// bit-reversal), which changes where values are stored but not how any value
// is computed, so results are bit-identical.

#include <cuda_runtime.h>

#include <algorithm>

#include "backends/cuda_kernels.cuh"

namespace mddsp::cuda::detail {
namespace {

template <typename T>
struct Vec;
template <>
struct Vec<float> {
    using type = float2;
};
template <>
struct Vec<double> {
    using type = double2;
};

__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ double mul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double add(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double sub(double a, double b) { return __dsub_rn(a, b); }

using u64 = unsigned long long;

// Data layout at sub-transform length L (M = n / L interleaved
// sub-sequences): Y_r[k] is stored at index r + k M. A pass takes the
// layout at length l_in to length l_in * 2^stages. A group is one pair
// (k mod l_in, r mod M'), M' = n / (l_in 2^stages); its 2^stages inputs
// Y_{r + i M'}[k] produce the outputs Z_r[k + j l_in] independently of all
// other groups. A block loads `groups` groups of each of `rows` batch rows
// into shared memory; of the groups, `contiguous` share k and have
// consecutive r (adjacent addresses). Each thread computes PerThread
// butterflies per stage in registers, so one shared buffer suffices.
template <typename T, int PerThread>
__global__ void __launch_bounds__(256) stockham_pass(const typename Vec<T>::type* __restrict__ in,
                                                     typename Vec<T>::type* __restrict__ out,
                                                     const typename Vec<T>::type* __restrict__ tw, u64 n, u64 l_in,
                                                     unsigned stages, unsigned groups, unsigned contiguous,
                                                     unsigned rows, u64 batch, int inverse, T scale,
                                                     int apply_scale) {
    using V = typename Vec<T>::type;
    extern __shared__ __align__(16) unsigned char raw[];
    V* buf = reinterpret_cast<V*>(raw);
    // Every count is a power of two: indices are split with shifts and masks
    // (passed as base-2 logarithms), never with integer division.
    const unsigned lg_groups = __ffs(groups) - 1, lg_contig = __ffs(contiguous) - 1;
    const unsigned lg_row_tile = lg_groups + stages;  // values of one row in the block
    const unsigned lg_all_groups = lg_groups + (__ffs(rows) - 1);
    const unsigned lg_k_count = lg_groups - lg_contig;
    const unsigned points = 1u << stages;
    const unsigned tile = (groups << stages) * rows;
    const u64 m_out = n / (l_in << stages);  // M'
    const u64 m_in = m_out << stages;        // M at length l_in
    const u64 g0 = static_cast<u64>(blockIdx.x) * groups;
    const u64 k0 = g0 / m_out;
    const u64 r0 = g0 % m_out;
    const u64 row_blocks = (batch + rows - 1) / rows;

    for (u64 rb = blockIdx.y; rb < row_blocks; rb += gridDim.y) {
        const u64 first_row = rb * rows;
        // Load in address order within each row: r fastest, then i, then k.
        for (unsigned e = threadIdx.x; e < tile; e += blockDim.x) {
            const unsigned rl = e >> lg_row_tile;
            const unsigned er = e & ((1u << lg_row_tile) - 1u);
            const unsigned r = er & (contiguous - 1u);
            const unsigned rest = er >> lg_contig;
            const unsigned i = rest & (points - 1u);
            const unsigned kl = rest >> stages;
            const u64 row = first_row + rl;
            if (row < batch) {
                buf[(i << lg_all_groups) + (rl << lg_groups) + (kl << lg_contig) + r] =
                    in[row * n + (k0 + kl) * m_in + static_cast<u64>(i) * m_out + r0 + r];
            }
        }
        __syncthreads();
        for (unsigned t = 0; t < stages; ++t) {
            // Local stage t: length l_t = l_in 2^t -> 2 l_t. Position i 2^t + j
            // holds sub-sequence r + i M' at frequency k + j l_in.
            const unsigned half_i = points >> (t + 1);
            const u64 l_t = l_in << t;
            const unsigned j_mask = (1u << t) - 1u;
            V xs[PerThread], ys[PerThread];
            unsigned pos[PerThread], gg[PerThread];
#pragma unroll
            for (int m = 0; m < PerThread; ++m) {
                const unsigned b = threadIdx.x + m * blockDim.x;
                const unsigned ga = b & ((1u << lg_all_groups) - 1u);
                const unsigned q = b >> lg_all_groups;
                const unsigned j = q & j_mask;
                const unsigned i = q >> t;
                const V a = buf[(((i << t) + j) << lg_all_groups) + ga];
                const V v = buf[((((i + half_i) << t) + j) << lg_all_groups) + ga];
                V x, y;
                if (l_t == 1) {
                    // First stage: length-2 DFTs without a multiplication.
                    x.x = add(a.x, v.x);
                    x.y = add(a.y, v.y);
                    y.x = sub(a.x, v.x);
                    y.y = sub(a.y, v.y);
                } else {
                    const unsigned g = ga & (groups - 1u);
                    const u64 kk = k0 + (g >> lg_contig) + static_cast<u64>(j) * l_in;
                    const V w = tw[l_t - 2 + kk];
                    const T wr = w.x;
                    const T wi = inverse ? -w.y : w.y;
                    const T tr = sub(mul(wr, v.x), mul(wi, v.y));
                    const T ti = add(mul(wr, v.y), mul(wi, v.x));
                    x.x = add(a.x, tr);
                    x.y = add(a.y, ti);
                    y.x = sub(a.x, tr);
                    y.y = sub(a.y, ti);
                }
                xs[m] = x;
                ys[m] = y;
                pos[m] = (i << (t + 1)) + j;
                gg[m] = ga;
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < PerThread; ++m) {
                buf[(pos[m] << lg_all_groups) + gg[m]] = xs[m];
                buf[((pos[m] + (1u << t)) << lg_all_groups) + gg[m]] = ys[m];
            }
            __syncthreads();
        }
        // Store in address order within each row: r fastest, then k, then j.
        for (unsigned e = threadIdx.x; e < tile; e += blockDim.x) {
            const unsigned rl = e >> lg_row_tile;
            const unsigned er = e & ((1u << lg_row_tile) - 1u);
            const unsigned r = er & (contiguous - 1u);
            const unsigned rest = er >> lg_contig;
            const unsigned kl = rest & ((1u << lg_k_count) - 1u);
            const unsigned j = rest >> lg_k_count;
            const u64 row = first_row + rl;
            if (row < batch) {
                V v = buf[(j << lg_all_groups) + (rl << lg_groups) + (kl << lg_contig) + r];
                if (apply_scale) {
                    v.x = mul(v.x, scale);
                    v.y = mul(v.y, scale);
                }
                out[row * n + (k0 + kl + static_cast<u64>(j) * l_in) * m_out + r0 + r] = v;
            }
        }
        __syncthreads();
    }
}

template <typename T>
__global__ void scale_copy(const typename Vec<T>::type* __restrict__ in, typename Vec<T>::type* __restrict__ out,
                           u64 count, T scale) {
    for (u64 i = blockIdx.x * static_cast<u64>(blockDim.x) + threadIdx.x; i < count;
         i += static_cast<u64>(gridDim.x) * blockDim.x) {
        auto v = in[i];
        v.x = mul(v.x, scale);
        v.y = mul(v.y, scale);
        out[i] = v;
    }
}

}  // namespace

template <typename T>
int launch_pass(const void* in, void* out, const void* twiddles, unsigned long long n, std::size_t batch,
                const Pass& pass, bool inverse, T scale, bool apply_scale, void* stream) {
    using V = typename Vec<T>::type;
    const unsigned tile = (pass.groups << pass.stages) * pass.rows;
    const unsigned butterflies = tile / 2;
    // Up to 256 threads; each takes butterflies / threads (1..8) per stage.
    const unsigned per_thread = std::max(1u, butterflies / 256u);
    const unsigned threads = std::max(1u, butterflies / per_thread);
    const u64 blocks = (n >> pass.stages) / pass.groups;
    const std::size_t row_blocks = (batch + pass.rows - 1) / pass.rows;
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(std::min<std::size_t>(row_blocks, 65535)));
    const std::size_t shared = static_cast<std::size_t>(tile) * sizeof(V);
    const auto s = static_cast<cudaStream_t>(stream);
    const V* src = static_cast<const V*>(in);
    V* dst = static_cast<V*>(out);
    const V* w = static_cast<const V*>(twiddles);
    const int inv = inverse ? 1 : 0, sc = apply_scale ? 1 : 0;
    switch (per_thread) {
        case 1: stockham_pass<T, 1><<<grid, threads, shared, s>>>(src, dst, w, n, pass.l_in, pass.stages, pass.groups, pass.contiguous, pass.rows, batch, inv, scale, sc); break;
        case 2: stockham_pass<T, 2><<<grid, threads, shared, s>>>(src, dst, w, n, pass.l_in, pass.stages, pass.groups, pass.contiguous, pass.rows, batch, inv, scale, sc); break;
        case 4: stockham_pass<T, 4><<<grid, threads, shared, s>>>(src, dst, w, n, pass.l_in, pass.stages, pass.groups, pass.contiguous, pass.rows, batch, inv, scale, sc); break;
        case 8: stockham_pass<T, 8><<<grid, threads, shared, s>>>(src, dst, w, n, pass.l_in, pass.stages, pass.groups, pass.contiguous, pass.rows, batch, inv, scale, sc); break;
        default: return static_cast<int>(cudaErrorInvalidConfiguration);
    }
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_scale_copy(const void* in, void* out, std::size_t count, T scale, void* stream) {
    using V = typename Vec<T>::type;
    if (count == 0) return 0;
    const unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>((count + threads - 1) / threads, 65535));
    scale_copy<T><<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const V*>(in),
                                                                             static_cast<V*>(out), count, scale);
    return static_cast<int>(cudaGetLastError());
}

template int launch_pass<float>(const void*, void*, const void*, unsigned long long, std::size_t, const Pass&, bool,
                                float, bool, void*);
template int launch_pass<double>(const void*, void*, const void*, unsigned long long, std::size_t, const Pass&, bool,
                                 double, bool, void*);
template int launch_scale_copy<float>(const void*, void*, std::size_t, float, void*);
template int launch_scale_copy<double>(const void*, void*, std::size_t, double, void*);

}  // namespace mddsp::cuda::detail
