#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "mddsp/core/aligned_allocator.hpp"
#include "mddsp/core/thread_pool.hpp"
#include "mddsp/core/types.hpp"

namespace mddsp {

template <Real T>
class RealFftPlan;

/// Order in which the radix-2 butterflies are evaluated. Both orders perform
/// identical arithmetic and produce bit-identical results; they differ only in
/// memory access pattern (see docs/architecture/adr/0006). Only used for
/// power-of-two sizes.
enum class FftTraversal {
    /// log2(N) passes over the whole array (breadth-first).
    iterative,
    /// Each half is transformed completely before the halves are combined
    /// (depth-first, cache-oblivious).
    recursive,
};

/// Instruction set of the radix-2 butterfly kernels (ADR-0012). All levels
/// produce bit-identical results; `automatic` picks the fastest one the
/// processor supports.
enum class SimdLevel { automatic, scalar, avx2, avx512, neon };

/// Whether this build and the processor support `level`.
bool simd_supported(SimdLevel level) noexcept;

/// Algorithm a plan uses, chosen from the size (docs/mathematics/fft-any-length.md).
enum class FftAlgorithm {
    /// Powers of two: radix-2 Cooley-Tukey (Phase 1).
    radix2,
    /// Sizes whose prime factors are all <= 13: iterative mixed-radix
    /// Cooley-Tukey with radix 4/2/3/5 butterflies and a generic one for 7/11/13.
    mixed_radix,
    /// Any other size: Bluestein's chirp-z algorithm through a power-of-two
    /// convolution of length M >= 2N - 1. Needs a workspace of M values.
    bluestein,
};

/// Precomputed discrete Fourier transform of a fixed size N >= 1.
///
/// Construction allocates and precomputes; execution is const and may be
/// called concurrently from several threads on the same plan. Execution is
/// allocation-free whenever workspace_size() is 0 (radix-2 and mixed-radix
/// sizes), or when the caller passes a workspace of workspace_size() values;
/// otherwise the Bluestein path allocates its workspace per call (ADR-0010).
template <Real T>
class FftPlan {
public:
    /// Largest supported size; permutation indices are stored as 32-bit values.
    static constexpr std::size_t max_size = std::size_t{1} << 31;

    /// Throws std::invalid_argument unless 1 <= size <= max_size, or if `simd`
    /// names an instruction set this processor does not support. Sizes with a
    /// prime factor above 13 (Bluestein) are limited further, to those whose
    /// convolution length 2^ceil(log2(2N-1)) fits max_size: in practice
    /// N <= 2^30 (Phase 9.1 audit, L7). traversal() and simd_level() report
    /// what the plan uses: other sizes than powers of two always traverse
    /// iteratively, and mixed-radix plans run scalar butterflies.
    explicit FftPlan(std::size_t size, FftTraversal traversal = FftTraversal::iterative,
                     SimdLevel simd = SimdLevel::automatic);

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] FftTraversal traversal() const noexcept { return traversal_; }
    [[nodiscard]] FftAlgorithm algorithm() const noexcept { return algorithm_; }
    /// Instruction set used by the radix-2 kernels (never `automatic`).
    [[nodiscard]] SimdLevel simd_level() const noexcept { return simd_; }
    /// Radices of the mixed-radix factorisation, in the order of the
    /// decomposition (outermost first); empty for other algorithms.
    [[nodiscard]] const std::vector<std::uint32_t>& factors() const noexcept { return factors_; }
    /// Complex values of scratch memory the transform needs (0 unless Bluestein).
    [[nodiscard]] std::size_t workspace_size() const noexcept;

    /// Out-of-place transform. `in` and `out` must both have size() elements
    /// and must either not overlap or be the same range (then this is
    /// equivalent to execute_inplace). Throws std::invalid_argument otherwise.
    void execute(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                 Normalization norm = Normalization::backward) const;
    void execute(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                 Normalization norm, std::span<Complex<T>> workspace) const;

    /// Out-of-place transform using the threads of `pool`. Power-of-two sizes
    /// from 2^15 on are split between threads (permutation, independent
    /// sub-transforms, then the remaining stages by ranges); other sizes run
    /// serially. The result is bit-identical to the serial execute().
    void execute(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                 Normalization norm, ThreadPool& pool) const;

    /// Transforms every row of `in` (a multiple of size() values) into `out`,
    /// rows distributed over the threads of `pool` (power-of-two rows of 2^18
    /// points and more: one row at a time, split between the threads). Bit-identical to
    /// transforming the rows one by one.
    void execute_batch(std::span<const Complex<T>> in, std::span<Complex<T>> out, Direction direction,
                       Normalization norm, ThreadPool& pool) const;

    /// In-place transform of size() elements.
    void execute_inplace(std::span<Complex<T>> data, Direction direction,
                         Normalization norm = Normalization::backward) const;
    void execute_inplace(std::span<Complex<T>> data, Direction direction, Normalization norm,
                         std::span<Complex<T>> workspace) const;

private:
    friend class RealFftPlan<T>;

    /// Unscaled in-place transform of size() complex values stored as
    /// interleaved (re, im) pairs. `workspace` must hold 2*workspace_size() reals.
    void transform_interleaved(T* data, Direction direction, T* workspace) const;
    void butterflies(T* data, Direction direction) const noexcept;
    void butterflies_recursive(T* data, std::size_t block, bool inverse) const noexcept;
    void mixed_radix_stages(T* data, Direction direction) const noexcept;
    void bluestein(T* data, Direction direction, T* workspace) const;
    void permute_in_place(T* data) const noexcept;
    void blocked_bit_reversal(const Complex<T>* in, Complex<T>* out, std::size_t first_tile,
                              std::size_t end_tile) const noexcept;
    static constexpr std::size_t parallel_min = std::size_t{1} << 15;
    static constexpr std::size_t batch_row_parallel_min = std::size_t{1} << 18;
    static constexpr std::size_t blocked_gather_bits = 4;  // 16 x 16 tiles
    static constexpr std::size_t blocked_gather_min = std::size_t{1} << 10;

    std::size_t size_;
    FftTraversal traversal_;
    FftAlgorithm algorithm_;
    SimdLevel simd_ = SimdLevel::scalar;
    void (*stage_)(T*, std::size_t, std::size_t, const T*, bool) = nullptr;
    /// radix2: per-stage tables, stage with half-length h (h = 2, 4, ..., N/2)
    /// at offset h - 2 holding w_{2h}^k for k < h (contiguous for the kernels);
    /// mixed radix: exp(-2*pi*i*k/N) for k in [0, N).
    AlignedVector<Complex<T>> twiddles_;
    /// Input index for each output position of the (digit-)reversal permutation.
    AlignedVector<std::uint32_t> bit_reversed_;
    /// Mixed radix: first index of every non-trivial cycle of the permutation.
    std::vector<std::uint32_t> cycle_leaders_;
    std::vector<std::uint32_t> factors_;
    /// Mixed radix: per stage (in execution order), w_N^{j k s} for k < L and
    /// j = 1..r-1 contiguously ([k][j-1]), then the r x r table w_r^{(j q) mod r}
    /// (values copied from twiddles_; see mixed_radix_stages).
    AlignedVector<Complex<T>> stage_twiddles_;
    std::vector<std::size_t> stage_offsets_;
    /// Bluestein: chirp exp(-pi*i*n^2/N), spectrum of the conjugate chirp
    /// filter, and the inner power-of-two plan.
    AlignedVector<Complex<T>> chirp_;
    AlignedVector<Complex<T>> chirp_spectrum_;
    std::shared_ptr<const FftPlan<T>> inner_;
};

/// Convenience wrappers that build a plan, transform, and return a new vector.
/// They allocate; use FftPlan directly for repeated or real-time transforms.
template <Real T>
AlignedVector<Complex<T>> fft(std::span<const Complex<T>> in, Normalization norm = Normalization::backward);

template <Real T>
AlignedVector<Complex<T>> ifft(std::span<const Complex<T>> in, Normalization norm = Normalization::backward);

}  // namespace mddsp
