// Work split of the threaded radix-2 FFT (FftPlan::execute with a ThreadPool,
// src/transforms/fft.cpp). Pure arithmetic, separated so that it can be tested
// for any pool size without starting that many threads (Phase 9.7, CI-015).
#pragma once

#include <algorithm>
#include <cstddef>

namespace mddsp::detail {

/// Number of independent blocks for the stages whose butterfly groups fit in a
/// block: doubles while there are fewer than 4 per thread and a block keeps
/// at least 2048 values (size is a power of two >= 2048).
constexpr std::size_t parallel_fft_blocks(std::size_t size, std::size_t threads) noexcept {
    std::size_t blocks = 1;
    while (blocks < 4 * threads && size / (2 * blocks) >= 1024) blocks *= 2;
    return blocks;
}

struct RangeSplit {
    std::size_t piece;      ///< k values per work item
    std::size_t per_group;  ///< work items per butterfly group
};

/// Split of a stage with `groups` butterfly groups of `half` k values over a
/// pool of `threads`: about 4 items per thread. The piece is a multiple of
/// every vector width (16) and at least one width: with more pieces than k
/// values (a pool larger than 4 * half / groups threads) the rounded size was
/// 0 and the caller divided by it (Phase 9.1 audit M2).
constexpr RangeSplit parallel_fft_range_split(std::size_t half, std::size_t groups, std::size_t threads) noexcept {
    const std::size_t pieces = std::max<std::size_t>(1, (4 * threads + groups - 1) / groups);
    const std::size_t piece = std::max<std::size_t>(16, (half / pieces + 15) / 16 * 16);
    return {piece, (half + piece - 1) / piece};
}

}  // namespace mddsp::detail
