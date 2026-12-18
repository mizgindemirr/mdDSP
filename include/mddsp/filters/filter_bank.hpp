#pragma once

/// Multichannel streaming filters (ADR-0018): one independent filter state per
/// channel, the same coefficients for all. process() takes a RowView with one
/// row per channel; each row is filtered exactly as a single-channel filter
/// would filter it, so splitting the stream into blocks or channels into
/// separate objects gives the same output. Allocation-free after construction.

#include <cstddef>
#include <stdexcept>
#include <span>
#include <string>
#include <vector>

#include "mddsp/core/rows.hpp"
#include "mddsp/filters/fft_filter.hpp"
#include "mddsp/filters/filter.hpp"

namespace mddsp {

/// `Filter` is FirFilter<T>, SosFilter<T>, IirFilter<T> or FftFirFilter<T>.
template <typename Filter>
class FilterBank {
public:
    /// `channels` copies of `prototype` (its coefficients and current state).
    FilterBank(const Filter& prototype, std::size_t channels) : filters_(channels, prototype) {
        if (channels == 0) throw std::invalid_argument("FilterBank: at least one channel is required");
    }

    [[nodiscard]] std::size_t channels() const noexcept { return filters_.size(); }
    Filter& channel(std::size_t c) { return filters_.at(c); }

    /// Filters row c of `in` with channel c's state into row c of `out`.
    /// rows must equal channels(); in and out may be the same rows (in place)
    /// but must not otherwise overlap. With a pool, channels run in parallel.
    template <typename T>
    void process(RowView<const T> in, RowView<T> out, ThreadPool* pool = nullptr) {
        if (in.rows() != filters_.size() || out.rows() != filters_.size()) {
            throw std::invalid_argument("FilterBank::process: expected " + std::to_string(filters_.size()) +
                                        " rows (one per channel)");
        }
        if (in.length() != out.length()) throw std::invalid_argument("FilterBank::process: input and output lengths differ");
        require_same_or_disjoint(in, out, "FilterBank::process");
        for_each_row(in.rows(), pool, [&](std::size_t c) { filters_[c].process(in.row(c), out.row(c)); });
    }

    void reset() noexcept {
        for (auto& f : filters_) f.reset();
    }

private:
    std::vector<Filter> filters_;
};

}  // namespace mddsp
