#pragma once

/// Block-processing graph (ADR-0015).
///
/// Build a directed acyclic graph of processors over blocks of a fixed length,
/// call compile(), then process() blocks. compile() orders the nodes, fuses
/// chains of element-wise operations into single loops and assigns the
/// intermediate values to a minimal set of reused buffers. process() does not
/// allocate and produces exactly the output of applying the nodes one by one
/// (fusion and buffer reuse change memory traffic, not arithmetic).
///
/// A graph holds filter state: use one instance per stream and thread.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "mddsp/core/types.hpp"

namespace mddsp {

/// How add_fir() filters.
enum class FirMethod {
    /// Choose by the cost rule of ADR-0016 for the graph's block length.
    automatic,
    /// Direct form (FirFilter): exact canonical summation.
    direct,
    /// Overlap-save (FftFirFilter): O(log L) per sample, equal to direct form
    /// up to the FFT-convolution error bound.
    overlap_save,
};

/// The FirMethod that FirMethod::automatic selects for `taps` taps and blocks
/// of `block` samples (builtin_fir_cost_model). Deterministic: it depends only
/// on its arguments, so the output of a graph never depends on the machine.
FirMethod choose_fir_method(std::size_t taps, std::size_t block, bool double_precision) noexcept;

/// Per-sample cost model of the two FIR methods (ADR-0016):
///   direct:       direct_base + direct_per_tap * K
///   overlap-save: os_base + os_per_point * L log2(L) / B,  L = bit_ceil(B + K - 1)
/// The overlap-save term follows the algorithm (two real FFTs of length L per
/// block of B outputs) and captures the power-of-two rounding of L, which a
/// table indexed by block length cannot (audit report §5). Constants are
/// fitted by weighted least squares to measurements.
struct FirCostModel {
    double direct_base = 0, direct_per_tap = 0, os_base = 0, os_per_point = 0;
    [[nodiscard]] double direct_ns(std::size_t taps) const noexcept;
    [[nodiscard]] double overlap_save_ns(std::size_t taps, std::size_t block) const noexcept;
    [[nodiscard]] FirMethod choose(std::size_t taps, std::size_t block) const noexcept;
};

/// The built-in model: constants fitted to the reference machine's grid
/// (docs/performance/data/phase5_fir_crossover.txt), fixed in the library so
/// that FirMethod::automatic never depends on the machine.
FirCostModel builtin_fir_cost_model(bool double_precision);

/// Measures both methods on this machine for the given block lengths and
/// tap counts (powers of two from 8 to `max_taps`) and fits the model
/// (about 1-3 s). A graph that uses it may give different last bits on
/// different machines or runs: an opt-in trade of reproducibility for speed.
FirCostModel calibrate_fir_cost_model(bool double_precision, std::span<const std::size_t> blocks,
                                      std::size_t max_taps = 4096);

template <Real T>
class Graph {
public:
    /// Identifies a value (the output of a node or a graph input).
    using Node = std::uint32_t;

    struct StepProfile {
        std::string name;    ///< node kind(s); fused chains list every operation
        std::uint64_t calls = 0;
        double total_ns = 0;  ///< accumulated wall time
    };

    explicit Graph(std::size_t block_size);
    ~Graph();
    Graph(Graph&&) noexcept;
    Graph& operator=(Graph&&) noexcept;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    [[nodiscard]] std::size_t block_size() const noexcept;

    /// A new graph input; process() takes inputs in creation order.
    Node input();
    /// Marks `value` as a graph output; process() writes outputs in creation order.
    void output(Node value);

    Node add_fir(Node in, std::span<const T> taps, FirMethod method = FirMethod::automatic);
    /// FirMethod::automatic in later add_fir calls uses `model` instead of the
    /// built-in one (e.g. from calibrate_fir_cost_model).
    void set_fir_cost_model(FirCostModel model);
    /// Second-order sections in scipy.signal's row layout (6 values per section).
    /// The sections run in double arithmetic for every T (see SosFilter).
    Node add_sos(Node in, std::span<const T> sos);
    /// Double-precision sections for a float graph (not rounded to float).
    Node add_sos(Node in, std::span<const double> sos)
        requires(!std::is_same_v<T, double>);
    Node add_gain(Node in, T gain);                 ///< x * gain
    Node add_offset(Node in, T offset);             ///< x + offset
    Node add_clip(Node in, T low, T high);          ///< x < low ? low : (x > high ? high : x)
    Node add_abs(Node in);                          ///< |x|
    Node add_square(Node in);                       ///< x * x
    Node add_sum(Node a, Node b);                   ///< a + b
    Node add_product(Node a, Node b);               ///< a * b
    Node add_mix(Node a, T weight_a, Node b, T weight_b);  ///< weight_a * a + weight_b * b

    /// Element-wise fusion is on by default; switching it off (before
    /// compile()) exists to measure its effect. Output is identical either way.
    void set_fusion(bool enabled);

    /// Validates and prepares execution; the graph cannot change afterwards.
    void compile();
    [[nodiscard]] bool compiled() const noexcept;

    /// Processes one block: inputs[i] and outputs[o] hold block_size() samples.
    /// Outputs must not overlap inputs or each other. Allocation-free.
    void process(std::span<const std::span<const T>> inputs, std::span<const std::span<T>> outputs);
    /// One input, one output.
    void process(std::span<const T> in, std::span<T> out);

    /// Clears the state of every filter.
    void reset() noexcept;

    /// After compile(): intermediate buffers of block_size() samples in use.
    [[nodiscard]] std::size_t buffer_count() const noexcept;
    /// After compile(): the scheduled steps, one line each (for inspection).
    [[nodiscard]] std::string describe() const;

    /// Times every step of process() (two clock reads per step) when enabled.
    void set_profiling(bool enabled) noexcept;
    [[nodiscard]] std::vector<StepProfile> profile() const;
    void clear_profile() noexcept;

private:
    Node add_sos_impl(Node in, std::span<const double> sos);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mddsp
