#pragma once

/// Measured cost model for choosing where to run complex FFTs (ADR-0016).
///
/// calibrate() times every available executor on a grid of sizes and batch
/// counts on this machine; predict_ns() interpolates those measurements
/// (bilinear in log2 N and log2 batch, on log time; linear in the batch count
/// beyond the grid); choose() returns the executor with the lowest
/// prediction. All executors produce bit-identical results (ADR-0012..0014),
/// so the choice affects only speed.

#include <cstddef>
#include <string>
#include <vector>

namespace mddsp {

enum class FftExecutor {
    cpu,           ///< FftPlan, one thread
    cpu_threads,   ///< FftPlan with a thread pool (see FftChoice::threads)
    cuda,          ///< cuda::FftPlan
};

/// Where the data is before and after the transform.
enum class DataLocation {
    host,    ///< ordinary (pageable) host memory: GPU times include both transfers
    device,  ///< already in GPU memory: GPU times are kernel times
};

struct FftChoice {
    FftExecutor executor = FftExecutor::cpu;
    std::size_t threads = 1;  ///< thread-pool size for cpu_threads
    double predicted_ns = 0;
};

class FftCostModel {
public:
    struct Options {
        /// Thread-pool sizes to calibrate (0 = hardware threads). Empty: none.
        std::vector<std::size_t> pool_sizes{4, 0};
        bool include_cuda = true;          ///< if cuda::available()
        unsigned max_log2_points = 22;     ///< largest N * batch measured, in [6, 28]
        double min_batch_ms = 0.3;         ///< timing batch length (minimum of 3)
    };

    /// Measures this machine (about 1-3 s with the defaults).
    static FftCostModel calibrate(const Options& options);
    static FftCostModel calibrate() { return calibrate(Options{}); }

    /// Predicted time of one call; a negative value means the executor (or
    /// pool size) was not calibrated. `n` must be a power of two for cuda.
    [[nodiscard]] double predict_ns(FftExecutor executor, std::size_t threads, std::size_t n, std::size_t batch,
                                    bool double_precision, DataLocation where) const;

    /// The calibrated executor with the lowest predicted time. Non-power-of-two
    /// sizes are never sent to cuda (not supported there).
    [[nodiscard]] FftChoice choose(std::size_t n, std::size_t batch, bool double_precision,
                                   DataLocation where) const;

    /// Executors and pool sizes in the model, e.g. "cpu, threads(4), threads(24), cuda".
    [[nodiscard]] std::string executors() const;
    [[nodiscard]] double calibration_seconds() const noexcept { return calibration_seconds_; }

    /// Text form (one measurement per line) for caching between processes.
    [[nodiscard]] std::string serialize() const;
    static FftCostModel deserialize(const std::string& text);

private:
    struct Table {
        FftExecutor executor;
        std::size_t threads;
        bool double_precision;
        DataLocation where;
        // log2 sizes x log2 batches grid; times in ns, < 0 where not measured
        std::vector<unsigned> log2_n, log2_b;
        std::vector<double> ns;  // row-major [log2_n][log2_b]
    };
    const Table* find(FftExecutor e, std::size_t threads, bool dp, DataLocation where) const;
    static double interpolate(const Table& t, double ln, double lb);

    std::vector<Table> tables_;
    double calibration_seconds_ = 0;
};

}  // namespace mddsp
