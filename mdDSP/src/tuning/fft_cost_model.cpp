// Measured FFT cost model (ADR-0016).

#include "mddsp/tuning/fft_cost_model.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mddsp/backends/cuda.hpp"
#include "mddsp/core/thread_pool.hpp"
#include "mddsp/transforms/fft.hpp"

namespace mddsp {

namespace {

using Clock = std::chrono::steady_clock;

constexpr unsigned kLog2N[] = {6, 8, 10, 12, 14, 16, 18, 20, 22};
constexpr unsigned kLog2B[] = {0, 1, 4, 8};

template <typename Call>
double time_ns(const Call& call, double min_batch_ms) {
    call();  // warm-up (first-touch, plan caches)
    auto run = [&](std::size_t reps) {
        const auto t0 = Clock::now();
        for (std::size_t i = 0; i < reps; ++i) call();
        return std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    };
    std::size_t reps = 1;
    while (run(reps) < min_batch_ms * 1e6 && reps < (std::size_t{1} << 20)) reps *= 2;
    double best = INFINITY;
    for (int i = 0; i < 3; ++i) best = std::min(best, run(reps) / static_cast<double>(reps));
    return best;
}

const char* executor_name(FftExecutor e) {
    switch (e) {
        case FftExecutor::cpu: return "cpu";
        case FftExecutor::cpu_threads: return "threads";
        case FftExecutor::cuda: return "cuda";
    }
    return "?";
}

}  // namespace

const FftCostModel::Table* FftCostModel::find(FftExecutor e, std::size_t threads, bool dp, DataLocation where) const {
    for (const auto& t : tables_) {
        if (t.executor == e && t.double_precision == dp && t.where == where &&
            (e != FftExecutor::cpu_threads || t.threads == threads)) {
            return &t;
        }
    }
    return nullptr;
}

double FftCostModel::interpolate(const Table& t, double ln, double lb) {
    const std::size_t cols = t.log2_b.size();
    if (t.log2_n.empty() || cols == 0 || t.ns.size() != t.log2_n.size() * cols) return -1.0;  // no data
    // Time of grid row r at log2 batch lb: log-linear between measured
    // columns, linear in the batch count beyond the last measured one.
    // Only measured (positive) cells are used. A batch below the first
    // measured column takes that column's time; between two measured
    // columns the time is log-linear. The previous version read column c + 1
    // past the end of a one-column table and took std::log of unmeasured
    // (negative) cells (Phase 9.8, SC-009).
    auto row_time = [&](std::size_t r) {
        const double* ns = t.ns.data() + r * cols;
        std::size_t first = cols, last = cols;
        for (std::size_t c = 0; c < cols; ++c) {
            if (ns[c] > 0) {
                if (first == cols) first = c;
                last = c;
            }
        }
        if (last == cols) return -1.0;
        if (lb >= t.log2_b[last]) return ns[last] * std::exp2(lb - t.log2_b[last]);
        if (lb <= t.log2_b[first]) return ns[first];
        std::size_t lo = first;
        for (std::size_t c = first + 1; c <= last; ++c) {
            if (!(ns[c] > 0)) continue;
            if (t.log2_b[c] > lb) {
                const double f = (lb - t.log2_b[lo]) / (t.log2_b[c] - t.log2_b[lo]);
                return std::exp(std::log(ns[lo]) + f * (std::log(ns[c]) - std::log(ns[lo])));
            }
            lo = c;
        }
        return ns[last];
    };
    const std::size_t rows = t.log2_n.size();
    if (ln <= t.log2_n.front()) return row_time(0);
    if (ln >= t.log2_n.back()) {
        // Beyond the grid: scale by N log N from the largest measured size.
        const double t_last = row_time(rows - 1);
        const double n0 = t.log2_n.back();
        return t_last < 0 ? -1.0 : t_last * std::exp2(ln - n0) * (ln / n0);
    }
    std::size_t r = 0;
    while (t.log2_n[r + 1] <= ln) ++r;
    const double ta = row_time(r), tb = row_time(r + 1);
    if (ta < 0 || tb < 0) return -1.0;
    const double f = (ln - t.log2_n[r]) / (t.log2_n[r + 1] - t.log2_n[r]);
    return std::exp(std::log(ta) + f * (std::log(tb) - std::log(ta)));
}

double FftCostModel::predict_ns(FftExecutor executor, std::size_t threads, std::size_t n, std::size_t batch,
                                bool double_precision, DataLocation where) const {
    if (n == 0 || batch == 0) return -1.0;
    if (executor != FftExecutor::cuda && where == DataLocation::device) return -1.0;
    if (executor == FftExecutor::cuda && !std::has_single_bit(n)) return -1.0;
    const Table* t = find(executor, threads, double_precision, where);
    if (!t) return -1.0;
    return interpolate(*t, std::log2(static_cast<double>(n)), std::log2(static_cast<double>(batch)));
}

FftChoice FftCostModel::choose(std::size_t n, std::size_t batch, bool double_precision, DataLocation where) const {
    FftChoice best{FftExecutor::cpu, 1, -1.0};
    // A loaded model may come from a machine with a GPU: skip executors this
    // process cannot run instead of choosing them (Phase 9.1 audit, L14).
    const bool gpu = cuda::available();
    for (const auto& t : tables_) {
        if (t.double_precision != double_precision || t.where != where) continue;
        if (t.executor == FftExecutor::cuda && !gpu) continue;
        // A single transform of a non-power-of-two size runs serially even
        // with a pool, and is not supported on the GPU.
        if (!std::has_single_bit(n) && (t.executor == FftExecutor::cuda ||
                                        (t.executor == FftExecutor::cpu_threads && batch == 1))) {
            continue;
        }
        const double p = predict_ns(t.executor, t.threads, n, batch, double_precision, where);
        if (p >= 0 && (best.predicted_ns < 0 || p < best.predicted_ns)) best = {t.executor, t.threads, p};
    }
    if (best.predicted_ns < 0) {
        throw std::logic_error("FftCostModel::choose: no calibrated executor for this precision and data location");
    }
    return best;
}

std::string FftCostModel::executors() const {
    std::ostringstream os;
    std::vector<std::string> seen;
    for (const auto& t : tables_) {
        std::string name = executor_name(t.executor);
        if (t.executor == FftExecutor::cpu_threads) name += "(" + std::to_string(t.threads) + ")";
        if (std::find(seen.begin(), seen.end(), name) == seen.end()) seen.push_back(name);
    }
    for (std::size_t i = 0; i < seen.size(); ++i) os << (i ? ", " : "") << seen[i];
    return os.str();
}

namespace {

template <Real T>
void calibrate_precision(std::vector<std::vector<double>>& out_rows, FftExecutor e, ThreadPool* pool, DataLocation where,
                         const FftCostModel::Options& o, const std::vector<Complex<T>>& x, std::vector<Complex<T>>& y,
                         const std::vector<unsigned>& ln, const std::vector<unsigned>& lb) {
    (void)where;
    out_rows.assign(ln.size(), std::vector<double>(lb.size(), -1.0));
    std::unique_ptr<cuda::Stream> stream;
    std::unique_ptr<cuda::DeviceBuffer<Complex<T>>> din, dout, dws;
    if (e == FftExecutor::cuda && where == DataLocation::device) {
        const std::size_t total = std::size_t{1} << o.max_log2_points;
        stream = std::make_unique<cuda::Stream>();
        din = std::make_unique<cuda::DeviceBuffer<Complex<T>>>(total);
        dout = std::make_unique<cuda::DeviceBuffer<Complex<T>>>(total);
        dws = std::make_unique<cuda::DeviceBuffer<Complex<T>>>(total);
        din->upload(std::span<const Complex<T>>(x.data(), total));
    }
    for (std::size_t r = 0; r < ln.size(); ++r) {
        const std::size_t n = std::size_t{1} << ln[r];
        const FftPlan<T> cpu_plan(n);
        std::unique_ptr<cuda::FftPlan<T>> gpu_plan;
        if (e == FftExecutor::cuda) gpu_plan = std::make_unique<cuda::FftPlan<T>>(n);
        for (std::size_t c = 0; c < lb.size(); ++c) {
            if (ln[r] + lb[c] > o.max_log2_points) continue;
            const std::size_t b = std::size_t{1} << lb[c];
            const std::span<const Complex<T>> in(x.data(), n * b);
            const std::span<Complex<T>> outs(y.data(), n * b);
            double ns = -1;
            switch (e) {
                case FftExecutor::cpu:
                    ns = time_ns([&] {
                        for (std::size_t i = 0; i < b; ++i) {
                            cpu_plan.execute(in.subspan(i * n, n), outs.subspan(i * n, n), Direction::forward);
                        }
                    }, o.min_batch_ms);
                    break;
                case FftExecutor::cpu_threads:
                    ns = time_ns([&] {
                        if (b == 1) {
                            cpu_plan.execute(in, outs, Direction::forward, Normalization::backward, *pool);
                        } else {
                            cpu_plan.execute_batch(in, outs, Direction::forward, Normalization::backward, *pool);
                        }
                    }, o.min_batch_ms);
                    break;
                case FftExecutor::cuda:
                    if (where == DataLocation::host) {
                        ns = time_ns([&] { gpu_plan->execute(in, outs, Direction::forward); }, o.min_batch_ms);
                    } else {
                        ns = time_ns([&] {
                            gpu_plan->execute(*din, *dout, b, Direction::forward, Normalization::backward, *dws, *stream);
                            stream->synchronize();
                        }, o.min_batch_ms);
                    }
                    break;
            }
            out_rows[r][c] = ns;
        }
    }
}

}  // namespace

FftCostModel FftCostModel::calibrate(const Options& o) {
    // Below the smallest grid size every table would be empty (choose() then
    // read front() of an empty grid); above 28 the measurement buffers alone
    // exceed 8 GiB, and the shift below is undefined from 64 on (audit M5).
    if (o.max_log2_points < kLog2N[0] || o.max_log2_points > 28) {
        throw std::invalid_argument("FftCostModel::calibrate: max_log2_points must be in [6, 28]");
    }
    const auto t0 = Clock::now();
    FftCostModel m;
    std::vector<unsigned> ln, lb(std::begin(kLog2B), std::end(kLog2B));
    for (unsigned v : kLog2N) {
        if (v <= o.max_log2_points) ln.push_back(v);
    }
    const std::size_t total = std::size_t{1} << o.max_log2_points;
    std::vector<std::size_t> pools;
    for (std::size_t p : o.pool_sizes) {
        const std::size_t threads = p ? p : std::max(1u, std::thread::hardware_concurrency());
        if (threads > 1 && std::find(pools.begin(), pools.end(), threads) == pools.end()) pools.push_back(threads);
    }
    const bool gpu = o.include_cuda && cuda::available();

    auto run_precision = [&](auto tag) {
        using T = decltype(tag);
        std::vector<Complex<T>> x(total), y(total);
        std::mt19937_64 rng(1);
        std::uniform_real_distribution<double> d(-1, 1);
        for (auto& v : x) v = {static_cast<T>(d(rng)), static_cast<T>(d(rng))};
        auto add = [&](FftExecutor e, std::size_t threads, DataLocation where, ThreadPool* pool) {
            Table t{e, threads, sizeof(T) == 8, where, ln, lb, {}};
            std::vector<std::vector<double>> rows;
            calibrate_precision<T>(rows, e, pool, where, o, x, y, ln, lb);
            for (const auto& row : rows) t.ns.insert(t.ns.end(), row.begin(), row.end());
            m.tables_.push_back(std::move(t));
        };
        add(FftExecutor::cpu, 1, DataLocation::host, nullptr);
        for (std::size_t p : pools) {
            ThreadPool pool(p);
            add(FftExecutor::cpu_threads, p, DataLocation::host, &pool);
        }
        if (gpu) {
            add(FftExecutor::cuda, 1, DataLocation::host, nullptr);
            add(FftExecutor::cuda, 1, DataLocation::device, nullptr);
        }
    };
    run_precision(float{});
    run_precision(double{});
    m.calibration_seconds_ = std::chrono::duration<double>(Clock::now() - t0).count();
    return m;
}

std::string FftCostModel::serialize() const {
    std::ostringstream os;
    os.precision(17);
    os << "mddsp-fft-cost-model 1 " << calibration_seconds_ << "\n";
    for (const auto& t : tables_) {
        os << "table " << static_cast<int>(t.executor) << " " << t.threads << " " << (t.double_precision ? 1 : 0) << " "
           << static_cast<int>(t.where) << " " << t.log2_n.size() << " " << t.log2_b.size() << "\n";
        for (auto v : t.log2_n) os << v << " ";
        os << "\n";
        for (auto v : t.log2_b) os << v << " ";
        os << "\n";
        for (double v : t.ns) os << v << " ";
        os << "\n";
    }
    return os.str();
}

FftCostModel FftCostModel::deserialize(const std::string& text) {
    std::istringstream is(text);
    std::string magic, word;
    int version = 0;
    FftCostModel m;
    if (!(is >> magic >> version >> m.calibration_seconds_) || magic != "mddsp-fft-cost-model" || version != 1) {
        throw std::invalid_argument("FftCostModel::deserialize: not a version-1 cost model");
    }
    while (is >> word) {
        if (word != "table") throw std::invalid_argument("FftCostModel::deserialize: malformed text");
        int e = 0, dp = 0, where = 0;
        std::size_t threads = 0, rows = 0, cols = 0;
        if (!(is >> e >> threads >> dp >> where >> rows >> cols) || e < 0 || e > 2 || where < 0 || where > 1 ||
            rows == 0 || cols == 0 || rows > 64 || cols > 64) {
            throw std::invalid_argument("FftCostModel::deserialize: malformed table header");
        }
        Table t{static_cast<FftExecutor>(e), threads, dp != 0, static_cast<DataLocation>(where), {}, {}, {}};
        t.log2_n.resize(rows);
        t.log2_b.resize(cols);
        t.ns.resize(rows * cols);
        for (auto& v : t.log2_n) is >> v;
        for (auto& v : t.log2_b) is >> v;
        for (auto& v : t.ns) is >> v;
        if (!is) throw std::invalid_argument("FftCostModel::deserialize: truncated table");
        // Only what calibrate() can produce: a table choose() cannot use used
        // to load and fail later with an unrelated error (Phase 9.1 audit, L1).
        const bool threaded = t.executor == FftExecutor::cpu_threads;
        if ((threaded && t.threads < 2) || (!threaded && t.threads != 1)) {
            throw std::invalid_argument("FftCostModel::deserialize: invalid thread count for the executor");
        }
        if (t.where == DataLocation::device && t.executor != FftExecutor::cuda) {
            throw std::invalid_argument("FftCostModel::deserialize: only CUDA tables can describe device data");
        }
        auto increasing = [](const std::vector<unsigned>& v) {
            for (std::size_t i = 1; i < v.size(); ++i) {
                if (v[i] <= v[i - 1]) return false;
            }
            return true;
        };
        if (!increasing(t.log2_n) || !increasing(t.log2_b) || t.log2_n.back() > 40 || t.log2_b.back() > 40) {
            throw std::invalid_argument("FftCostModel::deserialize: grid axes must be increasing and at most 40");
        }
        for (double v : t.ns) {
            if (!std::isfinite(v) || v == 0) {
                throw std::invalid_argument("FftCostModel::deserialize: times must be finite and non-zero (< 0: not measured)");
            }
        }
        m.tables_.push_back(std::move(t));
    }
    return m;
}

}  // namespace mddsp
