#include "mddsp/core/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>

namespace mddsp {
namespace {
thread_local bool inside_job = false;
}

ThreadPool::ThreadPool(std::size_t threads) {
    if (threads == 0) throw std::invalid_argument("ThreadPool: at least one thread is required");
    workers_.reserve(threads - 1);
    try {
        for (std::size_t i = 1; i < threads; ++i) workers_.emplace_back([this] { worker_loop(); });
    } catch (...) {
        // The destructor does not run for a partly constructed object, and
        // destroying a joinable std::thread calls std::terminate (audit M3):
        // stop and join the workers started so far, then report the failure.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        start_cv_.notify_all();
        for (auto& t : workers_) t.join();
        throw;
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    start_cv_.notify_all();
    for (auto& t : workers_) t.join();
}

ThreadPool& ThreadPool::shared() {
    static ThreadPool pool(std::max(1u, std::thread::hardware_concurrency()));
    return pool;
}

void ThreadPool::run_items() {
    inside_job = true;
    for (;;) {
        const std::size_t i = next_.fetch_add(1, std::memory_order_relaxed);
        if (i >= count_) break;
        try {
            (*job_)(i);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }
    inside_job = false;
}

void ThreadPool::worker_loop() {
    std::uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
        }
        run_items();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (--active_ == 0) done_cv_.notify_one();
        }
    }
}

void ThreadPool::parallel_for(std::size_t count, IndexFunction fn) {
    if (count == 0) return;
    if (inside_job || workers_.empty() || count == 1) {
        // Same contract as the parallel path (thread_pool.hpp): every item
        // runs, and the first exception is rethrown at the end. The serial
        // path used to stop at the first exception, so whether the other
        // items ran depended on the pool size (Phase 9.1 audit, L2).
        std::exception_ptr first;
        for (std::size_t i = 0; i < count; ++i) {
            try {
                fn(i);
            } catch (...) {
                if (!first) first = std::current_exception();
            }
        }
        if (first) std::rethrow_exception(first);
        return;
    }
    std::lock_guard<std::mutex> call(call_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        job_ = &fn;
        count_ = count;
        next_.store(0, std::memory_order_relaxed);
        active_ = workers_.size();
        error_ = nullptr;
        ++generation_;
    }
    start_cv_.notify_all();
    run_items();
    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [&] { return active_ == 0; });
        job_ = nullptr;
        error = error_;
    }
    if (error) std::rethrow_exception(error);
}

}  // namespace mddsp
