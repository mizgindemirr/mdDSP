#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <type_traits>
#include <memory>
#include <thread>
#include <vector>

namespace mddsp {

/// Non-owning reference to a callable `void(std::size_t)`, valid while the
/// referenced callable lives (parallel_for only uses it during the call).
/// Unlike std::function it never allocates: parallel_for(…, std::function)
/// heap-allocated whenever a lambda's captures exceeded the small-object
/// buffer, so the threaded FFT made 4 allocations per call although it is
/// documented as allocation-free (Phase 9.3).
class IndexFunction {
public:
    template <typename F>
        requires(!std::is_same_v<std::remove_cvref_t<F>, IndexFunction> && std::is_invocable_v<F&, std::size_t>)
    IndexFunction(F&& f) noexcept  // NOLINT(google-explicit-constructor): implicit, as std::function
        : object_(const_cast<void*>(static_cast<const void*>(std::addressof(f)))),
          call_([](void* o, std::size_t i) { (*static_cast<std::remove_reference_t<F>*>(o))(i); }) {}

    void operator()(std::size_t i) const { call_(object_, i); }

private:
    void* object_;
    void (*call_)(void*, std::size_t);
};

/// Fixed set of worker threads for data-parallel loops.
///
/// parallel_for(count, fn) calls fn(i) for every i in [0, count), spread over
/// the workers and the calling thread, and returns when all calls are done.
/// The first exception thrown by fn is rethrown in the caller (remaining items
/// are still processed). Calls made from inside fn run serially in that thread
/// (no nested parallelism, hence no deadlock). One parallel_for at a time per
/// pool: concurrent calls from different threads are serialised.
class ThreadPool {
public:
    /// `threads` >= 1 counts the calling thread: threads - 1 workers are started.
    /// If starting a worker fails, the ones already started are stopped and
    /// joined and the exception (std::system_error, std::bad_alloc) propagates.
    explicit ThreadPool(std::size_t threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return workers_.size() + 1; }

    /// Allocation-free (the callable is referenced, not copied).
    void parallel_for(std::size_t count, IndexFunction fn);

    /// A process-wide pool with one thread per hardware thread, created on first use.
    static ThreadPool& shared();

private:
    void worker_loop();
    void run_items();

    std::vector<std::thread> workers_;
    std::mutex call_mutex_;  // serialises parallel_for calls
    std::mutex mutex_;
    std::condition_variable start_cv_, done_cv_;
    std::uint64_t generation_ = 0;
    bool stop_ = false;
    const IndexFunction* job_ = nullptr;
    std::size_t count_ = 0;
    std::atomic<std::size_t> next_{0};
    std::size_t active_ = 0;  // workers still inside the current job
    std::exception_ptr error_;
};

}  // namespace mddsp
