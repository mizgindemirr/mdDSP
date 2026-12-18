# ADR-0013: Thread parallelism through an explicit pool, with deterministic results

- Status: accepted
- Date: 2026-12-15

## Context

The execution engine needs multithreaded FFTs.
The options:

- **OpenMP** is not uniformly available. MSVC supports only OpenMP 2.0 by
  default, and Apple Clang ships without it. It also makes the runtime a
  global property of the process.
- **Global threads behind `execute()`** would break ADR-0003. Execution would
  stop being `const`, allocation-free and safe to call from an audio callback.
- **An explicit pool argument** keeps the existing serial API untouched and
  makes the use of other threads visible at the call site.

## Decision

1. **`ThreadPool` with `parallel_for`.**
   - $T$ threads include the caller, so $T-1$ workers. Items are claimed from
     an atomic counter.
   - The first exception is rethrown in the caller after all items finish.
   - A `parallel_for` called from inside a job runs serially in that thread,
     so nesting cannot deadlock. Concurrent calls on one pool are serialised.
   - `ThreadPool::shared()` gives a process-wide pool with one thread per
     hardware thread.
2. **New overloads take the pool.** The serial `execute` is unchanged.
   - `FftPlan::execute(in, out, dir, norm, pool)` splits one out-of-place
     radix-2 transform of $N \ge 2^{15}$ in three phases:
     1. the permutation, by tile ranges;
     2. independent sub-transforms of $N/B$ contiguous blocks, for all stages
        whose butterfly groups fit in a block;
     3. the remaining $\log_2(N/B)$ stages, by ranges of butterflies within each
        stage.
   - Other sizes and algorithms run serially.
   - `FftPlan::execute_batch(in, out, dir, norm, pool)` distributes rows; each
     part allocates one workspace.
3. **Results are bit-identical to the serial transform** for every thread
   count.
   - Every butterfly sees the same operands, twiddle and operations as in the
     serial order. Only the order between independent butterflies changes.
   - Tests assert this with `memcmp` for $2^{15}..2^{20}$, 2/3/8 threads and
     every SIMD level, and for batches of mixed-radix and Bluestein rows.
4. **Python** exposes `workers` on `fft`/`ifft` (default 1, `-1` for all
   hardware threads), with pools cached per size inside the module.
   (Later changes: `workers` is capped at the number of hardware threads,
   and the cached pools are evicted least-recently-used so that together
   they hold at most twice the hardware threads; see
   [Arrays](../../guide/arrays.md).)

## Consequences

- Threading is opt-in and explicit; real-time code keeps the serial,
  allocation-free path. The parallel paths allocate nothing for single
  transforms, but `execute_batch` allocates one workspace per part. It is
  meant for offline batches.
- Synchronisation costs one barrier per review-3 stage. On the development
  machine, scaling stops at about 4 threads for $2^{16}..2^{20}$, and at 8 for
  $2^{22}$. Beyond that the waking cost of the condition variables and the
  memory bandwidth dominate (CPU and CUDA report, §5.3). A size-dependent cap on
  the thread count is left to the execution-engine work cost model instead of being guessed
  here.
- Mixed-radix and Bluestein single transforms are not parallelised; they
  remain serial inside a batch row.
