# Memory ownership, lifetime and thread safety

This page states the contracts of the public interfaces: who owns each
buffer, how long a view may be used, what allocates, and what may be shared
between threads. Where a statement has a dedicated test, the test is named in brackets.
See also the [memory safety review](../audit/memory-safety.md).

## C++

**Views do not own.** `std::span` arguments and `RowView` are borrowed for
the duration of the call. The library never keeps a pointer to caller
memory after a call returns.

- `RowView` checks, at construction:
  - a null pointer with a non-empty extent;
  - overlapping writable rows;
  - an end address that overflows (`tests/unit/test_rows.cpp`).
- Read-only rows may overlap or repeat (stride 0). Writable rows may not.

**Plans own their tables and are immutable.**
- `FftPlan`, `RealFftPlan`, `DctPlan`, `Stft`, `SpectrogramPlan` and
  `CepstralPlan` allocate at construction only.
- Their `execute`/`forward`/`analyze` members are `const` and may be called
  from several threads at once on the same plan, as long as each thread
  passes its own output and workspace
  [`Concurrency.SharedFftPlanWithPrivateWorkspaces`,
  `Concurrency.SharedRealFftAndStftPlans`].

**Workspaces belong to the caller.**
- A workspace is caller memory of at least `workspace_size(…)` values. It
  must not overlap the input or the output; this is checked, and a violation
  throws `std::invalid_argument`.
- A workspace may be reused across calls, but not by two calls running at
  the same time.

**Allocation-free paths.** These execution paths make no heap allocation
after construction and one warm-up call, counted by a replaced global
`operator new` (`tests/alloc/test_allocations.cpp`):

| Operation | Condition |
|---|---|
| `FftPlan::execute`, `execute_inplace` | `workspace_size() == 0` (radix-2, mixed radix), or a workspace is passed (Bluestein) |
| `FftPlan::execute(…, ThreadPool&)` | radix-2 from 2¹⁵ points |
| `RealFftPlan::forward`/`inverse`; `DctPlan::forward` | with a workspace where `workspace_size() > 0` |
| `FirFilter`, `SosFilter`, `IirFilter`, `FftFirFilter`, `FilterBank` `process` | — |
| `LmsFilter`, `NlmsFilter`, `RlsFilter` `process`; `PolyphaseResampler::process` | — |
| `SpectrogramPlan::execute`, `CepstralPlan::execute` | with a workspace |
| `Graph::process` | after `compile()` |

`Stft::synthesize` and `DctPlan::inverse` allocate per call, as their headers
state.

**Stateful objects are not thread-safe.**
- Streaming filters, adaptive filters, resamplers, `Graph` and `FilterBank`
  hold the state of one stream.
- Use one object per thread, or synchronise the calls yourself. Concurrent
  calls on one object are a data race.

**`ThreadPool`.**
- `parallel_for` runs every index exactly once and rethrows the first
  exception after all items ran, on every path.
- Concurrent `parallel_for` calls on one pool from different threads are
  serialised.
- A `parallel_for` called from inside a job runs serially in that thread, so
  nested use cannot deadlock
  [`Concurrency.OnePoolUsedFromSeveralThreadsAndNested`].
- The callable is referenced, not copied: it must outlive the call, which it
  does when written inline.

**Moved-from `Graph`.** Its noexcept accessors report an empty graph; every
other member throws `std::logic_error`.

**CUDA.**
- `DeviceBuffer` owns device memory (RAII); `Stream` owns a CUDA stream.
- `cuda::FftPlan::execute_device` takes raw device pointers. It verifies:
  - that the current device is the plan's device;
  - that `batch * size` does not overflow;
  - that no pointer is null;
  - that each pointer is device memory of the plan's device;
  - that the three buffers do not overlap.
- It cannot verify that the allocations are long enough, or that the memory
  stays alive until the stream has executed the transform. Both are the
  caller's responsibility.
- `FftPlan::execute` with host data stages through mdDSP's own memory
  pool (see [backends](backends.md)), synchronises before returning, and
  keeps at most 64 MiB cached per device.

## Python (NumPy API)

**Inputs are borrowed.**
- A contiguous input of the computation dtype is read in place. A copy is
  made only when the dtype or the layout requires one (`mddsp.would_copy`).
- The array is referenced for the duration of the call. The GIL is released
  during the compiled loop, so another Python thread could still write to
  the same array meanwhile; that is a race on the caller's data, not
  detected by mdDSP.

**Results own their memory.** They are NumPy arrays, or NumPy arrays over
capsule-owned C++ vectors, valid after every input and plan is gone
[`test_results_own_their_memory`].

**DLPack.**
- CPU producers are imported with `np.from_dlpack`, without a copy. The
  resulting view keeps the producer alive
  [`test_dlpack_import_keeps_the_producer_alive`].
- GPU producers raise `TypeError`: data is never moved to the host
  implicitly.

**`out=`.** A preallocated output must have the exact dtype, native byte
order and a supported layout. Otherwise the call raises; it never writes into
a temporary and drops it.

**Concurrency.**
- Stateless functions share plan caches and thread pools between threads
  and give bitwise-identical results under concurrent calls
  [`test_stateless_functions_are_deterministic_under_concurrency`].
- Stateful objects (`FirFilter`, `SosFilter`, `IirFilter`, LMS/NLMS/RLS,
  `Graph`) raise `RuntimeError` when a second thread enters one that is in
  use.
- Thread pools are cached per size. The cached pools hold at most twice the
  hardware threads in total.

## Python (`mddsp.torch`)

**Outputs are PyTorch tensors.**
- They are allocated by PyTorch's allocator or wrap NumPy results.
- They never alias the inputs
  [`test_torch_outputs_share_no_memory_with_inputs_and_survive_them`].

**Autograd saves only what the requested gradients need**
(docs/guide/torch.md, "Gradients").
- `LearnableFilterBank` saves its broadcast input as one storage.
- The coefficient gradient reads the shared rows directly instead of
  materialising a copy per filter.

**CUDA operators** run on PyTorch's current stream. Their inputs, outputs
and workspaces are PyTorch tensors, so the caching allocator does not reuse
the memory before the kernels complete.
