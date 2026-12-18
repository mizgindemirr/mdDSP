# Streaming: ring buffer, overlap-save FIR, latency

## 1. Problem

A real-time audio system calls the processing code with blocks of a fixed or
variable size, under a deadline equal to the block duration (64 samples at
48 kHz: 1.33 ms). The processing must produce the same result whatever the
block boundaries are (state carried across calls), must not allocate or lock
(unbounded latency), and must hand data between threads without blocking.

## 2. Single-producer single-consumer ring buffer

`SpscRingBuffer` holds items in a circular array of capacity $C$ with two
monotonic 64-bit counters: items written $W$ and items read $R$; $W - R$ items
are readable. Only the producer writes $W$ and only the consumer writes $R$.
The producer copies data into the free slots and then publishes it with a
release store of $W$. The consumer's acquire load of $W$ then guarantees that
it sees the data. Freed space is published the same way in the other
direction. No compare-and-swap or lock is needed. Positions are
$W \bmod C$, $R \bmod C$, so any capacity works; copies are split in at most
two contiguous segments. The counters sit on separate cache lines
(false-sharing avoidance).

**Backpressure.** `write` copies as many items as fit and returns the count. A
short write tells the producer that the consumer is behind; the policy (drop,
retry, slow down) belongs to the application, not to the buffer.

The test moves 5 million consecutive integers between two threads in random
chunk sizes and checks that every value arrives exactly once and in order;
it also runs under AddressSanitizer.

## 3. Overlap-save FIR filtering

Direct-form FIR costs $K$ multiply–adds per sample. Overlap-save
(Oppenheim & Schafer 2010, §8.7) processes blocks of $B$ new samples with an
FFT of length $L \ge B + K - 1$. Keep a frame of the last $L$ inputs, the
previous $L - B$ followed by the $B$ new ones. The circular convolution of the
frame with the taps (zero-padded to $L$) equals the linear convolution at
every index $n \ge K - 1$. The last $B$ outputs of the frame are therefore
exact filter outputs, because $L - B \ge K - 1$. With the taps' spectrum
precomputed (and the inverse's $1/L$ folded in), each block costs one
forward and one inverse real FFT of length $L$ plus $L/2+1$ complex products:
$O(\log L)$ per sample.

`FftFirFilter` chooses $L$ as the smallest power of two $\ge B + K - 1$
(at least 2). Until the execution-engine work it used the smallest even 2/3/5-smooth length;
those are mostly mixed-radix sizes, which run on scalar kernels and cost 4–7×
more per sample than the next power of two (`processing-graph.md` §5). A
radix-2 real FFT needs no workspace, so `process` allocates nothing. The output is
aligned with the direct-form filter (no added latency for block-aligned
input), equal up to the FFT-convolution error. The tests bound that error
per block with the convolution bound of `convolution.md` §3, and check bit
identity between any partition into multiples of $B$.

## 4. Measuring latency and jitter

Throughput benchmarks report averages; a real-time system fails on its
*worst* block. `mddsp_phase3_benchmark latency` times every one of 20000
blocks individually and reports p50, p95, p99, p99.9 and the maximum. These
are compared with the block period at 48 kHz. The ratio p99/period is the
fraction of the deadline used in 99 % of blocks; the maximum shows the
outliers caused by the operating system (interrupts, scheduling), which a
general-purpose OS does not bound. Results are in the streaming and transforms report.

## 5. Limitations

- `FftFirFilter` needs input in multiples of its block size. Arbitrary
  callback sizes need a small input/output FIFO in front, which adds up to
  $B - 1$ samples of latency. Non-uniformly partitioned convolution (low
  latency with very long filters) is not implemented.
- There is no streaming STFT synthesis object yet (`Stft::synthesize` is
  offline).

## References

- A. V. Oppenheim, R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson (2010), §8.7.
- M. Herlihy, N. Shavit, *The Art of Multiprocessor Programming*, Morgan Kaufmann (2008), ch. 3 (single-producer single-consumer queues).
