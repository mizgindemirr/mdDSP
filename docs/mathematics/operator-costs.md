# Operator cost characteristics

This page lists the computational properties of the priority operators, as
input for hardware analysis. It distinguishes three kinds of
numbers:

- **Estimate.** Derived from the algorithm: operation counts and compulsory
  memory traffic. These are not measurements.
- **Measured.** Wall-clock time from the PyTorch and differentiable DSP benchmarks (Ryzen 9 7900,
  RTX 5070). The raw data is in `docs/performance/data/`.
- **Derived.** An estimated operation count divided by a measured time,
  giving an *effective* rate. It shows how far an implementation is from a
  nominal count. It is not a hardware counter.

No hardware performance counters were read in the differentiable DSP work; the development
machine has no counter access configured. Every "FLOP" and "byte" below is
an estimate.

## Conventions

- $N$: transform length.
- $B$: number of signals (rows).
- $L$: signal length.
- $M$: number of FIR taps.
- $T$: number of STFT frames; $N_f$: frame length; $H$: hop.
- Real-flop counts follow the usual nominal convention: a complex FFT of
  length $N$ is $5N\log_2 N$ real operations, whatever the radix. A real FFT
  is half of that plus $O(N)$.
- Compulsory traffic is reading each input once and writing each output
  once, with the element size $s$ (4 bytes for float32, 8 for complex64).
- Pass traffic is what an implementation that streams the whole array
  once per pass would move. It applies when the data does not fit in cache:
  the Ryzen 9 7900 has 1 MiB of L2 per core and 64 MiB of L3 in total.

## Estimates per operator

| Operator (forward) | Real FLOPs (estimate) | Compulsory traffic | Workspace | Complexity |
|---|---|---|---|---|
| complex FFT | $5 N\log_2 N$ per row | $2\cdot 2 s N$ per row | 0; Bluestein lengths: $M \ge 2N-1$ complex | $O(N\log N)$ |
| real FFT (even $N$) | $\approx 2.5 N\log_2 N + 6N$ | $sN + 2s(N/2+1)$ | as the half-length complex FFT | $O(N\log N)$ |
| STFT | $T(2.5 N_f\log_2 N_f + 7N_f)$ | $sL + 2sT(N_f/2+1)$ | none per call when the real FFT of $N_f$ needs no workspace; otherwise one real-FFT workspace per call | $O(T N_f \log N_f)$ |
| mel spectrogram | STFT $+ 3T(N_f/2+1) + 2T\,\mathrm{nnz}(W)$ | as STFT, output $sTF$ | `SpectrogramPlan`: $T(N_f/2+1)$ complex + $L+N_f$ reals | as STFT |
| MFCC | mel $+ T(2.5F\log_2F + O(F))$ + $TF$ logarithms | output $sTc$ | `CepstralPlan`: $TF + F$ reals + DCT workspace | as STFT |
| FIR (direct) | $2LM$ per row | $sL$ in, $sL$ out, $sM$ taps | 0 | $O(LM)$ |
| FIR tap gradient (direct) | $2LM$ per row, in double | $2sL$ in, $sM$ out | 0 | $O(LM)$ |
| FIR tap gradient (FFT) | $3\cdot 2.5 L'\log_2 L' + 3L'$ per row, $L' = 2^{\lceil\log_2(L+M-1)\rceil}$ | $2sL$ in, $sM$ out | $O(L')$ per row (padded rows and spectra) | $O(L'\log L')$ |
| convolution, FFT method | $3\cdot 2.5 L'\log_2 L' + 3L'$, $L' = 2^{\lceil\log_2(L+M-1)\rceil}$ | $s(L+M) + s(L+M-1)$ | $O(L')$ | $O(L'\log L')$ |

For float32 at $N = 48000$, the compulsory traffic of one real FFT is about
0.38 MB. The nominal work is about 1.9 MFLOP, so the arithmetic intensity is
about 4.9 FLOP/byte. A large FFT is therefore near the balance point of a
desktop CPU. Once its working set leaves L2, pass traffic dominates the cost.

## Backward passes

- **FFT family:** the backward of each operator is one transform of the
  same size, with the same cost as the forward. Nothing is saved.
- **STFT:**
  - grad_x costs $T$ inverse real FFTs, the window product and an
    overlap-add. The overlap-add adds $T N_f$ additions and $sL$ of output
    traffic.
  - grad_window additionally needs the frames of $x$: $T N_f$ multiply-adds,
    plus the saved signal ($sL$).
- **ISTFT:** grad_Z costs $T$ real FFTs, plus the denominator $D$
  ($TN_f$ additions, recomputed in the backward pass).
- **FIR:**
  - grad_x is one FIR pass on time-reversed data, $2LM$;
  - grad_h is the tap gradient: the direct kernel ($2LM$ per row in double)
    below the measured crossover, the FFT correlation above it. The
    crossover is $M \ge 16$ on one thread and $M \ge 64$ multithreaded. A
    reduction over the rows follows;
  - saved: the signal for grad_h, the coefficients for grad_x.
- **Convolution:**
  - grad_a is one valid correlation, using the planner's method;
  - grad_b is the tap-gradient kernel with $L_g = L+M-1$.

## Parallelism

| Level | Where it applies | State |
|---|---|---|
| Rows (signals, channels) | every batch operator: rows are independent | implemented (`for_each_row`, thread pool; RFFT/IRFFT since the differentiable DSP work, gated below 32768 samples per call) |
| Within one transform | stage-level butterflies (independent across `k` in each mixed-radix stage) | radix-2: SIMD and threads; mixed radix: scalar, one thread (differentiable DSP report §5) |
| Output samples of FIR | independent | SIMD (AVX2 kernel, also used for AVX-512 requests; NEON tested on hosted ARM64 CI) |
| Lags of the tap gradient | independent; reduction over rows | rows in parallel; lags scalar |
| GPU | rows and butterflies | complex radix-2 FFT only |

## Measured and derived figures

The measurements give the following derived rates; for example, a
5.9 ns/point complex64 FFT at $N = 24000$ is $5\log_2(24000) \approx 73$
nominal FLOP per point in 5.9 ns, about 12 GFLOP/s.

| Case | Measured | Derived nominal rate |
|---|---|---|
| complex FFT, radix-2 ($N$ = 16384, 32768), one thread | 2.3–2.4 ns/point | ≈ 30 GFLOP/s |
| complex FFT, mixed radix ($N$ = 24000, 24576, 25000, 30000), one thread | 5.9–6.4 ns/point | ≈ 11–12 GFLOP/s |
| `torch.fft.fft`, same lengths, one thread | 1.7–2.4 ns/point | ≈ 30–40 GFLOP/s |

The gap between the two mdDSP rows does not depend on which odd factors
the length contains. 24576 = 2¹³·3 has one radix-3 stage and is as slow as
lengths with three radix-5 stages. This points to the mixed-radix code path
as a whole: its radix-2 and radix-4 stages are also scalar. The
butterflies themselves are not the cause. Confirming this with
vectorisation reports and hardware counters is a future optimization work task.

## Expected bottlenecks

- **Mixed-radix FFT.** Compute-bound on scalar code (above). The likely
  remedy is SIMD over independent butterflies, with twiddles stored
  stage-major, kept bit-identical by preserving the operation order.
- **Large transforms** ($N \gtrsim 2^{17}$, complex64, beyond L2). Memory
  traffic of the passes dominates.
- **FIR with small $M$.** Bound by memory and loop overhead: 2 FLOP per tap
  and sample, and the signal is streamed once.
- **Tap gradient.** The direct path is scalar double accumulation: compute-
  and latency-bound, $2LM$ per row. The differentiable DSP work measured it against the FFT
  path:
  - at 16000 samples the FFT path costs about the same for every $M$ up to
    255;
  - it overtakes the direct path at $M \approx 12$ on one thread and
    $M \approx 54$ multithreaded.

  The backward now picks between the two at those crossovers. A SIMD direct
  kernel would move the crossovers up; it is left for future optimization work.
- **CUDA `rfft`/`irfft`.** These build on the complex FFT with promotion
  and Hermitian-extension copies made with PyTorch tensor operations. They
  move 2–4× the compulsory traffic and are slower than cuFFT's real
  transforms (differentiable DSP report).
- **ISTFT backward at the signal edges.** Not a throughput issue, but the
  gradient magnitude scales with $1/w$ (docs/mathematics/differentiable-dsp.md §5).
