# DSP fundamentals

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-15. All numbers were produced by the programs and scripts in
this repository on the machine described in §6; raw outputs are in
`docs/performance/data/` (`phase2_*`).

## 1. What was done

| Area | C++ | Python | Documentation |
|---|---|---|---|
| Real-input FFT, in-place mode | `RealFftPlan` | `rfft`, `irfft`, `RealFftPlan` | `mathematics/real-fft.md`, ADR-0007 |
| Batched FFT along any axis | (plans per row) | `fft`, `ifft`, `rfft`, `irfft` with `axis=` | — |
| Windows | `window::hann/hamming/blackman/kaiser/general_cosine`, `bessel_i0` | `mddsp.windows` | `mathematics/windows.md` |
| Convolution, correlation, circular convolution; direct / FFT / automatic | `convolve`, `correlate`, `circular_convolve` | same, with `mode="full"/"same"/"valid"` | `mathematics/convolution.md` |
| STFT and least-squares ISTFT; COLA/NOLA | `Stft`, `satisfies_cola/nola` | `stft`, `istft` | `mathematics/stft.md` |
| Streaming filters (block-invariant, allocation-free) | `FirFilter`, `SosFilter`, `IirFilter` | `mddsp.filter.*Filter`, `sosfilt`, `lfilter`, `fir_filter`, `lowpass`… | `mathematics/digital-filters.md`, ADR-0009 |
| IIR design: Butterworth, Chebyshev I/II, elliptic; LP/HP/BP/BS | `design::iir_zpk/iir_sos` | `butter`, `cheby1`, `cheby2`, `ellip` | same, ADR-0008 |
| FIR design (window method) | `design::fir_window` | `firwin` | same |
| Analysis: frequency response, roots, stability | `analysis::*` | `freqz`, `sosfreqz`, `roots`, `sos2zpk`, `is_stable` | same |
| Spectral estimation | `spectral::periodogram/welch/cross_spectral_density/coherence` | `mddsp.spectral` | `mathematics/spectral-estimation.md` |
| the initial FFT implementation follow-up: twiddle generation | `generate_unit_roots` | — | — |

The target call from the design requirements,
`dsp.filter.lowpass(signal, cutoff=3000, sample_rate=16000)`, works. Its
`backend=` argument is deliberately not accepted until a second backend exists
(ADR-0005).

## 2. Test results

| Suite | Configuration | Result |
|---|---|---|
| GoogleTest | Release, `/W4 /WX` | 132/132 passed (53 from the initial FFT implementation) |
| GoogleTest | Debug (CRT leak check) | passed (§2.2) |
| GoogleTest | AddressSanitizer | passed (§2.2) |
| pytest (API, accuracy, design accuracy) | Release extension | 262/262 passed |
| Examples (`filter_stream`, `filter_and_spectrum.py`) | Release | run; 1 kHz in band (−0.44 dB, within the 0.5 dB ripple), 5 kHz suppressed by 63 dB (spec 60 dB) |

### 2.1 What the new tests establish

- **Real FFT:** exact small cases ([1,2,3,4] → [10, −2+2i, −2]); agreement
  with the complex FFT within the derived bound
  $2B(N/2) + 2(8u+\mu)$ for N up to 2^16, both precisions; round trip in all
  normalisations; in-place mode bit-identical to out-of-place; DC/Nyquist
  imaginary parts exactly zero; size and overlap validation.
- **Twiddle generator:** bit-identical to the reference `unit_root` for ten
  sizes including non-powers of two.
- **Windows:** exact symmetry; periodic = truncated symmetric (bitwise); exact
  Hann zeros and peak; ENBW equal to the closed-form values (1.5, 1.36283,
  1.72676); I0 against 30-digit values to 8u; agreement with
  `scipy.signal.windows` to 1e-14.
- **Convolution:** exact for small integers (direct); FFT method within the
  derived normwise bound (`convolution.md` §3); direct method within the
  inner-product bound $\gamma_m(|a|*|b|)$; circular shift by an impulse;
  correlation against its definition; agreement with SciPy in all modes.
- **STFT:** rows bit-identical to real FFTs of windowed frames; least-squares
  inverse within the derived bound for Hann and random positive windows at
  several hops; unrecoverable samples are 0; COLA/NOLA decisions.
- **Filters:** FIR impulse response = taps; first-order recursion exact
  ($2^{-n}$); block-invariance asserted **bit for bit** for FIR, SOS and b/a
  filters with random block partitions (including empty blocks) and in-place
  processing; validation of coefficients.
- **Design:** Butterworth gain $1/\sqrt2$ at the edges of LP/HP/BP/BS designs;
  Chebyshev I/II and elliptic ripple levels at band edges; elliptic stopband
  equiripple; SOS response = ZPK response; FIR linear phase (exact symmetry)
  and unit DC/Nyquist gain; every design stable; **roots and gains against
  50-digit mpmath designs from the closed forms** (14 cases, all four
  families).
- **Spectral:** Parseval for the periodogram; a bin-centred sinusoid reads
  $A^2/2$ (neighbours $A^2/8$); `welch` equals the real part of
  `csd(x, x)` bit for bit; Welch equals the mean of segment periodograms;
  coherence of a scaled copy is 1; agreement with SciPy (§4).

### 2.2 Debug and sanitizer builds

These were run at the end of the phase on the code base that already contains
the first the streaming and arbitrary-length FFT work additions. The counts include those tests. Debug: 157/157,
including the CRT heap-accounting test, extended to mixed-radix and
Bluestein plans. AddressSanitizer: 156/156 with no reports.

### 2.3 Do the tests catch errors?

Six deliberate defects, each applied alone, rebuilt, and run against both
suites (the script is not kept in the repository; the defect list is reproduced here):

| Injected defect | C++ tests failing | pytest failing |
|---|---:|---:|
| Real FFT: wrong sign of a twiddle term in the separation | 18 | 31 |
| SOS: sign of the $a_1$ feedback term | 2 | 17 |
| FIR: delay line read off by one | 2 | 1 |
| Welch: Nyquist bin doubled | 2 | 6 |
| ISTFT: denominator $\sum w$ instead of $\sum w^2$ | 2 | 3 |
| FFT convolution: buffer not cleared between inputs | 2 | 9 |
| Elliptic: $k'$ recomputed in the Landen loop | 0 | 3 (exact-reference test) |
| Elliptic: $k'$ recomputed after the degree equation | 0 | 2 (narrow-transition cases) |

Every defect is detected. The two elliptic defects are caught only by the
exact-reference tests, not by the property tests (§3).

## 3. A defect found by the exact reference: elliptic design

The first elliptic implementation passed every property test (band-edge gains
to 1e-9) and differed from SciPy's design by 3e-11, which looked like
rounding. Measuring both against a 50-digit design showed otherwise. SciPy is
at machine precision, while the mdDSP errors grew with filter sharpness:

| Specification (N, rp, rs) | mdDSP before: pole / zero / gain error | SciPy | mdDSP after |
|---|---|---|---|
| 4, 0.5 dB, 40 dB | 3.3e-13 / 1.7e-12 / 3.6e-12 | 3e-16 / 1e-16 / 5e-16 | 3e-16 / 2e-15 / 4e-15 |
| 7, 0.1 dB, 80 dB | 1.3e-8 / 4.5e-8 / 1.1e-7 | 4e-16 / 2e-16 / 3e-16 | 7e-16 / 1e-15 / 4e-15 |
| 12, 0.01 dB, 120 dB | **2.4e-4 / 1.5e-3 / 1.1e-2** | 2e-16 / 5e-16 / 6e-16 | 9e-16 / 3e-15 / 1.5e-14 |

Cause: the Landen recursion recomputed the complementary modulus
$k' = \sqrt{1-k^2}$ from a rounded $k$, which cancels catastrophically when
$k \to 1$ (or $k_1 \to 0$). Fix: carry $k'$ through the recursion with the
cancellation-free $k'_{n+1} = 2\sqrt{k'_n}/(1+k'_n)$ and take it directly from
the degree equation (`digital-filters.md` §4.1). The accuracy test now includes
transition bands with $k' = 9\cdot10^{-5}$ and $6\cdot10^{-6}$. Reintroducing
either half of the defect makes it fail (§2.3). mdDSP's roots remain
3–30 times further from the exact design than SciPy's (worst: gain 1.5e-14),
which is acceptable but noted.

## 4. Accuracy summary (double precision unless noted)

| Operation | Reference | Measured relative difference |
|---|---|---|
| `rfft`, `irfft` (N = 4096) | NumPy | 3.3e-16, 3.6e-16 |
| Hann / Kaiser windows | SciPy | 2e-16 / 4e-16 (max abs < 1e-14 in tests) |
| `convolve` (same), `correlate` | SciPy | 3.0e-16, 2.9e-16 |
| Butterworth BP 6 / Chebyshev I HP 5 / Chebyshev II LP 7: response | SciPy | 2.1e-15 / 2.9e-16 / 8.8e-16 (`sosfilt` outputs alike) |
| Elliptic BS 6 and LP 12 (120 dB): response; `sosfilt` output | SciPy | 3.4e-15 and 6.4e-15; 3.9e-15 and 7.5e-15 (before the fix: 3.4e-11) |
| IIR roots and gain | 50-digit mpmath design | ≤ 1.5e-14 (14 cases) |
| `firwin` | SciPy | 4e-16 |
| Welch PSD / CSD / coherence (2^16 samples) | SciPy | 6–8e-16 / 6–8e-16 / 0.8–1.6e-15 |
| STFT → ISTFT reconstruction (interior) | input | 1.9e-16 |

Coefficient sensitivity, measured (supports ADR-0008): rounding the $b/a$
coefficients of an order-8 elliptic low-pass (cutoff 0.05) to float32 makes it
unstable (largest pole at radius 1.143). The same design rounded as sections
moves its poles by 2.3e-7. At order 12 even the double-precision $b/a$ form
displaces the recovered poles by 3e-2.

## 5. Performance

All C++ figures: single thread, Release, `/O2 /Ob2`, no architecture flags
(SSE2 baseline), median (or minimum where stated) per-call time over batches
of at least 2 ms.

### 5.1 Twiddle generation (the initial FFT implementation follow-up)

`mddsp_phase2_benchmark twiddles`, N/2 double-precision roots, data
`data/phase2_cpp_misc.txt` (first run) and the re-run after removing the
divisions:

| N | per-element `unit_root` | octant table, first version | octant table, no divisions |
|---:|---:|---:|---:|
| 2^10 | 2.6 µs | 1.9 µs (1.36×) | 1.1 µs (2.42×) |
| 2^12 | 10.4 µs | 7.5 µs (1.36×) | 4.2 µs (2.46×) |
| 2^16 | 166 µs | 159 µs (1.06×) | 100 µs (1.66×) |
| 2^20 | 2.71 ms | 2.27 ms (1.22×) | 1.39 ms (1.94×) |
| 2^22 | 10.9 ms | 9.3 ms (1.17×) | 5.76 ms (1.88×) |

The FFT foundations report predicted about 8× from evaluating only N/8 + 1 sine/cosine
pairs. The measurement contradicts that: the transcendental calls were less
than half of the per-root cost. Removing them alone gave 1.1–1.4×. The two
64-bit integer divisions per root (`k mod n`, `8k / n`) were the next largest
cost; replacing them by an incremental octant/remainder update gave
1.7–2.5× overall. The tables are bit-identical to the reference (tested).

### 5.2 Real versus complex FFT

Same real input, `RealFftPlan::forward` versus `FftPlan::execute` of the
complexified input (data `data/phase2_cpp_misc.txt`):

| N | 2^4 | 2^6 | 2^8 | 2^10 | 2^12 | 2^14 | 2^16 | 2^18 | 2^20 |
|---|---|---|---|---|---|---|---|---|---|
| time ratio, float32 | 0.64 | 0.60 | 0.54 | 0.56 | 0.53 | 0.45 | 0.47 | 0.46 | 0.46 |
| time ratio, float64 | 0.63 | 0.56 | 0.54 | 0.53 | 0.47 | 0.46 | 0.52 | 0.57 | 0.46 |

The theoretical ratio is about 0.5 (half-length transform plus one linear
pass); small sizes pay proportionally more for the separation pass and call
overhead.

### 5.3 Convolution: direct versus FFT, and the automatic choice

58 length pairs, $16 \le N_a \le 65536$, $4 \le N_b \le N_a$ (full table in
`data/phase2_cpp_convolution.txt`). Excerpt (double precision):

| $N_a$ | $N_b$ | direct | FFT | automatic |
|---:|---:|---:|---:|---|
| 1024 | 64 | 22.7 µs | 32.8 µs | direct |
| 1024 | 128 | 50.1 µs | 32.1 µs | FFT |
| 4096 | 4096 | 9.92 ms | 0.142 ms | FFT |
| 16384 | 64 | 0.375 ms | 0.781 ms | direct |
| 16384 | 128 | 0.798 ms | 0.769 ms | FFT |
| 65536 | 16384 | 706 ms | 4.99 ms | FFT |

The automatic choice selected the faster method in all 58 cases (worst
regret 1.00×). Several cases lie at the crossover, where either choice costs
the same within a few percent. The FFT timings at $N_a = 65536$ vary between
4.2 and 7.7 ms for the same transform length; that run was affected by
external load (§6), so the absolute numbers there are approximate.

### 5.4 Filter throughput (C++, 65536-sample blocks)

| filter | float32 | float64 |
|---|---:|---:|
| FIR, 8 taps | 3.7 ns/sample | 6.2 ns/sample |
| FIR, 32 taps | 16.4 | 14.9 |
| FIR, 128 taps | 69.3 | 62.3 |
| FIR, 512 taps | 330 | 330 |
| SOS, 1 section | 4.7 | 4.4 |
| SOS, 2 sections | 4.3 | 4.4 |
| SOS, 4 sections | 6.7 | 6.0 |
| SOS, 8 sections | 10.2 | 12.1 |

Direct-form FIR costs about 0.5–0.65 ns per tap and sample: the inner loop is
a serial floating-point reduction, which the compiler does not vectorise or
reassociate without fast-math. That is the expected scalar cost. Above
roughly 64 taps an FFT-based method (overlap-save, the streaming and arbitrary-length FFT work) will be faster,
as the convolution grid already shows. Sections cost about 1.3–1.7 ns each per
sample once the cascade is longer than the latency of one section's
dependency chain.

### 5.5 FFT size dependence revisited (correction to the FFT foundations report)

The FFT foundations report recorded an unexplained jump in time per point at
N = 2^13 (10.8 ns, against 6.3 at 2^12 and 9.7 at 2^14). An interleaved
measurement (`mddsp_phase2_benchmark fft-step`: 41 rounds, each timing every
size once, so all sizes share the same machine conditions;
`data/phase2_cpp_fft_step.txt`) does not reproduce it:

| N | 2^11 | 2^12 | 2^13 | 2^14 | 2^15 |
|---|---:|---:|---:|---:|---:|
| float32, min ns/point | 5.98 | 6.61 | 7.75 | 9.74 | 11.90 |
| float64, min ns/point | 6.02 | 7.14 | 9.02 | 11.20 | 12.24 |

Time per point rises smoothly as the working set leaves L1 (32 KiB). The
the initial FFT implementation value is therefore withdrawn as an established effect. The cause of
that single outlier is not known: either conditions during that run, or a
dependence on buffer placement (both runs allocate their buffers
differently). A non-interleaved full re-run of the initial FFT implementation benchmark during
this review was contaminated by external load and is not used.

### 5.6 Comparison with NumPy and SciPy (Python level)

Script `benchmarks/python/compare_phase2.py`, data
`data/phase2_python_compare.txt`. Each pair is timed in alternation in 11
rounds. Ratio = mdDSP time / reference time (below 1: mdDSP faster),
from minima. The machine was loaded intermittently during the run (logged
load 0–79 %); the interleaving keeps the ratios meaningful.

| Operation | Reference | Ratio |
|---|---|---:|
| rfft, N = 1024, plan reused | `scipy.fft.rfft` | 0.96 |
| rfft, N = 65536, plan reused | `scipy.fft.rfft` | 1.12 |
| rfft, N = 2^20, plan reused | `scipy.fft.rfft` | 1.38 |
| fft, batch 256 × 512 complex128 | `scipy.fft.fft` | 1.69 |
| convolve 1000 × 32 | `scipy.signal.convolve` | 0.66 |
| convolve 10000 × 1000 | `scipy.signal.convolve` | 1.79 |
| convolve 262144 × 4096 | `scipy.signal.convolve` | 2.89 |
| sosfilt, elliptic order 8, 10^5 samples | `scipy.signal.sosfilt` | 0.95 |
| lfilter, Butterworth order 4, 10^5 samples | `scipy.signal.lfilter` | 0.84 |
| FIR 64 taps, 10^5 samples (direct form) | `scipy.signal.lfilter` | 2.44 |
| ellip design, order 10 band-pass | `scipy.signal.ellip` | 0.02 |
| Welch, 2^20 samples, nperseg 1024 | `scipy.signal.welch` | 0.19 |
| coherence, same | `scipy.signal.coherence` | 0.19 |
| STFT, 2^20 samples, 512/128, same frames | `scipy.signal.ShortTimeFFT` | 0.28 |

Interpretation:

- Where the work is dominated by FFTs of large size, SciPy's pocketfft
  (radix 4/5 kernels, more mature optimisation) is 1.1–2.9× faster than the
  scalar radix-2 kernel. That is the CPU and CUDA acceleration work target.
- Where per-call and per-segment overhead dominates, mdDSP is faster:
  Welch, coherence and STFT run one C++ loop over all segments, while SciPy
  goes through NumPy array operations per stage. Filter design does a few
  dozen complex operations in C++ against SciPy's Python-level design code.
- Direct-form FIR filtering is 2.4× slower than SciPy's `lfilter` (which is
  also direct form, but vectorised by the compiler or hand-written C). Long
  FIR filters need the overlap-save path planned for the streaming and arbitrary-length FFT work.

The initial FFT implementation's pending NumPy/SciPy FFT comparison was also run in this review
(interleaved, `data/phase1_python_fft.txt`). Preplanned mdDSP transforms are
0.57–0.85 of SciPy's time for N ≤ 256 (thinner call path) and 1.2–3.5× slower
for N ≥ 1024 (scalar radix-2 against pocketfft).

## 6. Measurement conditions

Windows 11 (build 26300), MSVC 19.44.35229, Python 3.12.10, NumPy 2.5.5,
SciPy 1.18.1, AMD Ryzen 9 7900 (12 cores/24 threads, 32 KiB L1D and 1 MiB L2
per core, 32 MiB L3 per CCD), 46.9 GB RAM. No CPU pinning, frequency locking
or turbo control.

During this review, a workload unrelated to this project (two Python processes
of another project) ran intermittently on the machine. Sampled system load
varied between 0 and 75 %. This was handled as follows:

- The C++ twiddle, real-FFT and filter measurements ran during a quiet
  interval (load below 5 % before and after).
- Size-dependence and Python comparisons were rewritten to **interleave**
  candidates within each round. Slow phases of the machine (other processes,
  lower boost clock with more active cores) then affect all candidates alike,
  and the reported **ratios** remain meaningful even when absolute times are
  inflated. Load samples before and after each run are recorded in the data
  files.
- Two runs were discarded: the first Python FFT comparison (started before
  the load began), and a sequential full re-run of the C++ FFT benchmark whose
  medians were inflated by up to 2.5×.

## 7. Technical evaluation

**Established in this review**

- Every the DSP fundamentals work algorithm is checked against exact identities or exact
  references with derived tolerances, and against SciPy/NumPy for
  conventions. Agreement with SciPy is at the 1e-16–1e-14 level throughout.
- The exact-reference strategy paid off: it found a real accuracy defect
  (elliptic design, up to 1e-2 gain error for sharp filters) that property
  tests and the comparison with SciPy had not exposed as a defect.
- The streaming contract (bit-identical output for any block partition,
  allocation-free `process`) holds for all filter structures. It is the basis
  for the streaming and arbitrary-length FFT work streaming engine.
- Design decisions are backed by measurements: sections versus $b/a$
  (§4), real versus complex FFT (§5.2), and the automatic convolution method
  (§5.3).

**Weak or missing**

- Everything FFT-based still requires power-of-two lengths (segment, frame,
  and the padded convolution length). Arbitrary-length FFTs are the most
  important missing piece; they are scheduled first in the streaming and arbitrary-length FFT work.
- Scalar code only: FIR filtering costs about 0.6 ns per tap and sample, and
  long filters have no FFT path yet (overlap-save, the streaming and arbitrary-length FFT work).
- The elliptic design's roots are 3–30× further from the exact design than
  SciPy's, still at most 1.5e-14.
- ISTFT and FFT convolution allocate per call. They are offline operations by
  design for now; streaming versions are the streaming and arbitrary-length FFT work work.
- Several conveniences from SciPy are absent: order estimation (`buttord`, …),
  zero-phase filtering, `lfilter_zi`, linear detrending, median averaging,
  more window types.
- Portability is still unverified beyond Windows/MSVC: CI has not run, and no
  GCC/Clang build was possible locally.
- Prediction failures recorded: the twiddle speed-up was 1.7–2.5×, not the
  predicted 8× (§5.1), and the initial FFT implementation "N = 2^13 step" did not reproduce
  (§5.5).
- A regression found and fixed during measurement: generalising the Python
  transforms to N-D arrays raised the call overhead of `mddsp.fft` (N = 32)
  from about 3.3 to 8.7 µs. Profiling showed per-call `np.finfo`
  calls and a redundant `moveaxis`. With dtype decisions memoised and a no-copy
  fast path, it is now 2.6 µs (NumPy: 3.1 µs). A trap found on the way: the
  development build serves a *copy* of the Python sources, so edits take effect
  only after `cmake --build` (now documented in CONTRIBUTING.md).

**Next steps (the streaming and arbitrary-length FFT work), in order**

1. Arbitrary-length FFT: mixed radix 2/3/5 plus Bluestein, validated against
   the same exact references; this removes the power-of-two restriction from
   every module.
2. Streaming infrastructure: ring buffers, overlap-save FIR with persistent
   plans, streaming STFT synthesis, latency and jitter measurement.
3. Audio features on top of STFT and windows: mel filter bank, mel
   spectrogram, MFCC/LFCC, then resampling and adaptive filters.
4. CI on GitHub for GCC/Clang/macOS. This needs the repository published,
   which is the maintainer's decision.
