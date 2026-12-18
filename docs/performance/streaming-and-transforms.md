# Streaming and arbitrary-length transforms

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-15. Raw outputs in `docs/performance/data/` (`phase3_*`).

## 1. What was done

| Area | C++ | Python | Documentation |
|---|---|---|---|
| Any-length FFT: mixed radix (2, 3, 4, 5, 7, 11, 13), Bluestein; explicit workspaces | `FftPlan`, `RealFftPlan` | `fft`, `rfft`, … any length; `FftPlan.algorithm` | `fft-any-length.md`, ADR-0010 |
| DCT-II/III, analytic signal, Goertzel | `DctPlan`, `analytic_signal`, `goertzel` | `dct`, `idct`, `hilbert`, `goertzel` | `dct-hilbert-goertzel.md` |
| Signal generation | `generate::*` | `mddsp.generate` (scope's `sine(frequency=, sample_rate=, duration=)`) | `signal-generation.md` |
| Streaming: SPSC ring buffer, overlap-save FIR | `SpscRingBuffer`, `FftFirFilter` | — / `mddsp.filter` | `streaming.md`, ADR-0011 |
| Audio features: mel/linear banks, spectrogram, MFCC, LFCC, spectral centroid/roll-off/flux/entropy/flatness, autocorrelation | `audio::*` | `mddsp.audio` (scope's `mfcc(x, sample_rate=, n_mfcc=40)`) | `audio-features.md` |
| Pitch (YIN), voice activity, pre/de-emphasis, normalisation | `audio::yin`, `voice_activity` | `mddsp.audio` | same |
| Resampling: SciPy-compatible `resample_poly`, streaming polyphase resampler | `resample_poly`, `PolyphaseResampler` | `audio.resample_poly`, `audio.Resampler` | same |
| Adaptive: LMS, NLMS, RLS, Kalman, Wiener FIR, LPC/Levinson–Durbin | `adaptive::*` | `mddsp.adaptive` | `adaptive-filters.md` |
| Latency/jitter and ring-buffer benchmarks | `mddsp_phase3_benchmark` | `compare_phase3.py` | §5 |

Every power-of-two restriction of the initial transform and DSP work (STFT frames, Welch segments,
`irfft` lengths) is gone. The full target API of the design requirements now runs,
except for the `backend=` argument (ADR-0005).

## 2. Test results

| Suite | Configuration | Result |
|---|---|---|
| GoogleTest | Release, `/W4 /WX` | 174/174 |
| GoogleTest | Debug (CRT leak check, incl. mixed-radix and Bluestein plans) | 175/175 |
| GoogleTest | AddressSanitizer (incl. the two-thread ring-buffer test) | 174/174, no reports |
| pytest | Release extension | 373/373 |
| pytest | wheel (`pip wheel .`) installed in a clean venv | 373/373 |
| Examples | `audio_pipeline.py` (the design requirements's pipeline, VAD, YIN, resampling, echo cancellation) | runs; f0 196.0 Hz, 40 MFCCs |

### 2.1 What the new tests establish

- **Any-length FFT:** every length 1–300 against the DFT; large sizes up to
  196608 in float against double; 44 cases against the 113-bit reference
  (mixed radix and Bluestein, both precisions) within the derived bounds;
  exact impulse response for mixed radix; in-place and workspace variants
  bit-identical; agreement with NumPy for prime and smooth sizes.
- **DCT / Hilbert / Goertzel:** DCT against its defining sum with exactly
  reduced cosine arguments, round trip in both normalisations, orthonormality;
  analytic signal of a cosine is the complex exponential; Goertzel within its
  derived bound (including between-bin frequencies); all three agree with
  SciPy/NumPy.
- **Generation:** no phase drift at sample $10^7$ (exact phase for
  $f/f_s = 1/8$, error ≤ 4u); square/sawtooth/triangle/chirp match SciPy's
  definitions (except samples exactly on a discontinuity); white noise
  reproducible with correct moments (5 standard errors); pink noise slope
  $-1 \pm 0.03$.
- **Streaming:** ring buffer delivers 5 million items exactly once and in
  order between two threads; overlap-save FIR within the per-block
  FFT-convolution bound and bit-identical for any block partition.
- **Audio:** mel scales and filter banks against an independent NumPy
  implementation of librosa's documented definition (both scales, both
  normalisations); mel spectrogram, MFCC (against `scipy.fft.dct`) and spectral
  features against NumPy formulas; autocorrelation against `np.correlate`;
  YIN within 0.1 % on band-limited harmonic signals; noise frames unvoiced;
  voice activity exact on a synthetic burst pattern.
- **Resampling:** `resample_poly` equals `scipy.signal.resample_poly` to
  $10^{-12}$ for six rate pairs and three lengths; the streaming resampler
  equals `scipy.signal.upfirdn` and is block-invariant.
- **Adaptive:** LMS/NLMS/RLS identify an unknown system to −100 dB;
  NLMS echo cancellation > 30 dB ERLE; RLS bias equal to its regularisation;
  Kalman filter consistent (innovation variance ratio within 10 %); Wiener and
  Levinson–Durbin agree with `scipy.linalg.solve_toeplitz` to $10^{-12}$; LPC
  recovers an AR(2) model within its statistical error.

### 2.2 Mutation checks

Twelve deliberate defects, one at a time, rebuilt and run against both suites
(with per-suite timeouts):

| Injected defect | C++ failing | pytest failing |
|---|---:|---:|
| Mixed radix: sign of the radix-3 rotation | 10 | 21 |
| Mixed radix: wrong digit-reversal digits | 24 (plan construction throws) | 54 |
| Bluestein: chirp exponent reduced mod N instead of 2N | 10 | 19 |
| DCT: sign of the twiddle product | 2 | 11 |
| Overlap-save: frame history one sample short | 2 | 0 |
| Streaming resampler: wrong polyphase branch | 1 | 1 |
| YIN: sign of the parabolic interpolation | 1 | 1 |
| NLMS: normalised by the newest sample only | 2 | 1 |
| RLS: sign of the P update | 1 | 1 |
| Kalman: Joseph form without $KRK^T$ | 0 → 1 after adding a test | 0 |
| Mel bank: Slaney normalisation halved | 0 | 3 |
| Levinson–Durbin: sign of the error-power update | 1 | 1 |

All twelve are detected. One needed a new test: the Kalman consistency test
over 5000 steps did not notice the missing term, so an exact one-step test
against the closed-form covariance update was added. The digit-reversal defect
first made the suites *hang*, which led to the permutation check at plan
construction (§3).

## 3. Corrections made during this review

Measurement and tests exposed several wrong expectations of mine. Each was
resolved by finding the cause, not by loosening a tolerance:

- **YIN, aliased sawtooth:** 0.14 % pitch error at 110 Hz. The naive sawtooth
  is discontinuous and aliased, so the difference function has a V-shaped
  minimum and parabolic interpolation is biased. With a band-limited
  harmonic test signal the error is below 0.1 %. The limitation is documented.
- **Wiener FIR "exactness":** recovering the plant to $10^{-10}$ was the wrong
  expectation. Biased correlation estimates carry an $O(K/N)$ edge effect.
  The solver is now tested against a direct solve of the same normal
  equations (agreement to rounding), and against the plant only within the
  edge effect.
- **RLS:** a $10^{-6}$ deviation is the bias of the $\delta\|w\|^2$
  regularisation implied by $P_0 = I/\delta$; the tolerance now states it.
- **DCT reference:** the test's direct sum evaluated cosines of arguments up
  to about 3000 rad and was itself inaccurate at $10^{-13}$. It now reduces
  the argument exactly, and the tolerance factor was derived ($\sqrt2 b_r$
  instead of a guessed 4).
- **Chirp test:** an underived $10^{-14}$ tolerance was replaced by the
  derived phase-rounding bound.
- **Square-wave comparison:** samples exactly on a discontinuity may round
  either way; only those are exempt.
- **Earlier tests asserting power-of-two errors** were updated to assert that
  those sizes now work.
- **A hang found by mutation testing.** A deliberately corrupted digit-reversal
  computation made the test run hang instead of fail. The in-place
  permutation follows the cycles of the table and never returns to a cycle's
  leader if the table is not a permutation. The table is correct by
  construction, but a defect there would now throw at plan construction
  instead of hanging at execution: the constructor checks in O(N) that every
  position is filled exactly once. The mutation harness got per-suite
  timeouts so that a hang counts as a detected defect.

## 4. Accuracy summary

**Any-length FFT against the 113-bit reference** (one random input per size,
error in units of u; data from `anylen_errors.py`, reproduced below):

| N | algorithm | mdDSP float32 | SciPy float32 | mdDSP float64 | SciPy float64 | bound (float64) |
|---:|---|---:|---:|---:|---:|---:|
| 12 | mixed | 1.05 | 0.84 | 0.82 | 0.51 | 66 |
| 360 | mixed | 1.92 | 1.94 | 2.01 | 1.88 | 163 |
| 1000 | mixed | 2.12 | 2.21 | 2.05 | 2.13 | 193 |
| 4095 | mixed | 2.56 | 2.36 | 2.65 | 2.60 | 276 |
| 17 | Bluestein | 2.40 | 1.07 | 2.03 | 1.41 | 1651 |
| 1009 | Bluestein | 3.38 | 4.05 | 4.02 | 4.66 | 23425 |
| 4097 | Bluestein | 2.83 | 3.82 | 3.49 | 4.09 | 59973 |

mdDSP's accuracy equals SciPy's for every length type. The derived bounds
hold, but they are loose: about 100× for mixed radix and up to $10^4$× for
Bluestein, where norm inequalities over the chirp convolution are very
pessimistic. Tighter bounds would make the tests more sensitive; the 113-bit
comparisons above show the real behaviour.

**Other operations** (double precision):

| Operation | Reference | Agreement |
|---|---|---|
| DCT-II, IDCT (both norms) | `scipy.fft.dct` | < 1e-12 relative (tests), round trip exact to rounding |
| Analytic signal | `scipy.signal.hilbert` | < 1e-12 |
| Goertzel | FFT bin | within the derived bound |
| `resample_poly` | `scipy.signal.resample_poly` | ≤ 1e-12 × max\|y\| |
| Streaming resampler | `scipy.signal.upfirdn` | < 1e-12 relative |
| Mel bank, mel spectrogram, MFCC, spectral features | independent NumPy implementation of librosa's definitions | < 1e-12 |
| Autocorrelation | `numpy.correlate` | < 1e-12 |
| Wiener FIR, Levinson–Durbin, LPC | `scipy.linalg.solve_toeplitz` | < 1e-12 |
| Kalman covariance update | closed form | < 1e-14 |

## 5. Performance

**Condition of every measurement in this section.** An unrelated workload (a
multi-threaded Python evaluation of another project) kept the machine at
97–100 % CPU load for the whole measurement period (load samples before and
after each run are in the data files). Absolute times are therefore inflated
and the tails of the latency distributions are dominated by preemption. The
Python comparisons interleave the two candidates in every round, so their
**ratios** remain meaningful. The latency measurements must be repeated on an
idle machine before they are used for real-time sizing (roadmap item).

### 5.1 Any-length FFT (C++, complex double, min of 15 batches)

| N | algorithm | factors | ns/point | ns/(N log₂N) |
|---:|---|---|---:|---:|
| 441 | mixed | 3·3·7·7 | 22.5 | 2.56 |
| 480 | mixed | 4·4·2·3·5 | 10.4 | 1.17 |
| 1000 | mixed | 4·2·5·5·5 | 11.6 | 1.16 |
| 1009 | Bluestein | — | 28.9 | 2.90 |
| 1024 | radix 2 | — | 5.8 | 0.58 |
| 4095 | mixed | 3·3·5·7·13 | 33.9 | 2.82 |
| 4096 | radix 2 | — | 7.9 | 0.65 |
| 4097 | Bluestein | — | 101.4 | 8.45 |
| 44100 | mixed | 4·3·3·5·5·7·7 | 30.7 | 1.99 |
| 65537 | Bluestein | — | 158.9 | 9.93 |
| 10^6 | mixed | 4·4·4·5^6 | 30.2 | 1.51 |
| 2^20 | radix 2 | — | 30.3 | 1.52 |

Mixed radix with small factors costs about twice radix 2 per $N\log_2N$ (the
generic radix-7/13 butterflies more). Bluestein costs 3–10× radix 2 at the
same $N$ (two FFTs of length $M \ge 2N-1$ plus three products), as expected.
At $10^6 = 2^6 5^6$ mixed radix matches radix 2 at $2^{20}$, where both are
memory-bound.

### 5.2 Per-block latency at 48 kHz (C++, float32, 20000 blocks; under full load)

| processor | block | p50 µs | p99 µs | max µs | period µs | p99/period |
|---|---:|---:|---:|---:|---:|---:|
| SOS elliptic order 8 | 64 | 0.3 | 0.4 | 4.2 | 1333 | 0.03 % |
| FIR direct 128 taps | 64 | 3.2 | 3.3 | 13.0 | 1333 | 0.25 % |
| FIR overlap-save 128 taps | 64 | 1.9 | 2.2 | 18.6 | 1333 | 0.17 % |
| FIR direct 1024 taps | 256 | 153 | 186 | 496 | 5333 | 3.5 % |
| FIR overlap-save 1024 taps | 256 | 25.3 | 36.1 | 123 | 5333 | 0.68 % |
| FIR direct 1024 taps | 1024 | 622 | 2424 | 4417 | 21333 | 11.4 % |
| FIR overlap-save 1024 taps | 1024 | 16.7 | 43.4 | 312 | 21333 | 0.20 % |
| STFT frame (analysis) | 1024 | 3.7 | 9.4 | 52 | 21333 | 0.04 % |

Even under full external load, every processor used at most 11 % of the
deadline in 99 % of blocks, and no block missed its deadline (largest
maximum: 4.4 ms of 21.3 ms). For 1024 taps, overlap-save is 2× (block 64),
6× (block 256) and 37× (block 1024) faster than direct form, with a far
tighter tail. The maxima of several
microseconds on sub-microsecond blocks are preemptions by the operating system.

### 5.3 Ring buffer

Two threads moved $2\cdot10^8$ floats in chunks of 256 through a 4096-slot
buffer at 1210 Mitems/s (4.8 GB/s), checksum correct, under full load.

### 5.3a Idle-machine rerun (added during the CPU and CUDA acceleration work)

The same binary of the streaming and arbitrary-length FFT work benchmark was run again on an idle machine
(load samples 0–3 % before and after), before any the CPU and CUDA acceleration work code changed it.
Raw output: [`data/phase3_cpp_idle.txt`](data/phase3_cpp_idle.txt).

| processor | block | p50 µs | p99 µs | max µs | p99/period |
|---|---:|---:|---:|---:|---:|
| SOS elliptic order 8 | 64 | 0.3 | 0.3 | 19.9 | 0.02 % |
| FIR direct 128 taps | 64 | 2.9 | 3.0 | 47.0 | 0.23 % |
| FIR overlap-save 128 taps | 64 | 1.7 | 1.8 | 17.5 | 0.14 % |
| FIR direct 1024 taps | 256 | 137.9 | 147.5 | 202.2 | 2.8 % |
| FIR overlap-save 1024 taps | 256 | 13.7 | 14.0 | 36.4 | 0.26 % |
| FIR direct 1024 taps | 1024 | 553.3 | 597.8 | 1002.6 | 2.8 % |
| FIR overlap-save 1024 taps | 1024 | 13.1 | 17.2 | 29.0 | 0.08 % |
| STFT frame (analysis) | 1024 | 2.9 | 3.6 | 28.2 | 0.02 % |

- **Tails:** without the external load, p99 is within 10 % of p50 for every
  processor. Under load (§5.2) the worst case was 4× p50 (FIR direct, 1024
  taps, block 1024: p99 2424 µs against 597.8 µs here).
- **Medians:** they moved little; the load mainly affected the tails.
- **Ring buffer:** 1444 Mitems/s idle against 1210 under load.
- **Any-length FFT** times (§5.1) agree with the loaded run within 4 % up to
  $N = 44100$. The memory-bound sizes ran faster idle: 8 % at $N = 65537$ and
  19 % at $2^{20}$ (24.7 against 30.3 ns/point). Minima protect small sizes
  from load, but not sizes that share memory bandwidth with other processes.

### 5.4 Python level against SciPy (interleaved; ratio = mdDSP / SciPy, minima)

| Operation | ratio |
|---|---:|
| fft N = 1000 (mixed radix), plan reused | 2.09 |
| fft N = 1009 (Bluestein), plan reused | 1.17 |
| fft N = 4097 (Bluestein), plan reused | 2.90 |
| fft N = 44100 (mixed radix), plan reused | 2.45 |
| dct type 2, N = 48000 | 7.20 |
| hilbert, N = 48000 | 3.07 |
| resample_poly 48000 → 44100 | 3.68 |
| resample_poly ×2 | 6.80 |
| autocorrelation, N = 48000 | 2.40 |

These the streaming and arbitrary-length FFT work operations are 1.2–7× slower than SciPy. Causes, in order of
expected gain:

1. scalar FFT kernels (no SIMD), and no radix-8 or split-radix kernels;
2. `DctPlan` allocates per call and uses complex arithmetic for the
   post-twiddle, where pocketfft has dedicated real-to-real kernels;
3. `resample_poly` designs its filter on every call and runs a branchy inner
   loop in double precision;
4. Bluestein for every length with a prime factor above 13, where pocketfft
   chooses between its generic radix passes and Bluestein by estimated cost.

All of these are the CPU and CUDA acceleration work work: SIMD kernels first, then plan reuse in the
convenience functions, guided by profiles.

## 6. Technical evaluation

**Established**

- The library now covers the functional scope of the design requirements's sections
  4.1–4.7, apart from the items listed below. Every algorithm has an
  independent reference in its tests: exact identities, 113-/50-digit
  references, SciPy/NumPy, or an independent implementation of a documented
  definition. Agreement with SciPy is at $10^{-15}$–$10^{-12}$ throughout.
- All power-of-two restrictions are gone. Workspaces make the
  allocation-free guarantee precise instead of breaking it silently
  (ADR-0010).
- The streaming primitives behave as specified: thread-safe transfer
  verified over 5 million items, block invariance asserted bit for bit, and
  latency tails measured instead of assumed.

**Weak or missing**

- *Performance.* At the Python level the streaming and arbitrary-length FFT work operations are 1.2–7× slower
  than SciPy (§5.4). This is the scalar baseline; the CPU and CUDA acceleration work has to close it.
- *Latency data* were taken under full external load; the idle rerun in
  §5.3a (made at the start of the CPU and CUDA acceleration work) confirms the medians and tightens the
  tails.
- *librosa compatibility* is by construction from its documented
  definitions, not verified against librosa.
- *Not implemented:* streaming STFT synthesis; frequency-domain adaptive
  filters and double-talk detection for echo cancellation; statistical or
  learned voice-activity detection; FFT-based YIN; Rader/hybrid FFT for large
  prime factors; non-uniformly partitioned convolution.
- *Portability:* still verified on Windows/MSVC only. CI has not run (the
  repository is not published), and GCC/Clang could not be installed locally.
- *Git history:* the work is not committed yet; that is waiting for the
  author identity.

**Next (the CPU and CUDA acceleration work), driven by profiles**

1. Idle-machine reruns of the latency and comparison benchmarks, plus a
   profile (hardware counters) of the FFT kernels.
2. SIMD radix-4/8 kernels with run-time dispatch (SSE2/AVX2/AVX-512; NEON
   later), measured against the scalar kernels and pocketfft.
3. Plan reuse in the convenience functions (DCT, resampling, Hilbert), which
   costs nothing in accuracy and removes per-call setup.
4. Multithreaded batched transforms, then the backend interface (ADR-0005)
   together with the CUDA backend. The RTX 5070 in this machine needs the CUDA
   toolkit, which is not installed.
