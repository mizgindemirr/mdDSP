# Numerical accuracy and stability

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-16. Scope: the mathematical implementations of the initial implementation and differentiable DSP work,
starting from the architecture review audit
([phase9-architecture-audit.md](architecture-review.md)) after its
fixes (§12 there). No new algorithms or features.

## 1. Methodology

**Independent references only.** mdDSP called through another of its own
interfaces (NumPy API, PyTorch API, C++) is never used as a reference. The
references are:

- direct DFT sums in mpmath at 113 bits (`tests/numerical/mp_reference.py`);
- NumPy (pocketfft), SciPy (`scipy.fft`, `scipy.signal`), pyFFTW 0.15.1
  (FFTW 3), PyTorch 2.11 (`torch.fft`, `torch.stft`, `conv1d`, autograd),
  torchaudio 2.11;
- high-precision recursions in mpmath for filters;
- analytic results: impulse, step and frequency responses of designed
  filters, Parseval, shift and symmetry theorems, adjoint identities.

**Tolerances come from error bounds, not from observed errors.** Each test
states its bound: Higham's bound for radix-2 FFTs, γ_n summation bounds for
direct sums, conditioning arguments for filters, the Cauchy–Schwarz bound of
the weighted overlap-add for the ISTFT, float64 rounding for gradient
references. A failing test is investigated, never made to pass by widening
its tolerance.

**Metrics.** Absolute error, relative L2 error, maximum error,
reconstruction error, gradient error, and ULP distance where the claim is
bit identity.

**Organisation.** Five areas were probed independently: Fourier transforms;
filtering (FIR, IIR, SOS, adaptive); STFT/ISTFT, spectral estimation and
audio features; differentiable DSP; edge cases across the public API. Every
finding was reproduced by running it, and every reported defect was
reproduced a second time before it was fixed. Each fix has a regression test
that fails on the code before the fix.

**Environment.**

| Item | Value |
|---|---|
| CPU | AMD Ryzen 9 7900 (12 cores / 24 threads, AVX2, AVX-512 F/DQ) |
| GPU | NVIDIA RTX 5070 12 GB (compute capability 12.0), driver 610.88 |
| OS | Windows 11 |
| Compilers | MSVC 19.44.35229, nvcc 13.5.79, GCC 14.2.0 (MinGW-w64) |
| Python | 3.12.10, NumPy 2.5.5, SciPy 1.18.1, mpmath 1.3.0, pyFFTW 0.15.1, torch 2.11.0+cu128, torchaudio 2.11.0 |

## Contents

1. Methodology
2. Summary
3. Identified errors and corrected implementations
4. Error measurements
5. Supported numerical domains
6. Remaining limitations
7. Regression test results
8. Not verified

## 2. Summary

- **Fourier transforms are correct and bit-identical across back ends.**
  - Against a double-double reference (about 106 bits; checked against the
    mpmath reference to 3.2·10⁻³² for N = 1–1024), fft/ifft/rfft/irfft in
    all three normalisations stay below 1 × u·log₂L for 34 lengths, both
    precisions. L is N for radix-2 and mixed radix, and the inner length for
    Bluestein.
  - Scalar, AVX2, AVX-512, the thread pool and CUDA give bitwise-identical
    results in 252 configurations, as ADR-0012 claims.
  - The only Fourier defect is CUDA `irfft` at n = 1.
- **Numerical defects found and fixed.** Twenty-two were found in this
  phase (§3.1). The most serious:
  - float32 IIR filtering of narrow bands, which was grossly wrong;
  - an ISTFT backward that did not match its forward, introduced by the
    the architecture review fix M6;
  - quadratic quantities that broke outside a narrow amplitude range:
    RMS normalisation, coherence, spectral entropy and flatness, YIN, LPC
    and Wiener.

  The edge-case probe ran 3266 cases, each in its own interpreter, and found
  no crash or hang.
- **the architecture review items closed** (§3.2): the four open Medium items M18–M21, all
  Low items L1–L33 and the four further Low items.
- **Regression tests.** 93 new Python tests and 9 new gtest cases. 87 of the
  Python tests failed on the code before the fixes; the other 6 are guards
  (§7).
- **Not verified:** NEON, Linux and macOS, ThreadSanitizer, and Bluestein
  lengths above 10⁶ (§8).

## 3. Identified errors and corrected implementations

"Before" is the code at the start of the numerical accuracy review (after the architecture review fixes).
Every row has a regression test in `tests/python/test_phase92_regressions.py`
or `tests/unit/test_phase92.cpp` that fails on that code. The exceptions are
noted in the row.

### 3.1 Found in this review

| # | Area | Defect (measured) | Correction | Mathematical effect |
|---|---|---|---|---|
| N1 | IIR, float32 | `sosfilt`, `lfilter`, the Butterworth helpers and `SosFilter`/`IirFilter(dtype=float32)` rounded the double-precision design and the state to float32. A section's pole moves by about u₃₂/(2 sin θ), as much as 1 − r for narrow bands. Step response of `butter(4, 1e-4)`: 0.500 instead of 1; of `butter(2, 1e-5)`: 0.0078. All rounded designs still passed `is_stable` | float64 coefficients and state for float32 signals; only the output is rounded. The kernel widens 512-sample chunks in per-thread scratch, so no copy of the signal is made (`rows_*_widened_f32`) | The result is the float64 result rounded once. Step responses reach 1 to 10⁻⁹. C++ `SosFilter<float>` and `Graph<float>` still compute in float (§6) |
| N2 | ISTFT backward | The forward sets samples with D ≤ 10⁻¹⁰ max D to 0 (fix M6); the backward still divided by D wherever D > 0. Gradients of 6.6·10³ (Hann 1024), 1.9·10⁴ (Hann 2048) and 9·10¹⁵ (periodic Blackman 16) for outputs that are identically 0 | The backward uses the forward's mask | The VJP is the exact derivative of the implemented forward again (`gradcheck` passes where it failed) |
| N3 | CUDA irfft/rfft | `irfft(n=1)` on CUDA treated bin 0 as DC and as Nyquist: output shape (…, 2), and an rfft gradient of 2 (backward) or √2 (ortho) instead of 1. Same as L31 | Odd n has no Nyquist bin | Matches `torch.fft` for every norm |
| N4 | coherence | NaN/Inf input and 0/0 bins (no power in x or y) returned 0, which reads as "uncorrelated". `welch`, `csd` and SciPy give NaN | NaN where Pxx·Pyy is 0 or not finite | Undefined values are marked as such |
| N5 | STFT window | A NaN or Inf window value was skipped by `max_element`. `satisfies_nola` returned True, and `istft` zeroed 13 samples with no warning | `Stft` rejects non-finite windows; `satisfies_nola`/`satisfies_cola` return False for them | Controlled error |
| N6 | Goertzel, float32 | 2 cos ω rounded to exactly 2 in float for ω < 2⁻¹², so the recursion ran at ω = 0. N = 10⁵, f/fs = 10⁻⁵: relative error 6.07 | Recursion in double for both precisions; a non-finite frequency raises | Error 2.9·10⁻⁸ there |
| N7 | IIR design | The stability check accepted any pole with \|p\| < 1, including 1 − 1.1·10⁻¹⁶. `ellip(48, 0.5, 20, 0.95)` then peaked at \|H\| = 1.8·10⁵ against a design maximum of 1; `ellip(64, 1, 60, 0.3)` at +0.66 dB. The zpk output had no check | Poles must satisfy \|p\| < 1 − 2⁻⁴⁰, for both outputs | Near a pole at radius 1 − d, rounding the coefficients changes the gain by about u/d relative. The margin bounds that at 1.2·10⁻⁴ |
| N8 | roots | Horner's rule overflowed for coefficients spanning more than about √DBL_MAX (`[1, 1e155, 1]`, `[1e-160, 1, 1]`), and non-finite coefficients went in; both returned NaN roots silently | Non-finite coefficients raise `ValueError`; overflow raises `RuntimeError` | Controlled error (NumPy's companion-matrix method finds these roots; no new algorithm was added) |
| N9 | Fake kernel, istft | The fake kernel gave float64 where the real kernel gives float32, for float32/float16 input | Same rule as the real kernel | torch.compile shapes and dtypes match |
| N10 | Documentation | `stft.md` and `differentiable-dsp.md` described the old "D = 0 exactly" rule | Threshold, its effect and its cost documented | — |
| N11 | Documentation | FFT convolution spreads one NaN/Inf over all outputs (4159 of 4159), losing an Inf's sign; this was undocumented | Documented in `convolution.md` §3 | — |
| N12 | `mel_spectrogram` | `sample_rate=inf` returned NaN silently (the L27 pattern in `features.cpp`) | Finite rate required | Controlled error |
| N13 | `normalize_rms`, `rms_scale` (NumPy, torch) | The double sum of squares overflowed above about 1.7·10¹⁵³ and underflowed below 10⁻¹⁶²: inputs scaled by 10¹⁶⁰ came out as zeros, by 10⁻¹⁷⁰ unscaled; float32 RMS 10⁻⁴⁰ gave 64 of 64 outputs inf | The sum is recomputed as (x/m)² with m = max\|x\| when it leaves [10⁻²⁸⁰, 10³⁰⁰] (`rows_scaled_sum_squares`); where the factor is not representable in the dtype, the output is (x/m)·(target/(rms/m)), whose two factors are bounded. Ordinary inputs take the old path, bit for bit. A NaN/Inf sample makes the signal NaN (it was returned partly scaled) | Exact homogeneity: the same output for every scale from 10⁻¹⁷⁰ to 10³⁰⁰ (to 10⁻¹² relative) |
| N14 | `normalize_peak`, `peak_scale` | A subnormal peak (4.9·10⁻³²⁴, 2.3·10⁻³¹⁰; float32 2.3·10⁻⁴⁰) made peak/m overflow: 64 of 64 outputs inf. A negative `peak` flipped the sign | Same two-step path; `peak` must be positive and finite | max\|y\| = peak exactly |
| N15 | `coherence`, float64 | Pxx·Pyy underflowed or overflowed: correct only for inputs between about 10⁻⁷⁷ and 10⁷⁷ (0 at 10⁻¹⁰⁰, NaN at 10⁸⁰) | Formed as (\|Pxy\|/Pxx)·(\|Pxy\|/Pyy) | Scale-free; identical to 10⁻¹² for scales 10⁻¹⁰⁰ to 10¹⁰⁰ |
| N16 | Spectral features | A NaN gave finite results: centroid 0, rolloff Nyquist (a NaN comparison never ended the scan), flux finite (max(0, NaN) = 0), flatness 0.045 (max(10⁻¹⁰, NaN) = 10⁻¹⁰), entropy 0. Entropy was 0 for magnitudes scaled by 10⁻¹⁷⁰ or 10¹⁶⁰, flatness NaN at 10¹⁶⁰ | NaN propagates in all five. Entropy normalises by the frame maximum. Flatness works in the log domain (log p = 2 log\|s\|, arithmetic mean by log-sum-exp) | Scale-invariant up to librosa's amin = 10⁻¹⁰ power floor in flatness, which is kept by design and documented |
| N17 | Filter coefficients | 2-D `b`, `a` and taps were flattened (`lfilter(np.ones((2, 2)), [1], x)` acted as 4 taps; `Graph.fir` likewise). In `mddsp.torch`, (C, M) taps mean per-channel filters, so the flattening was a trap | 1-D required (`_layout.real_vector`) | Controlled error, as SciPy |
| N18 | YIN | d(τ) sums squares: frames scaled by 10¹⁵⁵ or 10⁻¹⁷⁰ came out unvoiced (0 of 7 against 7 of 7) | Frames whose peak lies outside [10⁻¹⁰⁰, 10¹⁰⁰] are scaled by a power of two (exact) first; d′ is scale-invariant | Same f0 track at every scale (to a few ulps, from the rounding of the scaled input) |
| N19 | `lpc`, `wiener_fir` | The correlations overflowed (vanished) near 10³⁰⁰ (10⁻³⁰⁰): "r[0] must be positive" or "not positive definite" for valid input | The same power-of-two scaling; w and the prediction error are scaled back exactly | Coefficients identical to 10⁻¹⁵ at 10⁻³⁰⁰ and 10³⁰⁰. The error power itself underflows or overflows there, as it must |
| N20 | Torch `irfft`, float16 | Raised "out must be ... float32", because the CPU kernel allocated float64 | Single precision for float16 input, as the NumPy API | — |
| N21 | Integer arguments | Non-integer sizes were truncated silently: `FftPlan(64.9)`, `hann(8.7)`, `stft(hop=7.9)`, `firwin(11.9)`, `resample_poly(x, 3.5, 2)`, `LmsFilter(4.5)`, `white_noise(num_samples=5.7)`, and 36 more call sites | `_common.integer`: Python and NumPy integers only; anything else raises `TypeError` | Controlled error |
| N22 | Parameter validation | Each of these was accepted silently: `rfftfreq(0)` → [nan] and `d=0` → inf; `white_noise`/`pink_noise` with std < 0; `pitch_yin(threshold=NaN or ≤ 0)`; `voice_activity(threshold_db=NaN)`; `RlsFilter(delta=inf)`. Others gave misleading messages: `stft(nperseg=0)` said "hop must be positive", and `istft` with 1 bin said "hop must be in [1, 0]". `Resampler(1, 1)` raised although `resample_poly(x, 1, 1)` works, and `hz_to_mel([])` raised a `np.vectorize` error | Validated with clear messages; ratio 1 is the identity filter; `otypes` set | — |

### 3.2 the architecture review items closed in this review

| ID | Correction | Test |
|---|---|---|
| M18 | `convolution.md` and `torch.md` state that the componentwise bound holds for `method="direct"` only, and give the measured counter-example; the normwise bound is tested for `auto` | `test_convolution_componentwise_bound_holds_for_direct_and_fft_bound_for_auto` (a verification test; it passes on the old code as well) |
| M19 | The test now checks the order cap and the stability margin separately; the margin cases, `ellip(64, 1, 40, 0.3)` among them, assert on the message | `test_order_cap`, `test_designs_too_close_to_the_unit_circle_are_rejected` (6 cases), `test_accepted_designs_stay_within_the_margin_and_their_specification` |
| M20 | `fir_filter` with per-channel taps detects a broadcast (stride-0) channel axis and filters the shared rows once per filter | `test_filter_bank_forward_does_not_copy_its_input_per_filter` (peak allocation, bitwise equal to separate calls) |
| M21 | `fir_filter(method="auto")` uses FFT convolution when the fixed cost model says so (`"direct"` and `"fft"` can be forced). README and `digital-filters.md` corrected | `test_fir_filter_auto_uses_the_fft_for_long_filters_within_its_bound` |
| L1 | `deserialize` rejects thread counts the executor cannot have, non-increasing axes, and zero or non-finite times | `test_cost_model_rejects_tables_it_cannot_use` |
| L2 | The serial path of `parallel_for` runs every item and rethrows the first exception, as the parallel path does | gtest `ThreadPoolRunsEveryItemOnEveryPath` |
| L3 | A moved-from `Graph` reports an empty graph from its noexcept accessors; other members throw `std::logic_error` | gtest `MovedFromGraphIsEmptyAndThrows` |
| L4 | `Graph.output` counts an output only after the C++ call succeeds | `test_graph_output_counter_is_unchanged_by_a_rejected_output` |
| L5 | `istft` of zero frames returns an empty array | `test_istft_of_zero_frames_is_empty` |
| L6 | Overlap checks for the workspaces of `RealFftPlan` and `DctPlan`, for `analytic_signal`, and for `Stft::synthesize` | gtest `OverlappingWorkspacesAndOutputsAreRejected` |
| L7 | The effective Bluestein size limit (about 2³⁰) is documented in `fft.hpp` | — (documentation) |
| L8 | `RealFftPlan`, `DctPlan` and `Stft` validate their arguments before building inner plans | gtest `PlanSizesAreValidatedBeforeInnerPlans` |
| L9 | Non-power-of-two plans report the iterative traversal | gtest `FftPlanReportsWhatItRuns`; `test_fft_plan_reports_the_traversal_it_uses` |
| L10 | Mixed-radix plans report `SimdLevel::scalar`. Python still cannot select a SIMD level (§6) | gtest `FftPlanReportsWhatItRuns` |
| L11 | CUDA `workspace_size` saturates instead of wrapping | gtest `CudaWorkspaceSizeDoesNotWrap` |
| L12 | The private `rows_*` bindings reject non-contiguous coefficient arrays | `test_private_bindings_reject_strided_coefficients_and_bad_enums` |
| L13 | Enum arguments of the private bindings are range-checked | same test |
| L14 | `choose()` skips CUDA tables when no device is available | — (needs a machine without a GPU; code path reviewed) |
| L15 | Big-endian float32 stays single precision; complex input to adaptive filters, LPC, Wiener, Kalman, graph and filter coefficients raises `TypeError` | `test_big_endian_float32_stays_single_precision`, `test_complex_input_to_real_only_functions_raises` |
| L16 | `power_to_db` uses \|ref\| as librosa does, and rejects a NaN `ref` | `test_power_to_db_uses_the_magnitude_of_ref_and_rejects_nan` |
| L17 | Torch `mfcc`/`lfcc`/`power_to_db` reject a negative `top_db` | `test_torch_top_db_must_not_be_negative` |
| L18 | `linear_filterbank` validates `norm` and warns about empty filters | `test_linear_filterbank_validates_norm_and_warns_about_empty_filters` |
| L19 | `spectral_centroid`/`rolloff` require n_fft ≥ 1, bins = n_fft/2 + 1, and a finite positive rate | `test_spectral_centroid_and_rolloff_validate_their_arguments` |
| L20 | YIN clamps the parabolic shift to ±0.5 and reports frames whose f0 falls outside [fmin, fmax] as unvoiced | `test_yin_does_not_report_f0_outside_the_search_range` |
| L21 | `lpc`, `wiener_fir` and `levinson_durbin` name non-finite input | `test_non_finite_input_is_named_as_such` |
| L22 | Kalman checks Q, R, P (finite, symmetric, non-negative diagonal) and a finite z, and has `reset()` | `test_kalman_validates_covariances_and_measurements_and_resets` |
| L23 | LMS step and NLMS regularisation must be finite; the same holds for RLS δ | `test_lms_and_nlms_need_finite_parameters` |
| L24 | `SpectrogramPlan` rejects a bank with filters = 0 | gtest `SpectrogramBankNeedsFilters` |
| L25 | `resample_filter` rejects ratios whose filter length overflows; the padding is computed in closed form | gtest `ResampleRejectsAbsurdRatiosAndPadsInClosedForm` |
| L26 | `next_smooth_size` enumerates 3ᵇ5ᶜ with doubling and overflow checks; it throws `std::length_error` past the last representable value | gtest `NextSmoothSizeTerminates` (exhaustive up to 2000, plus near 2⁶²) |
| L27 | Every sample-rate check requires a finite rate | `test_sample_rate_must_be_finite` |
| L28 | The SOS and b/a coefficients are re-checked after normalisation by a₀ | `test_tiny_leading_denominator_coefficient_is_rejected` |
| L29 | SOS arrays must have shape (n, 6) | `test_sos_must_have_shape_n_by_6` |
| L30 | `valid` with the longer kernel follows SciPy; an array window and an explicit `nperseg` must agree; filter orders must be integers; `noverlap` must lie in [0, nperseg) | `test_valid_mode_with_the_longer_kernel_follows_scipy`, `test_window_array_and_nperseg_must_agree`, `test_filter_order_must_be_an_integer`, `test_noverlap_must_be_in_range` |
| L31 | See N3 | `test_cuda_irfft_and_rfft_gradient_at_n_equal_one` |
| L32 | An even-length symmetric `LearnableFIR` initialised as an impulse has 0.5 at both centre taps (unit DC gain) | `test_learnable_fir_symmetric_even_impulse_has_unit_dc_gain` |
| L33 | The fake kernels of stft, istft, per-channel FIR and `fir_tap_grad` repeat the real kernels' checks; the `fir_tap_grad` backward pads `grad_x` when x is longer than g | `test_fir_tap_grad_backward_shape_when_x_is_longer` |
| Further 1 | Learnable layers save `sample_rate`, `f_min` and `f_max` in `state_dict` (extra state) and refuse to load a state saved with other values | `test_learnable_layer_state_records_the_sample_rate` |
| Further 2 | A torch tensor window and an explicit `nperseg` must agree (`stft`, `welch`, `csd`, `coherence`) | `test_torch_window_and_nperseg_must_agree` |
| Further 3 | `torch.func.grad`/`jacrev` raise inside PyTorch: documented in `torch.md` (the architecture review, step 6) | — |
| Further 4 | One `lru_cache` on `_real_plan`; `fft()` and `FftPlan` share cache keys | — (no behaviour change) |

Behaviour changes for callers:

- float32 IIR results change: they are now the float64 results rounded once.
  float32 FIR, FFT and spectral results are unchanged.
- `fir_filter` may choose the FFT method; pass `method="direct"` for the
  componentwise error bound.
- `nperseg` now defaults to `None`, meaning 256 for named windows and the
  window's length for arrays.
- Several invalid inputs now raise where they produced NaN or wrong values.
- Designs with poles within 2⁻⁴⁰ of the unit circle are rejected.
- `coherence` returns NaN for undefined bins instead of 0.

## 4. Error measurements

### 4.1 Fourier transforms

Random complex input, relative L2 error against the double-double
reference. "/u·lg" is the error divided by u·log₂L, with u = 2⁻⁵³ (float64)
or 2⁻²⁴ (float32). FFTW columns: pyFFTW (FFTW_ESTIMATE) in the same
precision.

| N | algorithm | f64 rel. L2 | /u·lg | FFTW f64 | f32 rel. L2 | /u·lg | FFTW f32 |
|---|---|---|---|---|---|---|---|
| 8 | radix-2 | 1.03e-16 | 0.31 | 6.6e-17 | 6.05e-8 | 0.34 | 5.9e-8 |
| 64 | radix-2 | 1.44e-16 | 0.22 | 1.5e-16 | 8.78e-8 | 0.25 | 9.0e-8 |
| 1024 | radix-2 | 2.14e-16 | 0.19 | 2.1e-16 | 1.19e-7 | 0.20 | 1.2e-7 |
| 32768 | radix-2 | 2.79e-16 | 0.17 | 2.8e-16 | 1.51e-7 | 0.17 | 1.6e-7 |
| 1048576 | radix-2 | 3.28e-16 | 0.15 | 3.3e-16 | 1.76e-7 | 0.15 | 1.9e-7 |
| 1000 | mixed | 2.34e-16 | 0.21 | 2.6e-16 | 1.27e-7 | 0.21 | 1.3e-7 |
| 28561 (13⁴) | mixed | 3.29e-16 | 0.20 | 3.4e-16 | 1.75e-7 | 0.20 | 1.8e-7 |
| 1000000 | mixed | 3.50e-16 | 0.16 | 3.9e-16 | 1.86e-7 | 0.16 | 1.8e-7 |
| 17 | Bluestein | 2.99e-16 | 0.45 | 1.6e-16 | 1.43e-7 | 0.40 | 7.8e-8 |
| 1009 | Bluestein | 4.42e-16 | 0.36 | 4.8e-16 | 2.01e-7 | 0.31 | 2.4e-7 |
| 65537 | Bluestein | 4.33e-16 | 0.22 | 5.3e-16 | 1.92e-7 | 0.18 | 3.0e-7 |
| 1000003 | Bluestein | 6.15e-16 | 0.26 | 6.8e-16 | 2.63e-7 | 0.21 | 3.3e-7 |

- **Growth.** The rms error grows sub-linearly in log₂N: a fit gives
  relL2/u ≈ 0.29·(log₂N)^0.80 for radix-2 float64 and 0.48·(log₂N)^0.61 for
  float32. FFTW behaves the same at every size. Inverse transforms give the
  same numbers. The maximum error is within 1.4× of the relative L2 error.
- **Tolerance used.** 4u·log₂L + 2u, a few multiples of Higham's
  O(u log₂N) bound (Thm 24.2). The existing a-priori bounds of
  `mp_reference.py` were met with ratios ≤ 0.051 (radix-2), ≤ 0.027 (mixed
  radix) and ≤ 0.003 (Bluestein).
- **Properties.** Errors are relative to the accuracy bound.
  - Round trip: at most 0.93 u·log₂L.
  - Parseval (ortho), linearity with complex coefficients, the circular shift
    theorem for shifts 1, N/3 and N−1, and conjugate symmetry (at most
    0.42 u·log₂N·‖X‖) all hold.
  - DC imaginary parts are exactly 0, and the even-N Nyquist imaginary part
    too.
  - Normalisation conventions are exact at N = 1 and 2, including CUDA at
    N = 1.
- **Bit identity.** scalar = AVX2 = AVX-512, iterative = recursive, out of
  place = in place = `ThreadPool(8)` = `backend="cuda"` = `mddsp.torch` on
  CUDA: 252 configurations, compared bit for bit.
- **Dynamic range.**
  - Scaling by 2ᵏ is bitwise exact for k = ±500, ±900 and 1000 (float64) and
    k = ±60, ±100 and 110 (float32).
  - A tone at 10⁻¹⁵ relative amplitude (10⁻⁷ in float32) is resolved with an
    error at most 0.1·u·‖X‖₂.
  - Subnormal inputs give errors of the same order as FFTW.
- **dct/idct** (types II/III, 22 sizes, against SciPy and an mpmath direct
  DCT): at most 1.6 u·log₂N. **hilbert** against SciPy: at most
  0.85 u·log₂L. **dft/idft** up to N = 2048: within γ_{n+1}·√(2n).

### 4.2 Filtering

- **Application.**
  - float64 `sosfilt` and `lfilter` are bitwise equal to SciPy (an FIR-only
    `lfilter` differs by 5.6·10⁻¹⁷).
  - `fir_filter` against `lfilter(h, 1)`: 6.7·10⁻¹⁶, within the componentwise
    bound γ_{⌈K/8⌉+3}·Σ|h x| = 5.4·10⁻¹⁵.
  - `fir_filter(method="auto")` with 4097 taps over 10⁵ samples, against the
    direct form: 2.8·10⁻¹³ max, within the normwise FFT bound.
- **Streaming against offline:** bitwise for FIR, SOS and IIR in both
  precisions, over 5 random block partitions including 0- and 1-sample
  blocks. The same holds for LMS, NLMS and RLS.
- **Channel isolation (C = 5):** NaN, Inf and 10³⁰⁰ in channels 2–4 leave
  channels 0–1 bitwise unchanged, with `workers` 1 and 4.
- **Designs against the analytic response** (mpmath evaluation of the
  returned coefficients; Butterworth and Chebyshev I/II, 4 band types,
  orders 1–12, Wn down to 10⁻⁴):
  - errors of 10⁻¹⁶ to 5·10⁻¹⁴ for moderate Wn;
  - up to 1.2·10⁻⁷ at Wn = 10⁻⁴, equal to SciPy's own design error.
- **Elliptic designs:** the passband minimum is −rp dB to 9 digits and the
  stopband maximum −rs dB to 6 digits.
- **Long runs, 10⁷ samples** (relative L2 against a double-double recursion
  with the same coefficients; no drift between 10⁶ and 10⁷):

  | Filter | float64 | float32 before N1 |
  |---|---|---|
  | Q ≈ 1000 resonator | 3·10⁻¹⁴ | 2·10⁻⁵ |
  | elliptic order 8 | 1.8·10⁻¹⁴ | 9.5·10⁻⁶ |
  | Butterworth 4, Wn = 10⁻³ | 1.2·10⁻¹² | 1.2·10⁻³ |

  After N1, float32 signals are filtered in float64, so the float32 column
  is replaced by the float64 one plus one output rounding.
- **Adaptive filters.**
  - LMS and NLMS are bitwise equal to a textbook loop.
  - RLS against the exact regularised least-squares solution:
    1.1·10⁻¹⁵ to 4.9·10⁻¹⁵. With an eigenvalue spread of 2.3·10⁵ it is
    2.8·10⁻¹¹ from exact (u·cond·‖w‖ = 8.7·10⁻¹¹).
  - LMS misadjustment against theory: 0.036 vs 0.042 at μ = 0.01, 0.261 vs
    0.250 at μ = 0.05. The mean-square stability limit 2/(K+2) holds (0.9×
    converges, 1.1× diverges).
  - Kalman against a reference filter: 4.4·10⁻¹⁶ in x, and the DARE steady
    state to 1.6·10⁻¹⁴.
  - Levinson against `numpy.linalg.solve`: 6.9·10⁻¹⁸. `lpc`: 1.4·10⁻¹³.
    `wiener_fir`: 9.1·10⁻¹⁵.
- **resample_poly against SciPy** (12 ratios): 2.1·10⁻¹⁵ (float64) and
  2.1·10⁻⁷ (float32) relative to max|r|.

### 4.3 STFT, ISTFT, spectral estimation, audio features

- **stft.**
  - Windows hann, hamming, blackman, boxcar and kaiser(8.6), N from 1 to
    1024 including primes, hops 1 to N.
  - Against a float64 direct rfft: at most 0.91 u·log₂N (float64) and 0.65
    (float32).
  - Against SciPy and `torch.stft(center=False)`: 5.5·10⁻¹⁶.
- **istft reconstruction** on recoverable samples: at most 0.14 of the
  a-priori bound of `stft.md` §4 (float64) and 0.12 (float32). Every sample
  with D ≤ 10⁻¹⁰ max D is exactly 0.
- **Perturbed STFT** (Hann 2048, hop 512, 0.1 % perturbation): the
  per-sample Cauchy–Schwarz bound ‖δy‖/√D holds at every recoverable sample
  (regression test). The largest kept-sample amplification is bounded by
  1/√(10⁻¹⁰ D_max) ≈ 8.2·10⁴ for Hann.
- **Spectrogram, mel, MFCC, LFCC.**
  - Against `torch.stft` |Z|ᵖ: at most 3.7 u·log₂N (float64) and 2.3
    (float32).
  - Mel filter bank against an independent librosa-formula implementation:
    1.6·10⁻¹⁴.
  - MFCC/LFCC against the direct formula: 3·10⁻¹⁶ (float64), 8·10⁻⁸
    (float32).
- **welch/csd/periodogram against SciPy:** at most 1.5·10⁻¹⁴ (float64) and
  4.2·10⁻⁷ (float32). Float32 coherence is scale-invariant: identical
  results for inputs scaled by 2⁻⁵⁰ and 2⁵⁰.

### 4.4 Differentiable DSP

- **Adjoint identities** for every linear operator: normalised error at
  most 1.6·10⁻¹⁶. Covered:
  - odd and even n, n = 1 and 2, all norms;
  - irfft with cropped and padded inputs;
  - stft/istft with hop 1 to n;
  - FIR with M in {1, …, 200} on both tap-gradient paths;
  - convolution in every mode and method.
- **gradcheck/gradgradcheck** (float64, `fast_mode=False`), 0 failures:
  - FFT family: 207 cases;
  - CUDA: 60;
  - stft/istft: 21 (after N2);
  - FIR and convolution: 130.
- **Against PyTorch autograd** of the same functions written with
  `torch.fft`/`torch.stft`/`conv1d`: at most 1.2·10⁻¹⁵. Hermitian weighting
  is covered: DC and Nyquist bins with non-zero imaginary cotangents.
- **Batch reduction.** Coefficient gradients equal the sum of per-row
  gradients to 2·10⁻¹⁶. Stride-0 and non-contiguous inputs give results
  identical to materialised copies.
- **float32 against float64:** 8.7·10⁻⁸ to 3.6·10⁻⁷, within u₃₂·log₂n.
- **NaN isolation.** A NaN in one batch row never reaches the other rows'
  gradients.
- **Learnable layers** against central finite differences through the
  whole layer: 2.9·10⁻¹⁰ to 1.9·10⁻⁹, the O(h²) + O(u/h) error of the
  difference quotient at h = 10⁻⁶. Saturated parameters give finite
  gradients.

## 5. Supported numerical domains

Measured by the edge-case probe: 3266 cases, each in a separate interpreter
with a 60 s timeout. The cases are 1785 input-class cases of the NumPy API,
750 parameter cases and 731 cases of `mddsp.torch` on the CPU. The table
gives the behaviour after the fixes of §3.

Legend:

- **a**: correct result;
- **b**: controlled error (an exception with a meaningful message);
- **NaN**: the result is NaN, where it is mathematically undefined or the
  input contains a NaN.

No family silently returns a wrong result or crashes.

| Function family | Zero, constant, impulse | Tiny / subnormal | Large | NaN / ±Inf in one sample | Empty | Wrong ndim / axis | Non-contiguous, read-only, broadcast, Fortran, big-endian |
|---|---|---|---|---|---|---|---|
| fft, ifft, rfft, irfft, plans, dft, dct, hilbert, goertzel, stft, istft | a | a (within 64 subnormal units) | float64 a; float32 while \|x\|·N < FLT_MAX | propagates (FFT: to every output) | (0, n) a; length 0 b | b | a |
| convolve, correlate, circular | a | a | as FFT | direct: exactly the affected outputs; FFT: all outputs | b | b | a |
| sosfilt, lfilter, fir_filter, Butterworth helpers, streaming filters, graph | a | a | a (float32 signals: float64 arithmetic) | propagates from the sample on; channels isolated | (0, n) a; length 0 b | b; 2-D coefficients b | a; out = x a; partial overlap b |
| welch, periodogram, csd | a | a | a | NaN | b | b | a |
| coherence | 0/0 bins NaN | a | a | NaN | b | b | a |
| spectrogram, mel, MFCC, LFCC, power_to_db | a | a | a | propagates; the top_db floor ignores NaN values | b | b | a |
| centroid, rolloff, flux, entropy, flatness | a (silent frames: 0, flatness 1, by librosa's conventions) | a (flatness: amin floor) | a | NaN | a | b | a |
| normalize_peak, normalize_rms | a (silent signals unchanged) | a | a | NaN | a | b | a |
| resample_poly, Resampler, emphasis filters, autocorrelation | a | a | a | propagates (autocorrelation: FFT, all lags) | b | b | a |
| pitch_yin, voice_activity, lpc, wiener_fir | a | a | a | b (lpc, wiener) | a / b | b | a |
| LMS, NLMS, RLS, Kalman | a | a | NLMS/RLS: \|x\| ≲ 10¹⁵⁴ | propagate until `reset()` (LMS family); b (Kalman) | a | b | a |

Domains of the quadratic and ratio quantities after the fixes:

- **Scale-invariant over the whole float64 range** (5·10⁻³²⁴ to 10³⁰⁸):
  normalisation, YIN, LPC and Wiener coefficients, spectral entropy and
  flatness (up to its amin floor). These rescale where an intermediate
  square would leave the range. Tested at 10⁻¹⁷⁰ to 10³⁰⁰ and at subnormal
  peaks.
- **Coherence:** the ratio is scale-free, but the averaged spectra are
  still sums of squares, so coherence shares their domain (next item).
  Tested identical from 10⁻¹⁰⁰ to 10¹⁰⁰; before the fix the range was
  10⁻⁷⁷ to 10⁷⁷.
- **About 10⁻¹⁵⁰ < \|x\| < 10¹⁵⁰** for quantities whose output is itself a
  power. Welch and CSD spectra, the RLS and NLMS recursions and the LPC
  error power overflow or underflow beyond that, as the exact results do or
  nearly do. NLMS and RLS stop adapting at \|x\| ≳ 10¹⁵⁴ (measured): their
  inner products overflow. This is not fixed; it is documented here.
- **float32 transforms:** the butterflies overflow when \|x\|·N exceeds
  FLT_MAX, also for `ifft`, whose exact result may be representable. NumPy
  computes in double; SciPy and PyTorch float32 FFTs behave like mdDSP.


## 6. Remaining limitations

- **ISTFT threshold.** The threshold 10⁻¹⁰ (relative) does not depend on
  the precision. In float32, kept edge samples of an unmodified STFT carry
  errors up to about 10⁻² relative (Hann 2048: 5.4·10⁻³; Kaiser 14,
  N = 1024: 2·10⁻²), within the documented √(D_max/D_min) bound. Samples
  below the threshold are returned as 0 even for an unmodified STFT: 2 at
  each end for Hann 2048 with hop 512.
- **Float32 recursive filters in C++.** `SosFilter<float>`,
  `IirFilter<float>` and `Graph<float>` compute in float (N1 applies to the
  Python API only).
- **Goertzel near ω = 0 and π:** the error grows like N²u|cot ω|·‖x‖₁, as
  documented (now with u = 2⁻⁵³ for both precisions).
- **Overflow inside transforms.** Inputs near the largest float overflow in
  the butterflies even with `norm="forward"`, where the scaled result would
  be representable. NumPy does the same. The result is inf/NaN, never a
  wrong finite value. An Inf at a Bluestein length gives NaN everywhere,
  where NumPy gives Inf.
- **Polynomial roots** of coefficients spanning more than about √DBL_MAX
  raise instead of being computed (N8).
- **`is_stable`** (Schur–Cohn) errs on the safe side. Among 1500 random
  polynomials with roots within 4·10⁻¹¹ of the unit circle, 6 stable ones
  were called unstable and no unstable one was called stable.
- **Subnormal limit cycles.** After an impulse, `butter(4, 0.01)` settles at
  5·10⁻⁴¹ (float32) or 5·10⁻³¹⁹ (float64). This is identical to SciPy. There
  is no slowdown on this Zen 4 CPU; other CPUs were not tested.
- **SIMD selection from Python** is not possible (L10): the level is chosen
  automatically and can only be queried for the default plan.
- **`torch.func.grad`/`vjp`/`jacrev` and forward-mode AD** are not
  supported (documented in the architecture review).

## 7. Regression test results

**New tests.**

- `tests/python/test_phase92_regressions.py`: 93 tests.
  - Run against the code at the start of the numerical accuracy review (the Python package of
    `build/msvc-release` before its rebuild): 87 failed, 6 passed.
  - The 6 are kept as guards:
    - `fs = NaN`, which was already rejected;
    - the M18 bound test, which verifies documented behaviour;
    - RMS normalisation at 10±150, inside the old working range;
    - `stft(nperseg=0)` and `istft` with one bin, which already raised, with
      misleading messages.
- `tests/unit/test_phase92.cpp`: 9 gtest cases. They were not run against
  the old code: L26 would not terminate, and L3 dereferences a null pointer.
  The architecture review audit's reproductions are their failing-first evidence.
- Existing tests changed:
  - `test_audit_regressions.py`: the M19 test was split into three tests
    (order cap, stability margin, accepted designs).
  - `test_phase2_api.py`: `valid` mode now follows SciPy.
  - `test_torch_autograd.py`: one `filterwarnings` for a deliberate NOLA
    violation, and a scope comment.

**Full regression** (2026-12-16, 20:51–20:53, after all fixes):

| Build | Warnings | Tests |
|---|---|---|
| MSVC 19.44 Release (CUDA, Python, warnings as errors) | 0 | 241: 240 passed, 1 skipped |
| MSVC Debug | 0 | 243: 242 passed, 1 skipped |
| MSVC ASan | 0 | 241: 240 passed, 1 skipped; no ASan report |
| GCC 14.2 (MinGW, Windows) Release | 0 | 241: 233 passed, 8 skipped (CUDA) |
| pytest (`tests/python`, `tests/numerical`) | — | 1091 passed, 2 skipped |
| Sphinx, warnings as errors | 0 | — |

- **Skipped tests.** They are the same as in the architecture review baseline: the
  missing-backend test (CUDA is present), the CUDA tests under GCC (built
  without CUDA), and the two-GPU test.
- **Changes in totals since the end of the architecture review.** gtest 232 → 241
  (+9); pytest 991 → 1091. The pytest growth is the 93 new tests plus the
  restructured M19 test (+7).
- **Before the rebuild.** The same suite also passed in the separate build
  directory `build/audit-msvc`, which was used while separate read-only validation runs
  used `build/msvc-release`.

## 8. Not verified

- NEON kernels, AArch64, Linux, macOS: no hardware.
- ThreadSanitizer and CUDA Compute Sanitizer: see the architecture review audit.
- Bluestein lengths above 1000003 and sizes near 2³¹: reference too costly
  on a shared machine.
- FFTW with `FFTW_MEASURE`: `FFTW_ESTIMATE` only.
- Multi-GPU and CUDA on Linux.
- L14 (a loaded cost model on a machine without a GPU): the code path was
  reviewed, not run.
