# Research reproducibility

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Subject: the experiment in `benchmarks/python/phase9_experiment.py`, reported
in `docs/differentiable-dsp-report.md` §8 (raw data:
`docs/performance/data/phase9_experiment.json`).

New material:

- script: `benchmarks/python/phase9_research.py`;
- raw results: `docs/performance/data/phase9_research/`.

`phase9_experiment.py` and the library were not modified.

## 0. Summary

- **Reproduction.** The original protocol reproduces almost exactly. For
  seeds 0–4 of A, B and C:
  - 54 of the 60 accuracy values in the differentiable DSP work JSON are reproduced
    exactly;
  - five differ by one test signal (0.0017);
  - one differs by nine test signals (0.015): B, seed 2, at −10 dB.

  The §8 table (mean ± SD, 5 seeds) is reproduced to within 0.003.
- **Design audit.**
  - No leakage was found.
  - No trivial cue was found. RMS, envelope modulation and a no-tone control
    all give chance accuracy (0.16–0.17).
  - Two properties of the task were not documented and change how §8 should
    be read:
    1. The distractor is the only source of error. Without it every model
       scores 1.000.
    2. In the 16 % of signals where the distractor falls inside another
       class's band, band content cannot decide the class. This caps
       band-energy classifiers at about 0.89.
- **Main results** (10 seeds, independent 2000-signal test sets, mean ± 95 %
  t-interval over seeds):

  | | 0 dB | −10 dB |
  |---|---|---|
  | B, free Conv1d | 0.871 ± 0.006 | 0.382 ± 0.072 |
  | C, trained mel bank | 0.753 ± 0.014 | 0.652 ± 0.047 |
  | A, frozen mel bank | 0.689 ± 0.009 | 0.622 ± 0.029 |

  These match §8.
- **The −10 dB collapse is not caused by the missing constraints.** It is an
  optimisation and calibration effect:
  - The same Conv1d with a 0.1× frontend learning rate keeps 0.807 ± 0.042
    at −10 dB.
  - An unconstrained 1040-tap FIR frontend, started from C's initial taps and
    trained at 0.1×, reaches 0.854 / 0.845 at 0 / −10 dB. That is above C at
    every SNR: +0.193 ± 0.051 at −10 dB.
  - Shifting the backbone's log-energy features back to their 0 dB level
    (a test-set diagnostic) restores B and FIR_mel to 0.84–0.87 at −10 dB.
    The information is still in the features; the backbone's thresholds are
    miscalibrated for the new noise level.
- **The §8 interpretation "constraints trade in-distribution accuracy for
  robustness" does not hold** on this task. At −15 dB (a harsher level added
  here) every trained model is between 0.19 and 0.63. The best result there is
  a frozen bank with filters placed on the class bands: 0.775 ± 0.028.
- **Centre convergence.** The problem reproduces: at the 1× learning rate,
  C's mean distance from a class centre to the nearest filter grows from
  51 Hz to 79 ± 13 Hz. The cause is not sigmoid saturation:
  - each filter settles in a local minimum of the loss with respect to its own
    centre, co-adapted with the backbone;
  - moving it onto the class centre raises the training loss, by up to 0.07;
  - the centre-gradient sign consistency falls from 0.75 to 0.09.

  With a 10× frontend learning rate, or with linear or random initialisation,
  the centres do reach the class bands. At 10×, 6 of 6 classes have a filter
  within 60 Hz (mean distance 14 ± 3 Hz) in every seed. C_lr10 improves on C
  by +0.135 ± 0.046 at −10 dB.

## 1. Methodology

**Reused unchanged from `phase9_experiment.py`:**

- the generator `make_data`;
- the `Backbone`;
- `ConvFrontend` (B);
- the seeding scheme: backbone `seed`, frontend `seed + 1000`, batch order
  `seed + 7`;
- Adam with learning rate 3e-3, batch 64, 25 epochs;
- the per-seed data protocol: `default_rng(seed)` → 1200 train, 600
  "validation", then 600 each at 0, −5 and −10 dB.

Seeds 0–4 of A, B and C therefore rerun the original experiment.

**Changes and additions:**

| item | original | here |
|---|---|---|
| seeds | 5 | 10 for every 25-epoch configuration; 5 for the 100-epoch configurations |
| test sets | 600 signals per SNR, from the training stream | additionally 2000 signals per SNR at 0, −5, −10 and −15 dB from a separate stream `default_rng([seed, 96])` |
| test-set pairing | — | the same tones, distractors and noise shapes at every SNR (paired across SNR), with per-signal metadata (distractor frequency and amplitude) |
| controls | none | paired with the 0 dB test set: flat envelope, no distractor, no class tone, randomised Fourier phase (`default_rng([seed, 97])`) |
| threads | 12 torch threads, mdDSP `workers = -1` | `torch.set_num_threads(6)`, `workers = 6`, CPU, float32 |
| frontend learning rate | the same as the backbone | its own Adam parameter group (multiplier 0.1, 1 or 10) |

Changing the threads does not change the FIR algorithm for M = 65: the FFT
path is used in both cases.

**Statistics.**

- For each metric: the per-seed values, their mean, the sample SD, and the
  95 % t-interval over seeds (mean ± t₀.₉₇₅,ₙ₋₁·SD/√n).
- Frontends are compared by **paired** per-seed differences, with the same
  data and the same backbone initialisation per seed.
- A seed's test accuracy includes binomial sampling error: SE ≈ 0.01 at
  n = 2000. The seed-to-seed spread therefore already contains it.
- The t-interval assumes roughly normal per-seed values. At −10 and −15 dB,
  B-type models are bimodal across seeds (0.20–0.49 for B). Read those
  intervals as indicative only; the per-seed values are in `summary.json`.

**Configurations** (`CONFIGS` in the script). Every configuration uses the same
backbone and the same budget: 25 epochs unless the name says `_e100`.

| name | frontend | trained | frontend parameters |
|---|---|---|---|
| A | mel `LearnableFilterBank`, frozen (= "C with the frontend frozen") | no | 0 (48 fixed) |
| A_conv | A's initial taps as a constant buffer, filtered with `torch.nn.functional.conv1d` (no mdDSP operator) | no | 0 |
| B | `Conv1d(1, 16, 65)`, default initialisation | yes | 1040 |
| C | mel bank, trained (centre, bandwidth, gain) | yes | 48 |
| A_/C_linear, A_/C_random, A_/C_oracle | the bank with linear, random or class-band ("oracle") initial centres, frozen or trained | — | 0 / 48 |
| C_lr0.1, C_lr10 | C with frontend learning rate 0.1× or 10× | yes | 48 |
| B_lr0.1, B_lr10 | B with frontend learning rate 0.1× or 10× | yes | 1040 |
| FIR_random | `dsp.nn.LearnableFIR(65, channels=16, init="random")`, unconstrained | yes | 1040 |
| FIR_mel, FIR_mel_lr0.1 | the same, with the taps initialised to C's initial taps; 1× or 0.1× learning rate | yes | 1040 |
| C_e100, C_lr10_e100, B_e100 | 100 epochs | yes | 48 / 48 / 1040 |

Initialisations of the bank:

- **random:** 16 uniform centres, bandwidth 447 Hz, generator
  `default_rng([seed, 2000])`.
- **oracle:** 6 filters on the class centres with bandwidth 2.2·δ = 135 Hz,
  plus 10 filters of 250 Hz at 250, 400, 850, 1350, 1850, 2350, 2850, 3350,
  3550 and 3700 Hz. This was fixed before any run.

Disclosure: **FIR_mel_lr0.1 and the feature-shift diagnostic were added after
seeing interim results** (B_lr0.1). All other configurations were defined
before the first training run. No configuration or hyperparameter was selected
on the test sets. The per-epoch accuracy on the original −10 dB set was
recorded for monitoring only.

## 2. Design audit

### 2.1 Splits, leakage, reproducibility

| check | finding | evidence |
|---|---|---|
| Separate seeds for train, validation and test? | **No.** All sets of a seed are drawn one after another from one PCG64 stream. The draws are disjoint, so the sets are statistically independent, but they are coupled: changing `n_train` changes every later set. | code; `verify.json`: 0 identical rows; largest \|cosine\| from a test signal to a training signal 0.46 |
| Leakage of the label outside the class tone | **none** | no-tone control: every model 0.160–0.168 (chance 0.167); oracle features on no-tone signals 0.172 |
| Reproducible generation | **yes**, bitwise | `verify.json`: an independent re-implementation of the draws equals `make_data` bitwise; training is deterministic within a process and across processes. The 21 models retrained by the `shift` command reproduce the stored test accuracies to within 3·10⁻⁸ (float32 versus float64 means). |
| Identical evaluation | **yes**: the same function, the same sets, argmax | code |
| Documented hyperparameters | **yes**: docstring and §8. Not documented: one shared learning rate for all parameter types (logits and taps alike), the 12 threads and `workers = -1`. | |
| Comparable budgets | the same epochs, batch and optimiser; **B gets 1040 frontend parameters against C's 48** (§2.3) | |
| Hyperparameters tuned on the test set? | **cannot be verified.** The repository has no search code. "Validation" is never used for selection (no early stopping, no checkpoint choice), so it is a second 0 dB test set; the name is misleading, but there is no leakage. §8 mentions only one earlier run, with the same accuracies. | code; §8 |
| Bugs in `phase9_experiment.py` | **none found** that change results | — |

### 2.2 Cues other than the intended band content

Mathematics of the generator:

- The class-tone power p ≈ E[env²]/2 ≈ 0.22 does not depend on the class.
- The noise power is p·10^(−SNR/10), so it does not depend on the class either.
- The distractor amplitude U(0.5, 1) and frequency U(100, 3800 Hz) are drawn
  independently of the class.
- All phases are U(0, 6.3).
- Length and scale are fixed, and there is no per-signal normalisation.

Hence energy, length and normalisation carry no class information. Two
properties do matter:

1. **The envelope distinguishes the class tone from the distractor.** Only
   the class tone is amplitude-modulated (1–4 Hz, depth 0.4/0.6). This is
   the only cue that can resolve a distractor lying in another class's band.
2. **The distractor dominates the difficulty.** Its power, 0.125–0.5, is
   usually above the class tone's 0.22. It lands in another class's band in
   16.4 % of signals, in the own band in 3.4 %, and outside all class bands
   in 80.2 %.

**Probes** (`probe.json`): multinomial logistic regression with cubic
expansion for 1-D features, trained on the 1200 training signals and tested on
the 2000-signal sets; mean over seeds 0–4.

| probe | 0 dB | −10 dB | −15 dB | no distractor | no tone |
|---|---|---|---|---|---|
| RMS | 0.167 | 0.163 | 0.165 | 0.170 | 0.167 |
| envelope coefficient of variation | 0.168 | 0.171 | 0.170 | 0.171 | 0.170 |
| spectral centroid | 0.272 | 0.223 | 0.183 | 0.620 | 0.169 |
| centroid + spread | 0.336 | 0.267 | 0.231 | 0.636 | 0.171 |
| zero-crossing rate | 0.244 | 0.211 | 0.177 | 0.712 | 0.167 |
| all five trivial features | 0.343 | 0.229 | 0.185 | 0.632 | 0.169 |
| rule: periodogram peak → nearest class | 0.373 | 0.373 | 0.384 | 1.000 | 0.168 |
| rule: largest power in the 6 class bands (no training) | **0.889** | **0.889** | 0.850 | 1.000 | 0.166 |
| logistic regression on the 6 class-band log powers (trained at 0 dB) | 0.891 | 0.714 (0.49–0.88) | 0.401 | 1.000 | 0.172 |
| the same, shuffled labels | 0.143 (0.02–0.27) | 0.149 | 0.166 | 0.147 | 0.164 |

The shuffled-label control varies between 0.02 and 0.27. On random labels,
the fitted model maps whole classes to one label, so the test accuracy jumps
in steps of about 1/6. Its mean is chance.

**Controls on the trained models** (§3 table 2):

- **Flat envelope:** accuracy goes *up* for every 25-epoch model (A
  0.689 → 0.782, B 0.871 → 0.899, C 0.753 → 0.832).
- **Randomised phase:** accuracy also goes up (C 0.810, B 0.893).
- **Distractor in another class's band:** every 25-epoch model scores
  0.20–0.34, below 0.5. They pick the louder tone; none uses the envelope.

So no 25-epoch model exploits the envelope or any temporal or phase cue. With
100 epochs, B does:

- B_e100 reaches 0.931 ± 0.008 at 0 dB, above the 0.889 ceiling of the
  band-power rule;
- its accuracy in the other-band case rises to 0.656;
- it drops on the flat-envelope control (0.878) and on the phase-randomised
  control (0.904).

The envelope cue is legitimate in the generator, but §8 does not document it.

**Consequences for reading §8:**

- **The −10 dB condition is mild for a narrow-band detector.** The SNR is
  defined against the class tone over 0–4 kHz, so the in-band SNR in a
  120 Hz band at −10 dB is about +5 dB. The band-power rule loses nothing
  from 0 to −10 dB.
- **The robustness losses are not information-theoretic.** They come from
  wide filters (A) and from classifiers that learn absolute log-energy
  thresholds at a single noise level. The oracle-feature logistic regression,
  trained at 0 dB, drops to 0.49–0.88 at −10 dB with perfect band features.

### 2.3 Model capacity

| | A | B | C | FIR_* |
|---|---|---|---|---|
| frontend, trainable | 0 (48 frozen) | 1040 | 48 | 1040 |
| total, trainable | 1766 | 2806 | 1814 | 2806 |

The frontends are separated by the ablations:

- FIR_mel has the same capacity as B and the same initialisation as C.
- FIR_random has the same capacity and initialisation scale as B, through the
  mdDSP operator.

## 3. Results

### 3.1 Reproduction of §8 (original 600-signal sets, seeds 0–4, mean ± SD)

| | A | B | C |
|---|---|---|---|
| §8, validation 0 dB | 0.667 ± 0.015 | 0.863 ± 0.014 | 0.735 ± 0.025 |
| here | 0.667 ± 0.015 | 0.864 ± 0.014 | 0.736 ± 0.025 |
| §8, −5 dB | 0.678 ± 0.024 | 0.860 ± 0.002 | 0.741 ± 0.013 |
| here | 0.678 ± 0.024 | 0.861 ± 0.003 | 0.741 ± 0.013 |
| §8, −10 dB | 0.623 ± 0.040 | 0.342 ± 0.114 | 0.648 ± 0.052 |
| here | 0.623 ± 0.040 | 0.339 ± 0.112 | 0.648 ± 0.052 |

Per-seed comparison: `summary.json` → `reproduction_vs_phase9_json`.
- 54 of the 60 accuracies (4 per run, 15 runs) are identical.
- The six that differ:
  - A, seed 0: 0 dB 0.6567 → 0.6550 and −10 dB 0.6350 → 0.6367;
  - B, seed 2: validation 0.8533 → 0.8550, −5 dB 0.8600 → 0.8617 and
    −10 dB 0.3833 → 0.3683;
  - C, seed 3: validation 0.7133 → 0.7150.

  All are ±1 test signal out of 600, except B seed 2 at −10 dB (9 signals).
- C's learned centres match to within 0.4 Hz.
- The plausible cause is the thread count (12 → 6), which changes float
  summation order.

### 3.2 Accuracy against noise (10 seeds; 2000-signal test sets; mean ± 95 % t-interval)

| config | n | params front / total | "val" 0 dB (600) | test 0 dB | −5 dB | −10 dB | −15 dB |
|---|---|---|---|---|---|---|---|
| A | 10 | 0 / 1766 | 0.676 ± 0.013 | 0.689 ± 0.009 | 0.675 ± 0.011 | 0.622 ± 0.029 | 0.337 ± 0.036 |
| A_conv | 10 | 0 / 1766 | 0.675 ± 0.013 | 0.689 ± 0.009 | 0.675 ± 0.011 | 0.622 ± 0.029 | 0.337 ± 0.036 |
| **B** | 10 | 1040 / 2806 | 0.868 ± 0.011 | **0.871 ± 0.006** | 0.870 ± 0.006 | 0.382 ± 0.072 | 0.195 ± 0.046 |
| **C** | 10 | 48 / 1814 | 0.748 ± 0.018 | 0.753 ± 0.014 | 0.746 ± 0.013 | 0.652 ± 0.047 | 0.309 ± 0.056 |
| A_linear | 10 | 0 / 1766 | 0.714 ± 0.014 | 0.723 ± 0.007 | 0.715 ± 0.006 | 0.713 ± 0.009 | 0.639 ± 0.038 |
| C_linear | 10 | 48 / 1814 | 0.744 ± 0.011 | 0.758 ± 0.010 | 0.757 ± 0.007 | 0.754 ± 0.010 | 0.629 ± 0.063 |
| A_random | 10 | 0 / 1766 | 0.682 ± 0.017 | 0.696 ± 0.018 | 0.675 ± 0.021 | 0.647 ± 0.032 | 0.554 ± 0.046 |
| C_random | 10 | 48 / 1814 | 0.753 ± 0.012 | 0.764 ± 0.005 | 0.756 ± 0.016 | 0.731 ± 0.052 | 0.547 ± 0.068 |
| A_oracle | 10 | 0 / 1766 | 0.799 ± 0.011 | 0.808 ± 0.007 | 0.809 ± 0.007 | **0.813 ± 0.009** | **0.775 ± 0.028** |
| C_oracle | 10 | 48 / 1814 | 0.779 ± 0.012 | 0.785 ± 0.007 | 0.792 ± 0.006 | 0.803 ± 0.006 | 0.766 ± 0.021 |
| C_lr0.1 | 10 | 48 / 1814 | 0.720 ± 0.015 | 0.728 ± 0.009 | 0.715 ± 0.010 | 0.639 ± 0.036 | 0.324 ± 0.040 |
| C_lr10 | 10 | 48 / 1814 | 0.775 ± 0.013 | 0.783 ± 0.009 | 0.786 ± 0.007 | 0.787 ± 0.014 | 0.491 ± 0.097 |
| B_lr0.1 | 10 | 1040 / 2806 | 0.852 ± 0.010 | 0.856 ± 0.008 | 0.860 ± 0.006 | 0.807 ± 0.042 | 0.204 ± 0.034 |
| B_lr10 | 10 | 1040 / 2806 | 0.866 ± 0.009 | 0.872 ± 0.007 | 0.852 ± 0.022 | 0.548 ± 0.119 | 0.285 ± 0.060 |
| FIR_random | 10 | 1040 / 2806 | 0.873 ± 0.010 | 0.878 ± 0.006 | 0.854 ± 0.014 | 0.381 ± 0.085 | 0.213 ± 0.047 |
| FIR_mel | 10 | 1040 / 2806 | 0.863 ± 0.006 | 0.866 ± 0.006 | 0.867 ± 0.004 | 0.596 ± 0.131 | 0.189 ± 0.029 |
| FIR_mel_lr0.1 | 10 | 1040 / 2806 | 0.852 ± 0.009 | 0.854 ± 0.005 | 0.853 ± 0.004 | **0.845 ± 0.020** | 0.485 ± 0.089 |
| C_e100 | 5 | 48 / 1814 | 0.791 ± 0.019 | 0.801 ± 0.012 | 0.780 ± 0.019 | 0.562 ± 0.173 | 0.221 ± 0.075 |
| C_lr10_e100 | 5 | 48 / 1814 | 0.827 ± 0.038 | 0.826 ± 0.029 | 0.780 ± 0.021 | 0.572 ± 0.182 | 0.316 ± 0.086 |
| B_e100 | 5 | 1040 / 2806 | 0.925 ± 0.020 | 0.931 ± 0.008 | 0.854 ± 0.044 | 0.357 ± 0.229 | 0.198 ± 0.081 |

Per-seed values for A, B and C on the 2000-signal sets (seeds 0–9):

- **A**
  - 0 dB: 0.700 0.700 0.697 0.675 0.669 0.680 0.682 0.683 0.702 0.699
  - −10 dB: 0.586 0.679 0.628 0.609 0.601 0.645 0.549 0.614 0.679 0.626
- **B**
  - 0 dB: 0.863 0.870 0.875 0.862 0.867 0.876 0.874 0.865 0.870 0.889
  - −10 dB: 0.477 0.203 0.389 0.312 0.317 0.486 0.336 0.489 0.320 0.490
- **C**
  - 0 dB: 0.723 0.765 0.767 0.725 0.751 0.756 0.738 0.757 0.763 0.781
  - −10 dB: 0.624 0.711 0.632 0.661 0.590 0.671 0.516 0.685 0.750 0.677

All other per-seed values are in `runs_summary.csv` and `summary.json`.

**Paired per-seed differences** (mean ± 95 % t-interval; n = 10, or 5 for
`_e100`):

| difference | 0 dB | −5 dB | −10 dB | −15 dB |
|---|---|---|---|---|
| C − A | +0.064 ± 0.013 | +0.071 ± 0.008 | +0.030 ± 0.025 | −0.028 ± 0.065 |
| B − C | +0.118 ± 0.010 | +0.124 ± 0.014 | −0.270 ± 0.087 | −0.114 ± 0.069 |
| A_conv − A | 0.000 ± 0.000 | 0.000 | 0.000 | 0.000 |
| C_linear − A_linear | +0.034 ± 0.005 | +0.042 ± 0.004 | +0.041 ± 0.009 | −0.010 ± 0.054 |
| C_random − A_random | +0.068 ± 0.018 | +0.082 ± 0.018 | +0.084 ± 0.039 | −0.007 ± 0.072 |
| C_oracle − A_oracle | −0.023 ± 0.004 | −0.017 ± 0.005 | −0.010 ± 0.004 | −0.009 ± 0.021 |
| A_oracle − A | +0.119 ± 0.008 | +0.133 ± 0.011 | +0.191 ± 0.030 | +0.438 ± 0.047 |
| A_linear − A | +0.035 ± 0.011 | +0.040 ± 0.011 | +0.091 ± 0.032 | +0.302 ± 0.064 |
| C_lr10 − C | +0.030 ± 0.008 | +0.040 ± 0.010 | +0.135 ± 0.046 | +0.182 ± 0.107 |
| C_lr0.1 − C | −0.025 ± 0.011 | −0.032 ± 0.008 | −0.013 ± 0.021 | +0.015 ± 0.057 |
| FIR_mel − C | +0.113 ± 0.011 | +0.121 ± 0.011 | −0.056 ± 0.132 | −0.120 ± 0.060 |
| FIR_mel − B | −0.005 ± 0.003 | −0.003 ± 0.007 | +0.214 ± 0.152 | −0.007 ± 0.061 |
| FIR_random − B | +0.007 ± 0.003 | −0.016 ± 0.011 | −0.001 ± 0.096 | +0.018 ± 0.053 |
| B_lr0.1 − B | −0.015 ± 0.004 | −0.009 ± 0.004 | **+0.425 ± 0.073** | +0.008 ± 0.065 |
| B_lr10 − B | +0.001 ± 0.005 | −0.018 ± 0.018 | +0.166 ± 0.132 | +0.090 ± 0.083 |
| FIR_mel_lr0.1 − FIR_mel | −0.012 ± 0.002 | −0.014 ± 0.004 | +0.248 ± 0.121 | +0.296 ± 0.090 |
| FIR_mel_lr0.1 − C | +0.101 ± 0.012 | +0.107 ± 0.013 | **+0.193 ± 0.051** | +0.176 ± 0.080 |
| FIR_mel_lr0.1 − B_lr0.1 | −0.002 ± 0.004 | −0.007 ± 0.003 | +0.038 ± 0.051 | +0.281 ± 0.085 |
| C_lr10 − B_lr0.1 | −0.073 ± 0.005 | −0.074 ± 0.006 | −0.020 ± 0.041 | +0.287 ± 0.098 |
| C_e100 − C (n = 5) | +0.054 ± 0.020 | +0.037 ± 0.005 | −0.082 ± 0.203 | −0.054 ± 0.082 |
| C_lr10_e100 − C (n = 5) | +0.080 ± 0.027 | +0.037 ± 0.022 | −0.071 ± 0.206 | +0.040 ± 0.090 |
| B_e100 − B (n = 5) | +0.064 ± 0.005 | −0.012 ± 0.036 | +0.017 ± 0.173 | +0.036 ± 0.088 |

### 3.3 Controls and error structure (0 dB unless stated; mean ± 95 % t-interval)

| config | standard | flat envelope | no distractor | no tone | phase-randomised | distractor outside bands | distractor in another band | outside bands, −10 dB |
|---|---|---|---|---|---|---|---|---|
| A | 0.689 | 0.782 ± 0.005 | 1.000 | 0.165 | 0.754 ± 0.006 | 0.767 ± 0.008 | 0.240 ± 0.027 | 0.678 ± 0.034 |
| B | 0.871 | 0.899 ± 0.006 | 1.000 | 0.165 | 0.893 ± 0.007 | 0.978 ± 0.003 | 0.313 ± 0.021 | 0.403 ± 0.081 |
| C | 0.753 | 0.832 ± 0.008 | 1.000 | 0.164 | 0.810 ± 0.008 | 0.855 ± 0.013 | 0.197 ± 0.012 | 0.716 ± 0.057 |
| A_oracle | 0.808 | 0.866 ± 0.006 | 1.000 | 0.165 | 0.849 ± 0.005 | 0.919 ± 0.006 | 0.215 ± 0.018 | 0.920 ± 0.011 |
| C_lr10 | 0.783 | 0.850 ± 0.004 | 1.000 | 0.165 | 0.832 ± 0.005 | 0.891 ± 0.006 | 0.205 ± 0.020 | 0.884 ± 0.019 |
| B_lr0.1 | 0.856 | 0.893 ± 0.007 | 1.000 | 0.160 | 0.883 ± 0.007 | 0.976 ± 0.005 | 0.233 ± 0.020 | 0.904 ± 0.049 |
| FIR_mel | 0.866 | 0.900 ± 0.005 | 1.000 | 0.165 | 0.891 ± 0.007 | 0.978 ± 0.004 | 0.282 ± 0.029 | 0.652 ± 0.152 |
| FIR_mel_lr0.1 | 0.854 | 0.893 ± 0.004 | 1.000 | 0.163 | 0.883 ± 0.006 | 0.973 ± 0.005 | 0.234 ± 0.027 | 0.952 ± 0.028 |
| B_e100 (n = 5) | 0.931 | 0.878 ± 0.009 | 0.999 | 0.168 | 0.904 ± 0.012 | 0.984 ± 0.002 | **0.656 ± 0.034** | 0.374 ± 0.251 |

All configurations are in `summary.json` (`control_*` and
`test*_distractor_*`).

- At 0 dB, B is at about 0.98 whenever the distractor lies outside the class
  bands. Its remaining errors are almost all in the ambiguous other-band case.
- The banks lose accuracy in the unambiguous case too: A 0.767, C 0.855. A
  65-tap Hamming filter has a main-lobe half-width of 2·f_s/M ≈ 246 Hz, so a
  distractor 100–250 Hz from a class centre leaks into that class's filter.

### 3.4 Training convergence, parameters, latency and memory

Validation accuracy (original 600-signal set) during training:

| config | after epoch 1 | after epoch 5 | final | epochs to 90 % of final | step p50 during training (ms) | machine load |
|---|---|---|---|---|---|---|
| A | 0.49 ± 0.06 | 0.63 ± 0.02 | 0.68 ± 0.01 | 3.1 ± 1.4 | 8.2 | 0.43 |
| B | 0.78 ± 0.04 | 0.84 ± 0.01 | 0.87 ± 0.01 | 1.4 ± 0.4 | 24.8 | 0.33 |
| C | 0.51 ± 0.06 | 0.66 ± 0.02 | 0.75 ± 0.02 | 4.8 ± 1.5 | 31.8 | 0.39 |
| C_lr10 | 0.56 ± 0.07 | 0.74 ± 0.01 | 0.77 ± 0.01 | 2.7 ± 0.5 | 31.8 | 0.41 |
| B_lr0.1 | 0.43 ± 0.04 | 0.82 ± 0.01 | 0.85 ± 0.01 | 4.3 ± 0.5 | 25.1 | 0.36 |
| FIR_mel | 0.78 ± 0.05 | 0.84 ± 0.01 | 0.86 ± 0.01 | 1.3 ± 0.3 | 30.2 | 0.45 |
| FIR_mel_lr0.1 | 0.53 ± 0.07 | 0.81 ± 0.01 | 0.85 ± 0.01 | 3.3 ± 0.5 | 27.8 | 0.35 |
| C_e100 (n = 5) | 0.44 ± 0.07 | 0.65 ± 0.04 | 0.79 ± 0.02 | 14.8 ± 6.2 | 29.0 | 0.36 |
| B_e100 (n = 5) | 0.75 ± 0.07 | 0.84 ± 0.01 | 0.93 ± 0.02 | 4.2 ± 4.3 | 24.1 | 0.28 |

The other configurations are in `summary.json`.

- **No run diverged.** All 185 training-loss curves are finite.
- **Frontend gradient norm** (median; p99/median): B 0.34–0.41; 1.6–1.9.
  C 0.43–0.61; 1.9–2.8. C_lr10 0.52–0.65; 2.1–2.8.
- **100 epochs, final training loss:** B_e100 0.031, against 0.221 at
  25 epochs (overfitting).

**Latency and peak memory** (`perf.json`):

- Batch 64, one fresh subprocess per measurement, 3 interleaved rounds; the
  medians over rounds are shown. The spread across rounds was ≤ 6 %.
- 6 torch threads, `workers = 6`.
- Whole-machine CPU load during the measurement was 0.17–0.38, from other
  processes. The machine was shared.
- **Peak memory** is the increase of the process's peak private commit
  (`GetProcessMemoryInfo`, PeakPagefileUsage) over its value before the
  first of 20 training steps or 20 inference passes. It includes allocator
  caching, the mdDSP plans and the thread pools.
- **Saved tensors** counts the distinct storages autograd keeps for one
  batch, measured with `phase9_experiment.saved_bytes`.

| frontend | train step (fwd / bwd) ms | inference b64 / b1 ms | peak commit increase, train / inference MiB | saved tensors MiB |
|---|---|---|---|---|
| A (mdDSP bank, frozen) | 6.87 (6.39 / 0.27) | 6.30 / 0.69 | 55 / 37 | 0.37 |
| A_conv (the same taps, torch conv1d) | 2.27 (1.69 / 0.33) | 1.51 / 0.17 | 51 / 32 | 0.37 |
| B (Conv1d) | 23.05 (5.49 / 17.05) | 3.55 / 0.12 | 192 / 76 | 17.09 |
| C (mdDSP bank, trained) | 29.47 (7.93 / 21.15) | 6.32 / 0.69 | 267 / 41 | 17.12 |
| FIR_random (mdDSP `LearnableFIR`) | 27.04 (6.78 / 19.77) | 6.13 / 0.58 | 267 / 38 | 17.08 |

- A_conv gives bit-for-bit the same accuracies as A (§3.2). With fixed taps,
  `torch.nn.functional.conv1d` is 4.2× faster than the mdDSP operator for
  inference at batch 64 on this machine.
- C's training step is 1.28× B's.
- C's peak training commit is 1.39× B's, with the same saved-tensor bytes.
  The difference is transient memory in the backward pass, consistent with
  the 16× broadcast copy that §8 describes.

## 4. Why the centres do not converge (C, mel initialisation)

Data: `analysis.json`, and `runs.jsonl` fields `bank_trajectory`,
`bank_grad_stats` and `landscape`. Frequency responses before and after
training for seed 0 of every configuration (|H|² in dB, 10 Hz grid, 16
filters): `responses.jsonl`. No PNG was made; matplotlib is not installed.

**1. Outcome.** Classes with a filter centre within 60 Hz, initial → final,
per seed:

| config | classes within 60 Hz | mean class-centre distance (Hz) |
|---|---|---|
| C (1×) | 4 → 4, 3, 2, 4, 3, 3, 4, 3, 3, 4 | 51 → 79 ± 13 |
| C_lr0.1 | 4 → 2–3 | 51 → 78 ± 3 |
| C_lr10 | 4 → 6 in all 10 seeds | 51 → 14 ± 3 |
| C_linear | 3 → 4–6 | 62 → 34 ± 7 |
| C_random | 4 → 5–6 | 109 → 42 ± 26 |
| C_e100 (100 epochs, 1×) | 4 → 2–4 | 51 → 89 ± 34 |

A longer schedule at 1× does not fix it. With mel initialisation at 1×, the
centres move **away** from the class bands on average.

**2. Not saturation of the class-relevant filters.**
- Only 2 of 16 filters have s′(α) < 0.05 at initialisation: the 187 and
  283 Hz filters, far from any class band.
- The filters near class bands have s′(α) between 0.11 and 0.25. The
  maximum is 0.25.
- β is saturated at initialisation only for the two edge filters
  (fit = 0.95).

**3. Not vanishing gradients.**
- The median |∂L/∂α| per step *rises* during training: 0.022 (epoch 1),
  0.058 (epoch 5), 0.082 (epoch 25).
- Per Hz of centre (through the α path): 4.1·10⁻⁵ → 1.6·10⁻⁴ per Hz.
- Under Adam the step does not scale with the gradient's magnitude anyway.

**4. The gradient becomes noise-dominated.**
- The sign consistency |Σg| / Σ|g| over an epoch, median over filters, falls
  for α from 0.75 (epoch 1) to 0.09 (epoch 25).
- For β it falls from 0.52 to 0.27.
- Adam therefore makes a slow random walk. The median centre movement is
  51 Hz, about 8 % of the bound Adam allows: lr · (f_max − f_min − 2δ) ·
  max s′ per step.

**5. Local minima from co-adaptation.**
- Each class's nearest filter was moved over the class centre ±300 Hz, with
  the rest of the trained model fixed; seeds 0–2 of C, C_lr10 and C_e100 were
  measured.
- For C, the training loss varies by 0.02–0.50 over that range. Its minimum
  is at the filter's current position, often 100–220 Hz off the class
  centre. Moving the filter onto the class centre *raises* the loss by up to
  0.07 for C and 0.28 for C_e100.
- In this coupled optimum, the backbone has adapted to the filters where they
  are, including filters that sit on the flank of a class band. Optimising
  the centre alone cannot leave it.
- With 10× the learning rate, the centres reach the class bands in the first
  epochs, before the backbone settles. In 16 of 18 class/seed cases they then
  sit at landscape minima 0–25 Hz from the class centre; the other two are at
  75 and 300 Hz.

**6. The bandwidth constraint binds at 10×.**
- With C_lr10, 79 % of the β logits end saturated at the lower end: the
  bandwidth reaches the floor 2δ = 123 Hz.
- The median bandwidth is 0.37–0.50 × the initial value, and the gains spread
  to 0.94–2.15.
- At 1×, the bandwidths shrink only to 0.82–0.95 × and the gains stay in
  0.98–1.13.

**7. Sensitivity to initialisation.** Training is worth more the worse the
starting bank is placed (paired difference, trained minus frozen, at 0 dB):

| initialisation | trained − frozen |
|---|---|
| random | +0.068 |
| mel | +0.064 |
| linear | +0.034 |
| oracle | −0.023 |

From the oracle bank, training at 1× slightly *hurts*: −0.023 ± 0.004 at
0 dB.

## 5. Ablations: attribution of the high-noise behaviour

| candidate cause | test | result |
|---|---|---|
| **filter structure / placement** | frozen banks with different centres | Strong effect. The frozen oracle bank beats frozen mel at every SNR (+0.119 at 0 dB, +0.191 at −10, +0.438 at −15). The frozen linear bank beats mel at −15 dB (+0.302). The mel bank's wide high-frequency filters (up to 783 Hz) are the weak point. At −15 dB the frozen narrow or linear banks are the only robust models (0.64–0.78). |
| **constraints** (parametrised band-pass vs free taps) | FIR_mel vs C (same initial taps); FIR_mel_lr0.1 | Not needed for robustness. FIR_mel_lr0.1 is above C at every SNR, including −10 dB (+0.193 ± 0.051) and −15 dB (+0.176 ± 0.080). At 1×, FIR_mel collapses at −10 dB like B (0.596 ± 0.131), but at 0.1× it does not (0.845). |
| **actual parameter learning** | C − A paired, per initialisation | A real but modest gain: +0.064 ± 0.013 at 0 dB, +0.030 ± 0.025 at −10 dB, not significant at −15 dB. It does not come from centres moving onto the class bands (§4). Learning at 10× gains more (+0.135 at −10 dB over C). |
| **model size** | FIR_random / FIR_mel (1040 parameters) vs B (1040) vs C (48) | Not the cause. The same 1040 parameters are robust at −10 dB (FIR_mel_lr0.1 0.845, B_lr0.1 0.807) or collapse (B 0.382), depending on the learning rate. FIR_random ≈ B at every SNR, so the mdDSP operator itself does not matter either. |
| **optimisation** (frontend learning rate, schedule) | B_lr0.1/10, C_lr0.1/10, FIR_mel_lr0.1, `_e100` | The dominant factor at −10 dB. B_lr0.1 − B = +0.425 ± 0.073 at −10 dB for −0.015 at 0 dB. Longer training (100 epochs) raises 0 dB accuracy for B and C (+0.06 / +0.05) and makes −10 dB unstable for C too: C_e100 0.562 ± 0.173, with C_lr10_e100 per seed ranging 0.36–0.70. |

**Mechanism of the −10 dB collapse** (`shift.json`; seeds 0–2, models
retrained deterministically):

- Per channel, the mean log-energy feature moves by 1.5–2.0 × its 0 dB
  spread from 0 to −10 dB, for every frontend.
- Subtracting that mean shift before the backbone is a diagnostic only, since
  it uses test-set statistics. It restores:

  | model | −10 dB | after recentring |
  |---|---|---|
  | B | 0.20–0.48 | 0.84–0.85 |
  | FIR_mel | 0.38–0.48 | 0.84–0.87 |

  For the banks it does not help: A 0.49–0.69, C 0.62–0.76.
- For the free frontends, the drop is therefore a **level miscalibration of a
  backbone trained at a single noise level**. The information needed is
  still present.
- For the mel bank, part of it is lost: wide passbands let in noise.
- The same miscalibration appears with perfect oracle features (the
  logistic-regression probe, §2.2).
- Why a smaller frontend learning rate avoids it is **not identified** here.

**Negative results**, stated plainly:

1. Training the bank (C) does not make the centres converge to the class
   bands at the original learning rate, even with 4× more epochs.
2. Training the bank does not help at −15 dB: C − A = −0.028 ± 0.065.
3. Starting from a well-placed (oracle) bank, training at 1× slightly
   reduces accuracy.
4. No configuration of the constrained bank reaches B's 0 dB accuracy. The
   best is C_lr10_e100 at 0.826 ± 0.029 against B's 0.871.
5. The constrained bank is not more robust than an unconstrained FIR trained
   with a smaller frontend learning rate.

## 6. Status of the differentiable DSP work §8 claims

| §8 claim | status | numbers here |
|---|---|---|
| B is clearly best at the training noise level; converges in 1–2 epochs | **holds** | B − C = +0.118 ± 0.010 at 0 dB; epochs to 90 % 1.4 ± 0.4 |
| B's kernels peak at the class bands | **holds** | 6 of 6 classes within 60 Hz in all 10 seeds |
| B collapses at −10 dB (0.34 ± 0.11); the fixed and constrained banks hold (0.62, 0.65) | **holds as a measurement** | B 0.382 ± 0.072; A 0.622 ± 0.029; C 0.652 ± 0.047. **The cause is the frontend learning rate and calibration, not the lack of constraints** (§5). |
| C is above A at every noise level | **holds for 0, −5 and −10 dB** (at −10 dB only barely) | +0.064 / +0.071 / +0.030 ± 0.025. Not at −15 dB: −0.028 ± 0.065. |
| "The constraints trade in-distribution accuracy for robustness and parameter count on this task" | **not supported** | The unconstrained FIR_mel_lr0.1 has both: 0.854 at 0 dB and 0.845 at −10 dB. The trade-off seen in §8 is an artefact of one shared learning rate. |
| The constrained filters did not move to the class bands within 25 epochs; whether another learning rate or schedule changes this was not tested | **holds; now tested** | A 10× frontend learning rate → 6 of 6 classes within 60 Hz in every seed; 100 epochs at 1× → no. Cause: co-adapted local minima and noise-dominated centre gradients, not saturation (§4). |
| C's gain over A is not explained by centres moving onto the class bands | **holds** | The centres move away on average (51 → 79 Hz) while accuracy rises |
| C costs the most per step: 1.3× B, with the same saved memory (17.1 MiB) | **holds** (6 threads) | 29.5 vs 23.1 ms (1.28×); saved 17.12 vs 17.09 MiB; peak training commit 267 vs 192 MiB |
| No divergence; C's gradient norms vary somewhat more (p99/median up to 2.8 vs 1.9) | **holds** | 185 of 185 runs finite; C 1.9–2.75, B 1.62–1.93 |

The absolute step times in §8 (A 6.1, B 15.9, C 20.2 ms) were measured with
12 threads and `workers = -1`. They are not comparable with the 6-thread
figures here.

## 7. Limitations

- **One synthetic task, one backbone, one optimiser family.** The
  conclusions concern this task's structure: tone plus a sinusoidal distractor,
  white noise, a log-energy backbone trained at one SNR. They are not a
  general statement about constrained frontends.
- **Seed counts.** 10 seeds for the 25-epoch configurations and 5 for the
  100-epoch ones. Several −10 and −15 dB distributions are bimodal across
  seeds, so their t-intervals are approximate.
- **Learning-rate grid.** Only 0.1×, 1× and 10× were tried; no schedule or
  weight decay was varied. Training with noise augmentation or several SNRs,
  which would address the calibration failure directly, was not run.
- **Feature recentring.** The recentring diagnostic uses test-set statistics.
  It shows whether information is present, and it is not a valid method.
- **Landscape.** The sweep moves one filter at a time with everything else
  fixed. It does not describe the joint landscape.
- **Timing and memory.** Measured on a shared machine, at whole-machine CPU
  load 0.17–0.38 during the measurements and 0.26–0.79 during training.
  Peak commit includes allocator caching. The CUDA paths were not measured.
- **Raw data size.** `runs.jsonl` is 15.7 MB: per-epoch trajectories,
  gradient statistics and landscapes for every run.
- **Novelty.** Claims of scientific novelty, for example about learnable
  constrained filter banks or their robustness, would require a separate
  literature review. None was done here.

## 8. Reproduction

From the repository root, in Git Bash. The full set took about 75 min of wall
time here.

Library version used: every run imported `build/msvc-release/python`
(`mddsp/torch/nn.py`, `filters.py` and the `.pyd` dated 2026-12-16 20:51).
- `python/mddsp/torch/nn.py` in the source tree was edited at 22:04 by
  parallel work. The edit adds integer validation of `num_taps`/`channels`
  and reworded docstrings.
- The runs did not load it.
- Rerunning against a rebuilt tree should give the same numbers if those
  edits change no arithmetic. That was not checked.

```bash
export PYTHONPATH=<repo>/build/msvc-release/python
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/x64:$PATH"
PY=.venv/Scripts/python.exe
S=benchmarks/python/phase9_research.py
# train skips (config, seed) pairs already in runs.jsonl:
# move docs/performance/data/phase9_research/ away to start from scratch
$PY $S verify                                   # generator equality, determinism -> verify.json
$PY $S probe --seeds 0-4                        # trivial-feature probes -> probe.json
$PY $S train --configs A,B,C,A_conv,A_linear,C_linear,A_random,C_random,A_oracle,C_oracle,C_lr0.1,C_lr10,B_lr0.1,B_lr10,FIR_random,FIR_mel --seeds 0-9
$PY $S train --configs C_e100,C_lr10_e100,B_e100 --seeds 0-4
$PY $S train --configs FIR_mel_lr0.1 --seeds 0-9
$PY $S shift --configs A,A_linear,B,B_lr0.1,C,C_lr10,FIR_mel --seeds 0-2   # -> shift.json
$PY $S perf --configs A,A_conv,B,C,FIR_random --rounds 3                   # -> perf.json
$PY $S summarize                                # -> summary.json, runs_summary.csv
$PY $S analyze                                  # -> analysis.json
```

Files in `docs/performance/data/phase9_research/`:

| file | contents |
|---|---|
| `runs.jsonl` | one record per run (config, seed) |
| `responses.jsonl` | frequency responses, seed 0 |
| `summary.json` | aggregates, paired differences, reproduction versus the differentiable DSP work JSON, compute time |
| `runs_summary.csv` | per-seed table |
| `analysis.json` | frontend and bank diagnostics |
| `probe.json` | trivial-feature probes |
| `shift.json` | feature-shift diagnostic |
| `perf.json` | latency and peak memory |
| `verify.json` | generator equality and determinism checks |

Compute used:

| part | wall time |
|---|---|
| 185 training runs | 62.5 min (`summary.json` → `compute`) |
| shift retraining (21 runs) | about 10 min |
| perf | about 2 min |
| probes and verification | under 1 min |
| **total** | **about 75 min** |
