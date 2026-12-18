# Adaptive filters, Kalman filter, Wiener filter and linear prediction

## 1. Problem

An FIR filter $y_n = w^Tx_n$, $x_n = (x_n, \dots, x_{n-K+1})$, should track a
desired signal $d_n$ whose relation to $x$ is unknown or changing: an echo
path, the coupling of a noise source into a microphone, a channel. The
optimum for stationary signals is the Wiener solution of the normal equations
$Rw = p$, with $R = E[x_nx_n^T]$ and $p = E[d_nx_n]$. Adaptive algorithms
approach it from data, sample by sample.

## 2. LMS, NLMS, RLS

**LMS** (Widrow & Hoff 1960) descends the instantaneous squared error:
$e_n = d_n - w^Tx_n$, $w \leftarrow w + \mu e_nx_n$. It costs $2K$ operations
per sample and converges in the mean for $0 < \mu < 2/\lambda_\max(R)$. In
practice $\mu < 2/(K\sigma_x^2)$ suffices, since $\lambda_\max \le \mathrm{tr}R = K\sigma_x^2$.
Convergence slows with the eigenvalue spread of $R$.

**NLMS** normalises the step by the input energy:
$w \leftarrow w + \mu e_nx_n/(\varepsilon + \|x_n\|^2)$. It is stable for
$0 < \mu < 2$ whatever the input power, which makes it the standard choice
for echo cancellation. $\|x_n\|^2$ is recomputed at each step (it costs the
same order as the update) rather than updated incrementally, so it cannot
drift.

**RLS** minimises $\sum_m\lambda^{n-m}e_m^2$ exactly at every step by
propagating $P = R_\lambda^{-1}$ with the matrix inversion lemma:
$\pi = Px$, $g = \pi/(\lambda + x^T\pi)$, $w \leftarrow w + ge$,
$P \leftarrow (P - g\pi^T)/\lambda$. Convergence is fast (about $2K$
samples) and independent of the eigenvalue spread, at $O(K^2)$ per sample.
$P$ is updated on its upper triangle and mirrored, so it stays exactly
symmetric; asymmetry from rounding is a known cause of RLS divergence. The
initialisation $P = I/\delta$ adds a regularisation $\delta\|w\|^2$ to the
cost; its bias, about $\delta/(n\sigma_x^2)$, is visible in the tests.
With forgetting the regularisation decays as $\lambda^n$, and the bias is
about $\delta\lambda^n(1-\lambda)/\sigma_x^2$.

**Estimator windup.** With $\lambda < 1$, $P$ is divided by $\lambda$ at
every step, so in directions the input does not excite (silence, a pure
tone) it grows as $\lambda^{-n}$ until it overflows. The implementation is
therefore not exact RLS in every case: after each update the trace of $P$
is bounded by

$$\operatorname{tr} P \le \frac{10^6\,K}{\min(\delta,\ E_{\text{peak}})},\qquad
E_n = \lambda E_{n-1} + x_n^2,\quad E_{\text{peak}} = \max_{m\le n} E_m,$$

($\delta$ alone before the first non-zero sample; never more than
$\sqrt{\text{max}_T}/K$), and $P$ is scaled down to the bound when an
update exceeds it. In steady state $\operatorname{tr}P \approx K/E_n$, so
for a stationary input of any level the bound stays a factor $10^6$ above
the trace and the result is bit-identical to the textbook recursion (tested
at input RMS 1, $10^{-6}$ and $10^{-8}$). The bound acts only when $E_n$ falls
below $\min(\delta, E_{\text{peak}})/10^6$: excitation missing for about
$14/(1-\lambda)$ samples, or an input more than 60 dB below both $\delta$
and its loudest stretch. Until the architecture review audit (H3) the bound was
$10^6K/\delta$ alone, which stopped convergence for quiet inputs.

**Applications.** *Echo cancellation*: $x$ is the far-end signal sent to the
loudspeaker and $d$ the microphone; $w$ learns the echo path, and
$e = d - y$ is the near-end signal without echo. The test reaches more than
30 dB echo-return-loss enhancement on a 128-tap path. *Noise cancellation*:
$x$ is a reference pick-up of the noise and $d$ the primary signal plus
filtered noise; $e$ is the cleaned signal. Double-talk detection and
frequency-domain block algorithms, needed for long echo paths in real
products, are not implemented.

## 3. Kalman filter

For $x_k = Fx_{k-1} + w_k$, $z_k = Hx_k + v_k$ with Gaussian noises of
covariances $Q$ and $R$, the Kalman filter is the minimum-variance linear
estimator:

- predict: $x \leftarrow Fx$, $P \leftarrow FPF^T + Q$;
- update: $S = HPH^T + R$, $K = PH^TS^{-1}$, $x \leftarrow x + K(z - Hx)$,
  $P \leftarrow (I - KH)P(I - KH)^T + KRK^T$.

The last line is the Joseph form. It is algebraically equal to
$(I - KH)P$, but stays symmetric positive semi-definite under rounding and
even for a suboptimal $K$. $S^{-1}$ is applied through a Cholesky solve.
Consistency check used in the tests: the innovations $z - Hx$ have variance
$S$ (measured ratio within 10 % over 4000 steps), and the estimate's error is
far below the measurement noise.

## 4. Wiener filter and linear prediction

With biased correlation estimates
$r_k = \frac1N\sum_n x_{n+k}x_n$ (which make $R$ positive semi-definite) and
$p_k = \frac1N\sum_n d_{n+k}x_n$, $R$ is symmetric Toeplitz. The Levinson
recursion (Golub & Van Loan, Algorithm 4.7.3) solves $Rw = p$ in $O(K^2)$
instead of $O(K^3)$, by growing the solution one order at a time. It uses the
solution of the Yule–Walker system of the previous order. Results agree with
`scipy.linalg.solve_toeplitz` to $10^{-12}$.

**Linear prediction** is the special case $d_n = x_{n+1}$: the
Levinson–Durbin recursion
$k_i = -\left(r_i + \sum_{j<i}a_jr_{i-j}\right)/E_{i-1}$,
$a_j \leftarrow a_j + k_ia_{i-j}$, $E_i = (1 - k_i^2)E_{i-1}$ yields the
prediction-error filter $A(z) = 1 + \sum a_jz^{-j}$, the reflection
coefficients $k_i$ ($|k_i| < 1$ for a positive definite $R$, i.e. $A(z)$ is
minimum phase) and the prediction-error power. The test recovers an AR(2)
model from 200000 samples within the statistical error.

## References

- B. Widrow, M. E. Hoff, "Adaptive switching circuits," *IRE WESCON Convention Record* 4 (1960) 96–104.
- S. Haykin, *Adaptive Filter Theory*, 5th ed., Pearson (2014).
- R. E. Kalman, "A new approach to linear filtering and prediction problems," *J. Basic Eng.* 82(1) (1960) 35–45.
- R. S. Bucy, P. D. Joseph, *Filtering for Stochastic Processes with Applications to Guidance*, Wiley (1968).
- N. Levinson, "The Wiener RMS error criterion in filter design and prediction," *J. Math. Phys.* 25 (1947) 261–278.
- J. Durbin, "The fitting of time-series models," *Rev. Int. Stat. Inst.* 28(3) (1960) 233–244.
- G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins (2013), §4.7.
