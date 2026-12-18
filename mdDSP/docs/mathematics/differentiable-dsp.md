# Differentiable DSP: forward operators, adjoints and gradients

This page derives the backward passes of the differentiable mdDSP operators
(the differentiable DSP work). Every backward is a vector-Jacobian product (VJP) computed with an
existing mdDSP transform. No Jacobian matrix is ever formed. The
implementation is in `python/mddsp/torch/` and the tests are in
`tests/python/test_torch_autograd.py`.

## 1. Conventions

**Inner products.** For complex vectors $\langle u, v\rangle = \sum_i
\overline{u_i}\, v_i$; for real vectors this is the usual dot product. The
adjoint $A^*$ of a linear map $A$ satisfies $\langle A x, y\rangle = \langle
x, A^* y\rangle$. For a matrix, $A^* = A^H$.

**Gradients of a real loss.** PyTorch represents the gradient of a real loss
$\mathcal L$ with respect to a complex tensor $z$ as the conjugate Wirtinger
derivative scaled by two,

$$\nabla_z \mathcal L = \frac{\partial \mathcal L}{\partial \operatorname{Re} z}
 + i\,\frac{\partial \mathcal L}{\partial \operatorname{Im} z}
 = 2\,\frac{\partial \mathcal L}{\partial \bar z}.$$

With this convention, the VJP of a map that is linear over $\mathbb C$,
$y = A x$, is

$$\nabla_x \mathcal L = A^H \nabla_y \mathcal L .$$

A map that is linear only over $\mathbb R$ (for example, one that takes real
parts or reads only the real part of some inputs) is treated as a real-linear
map between real vector spaces, $\mathbb C^m \cong \mathbb R^{2m}$, with
inner product $\operatorname{Re}\langle u, v\rangle$. Its VJP is the adjoint
with respect to that inner product. For a real input to a complex-linear
map, $\nabla_x \mathcal L = \operatorname{Re}(A^H \nabla_y \mathcal L)$.

**JVPs.** (Derived for reference; not implemented: the operators are
reverse-mode only and raise for forward-mode tangents, see the PyTorch
guide. The functorch transforms `torch.func.grad`, `vjp` and `jacrev` also
raise, inside PyTorch 2.11, because its generated `autograd.Function` for
custom operators does not support them; use `torch.autograd.grad` or
`.backward()`.) Every operator below is linear in each argument separately. Its
JVP is the operator itself applied to the tangent. For FIR filtering and the
STFT, which are bilinear in (signal, coefficients), the JVP is the sum of
the two partial applications (§6, §4).

**Notation.** $F$ is the $N$-point DFT matrix, $F_{kn} = e^{-2\pi i kn/N}$.
mdDSP's normalisation modes scale the forward and inverse transforms as
follows:

| mode | forward | inverse |
|---|---|---|
| `backward` | $F$ | $\frac1N F^H$ |
| `ortho` | $\frac{1}{\sqrt N} F$ | $\frac{1}{\sqrt N} F^H$ |
| `forward` | $\frac1N F$ | $F^H$ |

Let $\sigma$ swap `backward` ↔ `forward` and fix `ortho`.

## 2. Complex FFT and IFFT

**Forward.** $y = \mathrm{fft}_m(x) = s_m F x$, with $s_m \in \{1, N^{-1/2},
N^{-1}\}$.

**Adjoint.** $(s_m F)^H = s_m F^H$. Comparing with the inverse column of the
table, $s_m F^H$ is exactly $\mathrm{ifft}_{\sigma(m)}$:

$$\boxed{\ \nabla_x \mathcal L = \mathrm{ifft}_{\sigma(m)}(\nabla_y \mathcal L),\qquad
\nabla_y\text{ of } \mathrm{ifft}_m = \mathrm{fft}_{\sigma(m)}(\nabla_x \mathcal L).\ }$$

**Real input.** A real input to `fft` is promoted to complex, so the
gradient is $\operatorname{Re}\,\mathrm{ifft}_{\sigma(m)}(g)$.

**Cost and stability.** The backward pass is one transform of the same
length: $O(N\log N)$, the same plan and the same kernel, on the CPU or, for
powers of two, on CUDA. Its rounding error has the same bound as the
forward pass (Higham, Thm 24.2). The operator is linear, so the backward
pass is itself differentiable: the second derivative is again an FFT.

## 3. Real FFT and inverse real FFT

### 3.1 RFFT

**Forward.** $y = R x$ with $R = s_m F_{0:M}$, the first $M = \lfloor N/2\rfloor
+ 1$ rows of $s_m F$. The input $x$ is real.

**VJP.** For $g = \nabla_y\mathcal L \in \mathbb C^M$,

$$\nabla_x \mathcal L = \operatorname{Re}(R^H g) = s_m \operatorname{Re}(F^H \tilde g),$$

where $\tilde g$ is $g$ padded with zeros to length $N$. Using
$\overline{F^H v} = F^H J\bar v$, with $(J\bar v)_k = \overline{v_{(-k) \bmod N}}$,

$$\operatorname{Re}(F^H\tilde g) = \tfrac12 F^H h, \qquad
h_k = \tilde g_k + \overline{\tilde g_{(-k)\bmod N}} .$$

The vector $h$ is Hermitian:

- for $0<k<N/2$, $h_k = g_k$;
- for $N/2 < k < N$, $h_k = \overline{g_{N-k}}$;
- at DC, $h_0 = 2\operatorname{Re} g_0$;
- for even $N$, at Nyquist, $h_{N/2} = 2\operatorname{Re} g_{N/2}$.

So $h$ is the Hermitian extension used by the inverse real FFT, applied to
$g'$, where $g'$ is $g$ with the DC bin doubled, and the Nyquist bin
doubled when $N$ is even. The inverse real FFT reads only the real parts of
those two bins, exactly as $h_0$ and $h_{N/2}$ require. Hence

$$\boxed{\ \nabla_x\mathcal L = \tfrac12\,\mathrm{irfft}_{\sigma(m)}(g',\,N).\ }$$

The one-sided weighting is the doubling at DC and Nyquist. Odd lengths have
no Nyquist bin and only the DC bin is doubled.

### 3.2 IRFFT

**Forward.** $x = \mathrm{irfft}_m(z, N) = t_m F^H E(z)$, with $t_m$ the
inverse scale of the table. $E$ is the Hermitian extension. It uses only
$\operatorname{Re} z_0$ and, for even $N$, $\operatorname{Re} z_{N/2}$.
Before $E$ is applied, the input is cropped or zero-padded to $M$ bins
(NumPy semantics).

$E$ is only real-linear. Writing out sample $n$,

$$x_n = t_m\Big[\operatorname{Re} z_0 + 2\!\!\sum_{0<k<N/2}\!\! \operatorname{Re}\big(z_k e^{2\pi i kn/N}\big)
 + [N\text{ even}]\,(-1)^n \operatorname{Re} z_{N/2}\Big].$$

**VJP.** Differentiating with respect to $\operatorname{Re} z_k$ and
$\operatorname{Im} z_k$ and combining them as in §1, for a real gradient
$g = \nabla_x \mathcal L$:

$$\nabla_{z_k}\mathcal L = c_k\, t_m \sum_n g_n e^{-2\pi i kn/N},\qquad
c_k = \begin{cases}1 & k=0 \text{ or } k=N/2\\ 2 & \text{otherwise}\end{cases}$$

$$\boxed{\ \nabla_z\mathcal L = c \odot \mathrm{rfft}_{\sigma(m)}(g),\ }$$

**Boundary bins.** At DC and at an even Nyquist the gradient is real,
because those imaginary parts do not influence the output. Bins dropped by
cropping receive zero gradient; padded bins do not exist in the input.

**Cost.** One real FFT of length $N$ in each direction. These are the same
`RealFftPlan` kernels as the forward pass, now batch-parallel (differentiable DSP report §5).

## 4. STFT

mdDSP's STFT has no padding and no centring. For a window $w \in \mathbb
R^N$ and hop $H$, frame $t$ covers samples $tH \ldots tH+N-1$, with $T = 1 +
\lfloor (L-N)/H \rfloor$ frames:

$$Y_{t,k} = \sum_{n=0}^{N-1} w_n\, x_{tH+n}\, e^{-2\pi i kn/N}
= \mathrm{rfft}_{\text{backward}}(w \odot P_t x)_k ,$$

where $P_t$ extracts frame $t$.

**VJP.** Let $G_t = \nabla_{Y_{t,\cdot}}\mathcal L$ and $r_t =
\tfrac12\mathrm{irfft}_{\text{forward}}(G_t', N)$, the real-FFT adjoint of
§3.1. Then

$$\boxed{\ \nabla_x\mathcal L = \sum_t P_t^{\top}(w\odot r_t),\qquad
\nabla_w\mathcal L = \sum_t r_t \odot P_t x .\ }$$

**Overlap-add.** $P_t^\top$ is the overlap-add: frame $t$ is added at offset
$tH$.

**Boundaries.** Samples after the last complete frame, the
$(L-N) \bmod H$ trailing samples, receive zero gradient, matching their
absence from the output.

**Padding and centring.** These are not part of the operator. Centring
(as in `torch.stft(center=True)`) is a zero-padding $x \mapsto
[0_{N/2}, x, 0_{N/2}]$, whose adjoint is cropping. Compose
`torch.nn.functional.pad` with `mddsp.torch.stft`; PyTorch differentiates
the padding.

**JVP:** $\dot Y = \mathrm{stft}(\dot x; w) + \mathrm{stft}(x; \dot w)$.

**Cost.** $T$ inverse real FFTs, $TN$ multiply-adds for the window and
$TN$ additions for the overlap-add, the same order as the forward pass.

## 5. ISTFT (least-squares overlap-add)

**Forward.**

$$x_m = \frac{\sum_t w_{m-tH}\, u_{t,m-tH}}{D_m},\qquad u_t = \mathrm{irfft}_{\text{backward}}(Z_t, N),\qquad
D_m = \sum_t w_{m-tH}^2 ,$$

with $x_m = 0$ where $D_m \le \tau\max_m D_m$, $\tau = 10^{-10}$
(`mddsp::nola_threshold`): there the least-squares inverse divides by a
window tail and amplifies any modification of the STFT by up to $1/w$, so
such samples are treated as not covered. The forward is then constant (zero)
there, and its derivative is zero. Indices outside $[0,N)$ contribute
nothing.

**VJP with respect to $Z$.** For a real gradient $g$, let $q_m = g_m/D_m$
where $D_m > \tau\max D$, and $q_m = 0$ elsewhere (the same mask as the
forward; until the numerical accuracy review the backward used $D_m > 0$ and returned gradients
for samples the forward sets to zero). Then

$$\boxed{\ \nabla_{Z_t}\mathcal L = c\odot\mathrm{rfft}_{\text{forward}}\big(w\odot P_t q\big).\ }$$

**Window gradient.** This is not provided. $D$ depends on $w$ as well, and
mdDSP has no use for a learnable synthesis window. Passing a window that
requires grad raises an error instead of dropping the gradient.

**Numerical stability.** The sensitivity of $x_m$ to frame $t$ is
proportional to $w_{m-tH}/D_m$.

- Where several frames overlap (for example a periodic Hann window with
  $H\le N/2$), $D_m$ is bounded below. With $H = N/4$, $D_m = 1.5$ in the
  interior, and the gradients are well scaled.
- In the first and last $N-H$ samples, fewer frames cover $m$, and $D_m$
  can be as small as $w_{\min}^2$ over the nonzero window samples. A
  single frame covering $m$ gives a factor $w_{m-tH}/D_m = 1/w_{m-tH}$,
  which is $1/\sin^2(\pi/512) \approx 2.7\times 10^{4}$ for the first nonzero sample of a
  512-point periodic Hann window.
- This is a property of the least-squares inverse, not a rounding problem.
  The forward pass divides by the same $D_m$.
- The test suite measures it. Users who train through `istft` should crop
  the edge samples from the loss, or use windows whose squared overlap-sum
  has no small values; `satisfies_nola` checks that the sum is positive.

## 6. FIR filtering

**Forward.** This is causal FIR filtering with zero initial state; the
output has the input's length $L$:

$$y_n = \sum_{k=0}^{M-1} h_k\, x_{n-k},\qquad x_{j}=0 \text{ for } j<0 .$$

**VJP with respect to the input.**

$$\nabla_{x_j}\mathcal L = \sum_{k=0}^{M-1} h_k\, g_{j+k}\quad (j+k \le L-1).$$

This is the time-reversed filter: with $\mathcal R$ the reversal of a
length-$L$ signal,

$$\boxed{\ \nabla_x\mathcal L = \mathcal R\, \mathrm{fir}(h, \mathcal R g).\ }$$

So the input gradient uses the same FIR kernel and the same planner as the
forward pass.

**VJP with respect to the coefficients.**

$$\boxed{\ \nabla_{h_k}\mathcal L = \sum_{n=k}^{L-1} g_n\, x_{n-k},\qquad k = 0,\ldots,M-1 .\ }$$

This is the cross-correlation of $g$ and $x$ at the first $M$ lags. It is
summed over every signal that shares $h$:

- shared coefficients: all batch rows and channels;
- channel-specific coefficients $h^{(c)}$: the batch rows of channel $c$.

**Cost.** For the coefficient gradient:

- the direct sum costs $L M$ multiply-adds per row, accumulated in double
  for float32 data (`rows_fir_tap_grad`);
- through the FFT it costs $O(L' \log L')$ per row, with $L' \ge L+M-1$,
  plus a length-$M$ crop.

The choice between the two was measured in the differentiable DSP report and
re-measured in the performance validation: the FFT is used from 16 taps with one thread;
with several threads from 64 taps when at least 4 signal rows share the
work, else from 16 (`_tap_grad_threshold` in
`python/mddsp/torch/filters.py`). The input gradient costs the same as
the forward pass, $LM$.

**Bilinear JVP:** $\dot y = \mathrm{fir}(\dot h, x) + \mathrm{fir}(h, \dot x)$.

**Higher order.** The coefficient-gradient kernel is itself bilinear in
$(g, x)$, and its VJPs are FIR filters again:

$$\nabla_g = \mathrm{fir}(v, x), \qquad \nabla_x = \mathcal R\,\mathrm{fir}(v, \mathcal R g),$$

where $v$ is the incoming gradient. So second derivatives use the same
kernels.

## 7. Full, same and valid convolution

`convolve(a, b, mode)` with a 1-D kernel $b$ of length $M$ is the full
convolution $c = a * b$, of length $L+M-1$, followed by a crop $C_{\text{mode}}$.

**VJP.** Let $\tilde g = C^\top_{\text{mode}} g$ be the gradient embedded at
its offset in a zero vector of length $L+M-1$. Then

$$\nabla_a\mathcal L = \mathrm{correlate}(\tilde g, b)_{\text{valid}},\qquad
\nabla_{b_k}\mathcal L = \sum_{\text{rows}}\sum_n \tilde g_n\, a_{n-k}.$$

The second expression is the coefficient-gradient kernel of §6, with
$\tilde g$ longer than $a$.

**Correlation.** `correlate(a, b)` equals `convolve(a, reverse(b))`, so its
gradients are those of §7 with $b$ reversed, and with the coefficient
gradient reversed back.

## 8. Constrained learnable filters

The filter layers in `mddsp.torch.nn` learn physically meaningful
parameters. The taps are computed from these parameters with PyTorch
operations (so PyTorch differentiates the design), and the filtering uses
the differentiable FIR operator of §6.

**Windowed-sinc design.** The taps are those of mdDSP's `firwin`, for an
odd length $M$ with centre $c=(M-1)/2$ and a symmetric window $v$:

$$h^{\text{lp}}_n(f_c) = 2\tilde f_c\,\mathrm{sinc}\!\big(2\tilde f_c (n-c)\big)\, v_n \,\Big/ \sum_n 2\tilde f_c\,\mathrm{sinc}(\cdot)\, v_n,\qquad \tilde f_c = f_c/f_s .$$

The test suite checks the taps against `firwin`. Normalising the DC gain to
one is part of the definition. The derivative of the unnormalised taps is

$$\frac{\partial}{\partial \tilde f_c}\big[2\tilde f_c\,\mathrm{sinc}(2\tilde f_c m)\big]
= 2\cos(2\pi \tilde f_c m),$$

which is bounded and smooth in $\tilde f_c$.

**Band-pass.** The band-pass filter is the difference of two low-passes,
$h^{\text{lp}}(f_2) - h^{\text{lp}}(f_1)$ before normalisation, normalised
to unit gain at the centre frequency $f_0 = (f_1+f_2)/2$. The gain is
evaluated by the DTFT at $f_0$, which is differentiable.

**Parametrisations.** These keep every parameter inside its valid domain by
construction, so no projection or clamping is needed.

Let $[f_{\min}, f_{\max}]$ be the admissible band, with $0 < f_{\min} <
f_{\max} < f_s/2$. By default $f_{\min} = f_s/M$, about one frequency
resolution cell, and $f_{\max} = 0.49\,f_s$.

- **Cutoff (low-pass).** $f_c = f_{\min} + (f_{\max}-f_{\min})\,s(\theta)$,
  where $s$ is the logistic sigmoid. It is smooth with a bounded derivative
  $\le \tfrac14(f_{\max}-f_{\min})$. Unlike clamping it never returns a
  zero gradient inside the domain. It saturates near the limits, which is
  the intended behaviour: the gradient vanishes as the cutoff approaches
  Nyquist.
- **Centre and bandwidth (band-pass).** With a bandwidth floor $\delta =
  f_s/(2M)$, half a resolution cell of the window design, and
  $\ell = f_{\min}+\delta$, $u = f_{\max}-\delta$:

  $$f_0 = \ell + (u-\ell)\,s(\alpha),\qquad
  \tfrac{B}{2} = \delta + \frac{(f_0-\ell)(u-f_0)}{u-\ell}\; s(\beta) .$$

  Since $\frac{ad}{a+d} \le \min(a,d)$ for $a,d>0$, the band edges $f_0 \pm
  B/2$ stay inside $[f_{\min}, f_{\max}]$, the edges cannot swap, and $B \ge
  2\delta > 0$. Every expression is smooth; a $\min(\cdot)$ would have a
  kink at the centre of the band.

  The floor is not cosmetic. A first version without it
  ($\tfrac{B}{2} = \tfrac{(f_0-f_{\min})(f_{\max}-f_0)}{f_{\max}-f_{\min}}
  s(\beta)$) is positive in exact arithmetic. When the sigmoids saturate in
  floating point ($|\alpha| \approx 60$), $B$ rounds to 0, the two
  low-passes cancel, and the unit-gain normalisation divides 0 by 0. The
  test `test_constraints_hold_for_extreme_parameters` found this. The
  floor keeps the design well defined for every representable parameter
  value.
- **Gain.** $g = \operatorname{softplus}(\gamma)$. It is positive, smooth,
  and close to linear for large values, so it avoids the exploding
  gradients of $e^\gamma$.
- **Linear phase (free FIR).** For $M$ taps the layer stores $p \in \mathbb
  R^{\lceil M/2\rceil}$ and uses $h = [p, \mathcal R p']$, where $p'$ drops
  the middle tap for odd $M$. The response is symmetric, giving type I (odd
  $M$) or type II (even $M$) linear phase, for every value of $p$. The
  gradient of $p$ is the sum of the gradients of the two mirrored taps,
  which PyTorch computes through the concatenation.

## 9. Summary of operator properties

| Operator | Backward kernels | Cost (fwd / bwd) | Saved for backward | 2nd order |
|---|---|---|---|---|
| `fft`, `ifft` | ifft / fft (σ-swapped norm) | $N\log N$ / $N\log N$ | nothing | yes |
| `rfft` | irfft | $N\log N$ / $N\log N$ | nothing | yes |
| `irfft` | rfft | $N\log N$ / $N\log N$ | input length only | yes |
| `stft` | irfft, overlap-add, framing | $TN\log N$ / same | input, window | yes |
| `istft` | rfft, framing | $TN\log N$ / same | window, $D$ | yes ($Z$ only) |
| `fir_filter` | FIR (reversed), tap-gradient kernel | $LM$ / $2LM$ | input, coefficients | yes |
| `convolve`, `correlate` | correlate (valid), tap-gradient kernel | planner / planner + $LM$ | both inputs | yes |
