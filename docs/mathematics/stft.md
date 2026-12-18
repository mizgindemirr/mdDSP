# Short-time Fourier transform

## 1. Problem

The DFT of a whole signal says which frequencies occur, not when. The STFT
cuts the signal into short overlapping frames, windows each one, and
transforms it, giving a time–frequency representation. It is the front end of
spectrograms, mel features and most audio processing, and the basis of
frequency-domain filtering, provided the modified representation can be turned
back into a signal.

## 2. Analysis

With window $w$ of length $N$ (also the FFT size; any length, see §5) and hop $H$,

$$S_{t,k} = \sum_{n=0}^{N-1} w_n\, x_{tH+n}\, e^{-2\pi i kn/N},\qquad k = 0,\dots,N/2.$$

Frame $t$ starts at sample $tH$; a signal of length $L \ge N$ has
$T = 1 + \lfloor (L-N)/H \rfloor$ frames. No padding is applied: callers that
want frames centred on the signal ends pad the signal themselves. The phase of
$S_{t,k}$ is referred to the start of the frame (SciPy's `ShortTimeFFT` uses the
frame centre by default; with `phase_shift=None` the two agree).

**Implementation.** Each output row has $N/2+1$ complex slots, room for $N$
reals. The windowed frame is written there and transformed by the real FFT in
place (`real-fft.md` §2), so analysis needs no frame buffer. It allocates
nothing when the real FFT of the frame size needs no workspace; odd frame
sizes, and even sizes whose half length needs Bluestein, allocate one
workspace per call.

## 3. Synthesis: least-squares inverse

Let $y_t = \mathrm{IRFFT}(S_{t,\cdot})$. For an unmodified STFT,
$y_{t,n} = w_n x_{tH+n}$. If $S$ has been modified it is usually no longer the
STFT of any signal, and the natural inverse is the signal whose windowed frames
are closest to the $y_t$:

$$\hat x = \arg\min_x \sum_t \sum_n \left(w_n x_{tH+n} - y_{t,n}\right)^2.$$

Each sample $x_m$ appears in the terms with $tH + n = m$. Setting the
derivative with respect to $x_m$ to zero:

$$\hat x_m = \frac{\sum_t w_{m-tH}\, y_{t,\,m-tH}}{\sum_t w_{m-tH}^2},$$

the weighted overlap-add of Griffin & Lim (1984). For an unmodified STFT the
numerator is $x_m\sum_t w_{m-tH}^2$, so $\hat x_m = x_m$ exactly wherever the
denominator $D_m = \sum_t w_{m-tH}^2$ is non-zero.

**Threshold.** The implementation divides only where
$D_m > \tau\max_m D_m$ with $\tau = 10^{-10}$ (`nola_threshold`) and returns 0
elsewhere. Where $D_m$ is that small, the sample is covered only by window
tails, and a modification $\delta y$ of the STFT reaches the output amplified
by up to $|\delta y|/w$ (Cauchy–Schwarz: $|\hat x_m - x_m| \le
\|\delta y_{\cdot,m}\|_2/\sqrt{D_m}$), which is at most $1/\sqrt{\tau D_{\max}}$
times $\|\delta y\|$ above the threshold. The cost: for an unmodified STFT
these samples, which would be recoverable in exact arithmetic, are returned as
0 (for a periodic Hann window with hop $N/4$: samples 1–2 at each end for
$N = 2048$, 1–4 for $N = 4096$). The threshold is the same in float32, where
kept edge samples of an unmodified STFT then carry errors up to about
$10^{-2}$ relative (measured, Hann 2048), still inside the bound of §4.

**NOLA.** In the interior of a long signal, $D_m$ is periodic in $m$ with
period $H$: $D_m = \sum_j w^2_{(m \bmod H) + jH}$. The *nonzero overlap-add*
condition, $D > \tau\max D$ for every residue (with the threshold above), is
necessary and sufficient for reconstruction of the fully overlapped interior
(`satisfies_nola`; non-finite windows fail it and are rejected by `Stft`).
Near the ends fewer frames overlap, and a sample covered only by zero or
near-zero window values (e.g. the first sample under a periodic Hann window)
is returned as 0.

**COLA.** *Constant overlap-add*, $\sum_t w_{m-tH} = \text{const}$, is the
stronger condition under which plain overlap-add of windowed frames
reconstructs the signal up to a constant. A periodic Hann window satisfies it
for $H = N/2, N/4, \dots$; a symmetric Hann window does not (deviation about
$1/(N-1)$). `satisfies_cola` checks it with a relative tolerance.

## 4. Accuracy

Let the inverse real FFT of frame $t$ return $y_t + e_t$ with
$\|e_t\| \le (2b + b^2)\,\|w\cdot x_t\|$ ($b$ the real-FFT bound). The output
error is $\sum_t w_{m-tH} e_{t,m-tH} / D_m$. By Cauchy–Schwarz its magnitude at
$m$ is at most $\sqrt{\sum_t e_{t,m-tH}^2}/\sqrt{D_m}$. Summing over the
interior, and using $\sum_t\|w\cdot x_t\|^2 = \sum_m x_m^2 D_m$:

$$\frac{\|\hat x - x\|}{\|x\|} \le (2b + b^2)\sqrt{\frac{D_{\max}}{D_{\min}}} + 2u + 2\gamma_{K+3},\qquad K = \lceil N/H\rceil,$$

where the last terms account for windowing, the overlap sums and the
division. Windows with nearly constant $D$ (Hann at $H \le N/2$) reconstruct
to a few times the FFT error; the measured error is about $2\cdot10^{-16}$ in
double precision.

## 5. Limitations

- Window length equals FFT size (no zero-padding inside frames). Any length
  works (mixed-radix and Bluestein real FFTs; checked under ASan for 1…300 in
  the architecture review audit); the original power-of-two restriction was lifted in
  the streaming and arbitrary-length FFT work.
- Synthesis allocates on every call (a frame buffer, the real FFT's
  workspace if any, and the window-energy denominator). A streaming
  synthesis object with internal overlap-add state does not exist.

## References

- D. W. Griffin, J. S. Lim, "Signal estimation from modified short-time Fourier transform," *IEEE Trans. Acoust., Speech, Signal Process.* 32(2) (1984) 236–243.
- J. B. Allen, "Short term spectral analysis, synthesis, and modification by discrete Fourier transform," *IEEE Trans. Acoust., Speech, Signal Process.* 25(3) (1977) 235–238.
