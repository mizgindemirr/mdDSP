# DCT, Hilbert transform and Goertzel algorithm

## 1. DCT-II and its inverse

$$X_k = 2\sum_{n=0}^{N-1} x_n\cos\frac{\pi k(2n+1)}{2N}$$

is the DCT used for MFCCs and transform coding. It is the DFT of the
even-symmetric extension of $x$, which avoids the boundary jump of the DFT's
periodic extension. That is why DCT coefficients of smooth signals decay
quickly (energy compaction).

**Makhoul's algorithm** (1980) computes it with one real FFT of length $N$.
Reorder $v = (x_0, x_2, x_4, \dots, x_5, x_3, x_1)$ (even samples forward, odd
samples backward). Substituting into the definition and grouping terms gives

$$X_k = 2\,\mathrm{Re}\!\left(e^{-i\pi k/(2N)} V_k\right),\qquad V = \mathrm{DFT}(v),$$

with $V_k = \overline{V_{N-k}}$ for $k > N/2$. The inverse (DCT-III, scaled to
invert exactly) uses $X_k$ and $X_{N-k}$ to rebuild
$V_k = e^{i\pi k/(2N)}(X_k - iX_{N-k})/2$ ($X_N = 0$), then an inverse real
FFT and the reverse reordering. The factors $e^{-i\pi k/(2N)}$ are roots of
unity of order $4N$, generated with exact index reduction. The `ortho`
normalisation scales $X_0$ by $\sqrt{1/(4N)}$ and the others by
$\sqrt{1/(2N)}$, making the transform orthonormal (SciPy's `norm="ortho"`).

Error: $X = 2\,\mathrm{Re}(w\circ V)$, so
$\|\delta X\| \le 2\|\delta V\|$ plus the twiddle product, and
$\|X\| \approx \sqrt2\|V\|$. The relative error is at most $\sqrt2$ times the
real-FFT bound, plus $2(\mu + 3u)$. This is the tolerance used in the tests,
which compare against the defining sum evaluated with exactly reduced cosine
arguments.

## 2. Analytic signal and Hilbert transform

The analytic signal $x_a = x + i\mathcal{H}\{x\}$ has no negative-frequency
content; its magnitude is the instantaneous envelope and its phase derivative
the instantaneous frequency. Discretely (Marple 1999), take the DFT, keep DC
(and the Nyquist bin for even $N$), double bins $1..\lceil N/2\rceil - 1$, zero
the rest, and invert. This is `scipy.signal.hilbert`'s definition, and the
results agree to $10^{-15}$. For a bin-centred cosine the analytic signal is
exactly the complex exponential (tested). Error: the forward error $B\|X\|$
is at most doubled by the weighting and then mapped back by the scaled inverse
($2B\|x\|$); with the inverse's own $B\|x_a\|$ and $\|x\| \le \|x_a\|$, at most
$3B$ relative.

## 3. Goertzel algorithm

One DFT coefficient at any frequency $\omega = 2\pi f/f_s$ with $O(1)$ memory:

$$s_n = x_n + 2\cos\omega\, s_{n-1} - s_{n-2},\qquad X(\omega) = e^{-i\omega(N-1)}\left(s_{N-1} - e^{-i\omega}s_{N-2}\right).$$

The recursion is the filter $1/(1 - 2\cos\omega\,z^{-1} + z^{-2})$, whose
output combined with the last step realises $\sum_m x_m e^{i\omega(n-m)}$.
It needs one real multiplication per sample, against about $\log_2 N$ per bin
for an FFT, so it pays off for a few bins (tone detection).

**Accuracy.** The poles lie on the unit circle at $e^{\pm i\omega}$. A
rounding error at step $m$ reaches the output multiplied by
$\sin(\omega(N-m))/\sin\omega$, and the states themselves grow to
$\|x\|_1/\sin\omega$. The rounded coefficient $2\cos\omega$ also shifts the
resonance by $\delta\omega \approx u|\cot\omega|$, which changes the
coefficient by up to $N\delta\omega\|x\|_1$. Together:

$$|\hat X - X| \lesssim \left(\frac{3Nu}{\sin^2\omega} + N^2u|\cot\omega|\right)\|x\|_1.$$

Near $\omega = 0$ and $\omega = \pi$ this grows like $N^3u$ for the lowest
bin. Away from them the error is comparable to direct summation. The tests
use this bound at mid-band frequencies, including a frequency between bins.

**Precision.** The recursion runs in double for both sample types, so $u$
above is $2^{-53}$ also for float32 input; the float32 result carries in
addition the rounding of the input samples and of the output. Before the numerical accuracy review it ran in float: $2\cos\omega$ rounds to exactly 2 in float for
$\omega < 2^{-12}$, the recursion then ran at $\omega = 0$, and $N = 10^5$
samples at $f/f_s = 10^{-5}$ gave a relative error of 6 (now $3\cdot10^{-8}$).
A non-finite frequency raises.

## References

- J. Makhoul, "A fast cosine transform in one and two dimensions," *IEEE Trans. Acoust., Speech, Signal Process.* 28(1) (1980) 27–34.
- S. L. Marple, "Computing the discrete-time 'analytic' signal via FFT," *IEEE Trans. Signal Process.* 47(9) (1999) 2600–2603.
- G. Goertzel, "An algorithm for the evaluation of finite trigonometric series," *Amer. Math. Monthly* 65(1) (1958) 34–35.
