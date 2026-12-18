"""Phase 9: gradients of the differentiable mdDSP operators.

Three independent checks (docs/math/differentiable-dsp.md):

1. **Adjoint identity.** <A x, y> = <x, A* y>, with A* obtained from autograd
   (the VJP). Complex inner products are <u, v> = sum conj(u) v; real-linear
   maps use Re<u, v>.

   Tolerance: each side is computed by transforms whose normwise relative
   error is at most eta*log2(N), with eta ~ 6.7 eps (Higham Thm 24.2). By
   Cauchy-Schwarz each inner product is then off by at most
   eta log2(N) ||Ax|| ||y||, resp. ||x|| ||A*y||. We allow 4x the sum
   (slack for the windowing and overlap-add sums), in float64.
2. **Finite differences.** ``torch.autograd.gradcheck`` and
   ``gradgradcheck`` in float64 (central differences, eps 1e-6, atol 1e-5,
   rtol 1e-3 by default).
3. **PyTorch reference autograd.** The same loss differentiated through
   torch.fft / torch.stft / conv1d, compared with the FFT bound.
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import mddsp  # noqa: E402
import mddsp.torch as dsp  # noqa: E402
from torch.autograd import gradcheck, gradgradcheck  # noqa: E402

D, C = torch.float64, torch.complex128
EPS = 2.0 ** -53
G = torch.Generator().manual_seed(42)
CUDA = torch.cuda.is_available() and "cuda" in mddsp.backends.available()


def rnd(*shape, dtype=D):
    if dtype.is_complex:
        return torch.complex(torch.randn(*shape, generator=G, dtype=D), torch.randn(*shape, generator=G, dtype=D))
    return torch.randn(*shape, generator=G, dtype=dtype)


def vjp(f, x, y):
    """A* y via autograd for the linear map f at x."""
    x = x.detach().requires_grad_()
    out = f(x)
    (g,) = torch.autograd.grad(out, x, grad_outputs=y)
    return out.detach(), g


def inner(u, v):
    return (u.conj() * v).sum() if (u.is_complex() or v.is_complex()) else (u * v).sum()


def check_adjoint(f, x, y, n, real_linear=False):
    ax, aty = vjp(f, x, y)
    lhs, rhs = inner(ax, y), inner(x, aty)
    if real_linear:
        lhs, rhs = lhs.real, rhs.real
    bound = 4 * 6.7 * EPS * max(math.log2(n), 1) * (ax.norm() * y.norm() + x.norm() * aty.norm())
    assert abs(lhs - rhs) <= bound + 1e-300, (float(abs(lhs - rhs)), float(bound))


NORMS = ["backward", "ortho", "forward"]
LENGTHS = [1, 2, 7, 8, 12, 17, 97, 128]          # 7, 17, 97: prime (17, 97 go through Bluestein)


# ------------------------------------------------------------------ 1. adjoint identities


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", LENGTHS)
def test_adjoint_fft_ifft(norm, n):
    x, y = rnd(3, n, dtype=C), rnd(3, n, dtype=C)
    check_adjoint(lambda t: dsp.fft(t, norm=norm), x, y, n)
    check_adjoint(lambda t: dsp.ifft(t, norm=norm), x, y, n)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", [2, 3, 7, 8, 12, 17, 97, 128])
def test_adjoint_rfft_irfft(norm, n):
    m = n // 2 + 1
    check_adjoint(lambda t: dsp.rfft(t, norm=norm), rnd(4, n), rnd(4, m, dtype=C), n, real_linear=True)
    check_adjoint(lambda t: dsp.irfft(t, n=n, norm=norm), rnd(4, m, dtype=C), rnd(4, n), n, real_linear=True)


@pytest.mark.parametrize("n_in,n_out", [(5, 8), (9, 8), (4, 9)])
def test_adjoint_irfft_crop_and_pad(n_in, n_out):
    check_adjoint(lambda t: dsp.irfft(t, n=n_out), rnd(2, n_in, dtype=C), rnd(2, n_out), n_out, real_linear=True)


@pytest.mark.parametrize("hop", [1, 4, 7, 16])
@pytest.mark.filterwarnings("ignore:the window and hop:RuntimeWarning")  # hop 16 = n fails NOLA on purpose
def test_adjoint_stft_istft(hop):
    n, length = 16, 61                                   # trailing samples not covered for some hops
    window = torch.hann_window(n, dtype=D)
    x = rnd(2, length)
    y = dsp.stft(x, nperseg=n, hop=hop, window=window)
    check_adjoint(lambda t: dsp.stft(t, nperseg=n, hop=hop, window=window), x, rnd(*y.shape, dtype=C), n,
                  real_linear=True)
    z = rnd(*y.shape, dtype=C)
    out = dsp.istft(z, hop=hop, nperseg=n, window=window)
    check_adjoint(lambda t: dsp.istft(t, hop=hop, nperseg=n, window=window), z, rnd(*out.shape), n,
                  real_linear=True)


@pytest.mark.parametrize("m", [1, 5, 32])
def test_adjoint_fir_in_signal_and_coefficients(m):
    x, h = rnd(3, 2, 50), rnd(m)
    y = rnd(3, 2, 50)
    check_adjoint(lambda t: dsp.fir_filter(h, t), x, y, 50 * m)
    check_adjoint(lambda t: dsp.fir_filter(t, x), h, y, 50 * m)
    hc = rnd(2, m)                                        # channel-specific
    check_adjoint(lambda t: dsp.fir_filter(t, x), hc, y, 50 * m)


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("corr", [False, True])
def test_adjoint_convolution(mode, corr):
    f = dsp.correlate if corr else dsp.convolve
    a, b = rnd(2, 40), rnd(9)
    y = rnd(*f(a, b, mode=mode).shape)
    check_adjoint(lambda t: f(t, b, mode=mode), a, y, 40 * 9)
    check_adjoint(lambda t: f(a, t, mode=mode), b, y, 40 * 9)


# ------------------------------------------------------------------ 2. finite differences


@pytest.mark.parametrize("norm", NORMS)
def test_gradcheck_transforms(norm):
    for n in (1, 2, 7, 8, 17):
        assert gradcheck(lambda t: dsp.fft(t, norm=norm), (rnd(2, n, dtype=C).requires_grad_(),))
        assert gradcheck(lambda t: dsp.ifft(t, norm=norm), (rnd(2, n, dtype=C).requires_grad_(),))
        assert gradcheck(lambda t: dsp.fft(t, norm=norm), (rnd(2, n).requires_grad_(),))       # real input
        if n >= 2:
            assert gradcheck(lambda t: dsp.rfft(t, norm=norm), (rnd(2, n).requires_grad_(),))
            assert gradcheck(lambda t: dsp.irfft(t, n=n, norm=norm), (rnd(2, n // 2 + 1, dtype=C).requires_grad_(),))


def test_gradcheck_layouts_dims_and_batches():
    x = rnd(6, 5, 4).transpose(0, 2).requires_grad_()                          # non-contiguous
    assert gradcheck(lambda t: dsp.fft(t, dim=1), (x,))
    assert gradcheck(lambda t: dsp.rfft(t, dim=0), (rnd(9, 3).requires_grad_(),))
    sl = rnd(3, 30)[:, ::2].requires_grad_()                                     # strided samples
    assert gradcheck(lambda t: dsp.fir_filter(torch.tensor([0.5, -0.25, 0.1], dtype=D), t), (sl,))


def test_gradcheck_stft_signal_and_window():
    w = torch.hann_window(12, dtype=D).requires_grad_()
    assert gradcheck(lambda a, b: dsp.stft(a, nperseg=12, hop=5, window=b), (rnd(2, 47).requires_grad_(), w))
    z = dsp.stft(rnd(2, 60), nperseg=12, hop=3).requires_grad_()
    assert gradcheck(lambda t: dsp.istft(t, hop=3, nperseg=12), (z,))


def test_gradcheck_fir_and_convolution():
    x = rnd(2, 3, 30).requires_grad_()
    assert gradcheck(lambda a, b: dsp.fir_filter(b, a), (x, rnd(6).requires_grad_()))
    assert gradcheck(lambda a, b: dsp.fir_filter(b, a), (x, rnd(3, 6).requires_grad_()))          # per channel
    assert gradcheck(lambda a, b: dsp.fir_filter(b, a, dim=0), (rnd(25, 2).requires_grad_(), rnd(4).requires_grad_()))
    for mode in ("full", "same", "valid"):
        for f in (dsp.convolve, dsp.correlate):
            for method in ("direct", "fft"):
                assert gradcheck(lambda a, b: f(a, b, mode=mode, method=method),
                                 (rnd(2, 21).requires_grad_(), rnd(5).requires_grad_()))


def test_gradgradcheck():
    assert gradgradcheck(lambda t: dsp.fft(t, norm="ortho"), (rnd(2, 6, dtype=C).requires_grad_(),))
    assert gradgradcheck(lambda t: dsp.rfft(t), (rnd(2, 7).requires_grad_(),))
    assert gradgradcheck(lambda t: dsp.irfft(t, n=8), (rnd(2, 5, dtype=C).requires_grad_(),))
    assert gradgradcheck(lambda a, b: dsp.stft(a, nperseg=8, hop=3, window=b),
                         (rnd(1, 20).requires_grad_(), torch.hann_window(8, dtype=D).requires_grad_()))
    assert gradgradcheck(lambda a, b: dsp.fir_filter(b, a), (rnd(2, 15).requires_grad_(), rnd(4).requires_grad_()))
    assert gradgradcheck(lambda a, b: dsp.convolve(a, b, mode="same"), (rnd(2, 12).requires_grad_(), rnd(4).requires_grad_()))


# ------------------------------------------------------------------ 3. PyTorch reference autograd


def _grads(f, weight_seed, *args):
    """Gradients of <weight, f(args)> (real part for complex outputs) with a
    weight drawn from `weight_seed`, so that two implementations
    differentiate the same loss."""
    leaves = [a.detach().clone().requires_grad_() for a in args]
    out = f(*leaves)
    gen = torch.Generator().manual_seed(weight_seed)
    if out.is_complex():
        re = torch.randn(out.shape, generator=gen, dtype=torch.float64)
        im = torch.randn(out.shape, generator=gen, dtype=torch.float64)
        loss = (out * torch.complex(re, im).to(out.dtype).conj()).real.sum()
    else:
        loss = (out * torch.randn(out.shape, generator=gen, dtype=torch.float64).to(out.dtype)).sum()
    return torch.autograd.grad(loss, leaves)


def _rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("dtype,tol_eps", [(torch.float64, 2.0 ** -53), (torch.float32, 2.0 ** -24)])
@pytest.mark.parametrize("n", [64, 1000, 4096])
def test_gradients_match_torch_fft(dtype, tol_eps, n):
    torch.manual_seed(n)
    cd = torch.complex128 if dtype == torch.float64 else torch.complex64
    bound = 2 * 6.7 * tol_eps * math.log2(n) * 4
    x = torch.randn(3, n, dtype=dtype)
    z = torch.randn(3, n, dtype=cd)
    for ours, ref, inp in ((dsp.fft, torch.fft.fft, z), (dsp.ifft, torch.fft.ifft, z), (dsp.rfft, torch.fft.rfft, x)):
        for norm in NORMS:
            (ga,) = _grads(lambda t: ours(t, norm=norm), 1, inp)
            (gb,) = _grads(lambda t: ref(t, norm=norm), 1, inp)
            assert _rel(ga, gb) <= bound, (ours.__name__, norm, _rel(ga, gb), bound)
    zr = torch.fft.rfft(x)
    (ga,) = _grads(lambda t: dsp.irfft(t, n=n), 2, zr)
    (gb,) = _grads(lambda t: torch.fft.irfft(t, n=n), 2, zr)
    assert _rel(ga, gb) <= bound


def test_gradients_match_torch_stft():
    n, hop = 256, 64
    x = torch.randn(2, 4000, dtype=D, generator=torch.Generator().manual_seed(21))
    w = torch.hann_window(n, dtype=D)
    gx, gw = _grads(lambda a, b: dsp.stft(a, nperseg=n, hop=hop, window=b), 3, x, w)
    rx, rw = _grads(lambda a, b: torch.stft(a, n, hop, window=b, center=False, return_complex=True).transpose(-1, -2),
                    3, x, w)
    bound = 2 * 6.7 * EPS * math.log2(n) * 4
    assert _rel(gx, rx) <= bound and _rel(gw, rw) <= bound * 10      # window grad sums ~60 frames


def test_gradients_match_conv1d():
    gen = torch.Generator().manual_seed(22)
    x, h = torch.randn(4, 3, 500, dtype=D, generator=gen), torch.randn(31, dtype=D, generator=gen)
    gx, gh = _grads(lambda a, b: dsp.fir_filter(b, a), 4, x, h)
    rx, rh = _grads(lambda a, b: torch.nn.functional.conv1d(
        torch.nn.functional.pad(a.reshape(-1, 1, 500), (30, 0)), b.flip(0)[None, None]).reshape(4, 3, 500), 4, x, h)
    k = 31
    assert _rel(gx, rx) <= 4 * k * EPS and _rel(gh, rh) <= 4 * 12 * 500 * EPS


# ------------------------------------------------------------------ edge cases


def test_zero_impulse_and_dynamic_range():
    z = torch.zeros(2, 16, dtype=D, requires_grad=True)
    dsp.rfft(z).abs().pow(2).sum().backward()
    assert torch.equal(z.grad, torch.zeros_like(z))
    imp = torch.zeros(1, 32, dtype=D)
    imp[0, 0] = 1.0
    assert gradcheck(lambda t: dsp.rfft(t), (imp.requires_grad_(),))
    for scale in (1e-150, 1e150):                        # linear: gradients scale exactly with the cotangent
        x = (rnd(2, 64) * scale).requires_grad_()
        y = dsp.fft(x)
        (g,) = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y))
        (g1,) = torch.autograd.grad(dsp.fft(x / scale), x, grad_outputs=torch.ones_like(y))
        assert torch.allclose(g, g1 * scale, rtol=1e-12, atol=0) and torch.isfinite(g).all()


def test_istft_edge_gradient_follows_one_over_window():
    n, hop = 512, 128
    w = torch.hann_window(n, dtype=D)
    z = dsp.stft(torch.randn(1, 4096, dtype=D), nperseg=n, hop=hop).requires_grad_()
    out = dsp.istft(z, hop=hop, nperseg=n)
    g = torch.zeros_like(out)
    g[0, 1] = 1.0                                         # sample 1: covered by frame 0 only
    (gz,) = torch.autograd.grad(out, z, grad_outputs=g)
    # d x_1 / d Z_0 = w_1 / D_1 * (irfft adjoint of a unit impulse at sample 1); D_1 = w_1^2.
    amplification = float(1 / w[1])
    assert abs(amplification - 1 / math.sin(math.pi / n) ** 2) / amplification < 1e-12
    expected = torch.zeros(n, dtype=D)
    expected[1] = amplification
    ref = 2 * torch.fft.rfft(expected, norm="forward")
    ref[0] /= 2
    ref[-1] /= 2
    assert torch.allclose(gz[0, 0], ref, rtol=1e-9, atol=1e-12)
    assert torch.count_nonzero(gz[0, 1:]) == 0


def test_shared_and_independent_coefficients_and_accumulation():
    x = rnd(4, 3, 64)
    h = rnd(7).requires_grad_()
    dsp.fir_filter(h, x).sum().backward()
    g1 = h.grad.clone()
    dsp.fir_filter(h, x).sum().backward()                # gradient accumulation
    assert torch.allclose(h.grad, 2 * g1)
    hc = rnd(3, 7).requires_grad_()
    dsp.fir_filter(hc, x).sum().backward()
    for c in range(3):                                   # each channel's gradient uses only its own signals
        hcc = hc[c].detach().requires_grad_()
        dsp.fir_filter(hcc, x[:, c]).sum().backward()
        assert torch.allclose(hc.grad[c], hcc.grad, rtol=1e-12)


def test_saved_tensors_are_only_what_the_gradient_needs():
    sizes = []

    def pack(t):
        sizes.append(t.numel())
        return t

    x = rnd(2, 1000).requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        dsp.fft(x)                                       # linear: nothing saved
        assert sizes == []
        dsp.fir_filter(torch.ones(5, dtype=D), x)        # taps are constant: only the coefficients are saved
        assert sizes == [5]


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_cuda_backward_matches_cpu_and_stays_on_device():
    for f, inp in ((dsp.fft, rnd(4, 1024, dtype=torch.complex64).to(torch.complex64)),
                   (dsp.rfft, rnd(4, 1024).float()), (lambda t: dsp.irfft(t, n=1024), rnd(4, 513, dtype=torch.complex64))):
        xc = inp.cuda().requires_grad_()
        xh = inp.clone().requires_grad_()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            yc = f(xc)
            (gc,) = torch.autograd.grad(yc.abs().sum(), xc)
        s.synchronize()
        (gh,) = torch.autograd.grad(f(xh).abs().sum(), xh)
        assert gc.device.type == "cuda"
        assert float((gc.cpu() - gh).norm() / gh.norm()) < 1e-5


def test_unsupported_gradients_are_explicit():
    x = rnd(2, 400).requires_grad_()
    with pytest.raises(RuntimeError, match="not differentiable"):
        dsp.sosfilt(mddsp.filter.butter(2, 0.2), x)
    w = torch.hann_window(16, dtype=D).requires_grad_()
    z = dsp.stft(rnd(1, 64), nperseg=16, hop=4)
    with pytest.raises(RuntimeError, match="window gradient"):
        dsp.istft(z, hop=4, nperseg=16, window=w)


def test_training_step_compiles_with_aot_eager():
    layer = dsp.nn.LearnableFIR(15, dtype=D)

    def step(x):
        y = dsp.rfft(layer(x))
        return y.abs().pow(2).mean()

    x = rnd(4, 256)
    loss_eager = step(x)
    (g_eager,) = torch.autograd.grad(loss_eager, layer.weight)
    compiled = torch.compile(step, backend="aot_eager", fullgraph=True)
    loss_c = compiled(x)
    (g_c,) = torch.autograd.grad(loss_c, layer.weight)
    assert torch.equal(loss_c, loss_eager) and torch.allclose(g_c, g_eager, rtol=1e-12, atol=0)


# ------------------------------------------------------------------ learnable filters


class TestLearnableFilters:
    def test_designs_equal_firwin(self):
        lp = dsp.nn.LearnableLowpass(63, 16000, cutoff=3000.0, dtype=D)
        np.testing.assert_allclose(lp.taps().detach().numpy(), mddsp.filter.firwin(63, 3000.0, fs=16000),
                                   rtol=0, atol=1e-15)
        bp = dsp.nn.LearnableBandpass(64, 16000, center=2000.0, bandwidth=800.0, dtype=D)   # even length
        np.testing.assert_allclose(bp.taps().detach().numpy(),
                                   mddsp.filter.firwin(64, [1600.0, 2400.0], btype="bandpass", fs=16000),
                                   rtol=0, atol=1e-14)

    @pytest.mark.parametrize("raw", [-60.0, -8.0, 0.0, 8.0, 60.0])
    def test_constraints_hold_for_extreme_parameters(self, raw):
        bp = dsp.nn.LearnableBandpass(31, 8000, center=1000.0, bandwidth=600.0, dtype=D)   # floor 2*delta = 258 Hz
        with torch.no_grad():
            bp.alpha.fill_(raw)
            bp.beta.fill_(-raw)
        with torch.no_grad():
            lo, hi, bw = bp.center - bp.bandwidth / 2, bp.center + bp.bandwidth / 2, bp.bandwidth
        # Edges inside the band, bandwidth at least the floor 2*delta, also when
        # the sigmoids saturate in floating point (raw = +-60).
        assert bp.f_min <= float(lo) < float(hi) <= bp.f_max
        assert float(bw) >= 2 * bp.delta * (1 - 1e-12)
        h = bp.taps()
        assert torch.isfinite(h).all()
        h.sum().backward()
        assert torch.isfinite(bp.alpha.grad) and torch.isfinite(bp.beta.grad)

    def test_parameter_gradients_finite_differences(self):
        bp = dsp.nn.LearnableBandpass(31, 8000, center=1000.0, bandwidth=300.0, learn_gain=True, dtype=D)
        x = rnd(2, 200)
        params = (bp.alpha, bp.beta, bp.gamma)

        def f(a, b, g):
            f0, half = dsp.nn._centre_bandwidth(a, b, bp.f_min, bp.f_max, bp.delta)
            h = dsp.nn._band_taps((f0 - half).reshape(1), (f0 + half).reshape(1), bp.window, bp.sample_rate)[0]
            return dsp.fir_filter(h * torch.nn.functional.softplus(g), x)

        assert gradcheck(f, tuple(p.detach().clone().requires_grad_() for p in params))

    def test_linear_phase_is_exact(self):
        for m in (31, 32):
            fir = dsp.nn.LearnableFIR(m, symmetric=True, init="random", dtype=D)
            h = fir.taps()
            assert torch.equal(h, h.flip(-1)) and h.numel() == m
            assert fir.weight.numel() == (m + 1) // 2

    def test_learned_cutoff_moves_towards_target(self):
        torch.manual_seed(0)
        fs = 8000.0
        target = dsp.nn.LearnableLowpass(63, fs, cutoff=1000.0, dtype=D)
        model = dsp.nn.LearnableLowpass(63, fs, cutoff=2500.0, dtype=D)
        x = torch.randn(8, 2000, dtype=D)
        with torch.no_grad():
            y = target(x)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        for _ in range(150):
            loss = (model(x) - y).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert abs(float(model.cutoff.detach()) - 1000.0) < 20.0


def test_all_threads_option_and_results_independent_of_workers():
    # M = 9 uses the direct coefficient gradient for any thread count. For
    # 16 <= M < 64 the method depends on the thread count, and the gradients
    # differ in the last bits (Phase 9.1 audit; documented in nn.py).
    x = rnd(4, 3, 300).float()
    for taps in (rnd(9).float(), rnd(3, 9).float()):
        t1, tm = taps.clone().requires_grad_(), taps.clone().requires_grad_()
        x1, xm = x.clone().requires_grad_(), x.clone().requires_grad_()
        y1, ym = dsp.fir_filter(t1, x1, workers=1), dsp.fir_filter(tm, xm, workers=-1)
        assert torch.equal(y1, ym)
        y1.sum().backward()
        ym.sum().backward()
        assert torch.equal(t1.grad, tm.grad) and torch.equal(x1.grad, xm.grad)
    bank = dsp.nn.LearnableFilterBank(5, 33, 8000, workers=-1)
    assert bank(x[:, 0]).shape == (4, 5, 300)


@pytest.mark.parametrize("m", [16, 64, 200])
def test_tap_gradient_fft_path_equals_direct(m):
    from mddsp.torch.filters import _tap_grad_fft, _tap_grad_op
    g, x = rnd(5, 700), rnd(5, 700)
    a, b = _tap_grad_op(g, x, m, 1), _tap_grad_fft(g, x, m, 1)
    assert float((a - b).norm() / a.norm()) <= 4 * 6.7 * EPS * math.log2(2048)
    gl = rnd(5, 700 + m - 1)                             # convolution case: gradient longer than the input
    a, b = _tap_grad_op(gl, x, m, 1), _tap_grad_fft(gl, x, m, 1)
    assert float((a - b).norm() / a.norm()) <= 4 * 6.7 * EPS * math.log2(4096)
    assert gradcheck(lambda t, u: _tap_grad_fft(t, u, 5, 1), (rnd(2, 20).requires_grad_(), rnd(2, 20).requires_grad_()))
