"""Phase 8 numerical validation of mddsp.torch against PyTorch, torchaudio
and SciPy, with identical definitions and tolerances derived from error
bounds (docs/guide/torch.md, "Numerical validation").

Bounds used
-----------
FFT (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
Thm 24.2): a radix-2 FFT computed in precision eps with twiddles of relative
error mu satisfies ||y_hat - y|| / ||y|| <= log2(N) * eta / (1 - log2(N) * eta),
eta = mu + gamma_4 (sqrt(2) + mu), gamma_4 = 4 eps / (1 - 4 eps). With
mu <= eps this is about 6.7 eps log2 N. Two implementations each within the
bound differ by at most twice the bound (normwise). Mixed-radix and
Bluestein lengths are not covered by the theorem, so only powers of two are
compared against it here; other lengths are validated against float64
references in test_phase2_api.py.

Dot products of length K (FIR, convolution, conv1d): componentwise
|fl(s) - s| <= gamma_K * sum |x_i k_i|, gamma_K = K eps / (1 - K eps);
two implementations differ by at most 2 gamma_K * (|x| * |k|).

Band energies and dB (mel, MFCC): a band energy is a positively weighted sum
of power bins. Its relative error is bounded by the relative error of the
power spectrum it sums (normwise FFT bound, doubled for |X|^2) plus
gamma_bins for the sum and eps for the stored weights. 10 log10 turns a
relative error d into an absolute error of 10/ln(10) * d dB. The orthonormal
DCT preserves the 2-norm of the dB error per frame.
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torchaudio = pytest.importorskip("torchaudio")
scipy_signal = pytest.importorskip("scipy.signal")

import mddsp as npdsp  # noqa: E402
import mddsp.torch as dsp  # noqa: E402

EPS = {torch.float32: 2.0 ** -24, torch.float64: 2.0 ** -53}
G = torch.Generator().manual_seed(7)


def fft_bound(n, eps):
    gamma4 = 4 * eps / (1 - 4 * eps)
    eta = eps + gamma4 * (math.sqrt(2) + eps)
    lg = math.log2(n)
    return lg * eta / (1 - lg * eta)


def normwise(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm((a - b).ravel()) / np.linalg.norm(b.ravel()))


def gamma(k, eps):
    return k * eps / (1 - k * eps)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [64, 1024, 65536])
def test_fft_against_torch_fft(dtype, n):
    ctype = torch.complex64 if dtype == torch.float32 else torch.complex128
    x = torch.complex(torch.randn(8, n, generator=G, dtype=dtype), torch.randn(8, n, generator=G, dtype=dtype))
    assert x.dtype == ctype
    ours, theirs = dsp.fft(x), torch.fft.fft(x)
    bound = fft_bound(n, EPS[dtype])
    for r in range(8):
        assert normwise(ours[r].numpy(), theirs[r].numpy()) <= 2 * bound
    # Inverse with the same normalisation convention ("backward": 1/N on the inverse).
    np.testing.assert_allclose(normwise(dsp.ifft(x).numpy(), torch.fft.ifft(x).numpy()), 0, atol=2 * bound)
    rx = x.real.contiguous()
    assert normwise(dsp.rfft(rx).numpy(), torch.fft.rfft(rx).numpy()) <= 2 * bound
    assert normwise(dsp.fft(x, norm="ortho").numpy(), torch.fft.fft(x, norm="ortho").numpy()) <= 2 * bound


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("n", [1024, 1 << 18])
def test_cuda_fft_against_torch_cuda_fft(n):
    x = torch.complex(torch.randn(16, n, generator=G), torch.randn(16, n, generator=G)).cuda()
    ours, theirs = dsp.fft(x).cpu().numpy(), torch.fft.fft(x).cpu().numpy()      # cuFFT inside PyTorch
    bound = fft_bound(n, EPS[torch.float32])
    assert max(normwise(ours[r], theirs[r]) for r in range(16)) <= 2 * bound


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stft_against_torch_stft(dtype):
    n_fft, hop = 512, 128
    x = torch.randn(4, 16000, generator=G, dtype=dtype)
    w = torch.hann_window(n_fft, periodic=True, dtype=dtype)
    ours = dsp.stft(x, nperseg=n_fft, hop=hop, window=w)                          # (4, frames, bins)
    theirs = torch.stft(x, n_fft, hop_length=hop, window=w, center=False, onesided=True, return_complex=True)
    theirs = theirs.transpose(-1, -2)                                             # (4, frames, bins)
    assert ours.shape == theirs.shape
    bound = fft_bound(n_fft, EPS[dtype]) + EPS[dtype]                              # FFT + the windowing product
    worst = max(normwise(ours[b, t].numpy(), theirs[b, t].numpy()) for b in range(4) for t in range(ours.shape[1]))
    assert worst <= 2 * bound


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("k", [7, 64])
def test_convolution_against_conv1d(dtype, k):
    x = torch.randn(6, 3000, generator=G, dtype=dtype)
    h = torch.randn(k, generator=G, dtype=dtype)
    # conv1d is a correlation: correlate(..., "valid") is conv1d without padding,
    # convolve(..., "full") is conv1d of the zero-padded input with the flipped kernel.
    ours_c = dsp.correlate(x, h, mode="valid", method="direct")
    theirs_c = torch.nn.functional.conv1d(x[:, None], h[None, None])[:, 0]
    ours_v = dsp.convolve(x, h, mode="full", method="direct")
    theirs_v = torch.nn.functional.conv1d(x[:, None], h.flip(0)[None, None], padding=k - 1)[:, 0]
    for ours, theirs, flip in ((ours_c, theirs_c, False), (ours_v, theirs_v, True)):
        absx = x.abs()[:, None]
        absh = (h.flip(0) if flip else h).abs()[None, None]
        mag = torch.nn.functional.conv1d(absx, absh, padding=k - 1 if flip else 0)[:, 0]
        assert ((ours - theirs).abs() <= 2 * gamma(k, EPS[dtype]) * mag + 1e-300).all()


def _mel_pair(n_fft=1024, hop=256, n_mels=64, sr=16000):
    ours = lambda x: dsp.mel_spectrogram(x, sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)  # noqa: E731
    ta = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
                                              f_min=0.0, f_max=sr / 2, power=2.0, center=True, pad_mode="constant",
                                              norm="slaney", mel_scale="slaney")
    return ours, ta


def test_mel_spectrogram_against_torchaudio():
    n_fft = 1024
    x = torch.randn(4, 16000, generator=G)
    ours, ta = _mel_pair(n_fft=n_fft)
    a = ours(x)                                            # (4, frames, 64)
    b = ta(x).transpose(-1, -2)                            # torchaudio: (4, 64, frames)
    assert a.shape == b.shape
    eps = EPS[torch.float32]
    # Per band: 2 * FFT bound for |X|^2, gamma_513 for the band sum, eps for the
    # float32 weights; doubled for two implementations.
    bound = 2 * (2 * fft_bound(n_fft, eps) + gamma(n_fft // 2 + 1, eps) + eps)
    rel = ((a - b).abs() / b.abs()).max().item()
    assert rel <= bound, (rel, bound)


def test_mfcc_against_torchaudio():
    n_fft, n_mels, n_mfcc = 1024, 64, 20
    x = torch.randn(4, 16000, generator=G)
    ours = dsp.mfcc(x, 16000, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=256, n_mels=n_mels, top_db=80.0)
    ta = torchaudio.transforms.MFCC(sample_rate=16000, n_mfcc=n_mfcc, dct_type=2, norm="ortho", log_mels=False,
                                    melkwargs=dict(n_fft=n_fft, hop_length=256, n_mels=n_mels, f_min=0.0,
                                                   f_max=8000.0, power=2.0, center=True, pad_mode="constant",
                                                   norm="slaney", mel_scale="slaney"))
    theirs = ta(x).transpose(-1, -2)                       # (4, frames, n_mfcc)
    assert ours.shape == theirs.shape
    eps = EPS[torch.float32]
    band_rel = 2 * (2 * fft_bound(n_fft, eps) + gamma(n_fft // 2 + 1, eps) + eps)
    db_abs = 10 / math.log(10) * band_rel                  # per band, in dB
    # Orthonormal DCT: per-frame 2-norm of the coefficient error <= sqrt(n_mels) * max dB error,
    # plus the float32 rounding of the dB values (|dB| <= ~100) and of the DCT itself (~ eps log2 n per value).
    frame_bound = math.sqrt(n_mels) * (db_abs + 100 * eps) + 100 * math.sqrt(n_mels) * 6.7 * eps * math.log2(n_mels)
    worst = (ours - theirs).norm(dim=-1).max().item()
    assert worst <= frame_bound, (worst, frame_bound)


def test_sosfilt_resample_welch_against_scipy_float64():
    x = torch.randn(3, 2, 5000, generator=G, dtype=torch.float64)
    sos = npdsp.filter.butter(6, 0.15)
    np.testing.assert_allclose(dsp.sosfilt(sos, x).numpy(), scipy_signal.sosfilt(sos, x.numpy(), axis=-1),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(dsp.resample_poly(x, 3, 2).numpy(), scipy_signal.resample_poly(x.numpy(), 3, 2, axis=-1),
                               rtol=0, atol=1e-12)
    f1, p1 = dsp.welch(x, 1000.0, nperseg=256, dim=-1)
    f2, p2 = scipy_signal.welch(x.numpy(), 1000.0, nperseg=256, axis=-1)
    np.testing.assert_allclose(f1.numpy(), f2)
    np.testing.assert_allclose(p1.numpy(), p2, rtol=1e-10, atol=0)
