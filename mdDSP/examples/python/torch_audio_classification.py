"""Audio classification with mdDSP preprocessing and a small PyTorch CNN.

Pipeline (all DSP in mdDSP, on batched tensors):
    48 kHz clips -> high-pass 80 Hz (SOS) -> resample to 16 kHz (polyphase)
    -> STFT (spectral centroid track) + MFCC (40 mel bands, 20 coefficients)
    -> 1-D CNN over time -> class.

Data: synthetic, generated here (no dataset is downloaded). Three classes:
harmonic tones (random f0 150-400 Hz), linear chirps (300 Hz to 3-6 kHz)
and amplitude-modulated noise bursts, each with random level and background
noise. The model is deliberately small: the example exists to exercise the
DSP-to-model path, not to benchmark a classifier.

Run:  python examples/python/torch_audio_classification.py
"""

import time

import numpy as np
import torch

import mddsp.torch as dsp

FS_IN, FS = 48000, 16000
CLASSES = ("harmonic", "chirp", "noise burst")


def make_clips(n, rng, seconds=1.0):
    t = np.arange(int(FS_IN * seconds)) / FS_IN
    x = np.empty((n, t.size), np.float32)
    y = rng.integers(0, 3, n)
    for i, c in enumerate(y):
        if c == 0:
            f0 = rng.uniform(150, 400)
            s = sum(rng.uniform(0.2, 1) / k * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6.3)) for k in range(1, 6))
        elif c == 1:
            f1 = rng.uniform(3000, 6000)
            s = np.sin(2 * np.pi * (300 * t + (f1 - 300) / (2 * seconds) * t * t))
        else:
            env = (np.sin(2 * np.pi * rng.uniform(2, 6) * t) > 0).astype(float)
            s = env * rng.standard_normal(t.size)
        s = s / np.max(np.abs(s)) * rng.uniform(0.1, 1.0)
        x[i] = s + rng.uniform(0.005, 0.05) * rng.standard_normal(t.size)
    return torch.from_numpy(x), torch.from_numpy(y)


def preprocess(clips, workers=-1):
    """(batch, samples at 48 kHz) -> (batch, 21, frames) features; timings in ms."""
    times = {}
    with torch.no_grad():
        s = time.perf_counter()
        x = dsp.highpass(clips, 80.0, FS_IN, order=4, workers=workers)
        times["high-pass"] = time.perf_counter() - s
        s = time.perf_counter()
        x = dsp.resample_poly(x, 1, 3, workers=workers)                     # 48 kHz -> 16 kHz
        times["resample"] = time.perf_counter() - s
        s = time.perf_counter()
        spec = dsp.stft(x, nperseg=512, hop=160, workers=workers).abs() ** 2  # (batch, frames, 257)
        freqs = torch.arange(257, dtype=spec.dtype) * (FS / 512)
        centroid = (spec * freqs).sum(-1) / spec.sum(-1).clamp_min(1e-12) / (FS / 2)
        times["stft"] = time.perf_counter() - s
        s = time.perf_counter()
        mfcc = dsp.mfcc(x, FS, n_mfcc=20, n_fft=512, hop_length=160, n_mels=40, center=False, workers=workers)
        times["mfcc"] = time.perf_counter() - s
    frames = min(mfcc.shape[1], centroid.shape[1])
    feats = torch.cat([mfcc[:, :frames], centroid[:, :frames, None]], dim=-1)     # (batch, frames, 21)
    feats = (feats - feats.mean(dim=(0, 1))) / feats.std(dim=(0, 1)).clamp_min(1e-6)
    return feats.transpose(1, 2).contiguous(), {k: v * 1e3 for k, v in times.items()}


class SmallCNN(torch.nn.Module):
    def __init__(self, channels=21, classes=3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv1d(channels, 32, 5, padding=2), torch.nn.ReLU(), torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(32, 32, 5, padding=2), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool1d(1),
            torch.nn.Flatten(), torch.nn.Linear(32, classes))

    def forward(self, x):
        return self.net(x)


def main(scale=1.0, seed=0, epochs=8, verbose=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_train, n_test = max(30, int(300 * scale)), max(15, int(150 * scale))
    xtr, ytr = make_clips(n_train, rng)
    xte, yte = make_clips(n_test, rng)
    # The first custom-operator call of a process triggers PyTorch's lazy
    # imports (~0.8 s, torch._dynamo/sympy); warm up so the timings below are
    # the steady state.
    preprocess(xtr[:2])
    ftr, t_prep = preprocess(xtr)
    fte, _ = preprocess(xte)
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for epoch in range(epochs):                        # the model trains; the preprocessing is not differentiated
        perm = torch.randperm(n_train)
        for i in range(0, n_train, 32):
            idx = perm[i:i + 32]
            loss = torch.nn.functional.cross_entropy(model(ftr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model(fte).argmax(1) == yte).float().mean().item()
    if verbose:
        print(f"train clips {n_train}, test clips {n_test}, features {tuple(ftr.shape[1:])}")
        print("preprocessing of the training batch (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in t_prep.items()))
        print(f"test accuracy {acc:.3f} (chance 0.333)")
    return {"accuracy": acc, "feature_shape": tuple(ftr.shape), "preprocess_ms": t_prep}


if __name__ == "__main__":
    main()
