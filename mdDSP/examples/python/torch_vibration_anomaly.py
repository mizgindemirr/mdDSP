"""Vibration anomaly detection with mdDSP features and a PyTorch autoencoder.

Pipeline:
    accelerometer frames of 8192 samples at 20480 Hz
    -> FFT magnitude spectrum (on the GPU with mdDSP's CUDA FFT when a
       device is available: the frames stay in GPU memory), 64 log band energies
    -> Welch PSD (CPU), envelope band energies around a structural resonance
    -> statistics: RMS, kurtosis, crest factor
    -> autoencoder trained on healthy frames only; anomaly score =
       reconstruction error, threshold = 99th percentile on healthy
       validation frames.

Data: synthetic, generated here (no dataset is downloaded). Healthy: shaft
harmonics (25-35 Hz), gear mesh (~600 Hz) and broadband noise. Faulty: the
same plus impacts at an outer-race defect frequency (90-120 Hz), each
exciting a decaying 3-4 kHz resonance, at random severity (some faults are
weak on purpose).

Run:  python examples/python/torch_vibration_anomaly.py
"""

import numpy as np
import torch

import mddsp.torch as dsp

FS, N = 20480, 8192


def make_frames(n, faulty, rng):
    t = np.arange(N) / FS
    x = np.empty((n, N), np.float32)
    for i in range(n):
        f_shaft = rng.uniform(25, 35)
        s = sum(rng.uniform(0.2, 1.0) / k * np.sin(2 * np.pi * k * f_shaft * t + rng.uniform(0, 6.3)) for k in range(1, 4))
        s += 0.3 * np.sin(2 * np.pi * rng.uniform(580, 620) * t)
        if faulty:
            bpfo = rng.uniform(90, 120)
            fres = rng.uniform(3000, 4000)
            severity = rng.uniform(0.1, 1.0)
            for t0 in np.arange(rng.uniform(0, 1 / bpfo), t[-1], 1 / bpfo):
                k = t >= t0
                s[k] += severity * np.exp(-(t[k] - t0) * 800) * np.sin(2 * np.pi * fres * (t[k] - t0))
        x[i] = s + 0.2 * rng.standard_normal(N)
    return torch.from_numpy(x)


def features(frames, device):
    with torch.no_grad():
        spec = dsp.rfft(frames.to(device)).abs()                               # CUDA FFT when device is cuda
        bands = spec[:, : N // 2].reshape(len(frames), 64, -1).pow(2).mean(-1).clamp_min(1e-12).log().cpu()
        _, psd = dsp.welch(frames, FS, nperseg=1024)
        f = torch.arange(psd.shape[-1]) * (FS / 1024)
        resonance = psd[:, (f > 2500) & (f < 4500)].sum(-1, keepdim=True).log()
    x = frames.double()
    rms = x.pow(2).mean(-1, keepdim=True).sqrt()
    kurt = ((x - x.mean(-1, keepdim=True)) ** 4).mean(-1, keepdim=True) / x.var(-1, keepdim=True) ** 2
    crest = x.abs().amax(-1, keepdim=True) / rms
    return torch.cat([bands, resonance, rms.log().float(), kurt.float(), crest.float()], dim=-1)


def auc(scores_neg, scores_pos):
    """Probability that a faulty frame scores above a healthy one (ties count half)."""
    neg, pos = np.asarray(scores_neg), np.asarray(scores_pos)
    greater = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(greater + 0.5 * ties)


def main(scale=1.0, seed=0, epochs=300, verbose=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() and "cuda" in __import__("mddsp").backends.available() else "cpu"
    n = max(20, int(200 * scale))
    train = features(make_frames(n, False, rng), device)
    val = features(make_frames(n // 2, False, rng), device)
    test_ok = features(make_frames(n // 2, False, rng), device)
    test_bad = features(make_frames(n // 2, True, rng), device)
    mu, sd = train.mean(0), train.std(0).clamp_min(1e-6)
    z = lambda v: (v - mu) / sd  # noqa: E731
    d = train.shape[1]
    model = torch.nn.Sequential(torch.nn.Linear(d, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4), torch.nn.ReLU(),
                                torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, d))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        loss = (model(z(train)) - z(train)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        err = lambda v: (model(z(v)) - z(v)).pow(2).mean(-1).numpy()  # noqa: E731
        threshold = np.percentile(err(val), 99)
        e_ok, e_bad = err(test_ok), err(test_bad)
    result = {"device": device, "auc": auc(e_ok, e_bad), "detection_rate": float((e_bad > threshold).mean()),
              "false_alarm_rate": float((e_ok > threshold).mean())}
    if verbose:
        print(f"FFT on {device}; features per frame {d}; healthy training frames {n}")
        print(f"AUC {result['auc']:.3f}; at the 99th-percentile threshold: detection "
              f"{result['detection_rate']:.3f}, false alarms {result['false_alarm_rate']:.3f}")
    return result


if __name__ == "__main__":
    main()
