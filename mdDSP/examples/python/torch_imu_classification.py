"""Activity recognition from a 6-channel IMU with mdDSP and PyTorch.

Offline training pipeline (batched tensors):
    recordings (6 channels x samples, 100 Hz) -> low-pass 20 Hz (SOS, per
    channel) -> sliding windows of 2.56 s, hop 1.28 s (Tensor.unfold: a view;
    mdDSP reads the overlapping windows without copying)
    -> per-window RMS normalisation of the gyroscope channels
    -> Welch PSD per window and channel -> log band powers + time statistics
    -> standardisation with training statistics -> MLP.

Streaming inference: one SosFilter(channels=6) keeps the filter state of
every channel across 0.32 s blocks; every 1.28 s the last 2.56 s are
classified. Per-block latency is reported.

Data: synthetic, generated here (no dataset is downloaded): idle (sensor
noise and gravity), walking (~1.8 Hz gait) and running (~2.8 Hz, larger
accelerations), with random amplitude, frequency and noise per recording.

Run:  python examples/python/torch_imu_classification.py
"""

import time

import numpy as np
import torch

import mddsp as npdsp
import mddsp.torch as dsp

FS = 100
WIN, HOP = 256, 128
BANDS = ((0.3, 1.0), (1.0, 2.5), (2.5, 4.0), (4.0, 8.0), (8.0, 20.0))
ACTIVITIES = ("idle", "walking", "running")


def make_recording(activity, seconds, rng):
    t = np.arange(int(seconds * FS)) / FS
    x = np.zeros((6, t.size))
    x[2] += 9.81                                           # gravity on z
    if activity > 0:
        f = rng.uniform(1.6, 2.0) if activity == 1 else rng.uniform(2.6, 3.0)
        amp = rng.uniform(1.5, 3.0) * (1 if activity == 1 else 2.5)
        phase = rng.uniform(0, 6.3, 6)
        for ch in range(6):
            gain = amp * (rng.uniform(0.5, 1.0) if ch < 3 else rng.uniform(0.2, 0.6))
            x[ch] += gain * (np.sin(2 * np.pi * f * t + phase[ch]) + 0.3 * np.sin(4 * np.pi * f * t + 2 * phase[ch]))
    x += rng.uniform(0.02, 0.1) * rng.standard_normal(x.shape)
    return torch.from_numpy(x.astype(np.float32))


def features(windows, workers=-1):
    """windows: (n, 6, WIN) -> (n, 6 * (len(BANDS) + 2)) features."""
    with torch.no_grad():
        gyro = dsp.normalize_rms(windows[:, 3:], rms_db=0.0)              # per window and channel
        w = torch.cat([windows[:, :3], gyro], dim=1)
        f, p = dsp.welch(w, FS, nperseg=128, workers=workers)            # (n, 6, 65)
    bands = [p[..., (f >= lo) & (f < hi)].sum(-1).clamp_min(1e-12).log() for lo, hi in BANDS]
    stats = [w.mean(-1), w.std(-1)]
    return torch.cat([torch.stack(bands, -1), torch.stack(stats, -1)], -1).flatten(1)


def windows_of(recording, sos):
    with torch.no_grad():
        filtered = dsp.sosfilt(sos, recording)                           # (6, samples), per channel
    return filtered.unfold(-1, WIN, HOP).transpose(0, 1)                  # (n_windows, 6, WIN), a view


def main(scale=1.0, seed=0, epochs=60, verbose=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sos = npdsp.filter.butter(4, 20.0, fs=FS)
    per_class = max(4, int(12 * scale))
    data = {split: [] for split in ("train", "test")}
    for split, n in (("train", per_class), ("test", max(2, per_class // 2))):
        for a in range(3):
            for _ in range(n):
                rec = make_recording(a, 60.0, rng)
                w = windows_of(rec, sos)
                data[split].append((features(w), torch.full((w.shape[0],), a)))
    xtr = torch.cat([d[0] for d in data["train"]])
    ytr = torch.cat([d[1] for d in data["train"]])
    xte = torch.cat([d[0] for d in data["test"]])
    yte = torch.cat([d[1] for d in data["test"]])
    mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
    model = torch.nn.Sequential(torch.nn.Linear(xtr.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        loss = torch.nn.functional.cross_entropy(model((xtr - mu) / sd), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model((xte - mu) / sd).argmax(1) == yte).float().mean().item()

    # Streaming inference on a new recording: blocks of 32 samples (0.32 s).
    rec = make_recording(2, 30.0, rng)
    stream_filter = npdsp.filter.SosFilter(sos, np.float32, channels=6)
    history = np.zeros((6, WIN), np.float32)
    since, block_us, decisions = 0, [], []
    for start in range(0, rec.shape[1] - 32 + 1, 32):
        block = rec[:, start:start + 32].numpy()
        s = time.perf_counter()
        y = stream_filter.process(block)                                  # state kept per channel
        history = np.concatenate([history[:, 32:], y], axis=1)
        since += 32
        if since >= HOP:
            since = 0
            with torch.no_grad():
                f = features(torch.from_numpy(history)[None], workers=1)
                decisions.append(int(model((f - mu) / sd).argmax(1)))
        block_us.append((time.perf_counter() - s) * 1e6)
    stream_ok = float(np.mean(np.array(decisions[2:]) == 2))              # after the window has filled
    if verbose:
        print(f"windows: train {len(ytr)}, test {len(yte)}; features per window {xtr.shape[1]}")
        print(f"offline test accuracy {acc:.3f} (chance 0.333)")
        print(f"streaming (running): {stream_ok:.3f} of decisions correct; per-block latency "
              f"p50 {np.percentile(block_us, 50):.0f} us, p99 {np.percentile(block_us, 99):.0f} us "
              "(includes classification every 4th block)")
    return {"accuracy": acc, "stream_accuracy": stream_ok, "block_us_p99": float(np.percentile(block_us, 99))}


if __name__ == "__main__":
    main()
