"""Phase 9 controlled experiment: does a mathematically constrained filter
frontend help a classifier?

Task (synthetic, defined exactly here):

- 0.5 s signals at 8 kHz; K = 6 classes.
- Class k is defined by a 120 Hz wide band centred at 600 + 500 k Hz
  (600 ... 3100 Hz). Each signal contains a tone at a uniformly random
  frequency inside its class band, with random phase and a random
  amplitude envelope.
- Each signal also contains a distractor tone at a uniformly random
  frequency in 100-3800 Hz with comparable amplitude, and white Gaussian
  noise. The SNR relative to the class tone is 0 dB for training and
  validation; robustness is tested at -5 and -10 dB.

Three frontends, each producing F = 16 channels; everything else is identical:

- **A, fixed DSP.** mdDSP LearnableFilterBank, mel-spaced initialisation,
  parameters frozen (requires_grad = False).
- **B, standard trainable convolution.** torch.nn.Conv1d(1, F, M), PyTorch's
  default initialisation, no bias, "same" padding.
- **C, constrained mdDSP.** The same LearnableFilterBank as A, trained
  (centre, bandwidth, gain per filter).

Common backbone: squared output -> mean over 256-sample frames (hop 128) ->
log(1e-6 + .) -> Conv1d(F, 32, 3) -> ReLU -> global average -> Linear(32, K).

Common training: 1200 training and 600 validation signals, generated once
per seed; Adam, learning rate 3e-3, batch 64, 25 epochs, 5 seeds; float32,
CPU. The same seed gives the same data, split, backbone initialisation and
batch order for all three frontends.
"""

import argparse
import json
import math
import time

import numpy as np
import torch

import mddsp.torch as dsp

FS, N, K, F, M = 8000, 4000, 6, 16, 65
CENTRES = [600.0 + 500.0 * k for k in range(K)]
HALF_BAND = 60.0


def make_data(n, snr_db, rng):
    t = np.arange(N) / FS
    x = np.empty((n, N), np.float32)
    y = rng.integers(0, K, n)
    for i, c in enumerate(y):
        f = rng.uniform(CENTRES[c] - HALF_BAND, CENTRES[c] + HALF_BAND)
        env = 0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(1, 4) * t + rng.uniform(0, 6.3))
        s = env * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))
        d = rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * rng.uniform(100, 3800) * t + rng.uniform(0, 6.3))
        p = np.mean(s ** 2)
        noise = rng.standard_normal(N) * math.sqrt(p / 10 ** (snr_db / 10))
        x[i] = s + d + noise
    return torch.from_numpy(x), torch.from_numpy(y)


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(F, 32, 3, padding=1)
        self.head = torch.nn.Linear(32, K)

    def forward(self, filtered):                                     # (B, F, N)
        e = filtered.square().unfold(-1, 256, 128).mean(-1)          # (B, F, frames)
        h = torch.relu(self.conv(torch.log(1e-6 + e)))
        return self.head(h.mean(-1))


class ConvFrontend(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, F, M, padding=M // 2, bias=False)

    def forward(self, x):
        return self.conv(x.unsqueeze(1))


class mdDSPFrontend(torch.nn.Module):
    def __init__(self, trainable):
        super().__init__()
        self.bank = dsp.nn.LearnableFilterBank(F, M, FS, init="mel", f_min=100.0, f_max=3900.0, workers=-1)
        for p in self.bank.parameters():
            p.requires_grad_(trainable)

    def forward(self, x):
        return self.bank(x)


def build(kind, seed):
    torch.manual_seed(seed)
    backbone = Backbone()                                            # identical backbone init for every frontend
    torch.manual_seed(seed + 1000)
    front = {"A": lambda: mdDSPFrontend(False), "B": ConvFrontend, "C": lambda: mdDSPFrontend(True)}[kind]()
    return torch.nn.Sequential(front, backbone)


def count(params):
    return sum(p.numel() for p in params if p.requires_grad)


def accuracy(model, x, y):
    with torch.no_grad():
        return float((model(x).argmax(1) == y).float().mean())


def saved_bytes(model, x):
    """Bytes of the distinct storages autograd keeps (a view, e.g. a stride-0
    broadcast, counts its storage once, not numel * element size)."""
    storages = {}

    def pack(t):
        st = t.untyped_storage()
        storages[st.data_ptr()] = st.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model(x).sum()
    return sum(storages.values())


def dominant_frequencies(model, kind):
    front = model[0]
    if kind == "B":
        w = front.conv.weight.detach()[:, 0]                         # (F, M)
        spec = torch.fft.rfft(w, n=4096).abs()
        return (spec.argmax(-1).double() * FS / 4096).tolist()
    return front.bank.centers.detach().double().tolist()


def run(kind, seed, data, epochs, batch):
    (xtr, ytr), (xva, yva), noisy = data
    model = build(kind, seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    gen = torch.Generator().manual_seed(seed + 7)
    curve, grad_norms, step_times = [], [], []
    for _ in range(epochs):
        perm = torch.randperm(len(ytr), generator=gen)
        for i in range(0, len(ytr), batch):
            idx = perm[i:i + batch]
            s = time.perf_counter()
            loss = torch.nn.functional.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            step_times.append(time.perf_counter() - s)
            front = [p for p in model[0].parameters() if p.requires_grad]
            if front:
                grad_norms.append(float(torch.sqrt(sum(p.grad.pow(2).sum() for p in front))))
            opt.step()
        curve.append(accuracy(model, xva, yva))
    # latency of one forward and one backward on a batch, measured separately
    xb, yb = xtr[:batch], ytr[:batch]
    fw, bw = [], []
    for _ in range(5):
        s = time.perf_counter()
        loss = torch.nn.functional.cross_entropy(model(xb), yb)
        fw.append(time.perf_counter() - s)
        s = time.perf_counter()
        loss.backward()
        bw.append(time.perf_counter() - s)
        model.zero_grad()
    g = np.array(grad_norms) if grad_norms else np.array([np.nan])
    return {
        "kind": kind, "seed": seed, "val_accuracy": curve[-1], "curve": curve,
        "epochs_to_90pct_of_final": int(next(i for i, a in enumerate(curve) if a >= 0.9 * curve[-1]) + 1),
        "noise_accuracy": {snr: accuracy(model, xn, yn) for snr, (xn, yn) in noisy.items()},
        "params_frontend": count(model[0].parameters()), "params_total": count(model.parameters()),
        "forward_ms": float(np.median(fw) * 1e3), "backward_ms": float(np.median(bw) * 1e3),
        "train_step_ms_p50": float(np.median(step_times) * 1e3),
        # An independent copy: a slice of xtr would count the whole training set's storage.
        "saved_tensor_MiB": saved_bytes(model, xb.clone()) / 2 ** 20,
        "frontend_grad_norm": {"median": float(np.nanmedian(g)), "max": float(np.nanmax(g)),
                               "p99_over_median": float(np.nanpercentile(g, 99) / np.nanmedian(g)) if grad_norms else None},
        "dominant_frequencies_Hz": dominant_frequencies(model, kind),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--json", default="phase9_experiment.json")
    a = p.parse_args()
    results = []
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        data = (make_data(1200, 0.0, rng), make_data(600, 0.0, rng),
                {snr: make_data(600, snr, rng) for snr in (0.0, -5.0, -10.0)})
        for kind in ("A", "B", "C"):
            r = run(kind, seed, data, a.epochs, 64)
            results.append(r)
            print(f"seed {seed} {kind}: val {r['val_accuracy']:.3f} noise {r['noise_accuracy']} "
                  f"params {r['params_frontend']}/{r['params_total']} step {r['train_step_ms_p50']:.1f} ms "
                  f"fwd {r['forward_ms']:.1f} bwd {r['backward_ms']:.1f} saved {r['saved_tensor_MiB']:.1f} MiB",
                  flush=True)
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump({"config": {"fs": FS, "n": N, "classes": K, "filters": F, "taps": M, "centres": CENTRES,
                              "half_band": HALF_BAND, "epochs": a.epochs, "seeds": a.seeds,
                              "threads": torch.get_num_threads()}, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
