"""Phase 9.6 research-reproducibility study of the Phase 9 controlled experiment
(benchmarks/python/phase9_experiment.py, docs/phase9-report.md section 8).

The task, backbone, optimiser, batch size and the train/validation/noise sets
of phase9_experiment.py are reused unchanged (same generator, same seeds, same
draw order), so seeds 0-4 of configs A, B and C reproduce the original
protocol exactly. On top of that this script adds:

- independent, larger test sets (2000 signals per SNR, separate random
  stream per seed, SNRs 0, -5, -10, -15 dB; the same tones, distractors and
  noise shapes at every SNR, i.e. paired across SNR) with per-sample metadata;
- control test sets at 0 dB that are paired with the standard 0 dB test set
  (same draws): flat envelope, no distractor, no class tone, randomised
  Fourier phase;
- trivial-feature probes (RMS, spectral centroid, ...) and oracle rules;
- ablations (frontend type, initialisation, frontend learning rate, schedule);
- instrumentation of the constrained bank (gradients of centre/bandwidth/
  gain logits, sigmoid saturation, trajectories, loss landscape over centres);
- latency and peak-memory measurements in fresh subprocesses.

Subcommands (run from the repository root, see docs/audit/phase9-research-validation.md):

    python benchmarks/python/phase9_research.py verify      # generator equivalence, determinism
    python benchmarks/python/phase9_research.py probe       # trivial-feature probes
    python benchmarks/python/phase9_research.py train --configs A,B,C --seeds 0-9
    python benchmarks/python/phase9_research.py perf        # latency / peak memory
    python benchmarks/python/phase9_research.py summarize   # tables, CIs, CSV

Threads: torch.set_num_threads(6) and mdDSP workers = 6 everywhere
(the original used 12 torch threads and workers = -1).
"""

import argparse
import ctypes
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import mddsp.torch as dsp
from mddsp.torch.nn import _centre_bandwidth_inverse  # read-only use of the layer's own inverse map

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase9_experiment as P9  # noqa: E402
from phase9_experiment import CENTRES, F, FS, HALF_BAND, K, M, N, Backbone, ConvFrontend, make_data  # noqa: E402

THREADS = 6
WORKERS = 6
F_MIN, F_MAX = 100.0, 3900.0
BASE_LR = 3e-3
BATCH = 64
N_TEST = 2000
TEST_SNRS = (0.0, -5.0, -10.0, -15.0)
CONTROLS = ("flat_envelope", "no_distractor", "no_tone", "phase_randomised")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "performance" / "data" / "phase9_research"

# name -> frontend, initialisation, trained?, frontend learning-rate multiplier, epochs
CONFIGS = {
    "A": dict(front="bank", init="mel", train=False),                 # original A: frozen mel bank
    "B": dict(front="conv", train=True),                              # original B: Conv1d(1, 16, 65)
    "C": dict(front="bank", init="mel", train=True),                  # original C: trained mel bank
    "A_conv": dict(front="fixedconv", init="mel", train=False),       # fixed mel taps through torch conv1d
    "A_linear": dict(front="bank", init="linear", train=False),
    "C_linear": dict(front="bank", init="linear", train=True),
    "A_random": dict(front="bank", init="random", train=False),
    "C_random": dict(front="bank", init="random", train=True),
    "A_oracle": dict(front="bank", init="oracle", train=False),
    "C_oracle": dict(front="bank", init="oracle", train=True),
    "C_lr0.1": dict(front="bank", init="mel", train=True, lr_mult=0.1),
    "C_lr10": dict(front="bank", init="mel", train=True, lr_mult=10.0),
    "B_lr0.1": dict(front="conv", train=True, lr_mult=0.1),
    "B_lr10": dict(front="conv", train=True, lr_mult=10.0),
    "FIR_random": dict(front="fir", init="random", train=True),       # LearnableFIR per filter, N(0, 1/M)
    "FIR_mel": dict(front="fir", init="mel", train=True),             # LearnableFIR, taps = C's initial taps
    "FIR_mel_lr0.1": dict(front="fir", init="mel", train=True, lr_mult=0.1),
    "C_e100": dict(front="bank", init="mel", train=True, epochs=100),
    "C_lr10_e100": dict(front="bank", init="mel", train=True, lr_mult=10.0, epochs=100),
    "B_e100": dict(front="conv", train=True, epochs=100),
}
LANDSCAPE = {"C": (0, 1, 2), "C_lr10": (0, 1, 2), "C_e100": (0, 1, 2)}
RESPONSE_SEEDS = (0,)


# ---------------------------------------------------------------- system probes (Windows)

class _FileTime(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]


def _system_times():
    if os.name != "nt":
        return None
    i, k, u = _FileTime(), _FileTime(), _FileTime()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    v = lambda f: (f.hi << 32) | f.lo  # noqa: E731
    return v(i), v(k), v(u)


class LoadMeter:
    """Average whole-machine CPU utilisation (all processes) between start and read()."""

    def __init__(self):
        self.t0 = _system_times()

    def read(self):
        t1 = _system_times()
        if self.t0 is None or t1 is None:
            return float("nan")
        (i0, k0, u0), (i1, k1, u1) = self.t0, t1
        total = (k1 - k0) + (u1 - u0)                     # kernel time includes idle time
        return 1.0 - (i1 - i0) / total if total > 0 else float("nan")


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def process_memory():
    """(working set, peak working set, private commit, peak private commit) in bytes."""
    c = _PMC()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    ctypes.windll.psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.WorkingSetSize, c.PeakWorkingSetSize, c.PagefileUsage, c.PeakPagefileUsage


# ---------------------------------------------------------------- data

def components(n, rng):
    """All random draws of P9.make_data, in its exact order, kept separately so
    that variants of the same signals can be synthesised."""
    y = rng.integers(0, K, n)
    par = np.empty((n, 7))
    noise = np.empty((n, N))
    for i, c in enumerate(y):
        f = rng.uniform(CENTRES[c] - HALF_BAND, CENTRES[c] + HALF_BAND)
        ef = rng.uniform(1, 4)
        eph = rng.uniform(0, 6.3)
        ph = rng.uniform(0, 6.3)
        da = rng.uniform(0.5, 1.0)
        df = rng.uniform(100, 3800)
        dph = rng.uniform(0, 6.3)
        noise[i] = rng.standard_normal(N)
        par[i] = f, ef, eph, ph, da, df, dph
    return {"y": y, "par": par, "noise": noise}


def synth(comp, snr_db, variant="standard", phase_rng=None):
    """Signals of P9.make_data from stored draws. Variants keep every draw and the
    noise level (noise power is set from the standard class tone's power p):
    flat_envelope - class tone without AM, rescaled to the same power p;
    no_distractor / no_tone - that component removed;
    phase_randomised - standard signal with uniformly random Fourier phases
    (magnitude spectrum, DC and Nyquist kept)."""
    t = np.arange(N) / FS
    n = len(comp["y"])
    x = np.empty((n, N), np.float32)
    for i in range(n):
        f, ef, eph, ph, da, df, dph = comp["par"][i]
        env = 0.6 + 0.4 * np.sin(2 * np.pi * ef * t + eph)
        s = env * np.sin(2 * np.pi * f * t + ph)
        d = da * np.sin(2 * np.pi * df * t + dph)
        p = np.mean(s ** 2)
        noise = comp["noise"][i] * math.sqrt(p / 10 ** (snr_db / 10))
        if variant == "flat_envelope":
            c = np.sin(2 * np.pi * f * t + ph)
            s = c * math.sqrt(p / np.mean(c ** 2))
        elif variant == "no_distractor":
            d = np.zeros_like(d)
        elif variant == "no_tone":
            s = np.zeros_like(s)
        v = s + d + noise
        if variant == "phase_randomised":
            X = np.fft.rfft(v)
            Y = np.abs(X) * np.exp(1j * phase_rng.uniform(0, 2 * np.pi, X.shape))
            Y[0], Y[-1] = X[0], X[-1]
            v = np.fft.irfft(Y, n=N)
        elif variant != "standard" and variant not in ("flat_envelope", "no_distractor", "no_tone"):
            raise ValueError(variant)
        x[i] = v
    return torch.from_numpy(x), torch.from_numpy(comp["y"].copy())


def distractor_category(comp):
    """0: distractor outside every class band, 1: inside the own class band,
    2: inside another class's band (the only case where band content alone is ambiguous)."""
    y, df = comp["y"], comp["par"][:, 5]
    cat = np.zeros(len(y), np.int64)
    for k, c in enumerate(CENTRES):
        inside = np.abs(df - c) <= HALF_BAND
        cat[inside & (y == k)] = 1
        cat[inside & (y != k)] = 2
    return cat


def seed_data(seed, n_test=N_TEST, controls=True):
    rng = np.random.default_rng(seed)                                   # original protocol, same order
    train = make_data(1200, 0.0, rng)
    val = make_data(600, 0.0, rng)
    noisy = {snr: make_data(600, snr, rng) for snr in (0.0, -5.0, -10.0)}
    comp = components(n_test, np.random.default_rng([seed, 96]))        # independent stream
    test = {snr: synth(comp, snr) for snr in TEST_SNRS}
    ctrl = {}
    if controls:
        prng = np.random.default_rng([seed, 97])
        ctrl = {v: synth(comp, 0.0, v, phase_rng=prng) for v in CONTROLS}
    return {"train": train, "val": val, "noisy": noisy, "test": test, "controls": ctrl,
            "test_meta": {"y": comp["y"], "cat": distractor_category(comp), "df": comp["par"][:, 5],
                          "da": comp["par"][:, 4]}}


# ---------------------------------------------------------------- models

def _set_bank(bank, centres, bandwidths):
    a, b = zip(*[_centre_bandwidth_inverse(float(c), float(w), bank.f_min, bank.f_max, bank.delta, fit=0.95)
                 for c, w in zip(centres, bandwidths)])
    with torch.no_grad():
        bank.alpha.copy_(torch.tensor(a))
        bank.beta.copy_(torch.tensor(b))


def make_bank(init, seed):
    bank = dsp.nn.LearnableFilterBank(F, M, FS, init="mel" if init == "mel" else "linear",
                                      f_min=F_MIN, f_max=F_MAX, workers=WORKERS)
    lo, hi = bank.f_min + bank.delta, bank.f_max - bank.delta
    if init == "random":
        g = np.random.default_rng([seed, 2000])
        centres = np.sort(g.uniform(lo + 0.01 * (hi - lo), hi - 0.01 * (hi - lo), F))
        _set_bank(bank, centres, [2 * (F_MAX - F_MIN) / (F + 1)] * F)       # linear init's bandwidth
    elif init == "oracle":
        # 6 narrow filters on the class centres (bandwidth 2.2 delta), 10 wider ones elsewhere
        others = [250.0, 400.0, 850.0, 1350.0, 1850.0, 2350.0, 2850.0, 3350.0, 3550.0, 3700.0]
        centres = sorted(CENTRES + others)
        bws = [2.2 * bank.delta if c in CENTRES else 250.0 for c in centres]
        _set_bank(bank, centres, bws)
    elif init not in ("mel", "linear"):
        raise ValueError(init)
    return bank


class BankFrontend(torch.nn.Module):
    def __init__(self, init, seed, trainable):
        super().__init__()
        self.bank = make_bank(init, seed)
        for p in self.bank.parameters():
            p.requires_grad_(trainable)

    def forward(self, x):
        return self.bank(x)

    def taps(self):
        return self.bank.taps()


class FixedConvFrontend(torch.nn.Module):
    """The initial bank's taps as a constant buffer, applied as the same causal
    FIR with torch.nn.functional.conv1d (no mdDSP operator involved)."""

    def __init__(self, init, seed):
        super().__init__()
        bank = make_bank(init, seed)
        with torch.no_grad():
            self.register_buffer("h", bank.taps().detach().clone())
            x = torch.randn(3, N)
            ref = bank(x)
            err = (self.forward(x) - ref).abs().max() / ref.abs().max()
        if err > 1e-5:
            raise RuntimeError(f"fixed conv frontend differs from the bank: {err}")

    def forward(self, x):
        xp = torch.nn.functional.pad(x.unsqueeze(1), (M - 1, 0))
        return torch.nn.functional.conv1d(xp, self.h.flip(-1).unsqueeze(1))

    def taps(self):
        return self.h


class FIRFrontend(torch.nn.Module):
    """dsp.nn.LearnableFIR with one free 65-tap set per filter (1040 parameters)."""

    def __init__(self, init, seed):
        super().__init__()
        self.fir = dsp.nn.LearnableFIR(M, channels=F, init="random", workers=WORKERS)
        if init == "mel":
            with torch.no_grad():
                self.fir.weight.copy_(make_bank("mel", seed).taps())
        elif init != "random":
            raise ValueError(init)

    def forward(self, x):
        return self.fir(x.unsqueeze(-2).expand(*x.shape[:-1], F, x.shape[-1]))

    def taps(self):
        return self.fir.taps()


class ConvFrontendT(ConvFrontend):
    def taps(self):
        return self.conv.weight[:, 0]          # cross-correlation kernel; |H| is the same as for its flip


def build(name, seed):
    cfg = CONFIGS[name]
    torch.manual_seed(seed)
    backbone = Backbone()                      # identical to the original build()
    torch.manual_seed(seed + 1000)
    kind = cfg["front"]
    if kind == "conv":
        front = ConvFrontendT()
    elif kind == "bank":
        front = BankFrontend(cfg["init"], seed, cfg["train"])
    elif kind == "fixedconv":
        front = FixedConvFrontend(cfg["init"], seed)
    elif kind == "fir":
        front = FIRFrontend(cfg["init"], seed)
    else:
        raise ValueError(kind)
    return torch.nn.Sequential(front, backbone)


def count(params):
    return sum(p.numel() for p in params if p.requires_grad)


def predict(model, x, chunk=250):
    with torch.no_grad():
        return torch.cat([model(x[i:i + chunk]).argmax(1) for i in range(0, len(x), chunk)])


def mean_loss(model, x, y, chunk=300):
    with torch.no_grad():
        return float(sum(torch.nn.functional.cross_entropy(model(x[i:i + chunk]), y[i:i + chunk], reduction="sum")
                         for i in range(0, len(x), chunk)) / len(x))


# ---------------------------------------------------------------- frontend analysis

def responses(taps, step_hz=1.0):
    """|H(f)|^2 on a grid 0..FS/2 (taps (F, M), float64)."""
    n_fft = int(round(FS / step_hz))
    return torch.fft.rfft(taps.detach().double(), n=n_fft).abs().pow(2), FS / n_fft


def frontend_analysis(model, name):
    front = model[0]
    taps = front.taps().detach().double()
    H2, df = responses(taps)
    noise_gain = taps.pow(2).sum(-1)                                  # white-noise power gain
    cidx = [int(round(c / df)) for c in CENTRES]
    tone = H2[:, cidx] / 2.0                                          # unit-amplitude tone power out
    # processing gain of the best channel for each class: tone-to-noise ratio after / before filtering
    gain_db = (10 * torch.log10((H2[:, cidx] / noise_gain.unsqueeze(-1)).max(0).values)).tolist()
    # class discrimination of that best channel: its power at the own class centre over the largest
    # power at another class centre
    disc = []
    for k in range(K):
        j = int((H2[:, cidx[k]] / noise_gain).argmax())
        other = max(float(H2[j, cidx[o]]) for o in range(K) if o != k)
        disc.append(10 * math.log10(float(H2[j, cidx[k]]) / max(other, 1e-300)))
    if CONFIGS[name]["front"] == "bank":
        freqs = front.bank.centers.detach().double().tolist()
        bws = front.bank.bandwidths.detach().double().tolist()
        gains = torch.nn.functional.softplus(front.bank.gamma).detach().double().tolist()
    else:
        freqs = (H2.argmax(-1).double() * df).tolist()
        bws, gains = None, None
    dist = [min(abs(c - f) for f in freqs) for c in CENTRES]
    return {"freqs_Hz": freqs, "bandwidths_Hz": bws, "gains": gains,
            "class_centre_distance_Hz": dist,
            "classes_within_60Hz": int(sum(d <= 60 for d in dist)),
            "classes_within_120Hz": int(sum(d <= 120 for d in dist)),
            "best_channel_processing_gain_dB": gain_db,
            "best_channel_class_discrimination_dB": disc,
            "noise_gain": noise_gain.tolist(),
            "max_tone_power_per_class": tone.max(0).values.tolist()}


def response_curves(model, step_hz=10.0):
    H2, df = responses(model[0].taps(), step_hz)
    return {"step_Hz": df, "dB": [[round(v, 2) for v in row] for row in (10 * torch.log10(H2 + 1e-20)).tolist()]}


def bank_state(bank):
    sa, sb = torch.sigmoid(bank.alpha.detach()), torch.sigmoid(bank.beta.detach())
    return {"centres": bank.centers.detach().tolist(), "bandwidths": bank.bandwidths.detach().tolist(),
            "gains": torch.nn.functional.softplus(bank.gamma.detach()).tolist(),
            "alpha": bank.alpha.detach().tolist(), "beta": bank.beta.detach().tolist(),
            "dsig_alpha": (sa * (1 - sa)).tolist(), "dsig_beta": (sb * (1 - sb)).tolist()}


def landscape(model, x, y, offsets=range(-300, 301, 25)):
    """Training loss when one filter's centre is moved over the class bands,
    everything else fixed (the filter nearest each class centre; its bandwidth kept)."""
    bank = model[0].bank
    a0, b0 = bank.alpha.detach().clone(), bank.beta.detach().clone()
    centres, bws = bank.centers.detach().tolist(), bank.bandwidths.detach().tolist()
    out = []
    base = mean_loss(model, x, y)
    for k, c in enumerate(CENTRES):
        j = int(np.argmin([abs(c - f) for f in centres]))
        losses = []
        for off in offsets:
            a, b = _centre_bandwidth_inverse(c + off, max(bws[j], 2.05 * bank.delta), bank.f_min, bank.f_max,
                                             bank.delta, fit=0.95)
            with torch.no_grad():
                bank.alpha[j] = a
                bank.beta[j] = b
            losses.append(mean_loss(model, x, y))
            with torch.no_grad():
                bank.alpha.copy_(a0)
                bank.beta.copy_(b0)
        best = list(offsets)[int(np.argmin(losses))]
        out.append({"class": k, "filter": j, "filter_centre_Hz": centres[j], "offsets_Hz": list(offsets),
                    "loss": losses, "argmin_offset_Hz": best, "loss_at_current": base,
                    "loss_at_class_centre": losses[list(offsets).index(0)], "min_loss": min(losses)})
    return out


# ---------------------------------------------------------------- training

def run(name, seed, data, return_model=False):
    cfg = CONFIGS[name]
    epochs = cfg.get("epochs", 25)
    lr_mult = cfg.get("lr_mult", 1.0)
    (xtr, ytr), (xva, yva) = data["train"], data["val"]
    model = build(name, seed)
    front_p = [p for p in model[0].parameters() if p.requires_grad]
    groups = [{"params": list(model[1].parameters()), "lr": BASE_LR}]
    if front_p:
        groups.append({"params": front_p, "lr": BASE_LR * lr_mult})
    opt = torch.optim.Adam(groups)
    is_bank = cfg["front"] == "bank" and cfg["train"]
    init_state = bank_state(model[0].bank) if cfg["front"] == "bank" else None
    init_analysis = frontend_analysis(model, name)
    init_resp = response_curves(model) if seed in RESPONSE_SEEDS else None
    gen = torch.Generator().manual_seed(seed + 7)
    curve, curve_m10, train_loss, grad_norms, step_ms, fwbw_ms = [], [], [], [], [], []
    traj, gstats = [], []
    load = LoadMeter()
    t_start = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(len(ytr), generator=gen)
        acc = {n_: [torch.zeros(F, dtype=torch.float64) for _ in range(3)] for n_ in ("alpha", "beta", "gamma")} if is_bank else None
        losses, steps = [], 0
        for i in range(0, len(ytr), BATCH):
            idx = perm[i:i + BATCH]
            s = time.perf_counter()
            loss = torch.nn.functional.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            fwbw_ms.append((time.perf_counter() - s) * 1e3)
            if front_p:
                grad_norms.append(float(torch.sqrt(sum(p.grad.pow(2).sum() for p in front_p))))
            if is_bank:
                for n_ in ("alpha", "beta", "gamma"):
                    g = getattr(model[0].bank, n_).grad.double()
                    acc[n_][0] += g
                    acc[n_][1] += g.abs()
                    acc[n_][2] += g * g
                steps += 1
            opt.step()
            step_ms.append((time.perf_counter() - s) * 1e3)
            losses.append(float(loss.detach()))
        train_loss.append(float(np.mean(losses)))
        with torch.no_grad():
            curve.append(float((predict(model, xva) == yva).float().mean()))
            xn, yn = data["noisy"][-10.0]
            curve_m10.append(float((predict(model, xn) == yn).float().mean()))
        if is_bank:
            traj.append(bank_state(model[0].bank))
            gstats.append({n_: {"mean_abs": (acc[n_][1] / steps).tolist(),
                                "rms": (acc[n_][2] / steps).sqrt().tolist(),
                                "sign_consistency": (acc[n_][0].abs() / acc[n_][1].clamp_min(1e-300)).tolist()}
                           for n_ in ("alpha", "beta", "gamma")})
    train_s = time.perf_counter() - t_start
    train_load = load.read()

    rec = {"config": name, "seed": seed, "epochs": epochs, "lr_mult": lr_mult, "front": cfg["front"],
           "init": cfg.get("init"), "trained": cfg["train"],
           "params_frontend": count(model[0].parameters()), "params_total": count(model.parameters()),
           "params_frontend_all": sum(p.numel() for p in model[0].parameters()),
           "val_accuracy": curve[-1], "curve": curve, "curve_m10_orig": curve_m10, "train_loss": train_loss,
           "epochs_to_90pct_of_final": int(next(i for i, a in enumerate(curve) if a >= 0.9 * curve[-1]) + 1),
           "train_wall_s": train_s, "train_machine_load": train_load,
           "step_ms_p50": float(np.median(step_ms)), "fwbw_ms_p50": float(np.median(fwbw_ms))}
    # original 600-signal sets
    rec["noise_accuracy_orig"] = {str(s): float((predict(model, xn) == yn).float().mean())
                                  for s, (xn, yn) in data["noisy"].items()}
    # independent 2000-signal test sets and paired controls
    meta = data["test_meta"]
    rec["test_accuracy"], rec["test_by_distractor"] = {}, {}
    for snr, (xt, yt) in data["test"].items():
        pred = predict(model, xt)
        ok = (pred == yt).numpy()
        rec["test_accuracy"][str(snr)] = float(ok.mean())
        rec["test_by_distractor"][str(snr)] = {c: float(ok[meta["cat"] == i].mean()) if (meta["cat"] == i).any() else None
                                               for i, c in enumerate(("outside_bands", "own_band", "other_band"))}
        if snr == 0.0:
            rec["confusion_0dB"] = np.bincount(yt.numpy() * K + pred.numpy(), minlength=K * K).reshape(K, K).tolist()
    rec["control_accuracy"] = {v: float((predict(model, xc) == yc).float().mean()) for v, (xc, yc) in data["controls"].items()}
    rec["frontend_init"] = init_analysis
    rec["frontend_final"] = frontend_analysis(model, name)
    if grad_norms:
        g = np.array(grad_norms)
        rec["frontend_grad_norm"] = {"median": float(np.median(g)), "max": float(g.max()),
                                     "p99_over_median": float(np.percentile(g, 99) / np.median(g)),
                                     "per_epoch_median": [float(np.median(g[e * 19:(e + 1) * 19])) for e in range(epochs)]}
    if cfg["front"] == "bank":
        rec["bank_init"] = init_state
        rec["bank_final"] = bank_state(model[0].bank)
    if is_bank:
        rec["bank_trajectory"] = traj
        rec["bank_grad_stats"] = gstats
    if name in LANDSCAPE and seed in LANDSCAPE[name]:
        rec["landscape"] = landscape(model, xtr, ytr)
    resp = None
    if init_resp is not None:
        resp = {"config": name, "seed": seed, "init": init_resp, "final": response_curves(model)}
    rec["wall_s"] = time.perf_counter() - t_start
    return (rec, resp, model) if return_model else (rec, resp)


def parse_seeds(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def done_runs(path):
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {(r["config"], r["seed"]) for r in map(json.loads, f)}


def cmd_train(a):
    OUT.mkdir(parents=True, exist_ok=True)
    runs_path, resp_path = OUT / "runs.jsonl", OUT / "responses.jsonl"
    configs = a.configs.split(",")
    for c in configs:
        if c not in CONFIGS:
            raise SystemExit(f"unknown config {c}")
    done = done_runs(runs_path)
    for seed in parse_seeds(a.seeds):
        todo = [c for c in configs if (c, seed) not in done]
        if not todo:
            continue
        t = time.perf_counter()
        data = seed_data(seed)
        print(f"seed {seed}: data {time.perf_counter() - t:.1f} s", flush=True)
        for c in todo:
            rec, resp = run(c, seed, data)
            with open(runs_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if resp is not None:
                with open(resp_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(resp) + "\n")
            ta = rec["test_accuracy"]
            print(f"seed {seed} {c:12s} val {rec['val_accuracy']:.3f} test0 {ta['0.0']:.3f} -5 {ta['-5.0']:.3f} "
                  f"-10 {ta['-10.0']:.3f} -15 {ta['-15.0']:.3f} ctrl {json.dumps({k: round(v, 3) for k, v in rec['control_accuracy'].items()})} "
                  f"{rec['wall_s']:.0f} s load {rec['train_machine_load']:.2f}", flush=True)
        del data
        gc.collect()


# ---------------------------------------------------------------- verification

def cmd_verify(a):
    res = {}
    for seed in (0, 3):
        x1, y1 = make_data(50, -5.0, np.random.default_rng(seed))
        x2, y2 = synth(components(50, np.random.default_rng(seed)), -5.0)
        res[f"generator_bitwise_equal_seed{seed}"] = bool(torch.equal(x1, x2) and torch.equal(y1, y2))
    # sequential make_data calls consume the stream: the original protocol's sets are disjoint draws
    d = seed_data(0, n_test=200, controls=False)
    xtr = d["train"][0]
    res["train_val_identical_rows"] = int(sum(bool((xtr == v).all(1).any()) for v in d["val"][0]))
    # nearest-neighbour cosine similarity of test signals to the training set (no near-duplicates expected)
    a_ = torch.nn.functional.normalize(d["test"][0.0][0][:200].double(), dim=1)
    b_ = torch.nn.functional.normalize(xtr.double(), dim=1)
    res["max_abs_cosine_test_to_train"] = float((a_ @ b_.T).abs().max())
    # determinism: the same config and seed twice in this process (3 epochs)
    CONFIGS["_det"] = dict(front="bank", init="mel", train=True, epochs=3)
    small = {"train": d["train"], "val": d["val"], "noisy": d["noisy"], "test": {s: (x[:200], y[:200]) for s, (x, y) in d["test"].items()},
             "controls": {}, "test_meta": {k: v[:200] for k, v in d["test_meta"].items()}}
    r1, _ = run("_det", 0, small)
    r2, _ = run("_det", 0, small)
    res["determinism_same_process"] = {"curve_equal": r1["curve"] == r2["curve"],
                                       "train_loss_equal": r1["train_loss"] == r2["train_loss"],
                                       "centres_max_abs_diff_Hz": float(np.max(np.abs(np.subtract(
                                           r1["bank_final"]["centres"], r2["bank_final"]["centres"]))))}
    del CONFIGS["_det"]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "verify.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- probes

def _features(x):
    x = x.double().numpy()
    n = x.shape[1]
    win = np.hanning(n)
    P = np.abs(np.fft.rfft(x * win, axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / FS)
    rms = np.sqrt((x ** 2).mean(1))
    centroid = (P * f).sum(1) / P.sum(1)
    spread = np.sqrt((P * (f - centroid[:, None]) ** 2).sum(1) / P.sum(1))
    zcr = (np.abs(np.diff(np.sign(x), axis=1)) > 0).mean(1)
    fr = np.sqrt(np.stack([(x[:, i:i + 256] ** 2).mean(1) for i in range(0, n - 255, 128)], 1))
    env_cv = fr.std(1) / fr.mean(1)
    band = np.stack([P[:, (f >= c - HALF_BAND) & (f <= c + HALF_BAND)].sum(1) for c in CENTRES], 1)
    peak = f[P.argmax(1)]
    return {"rms": rms[:, None], "log_rms": np.log(rms)[:, None], "centroid": centroid[:, None],
            "centroid_spread": np.stack([centroid, spread], 1), "zcr": zcr[:, None], "envelope_cv": env_cv[:, None],
            "rms_centroid_spread_zcr_envcv": np.stack([np.log(rms), centroid, spread, zcr, env_cv], 1),
            "oracle_band_log_power": np.log(band + 1e-12), "_peak": peak}


def _poly(X, deg):
    return np.concatenate([X ** d for d in range(1, deg + 1)], 1) if X.shape[1] == 1 else X


def fit_logreg(X, y, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = torch.from_numpy((X - mu) / sd)
    yt = torch.from_numpy(np.asarray(y))
    W = torch.zeros(Z.shape[1], K, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Z @ W + b, yt) + l2 * W.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    W, b = W.detach(), b.detach()
    return lambda X2: (torch.from_numpy((X2 - mu) / sd) @ W + b).argmax(1).numpy()


def cmd_probe(a):
    torch.set_num_threads(THREADS)
    seeds = parse_seeds(a.seeds)
    out = {"seeds": seeds, "per_seed": []}
    for seed in seeds:
        d = seed_data(seed)
        ftr = _features(d["train"][0])
        ytr = d["train"][1].numpy()
        sets = {f"test_{s}": d["test"][s] for s in TEST_SNRS}
        sets.update({f"control_{v}": d["controls"][v] for v in CONTROLS})
        feats = {k: _features(x) for k, (x, _) in sets.items()}
        ys = {k: y.numpy() for k, (_, y) in sets.items()}
        res = {"seed": seed}
        for name in ("rms", "log_rms", "centroid", "centroid_spread", "zcr", "envelope_cv",
                     "rms_centroid_spread_zcr_envcv", "oracle_band_log_power"):
            clf = fit_logreg(_poly(ftr[name], 3), ytr)
            res[f"logreg_{name}"] = {k: float((clf(_poly(feats[k][name], 3)) == ys[k]).mean()) for k in sets}
        # label-shuffled control on the oracle features
        clf = fit_logreg(ftr["oracle_band_log_power"], np.random.default_rng([seed, 5]).permutation(ytr))
        res["logreg_oracle_band_shuffled_labels"] = {k: float((clf(feats[k]["oracle_band_log_power"]) == ys[k]).mean()) for k in sets}
        # untrained rules
        cen = np.array(CENTRES)
        res["rule_peak_nearest_class"] = {k: float((np.abs(feats[k]["_peak"][:, None] - cen).argmin(1) == ys[k]).mean()) for k in sets}
        res["rule_max_band_power"] = {k: float((feats[k]["oracle_band_log_power"].argmax(1) == ys[k]).mean()) for k in sets}
        cat = d["test_meta"]["cat"]
        res["test_distractor_category_fraction"] = {c: float((cat == i).mean()) for i, c in enumerate(("outside_bands", "own_band", "other_band"))}
        out["per_seed"].append(res)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in res.items()}), flush=True)
        del d
        gc.collect()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "probe.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------- performance (fresh subprocess per measurement)

def cmd_perf_one(a):
    torch.set_num_threads(THREADS)
    name = a.config
    model = build(name, 0)
    front_p = [p for p in model[0].parameters() if p.requires_grad]
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=BASE_LR)
    x, y = make_data(BATCH, 0.0, np.random.default_rng(12345))
    x1 = x[:1].clone()
    gc.collect()
    ws0, _, pc0, _ = process_memory()
    res = {"config": name, "params_frontend": count(model[0].parameters()), "params_total": count(model.parameters())}
    load = LoadMeter()
    if a.mode == "inference":
        with torch.no_grad():
            for _ in range(20):
                model(x)
    else:
        for _ in range(20):
            loss = torch.nn.functional.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    _, pws, _, ppc = process_memory()
    res[f"peak_working_set_increase_MiB_{a.mode}"] = (pws - ws0) / 2 ** 20
    res[f"peak_private_commit_increase_MiB_{a.mode}"] = (ppc - pc0) / 2 ** 20
    if a.mode == "train":
        res["saved_tensor_MiB"] = P9.saved_bytes(model, x.clone()) / 2 ** 20
        st, fw, bw = [], [], []
        for _ in range(60):
            s = time.perf_counter()
            out = model(x)
            loss = torch.nn.functional.cross_entropy(out, y)
            t1 = time.perf_counter()
            opt.zero_grad()
            loss.backward()
            t2 = time.perf_counter()
            opt.step()
            t3 = time.perf_counter()
            st.append(t3 - s)
            fw.append(t1 - s)
            bw.append(t2 - t1)
        res.update(train_step_ms_p50=float(np.median(st[10:]) * 1e3), train_step_ms_p10=float(np.percentile(st[10:], 10) * 1e3),
                   forward_ms_p50=float(np.median(fw[10:]) * 1e3), backward_ms_p50=float(np.median(bw[10:]) * 1e3))
    else:
        i64, i1 = [], []
        with torch.no_grad():
            for _ in range(60):
                s = time.perf_counter()
                model(x)
                i64.append(time.perf_counter() - s)
            for _ in range(200):
                s = time.perf_counter()
                model(x1)
                i1.append(time.perf_counter() - s)
        res.update(infer_b64_ms_p50=float(np.median(i64[10:]) * 1e3), infer_b64_ms_p10=float(np.percentile(i64[10:], 10) * 1e3),
                   infer_b1_ms_p50=float(np.median(i1[20:]) * 1e3), infer_b1_ms_p10=float(np.percentile(i1[20:], 10) * 1e3))
    res["machine_load"] = load.read()
    print(json.dumps(res))


def cmd_perf(a):
    configs = a.configs.split(",")
    rows = []
    for rnd in range(a.rounds):
        for c in configs:
            for mode in ("inference", "train"):
                p = subprocess.run([sys.executable, __file__, "perf-one", "--config", c, "--mode", mode],
                                   capture_output=True, text=True, check=True)
                r = json.loads(p.stdout.strip().splitlines()[-1])
                r.update(round=rnd, mode=mode)
                rows.append(r)
                print(json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "perf.json", "w", encoding="utf-8") as f:
        json.dump({"threads": THREADS, "workers": WORKERS, "batch": BATCH, "rows": rows}, f, indent=1)


# ---------------------------------------------------------------- summary

def tci(v):
    """mean, sample sd, 95 % t-interval half-width over seeds."""
    from scipy import stats
    v = np.asarray([x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    n = len(v)
    if n == 0:
        return None
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    hw = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": float(v.mean()), "sd": sd, "ci95_halfwidth": hw, "min": float(v.min()), "max": float(v.max())}


def cmd_summarize(a):
    with open(OUT / "runs.jsonl", encoding="utf-8") as f:
        runs = [json.loads(l) for l in f]
    by = {}
    for r in runs:
        by.setdefault(r["config"], {})[r["seed"]] = r
    metrics = {
        "val_0dB_orig600": lambda r: r["val_accuracy"],
        **{f"orig600_{s}dB": (lambda s: lambda r: r["noise_accuracy_orig"][s])(s) for s in ("0.0", "-5.0", "-10.0")},
        **{f"test2000_{s}dB": (lambda s: lambda r: r["test_accuracy"][s])(s) for s in ("0.0", "-5.0", "-10.0", "-15.0")},
        **{f"control_{v}": (lambda v: lambda r: r["control_accuracy"].get(v))(v) for v in CONTROLS},
        **{f"test0dB_distractor_{c}": (lambda c: lambda r: r["test_by_distractor"]["0.0"][c])(c) for c in ("outside_bands", "own_band", "other_band")},
        **{f"test-10dB_distractor_{c}": (lambda c: lambda r: r["test_by_distractor"]["-10.0"][c])(c) for c in ("outside_bands", "own_band", "other_band")},
        "classes_within_60Hz_final": lambda r: r["frontend_final"]["classes_within_60Hz"],
        "classes_within_120Hz_final": lambda r: r["frontend_final"]["classes_within_120Hz"],
        "mean_class_centre_distance_Hz_final": lambda r: float(np.mean(r["frontend_final"]["class_centre_distance_Hz"])),
        "mean_best_channel_processing_gain_dB_final": lambda r: float(np.mean(r["frontend_final"]["best_channel_processing_gain_dB"])),
        "mean_best_channel_class_discrimination_dB_final": lambda r: float(np.mean(r["frontend_final"]["best_channel_class_discrimination_dB"])),
        "epochs_to_90pct_of_final": lambda r: r["epochs_to_90pct_of_final"],
        "val_after_epoch1": lambda r: r["curve"][0],
        "val_after_epoch5": lambda r: r["curve"][4],
        "step_ms_p50_during_training": lambda r: r["step_ms_p50"],
        "train_machine_load": lambda r: r["train_machine_load"],
        "train_wall_s": lambda r: r["train_wall_s"],
    }
    summary = {"configs": {}, "paired": {}}
    for c, rs in by.items():
        seeds = sorted(rs)
        any_r = rs[seeds[0]]
        summary["configs"][c] = {"seeds": seeds, "params_frontend": any_r["params_frontend"],
                                 "params_total": any_r["params_total"], "params_frontend_all": any_r["params_frontend_all"],
                                 "epochs": any_r["epochs"], "lr_mult": any_r["lr_mult"],
                                 "metrics": {m: tci([fn(rs[s]) for s in seeds]) for m, fn in metrics.items()},
                                 "per_seed": {m: [fn(rs[s]) for s in seeds] for m, fn in metrics.items()
                                              if m.startswith(("val_", "orig600", "test2000", "control_"))}}
    pairs = [("C", "A"), ("B", "C"), ("B", "A"), ("A_conv", "A"), ("C_linear", "A_linear"), ("C_random", "A_random"),
             ("C_oracle", "A_oracle"), ("A_oracle", "A"), ("A_linear", "A"), ("C_lr10", "C"), ("C_lr0.1", "C"),
             ("FIR_mel", "C"), ("FIR_mel", "A"), ("FIR_mel", "B"), ("FIR_random", "B"), ("B_lr0.1", "B"), ("B_lr10", "B"),
             ("FIR_mel_lr0.1", "FIR_mel"), ("FIR_mel_lr0.1", "C"), ("FIR_mel_lr0.1", "B_lr0.1"), ("C_lr10", "B_lr0.1"), ("A_linear", "B_lr0.1"),
             ("C_e100", "C"), ("C_lr10_e100", "C"), ("B_e100", "B")]
    for x_, y_ in pairs:
        if x_ in by and y_ in by:
            common = sorted(set(by[x_]) & set(by[y_]))
            summary["paired"][f"{x_}-{y_}"] = {
                "seeds": common,
                **{m: tci([metrics[m](by[x_][s]) - metrics[m](by[y_][s]) for s in common])
                   for m in ("val_0dB_orig600", "test2000_0.0dB", "test2000_-5.0dB", "test2000_-10.0dB", "test2000_-15.0dB")}}
    # comparison with the original Phase 9 JSON (seeds 0-4, A/B/C)
    orig_path = ROOT / "docs" / "performance" / "data" / "phase9_experiment.json"
    if orig_path.exists():
        with open(orig_path, encoding="utf-8") as f:
            orig = json.load(f)["results"]
        comp = []
        for o in orig:
            r = by.get(o["kind"], {}).get(o["seed"])
            if r:
                comp.append({"config": o["kind"], "seed": o["seed"], "orig_val": o["val_accuracy"], "new_val": r["val_accuracy"],
                             **{f"orig_{s}": o["noise_accuracy"][s] for s in o["noise_accuracy"]},
                             **{f"new_{s}": r["noise_accuracy_orig"][s] for s in r["noise_accuracy_orig"]},
                             "orig_freqs": o["dominant_frequencies_Hz"], "new_freqs": r["frontend_final"]["freqs_Hz"]})
        summary["reproduction_vs_phase9_json"] = comp
    summary["compute"] = {"total_train_wall_s": float(sum(r["wall_s"] for r in runs)), "runs": len(runs)}
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    cols = ["config", "seed", "epochs", "lr_mult", "params_frontend", "params_total", "val_0dB_orig600",
            "orig600_0.0dB", "orig600_-5.0dB", "orig600_-10.0dB", "test2000_0.0dB", "test2000_-5.0dB", "test2000_-10.0dB",
            "test2000_-15.0dB"] + [f"control_{v}" for v in CONTROLS] + ["classes_within_60Hz_final", "classes_within_120Hz_final",
                                                                      "step_ms_p50_during_training", "train_machine_load"]
    with open(OUT / "runs_summary.csv", "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in sorted(runs, key=lambda r: (r["config"], r["seed"])):
            vals = [r["config"], r["seed"], r["epochs"], r["lr_mult"], r["params_frontend"], r["params_total"]]
            vals += [metrics[m](r) for m in cols[6:]]
            f.write(",".join("" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)) for v in vals) + "\n")
    # console table
    for c in CONFIGS:
        if c not in summary["configs"]:
            continue
        m = summary["configs"][c]["metrics"]
        fmt = lambda k: f"{m[k]['mean']:.3f}±{m[k]['ci95_halfwidth']:.3f}" if m.get(k) else "-"  # noqa: E731
        print(f"{c:12s} n={m['val_0dB_orig600']['n']:2d} val {fmt('val_0dB_orig600')} | test 0 {fmt('test2000_0.0dB')} "
              f"-5 {fmt('test2000_-5.0dB')} -10 {fmt('test2000_-10.0dB')} -15 {fmt('test2000_-15.0dB')} | "
              f"flat {fmt('control_flat_envelope')} nodist {fmt('control_no_distractor')} notone {fmt('control_no_tone')} "
              f"phase {fmt('control_phase_randomised')}")
    for k, v in summary["paired"].items():
        print(k, {m: f"{v[m]['mean']:+.3f}±{v[m]['ci95_halfwidth']:.3f}" for m in v if m != "seeds" and v[m]})
    print("compute", summary["compute"])


def cmd_analyze(a):
    """Diagnostics of the frontends from runs.jsonl -> analysis.json."""
    with open(OUT / "runs.jsonl", encoding="utf-8") as f:
        runs = [json.loads(l) for l in f]
    span = (F_MAX - 0.5 * FS / M) - (F_MIN + 0.5 * FS / M)            # hi - lo of the centre map (Hz)
    med = lambda v: float(np.median(v))  # noqa: E731
    out = {}
    for c in CONFIGS:
        rs = sorted((r for r in runs if r["config"] == c), key=lambda r: r["seed"])
        if not rs:
            continue
        e = {"seeds": [r["seed"] for r in rs]}
        for when in ("init", "final"):
            fa = [r[f"frontend_{when}"] for r in rs]
            e[f"classes_within_60Hz_{when}"] = [x["classes_within_60Hz"] for x in fa]
            e[f"classes_within_120Hz_{when}"] = [x["classes_within_120Hz"] for x in fa]
            e[f"mean_class_distance_Hz_{when}"] = tci([float(np.mean(x["class_centre_distance_Hz"])) for x in fa])
            e[f"processing_gain_dB_{when}"] = tci([float(np.mean(x["best_channel_processing_gain_dB"])) for x in fa])
            e[f"class_discrimination_dB_{when}"] = tci([float(np.mean(x["best_channel_class_discrimination_dB"])) for x in fa])
            e[f"noise_gain_median_{when}"] = tci([med(x["noise_gain"]) for x in fa])
        if "bank_trajectory" in rs[0]:
            steps = rs[0]["epochs"] * math.ceil(1200 / BATCH)
            lr = BASE_LR * rs[0]["lr_mult"]
            mv, ratio, sat_a0, sat_a1, sat_b0, sat_b1 = [], [], [], [], [], []
            g = {n_: {ep: [] for ep in ("first", "fifth", "last")} for n_ in ("alpha", "beta", "gamma")}
            sc = {n_: {ep: [] for ep in ("first", "last")} for n_ in ("alpha", "beta", "gamma")}
            ghz = {ep: [] for ep in ("first", "last")}
            gains_final, bw_ratio = [], []
            for r in rs:
                b0, b1, tr, gs = r["bank_init"], r["bank_final"], r["bank_trajectory"], r["bank_grad_stats"]
                d = np.abs(np.subtract(b1["centres"], b0["centres"]))
                mv.append(d.tolist())
                # Adam moves a logit by at most ~lr per step, so the centre by <= lr * span * max s'(alpha) per step
                smax = np.max([b0["dsig_alpha"]] + [t["dsig_alpha"] for t in tr], 0)
                ratio.append((d / (steps * lr * span * smax)).tolist())
                sat_a0.append(float(np.mean(np.array(b0["dsig_alpha"]) < 0.05)))
                sat_a1.append(float(np.mean(np.array(b1["dsig_alpha"]) < 0.05)))
                sat_b0.append(float(np.mean(np.array(b0["dsig_beta"]) < 0.05)))
                sat_b1.append(float(np.mean(np.array(b1["dsig_beta"]) < 0.05)))
                for n_ in g:
                    for ep, i in (("first", 0), ("fifth", min(4, len(gs) - 1)), ("last", len(gs) - 1)):
                        g[n_][ep].append(med(gs[i][n_]["mean_abs"]))
                    for ep, i in (("first", 0), ("last", len(gs) - 1)):
                        sc[n_][ep].append(med(gs[i][n_]["sign_consistency"]))
                # loss gradient per Hz of centre: |dL/dalpha| / (span * s'(alpha)) (alpha path only)
                for ep, i in (("first", 0), ("last", len(gs) - 1)):
                    ghz[ep].append(med(np.array(gs[i]["alpha"]["mean_abs"]) / (span * np.array(tr[i]["dsig_alpha"]))))
                gains_final.append([min(b1["gains"]), max(b1["gains"])])
                bw_ratio.append(med(np.array(b1["bandwidths"]) / np.array(b0["bandwidths"])))
            e["centre_movement_Hz"] = {"median_per_seed": [med(m) for m in mv], "max_per_seed": [float(max(m)) for m in mv]}
            e["movement_over_adam_bound"] = {"median_per_seed": [med(x) for x in ratio], "max_per_seed": [float(max(x)) for x in ratio]}
            e["frac_filters_alpha_saturated_init_final"] = [sat_a0, sat_a1]
            e["frac_filters_beta_saturated_init_final"] = [sat_b0, sat_b1]
            e["median_abs_grad"] = g
            e["median_sign_consistency"] = sc
            e["median_abs_grad_per_Hz_centre"] = ghz
            e["gain_range_final"] = gains_final
            e["median_bandwidth_ratio_final_over_init"] = bw_ratio
        ls = [r["landscape"] for r in rs if "landscape" in r]
        if ls:
            e["landscape"] = [{"seed": r["seed"],
                               "argmin_offset_from_class_centre_Hz": [x["argmin_offset_Hz"] for x in r["landscape"]],
                               "filter_offset_from_class_centre_Hz": [round(x["filter_centre_Hz"] - CENTRES[x["class"]], 1) for x in r["landscape"]],
                               "loss_current": r["landscape"][0]["loss_at_current"],
                               "loss_at_class_centre": [x["loss_at_class_centre"] for x in r["landscape"]],
                               "loss_min": [x["min_loss"] for x in r["landscape"]]}
                              for r in rs if "landscape" in r]
        out[c] = e
    with open(OUT / "analysis.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for c, e in out.items():
        line = (f"{c:12s} within60 init {e['classes_within_60Hz_init'][:1]} final {e['classes_within_60Hz_final']} | "
                f"PG dB {e['processing_gain_dB_init']['mean']:.1f}->{e['processing_gain_dB_final']['mean']:.1f} | "
                f"disc dB {e['class_discrimination_dB_init']['mean']:.1f}->{e['class_discrimination_dB_final']['mean']:.1f}")
        if "centre_movement_Hz" in e:
            line += (f" | move med {np.median(e['centre_movement_Hz']['median_per_seed']):.0f} Hz, max {max(e['centre_movement_Hz']['max_per_seed']):.0f}"
                     f" | move/bound med {np.median(e['movement_over_adam_bound']['median_per_seed']):.2f}"
                     f" | sc_alpha {np.median(e['median_sign_consistency']['alpha']['first']):.2f}->{np.median(e['median_sign_consistency']['alpha']['last']):.2f}")
        print(line)
        for l in e.get("landscape", []):
            print("   landscape seed", l["seed"], "argmin", l["argmin_offset_from_class_centre_Hz"], "filter at", l["filter_offset_from_class_centre_Hz"],
                  f"loss cur {l['loss_current']:.3f} min {[round(v, 3) for v in l['loss_min']]}")


def _log_features(model, x, chunk=250):
    """The backbone's input: log(1e-6 + frame energy), (n, F, frames)."""
    with torch.no_grad():
        return torch.cat([torch.log(1e-6 + model[0](x[i:i + chunk]).square().unfold(-1, 256, 128).mean(-1))
                          for i in range(0, len(x), chunk)])


def _backbone_from_features(model, L):
    bb = model[1]
    with torch.no_grad():
        return bb.head(torch.relu(bb.conv(L)).mean(-1)).argmax(1)


def cmd_shift(a):
    """Retrain configs (training is deterministic, so this reproduces the models of
    runs.jsonl; the test accuracies are compared) and measure how the backbone's
    log-energy features move from 0 dB to -10 / -15 dB on the paired test sets.
    Diagnostic only: 'recentred' subtracts the per-channel mean feature shift,
    measured on the test sets themselves, before the backbone (not a valid method,
    it shows whether the drop is a level shift or a loss of information)."""
    with open(OUT / "runs.jsonl", encoding="utf-8") as f:
        ref = {(r["config"], r["seed"]): r["test_accuracy"] for r in map(json.loads, f)}
    out = []
    for seed in parse_seeds(a.seeds):
        data = seed_data(seed, controls=False)
        for c in a.configs.split(","):
            _, _, model = run(c, seed, data, return_model=True)
            L0 = _log_features(model, data["test"][0.0][0])
            y = data["test"][0.0][1]
            l0 = L0.mean(-1)
            row = {"config": c, "seed": seed}
            for snr in (-10.0, -15.0):
                L1 = _log_features(model, data["test"][snr][0])
                l1 = L1.mean(-1)
                ratio = ((l1 - l0).mean(0) / l0.std(0)).abs()
                d = (L1.mean((0, 2)) - L0.mean((0, 2))).view(1, F, 1)
                row[str(snr)] = {"accuracy": float((_backbone_from_features(model, L1) == y).float().mean()),
                                 "accuracy_recentred_diagnostic": float((_backbone_from_features(model, L1 - d) == y).float().mean()),
                                 "mean_shift_over_spread_median": float(ratio.median()),
                                 "mean_shift_over_spread_max": float(ratio.max()),
                                 "mean_shift_nats_median": float((l1 - l0).mean(0).median())}
            row["accuracy_0dB"] = float((_backbone_from_features(model, L0) == y).float().mean())
            r0 = ref.get((c, seed))
            row["reproduces_runs_jsonl"] = None if r0 is None else bool(
                abs(r0["0.0"] - row["accuracy_0dB"]) < 1e-6 and abs(r0["-10.0"] - row["-10.0"]["accuracy"]) < 1e-6)  # float32 vs float64 means
            out.append(row)
            print(json.dumps(row), flush=True)
        del data
        gc.collect()
    with open(OUT / "shift.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


def main():
    torch.set_num_threads(THREADS)
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("train")
    s.add_argument("--configs", default="A,B,C")
    s.add_argument("--seeds", default="0-9")
    sub.add_parser("verify")
    s = sub.add_parser("probe")
    s.add_argument("--seeds", default="0-4")
    s = sub.add_parser("perf")
    s.add_argument("--configs", default="A,A_conv,B,C,FIR_random")
    s.add_argument("--rounds", type=int, default=3)
    s = sub.add_parser("perf-one")
    s.add_argument("--config", required=True)
    s.add_argument("--mode", choices=("inference", "train"), required=True)
    sub.add_parser("summarize")
    sub.add_parser("analyze")
    s = sub.add_parser("shift")
    s.add_argument("--configs", default="A,A_linear,B,B_lr0.1,C,C_lr10,FIR_mel")
    s.add_argument("--seeds", default="0-2")
    a = p.parse_args()
    {"train": cmd_train, "verify": cmd_verify, "probe": cmd_probe, "perf": cmd_perf, "perf-one": cmd_perf_one,
     "summarize": cmd_summarize, "analyze": cmd_analyze, "shift": cmd_shift}[a.cmd](a)


if __name__ == "__main__":
    main()
