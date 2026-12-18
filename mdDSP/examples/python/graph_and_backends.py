"""Processing graph, threads, CUDA and the cost model in a few lines.

Run: python examples/python/graph_and_backends.py
"""

import time

import numpy as np

import mddsp as dsp

fs, block = 48_000, 256
rng = np.random.default_rng(0)

# --- A graph: low-passed, clipped signal modulated by its own envelope -------
lowpass = dsp.filter.butter(4, 3000, fs=fs, output="sos")
smooth = dsp.filter.butter(1, 20, fs=fs, output="sos")
g = dsp.graph.Graph(block, np.float32)
x = g.input()
wet = g.clip(g.gain(g.sos(x, lowpass), 0.8), -1.0, 1.0)
env = g.offset(g.sos(g.square(g.abs(x)), smooth), 1e-6)
g.output(g.mix(g.product(wet, env), 0.7, x, 0.3))
g.compile()
print(g.describe())
signal = dsp.generate.chirp(100, 1.0, 8000, sample_rate=fs, duration=1.0).astype(np.float32)
out = np.concatenate([g.process(signal[i:i + block]) for i in range(0, len(signal) - block + 1, block)])
print(f"processed {out.size} samples, output RMS {np.sqrt(np.mean(out ** 2)):.4f}")

# --- FFT executors: identical results, different speed ----------------------
batch = (rng.standard_normal((256, 4096)) + 1j * rng.standard_normal((256, 4096))).astype(np.complex64)
print("backends:", dsp.backends.available())
reference = dsp.fft(batch)
for label, kwargs in [("1 thread", {}), ("all threads", {"workers": -1})] + \
        ([("cuda", {"backend": "cuda"})] if "cuda" in dsp.backends.available() else []):
    dsp.fft(batch[:1], **kwargs)  # warm-up: plan creation, CUDA context (tens of ms once)
    t0 = time.perf_counter()
    result = dsp.fft(batch, **kwargs)
    dt = time.perf_counter() - t0
    print(f"{label:12s} {dt * 1e3:7.2f} ms  identical: {np.array_equal(result, reference)}")

# --- The measured cost model ------------------------------------------------
model = dsp.tuning.calibrate(max_log2_points=18)   # smaller grid: about a second
dsp.tuning.set_fft_cost_model(model)
executor, threads, predicted = model.choose(4096, 256, False, dsp._mddsp.DataLocation.host)
print(f"cost model ({model.calibration_seconds:.1f} s calibration): {executor} threads={threads} "
      f"predicted {predicted / 1e6:.2f} ms")
print("auto backend identical:", np.array_equal(dsp.fft(batch, backend="auto"), reference))
