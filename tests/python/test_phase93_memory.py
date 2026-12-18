"""Phase 9.3: memory ownership, lifetime and concurrency contracts of the
Python layer (docs/guide/memory.md, docs/audit/phase9-memory-safety.md).

Every concurrency test compares each thread's result bit for bit with a
single-threaded reference: the stateless functions share plan caches and
thread pools between threads, and must give identical results."""

import gc
import threading
import weakref

import numpy as np
import pytest

import mddsp as dsp


def _run_threads(fn, n_threads=8, rounds=20):
    errors, barrier = [], threading.Barrier(n_threads)

    def body():
        barrier.wait()
        for _ in range(rounds):
            try:
                fn()
            except AssertionError as e:          # collected, reported after join
                errors.append(e)

    ts = [threading.Thread(target=body) for _ in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors[0]


@pytest.mark.parametrize("name", ["fft", "rfft", "stft", "sosfilt", "welch", "mel", "fir_fft", "resample"])
def test_stateless_functions_are_deterministic_under_concurrency(name):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, 6000))
    sos = dsp.filter.butter(6, 0.1)
    calls = {
        "fft": lambda: dsp.fft(x + 0j, workers=2),
        "rfft": lambda: dsp.rfft(x, workers=3),
        "stft": lambda: dsp.stft(x, nperseg=256, hop=64, workers=2),
        "sosfilt": lambda: dsp.filter.sosfilt(sos, x, workers=2),
        "welch": lambda: dsp.spectral.welch(x, nperseg=256, workers=2)[1],
        "mel": lambda: dsp.audio.mel_spectrogram(x, 16000, n_fft=512, hop_length=128, n_mels=40, workers=2),
        "fir_fft": lambda: dsp.filter.fir_filter(rng.standard_normal(1) * 0 + np.ones(1500) / 1500, x, workers=2),
        "resample": lambda: dsp.audio.resample_poly(x, 3, 2, workers=2),
    }
    f = calls[name]
    ref = f()

    def check():
        np.testing.assert_array_equal(f(), ref)

    _run_threads(check)


def test_results_own_their_memory():
    # Results allocated by the extension (capsule-owned vectors and NumPy
    # buffers) stay valid after every input and plan is gone.
    x = np.random.default_rng(2).standard_normal(4096)
    y = dsp.transforms.dct(x)
    a, k, e = dsp.adaptive.lpc(x, 8)
    plan = dsp.transforms.FftPlan(4096)
    z = plan.forward(x + 0j)
    ref = (y.copy(), a.copy(), z.copy())
    del x, plan
    gc.collect()
    _ = [np.ones(4096) for _ in range(50)]                  # reuse freed memory
    np.testing.assert_array_equal(y, ref[0])
    np.testing.assert_array_equal(a, ref[1])
    np.testing.assert_array_equal(z, ref[2])
    assert y.flags.owndata or y.base is not None


def test_dlpack_import_keeps_the_producer_alive():
    torch = pytest.importorskip("torch")
    t = torch.arange(16, dtype=torch.float64)
    ref = weakref.ref(t)
    y = dsp.filter.fir_filter([1.0], t)                    # read through np.from_dlpack, no copy
    a = dsp._layout.as_array(t)
    del t
    gc.collect()
    assert ref() is not None                               # the NumPy view keeps the tensor alive
    np.testing.assert_array_equal(a, np.arange(16.0))
    del a
    gc.collect()
    np.testing.assert_array_equal(y, np.arange(16.0))


def test_torch_outputs_share_no_memory_with_inputs_and_survive_them():
    torch = pytest.importorskip("torch")
    import mddsp.torch as tdsp
    x = torch.randn(3, 1024, dtype=torch.float64)
    y = tdsp.fft(x)
    s = tdsp.stft(x, nperseg=128)
    ptrs = {x.data_ptr()}
    assert y.data_ptr() not in ptrs and s.data_ptr() not in ptrs
    ref = (y.clone(), s.clone())
    del x
    gc.collect()
    _ = [torch.ones(3, 1024, dtype=torch.float64) for _ in range(20)]
    torch.testing.assert_close(y, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(s, ref[1], rtol=0, atol=0)


def test_cpu_zero_copy_input_is_read_in_place():
    # The documented zero-copy CPU path: a contiguous float64 input is read
    # through a view (no copy of the input), checked by allocation tracing.
    import tracemalloc
    x = np.random.default_rng(3).standard_normal((16, 65536))
    dsp.filter.sosfilt(dsp.filter.butter(4, 0.2), x[:, :64])       # plans and lazy imports
    tracemalloc.start()
    y = dsp.filter.sosfilt(dsp.filter.butter(4, 0.2), x)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1.1 * y.nbytes                                     # the output, no input copy


def test_streaming_filter_state_is_per_object():
    sos = dsp.filter.butter(4, 0.2)
    x = np.random.default_rng(4).standard_normal(8192)
    filters = [dsp.filter.SosFilter(sos) for _ in range(6)]
    want = dsp.filter.sosfilt(sos, x)
    out = [None] * 6

    def run(i):
        out[i] = np.concatenate([filters[i].process(b) for b in np.array_split(x, 7)])

    ts = [threading.Thread(target=run, args=(i,)) for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for o in out:
        np.testing.assert_array_equal(o, want)


@pytest.mark.parametrize("taps, workers", [(9, 1), (33, 1), (129, -1)])
def test_filter_bank_backward_does_not_materialise_the_broadcast_input(taps, workers, monkeypatch):
    # Phase 9.3: the coefficient gradient reshaped the broadcast input into F
    # contiguous rows (an F-fold copy). The broadcast path must not do that,
    # and its gradients must equal the general path's bit for bit.
    torch = pytest.importorskip("torch")
    import mddsp.torch as tdsp
    import mddsp.torch.filters as filters
    bank = tdsp.nn.LearnableFilterBank(16, taps, 16000, dtype=torch.float64, workers=workers)
    x = torch.randn(3, 4000, dtype=torch.float64)

    def grads():
        bank.zero_grad()
        bank(x).pow(2).sum().backward()
        return [p.grad.clone() for p in bank.parameters()]

    monkeypatch.setattr(filters, "_BROADCAST_TAP_GRAD", False)
    reference = grads()
    real_rows_of = filters._rows_of

    def guarded_rows_of(t, dim):
        if 0 in t.stride():
            raise AssertionError("a broadcast tensor was materialised")
        return real_rows_of(t, dim)

    monkeypatch.setattr(filters, "_BROADCAST_TAP_GRAD", True)
    monkeypatch.setattr(filters, "_rows_of", guarded_rows_of)
    for got, want in zip(grads(), reference):
        assert torch.equal(got, want)
