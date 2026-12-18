"""Semantics of the Python API: conventions, dtypes, argument checking.

Numerical accuracy is tested in tests/numerical against an exact reference.
Comparisons with NumPy here only need to separate a convention mismatch (sign,
scaling: an O(1) relative difference) from rounding (below 1e-13 for float64
and 1e-5 for float32 at these sizes, see docs/performance/phase1-report.md).
"""

import threading

import numpy as np
import pytest

import mddsp as dsp

CONVENTION_TOL = {np.complex64: 1e-4, np.complex128: 1e-10}


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def signal(n, dtype=np.complex128, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dtype)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("norm", [None, "backward", "ortho", "forward"])
@pytest.mark.parametrize("n", [1, 2, 16, 1024])
def test_fft_and_ifft_follow_numpy_conventions(dtype, norm, n):
    x = signal(n, dtype)
    assert rel(dsp.fft(x, norm=norm), np.fft.fft(x.astype(np.complex128), norm=norm)) < CONVENTION_TOL[dtype]
    assert rel(dsp.ifft(x, norm=norm), np.fft.ifft(x.astype(np.complex128), norm=norm)) < CONVENTION_TOL[dtype]


@pytest.mark.parametrize("n", [1, 3, 10, 17, 64])
def test_dft_any_length_follows_numpy_conventions(n):
    x = signal(n)
    assert rel(dsp.dft(x), np.fft.fft(x)) < CONVENTION_TOL[np.complex128]
    assert rel(dsp.idft(dsp.dft(x)), x) < CONVENTION_TOL[np.complex128]


@pytest.mark.parametrize(
    "dtype, expected",
    [
        (np.float32, np.complex64),
        (np.complex64, np.complex64),
        (np.float16, np.complex64),
        (np.float64, np.complex128),
        (np.complex128, np.complex128),
        (np.int16, np.complex128),
        (np.int64, np.complex128),
        (np.bool_, np.complex128),
    ],
)
def test_output_precision_follows_input(dtype, expected):
    x = np.arange(8).astype(dtype)
    assert dsp.fft(x).dtype == expected
    assert dsp.dft(x).dtype == expected


def test_real_input_spectrum_is_hermitian():
    x = np.random.default_rng(1).standard_normal(256)
    y = dsp.fft(x)
    np.testing.assert_allclose(y[1:][::-1], np.conj(y[1:]), rtol=0, atol=1e-12)


def test_accepts_lists_and_non_contiguous_arrays():
    x = signal(32)
    assert rel(dsp.fft(list(x)), np.fft.fft(x)) < 1e-12
    strided = signal(64)[::2]
    assert rel(dsp.fft(strided), np.fft.fft(strided)) < 1e-12


def test_input_is_not_modified():
    x = signal(64)
    copy = x.copy()
    dsp.fft(x)
    dsp.FftPlan(64).forward(x)
    np.testing.assert_array_equal(x, copy)


@pytest.mark.parametrize("n, algorithm", [(3, "mixed_radix"), (6, "mixed_radix"), (1000, "mixed_radix"),
                                          (17, "bluestein"), (1009, "bluestein"), (1024, "radix2")])
def test_fft_accepts_any_length(n, algorithm):
    x = signal(n)
    assert rel(dsp.fft(x), np.fft.fft(x)) < 1e-12
    assert dsp.FftPlan(n).algorithm == algorithm


@pytest.mark.parametrize("func", [dsp.fft, dsp.ifft, dsp.dft, dsp.idft])
def test_rejects_bad_inputs(func):
    with pytest.raises(ValueError, match="empty"):
        func(np.zeros(0))
    with pytest.raises(TypeError):
        func(np.array(["a", "b"]))
    with pytest.raises(ValueError, match="norm"):
        func(np.zeros(4), norm="unitary")


@pytest.mark.parametrize("func", [dsp.dft, dsp.idft])
def test_reference_dft_is_one_dimensional(func):
    with pytest.raises(ValueError, match="1-D"):
        func(np.zeros((4, 4)))


def test_plan_writes_into_out_without_reallocating():
    plan = dsp.FftPlan(256)
    x = signal(256)
    out = np.empty(256, dtype=np.complex128)
    result = plan.forward(x, out=out)
    assert result is out
    assert rel(out, np.fft.fft(x)) < 1e-12
    back = plan.inverse(out)
    assert rel(back, x) < 1e-12


def test_plan_properties_and_repr():
    plan = dsp.FftPlan(64, dtype=np.complex64, traversal="recursive")
    assert plan.size == 64
    assert plan.dtype == np.complex64
    assert plan.traversal == "recursive"
    assert "recursive" in repr(plan)


def test_plan_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        dsp.FftPlan(0)
    with pytest.raises(TypeError):
        dsp.FftPlan(64, dtype=np.float64)
    with pytest.raises(ValueError):
        dsp.FftPlan(64, traversal="breadth-first")
    plan32 = dsp.FftPlan(8, dtype=np.complex64)
    with pytest.raises(TypeError, match="losing precision"):
        plan32.forward(np.zeros(8, dtype=np.complex128))
    plan = dsp.FftPlan(8)
    with pytest.raises(ValueError):
        plan.forward(np.zeros(16))
    with pytest.raises(TypeError):
        plan.forward(np.zeros(8), out=np.empty(8, dtype=np.complex64))
    with pytest.raises(ValueError, match="C-contiguous"):
        plan.forward(np.zeros(8), out=np.empty(16, dtype=np.complex128)[::2])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_traversals_give_bit_identical_results(dtype):
    x = signal(4096, dtype, seed=3)
    a = dsp.FftPlan(4096, dtype=dtype, traversal="iterative").forward(x)
    b = dsp.FftPlan(4096, dtype=dtype, traversal="recursive").forward(x)
    np.testing.assert_array_equal(a, b)


def test_shared_plan_across_threads_matches_serial_results():
    plan = dsp.FftPlan(8192)
    inputs = [signal(8192, seed=s) for s in range(8)]
    expected = [plan.forward(x) for x in inputs]
    failures = []

    def worker(i):
        out = np.empty(8192, dtype=np.complex128)
        for _ in range(50):
            plan.forward(inputs[i], out=out)
            if not np.array_equal(out, expected[i]):
                failures.append(i)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert failures == []
