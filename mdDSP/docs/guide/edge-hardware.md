# ARM64 and edge hardware

CPU tests have run on hosted Linux and macOS ARM64 runners. Physical edge
boards, including Jetson, have not been validated. See the recorded
[CI results before the rename](https://github.com/mizgin8240/OpenDSP/actions/runs/50273420271).

## What is the same on every platform

- **The C++20 sources and the Python package** are platform-neutral. The only
  platform-specific code is the SIMD kernels and the optional CUDA backend.
- **The scalar kernels** (portable C++) are used wherever no SIMD kernel
  exists. They define the reference operation order.
- **The floating-point model:** contractions into fused multiply-add and
  fast-math are rejected at configure time (`cmake/mdDSPCompilerOptions.cmake`).

## What differs on ARM64

| Component | x86-64 (validated) | AArch64 |
|---|---|---|
| Radix-2 complex FFT | AVX2 / AVX-512 kernels | NEON kernel (`src/transforms/kernels_neon.cpp`), selected automatically. **Verified in CI** on a GitHub-hosted `ubuntu-24.04-arm` runner with GCC 13 (run 49997696345): bit-identical to the scalar path in `test_simd.cpp`. Not run on physical edge hardware. |
| FIR direct form | AVX2 kernel | NEON kernel (`src/filters/fir_kernels_neon.cpp`), **verified in CI** as above (`Simd.FirKernelsAreBitIdentical` ran, not skipped) |
| Mixed-radix and Bluestein FFT, real FFT post-processing, IIR, features | scalar | scalar (same code) |
| Thread pool | validated (Windows) | same code; Linux x86-64 ThreadSanitizer passed in the recorded CI run |
| CUDA backend | validated on an RTX 5070 | Jetson only (below); untested |

The NEON kernels are written to perform the scalar kernels' operations in the
same order, so they should give the same bits as the scalar path on the same
platform. On Linux AArch64 this is now verified in CI: `ctest` ran on a
GitHub-hosted `ubuntu-24.04-arm` runner, where `tests/unit/test_simd.cpp`
compares the kernels with the scalar path using memcmp (`Simd.AArch64SelectsNeon` also checks automatic selection).
Still open: physical edge boards and a comparison of outputs
against an x86-64 run. Across platforms,
the twiddle factors come from the host C library's `sin`/`cos`, so the last
bits may differ between operating systems even where the kernels match.

## Generic ARM64 Linux (Graviton, Ampere, Raspberry Pi 5, ...)

```sh
python3 -m pip install cmake ninja
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMDDSP_ENABLE_CUDA=OFF
cmake --build build && ctest --test-dir build --output-on-failure
python3 -m pip install ".[test]" && python3 -m pytest -q
```

- **Requirements:** GCC ≥ 11 or Clang ≥ 16 (C++20 concepts and `<span>`), and
  CMake ≥ 3.21.
- **Performance:** the AVX-tuned constants do not apply, namely the FFT
  executor cost model (ADR-0016) and the FIR crossover. Calibrate the graph's
  FIR cost model on the device (`mddsp.tuning`) before relying on
  `method="auto"` timings.
- **PyTorch layer:** works with any CPU build of PyTorch ≥ 2.4 for aarch64;
  the CUDA kernels are not available there.

## Apple Silicon (macOS arm64)

```sh
xcode-select --install          # Apple Clang
python3 -m pip install cmake ninja
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMDDSP_ENABLE_CUDA=OFF
cmake --build build && ctest --test-dir build --output-on-failure
```

- **Compiler:** Apple Clang must support C++20 `<span>` and concepts (Xcode 15
  or later). The project rejects `-ffast-math`. Do not add it through
  `CMAKE_CXX_FLAGS`.
- **GPU:** there is no GPU backend for macOS. The Metal backend is a design
  only (ADR-0017). `backend="cuda"` raises.
- **Threads:** the pool uses `std::thread`. The OS schedules threads across
  performance and efficiency cores, so per-thread timings vary more than on a
  homogeneous x86 CPU.
- **CI:** C++ and Python jobs on `macos-26` passed in the recorded run.
- **On your own Mac:** `tools/validate-macos-arm64.sh` checks that the
  machine is Apple Silicon, builds and tests the C++ library and the Python
  package natively, and writes a log to attach to a report.

## NVIDIA Jetson Orin

Requirements:
- **JetPack** with CUDA 12.x or later. Orin is compute capability 8.7.
- **Toolchain:** GCC ≥ 11 and CMake ≥ 3.21. JetPack 6 ships GCC 11; on an older
  JetPack, install a newer CMake from pip.
- **CPU kernels:** the NEON kernels (above) are built automatically, and the
  remaining paths are scalar. They have run on a GitHub-hosted Linux AArch64
  runner (above), never on a Jetson.
- **CUDA kernels:** the complex FFT for power-of-two lengths (and, through
  `mddsp.torch`, rfft/irfft), as on desktop GPUs. They were compiled and
  run only for sm_120 (RTX 5070); sm_87 has not been compiled.

```sh
python3 -m pip install cmake ninja
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DMDDSP_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build && ctest --test-dir build --output-on-failure
python3 -m pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=87 -Ccmake.define.MDDSP_ENABLE_CUDA=ON
```

- **Memory:** Jetson's GPU shares memory with the CPU. The host↔device
  transfer costs measured on a discrete GPU (see the [GPU measurements](../performance/cpu-and-cuda.md)) do not
  apply, so the FFT cost model should be calibrated on the device itself.
- **PyTorch:** use NVIDIA's JetPack wheels; the PyPI aarch64 wheels have no
  CUDA. torch is optional for mdDSP.
- **Power modes** (`nvpmodel`) change clock rates; benchmark at a fixed mode.

## Reporting a result

Please include:
- the output of `ctest --output-on-failure` and of `python -m pytest -q -rs`;
- `python -c "import mddsp; print(mddsp.__version__, mddsp._mddsp.simd_level(), mddsp.backends.available())"`;
- the compiler version and the CMake cache options used.

Include whether the test was run on hosted CI or physical hardware.
