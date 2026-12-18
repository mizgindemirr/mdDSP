# Installation

## Python package from source

Requirements:
- Python ≥ 3.9 with NumPy;
- a C++20 compiler: GCC ≥ 11, Clang ≥ 14, or MSVC 19.30+;
- CMake ≥ 3.21 (fetched by the build backend when missing).

```sh
pip install .            # or: pip install ".[test]" to run the test suite
python -c "import mddsp; print(mddsp.backends.available())"
```

The build uses scikit-build-core. Whether the CUDA backend is included
depends on the `MDDSP_ENABLE_CUDA` option (next section).

## CUDA backend

`MDDSP_ENABLE_CUDA` takes three values:

| Value | Effect |
|---|---|
| `AUTO` (default) | include the backend when CMake finds a CUDA compiler (CUDA Toolkit 12.8 or newer for Blackwell GPUs) |
| `ON` | require it |
| `OFF` | never build it |

GPU architectures:
- By default the kernels are compiled for the GPU of the build machine
  (`CMAKE_CUDA_ARCHITECTURES=native`). This default needs CMake ≥ 3.24;
  with an older CMake the configuration stops with an error unless
  `CMAKE_CUDA_ARCHITECTURES` is set explicitly or the backend is off.
- The default bakes the build machine's GPU into the library, including an
  installed one (`cmake --install`): it may not run on other GPUs.
- For packages that run elsewhere, list the targets explicitly:

```sh
pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="75;86;89;120"
pip install . -Ccmake.define.MDDSP_ENABLE_CUDA=OFF   # CPU-only build
```

The CUDA runtime is linked statically. A build with CUDA therefore also runs
on machines without an NVIDIA driver: `mddsp.backends.available()` then
returns `["cpu"]`.

## C++ library

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix /opt/mddsp
```

Consumers use `find_package(mdDSP)` and link `mdDSP::mddsp`. The
package config finds the CUDA toolkit when the library was built with the
backend, so a consumer of a CUDA build needs the CUDA toolkit too. The
external consumer project `tests/package/consumer` exercises this: it was
built and run against an installed library on Windows with MSVC, MSVC +
CUDA and MinGW-w64 GCC 14.2. The packaging jobs also passed in the recorded CI run.

`cmake --install` also installs `LICENSE` and `THIRD_PARTY_NOTICES.md` to
`share/doc/mddsp`.

Build options:

| Option | Default | Meaning |
|---|---|---|
| `MDDSP_BUILD_TESTS` | ON at top level | GoogleTest suite |
| `MDDSP_BUILD_BENCHMARKS` | OFF | benchmark executables |
| `MDDSP_BUILD_EXAMPLES` | OFF | C++ examples |
| `MDDSP_BUILD_PYTHON` | OFF | Python extension (development layout in `build/python`) |
| `MDDSP_ENABLE_CUDA` | AUTO | CUDA backend |
| `MDDSP_SANITIZE` | OFF | `ON`/`address`: AddressSanitizer (and UBSan on GCC/Clang); `thread`: ThreadSanitizer (GCC/Clang only) |
| `MDDSP_WARNINGS_AS_ERRORS` | OFF | `-Werror` / `/WX` |

## Verified configurations

The CPU test matrix includes Windows, Linux and macOS, including ARM64.
The pre-rename [CI run](https://github.com/mizgin8240/OpenDSP/actions/runs/50273420271)
passed all 20 jobs. Local CUDA testing was performed on Windows with an
RTX 5070. Linux CUDA, Jetson, multi-GPU and Compute Sanitizer validation
remain outstanding. See [edge hardware](edge-hardware.md) for details.
