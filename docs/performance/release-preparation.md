# Release preparation (0.9.0)

Historical validation record. Measurements and platform statements refer to the recorded configuration and date; see `ROADMAP.md` for current outstanding work.

Date: 2026-12-15.

## 1. What was done

| Item | Result | Where |
|---|---|---|
| API documentation | Sphinx site with user guide, Python API reference (106 documented entries from docstrings), all mathematics notes, 16 ADRs, 6 reports; builds with warnings as errors | `docs/`, `docs/conf.py` |
| C++ API reference | Doxygen configuration; header map with contracts | `Doxyfile`, `docs/api/cpp.md` |
| Stability policy | public surface, semantic versioning, deprecation, numerical guarantees as part of the API, ABI, platforms | `docs/policy/api-stability.md` |
| Packaging | portable CPU wheels via cibuildwheel (Linux x86-64/aarch64, macOS arm64/x86-64, Windows), sdist; CUDA off in wheels; docs extra | `.github/workflows/wheels.yml`, `pyproject.toml` |
| CI | documentation job (Sphinx `-W`, Doxygen); CUDA explicitly off in CPU jobs | `.github/workflows/ci.yml` |
| Jetson | build instructions, marked untested | `docs/guide/jetson.md` |
| Benchmarks on several machines | runner that records OS, CPU, GPU, compiler, flags and load; reference machine recorded | `benchmarks/run_all.py`, `benchmarks/results/` |
| Examples | C++ graph pipeline with profiling; Python graph, backends and cost model | `examples/` |
| Version | 0.9.0, development status Alpha | `CMakeLists.txt`, `pyproject.toml` |

## 2. Test results

| Suite | Configuration | Result |
|---|---|---|
| GoogleTest | Release, `/W4 /WX`, CUDA | 208/208 (+1 skipped: "no device" test) |
| GoogleTest | Debug and AddressSanitizer, CUDA (end of the execution-engine work; library code unchanged since) | 210/210 and 208/208 (+1 skipped each), no ASan reports |
| pytest | Release extension, CUDA | 386/386 (+1 skipped: "CUDA missing" test) |
| pytest | CPU-only wheel (`MDDSP_ENABLE_CUDA=OFF`) in a clean venv | 383/383 (+2 CUDA tests skipped); `backends.available() == ["cpu"]` |
| Sphinx | `-W --keep-going` | no warnings |
| Examples | 3 C++, 4 Python | all run |

New tests in this review:
- the documented code (quick start, graph guide, README example, CUDA
  guide) runs as written;
- every public function and class of every Python module has a docstring;
- the "CUDA missing" error path works, checked with the CPU-only wheel.

While writing the guides, two of my own statements were wrong and were
corrected before release:
- the MFCC output shape in a test was assumed (coefficients, frames); it is
  (frames, coefficients);
- the first CUDA call includes context creation (about 70 ms). The
  backends guide now says so, and the example warms up before timing.

## 3. Release checklist for 1.0.0

| Item | State |
|---|---|
| Feature set of the design requirements | implemented except Metal, NEON (no hardware) |
| Tests on the development configuration | pass (§2) |
| CI on Linux (GCC, Clang, ASan), macOS, Windows | **configured, never run**: the repository is not published |
| Wheels for Linux, macOS, Windows | **workflow configured, never run**; Windows wheel built and tested locally |
| Doxygen run, warnings reviewed | **not done**: Doxygen not available locally; the CI step reports warnings without failing until reviewed |
| Benchmark reports from more than one machine | **only the reference machine** |
| Jetson build | **untested** |
| Version-control history | **none**: no commit has been made, because no author identity was provided |
| API stability policy | written |

1.0.0 should be tagged only when the bold items are resolved. In
particular, GCC and Clang have never compiled the code, and portability
claims are unverified until they do.

## 4. Project summary (initial implementation and release preparation)

**Scope.** In the order of the design requirements:
- transforms;
- windows and convolution;
- filters, filter design and analysis;
- spectral estimation;
- signal generation;
- streaming;
- audio features;
- resampling;
- adaptive filters;
- SIMD and threads;
- a CUDA backend;
- a processing graph with cost models.

All of it is implemented from first principles. External DSP libraries
appear only as references.

**Verification:**
- accuracy against exact identities, 113-bit and 50-digit references, and
  SciPy;
- tolerances derived from published error bounds;
- mutation checks in streaming and hardware acceleration work: 28 deliberate defects. Every defect
  that changes behaviour was caught, some only after a missing test was
  added; the 2 survivors are equivalent changes (CPU and CUDA report §2.2);
- bit identity across kernels, threads, GPU and graph.

**Documentation:**
- 16 mathematics notes and 16 ADRs;
- a report per review that lists its own corrections.

**Measurements:**
- **Machine:** all numbers come from one machine. Load is recorded, and the
  the streaming and arbitrary-length FFT work run made under external load was repeated idle.
- **Faster than SciPy:** radix-2 FFT, Bluestein, real FFT, FIR/IIR
  filtering, Welch, STFT.
- **Slower than SciPy:** mixed-radix sizes (1.9–2.4×), DCT (7.5×), Hilbert
  (3.9×), resampling (3–5×).
- **GPU FFT:** within 1.0–2.0× of cuFFT, more accurate, bit-identical to
  the CPU.

**Main limitations:**
- one tested platform;
- mixed-radix and DCT performance;
- the GPU covers power-of-two complex FFTs only;
- no Metal, NEON or partitioned convolution;
- the graph is single-rate.
