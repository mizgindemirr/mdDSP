# Contributing to mdDSP

Bug reports, documentation improvements, numerical tests and code contributions are welcome. For larger changes, discuss the proposed design in an issue before starting implementation.

## Development setup

Building mdDSP requires CMake 3.21 or later and a C++20 compiler (GCC 11+, Clang 14+ or MSVC 19.30+). The following example uses Ninja. GoogleTest is fetched automatically if it is not installed.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

On Windows, use the x64 Native Tools developer prompt for MSVC.

For Python development, use Python 3.9 or later in a virtual environment:

```sh
python -m pip install ".[test]"
python -m pytest
```

Install `.[test,torch]` instead to include the PyTorch tests. Without PyTorch, those tests are skipped or not collected. Reinstall the package after changing native code or installed Python sources.

For a CMake-based Python development build and CUDA configuration, see the [installation guide](docs/guide/installation.md). When testing from `build/python`, rebuild after editing Python sources so that the copied package is up to date.

## Tests and numerical accuracy

Add regression tests for bug fixes and tests for new behavior. Include relevant boundary cases, invalid inputs and numerical edge cases.

- Prefer analytic identities, exact results or independent high-precision references. NumPy and SciPy can be used to check numerical conventions.
- Justify numerical tolerances with error bounds, algorithmic properties or documented measurements. Do not relax tolerances merely to pass tests.
- Use AddressSanitizer and UndefinedBehaviorSanitizer for relevant native changes, and ThreadSanitizer for concurrency changes. CMake supports `-DMDDSP_SANITIZE=ON` and, on GCC/Clang, `-DMDDSP_SANITIZE=thread`. Use separate build directories for sanitizer configurations.
- Add allocation tests in `tests/alloc/test_allocations.cpp` when introducing an allocation-free execution path.

Run the tests relevant to your change before opening a pull request. Report any tests or platforms that could not be checked, including CUDA tests when no GPU is available. Passing CI is required but does not replace code review.

## Code and API guidelines

Use standard C++20 without compiler extensions. Keep implementations simple, and follow the existing API and numerical conventions. Execution paths should not throw exceptions except for argument validation.

Preserve the allocation-free paths described in the [memory guide](docs/guide/memory.md). Document any execution path that allocates memory, including paths that require a caller-provided workspace to avoid allocation.

Avoid unnecessary dependencies, abstractions and public API stubs. Comments should explain decisions or non-obvious behavior rather than repeat the code. Discuss changes to public interfaces, data layouts or dependencies before implementation; record significant architectural decisions in `docs/architecture/adr/`.

## Documentation and performance

Update the relevant documentation when changing an API or its behavior. For new algorithms, document the mathematical basis, complexity, numerical accuracy, limitations and references in `docs/mathematics/`.

Use concise, factual language. Distinguish implemented features from planned work and measured results from expectations. Avoid duplicating information across documents.

Performance claims require reproducible before-and-after measurements, including hardware, compiler, flags and workload. Build benchmarks with `-DMDDSP_BUILD_BENCHMARKS=ON`. The benchmark runner can collect results and machine information:

```sh
python benchmarks/run_all.py --build build --label my-machine --python
```

Keep raw measurements unchanged. Report unfavorable results as well as improvements.

To build the documentation, install the documentation extras and run:

```sh
python -m pip install ".[docs]"
python -m sphinx -W -b html docs build/docs
doxygen Doxyfile
```

The Python extension must be importable for Sphinx, and Doxygen must be installed separately.

## Pull requests

Keep each pull request focused on one logical change. Use short, descriptive commit messages. Explain the reason for the change, the tests performed and any known limitations.

Review all submitted code and documentation. Contributors are responsible for the accuracy, security and licensing of their changes. Do not include secrets, credentials or unrelated generated files.

Changes should be reviewed before merging into `main`.

## Security issues

Do not disclose unpatched vulnerabilities or sensitive information in public issues. Contact the repository maintainer privately; use GitHub's private vulnerability reporting feature if it is enabled.
