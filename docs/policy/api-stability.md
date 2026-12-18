# API stability policy

This policy applies from version 1.0.0. Before 1.0, minor versions may break
the API; every break is listed in the changelog.

## What is public

- **C++:** the declarations in `include/mddsp/**` that are not in a
  `detail` namespace.
- **Python:** the names exported by `mddsp` and its documented submodules:
  `transforms`, `windows`, `convolution`, `filter`, `spectral`, `generate`,
  `audio`, `adaptive`, `graph`, `backends`, `tuning`.
- **Experimental:** `mddsp.torch` and `mddsp.torch.nn` (PyTorch
  integration). They are documented and tested, but their
  names, signatures and gradient support may change in a minor release
  until they are declared stable; each change is listed in the changelog.
  They were tested with PyTorch 2.16 (CPU, in CI) and 2.11 (CUDA, locally).
- **Not public:** the extension module `mddsp._mddsp`, anything starting
  with an underscore, the `src/` tree, and the benchmark and test programs.

## Versioning

The project uses [Semantic Versioning](https://semver.org/).

| Release | May contain |
|---|---|
| Patch (1.0.x) | bug fixes and documentation only. Numerical results may change only to fix a defect, and every such change is listed. |
| Minor (1.x.0) | additions: new functions, new optional parameters with defaults that keep the old behaviour. No removals, no changed meaning. |
| Major (x.0.0) | removals and incompatible changes, each preceded by a deprecation in a minor release. |

## Deprecation

- **Marking:**
  - C++: `[[deprecated("use ... instead")]]`;
  - Python: `DeprecationWarning`.
- **Duration:** a deprecated name keeps working for at least one minor
  release and six months, whichever is longer.
- **Changelog:** every deprecation appears in it, with the replacement.

## Numerical guarantees

These guarantees are part of the API, and the tests enforce them:

- **Error bounds:** results stay within the documented error bounds. A change
  that loosens a bound is a breaking change.
- **Bit identity** (within one build on one platform and C runtime):
  - the FFT across the scalar, AVX2 and AVX-512 kernels, thread counts and,
    for power-of-two complex FFTs, the CUDA backend. Twiddle factors come
    from the host's `sin`/`cos`; NEON identity was tested on Linux AArch64;
    CUDA `rfft`/`irfft` in `mddsp.torch` agree with the CPU within the
    FFT error bound only;
  - the FIR filter across the scalar and AVX2 kernels (there is no AVX-512
    FIR kernel);
  - streaming processors across block partitions;
  - a graph against its nodes applied one by one. SOS nodes compute in
    float64 in float32 and float64 graphs, so a float32 graph's SOS output
    equals `mddsp.filter.sosfilt` on float32 input; FIR nodes compute in
    the graph's dtype.
- **What may change in a minor release:** results computed differently, but
  within the same bounds. Each such change is announced in the changelog under
  "Changed".
- **Not guaranteed:**
  - bit identity across *versions*;
  - bit identity across compilers, unless the code paths are the documented
    ones above;
  - results of the measured cost models and of `FirMethod::automatic` on a
    machine other than the reference machine (they affect speed only, except
    the FIR method, whose cost-model constants were fitted to measurements
    on the reference machine and are fixed in the library, so the choice
    does not depend on the machine).

## ABI

- **C++ ABI:** there is no ABI stability guarantee. Applications link the
  static library, or rebuild against a new version.
- **Python wheels:** wheels are built per Python version.

## Supported platforms

- **Required for a release:** a platform is supported once CI builds and
  tests it.
- **Today:**
  - Windows 11 x64 has been tested, with MSVC 19.44 (Release, Debug,
    AddressSanitizer; CUDA 13.5) and MinGW-w64 GCC 14.2 (Release, UBSan).
  - Linux (GCC, Clang), macOS (Apple Clang) and ARM64 (NEON kernels) are
    tested in hosted CI.
  - Jetson has written instructions only, see the [guide](../guide/edge-hardware.md).
