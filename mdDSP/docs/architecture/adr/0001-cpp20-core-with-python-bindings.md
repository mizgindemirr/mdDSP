# ADR-0001: C++20 compiled core with a thin Python layer

- Status: accepted
- Date: 2026-12-15

## Context

The library must be usable from C++ (embedded, real-time audio) and Python
(research, prototyping). Algorithms must run without a Python interpreter, and
Python users expect NumPy arrays in and out.

## Decision

- All algorithms are implemented in C++20 and compiled into a library
  (`mddsp`). Templates over the sample type are explicitly instantiated for
  `float` and `double` in `.cpp` files rather than defined in headers. Headers
  stay small, compile times stay low, and the instantiated set of types is
  explicit.
- C++20 is used for `std::span`, concepts, and `std::bit_width`/`has_single_bit`.
  No C++23 features are required, so GCC ≥ 11, Clang ≥ 14 and MSVC 19.30+ are
  sufficient.
- The Python package is a thin layer: pybind11 binds the C++ functions; the
  Python code only normalises arguments (dtype selection, array conversion) and
  carries docstrings. No algorithm of the NumPy API is implemented in
  Python. (Later qualification: the optional `mddsp.torch` package
  composes some operations in Python from mdDSP kernels and PyTorch
  tensor operations: the learnable layers' coefficient design in
  `mddsp/torch/nn.py`, the CUDA `rfft`/`irfft` wrappers around the
  complex FFT, and the framing and overlap-add of the STFT backward passes.)
- The library is static by default with position-independent code. A shared
  build would need symbol-visibility annotations on Windows; that is deferred
  until there is a user who needs it.

## Consequences

- A C++ user links one static library and gets no transitive dependencies.
- Adding a new sample type (e.g. `_Float16` on Jetson) means adding explicit
  instantiations, which is deliberate.
- The Python extension must be rebuilt per Python version (standard for
  compiled extensions).
