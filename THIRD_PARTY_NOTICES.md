# Third-party notices

mdDSP is distributed under the [MIT licence](LICENSE).

| Component | Distribution | Licence |
|---|---|---|
| pybind11 | Headers compiled into the Python extension `_mddsp` | BSD-3-Clause (below) |
| NVIDIA CUDA runtime (`cudart_static`) | Statically linked in CUDA-enabled builds; not included in CPU wheels | [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/) |

GoogleTest is used for C++ tests; cuFFT is linked only into a benchmark.
SciPy, mpmath, pyFFTW/FFTW, PyTorch, torchaudio and JAX are used for validation,
benchmarks or optional integration and are not bundled. NumPy is a separately
installed Python runtime dependency.

Redistributors of CUDA-enabled builds must comply with the applicable terms
of the NVIDIA CUDA Toolkit EULA.

## pybind11

Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
