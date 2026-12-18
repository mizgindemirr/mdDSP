#!/usr/bin/env bash
# Native validation of mdDSP on Apple Silicon (macOS, arm64), for machines
# that GitHub-hosted runners do not cover (Phase 9.7, CI-005).
#
#   tools/validate-macos-arm64.sh [build-dir]
#
# Requires Xcode command-line tools (Apple Clang with C++20), CMake >= 3.21,
# Ninja (or Make) and Python >= 3.9 with venv. Builds CPU-only (there is no
# GPU backend on macOS), runs the C++ and Python test suites and writes
# everything to validate-macos-arm64.log in the current directory. Exits
# non-zero on the first failure. Installs nothing outside build-dir.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
build="${1:-$root/build/macos-arm64-validation}"
log="$PWD/validate-macos-arm64.log"
exec > >(tee "$log") 2>&1

echo "== mdDSP Apple Silicon validation, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "commit: $(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "os: $(sw_vers -productName 2>/dev/null) $(sw_vers -productVersion 2>/dev/null) ($(uname -sr))"
echo "machine: $(uname -m); cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "FAIL: this script validates macOS on arm64; found $(uname -s) $(uname -m)."
    echo "(A shell running under Rosetta reports x86_64: open a native arm64 terminal.)"
    exit 1
fi
echo "compiler: $(c++ --version | head -1); target: $(c++ -dumpmachine)"
echo "cmake: $(cmake --version | head -1)"
generator=()
if command -v ninja >/dev/null; then generator=(-G Ninja); fi

echo "== C++: configure, build (warnings are errors), test"
cmake -S "$root" -B "$build" "${generator[@]}" -DCMAKE_BUILD_TYPE=Release \
    -DMDDSP_ENABLE_CUDA=OFF -DMDDSP_WARNINGS_AS_ERRORS=ON -DMDDSP_BUILD_BENCHMARKS=ON
cmake --build "$build" --parallel
ctest --test-dir "$build" --output-on-failure
echo "== SIMD level (must be NEON on arm64)"
"$build/tests/unit/mddsp_unit_tests" \
    --gtest_filter='Simd.AutomaticPicksASupportedLevel:Simd.AArch64SelectsNeon:Simd.FirKernelsAreBitIdentical*'

echo "== Python: package in a fresh virtual environment, test suite"
venv="$build/venv"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install --upgrade pip
SKBUILD_CMAKE_DEFINE=MDDSP_ENABLE_CUDA=OFF "$venv/bin/python" -m pip install "$root[test]"
"$venv/bin/python" -c "import platform, mddsp; print('python', platform.python_version(), platform.machine(), 'mddsp', mddsp.__version__)"
(cd "$build" && "$venv/bin/python" -m pytest -q -rs "$root/tests/python" "$root/tests/numerical")

echo "== PASS: Apple Silicon validation complete; log: $log"
