"""Run the benchmark suite and store the results with a description of the machine.

Usage:
    python benchmarks/run_all.py --build build --label my-laptop [--only fft,phase5] [--python]

Writes benchmarks/results/<label>-<date>/ containing one text file per
benchmark and system.txt (OS, CPU, GPU, compiler, flags, load before and
after). No host name or user name is recorded; choose the label yourself.
Results from different machines are meant to be compared side by side in a
benchmark report (docs/performance/), always together with system.txt.

``--python`` runs only compare_fft.py, compare_phase2.py and
compare_phase3.py. The other scripts in benchmarks/python are not run by
this program: accuracy_study.py, compare_audit.py, phase7_benchmark.py,
phase8_torch_benchmark.py, phase9_*.py, phase93_*.py, phase94_*.py and
regression_suite.py (several need PyTorch or a GPU, or take a long time);
run them directly.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

# name -> (executable, arguments)
CPP = {
    "fft": ("mddsp_fft_benchmark", []),
    "phase2": ("mddsp_phase2_benchmark", []),
    "phase3": ("mddsp_phase3_benchmark", []),
    "phase4": ("mddsp_phase4_benchmark", ["decompose", "kernels", "threads"]),
    "phase5": ("mddsp_phase5_benchmark", ["fir-crossover", "graph", "latency", "cost-model"]),
    "audit": ("mddsp_audit_benchmark", []),
    "phase7": ("mddsp_phase7_benchmark", []),
    "cuda": ("mddsp_cuda_benchmark", []),
}
PYTHON = ["compare_fft.py", "compare_phase2.py", "compare_phase3.py"]


def run(cmd, **kw) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, **kw)
        return r.stdout + (("\n[stderr]\n" + r.stderr) if r.stderr.strip() else "")
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"[failed: {e}]"


def load_percent() -> str:
    if sys.platform == "win32":
        out = run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"])
        return out.strip() + " %"
    try:
        return "loadavg " + pathlib.Path("/proc/loadavg").read_text().split()[0]
    except OSError:
        return run(["uptime"]).strip()


def cpu_name() -> str:
    if sys.platform == "win32":
        return run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]).strip()
    if sys.platform == "darwin":
        return run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    try:
        m = re.search(r"model name\s*:\s*(.*)", pathlib.Path("/proc/cpuinfo").read_text())
        return m.group(1) if m else platform.processor()
    except OSError:
        return platform.processor()


def system_report(build: pathlib.Path) -> str:
    lines = [
        f"date: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"os: {platform.platform()}",
        f"cpu: {cpu_name()} ({os.cpu_count()} logical processors)",
        f"python: {platform.python_version()}",
    ]
    if shutil.which("nvidia-smi"):
        lines.append("gpu: " + run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                    "--format=csv,noheader"]).strip())
    cache = build / "CMakeCache.txt"
    if cache.exists():
        text = cache.read_text(errors="replace")
        for key in ("CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE", "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_CUDA_COMPILER",
                    "CMAKE_CUDA_ARCHITECTURES", "MDDSP_ENABLE_CUDA"):
            m = re.search(rf"^{key}:\w+=(.*)$", text, re.M)
            if m:
                lines.append(f"{key}: {m.group(1)}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=pathlib.Path, default=ROOT / "build", help="CMake build directory")
    ap.add_argument("--label", required=True, help="name of this machine in the results (no personal data)")
    ap.add_argument("--only", default="", help="comma-separated subset of: " + ", ".join(CPP))
    ap.add_argument("--python", action="store_true", help="also run the Python comparisons against NumPy/SciPy")
    args = ap.parse_args()

    if not re.fullmatch(r"[\w.-]+", args.label):
        ap.error("label: letters, digits, '.', '-' and '_' only")
    out = ROOT / "benchmarks" / "results" / f"{args.label}-{dt.date.today().isoformat()}"
    out.mkdir(parents=True, exist_ok=True)
    selected = [s for s in args.only.split(",") if s] or list(CPP)
    report = [system_report(args.build), f"load before: {load_percent()}"]
    for name in selected:
        exe_name, extra = CPP[name]
        exe = next((p for p in args.build.rglob(exe_name + (".exe" if sys.platform == "win32" else ""))), None)
        if exe is None:
            report.append(f"{name}: not built (configure with -DMDDSP_BUILD_BENCHMARKS=ON)")
            continue
        print(f"running {name} ...", flush=True)
        (out / f"{name}.txt").write_text(run([str(exe), *extra]))
        report.append(f"{name}: {exe}")
    if args.python:
        env = dict(os.environ, PYTHONPATH=str(args.build / "python"))
        for script in PYTHON:
            print(f"running {script} ...", flush=True)
            (out / script.replace(".py", ".txt")).write_text(
                run([sys.executable, str(ROOT / "benchmarks" / "python" / script)], env=env))
    report.append(f"load after: {load_percent()}")
    (out / "system.txt").write_text("\n".join(report) + "\n")
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
