"""M4: qsim vs Qiskit Aer (CPU, GPU) and NVIDIA cuStateVec on the same circuits.

Runs every (family, qubits) on every backend in interleaved rounds (round 1: every backend once,
round 2: every backend once, ...) so thermal drift hits all backends alike, and saves JSON results
after each circuit. Plot with bench/m4_plot.py.

    python bench/m4_bench.py [--families qft,layered,qaoa,ghz] [--qubits 16,20,24,26,28]
                             [--rounds 3] [--out bench/results/m4.json] [--backends ...]
                             [--exe path/to/qsim_cli] [--baseline-python path/to/python]

On Linux the baselines run natively: with --baseline-python, else with the venvs in $QSIM_BASELINES or
~/gpu-qsim-baselines. The "(Windows, native)" and "(WSL)" notes below describe the laptop. Without
nvidia-smi the default leaves out the two cuStateVec backends; on an AMD GPU, with an Aer built for ROCm:
    python bench/m4_bench.py --backends qsim,qsim-fused,aer-gpu --baseline-python path/to/python

Backends (all single precision unless --precision f64):
  qsim             this project, GPU, no fusion                      (Windows, native)
  qsim-fused       this project, GPU, --fuse 5 (best-of-both fusion)  (Windows, native)
  custatevec       NVIDIA cuStateVec, one custatevecApplyMatrix per gate, no fusion   (WSL)
  aer-gpu-cusv     Qiskit Aer GPU with cuStateVec_enable + Aer's default fusion: Aer's fastest
                   GPU configuration on this machine (WSL)
  aer-gpu          Qiskit Aer GPU, its own kernels, default fusion   (WSL; capped by --aer-gpu-max)
  aer-cpu          Qiskit Aer CPU, all 20 threads, default fusion    (WSL; capped by --aer-cpu-max)

Timing: qsim = min of 2 runs per round (the first includes lazy kernel loading); WSL backends =
one timed run after an untimed warm-up in the same process. See bench/baselines_wsl.py for exactly
what each baseline's number covers. WSL device bandwidth was checked equal to Windows (357 vs 358 GB/s).
Run on AC power.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import circuits  # noqa: E402
import common  # noqa: E402

ROOT = circuits.ROOT
EXE = None  # set in main()
BASELINE_PYTHON = None  # Linux only, --baseline-python
WSL_DISTRO = os.environ.get("QSIM_WSL_DISTRO", "Ubuntu-24.04")


def wsl_path(p: Path) -> str:
    """C:\\some\\dir -> /mnt/c/some/dir (WSL's default automount)."""
    p = p.resolve()
    return f"/mnt/{p.drive[0].lower()}" + p.as_posix()[2:]


WSL_REPO = wsl_path(ROOT) if sys.platform == "win32" else None
_venvs = None


def venvs() -> str:
    """Where the baseline venvs live inside WSL: $QSIM_BASELINES, else ~/gpu-qsim-baselines."""
    global _venvs
    if _venvs is None:
        _venvs = os.environ.get("QSIM_BASELINES") or subprocess.run(
            ["wsl", "-d", WSL_DISTRO, "--", "printenv", "HOME"], capture_output=True, text=True,
            check=True).stdout.strip() + "/gpu-qsim-baselines"
    return _venvs
ALL_BACKENDS = ["qsim", "qsim-fused", "custatevec", "aer-gpu-cusv", "aer-gpu", "aer-cpu"]


def run_qsim(path: Path, precision: str, fuse: int) -> float:
    cmd = [str(EXE), str(path), "--gpu", f"--{precision}", "--reps", "2"]
    if fuse:
        cmd += ["--fuse", str(fuse)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return float(re.search(r"min ([\d.]+)", out).group(1))


def run_wsl(backend: str, path: Path, precision: str) -> float:
    venv = ".venv-cusv" if backend == "custatevec" else ".venv-aer"
    rel = path.relative_to(ROOT).as_posix()
    if sys.platform == "win32":
        launch = ["wsl", "-d", WSL_DISTRO, "--cd", WSL_REPO, "--", f"{venvs()}/{venv}/bin/python"]
    else:
        base = os.environ.get("QSIM_BASELINES") or str(Path.home() / "gpu-qsim-baselines")
        launch = [BASELINE_PYTHON or f"{base}/{venv}/bin/python"]
    cmd = launch + ["bench/baselines_wsl.py", "--backend", backend, "--circuit", rel, "--precision", precision,
                    "--reps", "1"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True,
                         cwd=None if sys.platform == "win32" else ROOT).stdout
    line = next(l for l in out.splitlines() if l.startswith("{"))
    return json.loads(line)["ms"][0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default="qft,layered,qaoa,ghz")
    ap.add_argument("--qubits", default="16,20,24,26,28")
    ap.add_argument("--backends", default=None,
                    help=f"comma-separated from {','.join(ALL_BACKENDS)} (default: all; without nvidia-smi, "
                         "all but the cuStateVec ones)")
    ap.add_argument("--exe", default=None, help="qsim_cli (default: $QSIM_CLI, else the one in build/)")
    ap.add_argument("--baseline-python", default=None, metavar="PATH",
                    help="Linux: the Python that has the baselines installed")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--precision", choices=["f32", "f64"], default="f32")
    ap.add_argument("--fuse", type=int, default=5, help="block size for qsim-fused (best-of-both fusion)")
    ap.add_argument("--aer-cpu-max", type=int, default=26, help="largest n for aer-cpu (slow)")
    ap.add_argument("--aer-gpu-max", type=int, default=26, help="largest n for aer-gpu native kernels (slow)")
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "m4.json"))
    args = ap.parse_args()
    if args.backends is None:
        args.backends = ",".join(b for b in ALL_BACKENDS if common.has_nvidia() or "cus" not in b)
    unknown = [b for b in args.backends.split(",") if b not in ALL_BACKENDS]
    if unknown:
        ap.error(f"unknown backends: {','.join(unknown)}")
    if args.baseline_python and sys.platform == "win32":
        ap.error("--baseline-python is for Linux; on Windows the baselines run in WSL")
    global EXE, BASELINE_PYTHON
    EXE = common.find_exe(args.exe)
    if args.baseline_python:
        found = shutil.which(args.baseline_python)
        if not found:
            ap.error(f"--baseline-python: {args.baseline_python} is not an executable")
        BASELINE_PYTHON = os.path.abspath(found)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out.read_text()) if out.exists() else {"runs": []}
    results["meta"] = {"precision": args.precision, "fuse": args.fuse, "fuse_mode": "best", "rounds": args.rounds,
                       "date": time.strftime("%Y-%m-%d %H:%M")}
    results["provenance"] = common.provenance()
    backends = args.backends.split(",")
    results["meta"]["gpu_before"] = circuits.gpu_preflight("before")

    for fam in args.families.split(","):
        for n in [int(x) for x in args.qubits.split(",")]:
            lines = circuits.FAMILIES[fam](n)
            path = circuits.write_qc(lines, ROOT / "bench" / "circuits" / "m4" / f"{fam}{n}.qc")
            active = [b for b in backends
                      if not (b == "aer-cpu" and n > args.aer_cpu_max) and not (b == "aer-gpu" and n > args.aer_gpu_max)]
            times = {b: [] for b in active}
            for _ in range(args.rounds):
                for b in active:
                    try:
                        if b == "qsim":
                            ms = run_qsim(path, args.precision, 0)
                        elif b == "qsim-fused":
                            ms = run_qsim(path, args.precision, args.fuse)
                        else:
                            ms = run_wsl(b, path, args.precision)
                        times[b].append(ms)
                    except subprocess.CalledProcessError as e:
                        print(f"  {fam}{n} {b} FAILED: {e.stderr.strip()[-300:]}", flush=True)
            # Replace only the backends re-run now; keep the others' earlier results for this circuit.
            results["runs"] = [r for r in results["runs"]
                               if not (r["family"] == fam and r["qubits"] == n and r["backend"] in times)]
            for b, ts in times.items():
                if ts:
                    results["runs"].append({"family": fam, "qubits": n, "gates": len(lines) - 1, "backend": b,
                                            "ms": ts, "median_ms": sorted(ts)[len(ts) // 2]})
            out.write_text(json.dumps(results, indent=1))
            summary = "  ".join(f"{b} {sorted(t)[len(t) // 2]:.1f}" for b, t in times.items() if t)
            print(f"{fam:8} n={n:2}  {len(lines) - 1:5} gates  {summary}", flush=True)
    results["meta"]["gpu_after"] = circuits.gpu_preflight("after")
    out.write_text(json.dumps(results, indent=1))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
