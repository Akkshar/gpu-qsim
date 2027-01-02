"""What the benchmark scripts share: finding qsim_cli, running it, recording the machine, saving results.

Standard library only: bench/circuits.py imports this inside the baseline venvs, and run_mi300x.sh uses
it before any venv exists:

    python3 bench/common.py env --out DIR [--smoke]   # record the machine and check it is an MI300X
    python3 bench/common.py scrub                     # stdin -> stdout without private names and paths
"""

from __future__ import annotations

import argparse
import datetime
import getpass
import json
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS: list[dict] = []  # every gpu_snapshot() of this process; write_results() saves them
GENERIC_NAMES = {"root", "ubuntu", "user", "localhost"}  # image defaults: nothing private in them
ID_LINE = re.compile(r"^[\s\-]*[A-Za-z_ ]*(serial|uuid|unique[_ ]id|fru[_ ]id)[A-Za-z_ ]*:", re.IGNORECASE)
RUNS = ("chains", "reversal", "diagonal", "tiles")  # qsim_cli's switches for runs of ops in one launch
PATH_ARGS = ("exe", "exe_b", "baseline_python", "json", "out")
_provenance: dict | None = None


class CliError(RuntimeError):
    pass


def find_exe(arg: str | None = None) -> Path:
    """--exe, else $QSIM_CLI, else build/Release/qsim_cli, else build/qsim_cli."""
    name = "qsim_cli.exe" if sys.platform == "win32" else "qsim_cli"
    given = arg or os.environ.get("QSIM_CLI")
    candidates = [Path(given)] if given else [ROOT / "build" / "Release" / name, ROOT / "build" / name]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise SystemExit("qsim_cli not found at " + " or ".join(map(str, candidates)) + "; build first, or pass --exe")


# ---------------------------------------------------------------- privacy

def scrub(text: str) -> str:
    """Take the repo path, home path, host name, user name and hardware IDs out of anything we save."""
    text = "".join(line for line in text.splitlines(keepends=True) if not ID_LINE.match(line))
    text = re.sub(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F-]{8,}", "GPU-<uuid>", text)
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    for path, new in ((ROOT, "."), (Path.home(), "~")):
        if len(path.parts) > 1:  # never replace "/"
            for form in {str(path), path.as_posix()}:
                text = re.sub(re.escape(form), new, text, flags=flags)
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    host = socket.gethostname()
    for name, new in ((host, "<host>"), (host.split(".")[0], "<host>"), (user, "<user>")):
        if len(name) >= 3 and name.lower() not in GENERIC_NAMES:
            text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", new, text, flags=flags)
    return text


def _scrubbed(value):
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, dict):
        return {k: _scrubbed(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrubbed(v) for v in value]
    if isinstance(value, Path):
        return value.name
    return value


# ---------------------------------------------------------------- the machine

def _output(*cmd: str) -> str | None:
    """A tool's stdout, or None if it is missing or fails."""
    exe = shutil.which(cmd[0])
    if not exe and os.environ.get("ROCM_PATH"):
        exe = shutil.which(cmd[0], path=os.path.join(os.environ["ROCM_PATH"], "bin"))
    if not exe:
        return None
    try:
        return subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, errors="replace", check=True,
                              timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _read(path) -> str | None:
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return None


def has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


def rocm_version() -> str | None:
    roots = [Path(os.environ["ROCM_PATH"])] if os.environ.get("ROCM_PATH") else []
    roots += [Path("/opt/rocm"), *sorted(Path("/opt/rocm").glob("core-*"), reverse=True),
              *sorted(Path("/opt").glob("rocm-*"), reverse=True)]
    for root in roots:
        version = _read(root / ".info" / "version")
        if version:
            return version
    return None


def rocminfo_gpu() -> dict | None:
    """The first GPU agent in rocminfo: ISA name, marketing name, compute units."""
    text = _output("rocminfo")
    for block in re.split(r"(?m)^\s*Agent \d+\s*$", text or ""):
        if not re.search(r"Device Type:\s+GPU", block):
            continue

        def field(key: str, block: str = block) -> str | None:
            m = re.search(rf"(?m)^\s*{key}:\s+(.*?)\s*$", block)
            return m.group(1) if m else None

        units = field("Compute Unit")
        return {"isa": field("Name"), "name": field("Marketing Name"),
                "compute_units": int(units) if units and units.isdigit() else None}
    return None


def vram_bytes() -> tuple[int | None, int | None]:
    """(total, used) of the first AMD GPU, from the amdgpu driver's sysfs files."""
    for dev in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        total, used = _read(dev / "mem_info_vram_total"), _read(dev / "mem_info_vram_used")
        if total and used:
            return int(total), int(used)
    return None, None


def _partition() -> dict | None:
    for dev in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        compute, memory = _read(dev / "current_compute_partition"), _read(dev / "current_memory_partition")
        if compute or memory:
            return {"compute": compute, "memory": memory}
    return None


def _cpu_model() -> str | None:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            return None
    m = re.search(r"model name\s*:\s*(.*)", _read("/proc/cpuinfo") or "")
    return m.group(1) if m else None


def provenance() -> dict:
    """What produced a result. A missing tool gives null."""
    global _provenance
    if _provenance is not None:
        return _provenance
    commit = _output("git", "-C", str(ROOT), "rev-parse", "HEAD")
    status = _output("git", "-C", str(ROOT), "status", "--porcelain")
    os_name = platform.system()
    pretty = re.search(r'(?m)^PRETTY_NAME="?([^"\n]*)', _read("/etc/os-release") or "")
    if pretty:
        os_name = pretty.group(1)

    gpu = {"name": None, "driver": None, "memory": None, "partition": None}
    cuda = static = None
    if has_nvidia():
        row = _output("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader")
        if row and row.strip():
            fields = [x.strip() for x in row.strip().splitlines()[0].split(",")]
            if len(fields) == 3:
                gpu["name"], gpu["driver"], gpu["memory"] = fields
        mig = _output("nvidia-smi", "--query-gpu=mig.mode.current", "--format=csv,noheader")
        gpu["partition"] = mig.strip() if mig else None
        m = re.search(r"CUDA(?: UMD)? Version:\s*([\d.]+)", _output("nvidia-smi") or "")
        cuda = m.group(1) if m else None
    else:
        agent = rocminfo_gpu() or {}
        total = vram_bytes()[0]
        gpu = {"name": agent.get("name"), "isa": agent.get("isa"), "compute_units": agent.get("compute_units"),
               "driver": _read("/sys/module/amdgpu/version"), "memory": f"{total} bytes" if total else None,
               "partition": _partition()}
        static = _output("amd-smi", "static")  # raw: the format changes between releases

    _provenance = _scrubbed({
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git": {"commit": commit.strip() if commit else None,
                "dirty": bool(status.strip()) if status is not None else None},
        "os": {"name": os_name, "kernel": platform.release()},
        "cpu": {"model": _cpu_model(), "threads": os.cpu_count()},
        "python": platform.python_version(),
        "gpu": gpu,
        "rocm_version": rocm_version(),
        "cuda_version": cuda,
        "amd_smi_static": static,
    })
    return _provenance


def gpu_snapshot(label: str = "") -> dict:
    """GPU load before/after a benchmark, with a warning if something else is using an NVIDIA GPU.

    A game running on the same GPU once made a whole A/B run 2-36x slow (BENCH.md, M3.4). Idle there is
    ~1-5% utilisation and ~1.1-1.4 GB used (desktop, browser, Steam client). On AMD this keeps the raw
    text of `amd-smi metric`."""
    if not has_nvidia():
        text = _output("amd-smi", "metric")
        if text is not None:
            snap = {"amd_smi_metric": scrub(text)}
            SNAPSHOTS.append({"label": label, **snap})
            return snap
    try:
        out = subprocess.run(
            [shutil.which("nvidia-smi") or "nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.strip()
        util, mem, temp, sm = (float(x) for x in out.split(","))
    except Exception as e:  # no nvidia-smi: don't block the benchmark
        print(f"[gpu {label}] nvidia-smi unavailable: {e}", file=sys.stderr)
        return {}
    snap = {"util_pct": util, "mem_mib": mem, "temp_c": temp, "sm_mhz": sm}
    print(f"[gpu {label}] {util:.0f}% busy, {mem:.0f} MiB used, {temp:.0f} C, SM {sm:.0f} MHz", file=sys.stderr)
    if util > 10 or mem > 2500:
        print(f"[gpu {label}] WARNING: something else is using the GPU; timings will be unreliable",
              file=sys.stderr)
    SNAPSHOTS.append({"label": label, **snap})
    return snap


# ---------------------------------------------------------------- running and saving

def _float(text: str) -> float:
    try:
        return float(text)
    except ValueError:  # MSVC prints nan as "-nan(ind)"
        return float("nan")


def run_cli(exe: Path, circuit: Path, flags: list[str]) -> dict:
    """Run qsim_cli with --json and return the parsed object; raise CliError with its stderr on failure.

    `norm` and `amps` ([index, re, im] each) are taken from the text output when the flags ask for them."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        proc = subprocess.run([str(exe), str(circuit), *flags, "--json", str(out)], capture_output=True, text=True,
                              errors="replace")
        if proc.returncode != 0:
            raise CliError(f"{Path(exe).name} {' '.join(flags)} exited with {proc.returncode}: {proc.stderr.strip()}")
        try:
            result = json.loads(out.read_text())
        except (OSError, ValueError) as e:
            raise CliError(f"{Path(exe).name} wrote no readable JSON ({e}): {proc.stderr.strip()}") from e
    if "circuit" in result:
        result["circuit"] = Path(result["circuit"]).name
    norm = re.search(r"(?m)^norm\s+(\S+)", proc.stdout)
    if norm:
        result["norm"] = _float(norm.group(1))
    amps = re.findall(r"(?m)^amp\s+(\d+)\s+(\S+)\s+(\S+)", proc.stdout)
    if amps:
        result["amps"] = [[int(i), _float(re_), _float(im)] for i, re_, im in amps]
    return result


def only_run(kind: str) -> list[str]:
    """qsim_cli's flags for only this kind of run, or none of them: ""."""
    return [x for r in RUNS for x in (f"--{r}", "on" if r == kind else "off")]


NO_RUNS = only_run("")  # every op is a launch of its own


def median(times: list[float]) -> float:
    """The median the way qsim_cli takes it."""
    return sorted(times)[len(times) // 2]


def ab_rounds(run_a, run_b, rounds: int) -> tuple[list, list]:
    """Run A and B `rounds` times each, swapping the order every round (AB, BA, AB, ...)."""
    a, b = [], []
    for i in range(rounds):
        order = [(run_a, a), (run_b, b)]
        for run, results in (order if i % 2 == 0 else order[::-1]):
            results.append(run())
    return a, b


def ab_stats(ta: list[float], tb: list[float]) -> dict:
    """Both medians and the per-round ratios B/A. "noise": their range includes 1.0."""
    ratios = [b / a for a, b in zip(ta, tb)]
    return {"a_ms": statistics.median(ta), "b_ms": statistics.median(tb), "ratio": statistics.median(ratios),
            "ratio_min": min(ratios), "ratio_max": max(ratios), "noise": min(ratios) <= 1.0 <= max(ratios)}


def write_results(path, kind: str, args, rows: list) -> None:
    """One JSON file: the machine, the arguments, the GPU snapshots and every raw time.

    Safe to call after every row, so that a run that dies half way leaves its results behind."""
    values = dict(vars(args))
    for key in PATH_ARGS:
        if values.get(key):
            values[key] = Path(values[key]).name
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"kind": kind, "provenance": provenance(), "args": _scrubbed(values),
            "snapshots": _scrubbed(SNAPSHOTS), "rows": _scrubbed(rows)}
    path.write_text(json.dumps(data, indent=1) + "\n")


# ---------------------------------------------------------------- used by run_mi300x.sh

def cmd_env(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = provenance()
    (out / "env.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "amd_smi_static"}, indent=1))
    agent = rocminfo_gpu()
    units = agent["compute_units"] if agent else None
    (out / "compute_units.txt").write_text(f"{units or 304}\n")

    ok = True
    if not agent or agent["isa"] != "gfx942":
        found = agent["isa"] if agent else "no GPU (is rocminfo installed, and may this user open /dev/kfd?)"
        print(f"{'WARNING' if args.smoke else 'ERROR'}: expected a gfx942 GPU, rocminfo shows {found}")
        ok = args.smoke
    else:
        print(f"gfx942 with {units} compute units")
        if units is not None and units < 304:
            print("WARNING: fewer than 304 compute units: the GPU is partitioned, so are its memory and bandwidth")
    total, used = vram_bytes()
    if total is None:
        print("WARNING: cannot read the GPU's free memory")
    else:
        free = (total - used) / 2**30
        print(f"GPU memory: {free:.1f} GiB free of {total / 2**30:.1f} GiB")
        if free < 130:
            print("WARNING: the largest states need 128 GiB and a little more; the `large` stage will fail")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("env", help="record the machine and check it")
    e.add_argument("--out", required=True)
    e.add_argument("--smoke", action="store_true", help="rehearsal: a wrong or missing GPU is only a warning")
    sub.add_parser("scrub", help="filter stdin, line by line")
    args = ap.parse_args()
    if args.cmd == "env":
        return cmd_env(args)
    for line in iter(sys.stdin.buffer.readline, b""):
        sys.stdout.buffer.write(scrub(line.decode("utf-8", "replace")).encode())
        sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
