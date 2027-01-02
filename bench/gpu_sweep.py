"""GPU bandwidth sweep: how close does each kind of op get to the memory ceiling?

For each target qubit t, runs 64 copies of one op on t and reports time per op and effective
bandwidth (read + write of every amplitude the op touches; a controlled op touches half the state)
in GB/s, and as a % of the measured ceiling when one is known. Ops: h, z, cx, cp, swap, matK (K targets).

    python bench/gpu_sweep.py [--qubits 28] [--precision f32] [--reps 5] [--ops h,cx,mat2,mat3]
                              [--targets 0,1,2,...] [--ceiling GBS] [--max-blocks N] [--json out.json]

A/B mode, for kernel experiments: two kernels (--ab direct,smem) or two builds with the same --kernel
(--exe A --exe-b B). Each round runs both once, in the order AB, BA, AB, ...; "B/A" is the median of the
per-round time ratios, with their min and max, and "noise" means that range includes 1.0.

Prints a markdown table, ready for BENCH.md. Benchmark on AC power.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NVIDIA_CEILING_GBS = 358.0  # BENCH.md, M0
KERNELS = ["auto", "shuffle", "direct", "smem"]


def mat_text(k: int, qubits: list[int]) -> str:
    # Dense k-qubit matrix (all entries 1/sqrt(dim), Hadamard-like magnitude); contents don't affect speed.
    dim = 2**k
    v = repr(1 / dim**0.5)
    return f"mat {k} {' '.join(map(str, qubits))} " + " ".join(f"{v} 0" for _ in range(dim * dim))


def spread_qubits(t: int, n: int, k: int) -> list[int]:
    """t first, then qubits spread around the register: t + n/2, t + n/3, t + n/5, ... (distinct)."""
    qs = [t]
    for step in (n // 2, n // 3, n // 5, n // 7, n // 11, 1, 2, 3):
        q = (t + step) % n
        if q not in qs:
            qs.append(q)
        if len(qs) == k:
            return qs
    raise ValueError(f"cannot pick {k} distinct qubits from {n}")


def op_line(kind: str, t: int, n: int, consecutive: bool = False) -> str:
    if kind == "h":
        return f"h {t}"
    if kind == "cx":
        return f"cx {(t + n // 2) % n} {t}"  # control far away, target t
    if kind == "z":
        return f"z {t}"
    if kind == "cp":
        return f"cp 0.3 {(t + n // 2) % n} {t}"
    if kind == "swap":
        return f"swap {t} {(t + n // 2) % n}"
    if kind.startswith("mat"):
        k = int(kind[3:])
        qs = [(t + i) % n for i in range(k)] if consecutive else spread_qubits(t, n, k)
        return mat_text(k, qs)
    raise ValueError(kind)


def run(exe: Path, path: Path, precision: str, reps: int, kernel: str = "auto",
        max_blocks: int | None = None) -> dict:
    # The copies must stay separate launches: 64 h on one qubit would run as one tile.
    flags = ["--gpu", f"--{precision}", "--reps", str(reps), "--kernel", kernel, *common.NO_RUNS]
    if max_blocks:
        flags += ["--max-blocks", str(max_blocks)]
    return common.run_cli(exe, path, flags)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qubits", type=int, default=28)
    ap.add_argument("--precision", choices=["f32", "f64"], default="f32")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ops", default="h,cx,mat2,mat3")
    ap.add_argument("--targets", default=None, help="comma-separated; default: every qubit")
    ap.add_argument("--count", type=int, default=64, help="ops per circuit")
    ap.add_argument("--kernel", choices=KERNELS, default="auto")
    ap.add_argument("--consecutive", action="store_true",
                    help="matK targets t, t+1, ..., t+K-1 instead of spread out (fused blocks look like this)")
    ap.add_argument("--exe", default=None, help="qsim_cli (default: $QSIM_CLI, else the one in build/)")
    ap.add_argument("--json", default=None, metavar="OUT", help="also save every raw time")
    ap.add_argument("--ceiling", type=float, default=None,
                    help=f"GB/s that the %% refers to (default {NVIDIA_CEILING_GBS:.0f} with nvidia-smi, else none)")
    ap.add_argument("--max-blocks", type=int, default=None, help="cap on blocks per launch")
    ab = ap.add_mutually_exclusive_group()
    ab.add_argument("--ab", default=None, metavar="A,B", help="A/B mode: two kernels")
    ab.add_argument("--exe-b", default=None, metavar="PATH", help="A/B mode: a second build, same --kernel")
    ap.add_argument("--rounds", type=int, default=10, help="A/B mode: runs of each side")
    args = ap.parse_args()

    n = args.qubits
    kinds = args.ops.split(",")
    targets = [int(x) for x in args.targets.split(",")] if args.targets else list(range(n))
    if args.ab and (len(args.ab.split(",")) != 2 or any(k not in KERNELS for k in args.ab.split(","))):
        ap.error(f"--ab takes two of {','.join(KERNELS)}")
    exe = common.find_exe(args.exe)
    ceiling = args.ceiling or (NVIDIA_CEILING_GBS if common.has_nvidia() else None)

    def percent(gbs: float) -> str:
        return f"{100 * gbs / ceiling:.0f}%"

    sides = None  # A/B mode: (name, exe, kernel) for A and B
    if args.ab:
        sides = [(k, exe, k) for k in args.ab.split(",")]
    elif args.exe_b:
        sides = [("build A", exe, args.kernel), ("build B", common.find_exe(args.exe_b), args.kernel)]

    layout = "consecutive targets" if args.consecutive else "spread targets"
    scale = f"; % of {ceiling:.0f} GB/s" if ceiling else ""
    what = f"A = {sides[0][0]}, B = {sides[1][0]}, {args.rounds} alternating rounds, " if sides else ""
    kernel = "" if args.ab else f"kernel {args.kernel}, "
    print(f"{n} qubits, {args.precision}, {what}{kernel}{layout}, {args.count} ops per run, median of {args.reps}; "
          f"bandwidth = bytes of touched amplitudes, read+write{scale}")
    print()
    columns = ["ms/op", "GB/s"] + (["%"] if ceiling else [])
    if sides:
        head = ["target", "op"] + [f"{s} {c}" for s in "AB" for c in columns] + ["B/A", "min", "max", ""]
    else:
        head = ["target"] + [f"{k} {c}" for k in kinds for c in columns]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))

    rows = []

    def save() -> None:
        if args.json:
            common.write_results(args.json, "gpu_sweep", args, rows)

    common.gpu_snapshot("before")
    with tempfile.TemporaryDirectory() as tmp:
        for t in targets:
            cells = []
            for kind in kinds:
                path = Path(tmp) / f"{kind}_{t}.qc"
                line = op_line(kind, t, n, args.consecutive)
                path.write_text(f"qubits {n}\n" + (line + "\n") * args.count)

                def cell(results: list[dict]) -> list[str]:
                    ms = common.median([common.median(r["times_ms"]) for r in results])
                    gbs = common.median([r["gbs"] for r in results])
                    return [f"{ms / args.count:.3f}", f"{gbs:.1f}"] + ([percent(gbs)] if ceiling else [])

                if sides:
                    ra, rb = common.ab_rounds(
                        *(lambda s=s: run(s[1], path, args.precision, args.reps, s[2], args.max_blocks)
                          for s in sides), args.rounds)
                    stats = common.ab_stats([common.median(r["times_ms"]) for r in ra],
                                            [common.median(r["times_ms"]) for r in rb])
                    print("| " + " | ".join([str(t), kind] + cell(ra) + cell(rb)
                                            + [f"{stats['ratio']:.3f}", f"{stats['ratio_min']:.3f}",
                                               f"{stats['ratio_max']:.3f}", "noise" if stats["noise"] else ""])
                          + " |", flush=True)
                    rows.append({"target": t, "op": kind, "a": sides[0][0], "b": sides[1][0], **stats,
                                 "a_runs": ra, "b_runs": rb})
                else:
                    result = run(exe, path, args.precision, args.reps, args.kernel, args.max_blocks)
                    cells += cell([result])
                    rows.append({"target": t, "op": kind, "result": result})
                save()
            if not sides:
                print(f"| {t} | " + " | ".join(cells) + " |", flush=True)
    common.gpu_snapshot("after")
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
