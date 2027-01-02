"""What one launch of each kernel costs, next to what the planner (src/fusion/plan.cpp) thinks it costs.

The planner cuts a circuit into tiles, diagonal runs, dense blocks and single gates by costs that were
measured on an RTX 3070 Ti Laptop. On another GPU, run this first: every circuit here is one launch, so its
time in passes over the state is the number the planner should have.

    python bench/run_costs.py [--qubits 28] [--precision f32] [--seconds 1] [--exe PATH] [--json out.json]

Each launch is repeated for about --seconds. A handful of repeats is too short: the GPU is still raising its
clock then, and launches limited by arithmetic came out 40% too slow (launches limited by memory didn't).

Prints three markdown tables:
  launches   time of each, in ms and in passes (1 pass = one u3 gate), and the planner's estimate
  weights    the constants in TileScan::cost, DiagonalScan::cost and dense_cost that would fit these times
  read-only  sampling just below and just above the switch to the full scan, and expectation values

"at most": the kernel was still waiting for memory, so the gates cost less than could be measured.
Benchmark on AC power.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from gpu_sweep import mat_text, spread_qubits  # noqa: E402

SUM_QUBITS = 12  # sample() adds up blocks of 2^12 amplitudes, and uses them for up to one shot per block
MEMORY_BOUND = 1.05  # passes
MOST_REPS = 1000


def u3(q: int, i: int) -> str:
    return f"u3 {0.3 + 0.01 * i} 0.2 0.1 {q}"


def tile_qubits(n: int) -> list[int]:
    """Ten qubits that make one tile: the lowest four, and six spread over the rest."""
    return [0, 1, 2, 3] + [4 + i * (n - 5) // 5 for i in range(6)]


def launches(n: int) -> list[tuple[str, list[str], str]]:
    """(name, gates, the only kind of run to leave on). Each is meant to be one launch."""
    tile = tile_qubits(n)
    pairs = [(tile[i], tile[i + 5]) for i in range(5)]
    # Gates on the same qubit merge into one, so a layer of cx goes between two layers of matrices. A phase
    # passes the control of a cx, so there it takes a cx each way.
    matrices, phases = [], []
    for layer in range(4):
        matrices += [u3(q, layer) for q in tile] + [f"cx {a} {b}" for a, b in pairs]
    for layer in range(3):
        phases += [f"p {0.3 + 0.01 * layer} {q}" for q in tile]
        phases += [f"cx {x} {y}" for a, b in pairs for x, y in ((a, b), (b, a))]
    flips = [f"cx {x} {y}" for a, b in pairs for x, y in ((a, b), (b, a))]
    rz = [f"rz 0.3 {q}" for q in range(n)]
    far = [(a, b) for a in range(6) for b in range(7, n)][:: max(1, 6 * (n - 7) // 16)][:16]
    far_rz = [[f"cx {a} {b}", f"rz 0.3 {b}", f"cx {a} {b}"] for a, b in far]
    rows = [
        ("tile, 10 matrices", matrices[:10], "tiles"),
        ("tile, 40 matrices + 20 flips", matrices, "tiles"),
        ("tile, 30 phases + 30 flips", phases, "tiles"),
        ("tile, 60 flips", flips * 6, "tiles"),
        ("diagonal, 1 table", rz[:7], "diagonal"),
        (f"diagonal, rz on all {n}", rz, "diagonal"),
    ]
    for count in (8, 16):
        rows.append((f"diagonal, rz on all {n} + {count} far pairs", rz + sum(far_rz[:count], []), "diagonal"))
    for k in range(2, 7):
        rows.append((f"dense {k}, spread", [mat_text(k, spread_qubits(n // 2, n, k))], ""))
        rows.append((f"dense {k}, lowest", [mat_text(k, list(range(k)))], ""))
    return rows


def weights(cost: dict[str, float], n: int) -> dict[str, tuple[float, bool]]:
    """The planner's constants from the cost of each launch in passes: (value, only an upper bound)."""
    out = {}

    def rest(name: str, fixed: float, count: int) -> tuple[float, bool]:
        return max(0.0, cost[name] - fixed) / count, cost[name] < MEMORY_BOUND

    if "tile, 60 flips" in cost:
        flip, at_most = out["tile: flip"] = rest("tile, 60 flips", 0, 60)
        for key, name, flips, count in (("tile: matrix", "tile, 40 matrices + 20 flips", 20, 40),
                                        ("tile: phase", "tile, 30 phases + 30 flips", 30, 30)):
            if name in cost:
                # Flips that cost nothing measurable must not be taken off.
                out[key] = rest(name, 0 if at_most else flips * flip, count)
    some, many = (f"diagonal, rz on all {n} + {count} far pairs" for count in (8, 16))
    if some in cost and many in cost:  # too low if the run with 8 was still waiting for memory
        out["diagonal: pair"] = rest(many, cost[some], 8)
    for k in range(2, 7):
        if f"dense {k}, spread" in cost:
            out[f"dense: {k} targets"] = cost[f"dense {k}, spread"], False
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qubits", type=int, default=28)
    ap.add_argument("--precision", choices=["f32", "f64"], default="f32")
    ap.add_argument("--seconds", type=float, default=1.0, help="how long to repeat each launch (0: run it once)")
    ap.add_argument("--exe", default=None, help="qsim_cli (default: $QSIM_CLI, else the one in build/)")
    ap.add_argument("--json", default=None, metavar="OUT", help="also save every raw time")
    args = ap.parse_args()
    n = args.qubits
    if n < SUM_QUBITS:
        ap.error(f"--qubits must be at least {SUM_QUBITS}")
    exe = common.find_exe(args.exe)
    rows: list[dict] = []
    common.gpu_snapshot("before")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "launch.qc"

        def measure(name: str, gates: list[str], flags: list[str], what: str = "times_ms") -> dict:
            path.write_text("\n".join([f"qubits {n}", *gates]) + "\n")

            def run(reps: int) -> dict:
                return common.run_cli(exe, path, ["--gpu", f"--{args.precision}", "--reps", str(reps), *flags])

            result = run(3 if args.seconds else 1)
            if args.seconds:
                ms = result[what] if what != "times_ms" else common.median(result[what])
                result = run(min(MOST_REPS, max(5, round(1000 * args.seconds / ms))))
            rows.append({"name": name, "flags": flags, "result": result})
            if args.json:
                common.write_results(args.json, "run_costs", args, rows)
            return result

        def one_pass() -> float:
            return common.median(measure("one u3", [u3(n // 2, 0)], common.NO_RUNS)["times_ms"])

        todo = launches(n)
        before = one_pass()
        measured = [(name, measure(name, gates, common.only_run(kind))) for name, gates, kind in todo]
        after = one_pass()
        pass_ms = (before + after) / 2

        print(f"{n} qubits, {args.precision}, each launch repeated for {args.seconds:g} s; 1 pass = {pass_ms:.3f} ms "
              f"({before:.3f} before, {after:.3f} after)")
        print()
        print("| launch | ms | passes | planner |  |")
        print("|---|---|---|---|---|")
        planned, real = {}, {}
        for name, result in measured:
            ms = common.median(result["times_ms"])
            note = ""
            if result["launches"] != 1:
                note = f"cut into {result['launches']} launches, so not used below"
            else:
                planned[name], real[name] = result["pass_cost"], ms / pass_ms
                if not 0.8 <= real[name] / planned[name] <= 1.25:
                    note = f"{real[name] / planned[name]:.2f}x the estimate"
            print(f"| {name} | {ms:.3f} | {ms / pass_ms:.2f} | {result['pass_cost']:.2f} | {note} |")

        print()
        print("| weight, in passes | planner | measured |")
        print("|---|---|---|")
        fit = weights(real, n)
        for key, (old, old_at_most) in weights(planned, n).items():
            new, at_most = fit[key]
            print(f"| {key} | {'at most ' * old_at_most}{old:.3f} | {'at most ' * at_most}{new:.3f} |")

        print()
        print("| read-only | ms | passes |")
        print("|---|---|---|")
        plus = [f"h {q}" for q in range(n)]  # every outcome is equally likely
        blocks = 1 << (n - SUM_QUBITS)
        for what, shots in (("block sums", min(100, blocks)), ("block sums", blocks), ("full scan", blocks + 1)):
            ms = measure(f"sample, {shots} shots", plus, ["--shots", str(shots)], "sample_ms")["sample_ms"]
            print(f"| sample, {shots} shots ({what}) | {ms:.3f} | {ms / pass_ms:.2f} |")
        z = [f"Z{q} Z{n - 1}" for q in range(8)]
        for name, strings in (("1 string with X and Y", [f"X3 Y{n - 1}"]), ("8 strings of Z", z)):
            flags = [x for s in strings for x in ("--expect", s)]
            ms = measure(f"expect, {name}", plus, flags, "expect_ms")["expect_ms"]
            print(f"| expect, {name} | {ms:.3f} | {ms / pass_ms:.2f} |")

    common.gpu_snapshot("after")
    if args.json:
        common.write_results(args.json, "run_costs", args, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
