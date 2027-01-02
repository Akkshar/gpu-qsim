"""Gate-fusion benchmark: the same circuits on the GPU with fusion off and at several block sizes.

Circuits (all written as .qc into bench/circuits/):
  qft      textbook QFT: h + controlled-phase ladder per qubit, then the reversal swaps
  layered  random-circuit-sampling style: each layer = a random u3 on every qubit, then cz on
           neighbouring pairs (even pairs on even layers, odd pairs on odd layers)
  ghz      h 0, then a cx chain
  random   tests/qiskit_check.py mix: random gates on random (far-apart) qubits; little to fuse

  qaoa     bench/circuits.py: MaxCut on a ring

    python bench/fusion_bench.py [--qubits 28] [--precision f32] [--reps 3] [--fuse 0,2,3,4,5]
                                 [--circuits qft,layered,qaoa,ghz] [--layers 20] [--fuse-mode best]
                                 [--max-blocks N] [--json out.json]

--fuse-mode defaults to best. Numbers recorded before that became the default used commute.

--ab-what compares kernels (the default), fusion strategies, or the runs of gates that qsim_cli can do in one
launch: --ab on,off --ab-what tiles (or chains, reversal, diagonal; runs: all four).

A/B mode (--ab): each round runs both settings once, in the order AB, BA, AB, ...; "B/A" is the median of
the per-round time ratios, with their min and max, and "noise" means that range includes 1.0.

Prints a markdown table. Benchmark on AC power.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ROOT = common.ROOT
KERNELS = ["auto", "shuffle", "direct", "smem"]
FUSE_MODES = ["best", "commute", "inorder"]
OUT = ROOT / "bench" / "circuits"
sys.path.insert(0, str(ROOT / "tests"))


def qft(n: int) -> list[str]:
    lines = [f"qubits {n}"]
    for j in range(n):
        lines.append(f"h {j}")
        for k in range(j + 1, n):
            lines.append(f"cp {repr(math.pi / 2 ** (k - j))} {k} {j}")
    for j in range(n // 2):
        lines.append(f"swap {j} {n - 1 - j}")
    return lines


def layered(n: int, layers: int, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    lines = [f"qubits {n}"]
    for layer in range(layers):
        for q in range(n):
            t, p, l = (rng.uniform(-math.pi, math.pi) for _ in range(3))
            lines.append(f"u3 {repr(t)} {repr(p)} {repr(l)} {q}")
        for q in range(layer % 2, n - 1, 2):
            lines.append(f"cz {q} {q + 1}")
    return lines


def ghz(n: int) -> list[str]:
    return [f"qubits {n}", "h 0"] + [f"cx {q} {q + 1}" for q in range(n - 1)]


def random_mix(n: int, depth: int = 200, seed: int = 7) -> list[str]:
    import qiskit_check  # tests/qiskit_check.py

    _, lines = qiskit_check.random_ops(n, depth, random.Random(seed), with_qiskit=False)
    return lines


def run(exe: Path, path: Path, precision: str, reps: int, fuse: int, kernel: str = "auto",
        fuse_mode: str = "best", max_blocks: int | None = None, more: tuple[str, ...] = ()) -> dict:
    flags = ["--gpu", f"--{precision}", "--reps", str(reps), "--kernel", kernel]
    if fuse:
        flags += ["--fuse", str(fuse), "--fuse-mode", fuse_mode]
    if max_blocks:
        flags += ["--max-blocks", str(max_blocks)]
    return common.run_cli(exe, path, [*flags, *more])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qubits", type=int, default=28)
    ap.add_argument("--precision", choices=["f32", "f64"], default="f32")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--fuse", default="0,2,3,4,5", help="block sizes, 0 (off) to 6")
    ap.add_argument("--circuits", default="qft,layered,qaoa,ghz", help="also: random")
    ap.add_argument("--layers", type=int, default=20)
    ap.add_argument("--kernel", choices=KERNELS, default="auto")
    ap.add_argument("--fuse-mode", choices=FUSE_MODES, default="best")
    ap.add_argument("--exe", default=None, help="qsim_cli (default: $QSIM_CLI, else the one in build/)")
    ap.add_argument("--json", default=None, metavar="OUT", help="also save every raw time")
    ap.add_argument("--max-blocks", type=int, default=None, help="cap on blocks per launch")
    ap.add_argument("--ab", default=None, metavar="A,B",
                    help="A/B mode: alternate two settings run by run (cancels thermal drift); kernels by "
                         "default, fusion strategies with --ab-what fuse-mode (e.g. --ab inorder,commute)")
    ap.add_argument("--ab-what", choices=["kernel", "fuse-mode", "runs", *common.RUNS], default="kernel")
    ap.add_argument("--rounds", type=int, default=5, help="A/B mode: alternating runs per setting")
    args = ap.parse_args()

    n = args.qubits
    import circuits as shared  # bench/circuits.py

    makers = {"qft": lambda: qft(n), "layered": lambda: layered(n, args.layers), "ghz": lambda: ghz(n),
              "random": lambda: random_mix(n), "qaoa": lambda: shared.qaoa(n)}
    fuses = [int(x) for x in args.fuse.split(",")]
    if any(k < 0 or k > 6 for k in fuses):
        ap.error("--fuse takes 0 to 6")
    if args.ab:
        allowed = {"kernel": KERNELS, "fuse-mode": FUSE_MODES}.get(args.ab_what, ["on", "off"])
        if len(args.ab.split(",")) != 2 or any(x not in allowed for x in args.ab.split(",")):
            ap.error(f"--ab takes two of {','.join(allowed)}")
    exe = common.find_exe(args.exe)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    def save() -> None:
        if args.json:
            common.write_results(args.json, "fusion_bench", args, rows)

    common.gpu_snapshot("before")

    if args.ab:
        # This laptop's GPU drifts ~10% between back-to-back runs as it heats up, which is as big as
        # the effects being compared. Alternating AB, BA, AB, ... exposes both to the same conditions.
        ka, kb = args.ab.split(",")

        def run_ab(path, k, setting):
            kernel, mode, more = args.kernel, args.fuse_mode, ()
            if args.ab_what == "kernel":
                kernel = setting
            elif args.ab_what == "fuse-mode":
                mode = setting
            else:
                kinds = common.RUNS if args.ab_what == "runs" else (args.ab_what,)
                more = tuple(x for kind in kinds for x in (f"--{kind}", setting))
            return run(exe, path, args.precision, args.reps, k, kernel, mode, args.max_blocks, more)

        print(f"{n} qubits, {args.precision}, GPU, A/B interleaved ({args.ab_what}): A = {ka}, B = {kb}, "
              f"median of {args.rounds} alternating runs each, every run the median of {args.reps}")
        print()
        print(f"| circuit | K | A launches | B launches | A: {ka} ms | B: {kb} ms | B/A | min | max | |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name in args.circuits.split(","):
            path = OUT / f"{name}{n}.qc"
            path.write_text("\n".join(makers[name]()) + "\n")
            for k in fuses:
                ra, rb = common.ab_rounds(lambda: run_ab(path, k, ka), lambda: run_ab(path, k, kb), args.rounds)
                stats = common.ab_stats([common.median(r["times_ms"]) for r in ra],
                                        [common.median(r["times_ms"]) for r in rb])
                print(f"| {name} | {k or '-'} | {ra[0]['launches']} | {rb[0]['launches']} | {stats['a_ms']:.0f} | "
                      f"{stats['b_ms']:.0f} | {stats['ratio']:.3f} | {stats['ratio_min']:.3f} | "
                      f"{stats['ratio_max']:.3f} | {'noise' if stats['noise'] else ''} |", flush=True)
                rows.append({"circuit": name, "fuse": k, "a": ka, "b": kb, **stats, "a_runs": ra, "b_runs": rb})
                save()
        common.gpu_snapshot("after")
        save()
        return 0

    print(f"{n} qubits, {args.precision}, GPU, kernel {args.kernel}, fuse mode {args.fuse_mode}, "
          f"median of {args.reps}")
    print()
    print("| circuit | gates | " + " | ".join(f"K={k} launches | K={k} ms" if k else "unfused ms" for k in fuses)
          + " | best speedup |")
    print("|---|---|" + "---|" * (sum(2 if k else 1 for k in fuses)) + "---|")
    for name in args.circuits.split(","):
        lines = makers[name]()
        path = OUT / f"{name}{n}.qc"
        path.write_text("\n".join(lines) + "\n")
        cells, base, best = [], None, None
        for k in fuses:
            result = run(exe, path, args.precision, args.reps, k, args.kernel, args.fuse_mode, args.max_blocks)
            ms = common.median(result["times_ms"])
            if k == 0:
                base = ms
                cells.append(f"{ms:.0f}")
            else:
                cells += [str(result["launches"]), f"{ms:.0f}"]
            best = ms if best is None else min(best, ms)
            rows.append({"circuit": name, "fuse": k, "gates": len(lines) - 1, "result": result})
            save()
        speedup = f"{base / best:.2f}x" if base else "-"
        print(f"| {name} | {len(lines) - 1} | " + " | ".join(cells) + f" | {speedup} |", flush=True)
    common.gpu_snapshot("after")
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
