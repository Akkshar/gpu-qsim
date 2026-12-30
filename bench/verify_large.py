"""Check states that are too big to dump or to compare with Qiskit.

For every size in --qubits:
  ghz       h 0, then a cx chain: amplitudes 0 and 2^n - 1 are 1/sqrt(2), two others are 0
  mirror    two layers of random u3 and cz, then their exact inverse: the state is |0...0> again,
            run unfused and with --fuse 5
and in all of them the norm is 1. A non-finite value fails. Exit code 1 if anything fails.

    python bench/verify_large.py --qubits 33,34 --precision f32 [--exe path] [--json out.json]

Time, as an estimate from arithmetic and not a measurement: at 34 qubits in f32 (or 33 in f64) one pass
over the state reads and writes 275 GB, about 0.09 s at 3 TB/s. ghz has 34 gates, all but one touching
half the state (about 1.6 s); mirror has 136 u3 and 66 cz (about 16 s unfused, a few seconds fused).
About 25 s of GPU time per size.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import tempfile
from pathlib import Path

import common

# f32 and f64: how far an amplitude, and the norm, may be from the exact value.
TOLERANCE = {"f32": 2e-4, "f64": 1e-9}


def ghz(n: int) -> list[str]:
    return [f"qubits {n}", "h 0"] + [f"cx {q} {q + 1}" for q in range(n - 1)]


def mirror(n: int, layers: int = 2, seed: int = 7) -> list[str]:
    """A layered circuit followed by its inverse. u3(t, p, l) is undone by u3(-t, -l, -p); cz by itself."""
    rng = random.Random(seed)
    forward, backward = [], []
    for layer in range(layers):
        for q in range(n):
            t, p, l = (rng.uniform(-math.pi, math.pi) for _ in range(3))
            forward.append(f"u3 {t!r} {p!r} {l!r} {q}")
            backward.append(f"u3 {-t!r} {-l!r} {-p!r} {q}")
        for q in range(layer % 2, n - 1, 2):
            forward.append(f"cz {q} {q + 1}")
            backward.append(f"cz {q} {q + 1}")
    return [f"qubits {n}"] + forward + backward[::-1]


def check(result: dict, expected: dict[int, float], tol: float) -> list[str]:
    """Compare the norm and the amplitudes with the exact (real) values; return what is wrong."""
    wrong = []
    norm = result.get("norm")
    if norm is None or not math.isfinite(norm) or abs(norm - 1) > tol:
        wrong.append(f"norm is {norm}, expected 1")
    amps = {i: (re, im) for i, re, im in result.get("amps", [])}
    for index, want in expected.items():
        if index not in amps:
            wrong.append(f"amplitude {index} is missing from the output")
            continue
        re, im = amps[index]
        if not (math.isfinite(re) and math.isfinite(im)) or abs(complex(re, im) - want) > tol:
            wrong.append(f"amplitude {index} is ({re}, {im}), expected ({want}, 0)")
    return wrong


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qubits", required=True, help="one size, or several separated by commas (at least 2)")
    ap.add_argument("--precision", choices=["f32", "f64"], default="f32")
    ap.add_argument("--exe", default=None)
    ap.add_argument("--json", default=None, metavar="FILE")
    args = ap.parse_args()
    sizes = [int(x) for x in args.qubits.split(",")]
    if min(sizes) < 2:
        ap.error("--qubits must be at least 2")
    exe = common.find_exe(args.exe)
    tol = TOLERANCE[args.precision]

    rows, failed = [], 0
    common.gpu_snapshot("before")
    with tempfile.TemporaryDirectory() as tmp:
        for n in sizes:
            last, half = 2**n - 1, 2 ** (n - 1)
            zero = {0: 1.0, 1: 0.0, half: 0.0, last: 0.0}
            cases = [("ghz", ghz(n), 0, {0: math.sqrt(0.5), 1: 0.0, half: 0.0, last: math.sqrt(0.5)}),
                     ("mirror", mirror(n), 0, zero),
                     ("mirror", mirror(n), 5, zero)]
            if n == 2:  # 1 and 2^(n-1) are the same index
                cases[0] = ("ghz", ghz(n), 0, {0: math.sqrt(0.5), 1: 0.0, 2: 0.0, last: math.sqrt(0.5)})
            for name, lines, fuse, expected in cases:
                path = Path(tmp) / f"{name}{n}.qc"
                path.write_text("\n".join(lines) + "\n")
                flags = ["--gpu", f"--{args.precision}", "--reps", "1", "--norm",
                         "--amps", ",".join(map(str, expected))]
                if fuse:
                    flags += ["--fuse", str(fuse)]
                row = {"check": name, "qubits": n, "precision": args.precision, "fuse": fuse}
                try:
                    row["result"] = common.run_cli(exe, path, flags)
                    row["errors"] = check(row["result"], expected, tol)
                except common.CliError as e:
                    row["errors"] = [str(e)]
                row["passed"] = not row["errors"]
                failed += not row["passed"]
                rows.append(row)
                if args.json:
                    common.write_results(args.json, "verify_large", args, rows)
                label = f"{name} n={n} {args.precision}" + (f" fuse {fuse}" if fuse else "")
                times = row.get("result", {}).get("times_ms")
                print(f"{'PASS' if row['passed'] else 'FAIL'} {label}"
                      + (f"   {common.median(times):.0f} ms" if times else ""), flush=True)
                for why in row["errors"]:
                    print(f"     {why}", flush=True)
    common.gpu_snapshot("after")
    if args.json:
        common.write_results(args.json, "verify_large", args, rows)
    print(f"{len(rows) - failed}/{len(rows)} checks passed (tolerance {tol:g})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
