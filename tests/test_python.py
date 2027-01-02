"""Python bindings, checked against Qiskit.  Run:  python -m pytest tests/test_python.py -q
(after building with the Python module: .\\build.ps1, which turns it on when .venv has nanobind)."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))

import qsim  # noqa: E402

DEVICES = ["cpu"] + (["gpu"] if qsim.has_cuda else [])


def test_bell_builder():
    psi = qsim.statevector(qsim.Circuit(2).h(0).cx(0, 1), device="cpu", precision="f64")
    assert psi.dtype == np.complex128 and psi.shape == (4,)
    np.testing.assert_allclose(psi, [1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)], atol=1e-15)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_random_circuits_match_qiskit(device, precision):
    from qiskit.quantum_info import Statevector
    import qiskit_check

    rng = random.Random(5)
    tol = 2e-4 if precision == "f32" else 1e-10
    for _ in range(20):
        n = rng.randint(2, 10)
        qc, lines = qiskit_check.random_ops(n, rng.randint(5, 60), rng, with_qiskit=True)
        compiled = qsim.parse_qc("\n".join(lines))
        for fuse_qubits in (0, 4):
            got = qsim.statevector(compiled, device=device, precision=precision, fuse_qubits=fuse_qubits)
            np.testing.assert_allclose(got, Statevector(qc).data, atol=tol)


def test_qasm_from_qiskit():
    from qiskit import qasm2
    from qiskit.quantum_info import Statevector
    import qiskit_check

    rng = random.Random(9)
    for _ in range(10):
        qc, _ = qiskit_check.random_ops(6, 40, rng, with_qiskit=True, allow_mat=False)
        c = qsim.Circuit.from_qasm(qasm2.dumps(qc))
        np.testing.assert_allclose(qsim.statevector(c, device="cpu", precision="f64"), Statevector(qc).data,
                                   atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_counts(device):
    counts = qsim.sample_counts(qsim.Circuit(3).h(0).cx(0, 1).cx(1, 2), shots=4000, seed=3, device=device)
    assert set(counts) == {"000", "111"}
    assert sum(counts.values()) == 4000
    assert abs(counts["000"] - 2000) < 200
    assert counts == qsim.sample_counts(qsim.Circuit(3).h(0).cx(0, 1).cx(1, 2), shots=4000, seed=3, device=device)
    # bitstring order: qubit n-1 first
    assert qsim.sample_counts(qsim.Circuit(3).x(0), shots=10, device=device) == {"001": 10}


def test_unitary_and_low_level_api():
    # unitary(): qubits[0] is the matrix's low bit. X on bit 0 of a 2-qubit matrix, targets [2, 0] -> flips qubit 2.
    m = np.kron(np.eye(2), [[0, 1], [1, 0]])
    psi = qsim.statevector(qsim.Circuit(3).unitary(m, [2, 0]), device="cpu", precision="f64")
    assert abs(psi[0b100]) == pytest.approx(1)

    c = qsim.Circuit(4).h(0).h(1).h(2).h(3).cx(0, 1).cx(2, 3).compile()
    assert len(c) == 6 and c.num_qubits == 4
    assert len(qsim.fuse(c, 2)) < len(c)
    sv = qsim.simulator(4, device="cpu", precision="f64")
    sv.run(c)
    assert sv.norm_squared() == pytest.approx(1)
    assert sv.probabilities().sum() == pytest.approx(1)
    assert sv.measure(0, seed=1) in (0, 1)


def test_errors():
    with pytest.raises(RuntimeError, match="unsupported gate"):
        qsim.Circuit.from_qasm('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nfoo q[0];')
    with pytest.raises(RuntimeError, match="out of range"):
        qsim.parse_qc("qubits 2\nh 5")
    with pytest.raises(ValueError):
        qsim.fuse(qsim.parse_qc("qubits 1\nh 0"), 9)
    with pytest.raises(ValueError):
        qsim.simulator(2, device="tpu")


def test_max_diff_fails_a_nan_state():
    import qiskit_check

    want = np.array([1, 0], dtype=np.complex128)
    assert qiskit_check.max_diff(want.copy(), want) == 0
    for bad in (np.nan, np.inf, complex(0, np.nan)):
        assert qiskit_check.max_diff(np.array([1, bad], dtype=np.complex128), want) == math.inf


def test_measure_draws_differ_between_calls():
    plus = qsim.parse_qc("qubits 8\n" + "".join(f"h {q}\n" for q in range(8)))

    def outcomes(**kwargs):
        sv = qsim.simulator(8, device="cpu", precision="f64")
        sv.run(plus)
        return [sv.measure(q, **kwargs) for q in range(8)]

    runs = [outcomes() for _ in range(3)]
    assert len({bit for run in runs for bit in run}) == 2
    assert runs[0] == runs[1] == runs[2]  # every state starts from the same seed
    # seed= restarts the generator, so the same draw comes out each time
    assert len(set(outcomes(seed=1))) == 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_expectation_matches_qiskit(device, precision):
    from qiskit.quantum_info import SparsePauliOp, Statevector
    import qiskit_check

    rng = random.Random(17)
    tol = 2e-4 if precision == "f32" else 1e-10
    for _ in range(10):
        n = rng.randint(2, 10)
        qc, lines = qiskit_check.random_ops(n, 40, rng, with_qiskit=True)
        psi = Statevector(qc)
        labels = ["".join(rng.choice("IXYZ") for _ in range(n)) for _ in range(6)]
        labels += ["".join(rng.choice("IZ") for _ in range(n)) for _ in range(12)]  # more than one pass takes
        strings = [" ".join(f"{p}{q}" for q, p in enumerate(reversed(label)) if p != "I") for label in labels]
        want = [psi.expectation_value(SparsePauliOp(label)).real for label in labels]
        got = qsim.expectation(qsim.parse_qc("\n".join(lines)), strings, device=device, precision=precision)
        np.testing.assert_allclose(got, want, atol=tol)


def test_expectation_of_one_string():
    bell = qsim.Circuit(2).h(0).cx(0, 1)
    assert qsim.expectation(bell, "x0 X1", device="cpu") == pytest.approx(1, abs=1e-6)
    assert qsim.expectation(bell, "Y0Y1", device="cpu") == pytest.approx(-1, abs=1e-6)
    assert qsim.expectation(bell, [], device="cpu") == []
    for bad in ("Z2", "Z0 Z0", "A1"):
        with pytest.raises(ValueError):
            qsim.expectation(bell, bad, device="cpu")


def _cli() -> Path:
    name = "qsim_cli.exe" if sys.platform == "win32" else "qsim_cli"
    for exe in (ROOT / "build" / "Release" / name, ROOT / "build" / name):
        if exe.exists():
            return exe
    pytest.skip("qsim_cli is not built")


def _run_cli(*args):
    return subprocess.run([str(_cli()), *map(str, args)], capture_output=True, text=True, encoding="utf-8")


def test_cli_norm_amps_and_json(tmp_path):
    circuit = tmp_path / "bell pair.qc"
    circuit.write_text("qubits 2\nh 0\ncx 0 1\n")
    out = tmp_path / "run.json"
    proc = _run_cli(circuit, "--norm", "--amps", "0,3,1", "--reps", 3, "--kernel", "smem", "--max-blocks", 2,
                    "--ceiling", 100, "--json", out)
    assert proc.returncode == 0, proc.stderr
    lines = [line.split() for line in proc.stdout.splitlines()]
    norm = [float(x[1]) for x in lines if x[0] == "norm"]
    amps = [(int(x[1]), float(x[2]), float(x[3])) for x in lines if x[0] == "amp"]
    assert norm == [pytest.approx(1)]
    assert [a[0] for a in amps] == [0, 3, 1]
    assert [a[1] for a in amps] == pytest.approx([1 / math.sqrt(2), 1 / math.sqrt(2), 0])

    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report) == {"circuit", "qubits", "input_ops", "ops", "launches", "precision", "backend", "device", "kernel",
                           "chains", "reversal", "diagonal", "tiles", "fuse", "fuse_mode", "pass_cost", "fusion_ms",
                           "max_blocks", "times_ms", "bytes", "gbs", "norm", "amps"}
    assert report["circuit"] == "bell pair.qc"
    assert (report["qubits"], report["input_ops"], report["ops"]) == (2, 2, 2)
    assert (report["precision"], report["backend"], report["kernel"], report["fuse"]) == ("f64", "cpu", "smem", 0)
    for run in ("chains", "reversal", "diagonal", "tiles"):  # the CPU backend has none of them
        assert report[run] is False
    assert len(report["times_ms"]) == 3
    assert report["bytes"] == 2 * 4 * 16 * 1.5
    assert report["norm"] == norm[0]
    assert [(a["index"], a["re"], a["im"]) for a in report["amps"]] == amps


def test_cli_json_after_fusion(tmp_path):
    circuit = tmp_path / "c.qc"
    circuit.write_text("qubits 2\nh 0\nh 1\ncx 0 1\n")
    out = tmp_path / "run.json"
    proc = _run_cli(circuit, "--f32", "--fuse", 2, "--fuse-mode", "inorder", "--json", out)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert (report["input_ops"], report["ops"], report["fuse"], report["fuse_mode"]) == (3, 1, 2, "inorder")
    assert report["precision"] == "f32"
    assert "norm" not in report and "amps" not in report


# QAOA's shape: couplings written cx-rz-cx between layers of rx, then a few ops that no tile or diagonal run takes.
def _layers(n):
    lines = [f"qubits {n}"] + [f"h {q}" for q in range(n)]
    for layer in range(3):
        for q in range(n):
            r = (q + 1 + layer) % n
            lines += [f"cx {q} {r}", f"rz {0.3 + 0.1 * q} {r}", f"cx {q} {r}"]
        lines += [f"rx {0.2 + 0.05 * q} {q}" for q in range(n)]
        lines += [f"swap {layer} {n - 1}", f"cp 0.7 1 {n - 2}"]
    return "\n".join(lines) + "\n"


@pytest.mark.skipif(not qsim.has_cuda, reason="needs the GPU backend")
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_gpu_runs_give_the_same_state_and_are_planned_for(precision):
    c = qsim.parse_qc(_layers(12))
    want = qsim.statevector(c, device="cpu", precision="f64", fuse_qubits=0)
    for fuse_qubits in (0, 1, 3, 5):
        got = qsim.statevector(c, device="gpu", precision=precision, fuse_qubits=fuse_qubits)
        assert np.abs(got - want).max() < (1e-5 if precision == "f32" else 1e-12)
    runs = qsim.simulator(12, "gpu", precision).run_kernels()
    assert all(runs[k] for k in ("chains", "reversal", "diagonal", "tiles"))
    assert precision == "f64" or not runs["slow_doubles"]
    assert c.pass_cost(**runs) < 0.7 * c.pass_cost()
    assert not any(qsim.simulator(12, "cpu", precision).run_kernels().values())


@pytest.mark.skipif(not qsim.has_cuda, reason="needs the GPU backend")
def test_cli_switches_for_gpu_runs(tmp_path):
    circuit, out = tmp_path / "c.qc", tmp_path / "run.json"
    circuit.write_text(_layers(12))
    costs = []
    for off in ([], ["--tiles", "off"], ["--tiles", "off", "--diagonal", "off"], ["--kernel", "direct"]):
        proc = _run_cli(circuit, "--gpu", "--f32", *off, "--json", out)
        assert proc.returncode == 0, proc.stderr
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["tiles"] is (not off) and report["diagonal"] is (off in ([], ["--tiles", "off"]))
        costs.append(report["pass_cost"])
    assert costs[0] < costs[1] < costs[2] <= costs[3]
    assert _run_cli(circuit, "--tiles", "maybe").returncode == 2


def test_cli_expectation(tmp_path):
    circuit = tmp_path / "c.qc"
    circuit.write_text("qubits 2\nh 0\ncx 0 1\n")
    out = tmp_path / "run.json"
    proc = _run_cli(circuit, "--expect", "Y0 Y1", "--expect", "Z0", "--json", out)
    assert proc.returncode == 0, proc.stderr
    printed = [line[len("expect "):].split(" = ") for line in proc.stdout.splitlines() if line.startswith("expect ")]
    assert [p[0] for p in printed] == ["Y0 Y1", "Z0"]
    assert [float(p[1]) for p in printed] == pytest.approx([-1, 0])
    values = json.loads(out.read_text(encoding="utf-8"))["expectation"]
    assert [(v["pauli"], v["value"]) for v in values] == [(p[0], float(p[1])) for p in printed]
    proc = _run_cli(circuit, "--expect", "Z2")
    assert proc.returncode == 1 and "Z2" in proc.stderr


def test_cli_rejects_bad_values(tmp_path):
    circuit = tmp_path / "c.qc"
    circuit.write_text("qubits 2\nh 0\n")
    for bad in (["--amps", "0,"], ["--amps", "x"], ["--amps", "-1"], ["--max-blocks", "two"], ["--ceiling", "0"]):
        assert _run_cli(circuit, *bad).returncode == 2, bad
    proc = _run_cli(circuit, "--amps", "4")
    assert proc.returncode == 1 and "out of range" in proc.stderr
