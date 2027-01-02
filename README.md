# gpu-qsim

[![CI](https://github.com/Akkshar/gpu-qsim/actions/workflows/ci.yml/badge.svg)](https://github.com/Akkshar/gpu-qsim/actions/workflows/ci.yml)

A state-vector quantum circuit simulator in C++20 and CUDA, built from scratch, optimised with
Nsight Compute, and benchmarked against Qiskit Aer and NVIDIA cuStateVec.

**[Try it in your browser](https://akkshar.github.io/gpu-qsim/)**: a separate WebGPU version with nothing
to install. Write or pick a circuit, run it on your own GPU (up to 24 qubits by default), and compare the
timings with the CUDA results below. Without WebGPU it falls back to a slower CPU engine.

On an RTX 3070 Ti Laptop GPU (8 GB, 358 GB/s measured), single precision, 28 qubits:

| circuit | **gpu-qsim** | NVIDIA cuStateVec (per gate) | Qiskit Aer GPU (cuStateVec backend + Aer fusion) |
|---|---|---|---|
| QFT (420 gates) | **1.42 s** | 2.85 s (2.0× slower) | 1.60 s (1.13× slower) |
| Layered random, 20 layers (830 gates) | **1.30 s** | 8.63 s (6.6× slower) | 1.85 s (1.42× slower) |
| QAOA ring, p=2 (252 gates) | 0.50 s | 2.45 s (4.9× slower) | **0.46 s** (1.10× faster) |
| GHZ (28 gates) | **0.09 s** | 0.19 s (2.0× slower) | 0.28 s (3.0× slower) |

At 26 qubits it is 6–36× faster than Aer's own GPU kernels and 17–58× faster than Aer on 20 CPU
threads.

How to read these numbers:

- cuStateVec is called once per gate. It also has its own gate fusion (the SVUpdater API), which wasn't
  measured, so that column isn't the fastest cuStateVec can go.
- The timed parts differ a little. gpu-qsim's time leaves out setting the initial state and the fusion step
  on the CPU (milliseconds). Aer's is the time it reports for one run, which includes setting the state
  and drawing one sample.
- Values are medians of 3 rounds on one laptop. The QAOA difference is within the noise.

The benchmark scripts are in `bench/` and the raw times in [docs/m4_results.json](docs/m4_results.json).
Method, caveats and the full optimisation log (including what didn't work) are in [BENCH.md](BENCH.md).

![time vs qubits](docs/img/m4_scaling.png)

## What's in it

- **CUDA backend**: one kernel launch per op, or per run of ops that one pass over the state can do (phase
  gates that share a qubit, diagonal gates, gates on the same ten qubits, a full qubit reversal), every
  kernel measured against the memory-bandwidth floor. 1-qubit gates and dense 2–4-qubit
  blocks run at 95–100% of the measured 358 GB/s at most target positions. 5-qubit blocks reach 82–98% on
  higher qubits but only about half on the lowest ones, and average about 62% in the layered circuit.
  Without fusion it is within 2% of cuStateVec at 24–28 qubits.
- **Gate fusion**: merges gates into dense blocks of up to K qubits, with a commutation-aware strategy
  (gates on disjoint qubits commute, so blocks can stay open past unrelated gates) and an in-order one;
  the default keeps whichever needs fewer passes. 2.0–6.6× faster than per-gate application at 28 qubits.
- **CPU reference simulator**: simple, single-threaded, the ground truth the GPU is tested against.
- **Inputs**: OpenQASM 2.0 (qelib1 gates, parameter expressions, register broadcasting) and a small
  line-based `.qc` format. **Outputs**: final state, probabilities, sampled counts, expectation
  values of Pauli strings, single-qubit measurement.
- **Python bindings** (nanobind) with NumPy output.
- **Tests**: 175 Catch2 cases plus a Qiskit cross-checker that runs thousands of random circuits
  (CPU and GPU, f32 and f64, fused and unfused, `.qc` and Qiskit's own QASM export) and compares every
  amplitude: worst error 3e-15 in double precision, 3e-7 in single.

## Quick start (Windows, CUDA 13.1, VS 2022 Build Tools)

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r tests\requirements.txt nanobind pytest
.\build.ps1 -Test                       # build everything, run Catch2 + pytest
```

On Linux, or without a GPU (CUDA is optional; CPU-only builds skip the GPU backend and its tests):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/qsim_tests "~[cuda]"
```

For AMD GPUs, the same kernels build through HIP (`-DQSIM_ENABLE_HIP=ON`, default target MI300X):
see [docs/dev-notes/HIP.md](docs/dev-notes/HIP.md) for the steps and what has been tested.

### Command line

```powershell
.\build\Release\qsim_cli.exe examples\bell.qasm --shots 1000 --seed 7
.\build\Release\qsim_cli.exe examples\qft4.qasm --gpu --f32 --fuse 5 --reps 3
.\build\Release\qsim_cli.exe circuit.qasm --gpu --profile-ops      # time per op shape
.\build\Release\qsim_cli.exe examples\bell.qasm --expect "X0 X1" --expect "Z0 Z1"   # expectation values
```

```
counts (1000 shots, seed 7, 2 distinct outcomes; bitstring = qubit 1 ... qubit 0)
  00     514  (0.5140)
  11     486  (0.4860)
```

### Python

```python
import sys; sys.path.insert(0, "python")
import qsim

c = qsim.Circuit(3).h(0).cx(0, 1).cx(1, 2)
qsim.statevector(c)                     # NumPy complex64 array, Qiskit qubit order
qsim.sample_counts(c, shots=1000)       # {'000': 482, '111': 518}
qsim.expectation(c, "Z0 Z1")            # 1.0; a list of strings gives a list, all from one run

c = qsim.Circuit.from_qasm(open("examples/qft4.qasm").read())
qsim.statevector(c, device="cpu", precision="f64", fuse_qubits=0)
```

## How it works

**State vector.** n qubits = 2^n complex amplitudes; qubit 0 is the least significant bit of the
index (Qiskit's convention). A 1-qubit gate on qubit t mixes every pair of amplitudes whose indices
differ only in bit t.

**Indexing without branches.** Instead of looping over all 2^n indices and skipping half, thread k
computes its pair directly: insert a 0 bit at position t into k (`insert_zero_bit`), then OR in
`1 << t` for the partner. Ops with several targets and controls insert a 0 at every target and
control position (lowest first) and OR in the control mask, so no thread ever does wasted work.
The same function drives the CPU reference and every CUDA kernel.

**Kernels** (`src/cuda/statevector.cu`):

| kernel | used for | how |
|---|---|---|
| `apply_1t` | 1 target | one thread per amplitude pair, 2×2 matrix in kernel arguments |
| `apply_phase` | `z`, `s`, `t`, `p`, `cz`, `cp`, ... | only amplitudes whose target bit is 1 change, so the rest are never loaded |
| `apply_phase_chain` | runs of `cp`, `cz`, `p`, ... that share a qubit | one pass over half the state for the whole run; each amplitude's factor comes from up to five 128-entry tables, one per 7 index bits |
| `apply_diagonal` | runs of diagonal gates on any qubits, also written `cx`, `rz`, `cx` | one pass; each factor comes from up to six overlapping 128-entry tables and a list of up to 16 pairs that share no table |
| `apply_tile` | runs of 1-target gates on the same ten qubits, any controls | each block loads 2¹⁰ amplitudes into shared memory, applies up to 64 gates there and writes them back: one pass for all |
| `apply_swap` | `swap`, `cswap` | only members 01 and 10 of each group trade places, no arithmetic |
| `apply_reversal` | swaps that together reverse all the qubits, as at the end of a QFT | one pass for all of them: each block trades two 16×16 tiles through shared memory, so loads and stores stay coalesced |
| `apply_kt_fixed<T,K>` | 2–4 targets | K is a template parameter, so loops unroll and the group stays in registers; matrix in the argument block (`__grid_constant__`, constant-cache broadcast) |
| `apply_kt_smem<T,5>` | 5 targets | matrix too big for the constant cache: copied to shared memory, inner loop unrolled only (full unrolling spilled 7.5 KB/thread) |
| `apply_kt_shfl<T,K>` | targets packed in the lowest qubits | one lane per amplitude, group members exchange values with warp shuffles, so loads stay coalesced |
| `apply_kt` | 6 targets | generic fallback: one op takes as long as 32 passes (f32, 25 qubits, RTX 3070 Ti Laptop on AC, see [BENCH.md](BENCH.md)), so fusion almost never makes blocks this large |
| `block_sums_kernel` | sampling | sums of \|amplitude\|² over 4,096 neighbours each, so drawing a few shots reads the state once and then only the blocks that were hit |
| `pauli_kernel`, `z_strings_kernel` | expectation values | one read-only pass per Pauli string, or per up to eight strings of only Z |

**Fusion** (`src/fusion/fuse.cpp`). Each op costs one pass over the 2–4 GB state whatever its size,
so dense 5-qubit blocks are almost free compared with doing their gates one by one. Controlled gates,
phase gates and swaps cost only part of a pass, so a block whose gates add up to less than one pass is
left unfused. Fusion is exact: it multiplies the gates' matrices on the host in double precision.

**Runs** (`src/fusion/plan.cpp`). Most passes don't need a matrix product at all: one kernel launch can do a
whole ladder of phase gates, a layer of ZZ couplings, or any gates on the same ten qubits. `plan_runs` cuts a
circuit into such runs, dense blocks and single gates at the lowest total of their measured costs, and the GPU
backend runs the same plan. It took a 25-qubit QFT from 48 to 23 ms and QAOA from 46 to 22 ms. Each kind of run
can be switched off (`--chains`, `--reversal`, `--diagonal`, `--tiles`).

## What didn't work (details in [BENCH.md](BENCH.md))

- **Shared-memory tiles for low-qubit blocks** were slower everywhere: the bad access stride just moved
  from L1 into shared-memory bank conflicts. Replaced by the warp-shuffle kernel.
- **Unrolling everything** for 5-qubit blocks made the compiler hoist 1,024 shared-memory loads and
  spill 7.5 KB per thread (5% of bandwidth). Unrolling only the inner loop: 82–97% in the kernel sweep.
- **Commutation-aware fusion alone** was worse than in-order on QFT/QAOA ladders, hence "best of both".
- **Benchmarking on a laptop**: thermal drift is ~10% between back-to-back runs, as large as many
  effects measured, so A/B comparisons alternate the two settings run by run. One run that overlapped
  a game on the same GPU was 2–36× off and was discarded.
- **A silent build bug**: for most of the project every kernel was compiled for sm_75 and JIT-compiled
  by the driver, because CMake's CUDA architecture default was set before mine. Found from `ptxas -v`
  output; re-measured (no change, within 1%).

## Layout

```
include/qsim/   circuit IR, gates, bits, CPU/CUDA state vectors, fusion
src/            cpu/, cuda/, fusion/, io/ (.qc parser, OpenQASM 2.0 parser)
tools/          qsim_cli (run, sample, profile), bwprobe (memory-bandwidth ceiling), ncu-admin.ps1
python/         nanobind bindings (src/) and the qsim package
tests/          Catch2 suites, qiskit_check.py (random circuits vs Qiskit), test_python.py
bench/          circuit generators, sweeps, fusion A/B, M4 benchmark vs Aer/cuStateVec, plots
web/            the WebGPU version: plain ES modules, no build step (see web/README.md)
docs/           charts and full benchmark tables
BENCH.md        measurement log; docs/dev-notes/ the original plan and working notes
```

## Limitations

- Single GPU, state must fit in device memory: 29 qubits in f32 / 28 in f64 on 8 GB.
- GeForce FP64 throughput is 1/64 of FP32, so double precision is for validation, not speed.
- No noise models, no mid-circuit measurement or classical control, no custom QASM `gate` definitions.
- Built and benchmarked on one machine (Windows, CUDA 13.1, sm_86); the CPU parts and tests also
  build on Linux (CI).
- The AMD (HIP) build has only run in AMD's emulator and through HIP on an NVIDIA GPU, never on a real AMD
  GPU, and its speed there is unknown.
