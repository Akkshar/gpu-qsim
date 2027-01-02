# HIP.md — the AMD build (MI300X, gfx942)

The GPU backend also builds for AMD GPUs through HIP, from the same `.cu` files.

**It has never run on an AMD GPU.** It gives correct results in AMD's emulator, and on an NVIDIA GPU
through HIP's NVIDIA platform. Its speed on an MI300X is unknown, and nothing is tuned for it yet.

## What has been tested, and on what

| | Where | Result |
|---|---|---|
| Compiles for gfx942, ROCm 10.2 | CI (`.github/workflows/hip.yml`) | yes |
| 18 GPU tests (`qsim_tests "[cuda]"`, 390 assertions) | CI, emulated MI300X (rocjitsu) | all pass |
| 100 random circuits against Qiskit | CI, emulated MI300X | all pass |
| The same 18 tests, HIP build with `nvcc` | RTX 3070 Ti Laptop, HIP's NVIDIA platform | all pass |
| 40 random circuits against Qiskit, f64, fused | RTX 3070 Ti Laptop, HIP's NVIDIA platform | all pass, worst error 5e-16 |
| Anything on a real AMD GPU | – | **not done** |
| Speed on AMD | – | **not measured** |

- The emulator runs the real gfx942 machine code, including the 64-lane waves, but it has no timing model.
  AMD rates its gfx942 support "beta".
- The NVIDIA-platform run checks the HIP API calls on real hardware. The kernels are compiled by `nvcc`
  there, so it says nothing about AMD's compiler. It was a one-off on Windows (CUDA 13.1, HIP 7.17
  headers) and isn't in CI.
- The CUDA build is unaffected: all 53 GPU functions in `statevector.cu` and both in `bwprobe.cu`
  compile to the same sm_86 instructions as before the port (timings in [BENCH.md](../../BENCH.md)).

## Build

Linux with ROCm 10.2 (its HIP runtime and rocThrust) and CMake 3.28 or newer:

```bash
export ROCM_PATH=/opt/rocm/core-10.2        # wherever ROCm is; older releases use /opt/rocm
export LD_LIBRARY_PATH=$ROCM_PATH/lib
cmake -S . -B build/Release -DCMAKE_BUILD_TYPE=Release -DQSIM_ENABLE_HIP=ON \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++
cmake --build build/Release -j
```

- The scripts in `bench/` and `tests/` look for `build/Release/qsim_cli`, hence that directory.
- For another AMD GPU add `-DCMAKE_HIP_ARCHITECTURES=gfx...`. Only gfx942 has been tried.
- One build directory holds one backend: `QSIM_ENABLE_CUDA` and `QSIM_ENABLE_HIP` can't both be on.
- To run without an AMD GPU, use the emulator as `hip.yml` does. It installs three packages (0.4 GB)
  instead of all of ROCm.

## How it works

`include/qsim/gpu_runtime.hpp` maps the `cuda*` names we use to `hip*`. The kernels are unchanged. Three
things needed more than a rename:

- **`__shfl_sync(0xffffffff, ...)`**: HIP's version rejects a 32-bit mask, because a wave has 64 lanes. The
  header supplies one that calls `__shfl`, and the same for `__shfl_down_sync`. Our shuffles stay inside groups of at most 32 lanes, so a
  64-lane wave just holds twice as many groups.
- **`__grid_constant__`** doesn't exist in HIP and is defined as nothing.
- **`cuda::std::plus`** becomes `thrust::plus`.

The names `CudaStateVector`, `QSIM_HAS_CUDA` and the `[cuda]` test tag stay, and mean "the GPU backend".

## What will probably behave differently on an MI300X

These are leads for a later tuning step, not measurements. The register numbers come from
`tools/hip_kernel_info.sh build/Release/qsim_cli`, which needs no GPU.

1. **`apply_kt_fixed` runs out of scalar registers.** On NVIDIA the matrix is read from the constant bank.
   AMD's compiler loads it into scalar registers instead (about 100 per wave) and spills the rest to
   vector registers:

   | kernel | f32 spills | f64 spills |
   |---|---|---|
   | `apply_kt_fixed`, k = 2 | 0 | 0 |
   | `apply_kt_fixed`, k = 3 | 80 | 225 |
   | `apply_kt_fixed`, k = 4 | 687 | 1016 |
   | `apply_kt_shfl`, k = 2–4 | 0 | 0 |
   | `apply_kt_smem`, k = 5 | 84 | 30 |

   `apply_kt_smem` already avoids this by reading the matrix from shared memory. Using it for k = 4 (and
   maybe 3) is the first experiment to try, and `--kernel smem` runs it without a code change.
2. **The shuffle rule was measured on sm_86.** `use_shuffle()` picks between the shuffle and direct kernels
   from 3070 Ti sweeps. HIP builds its shuffle on `ds_bpermute`, an instruction of the shared-memory
   unit, cache lines are 128 bytes, and a wave has 64 lanes, so the crossover will probably move.
3. **Threads in flight.** The grid is capped at 32 blocks of 256 threads per SM. An MI300X has 304 compute
   units, which makes 9,728 blocks. Whether 32 is right for a compute unit is unknown.
4. **Large kernel arguments.** The k = 5 operator is 8.9 KB (f32) or 17 KB (f64), passed by value. The
   emulator accepts it and the compiler doesn't copy it to scratch memory. What it costs per launch on
   hardware is unknown. The tables of `apply_phase_chain` (5 KB in f32, 10 KB in
   f64) and `apply_diagonal` (7 and 13 KB) and the gate list of `apply_tile` (4 and 6 KB) go the same way.
5. **k = 6 uses scratch memory** (528 bytes per thread in f32, 1,040 in f64), like local memory on NVIDIA.
6. **Double precision is worth using.** A GeForce runs FP64 at 1/64 of FP32 speed; an MI300X is built for it.
7. **The ceiling from the laptop.** `qsim_cli` and `bench/gpu_sweep.py` compare with a GeForce's 358 GB/s.
   Pass `--ceiling GBS` with what `bwprobe` measures; `bench/run_mi300x.sh` does.
8. **Bigger states.** 192 GB of memory holds 34 qubits in f32 (128 GiB), which is also the code's limit,
   and 33 in f64. No GPU run so far went above 29 qubits.

## First hours on a rented MI300X

One script does it all, unattended, and stops at the first failure:

```bash
bash bench/run_mi300x.sh             # results in bench/results/mi300x-<time>/
```

### Before renting

- **Rehearse.** `--smoke` uses tiny sizes. In AMD's emulator (packages below), after building as above:
  ```bash
  mkdir -p build/emu
  for p in qsim_cli qsim_tests bwprobe; do
    printf '#!/bin/sh\nexec "%s/bin/mirage" --config "%s/share/rocjitsu/configs/gfx942_cdna3_kmd.json" -- "%s/build/Release/%s" "$@"\n' \
      "$ROCM_PATH" "$ROCM_PATH" "$PWD" "$p" > build/emu/$p
    chmod +x build/emu/$p
  done
  bash bench/run_mi300x.sh --smoke --exe build/emu/qsim_cli
  ```
- **Know the commit** you will run, and have it pushed.
- **Choose an image that already has ROCm**, and check its version: CI builds the code with ROCm 10.2 and
  7.2.4, but tests it only on 10.2.
  The image also needs CMake 3.28 or newer, g++, git and `python3-venv`. If it has no usable ROCm, install
  what `.github/workflows/hip.yml` installs from AMD's apt repository: `amdrocm-runtime-dev10.2` and
  `amdrocm-ccl-dev10.2`, plus `amdrocm-emulation10.2` to rehearse. The script never runs apt.

### What the script does

It runs under `nohup` or `tmux` just as well, so a dropped connection doesn't stop it. The times are
**estimates**, not measurements; slow kernels would make them longer.

| Stage | What it does | Estimate |
|---|---|---|
| `env` | Checks for gfx942, 304 compute units (fewer means partitioned, and so are memory and bandwidth) and free memory; records the machine | 1 min |
| `build` | Finds ROCm (`$ROCM_PATH`, `/opt/rocm`, `/opt/rocm/core-*`, `/opt/rocm-*`) and builds | 3 min |
| `correct` | `qsim_tests "[cuda]"` and four Qiskit cross-checks of 200 circuits, in a venv it creates. Speed doesn't matter if this fails | 15 min |
| `bandwidth` | `bwprobe` at 28, 30 and 32 qubits. The best in-place figure is the ceiling for what follows (the specification says 5.3 TB/s) | 2 min |
| `costs` | `run_costs.py`: what one tile, diagonal run and dense block costs here, next to what the planner assumes. Then whole circuits with those runs on and off | 20 min |
| `untuned` | The kernels as they are: `gpu_sweep.py` (auto, shuffle, direct) and `fusion_bench.py` (K up to 6), f32 and f64, 30 qubits | 2 h |
| `large` | `verify_large.py` at 33 and 34 qubits in f32, 32 and 33 in f64, then 1000 shots at 34 in f32 | 10 min |
| `kernels` | A/B of the direct kernel against smem and against shuffle for 3 to 5 qubits, then 16, 32 and 64 blocks per compute unit | 1 h |

- `--stage env,build,correct` runs only those.
- `--out DIR` with the same directory resumes: finished stages are skipped.
- Every command is logged under `logs/`, and `amd-smi metric` every 5 seconds. If `correct` fails here but
  passes in the emulator, the failing circuits are in `failures/`.

### Getting the results off

After every stage, and after a failure, the script refreshes `results.tar.gz` and prints the commands. Run
them on your own computer:

```bash
scp 'USER@HOST:<results directory>/results.tar.gz*' .
sha256sum -c results.tar.gz.sha256
```

Copy after the stages you can't afford to lose. Only then tune, starting at the top of the list above, one
change at a time with interleaved A/B runs (`bench/gpu_sweep.py --exe-b` compares two builds).

**Destroy the instance** when done. Many providers keep charging for one that is only switched off.

## What to expect

**This is arithmetic, not measurement.** A dense k-qubit pass does 8 * 4^k flops (8 per complex
multiply-add) on each group of 2^k amplitudes, and reads and writes 16 * 2^k bytes in f32, twice that in
f64. So it costs 2^(k-1) flop per byte in f32 and 2^(k-2) in f64. AMD's
[MI300X page](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) gives peaks of
163.4 TFLOP/s in f32, 81.7 TFLOP/s in f64 and 5.3 TB/s of memory bandwidth: 30.8 and 15.4 flop per byte.

| k | f32 flop/byte (peak 30.8) | f64 flop/byte (peak 15.4) | Limit at peak rates |
|---|---|---|---|
| 1 | 1 | 0.5 | memory |
| 2 | 2 | 1 | memory |
| 3 | 4 | 2 | memory |
| 4 | 8 | 4 | memory |
| 5 | 16 | 8 | memory |
| 6 | 32 | 16 | arithmetic, just |

So every block up to k = 5 should be limited by memory, not arithmetic.

The planner (`src/fusion/plan.cpp`) chooses between tiles, diagonal runs and dense blocks by costs measured on an
RTX 3070 Ti. On another GPU the results stay right, but the cuts may not be the cheapest. Its f64 costs are off
under HIP (`slow_doubles` is false), since the MI300X runs f64 at half the f32 speed. So read the `costs` stage
first. `costs_f32.json` and `costs_f64.json` hold the numbers that belong in `TileScan::cost`,
`DiagonalScan::cost` and `dense_cost`; the log prints them beside the current ones. If a circuit is slower with
the runs on, run `untuned` again after changing them.

`dense_cost` counts 6 targets as 32 passes, as on the RTX 3070 Ti, so `--fuse 6` mostly gives the same blocks as
`--fuse 5`. Judge K = 6 by the `dense 6` rows of the `costs` stage, not by `fusion_bench.py`.

## Comparisons worth running

- [Qiskit Aer built for ROCm](https://github.com/Qiskit/qiskit-aer/blob/main/CONTRIBUTING.md). Then
  `python bench/m4_bench.py --backends qsim,qsim-fused,aer-gpu --baseline-python <its python>`.
- [Google qsim's HIP build](https://quantumai.google/qsim/tutorials/amd_gpu).
- 34 qubits on one MI300X is not a first: it was
  [published in March 2026](https://www.amd.com/en/developer/resources/technical-articles/2026/largest-single-gpu-quantum-simulation-on-amd-by-bluequbit.html).
