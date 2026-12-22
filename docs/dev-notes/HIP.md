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
  header supplies one that calls `__shfl`. Our shuffles stay inside groups of at most 32 lanes, so a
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
   maybe 3) is the first experiment to try.
2. **The shuffle rule was measured on sm_86.** `use_shuffle()` picks between the shuffle and direct kernels
   from 3070 Ti sweeps. HIP builds its shuffle on `ds_bpermute`, an instruction of the shared-memory
   unit, cache lines are 128 bytes, and a wave has 64 lanes, so the crossover will probably move.
3. **Threads in flight.** The grid is capped at 32 blocks of 256 threads per SM. An MI300X has 304 compute
   units, which makes 9,728 blocks. Whether 32 is right for a compute unit is unknown.
4. **Large kernel arguments.** The k = 5 operator is 8.9 KB (f32) or 17 KB (f64), passed by value. The
   emulator accepts it and the compiler doesn't copy it to scratch memory. What it costs per launch on
   hardware is unknown.
5. **k = 6 uses scratch memory** (528 bytes per thread in f32, 1,040 in f64), like local memory on NVIDIA.
6. **Double precision is worth using.** A GeForce runs FP64 at 1/64 of FP32 speed; an MI300X is built for it.
7. **Constants from the laptop.** `qsim_cli` and `bench/gpu_sweep.py` print a percentage of 358 GB/s
   (`kGpuCeilingGBs`, `CEILING_GBS`). Ignore it on AMD until both are changed.
8. **Bigger states.** 192 GB of memory holds 34 qubits in f32 (128 GiB), which is also the code's limit,
   and 33 in f64. No GPU run so far went above 29 qubits.

## First hours on a rented MI300X

Do the steps in order, and stop at the first one that fails. Save every output: the machine disappears
afterwards.

**Before renting.** Read this page and have the branch or `main` commit ready. Pick an image that already
has ROCm, so no paid time goes into installing it.

1. **Check the machine.**
   ```bash
   rocminfo | grep -m1 gfx942
   amd-smi static | tee machine.txt      # driver, memory, partition mode
   ```
   One GPU should show 304 compute units (SPX mode). Fewer means it is partitioned, and so are its
   bandwidth and memory.
2. **Build** as above, with ROCm's actual path. CI takes under a minute on 4 cores.
3. **Correctness first.** Speed doesn't matter if this fails.
   ```bash
   ./build/Release/qsim_tests "[cuda]"
   pip install -r tests/requirements.txt
   python3 tests/qiskit_check.py check --backend gpu --precision f64 --circuits 200
   python3 tests/qiskit_check.py check --backend gpu --precision f64 --circuits 200 --fuse 5
   python3 tests/qiskit_check.py check --backend gpu --precision f32 --circuits 200 --kernel shuffle
   python3 tests/qiskit_check.py check --backend gpu --precision f32 --circuits 200 --kernel direct
   ```
   If something fails here but passes in the emulator, keep the circuit saved in `tests/failures/`.
4. **Measure the memory ceiling.** Everything after this is judged against it. The specification says 5.3 TB/s.
   ```bash
   for n in 28 30 32; do ./build/Release/bwprobe $n; done | tee bwprobe.txt
   ```
   Put the best in-place figure into `kGpuCeilingGBs` and `CEILING_GBS`, and rebuild.
5. **Measure the untuned kernels**, before changing anything.
   ```bash
   python3 bench/gpu_sweep.py --qubits 30 --ops h,cx,mat2,mat3,mat4,mat5 | tee sweep_auto.md
   python3 bench/gpu_sweep.py --qubits 30 --ops mat2,mat3,mat4,mat5 --consecutive --kernel shuffle | tee sweep_shuffle.md
   python3 bench/gpu_sweep.py --qubits 30 --ops mat2,mat3,mat4,mat5 --consecutive --kernel direct | tee sweep_direct.md
   python3 bench/fusion_bench.py --qubits 30 | tee fusion_f32.md
   python3 bench/fusion_bench.py --qubits 30 --precision f64 | tee fusion_f64.md
   ```
6. **Try the largest states:** 33 and 34 qubits in f32, 32 and 33 in f64, with a short circuit.
7. **Copy the results off the machine.** Only then tune, starting at the top of the list above, one change
   at a time with interleaved A/B runs.
8. **Destroy the instance** when done. Many providers keep charging for one that is only switched off.
