# gpu-qsim in the browser (WebGPU)

**Goal:** a public page that runs quantum circuits live on the visitor's GPU through WebGPU, with the CUDA results from `BENCH.md` shown alongside for comparison. The engine is a port of the CUDA kernels to WGSL. The page is a QASM editor with runnable results.

## Decisions

- **Location:** everything lives in `web/` in this repo, and GitHub Pages serves `web/` as it is. There is no bundler and no runtime dependencies, which follows the pattern of the author's other WebUSB project.
- **Language:** plain ES modules, typed with `// @ts-check` and JSDoc. Pure-logic tests run with `node --test`. Tests that need a GPU run in headless Chrome through Playwright, which is a dev dependency only.
- **Precision:** f32 (complex64) only, because WGSL has no f64. The CUDA f32 numbers are the ones to compare against.
- **Size limits:**
  - The device allows `floor(log2(min(maxStorageBufferBindingSize, maxBufferSize) / 8))` qubits (8 bytes per amplitude), and both limits are requested at startup. `maxQubits` is capped below that for safety: **24 by default** (128 MiB of state). `createEngine({ maxQubits: 26 })` (512 MiB) or `{ maxQubits: 28 }` (2 GiB) opts in to more, still within the device limits; other values throw. `info` reports `defaultMaxQubits`, `optInMaxQubits` (the largest opt-in, at most 28) and `stateBytes(n)`.
  - A long circuit is split across command buffers so none gets more than about 2^32 amplitude visits of work (64 GiB of memory traffic, an estimated 0.2 s to 0.7 s), far under a typical 2 s OS GPU watchdog. A circuit under that budget is one submit, so `benchmark()` timings stay comparable with the CUDA numbers. Between buffers the engine waits for the GPU, so the page never queues more than one buffer of work.
  - When the device is lost (driver reset, watchdog, `dispose()`), calls in flight reject with an error named `DeviceLostError`, and `info.lost` becomes true. That engine stays dead; `createEngine()` gives a fresh one in the same page.
  - The dense kernel takes up to 6 targets (k = 6 only through `mat`).
  - Probabilities cover only **n ≤ 20**, where the host reads back all 2^n amplitudes. The engine reports these limits in `info` (`maxReadbackQubits`, `maxTopQubits`, `maxSamplingQubits`), defined once in `web/src/engine/limits.js`, so the UI reads them from there.
  - Top states: on WebGPU, `maxTopQubits` is `maxQubits`. Above `maxReadbackQubits`, `run()` finds the top 32 states with a reduction on the GPU (see below) and `probabilities` stays `null`. The CPU engine's `maxTopQubits` equals its `maxReadbackQubits`.
  - Shot sampling: on WebGPU, `maxSamplingQubits` is `maxQubits`. Above `maxReadbackQubits`, shots are sampled hierarchically on the GPU (see below). The CPU engine's `maxSamplingQubits` equals its `maxReadbackQubits`.
  - `run()` rejects when the GPU reports an out-of-memory, validation or internal error, or when the device is lost, instead of resolving with timings.
  - `amplitudes: true` also returns the whole state as interleaved re, im (`RunResult.amplitudes`), up to `maxReadbackQubits`; above it, or with `readback: false`, it is `null`.
  - `readback: false` skips the readback and the reduction and reports timings only.
- **CPU reference engine:** a small, plain JS state-vector simulator, intended for n ≤ 16. It serves three purposes:
  - the fallback when WebGPU is missing;
  - the stand-in the UI is built against before the GPU engine exists;
  - the test oracle for the GPU engine.

## Engine contract: `web/src/engine/api.js`

The UI uses only this interface.

```js
/** @typedef {{ gate: string, targets: number[], controls: number[], params: number[] }} Op
 *  gate uses the names of the C++ parser (h, cx, rz, u3, mat, ...). targets[0] is the least
 *  significant bit of the gate's matrix index, as in include/qsim/circuit.hpp. For gate 'mat',
 *  params holds the 2^k x 2^k matrix itself, row-major, as interleaved re,im pairs. */
/** @typedef {{ numQubits: number, ops: Op[] }} Circuit */
/** @typedef {{ line: number, col: number, message: string }} ParseError */
/** @typedef {{ circuit: Circuit | null, errors: ParseError[] }} ParseResult */
/** @typedef {{ index: number, bitstring: string, probability: number, re: number, im: number }} BasisState
 *  bitstring is written q(n-1)...q0, so qubit 0 is the rightmost character (the Qiskit convention). */
/** @typedef {{
 *    backend: 'webgpu' | 'cpu',
 *    adapter: string,
 *    maxQubits: number,          // largest numQubits run() accepts: the default cap, or the opt-in cap, within the device limits
 *    defaultMaxQubits: number,   // the cap without an opt-in: 24 (128 MiB of state), less on a small device
 *    optInMaxQubits: number,     // the largest cap createEngine({ maxQubits }) can opt in to: 28 (2 GiB), less on a small device
 *    stateBytes(n: number): number, // bytes of an n-qubit f32 state vector: 8 * 2^n
 *    lost: boolean,              // true once the GPU device is lost or disposed; calls then reject with DeviceLostError
 *    maxReadbackQubits: number,  // largest n for which run() returns `probabilities` (all 2^n values)
 *    maxTopQubits: number,       // largest n for which run() returns `top`, unless readback is false: maxQubits on WebGPU, maxReadbackQubits on the CPU engine
 *    maxSamplingQubits: number,  // largest n for which run() accepts shots > 0: maxQubits on WebGPU, maxReadbackQubits on the CPU engine
 *    gpuTimestamps: boolean,     // true when timings.gpuMs can be non-null
 *  }} EngineInfo
 *  Invariants: maxReadbackQubits <= maxTopQubits <= maxQubits, and maxSamplingQubits <= maxQubits. */
/** @typedef {{
 *    numQubits: number,
 *    probabilities: Float32Array | null,      // length 2^n; null when n > info.maxReadbackQubits or readback is false
 *    amplitudes: Float32Array | null,         // length 2^(n+1), interleaved re, im in index order; non-null only when amplitudes is true, readback isn't false and n <= info.maxReadbackQubits (asking above the limit is not an error)
 *    top: BasisState[],                       // up to 32 most likely states, sorted by probability, then index; [] when readback is false
 *    counts: Record<string, number> | null,   // bitstring -> count, when shots > 0 (also when readback is false); keys inserted in ascending state order (JS still lists index-like keys such as '11' first)
 *    timings: { totalMs: number, gpuMs: number | null },  // totalMs includes fusion.ms, the top-state reduction and sampling; gpuMs is the gate pass only
 *    fusion: FusionInfo | null,               // null when fuse is 0
 *  }} RunResult
 *  Above info.maxReadbackQubits (WebGPU only), `top` is found by a reduction on the GPU, which reads
 *  back at most 32 KiB of candidates and the winners' amplitudes, never the state; `probabilities` is null.
 *  States below probability 1e-12 are never in `top`.
 *  Shots above info.maxReadbackQubits (WebGPU only) are sampled on the GPU: it reads back one f32 sum
 *  per block of 1024 amplitudes (1 MiB at 28 qubits) and one u32 state index per shot. The uniforms
 *  come from the same seeded stream as on the CPU path, so a seed still gives the same counts twice.
 *  At or below the limit, both engines sample on the host and give identical counts for a seed. */
/** @typedef {{ shots?: number, seed?: number, readback?: boolean, amplitudes?: boolean, fuse?: number, signal?: AbortSignal }} RunOptions
 *  shots: integer 0..10,000,000, default 0. seed: integer 0..4294967295, default random.
 *  readback: default true. amplitudes: default false; a value that is not a boolean rejects with a
 *  RangeError. See RunResult.amplitudes. fuse: as in BenchmarkOptions. signal: checked between submissions; when
 *  it is aborted, run() rejects with a DOMException named 'AbortError'. A value that is not an
 *  integer (NaN, Infinity, a fraction, a string) or is out of range rejects with a RangeError. */
/** @typedef {{ phase: 'warmup' | 'timed', rep: number, reps: number, elapsedMs: number }} BenchmarkProgress
 *  rep: 1-based within its phase. reps: the count for that phase (warmup or timed).
 *  elapsedMs: host time since benchmark() started, including earlier callbacks. */
/** @typedef {{ reps?: number, warmup?: number, signal?: AbortSignal, fuse?: number,
 *    onProgress?: (p: BenchmarkProgress) => void | Promise<void> }} BenchmarkOptions
 *  reps: timed repetitions, 1..50, default 5. warmup: untimed runs before them, 0..5, default 1
 *  (see BENCHMARK_LIMITS). Out-of-range or non-integer values reject with a RangeError.
 *  onProgress: called after each warm-up run (phase 'warmup', rep 1..warmup) and then each timed
 *  repetition (phase 'timed', rep 1..reps), outside the timed region. When it returns a promise, the
 *  engine awaits it before the next repetition, so the UI can let a frame paint. A callback that
 *  throws or rejects makes benchmark() reject with that error. A value that is not a function is a
 *  TypeError. The signal is still checked before each repetition, after the callback.
 *  signal: checked before each run; when it is aborted, benchmark() rejects with a DOMException
 *  named 'AbortError'. */
/** @typedef {{
 *    numQubits: number,
 *    opsRun: number,          // ops dispatched per repetition
 *    reps: number,
 *    wallMs: number[],        // per repetition: host clock from encode/submit to GPU done
 *    gpuMs: number[] | null,  // per repetition, from timestamp queries (NaN where one is unusable); null when info.gpuTimestamps is false
 *    medianMs: number,        // median of wallMs (the number to compare with CUDA)
 *    minMs: number,           // min of wallMs
 *    fusion: FusionInfo | null,  // null when fuse is 0; opsRun equals fusion.opsOut otherwise
 *  }} BenchmarkResult */
/** @typedef {{
 *    info: EngineInfo,
 *    parse(qasm: string): ParseResult,
 *    run(circuit: Circuit, opts?: RunOptions): Promise<RunResult>,
 *    benchmark(circuit: Circuit, opts?: BenchmarkOptions): Promise<BenchmarkResult>,
 *    dispose(): void,
 *  }} Engine
 *  numQubits must be an integer from 0 to info.maxQubits, else run() and benchmark() reject with a
 *  RangeError. An engine runs one call at a time: a run() or benchmark() started while another is
 *  in flight rejects with an Error and queues no work, so the UI should disable its buttons. */

/** Returns the WebGPU engine if available, otherwise the CPU reference engine.
 *  `maxQubits` opts in to a larger state: 24 (default), 26 or 28, within the device limits.
 *  @param {{ prefer?: 'webgpu' | 'cpu', maxQubits?: number }} [opts] @returns {Promise<Engine>} */
export async function createEngine(opts) {}
```

`api.js` also re-exports the M4 benchmark circuits and CUDA reference numbers from `bench.js`:

- `BENCH_FAMILIES`: `{ id, label, description }` for `qft`, `layered`, `qaoa` and `ghz`, in M4 order.
- `benchmarkQasm(family, n)`: OpenQASM 2.0 for exactly the circuit `bench/circuits.py` builds (layered and qaoa use seed 7, ported from Python's `random.Random`). `n` is an integer from 2 to 30; anything else throws.
- `referenceTimes(family, n)`: median ms per M4 backend id (`qsim`, `qsim-fused`, `custatevec`, `aer-gpu-cusv`, `aer-gpu`, `aer-cpu`), or `null` when M4 has no row for that family and size.
- `pairReference(family, result)`: `result` is a `BenchmarkResult` (it reads `numQubits`, `medianMs` and `fusion`). Unfused (`fusion === null`) pairs with the `qsim` row; fused with `fusion.maxQubits === CUDA_REFERENCE.meta.fuse` (strategy `best`, the only one the engine runs) pairs with `qsim-fused`. Returns `{ backend, label, cudaMs, webMs, ratio, fuse, meta }`, with `ratio = webMs / cudaMs` (above 1 means WebGPU took longer) and `meta` = `CUDA_REFERENCE.meta`. Otherwise returns `{ backend: null, reason }`, a sentence for the UI (no M4 row for the family and size, or "No CUDA reference at K=3; M4 used K=5."). It reads only `referenceTimes` and `CUDA_REFERENCE`.
- `BENCHMARK_LIMITS`: `{ reps: { min: 1, max: 50, default: 5 }, warmup: { min: 0, max: 5, default: 1 } }`, the ranges `benchmark()` enforces, so the UI need not hard-code them.
- Engine-free exports, pure host code that makes no WebGPU call (a page can use them without `createEngine()`): `parseQasm(text)` (the parser and limits of `engine.parse`, capped at the largest opt-in, 28 qubits); `stateBytes(n)` (as `info.stateBytes`); `previewFusion(circuit, fuse)` returning `{ circuit, fusion }` as `run()` would (same `fuse` checks, `fusion` null when 0); `OPT_IN_QUBITS` (frozen `[26, 28]`); `MAX_FUSE_QUBITS` (6).
- `CUDA_REFERENCE`: `{ meta: { gpu, date, precision, fuse, fuseMode, rounds, method }, backends }`, where `backends` maps each id to its label. All of `meta` except `method` comes from `M4_META`; `gpu` is written there by `bench/export_web.py`, so no hardware string is typed in `bench.js`.

`engine/m4-reference.js` and `test/fixtures/bench-circuits.json` are generated: run `python bench/export_web.py` from the repository root after `docs/m4_results.json` or `bench/circuits.py` changes. `test/bench.test.js` checks the JS generators against the fixture and the reference numbers against `docs/m4_results.json`.
### Fusion

`run(circuit, { fuse })` and `benchmark(circuit, { fuse })` take `fuse`: 0 = off (the default), 1 to 6 = the most qubits per fused block, strategy `best` (as `qsim_cli --fuse K`). Other values throw. The result's `fusion` is `{ maxQubits, opsIn, opsOut, ms }`, or `null` when `fuse` is 0. `ms` is the host time spent fusing and is included in `run()`'s `timings.totalMs`. `benchmark()` fuses once per call, outside the timed repetitions, and `opsRun` equals `opsOut`. Fused ops are `mat` ops with ascending targets and no controls; a block of one op is left unchanged. The pass is in `engine/fusion.js` (`fuseCircuit`, `passCost`), a port of `src/fusion/fuse.cpp`.

### Top states above the readback limit

For `maxReadbackQubits < n <= maxQubits`, `run()` adds a compute pass after the gate pass (outside the timestamps, so `gpuMs` stays the gate pass; `totalMs` includes it). The kernels are `REDUCE_SHADER` in `engine/webgpu.js`:

1. `top_amps`: each workgroup of 32 invocations takes 4096 amplitudes. Every invocation keeps its own sorted top 32 of the states with probability ≥ 1e-12, then the workgroup merges the lists pairwise in workgroup memory and writes its top 32 as candidates `(index, probability bits)`.
2. `top_cands`: the same on the previous pass's candidates, repeated until at most 4096 candidates remain (`topReductionPlan(n)`: at 28 qubits, 2^28 → 2^21 → 16,384 → 128).
3. The host reads back those candidates (at most 32 KiB), merges them, and copies the winners' amplitudes (at most 256 B) in a second submit. It computes each probability from the amplitudes, as the readback path does, and sorts by probability, then index.

The order is a strict total order (probability descending, then index ascending), so the top 32 of the union of per-workgroup top-32 lists is the exact top 32. Probabilities are non-negative, so their f32 bits compare as `u32`. The first pass allocates `2^n / 4096 × 256 B` of candidates on the GPU (16 MiB at 28 qubits).

### Shot sampling above the readback limit

For `shots > 0` and `maxReadbackQubits < n <= maxQubits` (with or without `readback: false`), `run()` samples in two steps. The kernels are `SAMPLE_SHADER` in `engine/webgpu.js`:

1. `block_sums`, in a compute pass after the gate pass: one workgroup of 256 invocations per block of 1024 amplitudes builds the block's f32 inclusive prefix in workgroup memory and stores the block total. The host reads back the totals (4 B per block, 1 MiB at 28 qubits).
2. `drawBlockShots` in `engine/random.js`: the host builds an f64 prefix over the blocks and draws `u = rng() * total` from the same mulberry32 stream as `sampleCounts`, so the same seed gives the same uniforms. Each shot goes to the first block whose cumulative sum exceeds `u`, with the residual `u` minus the blocks before it, rounded *down* to f32. Shots are grouped by block.
3. `sample_blocks`, in a second submit: one workgroup per block that got shots rebuilds that block's prefix and binary-searches each residual for the first state whose prefix exceeds it. A residual that rounding leaves at or above the block total picks the block's last state with nonzero probability. The host reads back one `u32` index per shot (4 MB at 1,000,000 shots) and counts them.

Rounding the residual down keeps every comparison with an f32 prefix the same as with the exact residual. So when the sums are exact (Bell, GHZ, any dyadic distribution), each shot lands on the state the host path would pick; otherwise the two differ only where f32 sums differ from the host's f64 prefix. Tests use `sampleBlockQubits` to make the blocks small, so small states have many.

### Timing method

`run()`'s `timings.totalMs` comes from one cold run. It includes buffer allocation, the matrix upload, the dispatch, the readback and building the top states, so it should not be compared with the CUDA numbers. Use `benchmark()` for that comparison.

`benchmark()` allocates the state, matrix and params buffers once and uploads the matrices once. Before each repetition it resets the state to |0…0⟩ and waits for that to finish, outside the timed region. It then times, on the host clock (`performance.now()`), encoding the gate pass, submitting it and waiting for `onSubmittedWorkDone`. There is no readback, top or sampling. `warmup` untimed runs come first, and `medianMs` is the median of the `reps` timed repetitions (default 5, after 1 warmup). `gpuMs` holds the timestamp-query durations of the same passes where the browser supports them.

- **Same as CUDA** (`bench/m4_bench.py`, `tools/qsim_cli.cpp`): warm runs on a state that is allocated once, a host clock around run + sync, only the gate pass, no readback.
- **Different:** CUDA takes the min of 2 runs per round and the median of 3 rounds, while `medianMs` is the median of `reps` single runs and `minMs` is their min. The WebGPU timing also includes command encoding and submission, and browsers may coarsen `performance.now()` and add scheduling latency to `onSubmittedWorkDone`, so small circuits are noisier than the CUDA numbers.

## Milestones

### W1: engine and first page (done)

1. **[claude]** The `web/` scaffold, the contract above, the CPU reference engine and `node --test`. CI runs the web tests, and a Pages deploy workflow is added.
2. **[claude]** Port the OpenQASM 2.0 parser to JS, using the same subset and error messages as `src/io/qasm.cpp`. Port the tests from `tests/test_qasm.cpp`.
3. **[claude]** The WebGPU engine:
   - device and limits, which give `maxQubits`;
   - WGSL kernels for one-target gates with control masks, and for dense k ≤ 5 gates;
   - probability readback;
   - Playwright tests that compare it with the CPU reference to within 1e-5.
4. **[claude]** Seeded shot sampling and `counts`.
5. **[antigravity]** Page v1:
   - QASM editor with example circuits, and a Run control;
   - results as a histogram of the top states, an amplitude table, the backend, adapter, and timings;
   - a clear message when WebGPU isn't available.

   It is built against the CPU reference engine and checked in a browser.
6. **[antigravity]** Switch the page to `createEngine()`, which tries WebGPU and falls back to the CPU engine. Add generated benchmark circuits (GHZ, QFT) with a qubit-count slider.

### W2: speed and comparison (ticketed later)

- Port the fusion pass (`src/fusion/fuse.cpp`) (done, see Fusion).
- Reductions on the GPU for n > 20: top-k (done, see Top states above the readback limit) and sampling (done, see Shot sampling above the readback limit).
- An in-browser benchmark against the CUDA numbers in `docs/m4_results.json`, plus a comparison page.
