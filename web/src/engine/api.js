// @ts-check
// The engine contract between the UI and the engines. Change it only through a ticket that both
// agents can see (see AGENTS.md and docs/dev-notes/WEB.md).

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
/** @typedef {{ maxQubits: number, opsIn: number, opsOut: number, ms: number }} FusionInfo
 *  What the `fuse` option did: ops before and after, and the host time spent fusing. */
/** @typedef {{
 *    numQubits: number,
 *    probabilities: Float32Array | null,      // length 2^n; null when n > info.maxReadbackQubits or readback is false
 *    amplitudes: Float32Array | null,         // length 2^(n+1), interleaved re, im in index order; non-null only when amplitudes is true, readback isn't false and n <= info.maxReadbackQubits (asking above the limit is not an error)
 *    top: BasisState[],                     // up to 32 most likely states, sorted by probability, then index; [] when readback is false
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
 *  fuse: 0 = off (default); 1..6 = max qubits per fused block, strategy 'best' (as qsim_cli --fuse K).
 *  Other values throw. Fusion runs once per call, outside the timed repetitions.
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

import { createCpuEngine } from './cpu.js';
import { createWebGpuEngine } from './webgpu.js';
import { checkedMaxQubits, OPT_IN_QUBITS, stateBytes } from './limits.js';
import { parse } from './qasm.js';
import { applyFusion, fuseOption, MAX_FUSE_QUBITS } from './fusion.js';

export { DeviceLostError } from './webgpu.js';
export { OPT_IN_QUBITS, stateBytes, MAX_FUSE_QUBITS };

// Engine-free exports: pure host code that never touches WebGPU, so a page (the story page) can use
// them without creating an engine.

/** Parse OpenQASM 2.0 with the same parser and PARSE_LIMITS as `engine.parse`. The qubit cap is the
 *  largest any engine accepts (the last of OPT_IN_QUBITS); an engine's own `parse` caps at its
 *  `info.maxQubits`, and run() still checks that.
 *  @param {string} text @returns {ParseResult} */
export function parseQasm(text) {
  return parse(text, OPT_IN_QUBITS[OPT_IN_QUBITS.length - 1]);
}

/** The fusion pass alone: the circuit run() would simulate with this `fuse`, and its FusionInfo
 *  (null when fuse is 0). Same option check as run(): an integer from 0 to MAX_FUSE_QUBITS, else a
 *  RangeError. Allocates nothing on the GPU.
 *  @param {Circuit} circuit @param {number} [fuse]
 *  @returns {{ circuit: Circuit, fusion: FusionInfo | null }} */
export function previewFusion(circuit, fuse) {
  return applyFusion(circuit, fuseOption(fuse));
}
export { BENCHMARK_LIMITS } from './benchmark.js';

export { BENCH_FAMILIES, benchmarkQasm, referenceTimes, pairReference, CUDA_REFERENCE } from './bench.js';
/** @typedef {import('./bench.js').BenchFamily} BenchFamily */

/** Returns the WebGPU engine if available, otherwise the CPU reference engine.
 *  `maxQubits` is the opt-in to a larger state: 24 (the default), 26 (512 MiB) or 28 (2 GiB), still
 *  within the device limits (see info.optInMaxQubits). The CPU engine ignores it.
 *
 *  When the GPU device is lost (a driver reset, the watchdog, dispose()), calls in flight reject with
 *  an Error whose `name` is 'DeviceLostError', and `info.lost` becomes true. That engine stays
 *  unusable; call createEngine() again for a fresh one in the same page.
 *  @param {{ prefer?: 'webgpu' | 'cpu', maxQubits?: number }} [opts] @returns {Promise<Engine>} */
export async function createEngine(opts) {
  const maxQubits = checkedMaxQubits(opts?.maxQubits);
  if (opts?.prefer !== 'cpu') {
    try {
      const engine = await createWebGpuEngine({ maxQubits });
      if (engine) return engine;
    } catch (err) {
      console.warn('WebGPU engine unavailable, using the CPU engine:', err);
    }
  }
  return createCpuEngine();
}
