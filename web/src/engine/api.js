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
 *    maxQubits: number,          // largest numQubits run() accepts
 *    maxReadbackQubits: number,  // largest n for which run() returns `probabilities` (all 2^n values)
 *    maxTopQubits: number,       // largest n for which run() returns `top`, unless readback is false
 *    maxSamplingQubits: number,  // largest n for which run() accepts shots > 0
 *    gpuTimestamps: boolean,     // true when timings.gpuMs can be non-null
 *  }} EngineInfo
 *  Invariants: maxReadbackQubits <= maxTopQubits <= maxQubits, and maxSamplingQubits <= maxQubits. */
/** @typedef {{
 *    numQubits: number,
 *    probabilities: Float32Array | null,      // length 2^n; null when n > info.maxReadbackQubits or readback is false
 *    top: BasisState[],                       // up to 32 most likely states, sorted by probability; [] when there is no readback
 *    counts: Record<string, number> | null,   // bitstring -> count, when shots > 0
 *    timings: { totalMs: number, gpuMs: number | null },
 *  }} RunResult */
/** @typedef {{ shots?: number, seed?: number, readback?: boolean, signal?: AbortSignal }} RunOptions
 *  shots: integer 0..10,000,000, default 0. seed: integer 0..4294967295, default random.
 *  readback: default true. signal: checked between submissions; when it is aborted, run() rejects
 *  with a DOMException named 'AbortError'. A value that is not an integer (NaN, Infinity,
 *  a fraction, a string) or is out of range rejects with a RangeError. */
/** @typedef {{ reps?: number, warmup?: number, signal?: AbortSignal }} BenchmarkOptions
 *  reps: timed repetitions, 1..50, default 5. warmup: untimed runs before them, 0..5, default 1.
 *  Out-of-range or non-integer values reject with a RangeError.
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

export { BENCH_FAMILIES, benchmarkQasm, referenceTimes, CUDA_REFERENCE } from './bench.js';
/** @typedef {import('./bench.js').BenchFamily} BenchFamily */

/** Returns the WebGPU engine if available, otherwise the CPU reference engine.
 *  @param {{ prefer?: 'webgpu' | 'cpu' }} [opts] @returns {Promise<Engine>} */
export async function createEngine(opts) {
  if (opts?.prefer !== 'cpu') {
    try {
      const engine = await createWebGpuEngine();
      if (engine) return engine;
    } catch (err) {
      console.warn('WebGPU engine unavailable, using the CPU engine:', err);
    }
  }
  return createCpuEngine();
}
