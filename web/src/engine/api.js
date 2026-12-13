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
/** @typedef {{ maxQubits: number, opsIn: number, opsOut: number, ms: number }} FusionInfo
 *  What the `fuse` option did: ops before and after, and the host time spent fusing. */
/** @typedef {{
 *    numQubits: number,
 *    probabilities: Float32Array | null,      // length 2^n; null when n > info.maxReadbackQubits or readback is false
 *    top: BasisState[],                       // up to 32 most likely states, sorted by probability; [] when there is no readback
 *    counts: Record<string, number> | null,   // bitstring -> count, when shots > 0
 *    timings: { totalMs: number, gpuMs: number | null },  // totalMs includes fusion.ms
 *    fusion: FusionInfo | null,               // null when fuse is 0
 *  }} RunResult */
/** @typedef {{ reps?: number, warmup?: number, signal?: AbortSignal, fuse?: number }} BenchmarkOptions
 *  reps: timed repetitions, 1..50, default 5. warmup: untimed runs before them, 0..5, default 1.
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
 *    run(circuit: Circuit, opts?: { shots?: number, seed?: number, readback?: boolean, fuse?: number }): Promise<RunResult>,
 *    benchmark(circuit: Circuit, opts?: BenchmarkOptions): Promise<BenchmarkResult>,
 *    dispose(): void,
 *  }} Engine */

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
