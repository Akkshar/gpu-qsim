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
 *    numQubits: number,
 *    probabilities: Float32Array | null,      // length 2^n; null when n > 20 or readback is false
 *    top: BasisState[],                       // up to 32 most likely states, sorted by probability; [] when there is no readback
 *    counts: Record<string, number> | null,   // bitstring -> count, when shots > 0
 *    timings: { totalMs: number, gpuMs: number | null },
 *  }} RunResult */
/** @typedef {{
 *    info: { backend: 'webgpu' | 'cpu', adapter: string, maxQubits: number },
 *    parse(qasm: string): ParseResult,
 *    run(circuit: Circuit, opts?: { shots?: number, seed?: number, readback?: boolean }): Promise<RunResult>,
 *    dispose(): void,
 *  }} Engine */

import { createCpuEngine } from './cpu.js';
import { createWebGpuEngine } from './webgpu.js';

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
