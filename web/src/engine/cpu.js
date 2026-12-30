// @ts-check
// CPU reference engine: a plain Float64 state-vector simulator for small circuits (n <= 16).
// Fallback when WebGPU is missing, stand-in for the UI, and the test oracle for the GPU engine.

import { gateMatrix } from './gates.js';
import { parse as parseQasm } from './qasm.js';
import { hostLimits, sizeInfo } from './limits.js';
import { checkShots, sampleCounts } from './random.js';
import { benchmarkOptions, benchmarkResult, checkAborted, reportProgress } from './benchmark.js';
import { checkQubits, createBusyGuard, runOptions } from './args.js';
import { applyFusion } from './fusion.js';

/** @typedef {import('./api.js').Engine} Engine */
/** @typedef {import('./api.js').Circuit} Circuit */
/** @typedef {import('./api.js').Op} Op */
/** @typedef {import('./api.js').RunResult} RunResult */

const MAX_QUBITS = 16;
const TOP_K = 32;
const MIN_PROBABILITY = 1e-12;

/** Apply a dense matrix on `targets`, only where every control bit is 1.
 *  @param {Float64Array} state interleaved re,im @param {Float64Array} m @param {Op} op */
function applyOp(state, m, op) {
  const { targets, controls } = op;
  const k = targets.length;
  const dim = 1 << k;
  const n = state.length / 2;
  let targetMask = 0;
  for (const t of targets) targetMask |= 1 << t;
  let controlMask = 0;
  for (const c of controls) controlMask |= 1 << c;
  // offsets[j]: state-index offset for matrix index j (targets[0] is bit 0 of j).
  const offsets = new Int32Array(dim);
  for (let j = 0; j < dim; j++)
    for (let b = 0; b < k; b++) if (j & (1 << b)) offsets[j] |= 1 << targets[b];
  const re = new Float64Array(dim), im = new Float64Array(dim);
  for (let base = 0; base < n; base++) {
    if (base & targetMask) continue;
    if ((base & controlMask) !== controlMask) continue;
    for (let j = 0; j < dim; j++) {
      re[j] = state[2 * (base | offsets[j])];
      im[j] = state[2 * (base | offsets[j]) + 1];
    }
    for (let r = 0; r < dim; r++) {
      let sr = 0, si = 0;
      for (let c = 0; c < dim; c++) {
        const mr = m[2 * (r * dim + c)], mi = m[2 * (r * dim + c) + 1];
        sr += mr * re[c] - mi * im[c];
        si += mr * im[c] + mi * re[c];
      }
      state[2 * (base | offsets[r])] = sr;
      state[2 * (base | offsets[r]) + 1] = si;
    }
  }
}

/** The final state, interleaved re,im (length 2^(n+1)). Also the GPU tests' oracle.
 *  @param {Circuit} circuit @returns {Float64Array} */
export function simulate(circuit) {
  const state = new Float64Array(2 * 2 ** circuit.numQubits);
  state[0] = 1;
  for (const op of circuit.ops) {
    for (const q of [...op.targets, ...op.controls])
      if (!Number.isInteger(q) || q < 0 || q >= circuit.numQubits)
        throw new Error(`${op.gate}: qubit ${q} is out of range for ${circuit.numQubits} qubits`);
    applyOp(state, gateMatrix(op.gate, op.params), op);
  }
  return state;
}

/** @returns {Engine} */
export function createCpuEngine() {
  /** @type {Engine['info']} */
  const info = {
    backend: 'cpu', adapter: 'CPU reference (JS)', ...hostLimits(MAX_QUBITS), ...sizeInfo(MAX_QUBITS),
    lost: false, gpuTimestamps: false,
  };
  const exclusive = createBusyGuard();
  return {
    info,

    parse: (text) => parseQasm(text, info.maxQubits),

    /** @param {Circuit} circuit @param {import('./api.js').RunOptions} [opts]
     *  @returns {Promise<RunResult>} */
    run: (circuit, opts) => exclusive(async () => {
      const t0 = performance.now();
      const { shots, seed, readback, amplitudes: wantAmps, fuse, signal } = runOptions(opts);
      const n = checkQubits(circuit.numQubits, MAX_QUBITS, 'The CPU engine');
      checkShots(shots, n, info.maxSamplingQubits);
      // Yield first so an abort (or the UI) gets a turn before the synchronous simulation.
      await new Promise((resolve) => setTimeout(resolve, 0));
      checkAborted(signal, 'run()');
      const size = 1 << n;
      const { circuit: toRun, fusion } = applyFusion(circuit, fuse);
      const state = simulate(toRun);
      checkAborted(signal, 'run()');

      if (!readback && shots === 0)
        return {
          numQubits: n, probabilities: null, amplitudes: null, top: [], counts: null,
          timings: { totalMs: performance.now() - t0, gpuMs: null }, fusion,
        };

      const probabilities = new Float32Array(size);
      /** @type {number[]} */
      const indices = [];
      const prob = new Float64Array(size);
      for (let i = 0; i < size; i++) {
        prob[i] = state[2 * i] ** 2 + state[2 * i + 1] ** 2;
        probabilities[i] = prob[i];
        if (prob[i] >= MIN_PROBABILITY) indices.push(i);
      }
      indices.sort((a, b) => prob[b] - prob[a] || a - b);
      const top = indices.slice(0, TOP_K).map((index) => ({
        index,
        bitstring: index.toString(2).padStart(n, '0'),
        probability: prob[index],
        re: state[2 * index],
        im: state[2 * index + 1],
      }));
      const counts = shots > 0 ? sampleCounts(probabilities, n, shots, seed) : null;
      // The CPU engine's readback limit is its qubit cap, so n is always within it.
      const amplitudes = wantAmps && readback && n <= info.maxReadbackQubits ? Float32Array.from(state.subarray(0, 2 * size)) : null;
      return {
        numQubits: n, probabilities, amplitudes, top, counts,
        timings: { totalMs: performance.now() - t0, gpuMs: null }, fusion,
      };
    }),

    /** wallMs spans simulate(); there are no GPU timings.
     *  @param {Circuit} circuit @param {import('./api.js').BenchmarkOptions} [opts]
     *  @returns {Promise<import('./api.js').BenchmarkResult>} */
    benchmark: (circuit, opts) => exclusive(async () => {
      const { reps, warmup, signal, fuse, onProgress } = benchmarkOptions(opts);
      const n = checkQubits(circuit.numQubits, MAX_QUBITS, 'The CPU engine');
      const startMs = performance.now();
      const { circuit: toRun, fusion } = applyFusion(circuit, fuse);
      /** @type {number[]} */
      const wallMs = [];
      for (let i = 0; i < warmup + reps; i++) {
        // Yield first so an abort (or the UI) gets a turn between runs, outside the timed region.
        await new Promise((resolve) => setTimeout(resolve, 0));
        checkAborted(signal);
        const t0 = performance.now();
        simulate(toRun);
        const ms = performance.now() - t0;
        if (i >= warmup) wallMs.push(ms);
        await reportProgress(onProgress, i, warmup, reps, startMs);
      }
      return benchmarkResult(n, toRun.ops.length, wallMs, null, fusion);
    }),

    dispose() {},
  };
}
