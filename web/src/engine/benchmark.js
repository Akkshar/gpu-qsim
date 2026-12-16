// @ts-check
// Pieces of engine.benchmark() that the CPU and WebGPU engines share.

import { fuseOption } from './fusion.js';

/** @typedef {import('./api.js').BenchmarkOptions} BenchmarkOptions */
/** @typedef {import('./api.js').BenchmarkResult} BenchmarkResult */

import { checkInteger } from './args.js';

const MAX_REPS = 50;
const MAX_WARMUP = 5;

/** Validate the options and fill in the defaults.
 *  @param {BenchmarkOptions | undefined} opts
 *  @returns {{ reps: number, warmup: number, signal: AbortSignal | undefined, fuse: number }} */
export function benchmarkOptions(opts) {
  const reps = opts?.reps === undefined ? 5 : opts.reps;
  const warmup = opts?.warmup === undefined ? 1 : opts.warmup;
  const signal = opts?.signal;
  checkInteger('reps', reps, 1, MAX_REPS);
  checkInteger('warmup', warmup, 0, MAX_WARMUP);
  return { reps, warmup, signal, fuse: fuseOption(opts?.fuse) };
}

/** Throw an 'AbortError' when the signal has been aborted.
 *  @param {AbortSignal | undefined} signal @param {string} [what] */
export function checkAborted(signal, what = 'The benchmark') {
  if (signal?.aborted) throw new DOMException(`${what} was aborted`, 'AbortError');
}

/** @param {number[]} values @returns {number} */
export function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/** @param {number} numQubits @param {number} opsRun @param {number[]} wallMs
 *  @param {number[] | null} gpuMs @param {import('./api.js').FusionInfo | null} fusion
 *  @returns {BenchmarkResult} */
export function benchmarkResult(numQubits, opsRun, wallMs, gpuMs, fusion) {
  return {
    numQubits, opsRun, reps: wallMs.length, wallMs, gpuMs,
    medianMs: median(wallMs), minMs: Math.min(...wallMs), fusion,
  };
}
