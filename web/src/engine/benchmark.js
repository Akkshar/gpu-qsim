// @ts-check
// Pieces of engine.benchmark() that the CPU and WebGPU engines share.

import { fuseOption } from './fusion.js';

/** @typedef {import('./api.js').BenchmarkOptions} BenchmarkOptions */
/** @typedef {import('./api.js').BenchmarkResult} BenchmarkResult */

const MAX_REPS = 50;
const MAX_WARMUP = 5;

/** Validate the options and fill in the defaults.
 *  @param {BenchmarkOptions | undefined} opts
 *  @returns {{ reps: number, warmup: number, signal: AbortSignal | undefined, fuse: number }} */
export function benchmarkOptions(opts) {
  const reps = opts?.reps ?? 5;
  const warmup = opts?.warmup ?? 1;
  if (!Number.isInteger(reps) || reps < 1 || reps > MAX_REPS)
    throw new RangeError(`reps must be an integer from 1 to ${MAX_REPS}, got ${reps}`);
  if (!Number.isInteger(warmup) || warmup < 0 || warmup > MAX_WARMUP)
    throw new RangeError(`warmup must be an integer from 0 to ${MAX_WARMUP}, got ${warmup}`);
  return { reps, warmup, signal: opts?.signal, fuse: fuseOption(opts?.fuse) };
}

/** Reject with an 'AbortError' when the signal has been aborted.
 *  @param {AbortSignal | undefined} signal */
export function checkAborted(signal) {
  if (signal?.aborted) throw new DOMException('The benchmark was aborted', 'AbortError');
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
