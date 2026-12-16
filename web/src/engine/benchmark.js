// @ts-check
// Pieces of engine.benchmark() that the CPU and WebGPU engines share.

import { fuseOption } from './fusion.js';

/** @typedef {import('./api.js').BenchmarkOptions} BenchmarkOptions */
/** @typedef {import('./api.js').BenchmarkResult} BenchmarkResult */

import { checkInteger } from './args.js';

/** The ranges and defaults benchmark() enforces for `reps` and `warmup`; re-exported by api.js. */
export const BENCHMARK_LIMITS = Object.freeze({
  reps: Object.freeze({ min: 1, max: 50, default: 5 }),
  warmup: Object.freeze({ min: 0, max: 5, default: 1 }),
});

/** Validate the options and fill in the defaults.
 *  @param {BenchmarkOptions | undefined} opts
 *  @returns {{ reps: number, warmup: number, signal: AbortSignal | undefined, fuse: number,
 *    onProgress: BenchmarkOptions['onProgress'] }} */
export function benchmarkOptions(opts) {
  const { reps: r, warmup: w } = BENCHMARK_LIMITS;
  const reps = opts?.reps === undefined ? r.default : opts.reps;
  const warmup = opts?.warmup === undefined ? w.default : opts.warmup;
  const signal = opts?.signal;
  const onProgress = opts?.onProgress;
  checkInteger('reps', reps, r.min, r.max);
  checkInteger('warmup', warmup, w.min, w.max);
  if (onProgress !== undefined && typeof onProgress !== 'function') {
    throw new TypeError('onProgress must be a function');
  }
  return { reps, warmup, signal, fuse: fuseOption(opts?.fuse), onProgress };
}

/** Report repetition `i` (0-based over warm-up then timed runs) as finished, and await the callback.
 *  Call it after the repetition's timing is taken, so it never counts in wallMs.
 *  @param {BenchmarkOptions['onProgress']} onProgress
 *  @param {number} i @param {number} warmup @param {number} reps @param {number} startMs */
export async function reportProgress(onProgress, i, warmup, reps, startMs) {
  if (!onProgress) return;
  const timed = i >= warmup;
  await onProgress({
    phase: timed ? 'timed' : 'warmup',
    rep: timed ? i - warmup + 1 : i + 1,
    reps: timed ? reps : warmup,
    elapsedMs: performance.now() - startMs,
  });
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
