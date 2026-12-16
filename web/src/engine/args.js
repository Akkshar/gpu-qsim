// @ts-check
// Argument checks shared by the CPU and WebGPU engines. The engines never rely on the UI's
// min/max attributes: every number is checked here, and options are read field by field.

import { fuseOption } from './fusion.js';

/** Largest `shots` run() accepts. */
export const MAX_SHOTS = 10_000_000;
/** Largest `seed`: seeds are unsigned 32-bit integers. */
export const MAX_SEED = 4294967295;

/** Throws a RangeError unless `value` is an integer from `min` to `max` (so never NaN or Infinity).
 *  @param {string} name @param {unknown} value @param {number} min @param {number} max
 *  @param {string} [expected] what the message says is expected
 *  @returns {number} */
export function checkInteger(name, value, min, max, expected = `an integer from ${min} to ${max}`) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < min || value > max)
    throw new RangeError(`${name} must be ${expected}, got ${String(value)}`);
  return value;
}

/** Read the run() options field by field (nothing from the caller's object is kept) and check them.
 *  `shots` is range-checked here; the qubit-dependent sampling limit is checked by checkShots().
 *  @param {import('./api.js').RunOptions | undefined} opts
 *  @returns {{ shots: number, seed: number | undefined, readback: boolean, amplitudes: boolean, fuse: number, signal: AbortSignal | undefined }} */
export function runOptions(opts) {
  const shots = opts?.shots === undefined ? 0 : opts.shots;
  const seed = opts?.seed;
  const readback = opts?.readback;
  const amplitudes = opts?.amplitudes;
  const signal = opts?.signal;
  const fuse = fuseOption(opts?.fuse);
  checkInteger('shots', shots, 0, MAX_SHOTS, `a non-negative integer of at most ${MAX_SHOTS}`);
  if (seed !== undefined) checkInteger('seed', seed, 0, MAX_SEED);
  if (amplitudes !== undefined && typeof amplitudes !== 'boolean')
    throw new RangeError(`amplitudes must be a boolean, got ${String(amplitudes)}`);
  return { shots, seed, readback: readback !== false, amplitudes: amplitudes === true, fuse, signal };
}

/** Throws a RangeError unless the circuit's qubit count is an integer from 0 to `maxQubits`.
 *  @param {unknown} n @param {number} maxQubits @param {string} who e.g. 'This GPU'
 *  @returns {number} */
export function checkQubits(n, maxQubits, who) {
  if (typeof n === 'number' && Number.isInteger(n) && n > maxQubits)
    throw new RangeError(`${who} supports at most ${maxQubits} qubits, got ${n}`);
  return checkInteger('numQubits', n, 0, maxQubits, 'a non-negative integer');
}

/** Wraps run() and benchmark() so that a second call while one is in flight rejects instead of
 *  queueing GPU work. @returns {<T>(body: () => Promise<T>) => Promise<T>} */
export function createBusyGuard() {
  let busy = false;
  return async (body) => {
    if (busy)
      throw new Error('The engine is busy: wait for the current run() or benchmark() to finish');
    busy = true;
    try {
      return await body();
    } finally {
      busy = false;
    }
  };
}
