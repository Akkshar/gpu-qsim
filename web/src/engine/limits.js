// @ts-check
// The one place that sets how many qubits get full results. Engines report these through `info`
// (see EngineInfo in api.js), and the UI reads them from there.

/** Largest n for which the host reads back and processes all 2^n amplitudes: probabilities, top
 *  states and shot sampling. Above it, the WebGPU engine finds the top states and samples on the GPU.
 *  @type {number} */
export const HOST_QUBITS = 20;

/** Limits on untrusted circuit text, checked by `parse()` so a paste can't hang the tab. The UI can
 *  show these. */
export const PARSE_LIMITS = Object.freeze({
  /** Largest QASM text, in bytes (UTF-8). */
  maxQasmBytes: 256 * 1024,
  /** Most ops a parsed circuit may have (after register broadcasting). */
  maxOps: 100_000,
  /** Deepest nesting of a parameter expression: parentheses, function calls, `^` and unary signs. */
  maxExprDepth: 200,
});

/** The limits of an engine that can run `maxQubits`, when the host does the readback.
 *  @param {number} maxQubits
 *  @returns {{ maxQubits: number, maxReadbackQubits: number, maxTopQubits: number, maxSamplingQubits: number }} */
export function hostLimits(maxQubits) {
  const n = Math.min(HOST_QUBITS, maxQubits);
  return { maxQubits, maxReadbackQubits: n, maxTopQubits: n, maxSamplingQubits: n };
}

/** The limits of the WebGPU engine: top states and shot sampling up to `maxQubits` (done on the GPU
 *  above the readback limit), probabilities up to `readbackQubits`, which tests may lower below
 *  HOST_QUBITS.
 *  @param {number} maxQubits @param {number} [readbackQubits]
 *  @returns {{ maxQubits: number, maxReadbackQubits: number, maxTopQubits: number, maxSamplingQubits: number }} */
export function gpuLimits(maxQubits, readbackQubits = HOST_QUBITS) {
  const n = Math.min(readbackQubits, HOST_QUBITS, maxQubits);
  return { maxQubits, maxReadbackQubits: n, maxTopQubits: maxQubits, maxSamplingQubits: maxQubits };
}

/** `maxQubits` of a GPU engine unless the caller opts in to more: 2^24 amplitudes is 128 MiB.
 *  @type {number} */
export const DEFAULT_MAX_QUBITS = 24;

/** The caps a caller may opt in to (`maxQubits` in createEngine): 26 qubits is 512 MiB, 28 is 2 GiB.
 *  @type {readonly number[]} */
export const OPT_IN_QUBITS = Object.freeze([26, 28]);

/** Bytes of an n-qubit f32 (complex64) state vector.
 *  @param {number} n @returns {number} */
export function stateBytes(n) {
  if (!Number.isInteger(n) || n < 0) throw new RangeError(`numQubits must be >= 0, got ${n}`);
  return 8 * 2 ** n;
}

/** Check the opt-in cap passed to createEngine(); undefined means the default.
 *  @param {number | undefined} requested @returns {number} */
export function checkedMaxQubits(requested) {
  if (requested === undefined) return DEFAULT_MAX_QUBITS;
  if (requested === DEFAULT_MAX_QUBITS || OPT_IN_QUBITS.includes(requested)) return requested;
  throw new Error(
    `maxQubits must be ${[DEFAULT_MAX_QUBITS, ...OPT_IN_QUBITS].join(', ')} (or omitted), got ${requested}`);
}

/** The size fields of `info` for an engine whose device can hold `deviceMaxQubits`.
 *  @param {number} deviceMaxQubits
 *  @returns {{ defaultMaxQubits: number, optInMaxQubits: number, stateBytes: (n: number) => number }} */
export function sizeInfo(deviceMaxQubits) {
  return {
    defaultMaxQubits: Math.min(DEFAULT_MAX_QUBITS, deviceMaxQubits),
    optInMaxQubits: Math.min(OPT_IN_QUBITS[OPT_IN_QUBITS.length - 1], deviceMaxQubits),
    stateBytes,
  };
}
