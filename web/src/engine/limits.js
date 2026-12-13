// @ts-check
// The one place that sets how many qubits get full results. Engines report these through `info`
// (see EngineInfo in api.js), and the UI reads them from there.

/** Largest n for which the host reads back and processes all 2^n amplitudes: probabilities, top
 *  states and shot sampling. GPU-side reductions raise this later.
 *  @type {number} */
export const HOST_QUBITS = 20;

/** The limits of an engine that can run `maxQubits`, when the host does the readback.
 *  @param {number} maxQubits
 *  @returns {{ maxQubits: number, maxReadbackQubits: number, maxTopQubits: number, maxSamplingQubits: number }} */
export function hostLimits(maxQubits) {
  const n = Math.min(HOST_QUBITS, maxQubits);
  return { maxQubits, maxReadbackQubits: n, maxTopQubits: n, maxSamplingQubits: n };
}
