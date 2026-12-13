// @ts-check
// UI helpers for M4 benchmark circuits, state sizes, ratios and methodology text.
// All circuit generators and CUDA reference numbers come from ../engine/api.js.

import {
  BENCH_FAMILIES,
  CUDA_REFERENCE,
  referenceTimes,
} from '../engine/api.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */

/** Qubit counts that appear in the M4 reference dataset, derived from `referenceTimes`. */
export const M4_QUBIT_SIZES = Array.from({ length: 29 }, (_, i) => i + 2).filter((n) =>
  BENCH_FAMILIES.some((f) => referenceTimes(f.id, n) !== null),
);

/** Look up the CUDA `qsim` (unfused) median ms for an M4 family and qubit count.
 *  @param {BenchFamily | null} family @param {number} numQubits @returns {number | null} */
export function lookupCudaQsim(family, numQubits) {
  if (!family) return null;
  const times = referenceTimes(family, numQubits);
  return times && typeof times.qsim === 'number' ? times.qsim : null;
}

/** Format `8 bytes × 2^n` state-vector memory in KiB, MiB, or GiB.
 *  @param {number} numQubits @returns {string} */
export function formatStateBytes(numQubits) {
  const bytes = 8 * 2 ** numQubits;
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(0)} MiB`;
  return `${(bytes / 1024).toFixed(0)} KiB`;
}

/** Format the ratio of web benchmark time to CUDA time neutrally (e.g. "3.2× the CUDA time").
 *  @param {number} webMs @param {number} cudaMs @returns {string} */
export function formatCudaRatio(webMs, cudaMs) {
  if (!(webMs > 0) || !(cudaMs > 0)) return 'M4 reference';
  const ratio = webMs / cudaMs;
  if (ratio >= 100) return `${ratio.toFixed(0)}× the CUDA time`;
  if (ratio >= 1) return `${ratio.toFixed(1)}× the CUDA time`;
  return `${ratio.toFixed(2)}× the CUDA time`;
}

/** Build the single-line methodology description from `CUDA_REFERENCE.meta` and the web method.
 *  @param {EngineInfo} info
 *  @param {number} reps
 *  @param {number} warmup
 *  @param {boolean} hasCuda
 *  @returns {string} */
export function formatBenchmarkMethodology(info, reps, warmup, hasCuda) {
  const webLabel = info.backend === 'webgpu' ? 'WebGPU' : 'CPU';
  const webMethod = `${webLabel}: warm (${warmup} warmup), median of ${reps}, host clock`;
  if (!hasCuda || info.backend !== 'webgpu') {
    return `Method: ${webMethod}.`;
  }
  const { gpu, precision, rounds, date } = CUDA_REFERENCE.meta;
  const qsimLabel = CUDA_REFERENCE.backends.qsim;
  return `Method: ${webMethod} · CUDA (${qsimLabel}): ${gpu}, ${precision}, `
    + `median of ${rounds} rounds (min of 2 warm runs), host clock (${date}).`;
}
