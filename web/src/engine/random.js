// @ts-check
// Seeded PRNG and shot sampling, shared by both engines so the same seed gives the same counts.

import { HOST_QUBITS } from './limits.js';

/** mulberry32: a small 32-bit generator. Returns uniform floats in [0, 1).
 *  @param {number} seed @returns {() => number} */
export function createRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Throws unless `shots` is a non-negative integer that can be sampled for `n` qubits.
 *  @param {number} shots @param {number} n
 *  @param {number} [maxSamplingQubits] the engine's `info.maxSamplingQubits` */
export function checkShots(shots, n, maxSamplingQubits = HOST_QUBITS) {
  if (!Number.isInteger(shots) || shots < 0)
    throw new Error(`shots must be a non-negative integer, got ${shots}`);
  if (shots > 0 && n > maxSamplingQubits)
    throw new Error(
      `Shot sampling supports at most ${maxSamplingQubits} qubits, got ${n} (GPU-side sampling is not implemented yet)`);
}

/** Draw `shots` samples by inverse CDF over a prefix sum of `probabilities`. Counts are keyed by
 *  bitstring q(n-1)...q0, inserted in ascending state order.
 *  @param {Float32Array} probabilities length 2^n @param {number} n @param {number} shots
 *  @param {number} [seed] random when omitted @returns {Record<string, number>} */
export function sampleCounts(probabilities, n, shots, seed) {
  checkShots(shots, n);
  /** @type {Record<string, number>} */
  const counts = {};
  if (shots === 0) return counts;
  const size = probabilities.length;
  const cdf = new Float64Array(size);
  let total = 0;
  for (let i = 0; i < size; i++) cdf[i] = total += probabilities[i];
  const rng = createRng(seed ?? Math.floor(Math.random() * 4294967296));
  const hits = new Map();
  for (let s = 0; s < shots; s++) {
    const u = rng() * total;
    // First index whose cumulative probability exceeds u.
    let lo = 0, hi = size - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cdf[mid] > u) hi = mid; else lo = mid + 1;
    }
    hits.set(lo, (hits.get(lo) ?? 0) + 1);
  }
  for (const index of [...hits.keys()].sort((a, b) => a - b))
    counts[index.toString(2).padStart(n, '0')] = hits.get(index);
  return counts;
}
