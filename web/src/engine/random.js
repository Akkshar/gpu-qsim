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
    throw new Error(`Shot sampling supports at most ${maxSamplingQubits} qubits, got ${n}`);
}

/** @param {number | undefined} seed @returns {() => number} */
function seededRng(seed) {
  return createRng(seed ?? Math.floor(Math.random() * 4294967296));
}

/** First index whose cumulative value exceeds u (the last index when none does).
 *  @param {Float64Array} cdf @param {number} u */
function firstAbove(cdf, u) {
  let lo = 0, hi = cdf.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (cdf[mid] > u) hi = mid; else lo = mid + 1;
  }
  return lo;
}

/** Counts keyed by bitstring q(n-1)...q0, inserted in ascending state order.
 *  @param {Iterable<number>} indices sampled states @param {number} n @returns {Record<string, number>} */
export function countIndices(indices, n) {
  /** @type {Map<number, number>} */
  const hits = new Map();
  for (const i of indices) hits.set(i, (hits.get(i) ?? 0) + 1);
  /** @type {Record<string, number>} */
  const counts = {};
  for (const index of [...hits.keys()].sort((a, b) => a - b))
    counts[index.toString(2).padStart(n, '0')] = /** @type {number} */ (hits.get(index));
  return counts;
}

/** Draw `shots` samples by inverse CDF over a prefix sum of `probabilities`. Counts are keyed by
 *  bitstring q(n-1)...q0, inserted in ascending state order.
 *  @param {Float32Array} probabilities length 2^n @param {number} n @param {number} shots
 *  @param {number} [seed] random when omitted @returns {Record<string, number>} */
export function sampleCounts(probabilities, n, shots, seed) {
  checkShots(shots, n);
  if (shots === 0) return {};
  const cdf = new Float64Array(probabilities.length);
  let total = 0;
  for (let i = 0; i < cdf.length; i++) cdf[i] = total += probabilities[i];
  const rng = seededRng(seed);
  const picks = new Uint32Array(shots);
  for (let s = 0; s < shots; s++) picks[s] = firstAbove(cdf, rng() * total);
  return countIndices(picks, n);
}

const f32 = new Float32Array(1);
const f32Bits = new Uint32Array(f32.buffer);

/** The largest f32 that is <= x, for x >= 0. @param {number} x */
function f32AtOrBelow(x) {
  f32[0] = x;
  if (f32[0] > x) f32Bits[0]--;
  return f32[0];
}

/** The first, host half of hierarchical sampling (the WebGPU engine above the readback limit).
 *  Draws the same uniforms as sampleCounts for the same seed, and maps each shot to the first block
 *  whose cumulative sum exceeds it, plus a residual within that block. Shots are grouped by block:
 *  block `blocks[j]` owns `residuals[starts[j] .. starts[j + 1])`, in draw order.
 *
 *  Residuals are rounded down to f32, so comparing one with an f32 prefix sum inside the block
 *  gives the same answer as comparing the exact residual: when the sums are exact (Bell, GHZ, any
 *  dyadic distribution), the second half picks the same state sampleCounts would.
 *  @param {Float32Array} blockSums probability of each block @param {number} shots
 *  @param {number} [seed] random when omitted
 *  @returns {{ blocks: Uint32Array, starts: Uint32Array, residuals: Float32Array }} */
export function drawBlockShots(blockSums, shots, seed) {
  const cdf = new Float64Array(blockSums.length);
  let total = 0;
  for (let b = 0; b < cdf.length; b++) cdf[b] = total += blockSums[b];
  const rng = seededRng(seed);
  const blockOf = new Uint32Array(shots);
  const residual = new Float32Array(shots);
  const offset = new Uint32Array(cdf.length + 1); // shots per block, then where each block starts
  for (let s = 0; s < shots; s++) {
    const u = rng() * total;
    const b = firstAbove(cdf, u);
    blockOf[s] = b;
    residual[s] = f32AtOrBelow(Math.max(0, u - (b > 0 ? cdf[b - 1] : 0)));
    offset[b + 1]++;
  }
  /** @type {number[]} */
  const blocks = [];
  for (let b = 0; b < cdf.length; b++) {
    if (offset[b + 1] > 0) blocks.push(b);
    offset[b + 1] += offset[b];
  }
  const starts = new Uint32Array(blocks.length + 1);
  blocks.forEach((b, j) => { starts[j] = offset[b]; });
  starts[blocks.length] = shots;
  const residuals = new Float32Array(shots);
  for (let s = 0; s < shots; s++) residuals[offset[blockOf[s]]++] = residual[s];
  return { blocks: Uint32Array.from(blocks), starts, residuals };
}
