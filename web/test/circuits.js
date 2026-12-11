// @ts-check
// Test circuits shared by the CPU tests (cpu.test.js) and the GPU tests (gpu/), which check the
// WebGPU engine against the CPU reference on every circuit here plus random ones.

import { GATES, gateMatrix } from '../src/engine/gates.js';

/** @typedef {import('../src/engine/api.js').Op} Op */
/** @typedef {import('../src/engine/api.js').Circuit} Circuit */

/** @param {string} gate @param {number[]} targets @param {number[]} [controls] @param {number[]} [params]
 *  @returns {Op} */
export const op = (gate, targets, controls = [], params = []) => ({ gate, targets, controls, params });

/** X gates that prepare the basis state |x> on qubits 0..n-1. @param {number} x @param {number} n */
export const prepare = (x, n) =>
  Array.from({ length: n }, (_, q) => q).filter((q) => (x >> q) & 1).map((q) => op('x', [q]));

/** Textbook QFT (Qiskit little-endian, with the final swaps). @param {number} n */
export function qftOps(n) {
  const ops = [];
  for (let j = n - 1; j >= 0; j--) {
    ops.push(op('h', [j]));
    for (let k = j - 1; k >= 0; k--) ops.push(op('cp', [j], [k], [Math.PI / 2 ** (j - k)]));
  }
  for (let i = 0; i < Math.floor(n / 2); i++) ops.push(op('swap', [i, n - 1 - i]));
  return ops;
}

/** 4x4 permutation, column j -> row (j+1) % 4, as interleaved re,im entries. */
export function cyclicShift4() {
  const entries = [];
  for (let row = 0; row < 4; row++)
    for (let col = 0; col < 4; col++) entries.push(row === (col + 1) % 4 ? 1 : 0, 0);
  return entries;
}

/** cx(control 2, target 0) written as a mat on targets [2,0]: index bit0 = q2, bit1 = q0. */
export function cxAsMat() {
  const entries = [];
  for (const row of [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
    for (const v of row) entries.push(v, 0);
  return entries;
}

/** Superposition input so that phases and amplitudes matter. */
export const superposition3 = () =>
  [op('h', [0]), op('ry', [1], [], [0.7]), op('rx', [2], [], [1.3]), op('rz', [0], [], [0.4])];

/** Every circuit that cpu.test.js runs, by name. @returns {{ name: string, circuit: Circuit }[]} */
export function cpuTestCircuits() {
  /** @type {{ name: string, circuit: Circuit }[]} */
  const list = [];
  const add = (/** @type {string} */ name, /** @type {number} */ numQubits, /** @type {Op[]} */ ops) =>
    list.push({ name, circuit: { numQubits, ops } });

  add('bell', 2, [op('h', [0]), op('cx', [1], [0])]);
  add('ghz-3', 3, [op('h', [0]), op('cx', [1], [0]), op('cx', [2], [1])]);
  add('qft-4 |0000>', 4, qftOps(4));
  for (const x of [1, 5, 11]) add(`qft-4 |${x}>`, 4, [...prepare(x, 4), ...qftOps(4)]);
  for (const [c, t] of [[2, 0], [0, 2], [1, 0], [0, 1], [2, 1], [1, 2]])
    for (let x = 0; x < 8; x++) add(`cx c=${c} t=${t} |${x}>`, 3, [...prepare(x, 3), op('cx', [t], [c])]);
  for (let x = 0; x < 8; x++) add(`ccx |${x}>`, 3, [...prepare(x, 3), op('ccx', [0], [2, 1])]);
  add('swap(0,2)', 3, [op('x', [0]), op('swap', [0, 2])]);
  add('cswap control 1', 3, [op('x', [0]), op('x', [1]), op('cswap', [1, 2], [0])]);
  add('cswap control 0', 3, [op('x', [1]), op('cswap', [1, 2], [0])]);
  for (let x = 0; x < 8; x++) add(`mat cyclic [2,0] |${x}>`, 3, [...prepare(x, 3), op('mat', [2, 0], [], cyclicShift4())]);
  add('mat cx [2,0]', 3, [...superposition3(), op('mat', [2, 0], [], cxAsMat())]);
  add('cx(2 -> 0)', 3, [...superposition3(), op('cx', [0], [2])]);
  add('mat swap [2,0]', 3, [...superposition3(), op('mat', [2, 0], [], Array.from(gateMatrix('swap')))]);
  add('swap(0,2) superposition', 3, [...superposition3(), op('swap', [0, 2])]);
  add('u3', 1, [op('u3', [0], [], [0.9, 0.5, 1.1])]);
  add('u3 = h', 1, [op('u3', [0], [], [Math.PI / 2, 0, Math.PI])]);
  add('u3 = x', 1, [op('u3', [0], [], [Math.PI, 0, Math.PI])]);
  add('rz on |+>', 1, [op('h', [0]), op('rz', [0], [], [0.8])]);
  add('p on |+>', 1, [op('h', [0]), op('p', [0], [], [0.8])]);
  add('crz', 2, [op('x', [1]), op('h', [0]), op('crz', [0], [1], [1.0])]);
  add('x on qubit 0', 3, [op('x', [0])]);
  add('h on 6 qubits', 6, Array.from({ length: 6 }, (_, q) => op('h', [q])));
  add('h on 2 qubits, readback', 2, [op('h', [0])]);
  add('16 qubits, no ops', 16, []);
  return list;
}

/** Seeded PRNG (mulberry32), uniform in [0, 1). @param {number} seed */
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Random unitary of size 2^k (Gram-Schmidt on a random complex matrix), interleaved re,im,
 *  row-major. @param {number} k @param {() => number} rand @returns {number[]} */
export function randomUnitary(k, rand) {
  const d = 1 << k;
  const cols = Array.from({ length: d }, () =>
    Array.from({ length: 2 * d }, () => 2 * rand() - 1));
  for (let j = 0; j < d; j++) {
    const v = cols[j];
    for (let i = 0; i < j; i++) {
      const u = cols[i];
      let re = 0, im = 0; // <u, v>
      for (let r = 0; r < d; r++) {
        re += u[2 * r] * v[2 * r] + u[2 * r + 1] * v[2 * r + 1];
        im += u[2 * r] * v[2 * r + 1] - u[2 * r + 1] * v[2 * r];
      }
      for (let r = 0; r < d; r++) {
        v[2 * r] -= re * u[2 * r] - im * u[2 * r + 1];
        v[2 * r + 1] -= re * u[2 * r + 1] + im * u[2 * r];
      }
    }
    let norm = 0;
    for (const x of v) norm += x * x;
    norm = Math.sqrt(norm);
    for (let r = 0; r < 2 * d; r++) v[r] /= norm;
  }
  const out = [];
  for (let r = 0; r < d; r++) for (let c = 0; c < d; c++) out.push(cols[c][2 * r], cols[c][2 * r + 1]);
  return out;
}

/** Random circuit over every named gate plus `mat` with 1..maxMatTargets targets.
 *  @param {number} n @param {number} numOps @param {number} seed @param {number} [maxMatTargets]
 *  @returns {Circuit} */
export function randomCircuit(n, numOps, seed, maxMatTargets = 5) {
  const rand = rng(seed);
  const names = Object.keys(GATES);
  /** @param {number} count */
  const pick = (count) => {
    const qs = Array.from({ length: n }, (_, q) => q);
    for (let i = qs.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [qs[i], qs[j]] = [qs[j], qs[i]];
    }
    return qs.slice(0, count);
  };
  /** @type {Op[]} */
  const ops = [];
  for (let i = 0; i < numOps; i++) {
    if (rand() < 0.15) {
      const k = 1 + Math.floor(rand() * Math.min(maxMatTargets, n));
      ops.push(op('mat', pick(k), [], randomUnitary(k, rand)));
      continue;
    }
    const name = names[Math.floor(rand() * names.length)];
    const spec = GATES[name];
    const qs = pick(spec.targets + spec.controls);
    const params = Array.from({ length: spec.params }, () => (2 * rand() - 1) * Math.PI);
    ops.push(op(name, qs.slice(0, spec.targets), qs.slice(spec.targets), params));
  }
  return { numQubits: n, ops };
}
