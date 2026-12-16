// @ts-check
// The M4 benchmark circuits (the same ones bench/circuits.py builds) as OpenQASM 2.0, and the CUDA
// reference medians from docs/m4_results.json (through the generated m4-reference.js).

import { M4_META, M4_RUNS } from './m4-reference.js';

/** @typedef {'qft' | 'layered' | 'qaoa' | 'ghz'} BenchFamily */

/** @type {ReadonlyArray<{ id: BenchFamily, label: string, description: string }>} */
export const BENCH_FAMILIES = [
  { id: 'qft', label: 'QFT', description: 'Textbook quantum Fourier transform: a Hadamard and a controlled-phase ladder per qubit, then the reversal swaps.' },
  { id: 'layered', label: 'Layered random', description: '20 layers of a random u3 on every qubit followed by CZ on neighbouring pairs (even pairs on even layers, odd pairs on odd layers); seed 7.' },
  { id: 'qaoa', label: 'QAOA ring', description: 'QAOA for MaxCut on a ring: Hadamards, then 2 rounds of CX-RZ-CX on every ring edge and RX on every qubit; seed 7.' },
  { id: 'ghz', label: 'GHZ', description: 'A Hadamard on qubit 0, then a CX chain.' },
];

export const MIN_BENCH_QUBITS = 2;
export const MAX_BENCH_QUBITS = 30;

/** M4 backend ids and their labels, in the column order of docs/m4_results.md. */
export const CUDA_REFERENCE = {
  meta: {
    gpu: M4_META.gpu,
    date: M4_META.date,
    precision: M4_META.precision,
    fuse: M4_META.fuse,
    fuseMode: M4_META.fuse_mode,
    rounds: M4_META.rounds,
    method: 'Each round is the minimum of 2 warm runs of the whole circuit (state already allocated, host clock around run and sync), and the number is the median of 3 rounds.',
  },
  backends: {
    'qsim-fused': 'qsim, fused (K=5, best)',
    qsim: 'qsim, unfused',
    custatevec: 'cuStateVec (per gate)',
    'aer-gpu-cusv': 'Aer GPU + cuStateVec + Aer fusion',
    'aer-gpu': 'Aer GPU, native kernels',
    'aer-cpu': 'Aer CPU (20 threads)',
  },
};

// ---------------------------------------------------------------- Python's random.Random(seed)

/** MT19937 seeded like CPython's `random.Random(seed)` for a small non-negative integer seed
 *  (init_by_array with a one-word key), with `random()` and `uniform()`.
 *  @param {number} seed */
function pythonRandom(seed) {
  const N = 624, M = 397;
  const mt = new Uint32Array(N);
  mt[0] = 19650218;
  for (let i = 1; i < N; i++)
    mt[i] = (Math.imul(1812433253, mt[i - 1] ^ (mt[i - 1] >>> 30)) + i) >>> 0;
  const key = [seed >>> 0];
  let i = 1, j = 0;
  for (let k = Math.max(N, key.length); k > 0; k--) {
    mt[i] = ((mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1664525)) + key[j] + j) >>> 0;
    i++; j++;
    if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
    if (j >= key.length) j = 0;
  }
  for (let k = N - 1; k > 0; k--) {
    mt[i] = ((mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1566083941)) - i) >>> 0;
    i++;
    if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
  }
  mt[0] = 0x80000000;
  let pos = N;

  function next32() {
    if (pos >= N) {
      for (let k = 0; k < N; k++) {
        const y = (mt[k] & 0x80000000) | (mt[(k + 1) % N] & 0x7fffffff);
        mt[k] = mt[(k + M) % N] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      pos = 0;
    }
    let y = mt[pos++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  const random = () => ((next32() >>> 5) * 67108864 + (next32() >>> 6)) / 9007199254740992;
  return { random, uniform: (/** @type {number} */ a, /** @type {number} */ b) => a + (b - a) * random() };
}

// ---------------------------------------------------------------- generators

/** Gate lines, written like the QASM the parser reads; `x` is JS's shortest round-trip form.
 *  @param {BenchFamily} family @param {number} n @returns {string[]} */
function gateLines(family, n) {
  /** @type {string[]} */
  const out = [];
  const q = (/** @type {number} */ i) => `q[${i}]`;
  switch (family) {
    case 'qft':
      for (let j = 0; j < n; j++) {
        out.push(`h ${q(j)};`);
        for (let k = j + 1; k < n; k++) out.push(`cp(${Math.PI / 2 ** (k - j)}) ${q(k)}, ${q(j)};`);
      }
      for (let j = 0; j < Math.floor(n / 2); j++) out.push(`swap ${q(j)}, ${q(n - 1 - j)};`);
      break;
    case 'layered': {
      const rng = pythonRandom(7);
      for (let layer = 0; layer < 20; layer++) {
        for (let i = 0; i < n; i++) {
          const t = rng.uniform(-Math.PI, Math.PI);
          const p = rng.uniform(-Math.PI, Math.PI);
          const l = rng.uniform(-Math.PI, Math.PI);
          out.push(`u3(${t}, ${p}, ${l}) ${q(i)};`);
        }
        for (let i = layer % 2; i < n - 1; i += 2) out.push(`cz ${q(i)}, ${q(i + 1)};`);
      }
      break;
    }
    case 'ghz':
      out.push(`h ${q(0)};`);
      for (let i = 0; i < n - 1; i++) out.push(`cx ${q(i)}, ${q(i + 1)};`);
      break;
    case 'qaoa': {
      const rng = pythonRandom(7);
      for (let i = 0; i < n; i++) out.push(`h ${q(i)};`);
      for (let round = 0; round < 2; round++) {
        const gamma = rng.uniform(0, Math.PI);
        const beta = rng.uniform(0, Math.PI);
        for (let a = 0; a < n; a++) {
          const b = (a + 1) % n;
          out.push(`cx ${q(a)}, ${q(b)};`, `rz(${2 * gamma}) ${q(b)};`, `cx ${q(a)}, ${q(b)};`);
        }
        for (let i = 0; i < n; i++) out.push(`rx(${2 * beta}) ${q(i)};`);
      }
      break;
    }
  }
  return out;
}

/** OpenQASM 2.0 for exactly the circuit bench/circuits.py builds for this family: same gates, order,
 *  qubits and parameters (layered and qaoa use seed 7). Throws unless the family is known and n is an
 *  integer from 2 to 30.
 *  @param {BenchFamily} family @param {number} n @returns {string} */
export function benchmarkQasm(family, n) {
  if (!BENCH_FAMILIES.some((f) => f.id === family)) throw new Error(`unknown benchmark family '${family}'`);
  if (!Number.isInteger(n) || n < MIN_BENCH_QUBITS || n > MAX_BENCH_QUBITS)
    throw new Error(`benchmark qubit count must be an integer from ${MIN_BENCH_QUBITS} to ${MAX_BENCH_QUBITS}, got ${n}`);
  return ['OPENQASM 2.0;', 'include "qelib1.inc";', `qreg q[${n}];`, ...gateLines(family, n)].join('\n') + '\n';
}

// ---------------------------------------------------------------- CUDA reference

/** Median ms per M4 backend id for this family and size; null when M4 has no row for it. Backends
 *  without a measurement at that size are absent.
 *  @param {BenchFamily} family @param {number} n @returns {Record<string, number> | null} */
export function referenceTimes(family, n) {
  const rows = M4_RUNS.filter((r) => r.family === family && r.qubits === n);
  if (rows.length === 0) return null;
  return Object.fromEntries(rows.map((r) => [r.backend, r.median_ms]));
}

/** @typedef {{ backend: string, label: string, cudaMs: number, webMs: number, ratio: number, fuse: number | null, meta: typeof CUDA_REFERENCE.meta }} ReferencePair */

/** A WebGPU benchmark result with its like-for-like CUDA row: unfused against `qsim`, fused against
 *  `qsim-fused` only when K equals M4's. `ratio` is webMs / cudaMs, so above 1 means WebGPU took longer.
 *  Without a match it returns `{ backend: null, reason }`, a sentence the UI can show.
 *  @param {BenchFamily} family
 *  @param {{ numQubits: number, medianMs: number, fusion: { maxQubits: number } | null }} result
 *  @returns {ReferencePair | { backend: null, reason: string }} */
export function pairReference(family, result) {
  const { numQubits: n, medianMs: webMs, fusion } = result;
  const fam = BENCH_FAMILIES.find((f) => f.id === family);
  if (!fam) return { backend: null, reason: `No M4 reference for the family '${family}'.` };
  const times = referenceTimes(family, n);
  const meta = CUDA_REFERENCE.meta;
  if (fusion !== null && fusion.maxQubits !== meta.fuse)
    return { backend: null, reason: `No CUDA reference at K=${fusion.maxQubits}; M4 used K=${meta.fuse}.` };
  const backend = fusion === null ? 'qsim' : 'qsim-fused';
  const cudaMs = times?.[backend];
  if (cudaMs === undefined)
    return { backend: null, reason: `No M4 row for ${fam.label} at ${n} qubits.` };
  return {
    backend, label: CUDA_REFERENCE.backends[backend], cudaMs, webMs, ratio: webMs / cudaMs,
    fuse: fusion === null ? null : meta.fuse, meta,
  };
}
