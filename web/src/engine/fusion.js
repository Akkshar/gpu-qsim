// @ts-check
// Gate fusion, a port of src/fusion/fuse.cpp (see include/qsim/fusion.hpp for the idea): merge runs
// of ops into dense matrices on at most `maxQubits` qubits, so the state is swept once per block.
// Fused ops are 'mat' ops with ascending targets, no controls and the matrix in `params`; a block of
// one op is emitted unchanged.

import { gateMatrix } from './gates.js';

/** @typedef {import('./api.js').Circuit} Circuit */
/** @typedef {import('./api.js').Op} Op */
/** @typedef {'best' | 'commuting' | 'inorder'} FusionStrategy */

export const MAX_FUSE_QUBITS = 6;

/** Most ops applyFusion() will fuse. It runs synchronously, and at K = 5 takes about 300 ms in Node
 *  a little above this; a circuit near the 100,000-op parse limit would freeze the tab for seconds. */
export const MAX_FUSE_OPS = 5_000;

/** Sorted targets + controls. @param {Op} op @returns {number[]} */
function qubitsOf(op) {
  return [...op.targets, ...op.controls].sort((a, b) => a - b);
}

/** Union of two ascending lists. @param {number[]} a @param {number[]} b @returns {number[]} */
function merged(a, b) {
  return [...new Set([...a, ...b])].sort((x, y) => x - y);
}

/** U <- E(op) * U, where U is the D x D matrix (interleaved re,im, row-major) of the block so far on
 *  qubits `qs` (bit j of a matrix index <-> qs[j]) and E(op) is op embedded on those qubits. Each
 *  column of U is a 2^q-amplitude state and gets the op applied like in the simulator.
 *  @param {Float64Array} U @param {number[]} qs @param {Op} op */
function applyToBlock(U, qs, op) {
  const D = 1 << qs.length;
  const pos = (/** @type {number} */ q) => qs.indexOf(q); // qs is ascending
  const k = op.targets.length;
  const K = 1 << k;
  const m = gateMatrix(op.gate, op.params);
  const tpos = op.targets.map(pos);
  let tmask = 0, cmask = 0;
  for (const p of tpos) tmask |= 1 << p;
  for (const c of op.controls) cmask |= 1 << pos(c);

  // member[j]: block-index bits for op-matrix index j (targets[b] <-> bit b of j).
  const member = new Int32Array(K);
  for (let j = 0; j < K; j++)
    for (let b = 0; b < k; b++) if ((j >> b) & 1) member[j] |= 1 << tpos[b];

  const inRe = new Float64Array(K), inIm = new Float64Array(K);
  const colRe = new Float64Array(D), colIm = new Float64Array(D);
  for (let c = 0; c < D; c++) {
    for (let i = 0; i < D; i++) { colRe[i] = U[2 * (i * D + c)]; colIm[i] = U[2 * (i * D + c) + 1]; }
    for (let base = 0; base < D; base++) {
      if ((base & tmask) !== 0 || (base & cmask) !== cmask) continue;
      for (let j = 0; j < K; j++) { inRe[j] = colRe[base | member[j]]; inIm[j] = colIm[base | member[j]]; }
      for (let r = 0; r < K; r++) {
        let sr = 0, si = 0;
        for (let j = 0; j < K; j++) {
          const mr = m[2 * (r * K + j)], mi = m[2 * (r * K + j) + 1];
          sr += mr * inRe[j] - mi * inIm[j];
          si += mr * inIm[j] + mi * inRe[j];
        }
        colRe[base | member[r]] = sr;
        colIm[base | member[r]] = si;
      }
    }
    for (let i = 0; i < D; i++) { U[2 * (i * D + c)] = colRe[i]; U[2 * (i * D + c) + 1] = colIm[i]; }
  }
}

/** @param {Op[]} block @param {number[]} qs ascending @returns {Op} */
function fuseBlock(block, qs) {
  const D = 1 << qs.length;
  const U = new Float64Array(2 * D * D);
  for (let i = 0; i < D; i++) U[2 * (i * D + i)] = 1;
  for (const op of block) applyToBlock(U, qs, op);
  return { gate: 'mat', targets: [...qs], controls: [], params: Array.from(U) };
}

/** @param {Op[]} ops @param {number[]} qs @returns {Op} */
function emitBlock(ops, qs) {
  return ops.length === 1 ? ops[0] : fuseBlock(ops, qs);
}

/** Commutation-aware fusion: several open blocks on pairwise-disjoint qubit sets; a gate joins (and
 *  if needed merges) the open blocks it touches while the union stays <= K qubits.
 *  @param {Circuit} c @param {number} K @returns {Op[]} */
function fuseCommuting(c, K) {
  /** @type {{ qs: number[], ops: number[], open: boolean }[]} */
  const blocks = [];
  /** @type {Op[]} */
  const out = [];
  const owner = new Int32Array(c.numQubits).fill(-1); // qubit -> open block, or -1

  const close = (/** @type {number} */ b) => {
    const blk = blocks[b];
    out.push(emitBlock(blk.ops.map((i) => c.ops[i]), blk.qs));
    for (const q of blk.qs) owner[q] = -1;
    blk.open = false;
  };

  for (let i = 0; i < c.ops.length; i++) {
    const oq = qubitsOf(c.ops[i]);
    /** @type {number[]} */
    const touched = [];
    for (const q of oq) {
      const b = owner[q];
      if (b >= 0 && !touched.includes(b)) touched.push(b);
    }

    if (oq.length > K) { // too wide to fuse: flush what it depends on, pass it through
      for (const b of touched) close(b);
      out.push(c.ops[i]);
      continue;
    }

    // Keep the biggest touched blocks that still fit with this gate; close the rest.
    touched.sort((a, b) => blocks[b].qs.length - blocks[a].qs.length); // stable, like std::sort here
    /** @type {number[]} */
    const keep = [];
    let qs = oq;
    for (const b of touched) {
      const m = merged(qs, blocks[b].qs);
      if (m.length <= K) { qs = m; keep.push(b); } else close(b);
    }

    /** @type {number[]} */
    let ops = [];
    for (const b of keep) { ops.push(...blocks[b].ops); blocks[b].open = false; }
    ops.sort((a, b) => a - b); // kept blocks are disjoint: any order is valid; keep input order
    ops.push(i);
    blocks.push({ qs, ops, open: true });
    for (const q of qs) owner[q] = blocks.length - 1;
  }

  // Remaining open blocks are pairwise disjoint; emit them in order of their first gate.
  const rest = [];
  for (let b = 0; b < blocks.length; b++) if (blocks[b].open) rest.push(b);
  rest.sort((a, b) => blocks[a].ops[0] - blocks[b].ops[0]);
  for (const b of rest) close(b);
  return out;
}

/** In-order greedy: one open block, closed as soon as the next gate doesn't fit.
 *  @param {Circuit} c @param {number} K @returns {Op[]} */
function fuseInOrder(c, K) {
  /** @type {Op[]} */
  const out = [];
  /** @type {Op[]} */
  let block = [];
  /** @type {number[]} */
  let qs = [];
  const flush = () => {
    if (block.length === 1) out.push(block[0]);
    else if (block.length > 1) out.push(fuseBlock(block, qs));
    block = [];
    qs = [];
  };
  for (const op of c.ops) {
    const oq = qubitsOf(op);
    if (oq.length > K) { flush(); out.push(op); continue; }
    let m = merged(qs, oq);
    if (m.length > K) { flush(); m = oq; }
    block.push(op);
    qs = m;
  }
  flush();
  return out;
}

/** Estimated cost in full passes over the state: 1 per op, 1/2^c for an op with c controls.
 *  @param {Circuit} circuit @returns {number} */
export function passCost(circuit) {
  let cost = 0;
  for (const op of circuit.ops) cost += 1 / 2 ** op.controls.length;
  return cost;
}

/** @param {Circuit} c */
function checkQubits(c) {
  for (const op of c.ops) {
    const qs = [...op.targets, ...op.controls];
    for (const q of qs)
      if (!Number.isInteger(q) || q < 0 || q >= c.numQubits)
        throw new Error(`${op.gate}: qubit ${q} is out of range for ${c.numQubits} qubits`);
    if (new Set(qs).size !== qs.length) throw new Error(`${op.gate}: repeated qubit`);
  }
}

/** Fuse runs of ops into dense blocks of at most `maxQubits` qubits (1..6). Strategy 'best' runs both
 *  and keeps the one with the lower passCost (the in-order result only when strictly cheaper).
 *  @param {Circuit} circuit @param {number} maxQubits @param {FusionStrategy} [strategy]
 *  @returns {Circuit} */
export function fuseCircuit(circuit, maxQubits, strategy = 'best') {
  if (!Number.isInteger(maxQubits) || maxQubits < 1 || maxQubits > MAX_FUSE_QUBITS)
    throw new RangeError(`fuseCircuit: maxQubits must be an integer from 1 to ${MAX_FUSE_QUBITS}, got ${maxQubits}`);
  if (strategy !== 'best' && strategy !== 'commuting' && strategy !== 'inorder')
    throw new RangeError(`fuseCircuit: unknown strategy '${strategy}'`);
  checkQubits(circuit);
  const numQubits = circuit.numQubits;
  if (strategy === 'best') {
    const a = fuseCircuit(circuit, maxQubits, 'commuting');
    const b = fuseCircuit(circuit, maxQubits, 'inorder');
    return passCost(b) < passCost(a) ? b : a;
  }
  const ops = strategy === 'commuting' ? fuseCommuting(circuit, maxQubits) : fuseInOrder(circuit, maxQubits);
  return { numQubits, ops };
}

/** Validate the `fuse` option: 0 or undefined = off, 1..6 = max qubits per block.
 *  @param {unknown} fuse @returns {number} */
export function fuseOption(fuse) {
  if (fuse === undefined) return 0;
  if (typeof fuse !== 'number' || !Number.isInteger(fuse) || fuse < 0 || fuse > MAX_FUSE_QUBITS)
    throw new RangeError(`fuse must be an integer from 0 to ${MAX_FUSE_QUBITS}, got ${String(fuse)}`);
  return fuse;
}

/** Apply the `fuse` option: the circuit to simulate and the `fusion` report (null when off).
 *  @param {Circuit} circuit @param {number} fuse a value checked by fuseOption()
 *  @returns {{ circuit: Circuit, fusion: import('./api.js').FusionInfo | null }} */
export function applyFusion(circuit, fuse) {
  if (fuse === 0) return { circuit, fusion: null };
  const opsIn = circuit.ops.length;
  if (opsIn > MAX_FUSE_OPS)
    return { circuit, fusion: { maxQubits: fuse, opsIn, opsOut: opsIn, ms: 0, skippedAbove: MAX_FUSE_OPS } };
  const t0 = performance.now();
  const fused = fuseCircuit(circuit, fuse);
  const ms = performance.now() - t0;
  return {
    circuit: fused,
    fusion: { maxQubits: fuse, opsIn: circuit.ops.length, opsOut: fused.ops.length, ms },
  };
}
