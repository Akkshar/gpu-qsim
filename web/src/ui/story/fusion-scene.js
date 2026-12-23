// @ts-check
// Pure data builder for story scene 3: gate fusion on QFT 16.
// Uses only engine-free exports from api.js and never creates an engine or touches WebGPU.

import { CUDA_REFERENCE, benchmarkQasm, parseQasm, previewFusion } from '../../engine/api.js';

export const SCENE3_FAMILY = 'qft';
export const SCENE3_QUBITS = 16;

/** @typedef {{ gate: string, width: number }} OpTick */
/** @typedef {{
 *    family: typeof SCENE3_FAMILY,
 *    numQubits: number,
 *    maxQubits: number,
 *    strategy: string,
 *    opsIn: number,
 *    opsOut: number,
 *    fusionMs: number,
 *    eliminatedOps: number,
 *    reductionPct: number,
 *    unfusedOps: OpTick[],
 *    fusedOps: OpTick[],
 *    unfusedGateCounts: Record<string, number>,
 *    fusedGateCounts: Record<string, number>,
 *  }} FusionSceneData */

/** Count distinct qubits touched by one op.
 *  @param {{ targets: number[], controls: number[] }} op @returns {number} */
function opWidth(op) {
  return new Set([...op.targets, ...op.controls]).size;
}

/** Tally op counts by gate name.
 *  @param {OpTick[]} ops @returns {Record<string, number>} */
function countGates(ops) {
  /** @type {Record<string, number>} */
  const counts = {};
  for (const op of ops) counts[op.gate] = (counts[op.gate] ?? 0) + 1;
  return counts;
}

/** Build the scene-3 fusion data once at load from QFT 16 and M4's fusion settings.
 *  @returns {FusionSceneData} */
export function buildFusionSceneData() {
  const qasm = benchmarkQasm(SCENE3_FAMILY, SCENE3_QUBITS);
  const parsed = parseQasm(qasm);
  if (parsed.errors.length > 0 || !parsed.circuit) {
    throw new Error(`Failed to parse ${SCENE3_FAMILY} ${SCENE3_QUBITS}: ${parsed.errors[0]?.message ?? 'no circuit'}`);
  }
  const k = CUDA_REFERENCE.meta.fuse;
  const strategy = CUDA_REFERENCE.meta.fuseMode;
  const { circuit: fused, fusion } = previewFusion(parsed.circuit, k);
  if (!fusion) throw new Error(`previewFusion returned null fusion info for K=${k}`);

  const unfusedOps = parsed.circuit.ops.map((op) => ({ gate: op.gate, width: opWidth(op) }));
  const fusedOps = fused.ops.map((op) => ({ gate: op.gate, width: opWidth(op) }));
  const eliminatedOps = fusion.opsIn - fusion.opsOut;
  const reductionPct = Math.round((eliminatedOps / fusion.opsIn) * 100);

  return {
    family: SCENE3_FAMILY,
    numQubits: parsed.circuit.numQubits,
    maxQubits: fusion.maxQubits,
    strategy,
    opsIn: fusion.opsIn,
    opsOut: fusion.opsOut,
    fusionMs: fusion.ms,
    eliminatedOps,
    reductionPct,
    unfusedOps,
    fusedOps,
    unfusedGateCounts: countGates(unfusedOps),
    fusedGateCounts: countGates(fusedOps),
  };
}

/** Format the canonical "opsIn → opsOut ops" summary from FusionInfo counts.
 *  @param {Pick<FusionSceneData, 'opsIn' | 'opsOut'>} data @returns {string} */
export function formatFusionCounts(data) {
  return `${data.opsIn} → ${data.opsOut} ops`;
}

/** Build the three scroll steps explaining the fusion wipe.
 *  @param {FusionSceneData} data
 *  @returns {Array<{ key: string, wipe: '0' | '50' | '100', title: string, badge: string, copy: string }>} */
export function buildFusionSteps(data) {
  const gateBreakdown = Object.entries(data.unfusedGateCounts)
    .map(([gate, count]) => `${count} ${gate.toUpperCase()}`)
    .join(', ');
  return [
    {
      key: 'unfused',
      wipe: '0',
      title: 'Before fusion',
      badge: `${data.opsIn} ops`,
      copy: `Each gate in ${data.family.toUpperCase()} ${data.numQubits} (${gateBreakdown}) is dispatched as its own pass over the state vector.`,
    },
    {
      key: 'wipe',
      wipe: '50',
      title: `Merge up to K = ${data.maxQubits}`,
      badge: `strategy ${data.strategy}`,
      copy: `The ${data.strategy} pass groups ops touching at most ${data.maxQubits} qubits into dense matrix ops. The wipe compares both layers on the same op axis.`,
    },
    {
      key: 'fused',
      wipe: '100',
      title: 'After fusion',
      badge: formatFusionCounts(data),
      copy: `${data.eliminatedOps} passes eliminated (${data.reductionPct}% fewer ops). Each tick in the fused layer is one multi-qubit matrix op executed in a single sweep.`,
    },
  ];
}
