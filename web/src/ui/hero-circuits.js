// @ts-check
// Pure circuit builders, gate mapping, readout formatting, and latest-wins runner for the v5 hero.
// No DOM and no WebGL, so `node --test` can exercise every path directly.

import { formatHistProb, formatMs, indexToBitstring } from './format.js';

/** @typedef {import('../engine/api.js').Circuit} Circuit */
/** @typedef {import('../engine/api.js').Op} Op */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('../engine/api.js').RunResult} RunResult */
/** @typedef {import('../field/backdrop.js').Gate} FieldGate */
/** @typedef {'qft' | 'super' | 'ghz' | 'random'} CircuitId */

const QFT_BASIS_INPUT = 2081;
const RANDOM_LAYERS = 8;

/** Human-readable descriptions matching the v5 prototype. @type {Record<CircuitId, string>} */
export const CIRCUIT_LABELS = Object.freeze({
  qft: `Fourier transform of |${QFT_BASIS_INPUT}⟩`,
  super: 'Hadamard on every qubit',
  ghz: 'GHZ state',
  random: `Random circuit (${RANDOM_LAYERS} layers)`,
});

/** Build one of the four hero circuits from |0…0⟩.
 *  @param {CircuitId} id @param {number} n @param {() => number} [rand] @returns {Circuit} */
export function buildHeroCircuit(id, n, rand = Math.random) {
  /** @type {Op[]} */
  const ops = [];
  if (id === 'qft') {
    for (let k = 0; k < n; k++) {
      if ((QFT_BASIS_INPUT >> k) & 1) ops.push({ gate: 'x', targets: [k], controls: [], params: [] });
    }
    for (let k = n - 1; k >= 0; k--) {
      ops.push({ gate: 'h', targets: [k], controls: [], params: [] });
      for (let j = k - 1; j >= 0; j--) {
        ops.push({ gate: 'cp', targets: [k], controls: [j], params: [Math.PI / 2 ** (k - j)] });
      }
    }
    for (let i = 0; i < (n >> 1); i++) {
      ops.push({ gate: 'swap', targets: [i, n - 1 - i], controls: [], params: [] });
    }
  } else if (id === 'super') {
    for (let k = 0; k < n; k++) ops.push({ gate: 'h', targets: [k], controls: [], params: [] });
  } else if (id === 'ghz') {
    if (n > 0) ops.push({ gate: 'h', targets: [0], controls: [], params: [] });
    for (let k = 1; k < n; k++) ops.push({ gate: 'cx', targets: [k], controls: [k - 1], params: [] });
  } else if (id === 'random') {
    for (let layer = 0; layer < RANDOM_LAYERS; layer++) {
      for (let k = 0; k < n; k++) {
        ops.push({
          gate: 'u3',
          targets: [k],
          controls: [],
          params: [rand() * Math.PI, rand() * Math.PI * 2, rand() * Math.PI * 2],
        });
      }
      for (let k = layer & 1; k + 1 < n; k += 2) {
        ops.push({ gate: 'cz', targets: [k + 1], controls: [k], params: [] });
      }
    }
  } else {
    throw new RangeError(`unknown circuit '${id}'`);
  }
  return { numQubits: n, ops };
}

/** Build the basis-state preparation circuit for |index⟩ (used when re-measuring a collapsed state).
 *  @param {number} n @param {number} index @returns {Circuit} */
export function buildBasisCircuit(n, index) {
  /** @type {Op[]} */
  const ops = [];
  for (let k = 0; k < n; k++) {
    if ((index >> k) & 1) ops.push({ gate: 'x', targets: [k], controls: [], params: [] });
  }
  return { numQubits: n, ops };
}

/** Convert engine ops to the compact gate list expected by `field/backdrop.js` (angles in radians).
 *  @param {Op[]} ops @returns {FieldGate[]} */
export function opsToFieldGates(ops) {
  return ops.map((op) => {
    if (op.gate === 'h') return { t: 'h', k: op.targets[0], c: -1 };
    if (op.gate === 'x') return { t: 'x', k: op.targets[0], c: -1 };
    if (op.gate === 'cx') return { t: 'x', k: op.targets[0], c: op.controls[0] };
    if (op.gate === 'cp') return { t: 'p', k: op.targets[0], c: op.controls[0], a: op.params[0] };
    if (op.gate === 'cz') return { t: 'p', k: op.targets[0], c: op.controls[0], a: Math.PI };
    if (op.gate === 'swap') return { t: 's', k: op.targets[0], c: op.targets[1] };
    return { t: 'r', k: op.targets[0], c: op.controls[0] ?? -1 };
  });
}

/** Label the active engine backend honestly from `engine.info`.
 *  @param {EngineInfo} info @param {boolean} forceCpu @returns {string} */
export function backendLabel(info, forceCpu) {
  if (info.backend === 'webgpu') return 'WebGPU';
  return forceCpu ? 'CPU (?cpu)' : 'CPU fallback';
}

/** Format the readout for a circuit run.
 *  @param {{ id: CircuitId, numQubits: number, gateCount: number, totalMs: number, backend: string }} s
 *  @returns {string} */
export function formatCircuitReadout(s) {
  const amps = (2 ** s.numQubits).toLocaleString('en');
  return `${CIRCUIT_LABELS[s.id]}. ${s.gateCount} gates on ${s.numQubits} qubits (${amps} amplitudes) in ${formatMs(s.totalMs)} on ${s.backend}.`;
}

/** Format the readout for a single-shot measurement.
 *  @param {{ index: number, numQubits: number, probability: number, gateCount: number, totalMs: number, backend: string, repeated: boolean }} s
 *  @returns {string} */
export function formatMeasureReadout(s) {
  const bits = indexToBitstring(s.index, s.numQubits);
  const prob = formatHistProb(s.probability);
  const tail = s.repeated ? 'state stays collapsed' : 'all other amplitudes are now zero';
  const again = s.repeated ? ' again' : '';
  return `Measured ${bits}${again}. Probability was ${prob}; ${tail}. ${s.gateCount} gates, ${formatMs(s.totalMs)} on ${s.backend}.`;
}

/** Draw a random u32 seed for `shots: 1`. @returns {number} */
export function randomSeed() {
  const buf = new Uint32Array(1);
  crypto.getRandomValues(buf);
  return buf[0];
}

/** @typedef {{ kind: 'circuit', id: CircuitId } | { kind: 'measure' }} HeroAction */
/** @typedef {{
 *    kind: 'circuit', id: CircuitId, circuit: Circuit, gates: FieldGate[],
 *    amplitudes: Float32Array, result: RunResult, info: EngineInfo
 *  } | {
 *    kind: 'measure', id: CircuitId, circuit: Circuit, gates: FieldGate[],
 *    outcomeIndex: number, probability: number, repeated: boolean, result: RunResult, info: EngineInfo
 *  }} HeroCommit */

/** Single-flight runner that coalesces rapid button presses so the cube, wires and readout always
 *  commit atomically from the same completed run. A circuit press supersedes any earlier queued
 *  action; a Measure press waits behind a preceding circuit press so it measures that circuit.
 *  @param {{
 *    runCircuit: (circuit: Circuit, opts: { shots?: number, seed?: number, readback: boolean, amplitudes: boolean }) => Promise<{ result: RunResult, info: EngineInfo }>,
 *    onCommit: (commit: HeroCommit) => void,
 *    onError: (err: unknown, action: HeroAction) => void,
 *    getNumQubits: () => number | Promise<number>,
 *    seed?: () => number,
 *    rand?: () => number,
 *  }} deps */
export function createHeroRunner(deps) {
  const getSeed = deps.seed ?? randomSeed;
  const rand = deps.rand ?? Math.random;
  /** @type {HeroAction[]} */
  let queue = [];
  /** @type {Promise<void> | null} */
  let draining = null;
  /** @type {{ id: CircuitId, circuit: Circuit, gates: FieldGate[] } | null} */
  let active = null;
  /** @type {number | null} */
  let measuredIndex = null;

  /** @param {HeroAction} action */
  async function execute(action) {
    if (action.kind === 'circuit') {
      const n = await deps.getNumQubits();
      const circuit = buildHeroCircuit(action.id, n, rand);
      const gates = opsToFieldGates(circuit.ops);
      const { result, info } = await deps.runCircuit(circuit, { readback: true, amplitudes: true });
      if (!result.amplitudes) throw new Error(`Engine returned no amplitudes for ${n} qubits.`);
      // If a newer circuit press arrived while this ran, drop this stale result completely.
      if (queue.some((a) => a.kind === 'circuit')) return;
      active = { id: action.id, circuit, gates };
      measuredIndex = null;
      deps.onCommit({ kind: 'circuit', id: action.id, circuit, gates, amplitudes: result.amplitudes, result, info });
      return;
    }

    // Measure: if nothing has committed yet, run the default QFT first so Measure always works.
    if (!active) {
      await execute({ kind: 'circuit', id: 'qft' });
      if (!active || queue.some((a) => a.kind === 'circuit')) return;
    }
    const target = active;
    const repeated = measuredIndex !== null;
    const circuit = repeated
      ? buildBasisCircuit(target.circuit.numQubits, /** @type {number} */ (measuredIndex))
      : target.circuit;
    const { result, info } = await deps.runCircuit(circuit, {
      shots: 1,
      seed: getSeed(),
      readback: true,
      amplitudes: false,
    });
    if (queue.some((a) => a.kind === 'circuit')) return;
    const keys = result.counts ? Object.keys(result.counts) : [];
    if (keys.length === 0) throw new Error('Measurement returned no outcome.');
    const outcomeIndex = Number.parseInt(keys[0], 2);
    const probability = result.probabilities ? result.probabilities[outcomeIndex] : NaN;
    const gates = [...target.gates, { t: 'm', k: outcomeIndex, c: -1 }];
    measuredIndex = outcomeIndex;
    deps.onCommit({
      kind: 'measure',
      id: target.id,
      circuit,
      gates,
      outcomeIndex,
      probability,
      repeated,
      result,
      info,
    });
  }

  function drain() {
    if (draining) return draining;
    draining = (async () => {
      try {
        while (queue.length > 0) {
          const next = /** @type {HeroAction} */ (queue.shift());
          try {
            await execute(next);
          } catch (err) {
            // Still report the error unless a newer circuit press already replaced it.
            if (!queue.some((a) => a.kind === 'circuit')) deps.onError(err, next);
          }
        }
      } finally {
        draining = null;
      }
    })();
    return draining;
  }

  return {
    /** @param {HeroAction} action */
    enqueue(action) {
      if (action.kind === 'circuit') {
        queue = [action];
      } else {
        const last = queue[queue.length - 1];
        if (!last || last.kind !== 'measure') queue.push(action);
      }
      return drain();
    },
    get busy() {
      return draining !== null;
    },
  };
}
