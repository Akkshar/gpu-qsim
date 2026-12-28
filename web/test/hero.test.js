// @ts-check
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createCpuEngine } from '../src/engine/cpu.js';
import {
  backendLabel,
  buildBasisCircuit,
  buildHeroCircuit,
  createHeroRunner,
  formatCircuitReadout,
  formatMeasureReadout,
  opsToFieldGates,
} from '../src/ui/hero-circuits.js';
import { packColumns } from '../src/field/backdrop.js';

test('hero circuits run on the CPU engine and match expected probabilities', async () => {
  const engine = createCpuEngine();
  const n = 4;

  const qft = buildHeroCircuit('qft', n);
  const qftRes = await engine.run(qft, { readback: true, amplitudes: true });
  assert.ok(qftRes.probabilities && qftRes.amplitudes);
  for (const p of qftRes.probabilities) assert.ok(Math.abs(p - 1 / 2 ** n) < 1e-5);

  const sup = buildHeroCircuit('super', n);
  const supRes = await engine.run(sup, { readback: true, amplitudes: true });
  assert.ok(supRes.probabilities && supRes.amplitudes);
  for (const p of supRes.probabilities) assert.ok(Math.abs(p - 1 / 2 ** n) < 1e-5);

  const ghz = buildHeroCircuit('ghz', n);
  const ghzRes = await engine.run(ghz, { readback: true, amplitudes: true });
  assert.ok(ghzRes.probabilities);
  assert.ok(Math.abs(ghzRes.probabilities[0] - 0.5) < 1e-5);
  assert.ok(Math.abs(ghzRes.probabilities[2 ** n - 1] - 0.5) < 1e-5);

  let s = 0.25;
  const rnd = buildHeroCircuit('random', n, () => (s = (s + 0.13) % 1));
  const rndRes = await engine.run(rnd, { readback: true, amplitudes: true });
  assert.ok(rndRes.amplitudes);
  assert.equal(rnd.ops.length, 8 * n + 4 * (Math.floor(n / 2) + Math.floor((n - 1) / 2)));
});

test('opsToFieldGates produces valid backdrop gates with angles in radians', () => {
  for (const id of /** @type {const} */ (['qft', 'super', 'ghz', 'random'])) {
    const c = buildHeroCircuit(id, 5, () => 0.3);
    const gates = opsToFieldGates(c.ops);
    assert.equal(gates.length, c.ops.length);
    const { gateCols } = packColumns(gates, 5);
    assert.equal(gateCols.length, c.ops.length);
  }
  const [cp] = opsToFieldGates([{ gate: 'cp', targets: [2], controls: [0], params: [Math.PI / 2] }]);
  assert.deepEqual(cp, { t: 'p', k: 2, c: 0, a: Math.PI / 2 });
});

test('rapid circuit presses drop stale runs so only the latest commits', async () => {
  const engine = createCpuEngine();
  /** @type {import('../src/ui/hero-circuits.js').HeroCommit[]} */
  const commits = [];
  /** @type {unknown[]} */
  const errors = [];
  const runner = createHeroRunner({
    async runCircuit(circuit, opts) {
      const result = await engine.run(circuit, opts);
      return { result, info: engine.info };
    },
    getNumQubits: () => 4,
    onCommit: (c) => commits.push(c),
    onError: (e) => errors.push(e),
  });

  await Promise.all([
    runner.enqueue({ kind: 'circuit', id: 'qft' }),
    runner.enqueue({ kind: 'circuit', id: 'super' }),
    runner.enqueue({ kind: 'circuit', id: 'ghz' }),
  ]);

  assert.equal(errors.length, 0);
  assert.equal(commits.length, 1);
  assert.equal(commits[0].kind, 'circuit');
  assert.equal(commits[0].id, 'ghz');
});

test('measuring twice gives the same outcome with probability 1, and errors do not break buttons', async () => {
  const engine = createCpuEngine();
  /** @type {import('../src/ui/hero-circuits.js').HeroCommit[]} */
  const commits = [];
  /** @type {unknown[]} */
  const errors = [];
  let failNext = false;
  const runner = createHeroRunner({
    async runCircuit(circuit, opts) {
      if (failNext) {
        failNext = false;
        throw new Error('simulated failure');
      }
      const result = await engine.run(circuit, opts);
      return { result, info: engine.info };
    },
    getNumQubits: () => 4,
    seed: () => 42,
    onCommit: (c) => commits.push(c),
    onError: (e) => errors.push(e),
  });

  await runner.enqueue({ kind: 'circuit', id: 'ghz' });
  await runner.enqueue({ kind: 'measure' });
  await runner.enqueue({ kind: 'measure' });
  assert.equal(commits.length, 3);
  const first = commits[1];
  const second = commits[2];
  assert.equal(first.kind, 'measure');
  assert.equal(second.kind, 'measure');
  assert.equal(second.outcomeIndex, first.outcomeIndex);
  assert.equal(second.probability, 1);
  assert.equal(second.repeated, true);
  assert.equal(second.gates.at(-1)?.t, 'm');
  assert.equal(second.gates.at(-1)?.k, first.outcomeIndex);

  failNext = true;
  await runner.enqueue({ kind: 'circuit', id: 'super' });
  assert.equal(errors.length, 1);
  await runner.enqueue({ kind: 'circuit', id: 'super' });
  assert.equal(commits.length, 4);
  assert.equal(commits[3].id, 'super');
});

test('basis circuit and readout helpers format cleanly', () => {
  assert.equal(buildBasisCircuit(4, 0).ops.length, 0);
  assert.deepEqual(buildBasisCircuit(4, 0b1010).ops.map((o) => o.targets[0]), [1, 3]);
  assert.equal(backendLabel({ backend: 'webgpu', adapter: '', maxQubits: 24, defaultMaxQubits: 24, optInMaxQubits: 28, stateBytes: () => 0, lost: false, maxReadbackQubits: 20, maxTopQubits: 24, maxSamplingQubits: 24, gpuTimestamps: false }, false), 'WebGPU');
  assert.match(formatCircuitReadout({ id: 'ghz', numQubits: 17, gateCount: 17, totalMs: 2.34, backend: 'WebGPU' }), /17 gates.*17 qubits.*131,072 amplitudes.*WebGPU/);
  assert.match(formatMeasureReadout({ index: 5, numQubits: 4, probability: 0.5, gateCount: 4, totalMs: 1.2, backend: 'CPU (?cpu)', repeated: false }), /0101.*50\.00%.*CPU \(\?cpu\)/);
});
