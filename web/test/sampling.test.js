// @ts-check
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createCpuEngine } from '../src/engine/cpu.js';
import { createRng, sampleCounts } from '../src/engine/random.js';
import { op } from './circuits.js';

const engine = createCpuEngine();
const SHOTS = 10000;
const bell = { numQubits: 2, ops: [op('h', [0]), op('cx', [1], [0])] };
const ghz4 = {
  numQubits: 4, ops: [op('h', [0]), op('cx', [1], [0]), op('cx', [2], [1]), op('cx', [3], [2])],
};

/** Chi-squared statistic of `counts` against a uniform split over `outcomes`.
 *  Every sampled key must be in `outcomes`. */
function chiSquared(/** @type {Record<string, number>} */ counts, /** @type {string[]} */ outcomes) {
  const expected = SHOTS / outcomes.length;
  for (const key of Object.keys(counts)) assert.ok(outcomes.includes(key), `unexpected outcome ${key}`);
  return outcomes.reduce((sum, o) => sum + ((counts[o] ?? 0) - expected) ** 2 / expected, 0);
}

test('the PRNG is deterministic and uniform in [0, 1)', () => {
  const a = createRng(7), b = createRng(7), c = createRng(8);
  const xs = Array.from({ length: 1000 }, a);
  assert.deepEqual(xs, Array.from({ length: 1000 }, b));
  assert.notDeepEqual(xs, Array.from({ length: 1000 }, c));
  assert.ok(xs.every((x) => x >= 0 && x < 1));
  const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
  assert.ok(Math.abs(mean - 0.5) < 0.05, `mean ${mean}`);
});

test('a fixed seed gives the same counts; another seed gives different ones', async () => {
  const a = await engine.run(bell, { shots: SHOTS, seed: 42 });
  const b = await engine.run(bell, { shots: SHOTS, seed: 42 });
  const c = await engine.run(bell, { shots: SHOTS, seed: 43 });
  assert.deepEqual(a.counts, b.counts);
  assert.notDeepEqual(a.counts, c.counts);
});

test('Bell pair: only 00 and 11, chi-squared within bound', async () => {
  const { counts } = await engine.run(bell, { shots: SHOTS, seed: 1 });
  assert.ok(counts);
  assert.equal(Object.values(counts).reduce((s, v) => s + v, 0), SHOTS);
  // 1 degree of freedom: 10.83 is the p = 0.001 point.
  assert.ok(chiSquared(counts, ['00', '11']) < 10.83);
});

test('GHZ-4: only 0000 and 1111, chi-squared within bound', async () => {
  const { counts } = await engine.run(ghz4, { shots: SHOTS, seed: 2 });
  assert.ok(counts);
  assert.ok(chiSquared(counts, ['0000', '1111']) < 10.83);
});

test('bitstrings put qubit 0 on the right', async () => {
  const { counts } = await engine.run({ numQubits: 3, ops: [op('x', [0])] }, { shots: 10, seed: 1 });
  assert.deepEqual(counts, { '001': 10 });
});

test('no shots: counts is null; readback false with shots still samples', async () => {
  assert.equal((await engine.run(bell)).counts, null);
  assert.equal((await engine.run(bell, { shots: 0 })).counts, null);
  const r = await engine.run(bell, { shots: 100, seed: 3, readback: false });
  assert.equal(Object.values(r.counts ?? {}).reduce((s, v) => s + v, 0), 100);
});

test('bad shots and more than 20 qubits are clear errors', async () => {
  await assert.rejects(engine.run(bell, { shots: -1 }), /non-negative integer/);
  await assert.rejects(engine.run(bell, { shots: 1.5 }), /non-negative integer/);
  assert.throws(() => sampleCounts(new Float32Array(1), 21, 5, 1), /at most 20 qubits, got 21/);
  assert.deepEqual(sampleCounts(new Float32Array(1), 21, 0, 1), {}); // no shots, no error
});
