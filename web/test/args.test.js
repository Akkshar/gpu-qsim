// @ts-check
// Strict numeric arguments, no overlapping runs and run() abort, on the CPU engine and the shared
// helpers. The WebGPU engine uses the same helpers (see web/test/gpu/webgpu.test.js).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { createCpuEngine } from '../src/engine/cpu.js';
import { MAX_SEED, MAX_SHOTS, createBusyGuard } from '../src/engine/args.js';
import { op, qftOps } from './circuits.js';

const engine = createCpuEngine();
const bell = { numQubits: 2, ops: [op('h', [0]), op('cx', [1], [0])] };
const BAD_INTEGERS = [-1, 1.5, NaN, Infinity, -Infinity, '3', null, {}];

test('run() rejects a bad shots with a RangeError', async () => {
  for (const shots of [...BAD_INTEGERS, MAX_SHOTS + 1])
    await assert.rejects(engine.run(bell, { shots: /** @type {any} */ (shots) }), RangeError, `shots ${shots}`);
  await engine.run(bell, { shots: 0 });
  await engine.run(bell, { shots: 10, seed: 1 });
});

test('run() rejects a bad seed with a RangeError', async () => {
  for (const seed of [...BAD_INTEGERS, MAX_SEED + 1])
    await assert.rejects(engine.run(bell, { shots: 4, seed: /** @type {any} */ (seed) }), RangeError, `seed ${seed}`);
  await engine.run(bell, { shots: 4, seed: 0 });
  await engine.run(bell, { shots: 4, seed: MAX_SEED });
});

test('run() and benchmark() reject a bad qubit count with a RangeError', async () => {
  for (const numQubits of [-1, 1.5, NaN, Infinity, 17, '2']) {
    const circuit = /** @type {any} */ ({ numQubits, ops: [] });
    await assert.rejects(engine.run(circuit), RangeError, `run ${numQubits}`);
    await assert.rejects(engine.benchmark(circuit), RangeError, `benchmark ${numQubits}`);
  }
});

test('benchmark() rejects a bad reps and warmup with a RangeError', async () => {
  for (const reps of [...BAD_INTEGERS, 0, 51])
    await assert.rejects(engine.benchmark(bell, { reps: /** @type {any} */ (reps) }), RangeError, `reps ${reps}`);
  for (const warmup of [...BAD_INTEGERS, 6])
    await assert.rejects(engine.benchmark(bell, { warmup: /** @type {any} */ (warmup) }), RangeError, `warmup ${warmup}`);
});

test('a second call while one is in flight rejects and does no work', async () => {
  const first = engine.benchmark({ numQubits: 8, ops: qftOps(8) }, { reps: 3 });
  await assert.rejects(engine.run(bell), /busy/);
  await assert.rejects(engine.benchmark(bell), /busy/);
  const done = await first;
  assert.equal(done.reps, 3);
  // The engine is free again, also after a call that failed.
  await assert.rejects(engine.run(bell, { shots: -1 }), RangeError);
  assert.equal((await engine.run(bell)).numQubits, 2);
});

test('the busy guard frees the engine when the body throws', async () => {
  const exclusive = createBusyGuard();
  await assert.rejects(exclusive(async () => { throw new Error('boom'); }), /boom/);
  assert.equal(await exclusive(async () => 7), 7);
});

test('run() rejects with an AbortError when the signal is aborted', async () => {
  await assert.rejects(engine.run(bell, { signal: AbortSignal.abort() }), { name: 'AbortError' });
  const controller = new AbortController();
  const p = engine.run({ numQubits: 14, ops: qftOps(14) }, { signal: controller.signal });
  controller.abort();
  await assert.rejects(p, { name: 'AbortError' });
  assert.equal((await engine.run(bell)).numQubits, 2);
});

test('options are read field by field, not copied from the caller', async () => {
  const opts = { shots: 5, seed: 3, get extra() { throw new Error('read an unknown field'); } };
  const r = await engine.run(bell, opts);
  assert.equal(Object.values(r.counts ?? {}).reduce((a, b) => a + b, 0), 5);
});

test('nothing under web/src/ui passes testMaxQubits', () => {
  const root = new URL('../src/ui/', import.meta.url);
  /** @param {URL} dir @returns {URL[]} */
  const files = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
    e.isDirectory() ? files(new URL(`${e.name}/`, dir)) : [new URL(e.name, dir)]);
  for (const file of files(root))
    assert.ok(!readFileSync(file, 'utf8').includes('testMaxQubits'), `${file.pathname} mentions testMaxQubits`);
});
