// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BENCH_FAMILIES, CUDA_REFERENCE, pairReference, referenceTimes } from '../src/engine/api.js';
import {
  MAX_ADAPTER_LEN,
  MAX_DATE_LEN,
  MEASUREMENTS_KEY,
  readMeasurements,
  saveMeasurement,
  validateMeasurement,
} from '../src/ui/measurements.js';
import {
  buildBenchmarksSceneData,
  buildBenchmarksSteps,
  defaultSizeForFamily,
  logBarFraction,
  logMsDomain,
} from '../src/ui/story/benchmarks-scene.js';

/** @param {Record<string, string>} [initial] */
function makeStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    /** @param {string} k */
    getItem(k) { return map.has(k) ? /** @type {string} */ (map.get(k)) : null; },
    /** @param {string} k @param {string} v */
    setItem(k, v) { map.set(k, String(v)); },
    raw() { return map.get(MEASUREMENTS_KEY); },
  };
}

const VALID_SAMPLE = {
  family: /** @type {const} */ ('qft'),
  n: 16,
  fuse: 0,
  medianMs: 2.5,
  reps: 5,
  adapter: 'Test WebGPU Adapter',
  date: '2026-12-24',
};

test('measurements save, read, and deduplicate by (family, n, fuse)', () => {
  const storage = makeStorage();
  assert.equal(saveMeasurement(VALID_SAMPLE, storage), true);
  assert.equal(saveMeasurement({ ...VALID_SAMPLE, medianMs: 3.0 }, storage), true);
  assert.equal(saveMeasurement({ ...VALID_SAMPLE, fuse: CUDA_REFERENCE.meta.fuse, medianMs: 1.9 }, storage), true);

  const list = readMeasurements(storage);
  assert.equal(list.length, 2);
  assert.equal(list.find((m) => m.fuse === 0)?.medianMs, 3.0);
  assert.equal(list.find((m) => m.fuse === CUDA_REFERENCE.meta.fuse)?.medianMs, 1.9);
});

test('measurements ignore malformed, tampered, and throwing storage data', () => {
  assert.deepEqual(readMeasurements(makeStorage()), []);
  assert.deepEqual(readMeasurements(makeStorage({ [MEASUREMENTS_KEY]: '{not json' })), []);
  assert.deepEqual(readMeasurements(makeStorage({ [MEASUREMENTS_KEY]: '{"a":1}' })), []);
  assert.deepEqual(readMeasurements(makeStorage({ [MEASUREMENTS_KEY]: `"${'x'.repeat(70_000)}"` })), []);

  const throwing = {
    getItem() { throw new Error('blocked'); },
    setItem() { throw new Error('blocked'); },
  };
  assert.deepEqual(readMeasurements(throwing), []);
  assert.equal(saveMeasurement(VALID_SAMPLE, throwing), false);

  const mixed = [
    null,
    [],
    { ...VALID_SAMPLE, family: 'unknown' },
    { ...VALID_SAMPLE, n: 15 },
    { ...VALID_SAMPLE, n: 16.5 },
    { ...VALID_SAMPLE, fuse: -1 },
    { ...VALID_SAMPLE, fuse: 99 },
    { ...VALID_SAMPLE, medianMs: 0 },
    { ...VALID_SAMPLE, medianMs: -2 },
    { ...VALID_SAMPLE, medianMs: '2.5' },
    { ...VALID_SAMPLE, reps: 0 },
    { ...VALID_SAMPLE, reps: 999 },
    { ...VALID_SAMPLE, adapter: '' },
    { ...VALID_SAMPLE, adapter: 'a'.repeat(MAX_ADAPTER_LEN + 1) },
    { ...VALID_SAMPLE, adapter: 'bad\nadapter' },
    { ...VALID_SAMPLE, date: 'd'.repeat(MAX_DATE_LEN + 1) },
    { ...VALID_SAMPLE, date: 'bad\tdate' },
    VALID_SAMPLE,
  ];
  const filtered = readMeasurements(makeStorage({ [MEASUREMENTS_KEY]: JSON.stringify(mixed) }));
  assert.deepEqual(filtered, [VALID_SAMPLE]);
  assert.equal(validateMeasurement({ ...VALID_SAMPLE, medianMs: Infinity }), null);
  assert.equal(validateMeasurement({ ...VALID_SAMPLE, medianMs: NaN }), null);
});

test('scene 4 with no measurements shows CUDA reference bars only', () => {
  const data = buildBenchmarksSceneData([]);
  assert.equal(data.hasMeasurements, false);
  assert.equal(data.groups.length, BENCH_FAMILIES.length);
  for (const group of data.groups) {
    assert.equal(group.n, defaultSizeForFamily(group.family));
    assert.deepEqual(group.bars.map((b) => b.kind), ['qsim', 'qsim-fused']);
    assert.equal(group.unmatched.length, 0);
  }
  assert.ok(data.referenceLine.includes(CUDA_REFERENCE.meta.gpu));
  assert.ok(data.referenceLine.includes(CUDA_REFERENCE.meta.precision));
  assert.ok(data.referenceLine.includes(String(CUDA_REFERENCE.meta.rounds)));
  assert.ok(data.referenceLine.includes(CUDA_REFERENCE.meta.date));
  assert.match(data.overheadLine, /hardware, browser and API overhead/i);
  assert.match(data.ratioNote, /above 1 means WebGPU took longer/i);

  const steps = buildBenchmarksSteps(data);
  const allCopy = steps.map((s) => `${s.title} ${s.copy}`).join(' ');
  assert.doesNotMatch(allCopy, /\b(faster|slower)\b/i);
});

test('scene 4 pairs measurements via pairReference and keeps off-K unmatched', () => {
  const k = CUDA_REFERENCE.meta.fuse;
  const offK = k === 3 ? 2 : 3;
  const qftTimes = referenceTimes('qft', 16);
  assert.ok(qftTimes);

  const measurements = [
    { ...VALID_SAMPLE, fuse: 0, medianMs: 2.0 },
    { ...VALID_SAMPLE, fuse: k, medianMs: 1.5 },
    { ...VALID_SAMPLE, fuse: offK, medianMs: 1.8 },
  ];
  const data = buildBenchmarksSceneData(measurements);
  assert.equal(data.hasMeasurements, true);
  assert.equal(data.groups.length, 1);

  const group = data.groups[0];
  const webBars = group.bars.filter((b) => b.kind === 'webgpu');
  assert.equal(webBars.length, 2);

  const unfusedPair = pairReference('qft', { numQubits: 16, medianMs: 2.0, fusion: null });
  const fusedPair = pairReference('qft', { numQubits: 16, medianMs: 1.5, fusion: { maxQubits: k } });
  const offPair = pairReference('qft', { numQubits: 16, medianMs: 1.8, fusion: { maxQubits: offK } });
  assert.equal(unfusedPair.backend, 'qsim');
  assert.equal(fusedPair.backend, 'qsim-fused');
  assert.equal(offPair.backend, null);

  assert.equal(webBars.find((b) => b.fuse === null)?.ratio, unfusedPair.ratio);
  assert.equal(webBars.find((b) => b.fuse === k)?.ratio, fusedPair.ratio);
  assert.deepEqual(group.unmatched, [{ fuse: offK, ms: 1.8, reason: offPair.reason }]);

  const domain = logMsDomain([0.2, 50]);
  assert.equal(domain.lo, 0.1);
  assert.equal(domain.hi, 100);
  assert.ok(logBarFraction(0.1, domain) < logBarFraction(1, domain));
  assert.ok(logBarFraction(1, domain) < logBarFraction(100, domain));
});
