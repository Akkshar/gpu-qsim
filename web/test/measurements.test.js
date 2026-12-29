// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CUDA_REFERENCE } from '../src/engine/api.js';
import {
  MAX_ADAPTER_LEN,
  MAX_DATE_LEN,
  MEASUREMENTS_KEY,
  readMeasurements,
  saveMeasurement,
  validateMeasurement,
} from '../src/ui/measurements.js';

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
