// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MAX_FIELD_QUBITS, axisBits, positionOf, partnerOf, phaseColour, PHASE_STOPS, maxProbability } from '../src/field/layout.js';
import { createSequencer } from '../src/field/sequencer.js';

test('17 qubits are 64 x 64 x 32 points', () => {
  assert.deepEqual(axisBits(17), { bx: 6, by: 6, bz: 5 });
  for (let n = 0; n <= MAX_FIELD_QUBITS; n++) {
    const { bx, by, bz } = axisBits(n);
    assert.equal(bx + by + bz, n);
  }
  assert.throws(() => axisBits(18), RangeError);
});

test('every index gets its own position, inside -1..1', () => {
  for (const n of [1, 2, 5, 8, 11, 17]) {
    const seen = new Set();
    for (let i = 0; i < 2 ** n; i++) {
      const p = positionOf(i, n);
      for (const c of p) assert.ok(c > -1 && c < 1);
      seen.add(p.join(','));
    }
    assert.equal(seen.size, 2 ** n, `${n} qubits`);
  }
});

test('partners differ in exactly one bit and pair up', () => {
  for (const n of [1, 4, 9, 17]) {
    for (let q = 0; q < n; q++) {
      for (const i of [0, 1, 2 ** n - 1, Math.floor(2 ** n / 3)]) {
        const j = partnerOf(i, q, n);
        const diff = i ^ j;
        assert.equal(diff, 1 << q);
        assert.equal(partnerOf(j, q, n), i);
      }
    }
  }
  assert.throws(() => partnerOf(0, 4, 4), RangeError);
});

test('the four phase colours land on 0, π/2, π and 3π/2', () => {
  const at = (/** @type {number} */ a) => phaseColour(Math.cos(a), Math.sin(a));
  PHASE_STOPS.forEach((stop, k) => assert.deepEqual(at((k * Math.PI) / 2), [...stop]));
  assert.deepEqual(phaseColour(0.3, 0), [...PHASE_STOPS[0]]); // magnitude does not change the colour
  assert.notDeepEqual(at(Math.PI / 4), [...PHASE_STOPS[0]]);
});

test('maxProbability reads the first 2^n amplitudes', () => {
  assert.equal(maxProbability(new Float32Array([0.5, 0, 0, 1, 9, 9, 9, 9]), 1), 1);
});

/** @param {number} ms */
const seqOf = (ms) => createSequencer({ duration: (/** @type {{ kind: string }} */ a) => (a.kind === 'collapse' ? ms : ms / 2) });

test('a new gate during a collapse waits, then applies', () => {
  const seq = seqOf(100);
  /** @type {string[]} */ const started = [];
  const start = (/** @type {{ id: string }} */ a) => started.push(a.id);
  seq.submit({ kind: 'collapse', id: 'collapse' }, start);
  seq.submit({ kind: 'state', id: 'gate1' }, start);
  seq.submit({ kind: 'state', id: 'gate2' }, start);
  assert.deepEqual(started, ['collapse']);
  assert.equal(seq.pending, 2);
  seq.tick(60, start);
  assert.deepEqual(started, ['collapse']);
  seq.tick(60, start); // the collapse is done: gate1 starts
  assert.deepEqual(started, ['collapse', 'gate1']);
  seq.tick(60, start);
  assert.deepEqual(started, ['collapse', 'gate1', 'gate2']); // none dropped
});

test('a state move in flight is replaced at once; zero duration applies immediately', () => {
  const seq = seqOf(100);
  /** @type {string[]} */ const started = [];
  const start = (/** @type {{ id: string }} */ a) => started.push(a.id);
  seq.submit({ kind: 'state', id: 'a' }, start);
  seq.submit({ kind: 'state', id: 'b' }, start);
  assert.deepEqual(started, ['a', 'b']);
  const instant = seqOf(0);
  instant.submit({ kind: 'collapse', id: 'c' }, start);
  instant.submit({ kind: 'state', id: 'd' }, start);
  assert.deepEqual(started, ['a', 'b', 'c', 'd']);
  assert.equal(instant.busy, false);
});
