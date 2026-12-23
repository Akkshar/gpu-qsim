// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SCENE2_QUBITS, gateStride, gatePairs } from '../src/ui/story/gate-pairs.js';

const EXPECTED_PAIRS_4Q = [
  // k = 0, stride = 1 (LSB)
  [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11], [12, 13], [14, 15]],
  // k = 1, stride = 2
  [[0, 2], [1, 3], [4, 6], [5, 7], [8, 10], [9, 11], [12, 14], [13, 15]],
  // k = 2, stride = 4
  [[0, 4], [1, 5], [2, 6], [3, 7], [8, 12], [9, 13], [10, 14], [11, 15]],
  // k = 3, stride = 8 (MSB)
  [[0, 8], [1, 9], [2, 10], [3, 11], [4, 12], [5, 13], [6, 14], [7, 15]],
];

test('scene 2 uses a 16-amplitude (n = 4) state vector', () => {
  assert.equal(SCENE2_QUBITS, 4);
  assert.equal(2 ** SCENE2_QUBITS, 16);
});

test('gateStride returns 2^k and validates its argument', () => {
  assert.deepEqual([0, 1, 2, 3].map(gateStride), [1, 2, 4, 8]);
  assert.throws(() => gateStride(-1), RangeError);
  assert.throws(() => gateStride(1.5), RangeError);
});

test('gatePairs matches LSB-first qubit convention for n = 4, k = 0..3', () => {
  for (let k = 0; k < SCENE2_QUBITS; k++) {
    const pairs = gatePairs(SCENE2_QUBITS, k);
    const stride = gateStride(k);
    assert.deepEqual(pairs, EXPECTED_PAIRS_4Q[k], `pairs mismatch for k = ${k}`);

    const seen = new Set();
    for (const [lo, hi] of pairs) {
      assert.equal(hi - lo, stride);
      assert.equal(lo ^ hi, stride);
      assert.equal((lo >> k) & 1, 0);
      assert.equal((hi >> k) & 1, 1);
      seen.add(lo);
      seen.add(hi);
    }
    assert.equal(seen.size, 2 ** SCENE2_QUBITS);
  }
});

test('gatePairs rejects out-of-range arguments', () => {
  assert.throws(() => gatePairs(0, 0), RangeError);
  assert.throws(() => gatePairs(4, -1), RangeError);
  assert.throws(() => gatePairs(4, 4), RangeError);
  assert.throws(() => gatePairs(4, 0.5), RangeError);
});
