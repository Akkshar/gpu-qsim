// @ts-check
// The plan of the GPU top-state reduction (no GPU needed): how many passes, and how much is read back.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { topReductionPlan, TOP_READBACK_MAX_BYTES } from '../src/engine/webgpu.js';
import { gpuLimits } from '../src/engine/limits.js';

test('the candidates read back stay under the bound for every n up to 30', () => {
  assert.equal(TOP_READBACK_MAX_BYTES, 4096 * 8 + 32 * 8);
  for (let n = 0; n <= 30; n++) {
    const { passes, readbackEntries } = topReductionPlan(n);
    assert.ok(readbackEntries * 8 + 32 * 8 <= TOP_READBACK_MAX_BYTES, `n = ${n}`);
    assert.equal(passes[0].count, 2 ** n);
    passes.forEach((p, i) => {
      assert.equal(p.groups, Math.ceil(p.count / 4096));
      if (i > 0) assert.equal(p.count, passes[i - 1].groups * 32);
    });
  }
});

test('28 qubits takes three passes and reads back 128 candidates', () => {
  const { passes, readbackEntries } = topReductionPlan(28);
  assert.deepEqual(passes.map((p) => p.count), [2 ** 28, 2 ** 21, 16384]);
  assert.equal(readbackEntries, 128);
});

test('a small chunk takes several passes; a bad chunk throws', () => {
  const { passes, readbackEntries } = topReductionPlan(12, 64);
  assert.deepEqual(passes.map((p) => p.count), [4096, 2048, 1024, 512, 256, 128]);
  assert.equal(readbackEntries, 64);
  assert.throws(() => topReductionPlan(12, 32), /at least 64/);
  assert.throws(() => topReductionPlan(12, 100), /multiple of 32/);
});

test('gpuLimits: top states and sampling up to maxQubits, readback up to 20 or the lowered limit', () => {
  assert.deepEqual(gpuLimits(24),
    { maxQubits: 24, maxReadbackQubits: 20, maxTopQubits: 24, maxSamplingQubits: 24 });
  assert.deepEqual(gpuLimits(24, 4),
    { maxQubits: 24, maxReadbackQubits: 4, maxTopQubits: 24, maxSamplingQubits: 24 });
  assert.deepEqual(gpuLimits(16, 30),
    { maxQubits: 16, maxReadbackQubits: 16, maxTopQubits: 16, maxSamplingQubits: 16 });
});
