// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CUDA_REFERENCE, benchmarkQasm, parseQasm, previewFusion } from '../src/engine/api.js';
import {
  SCENE3_FAMILY,
  SCENE3_QUBITS,
  buildFusionSceneData,
  buildFusionSteps,
  formatFusionCounts,
} from '../src/ui/story/fusion-scene.js';

test('scene 3 uses QFT 16 with M4 fusion settings', () => {
  assert.equal(SCENE3_FAMILY, 'qft');
  assert.equal(SCENE3_QUBITS, 16);
});

test('buildFusionSceneData matches previewFusion opsIn, opsOut, K and strategy', () => {
  const parsed = parseQasm(benchmarkQasm('qft', 16));
  assert.deepEqual(parsed.errors, []);
  assert.ok(parsed.circuit);

  const expected = previewFusion(parsed.circuit, CUDA_REFERENCE.meta.fuse);
  assert.ok(expected.fusion);

  const data = buildFusionSceneData();
  assert.equal(data.numQubits, 16);
  assert.equal(data.maxQubits, expected.fusion.maxQubits);
  assert.equal(data.strategy, CUDA_REFERENCE.meta.fuseMode);
  assert.equal(data.opsIn, expected.fusion.opsIn);
  assert.equal(data.opsOut, expected.fusion.opsOut);
  assert.equal(data.eliminatedOps, expected.fusion.opsIn - expected.fusion.opsOut);
  assert.equal(data.unfusedOps.length, expected.fusion.opsIn);
  assert.equal(data.fusedOps.length, expected.fusion.opsOut);
  assert.ok(Number.isFinite(data.fusionMs) && data.fusionMs >= 0);

  for (const op of data.unfusedOps) {
    assert.ok(Number.isInteger(op.width) && op.width >= 1 && op.width <= data.numQubits);
  }
  for (const op of data.fusedOps) {
    assert.ok(Number.isInteger(op.width) && op.width >= 1 && op.width <= data.maxQubits);
  }

  const unfusedSum = Object.values(data.unfusedGateCounts).reduce((a, b) => a + b, 0);
  const fusedSum = Object.values(data.fusedGateCounts).reduce((a, b) => a + b, 0);
  assert.equal(unfusedSum, data.opsIn);
  assert.equal(fusedSum, data.opsOut);
});

test('formatFusionCounts and buildFusionSteps report exact FusionInfo counts', () => {
  const data = buildFusionSceneData();
  const formatted = formatFusionCounts(data);
  assert.equal(formatted, `${data.opsIn} → ${data.opsOut} ops`);

  const steps = buildFusionSteps(data);
  assert.equal(steps.length, 3);
  assert.deepEqual(steps.map((s) => s.wipe), ['0', '50', '100']);
  assert.equal(steps[0].badge, `${data.opsIn} ops`);
  assert.equal(steps[1].badge, `strategy ${data.strategy}`);
  assert.equal(steps[2].badge, formatted);
});
