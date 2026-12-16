// @ts-check
// The engine-free exports of api.js: pure host code, no WebGPU call, no engine.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { createCpuEngine } from '../src/engine/cpu.js';
import {
  parseQasm, stateBytes, previewFusion, OPT_IN_QUBITS, MAX_FUSE_QUBITS,
} from '../src/engine/api.js';
import { qftOps, randomCircuit } from './circuits.js';

const engine = createCpuEngine();

test('runs in Node, where navigator.gpu does not exist', () => {
  assert.equal(/** @type {any} */ (globalThis).navigator?.gpu, undefined);
  assert.equal(stateBytes(3), 64);
});

test('OPT_IN_QUBITS is frozen; MAX_FUSE_QUBITS is the fusion limit', () => {
  assert.deepEqual([...OPT_IN_QUBITS], [26, 28]);
  assert.ok(Object.isFrozen(OPT_IN_QUBITS));
  assert.equal(MAX_FUSE_QUBITS, 6);
});

test('stateBytes matches info.stateBytes and rejects bad sizes', () => {
  for (const n of [0, 1, 20, 24, 28]) assert.equal(stateBytes(n), engine.info.stateBytes(n));
  assert.equal(stateBytes(28), 2 ** 31);
  assert.throws(() => stateBytes(-1), RangeError);
  assert.throws(() => stateBytes(1.5), RangeError);
});

test('parseQasm equals engine.parse on the examples and on errors', () => {
  const dir = new URL('../../examples/', import.meta.url);
  const files = readdirSync(dir).filter((f) => f.endsWith('.qasm'));
  assert.ok(files.length > 0);
  for (const f of files) {
    const text = readFileSync(new URL(f, dir), 'utf8');
    assert.deepEqual(parseQasm(text), engine.parse(text), f);
  }
  const bad = 'OPENQASM 2.0;\nqreg q[2];\nfoo q[0];\n';
  const r = parseQasm(bad);
  assert.equal(r.circuit, null);
  assert.deepEqual(r, engine.parse(bad));
});

test('parseQasm applies the parse limits', () => {
  const big = 'OPENQASM 2.0;\n' + ' '.repeat(300 * 1024);
  const r = parseQasm(big);
  assert.equal(r.circuit, null);
  assert.equal(r.errors.length, 1);
  assert.equal(parseQasm('OPENQASM 2.0;\nqreg q[29];\n').circuit, null);
});

test('previewFusion reports what run() reports', async () => {
  const circuits = [
    { numQubits: 6, ops: qftOps(6) },
    randomCircuit(6, 60, 7),
  ];
  for (const c of circuits) {
    for (let k = 0; k <= MAX_FUSE_QUBITS; k++) {
      const preview = previewFusion(c, k);
      const { fusion } = await engine.run(c, { fuse: k, readback: false });
      if (k === 0) {
        assert.equal(preview.fusion, null);
        assert.equal(preview.circuit, c);
        assert.equal(fusion, null);
        continue;
      }
      assert.ok(fusion && preview.fusion);
      assert.equal(preview.fusion.maxQubits, fusion.maxQubits);
      assert.equal(preview.fusion.opsIn, fusion.opsIn);
      assert.equal(preview.fusion.opsOut, fusion.opsOut);
      assert.equal(preview.circuit.ops.length, fusion.opsOut);
    }
  }
});

test('previewFusion checks the option as run() does', () => {
  const c = { numQubits: 2, ops: [] };
  for (const bad of [-1, 7, 1.5, NaN, '3'])
    assert.throws(() => previewFusion(c, /** @type {any} */ (bad)), RangeError);
  assert.equal(previewFusion(c, undefined).fusion, null);
});
