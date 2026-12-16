// @ts-check
// The M4 benchmark circuits against bench/circuits.py (through the fixture that bench/export_web.py
// writes) and the CUDA reference numbers against docs/m4_results.json read straight from disk.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { BENCH_FAMILIES, CUDA_REFERENCE, benchmarkQasm, pairReference, referenceTimes } from '../src/engine/api.js';
import { parse } from '../src/engine/qasm.js';
import { M4_META } from '../src/engine/m4-reference.js';

const fixture = JSON.parse(readFileSync(new URL('./fixtures/bench-circuits.json', import.meta.url), 'utf8'));
const m4 = JSON.parse(readFileSync(new URL('../../docs/m4_results.json', import.meta.url), 'utf8'));

/** @param {string} family @param {number} n */
function circuitOf(family, n) {
  const r = parse(benchmarkQasm(/** @type {any} */ (family), n));
  assert.deepEqual(r.errors, []);
  assert.ok(r.circuit);
  return r.circuit;
}

test('families are in M4 order', () => {
  assert.deepEqual(BENCH_FAMILIES.map((f) => f.id), ['qft', 'layered', 'qaoa', 'ghz']);
});

for (const family of BENCH_FAMILIES.map((f) => f.id)) {
  for (const n of [2, 3, 5, 8]) {
    test(`${family} n=${n} matches bench/circuits.py op for op`, () => {
      const want = fixture.circuits[family][n];
      const got = circuitOf(family, n);
      assert.equal(got.numQubits, want.numQubits);
      assert.equal(got.ops.length, want.ops.length);
      got.ops.forEach((o, i) => {
        const w = want.ops[i];
        assert.equal(o.gate, w.gate, `op ${i} gate`);
        assert.deepEqual(o.controls, w.controls, `op ${i} controls`);
        assert.deepEqual(o.targets, w.targets, `op ${i} targets`);
        assert.equal(o.params.length, w.params.length, `op ${i} param count`);
        o.params.forEach((p, k) => assert.ok(p === w.params[k], `op ${i} param ${k}: ${p} vs ${w.params[k]}`));
      });
    });
  }
}

test('op counts equal the gates field of docs/m4_results.json', () => {
  for (const n of [16, 20, 24, 26, 28]) {
    for (const family of BENCH_FAMILIES.map((f) => f.id)) {
      const rows = m4.runs.filter((/** @type {any} */ r) => r.family === family && r.qubits === n);
      assert.ok(rows.length > 0, `${family} ${n}`);
      assert.equal(circuitOf(family, n).ops.length, rows[0].gates, `${family} n=${n}`);
    }
  }
});

test('benchmarkQasm rejects bad sizes and families', () => {
  for (const n of [1, 31, 2.5, NaN]) assert.throws(() => benchmarkQasm('qft', n), /qubit count/);
  assert.throws(() => benchmarkQasm(/** @type {any} */ ('random'), 8), /unknown benchmark family/);
});

test('referenceTimes agrees with docs/m4_results.json', () => {
  for (const family of BENCH_FAMILIES.map((f) => f.id)) {
    const sizes = new Set(m4.runs.filter((/** @type {any} */ r) => r.family === family).map((/** @type {any} */ r) => r.qubits));
    for (const n of sizes) {
      const want = Object.fromEntries(
        m4.runs.filter((/** @type {any} */ r) => r.family === family && r.qubits === n)
          .map((/** @type {any} */ r) => [r.backend, r.median_ms]));
      assert.deepEqual(referenceTimes(family, /** @type {number} */ (n)), want, `${family} ${n}`);
    }
  }
  assert.equal(referenceTimes('qft', 17), null);
});

/** @param {number} n @param {number} medianMs @param {number | null} k */
const result = (n, medianMs, k) => ({ numQubits: n, medianMs, fusion: k === null ? null : { maxQubits: k } });

test('pairReference pairs unfused with qsim and reads only reference data', () => {
  const ref = referenceTimes('qft', 20);
  assert.ok(ref);
  const p = pairReference('qft', result(20, ref.qsim * 2, null));
  assert.ok(p.backend);
  assert.equal(p.backend, 'qsim');
  assert.equal(p.label, CUDA_REFERENCE.backends.qsim);
  assert.equal(p.cudaMs, ref.qsim);
  assert.equal(p.webMs, ref.qsim * 2);
  assert.equal(p.fuse, null);
  assert.equal(p.meta, CUDA_REFERENCE.meta);
});

test('pairReference pairs fused at the M4 K with qsim-fused', () => {
  const ref = referenceTimes('layered', 20);
  assert.ok(ref);
  const p = pairReference('layered', result(20, ref['qsim-fused'], M4_META.fuse));
  assert.ok(p.backend);
  assert.equal(p.backend, 'qsim-fused');
  assert.equal(p.cudaMs, ref['qsim-fused']);
  assert.equal(p.fuse, M4_META.fuse);
  assert.equal(p.ratio, 1);
});

test('pairReference ratio is webMs / cudaMs', () => {
  const ref = referenceTimes('ghz', 20);
  assert.ok(ref);
  const slower = pairReference('ghz', result(20, ref.qsim * 4, null));
  const faster = pairReference('ghz', result(20, ref.qsim / 4, null));
  assert.ok(slower.backend && faster.backend);
  assert.equal(slower.ratio, 4);
  assert.equal(faster.ratio, 0.25);
});

test('pairReference refuses a K that M4 did not run', () => {
  const p = pairReference('qft', result(20, 5, 3));
  assert.equal(p.backend, null);
  assert.ok(!p.backend && p.reason === `No CUDA reference at K=3; M4 used K=${M4_META.fuse}.`);
});

test('pairReference explains a missing size or an unknown family', () => {
  const size = pairReference('qft', result(17, 5, null));
  assert.equal(size.backend, null);
  assert.ok(!size.backend && /No M4 row for QFT at 17 qubits/.test(size.reason));
  const fam = pairReference(/** @type {any} */ ('random'), result(20, 5, null));
  assert.equal(fam.backend, null);
  assert.ok(!fam.backend && /random/.test(fam.reason));
});

test('CUDA_REFERENCE agrees with docs/m4_results.json', () => {
  const m = CUDA_REFERENCE.meta;
  assert.equal(m.date, m4.meta.date);
  assert.equal(m.precision, m4.meta.precision);
  assert.equal(m.fuse, m4.meta.fuse);
  assert.equal(m.fuseMode, m4.meta.fuse_mode);
  assert.equal(m.rounds, m4.meta.rounds);
  assert.equal(m.gpu, M4_META.gpu);
  assert.equal(m.gpu, 'RTX 3070 Ti Laptop GPU');
  assert.ok(m.method);
  const ids = new Set(m4.runs.map((/** @type {any} */ r) => r.backend));
  assert.deepEqual(new Set(Object.keys(CUDA_REFERENCE.backends)), ids);
});
