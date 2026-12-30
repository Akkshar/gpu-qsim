// @ts-check
// Gate fusion: ports every case of tests/test_fusion.cpp, checks the CPU engine fused against
// unfused, and cross-checks op counts and pass cost against qsim_cli --fuse 5 (fixture below).
//   Run: node --test web/test/*.test.js

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

import { fuseCircuit, passCost, MAX_FUSE_OPS } from '../src/engine/fusion.js';
import { simulate, createCpuEngine } from '../src/engine/cpu.js';
import { parse } from '../src/engine/qasm.js';
import { benchmarkQasm } from '../src/engine/bench.js';
import { op, rng, randomUnitary, randomCircuit } from './circuits.js';

/** @typedef {import('../src/engine/api.js').Circuit} Circuit */

/** @param {string} text @returns {Circuit} */
function qasm(text) {
  const { circuit, errors } = parse(text);
  assert.ok(circuit, JSON.stringify(errors));
  return circuit;
}

/** Circuit from a few gate lines. @param {number} n @param {string[]} lines */
const small = (n, lines) => qasm(`OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[${n}];\n${lines.join('\n')}\n`);

/** @param {Float64Array} a @param {Float64Array} b */
function maxDiff(a, b) {
  let w = 0;
  for (let i = 0; i < a.length; i++) w = Math.max(w, Math.abs(a[i] - b[i]));
  return w;
}

/** Mixed circuit biased towards neighbouring qubits, every op kind (as circuit_text in the C++ test).
 *  @param {number} n @param {number} depth @param {number} seed @returns {Circuit} */
function mixedCircuit(n, depth, seed) {
  const r = rng(seed);
  const ri = (/** @type {number} */ m) => Math.floor(r() * m);
  const ang = () => (2 * r() - 1) * 6.3;
  const near = (/** @type {number} */ q, /** @type {number} */ d) => (q + 1 + ri(d)) % n;
  /** @type {import('../src/engine/api.js').Op[]} */
  const ops = [];
  for (let i = 0; i < depth; i++) {
    const a = ri(n);
    const b = near(a, 2);
    let c = near(b, 2);
    if (c === a) c = (b + 1) % n === a ? (b + 2) % n : (b + 1) % n;
    const three = c !== a && c !== b;
    switch (ri(9)) {
      case 0: ops.push(op('h', [a])); break;
      case 1: ops.push(op('u3', [a], [], [ang(), ang(), ang()])); break;
      case 2: ops.push(op('p', [a], [], [ang()])); break;
      case 3: ops.push(op('cx', [b], [a])); break;
      case 4: ops.push(op('cp', [b], [a], [ang()])); break;
      case 5: ops.push(op('swap', [a, b])); break;
      case 6: ops.push(three ? op('ccx', [c], [a, b]) : op('cz', [b], [a])); break;
      case 7: ops.push(three ? op('cswap', [b, c], [a]) : op('cy', [b], [a])); break;
      default: ops.push(op('mat', [b, a], [], randomUnitary(2, r)));
    }
  }
  return { numQubits: n, ops };
}

const STRATEGIES = /** @type {const} */ (['inorder', 'commuting', 'best']);

test('fusion never changes the result (all strategies, K = 1..6)', () => {
  for (let seed = 1; seed <= 8; seed++) {
    const c = mixedCircuit(8, 120, seed);
    const want = simulate(c);
    for (const s of STRATEGIES)
      for (let k = 1; k <= 6; k++) {
        const f = fuseCircuit(c, k, s);
        assert.ok(maxDiff(want, simulate(f)) < 1e-11, `seed ${seed}, ${s}, fuse ${k}: ${c.ops.length} -> ${f.ops.length}`);
        for (const o of f.ops) if (o.gate === 'mat' && o.controls.length === 0 && !c.ops.includes(o)) assert.ok(o.targets.length <= k);
      }
  }
});

test('commuting fusion is exact on wide, shallow-layer circuits', () => {
  for (const n of [6, 9, 12]) {
    /** @type {string[]} */
    const lines = [];
    for (let layer = 0; layer < 12; layer++) {
      for (let q = 0; q < n; q++) lines.push(`u3(${0.1 * (layer + 1)}, ${0.07 * q}, -0.3) q[${q}];`);
      for (let q = layer % 2; q + 1 < n; q += 2) lines.push(`cz q[${q}], q[${q + 1}];`);
      if (layer % 3 === 2) lines.push(`cx q[${n - 1}], q[0];`); // a long-range gate across all blocks
    }
    const c = small(n, lines);
    const want = simulate(c);
    for (let k = 2; k <= 5; k++) {
      const fc = fuseCircuit(c, k, 'commuting');
      const fi = fuseCircuit(c, k, 'inorder');
      assert.ok(maxDiff(want, simulate(fc)) < 1e-11, `${n} qubits, fuse ${k}`);
      assert.ok(fc.ops.length <= fi.ops.length, `${n} qubits, fuse ${k}: in-order ${fi.ops.length}, commuting ${fc.ops.length}`);
    }
  }
});

test('best picks the cheaper of the two strategies', () => {
  for (let seed = 1; seed <= 6; seed++) {
    const c = mixedCircuit(10, 150, seed);
    for (let k = 2; k <= 5; k++) {
      const best = passCost(fuseCircuit(c, k, 'best'));
      const inOrder = passCost(fuseCircuit(c, k, 'inorder'));
      const commuting = passCost(fuseCircuit(c, k, 'commuting'));
      assert.equal(best, Math.min(inOrder, commuting), `seed ${seed}, fuse ${k}`);
    }
  }
  // Cost model: an op with c controls costs 1/2^c of a pass.
  assert.equal(passCost(small(3, ['h q[0];', 'cx q[0], q[1];', 'ccx q[0], q[1], q[2];'])), 1 + 0.5 + 0.25);
});

test('fusion merges what it should and leaves the rest alone', () => {
  // Same qubit, three gates -> one 1-qubit block.
  let f = fuseCircuit(small(3, ['h q[0];', 't q[0];', 'h q[0];']), 1);
  assert.equal(f.ops.length, 1);
  assert.equal(f.ops[0].gate, 'mat');
  assert.deepEqual(f.ops[0].targets, [0]);

  // Block cap: with K = 1 each qubit change starts a new block.
  assert.equal(fuseCircuit(small(3, ['h q[0];', 'h q[1];', 'cx q[0], q[1];']), 1).ops.length, 3);
  // With K = 2, all three fit on {0, 1}; the control becomes part of the dense block.
  f = fuseCircuit(small(3, ['h q[0];', 'h q[1];', 'cx q[0], q[1];']), 2);
  assert.equal(f.ops.length, 1);
  assert.deepEqual(f.ops[0].targets, [0, 1]);
  assert.deepEqual(f.ops[0].controls, []);

  // A lone op stays exactly as it was, controls and all.
  f = fuseCircuit(small(3, ['cx q[2], q[0];']), 4);
  assert.equal(f.ops.length, 1);
  assert.equal(f.ops[0].gate, 'cx');
  assert.deepEqual(f.ops[0].controls, [2]);

  // An op wider than K passes through and splits the blocks around it.
  f = fuseCircuit(small(4, ['h q[0];', 'h q[0];', 'ccx q[0], q[1], q[2];', 'h q[3];', 'h q[3];']), 2);
  assert.equal(f.ops.length, 3);
  assert.equal(f.ops[1].gate, 'ccx');

  // A gate on qubit 1 between two gates on qubit 0: the in-order strategy can't skip over it...
  f = fuseCircuit(small(2, ['h q[0];', 'x q[1];', 'h q[0];']), 1, 'inorder');
  assert.equal(f.ops.length, 3);
  // ...the commuting one can (x 1 commutes with h 0): {h 0, h 0} and {x 1}.
  f = fuseCircuit(small(2, ['h q[0];', 'x q[1];', 'h q[0];']), 1, 'commuting');
  assert.equal(f.ops.length, 2);
  // Interleaved 1-qubit gates on two qubits: 4 passes in order, 2 commuting.
  const interleaved = small(2, ['h q[0];', 'h q[1];', 't q[0];', 't q[1];']);
  assert.equal(fuseCircuit(interleaved, 1, 'inorder').ops.length, 4);
  assert.equal(fuseCircuit(interleaved, 1, 'commuting').ops.length, 2);
  // But never across a gate that shares a qubit: cx 0 1 sits between the two h 0's.
  f = fuseCircuit(small(3, ['h q[0];', 'cx q[0], q[1];', 'h q[0];', 'h q[2];']), 1, 'commuting');
  assert.equal(f.ops.length, 4);
  assert.equal(f.ops[1].gate, 'cx');
});

test('fused blocks never touch more than K qubits', () => {
  const c = mixedCircuit(12, 300, 99);
  for (const s of /** @type {const} */ (['inorder', 'commuting'])) {
    for (let k = 1; k <= 6; k++) {
      const f = fuseCircuit(c, k, s);
      for (const o of f.ops)
        if (!c.ops.includes(o)) assert.ok(o.targets.length + o.controls.length <= k, `fuse ${k}, ${s}`);
      assert.ok(f.ops.length <= c.ops.length);
    }
  }
  assert.throws(() => fuseCircuit(c, 0));
  assert.throws(() => fuseCircuit(c, 7));
  assert.throws(() => fuseCircuit(c, 2.5));
});

test('fused ops are mat ops with ascending targets and no controls', () => {
  const f = fuseCircuit(mixedCircuit(8, 100, 5), 4);
  for (const o of f.ops) {
    if (o.gate !== 'mat') continue;
    assert.deepEqual(o.controls, []);
    assert.deepEqual(o.targets, [...o.targets].sort((a, b) => a - b));
    assert.equal(o.params.length, 2 * 4 ** o.targets.length);
  }
});

test('CPU engine: fused equals unfused on random 10-qubit circuits, K = 2..6', async () => {
  const engine = createCpuEngine();
  for (let seed = 1; seed <= 3; seed++) {
    const c = randomCircuit(10, 80, seed, 3);
    const want = await engine.run(c, {});
    for (let k = 2; k <= 6; k++) {
      const got = await engine.run(c, { fuse: k });
      assert.ok(got.fusion && got.fusion.maxQubits === k && got.fusion.opsIn === c.ops.length);
      assert.ok(got.fusion.opsOut <= c.ops.length && got.fusion.ms >= 0);
      assert.ok(got.probabilities && want.probabilities);
      // probabilities are f32, so compare the f64 states directly through top amplitudes instead
      assert.ok(maxDiff(simulate(fuseCircuit(c, k)), simulate(c)) < 1e-10, `seed ${seed}, fuse ${k}`);
      for (let i = 0; i < want.probabilities.length; i++)
        assert.ok(Math.abs(got.probabilities[i] - want.probabilities[i]) < 1e-6);
    }
  }
});

test('fuse option: off by default, validated, reported in run() and benchmark()', async () => {
  const engine = createCpuEngine();
  const c = small(3, ['h q[0];', 'h q[0];', 'cx q[0], q[1];']);
  assert.equal((await engine.run(c)).fusion, null);
  assert.equal((await engine.run(c, { fuse: 0 })).fusion, null);
  for (const bad of [-1, 7, 2.5, '3', NaN, null])
    await assert.rejects(engine.run(c, { fuse: /** @type {any} */ (bad) }), /fuse must be/);
  const run = await engine.run(c, { fuse: 5 });
  assert.equal(run.fusion?.opsIn, 3);
  assert.equal(run.fusion?.opsOut, 1);
  const b = await engine.benchmark(c, { reps: 2, warmup: 0, fuse: 5 });
  assert.equal(b.opsRun, 1);
  assert.equal(b.fusion?.opsOut, 1);
  assert.equal((await engine.benchmark(c, { reps: 1, warmup: 0 })).fusion, null);
  await assert.rejects(engine.benchmark(c, { fuse: 9 }), /fuse must be/);
});

test('fusion is skipped above MAX_FUSE_OPS, and the result is still right', async () => {
  const engine = createCpuEngine();
  const ops = randomCircuit(6, MAX_FUSE_OPS + 1, 7, 3).ops;
  const over = { numQubits: 6, ops };
  const got = await engine.run(over, { fuse: 5 });
  assert.deepEqual(got.fusion, { maxQubits: 5, opsIn: ops.length, opsOut: ops.length, ms: 0, skippedAbove: MAX_FUSE_OPS });
  assert.deepEqual(got.probabilities, (await engine.run(over)).probabilities);
  const at = await engine.run({ numQubits: 6, ops: ops.slice(0, MAX_FUSE_OPS) }, { fuse: 5 });
  assert.ok(at.fusion && at.fusion.opsOut < MAX_FUSE_OPS && at.fusion.skippedAbove === undefined);
});

// ---- cross-check against qsim_cli --fuse 5 ------------------------------------------------------
// Fixture: { "<case>": { "opsIn": n, "opsOut": m, "cost": c } } from the "fusion N ops -> M ops ...
// cost C passes" line. Cases: "<family>-16" for the M4 families, "examples/<file>" for examples/*.qasm.
// Regenerate with web/test/fixtures/README.md.

const FIXTURE = new URL('./fixtures/fusion-cpp.json', import.meta.url);
test('fusion matches qsim_cli --fuse 5 (opsOut and pass cost)', () => {
  const expected = JSON.parse(readFileSync(FIXTURE, 'utf8'));
  const dir = new URL('../../examples/', import.meta.url);
  /** @type {Record<string, string>} */
  const sources = {};
  for (const fam of ['qft', 'layered', 'qaoa', 'ghz']) sources[`${fam}-16`] = benchmarkQasm(/** @type {any} */ (fam), 16);
  for (const f of readdirSync(dir).filter((x) => x.endsWith('.qasm')))
    sources[`examples/${f}`] = readFileSync(new URL(f, dir), 'utf8');
  assert.deepEqual(Object.keys(expected).sort(), Object.keys(sources).sort());
  for (const [name, text] of Object.entries(sources)) {
    const c = qasm(text);
    const f = fuseCircuit(c, 5);
    assert.equal(c.ops.length, expected[name].opsIn, `${name}: opsIn`);
    assert.equal(f.ops.length, expected[name].opsOut, `${name}: opsOut`);
    assert.ok(Math.abs(passCost(f) - expected[name].cost) < 0.05, `${name}: cost ${passCost(f)} vs ${expected[name].cost}`);
  }
});
