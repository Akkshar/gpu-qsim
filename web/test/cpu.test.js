// @ts-check
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createCpuEngine, simulate } from '../src/engine/cpu.js';
import { createEngine, BENCHMARK_LIMITS } from '../src/engine/api.js';
import { createWebGpuEngine } from '../src/engine/webgpu.js';
import { gateMatrix } from '../src/engine/gates.js';
import { op, qftOps, randomCircuit } from './circuits.js';

const engine = createCpuEngine();
const EPS = 1e-9;

/** Run and return complex amplitudes (zero for states not in `top`), length 2^n. */
async function amplitudes(/** @type {number} */ n, /** @type {any[]} */ ops) {
  const r = await engine.run({ numQubits: n, ops });
  const re = new Float64Array(1 << n), im = new Float64Array(1 << n);
  for (const s of r.top) { re[s.index] = s.re; im[s.index] = s.im; }
  return { r, re, im };
}

/** @param {number} actual @param {number} expected @param {string} [msg] */
function near(actual, expected, msg = '', eps = EPS) {
  assert.ok(Math.abs(actual - expected) < eps, `${msg} expected ${expected}, got ${actual}`);
}

test('Bell: probabilities, top order and amplitudes', async () => {
  const { r } = await amplitudes(2, [op('h', [0]), op('cx', [1], [0])]);
  assert.equal(r.probabilities?.length, 4);
  near(r.probabilities[0], 0.5, 'p00', 1e-6);
  near(r.probabilities[3], 0.5, 'p11', 1e-6);
  near(r.probabilities[1], 0, 'p01');
  near(r.probabilities[2], 0, 'p10');
  assert.deepEqual(r.top.map((s) => s.bitstring), ['00', '11']); // tie: index ascending
  near(r.top[0].re, Math.SQRT1_2);
  near(r.top[1].re, Math.SQRT1_2);
  assert.equal(r.counts, null);
  assert.equal(r.timings.gpuMs, null);
  assert.ok(r.timings.totalMs >= 0);
});

test('engine info', () => {
  const { stateBytes, ...rest } = engine.info;
  assert.deepEqual(rest, {
    backend: 'cpu', adapter: 'CPU reference (JS)', maxQubits: 16, maxReadbackQubits: 16,
    maxTopQubits: 16, maxSamplingQubits: 16, defaultMaxQubits: 16, optInMaxQubits: 16,
    lost: false, gpuTimestamps: false,
  });
  assert.equal(stateBytes(10), 8192);
  assert.equal(stateBytes(28), 2 ** 31);
  assert.throws(() => stateBytes(-1), /numQubits/);
  const { maxQubits, maxReadbackQubits, maxTopQubits, maxSamplingQubits } = engine.info;
  assert.ok(maxReadbackQubits <= maxTopQubits && maxTopQubits <= maxQubits);
  assert.ok(maxSamplingQubits <= maxQubits);
});

test('createEngine accepts the opt-in caps 24, 26 and 28 and rejects other values', async () => {
  for (const maxQubits of [undefined, 24, 26, 28])
    assert.equal((await createEngine({ prefer: 'cpu', maxQubits })).info.backend, 'cpu');
  await assert.rejects(createEngine({ maxQubits: 25 }), /maxQubits must be 24, 26, 28/);
  await assert.rejects(createEngine({ maxQubits: 30 }), /maxQubits must be/);
});

test('without WebGPU (Node), createEngine falls back to the CPU engine', async () => {
  assert.equal(await createWebGpuEngine(), null);
  const e = await createEngine();
  assert.equal(e.info.backend, 'cpu');
  assert.equal((await createEngine({ prefer: 'cpu' })).info.backend, 'cpu');
});

test('random circuits (the GPU tests use them) keep the state normalised', () => {
  for (let seed = 1; seed <= 5; seed++) {
    const state = simulate(randomCircuit(8, 60, seed, 6));
    let norm = 0;
    for (const x of state) norm += x * x;
    near(norm, 1, `seed ${seed}`, 1e-9);
  }
});

test('GHZ-3', async () => {
  const { r } = await amplitudes(3, [op('h', [0]), op('cx', [1], [0]), op('cx', [2], [1])]);
  assert.deepEqual(r.top.map((s) => s.bitstring), ['000', '111']);
  for (const s of r.top) near(s.probability, 0.5);
});

test('QFT-4 on |0000> is uniform', async () => {
  const { r } = await amplitudes(4, qftOps(4));
  for (let i = 0; i < 16; i++) near(r.probabilities?.[i] ?? NaN, 1 / 16, `p[${i}]`, 1e-6);
  assert.equal(r.top.length, 16);
});

test('QFT-4 on a basis state |x>: amplitude of y is exp(2 pi i x y / 16) / 4', async () => {
  for (const x of [1, 5, 11]) {
    const prep = [0, 1, 2, 3].filter((q) => (x >> q) & 1).map((q) => op('x', [q]));
    const { r, re, im } = await amplitudes(4, [...prep, ...qftOps(4)]);
    for (let y = 0; y < 16; y++) {
      const phase = (2 * Math.PI * x * y) / 16;
      near(re[y], Math.cos(phase) / 4, `re x=${x} y=${y}`);
      near(im[y], Math.sin(phase) / 4, `im x=${x} y=${y}`);
      near(r.probabilities?.[y] ?? NaN, 1 / 16, `p x=${x} y=${y}`, 1e-6);
    }
  }
});

test('cx with the control above and below the target', async () => {
  // Basis input |q2 q1 q0>; expected output index computed by direct bit manipulation.
  for (const [c, t] of [[2, 0], [0, 2], [1, 0], [0, 1], [2, 1], [1, 2]]) {
    for (let x = 0; x < 8; x++) {
      const prep = [0, 1, 2].filter((q) => (x >> q) & 1).map((q) => op('x', [q]));
      const { r } = await amplitudes(3, [...prep, op('cx', [t], [c])]);
      const expected = (x >> c) & 1 ? x ^ (1 << t) : x;
      assert.equal(r.top.length, 1, `c=${c} t=${t} x=${x}`);
      assert.equal(r.top[0].index, expected, `c=${c} t=${t} x=${x}`);
    }
  }
});

test('ccx flips the target only when both controls are 1', async () => {
  for (let x = 0; x < 8; x++) {
    const prep = [0, 1, 2].filter((q) => (x >> q) & 1).map((q) => op('x', [q]));
    const { r } = await amplitudes(3, [...prep, op('ccx', [0], [2, 1])]);
    const expected = (x >> 1) & 1 && (x >> 2) & 1 ? x ^ 1 : x;
    assert.equal(r.top[0].index, expected, `x=${x}`);
  }
});

test('swap exchanges two non-adjacent qubits', async () => {
  const { r } = await amplitudes(3, [op('x', [0]), op('swap', [0, 2])]);
  assert.equal(r.top.length, 1);
  assert.equal(r.top[0].bitstring, '100');
});

test('cswap swaps only when the control is 1', async () => {
  let { r } = await amplitudes(3, [op('x', [0]), op('x', [1]), op('cswap', [1, 2], [0])]);
  assert.equal(r.top[0].bitstring, '101');
  ({ r } = await amplitudes(3, [op('x', [1]), op('cswap', [1, 2], [0])]));
  assert.equal(r.top[0].bitstring, '010');
});

test('mat on non-adjacent targets [2,0]: cyclic shift of the matrix index', async () => {
  // 4x4 permutation: column j -> row (j+1) % 4. Matrix index j = q2 + 2*q0 (targets[0] = qubit 2).
  const entries = [];
  for (let row = 0; row < 4; row++)
    for (let col = 0; col < 4; col++) entries.push(row === (col + 1) % 4 ? 1 : 0, 0);
  for (let x = 0; x < 8; x++) {
    const prep = [0, 1, 2].filter((q) => (x >> q) & 1).map((q) => op('x', [q]));
    const { r } = await amplitudes(3, [...prep, op('mat', [2, 0], [], entries)]);
    const q0 = x & 1, q1 = (x >> 1) & 1, q2 = (x >> 2) & 1;
    const j = (q2 + 2 * q0 + 1) % 4;
    const expected = (j >> 1) | (q1 << 1) | ((j & 1) << 2);
    assert.equal(r.top.length, 1, `x=${x}`);
    assert.equal(r.top[0].index, expected, `x=${x}`);
  }
});

test('mat equals the named gates it stands for (cx and swap, targets [2,0])', async () => {
  // Superposition input so that phases and amplitudes matter.
  const prep = [op('h', [0]), op('ry', [1], [], [0.7]), op('rx', [2], [], [1.3]), op('rz', [0], [], [0.4])];
  // cx(control 2, target 0) as a mat with targets [2,0]: index bit0 = q2 (control), bit1 = q0 (target).
  // Real rows [1000],[0001],[0010],[0100], written as complex entries.
  const cx = [];
  for (const row of [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
    for (const v of row) cx.push(v, 0);
  const a = await amplitudes(3, [...prep, op('mat', [2, 0], [], cx)]);
  const b = await amplitudes(3, [...prep, op('cx', [0], [2])]);
  for (let i = 0; i < 8; i++) {
    near(a.re[i], b.re[i], `re[${i}]`);
    near(a.im[i], b.im[i], `im[${i}]`);
  }
  // swap as a mat on targets [2,0] equals swap(0,2).
  const sw = Array.from(gateMatrix('swap'));
  const c = await amplitudes(3, [...prep, op('mat', [2, 0], [], sw)]);
  const d = await amplitudes(3, [...prep, op('swap', [0, 2])]);
  for (let i = 0; i < 8; i++) {
    near(c.re[i], d.re[i], `swap re[${i}]`);
    near(c.im[i], d.im[i], `swap im[${i}]`);
  }
});

test('u3 on |0> gives (cos(t/2), e^{i phi} sin(t/2))', async () => {
  const [t, p, l] = [0.9, 0.5, 1.1];
  const { re, im } = await amplitudes(1, [op('u3', [0], [], [t, p, l])]);
  near(re[0], Math.cos(t / 2));
  near(im[0], 0);
  near(re[1], Math.cos(p) * Math.sin(t / 2));
  near(im[1], Math.sin(p) * Math.sin(t / 2));
});

test('u3 equivalences: u3(pi/2,0,pi) = h and u3(pi,0,pi) = x', async () => {
  let { re, im } = await amplitudes(1, [op('u3', [0], [], [Math.PI / 2, 0, Math.PI])]);
  near(re[0], Math.SQRT1_2); near(re[1], Math.SQRT1_2); near(im[0], 0); near(im[1], 0);
  ({ re, im } = await amplitudes(1, [op('u3', [0], [], [Math.PI, 0, Math.PI])]));
  near(re[0], 0); near(re[1], 1); near(im[1], 0);
});

test('rz on |+> gives (e^{-i t/2}, e^{i t/2}) / sqrt2; p(l) differs from rz(l) by a global phase', async () => {
  const t = 0.8;
  let { re, im } = await amplitudes(1, [op('h', [0]), op('rz', [0], [], [t])]);
  near(re[0], Math.cos(t / 2) * Math.SQRT1_2); near(im[0], -Math.sin(t / 2) * Math.SQRT1_2);
  near(re[1], Math.cos(t / 2) * Math.SQRT1_2); near(im[1], Math.sin(t / 2) * Math.SQRT1_2);
  // p(t) on |+>: (1, e^{it}) / sqrt2 = e^{it/2} * rz(t)|+>
  ({ re, im } = await amplitudes(1, [op('h', [0]), op('p', [0], [], [t])]));
  near(re[0], Math.SQRT1_2); near(im[0], 0);
  near(re[1], Math.cos(t) * Math.SQRT1_2); near(im[1], Math.sin(t) * Math.SQRT1_2);
});

test('controlled rz is not a pure controlled-phase (global phase of rz matters)', async () => {
  // crz(t) on |c=1>|+>: target gets rz(t); on |c=0> it is untouched.
  const t = 1.0;
  const { re, im } = await amplitudes(2, [op('x', [1]), op('h', [0]), op('crz', [0], [1], [t])]);
  // index = q1*2 + q0 with q1 = 1: states 2 (q0=0) and 3 (q0=1)
  near(re[2], Math.cos(t / 2) * Math.SQRT1_2); near(im[2], -Math.sin(t / 2) * Math.SQRT1_2);
  near(re[3], Math.cos(t / 2) * Math.SQRT1_2); near(im[3], Math.sin(t / 2) * Math.SQRT1_2);
});

test('bitstring order: X on qubit 0 of 3 qubits is "001"', async () => {
  const { r } = await amplitudes(3, [op('x', [0])]);
  assert.equal(r.top[0].bitstring, '001');
  assert.equal(r.top[0].index, 1);
  assert.equal(r.probabilities?.[1], 1);
});

test('top is capped at 32 and sorted by probability, ties by index', async () => {
  const n = 6;
  const { r } = await amplitudes(n, Array.from({ length: n }, (_, q) => op('h', [q])));
  assert.equal(r.top.length, 32);
  assert.deepEqual(r.top.map((s) => s.index), Array.from({ length: 32 }, (_, i) => i));
});

test('readback: false returns no probabilities and no top', async () => {
  const r = await engine.run({ numQubits: 2, ops: [op('h', [0])] }, { readback: false });
  assert.equal(r.probabilities, null);
  assert.deepEqual(r.top, []);
  assert.equal(r.numQubits, 2);
});

test('amplitudes: interleaved state in index order, null unless asked', async () => {
  const ops = [op('h', [0]), op('cx', [1], [0]), op('rz', [1], [], [0.7])];
  const circuit = { numQubits: 3, ops };
  const r = await engine.run(circuit, { amplitudes: true });
  const state = simulate(circuit);
  assert.ok(r.amplitudes instanceof Float32Array);
  assert.equal(r.amplitudes.length, 2 * 8);
  for (let i = 0; i < 16; i++) near(r.amplitudes[i], state[i], 'amplitude component', 1e-6);
  for (let i = 0; i < 8; i++)
    near(r.amplitudes[2 * i] ** 2 + r.amplitudes[2 * i + 1] ** 2, r.probabilities?.[i] ?? NaN, 'p', 1e-6);
  assert.equal((await engine.run(circuit)).amplitudes, null);
  assert.equal((await engine.run(circuit, { amplitudes: false })).amplitudes, null);
  assert.equal((await engine.run(circuit, { amplitudes: true, readback: false })).amplitudes, null);
  assert.equal((await engine.run(circuit, { amplitudes: true, readback: false, shots: 5 })).amplitudes, null);
});

test('amplitudes must be a boolean', async () => {
  for (const bad of [1, 'true', null, NaN])
    await assert.rejects(engine.run({ numQubits: 1, ops: [] }, /** @type {any} */ ({ amplitudes: bad })), RangeError);
});

test('more than maxQubits throws a clear error', async () => {
  await assert.rejects(engine.run({ numQubits: 17, ops: [] }), /at most 16 qubits.*17/);
  const ok = await engine.run({ numQubits: 16, ops: [] });
  assert.equal(ok.probabilities?.[0], 1);
});

test('benchmark(): shape, defaults and invariants', async () => {
  const circuit = { numQubits: 6, ops: qftOps(6) };
  const r = await engine.benchmark(circuit);
  assert.equal(r.numQubits, 6);
  assert.equal(r.opsRun, circuit.ops.length);
  assert.equal(r.reps, 5);
  assert.equal(r.wallMs.length, 5);
  assert.equal(r.gpuMs, null);
  assert.ok(r.medianMs >= r.minMs);
  assert.equal(r.minMs, Math.min(...r.wallMs));
  const three = await engine.benchmark(circuit, { reps: 3, warmup: 0 });
  assert.equal(three.wallMs.length, 3);
  assert.equal(three.reps, 3);
});

test('benchmark() rejects bad reps and warmup', async () => {
  const circuit = { numQubits: 2, ops: [op('h', [0])] };
  for (const reps of [0, 51, 1.5, NaN])
    await assert.rejects(engine.benchmark(circuit, { reps }), /reps must be/);
  for (const warmup of [-1, 6, 0.5])
    await assert.rejects(engine.benchmark(circuit, { warmup }), /warmup must be/);
});

test('benchmark() calls onProgress for warmup 1..W then timed 1..R', async () => {
  const circuit = { numQubits: 4, ops: qftOps(4) };
  /** @type {import('../src/engine/api.js').BenchmarkProgress[]} */
  const events = [];
  await engine.benchmark(circuit, { reps: 3, warmup: 2, onProgress: (p) => { events.push(p); } });
  assert.deepEqual(events.map((p) => [p.phase, p.rep, p.reps]), [
    ['warmup', 1, 2], ['warmup', 2, 2], ['timed', 1, 3], ['timed', 2, 3], ['timed', 3, 3],
  ]);
  assert.ok(events.every((p, i) => i === 0 || p.elapsedMs >= events[i - 1].elapsedMs));
  const none = [];
  await engine.benchmark(circuit, { reps: 1, warmup: 0, onProgress: (p) => { none.push(p.phase); } });
  assert.deepEqual(none, ['timed']);
});

test('benchmark(): an awaited onProgress delays the next repetition and is not in wallMs', async () => {
  const circuit = { numQubits: 4, ops: qftOps(4) };
  const delayMs = 60;
  const stamps = [];
  const r = await engine.benchmark(circuit, {
    reps: 3, warmup: 0,
    onProgress: async () => {
      stamps.push(performance.now());
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    },
  });
  assert.equal(stamps.length, 3);
  assert.ok(stamps[1] - stamps[0] >= delayMs * 0.9, 'next repetition waited for the callback');
  assert.ok(r.wallMs.every((ms) => ms < delayMs), 'callback time is outside wallMs');
});

test('benchmark(): a throwing or rejecting onProgress rejects with that error; a non-function is a TypeError', async () => {
  const circuit = { numQubits: 2, ops: [op('h', [0])] };
  const boom = new Error('boom');
  await assert.rejects(engine.benchmark(circuit, { onProgress: () => { throw boom; } }), boom);
  await assert.rejects(engine.benchmark(circuit, { onProgress: async () => { throw boom; } }), boom);
  await assert.rejects(engine.benchmark(circuit, { onProgress: /** @type {any} */ ('x') }), TypeError);
});

test('benchmark(): abort is checked after the callback', async () => {
  const circuit = { numQubits: 2, ops: [op('h', [0])] };
  const controller = new AbortController();
  let calls = 0;
  await assert.rejects(
    engine.benchmark(circuit, { reps: 5, warmup: 0, signal: controller.signal,
      onProgress: () => { calls++; controller.abort(); } }),
    { name: 'AbortError' });
  assert.equal(calls, 1);
});

test('BENCHMARK_LIMITS holds the enforced ranges', () => {
  assert.deepEqual(BENCHMARK_LIMITS, {
    reps: { min: 1, max: 50, default: 5 }, warmup: { min: 0, max: 5, default: 1 },
  });
});

test('benchmark() rejects with an AbortError when aborted', async () => {
  const circuit = { numQubits: 2, ops: [op('h', [0])] };
  await assert.rejects(engine.benchmark(circuit, { signal: AbortSignal.abort() }), { name: 'AbortError' });
  const controller = new AbortController();
  const p = engine.benchmark({ numQubits: 12, ops: qftOps(12) }, { reps: 50, signal: controller.signal });
  setTimeout(() => controller.abort(), 20);
  await assert.rejects(p, { name: 'AbortError' });
});

test('benchmark() rejects more than maxQubits', async () => {
  await assert.rejects(engine.benchmark({ numQubits: 17, ops: [] }), /at most 16 qubits.*17/);
});
