// @ts-check
// WebGPU engine tests: serve web/, open it in headless Chromium through Playwright, and compare the
// GPU engine with the CPU reference to 1e-5. See web/README.md for how to run them.
//
// Server and browser launch, and the environment variables, are in harness.js.

import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { startServer, launchBrowser } from './harness.js';
import { cpuTestCircuits, qftOps, randomCircuit } from '../circuits.js';
import { TOP_READBACK_MAX_BYTES } from '../../src/engine/webgpu.js';

const TOL = 1e-5;

const { server, origin } = await startServer();

/** @type {import('playwright').Browser} */
let browser;
/** @type {import('playwright').Page} */
let page;

/** Call an export of compare.js inside the page. @param {string} fn @param {...any} args */
function call(fn, ...args) {
  return page.evaluate(async ([fn, args]) => {
    const m = await import('/test/gpu/compare.js');
    return m[fn](...args);
  }, /** @type {[string, any[]]} */ ([fn, args]));
}

before(async () => {
  browser = await launchBrowser();
  page = await browser.newPage();
  page.on('console', (msg) => { if (msg.type() === 'error') console.error('[page]', msg.text()); });
  await page.goto(`${origin}/test/gpu/blank.html`);
  const ok = await page.evaluate(async () => {
    const gpu = /** @type {any} */ (navigator).gpu;
    return Boolean(gpu && (await gpu.requestAdapter()));
  });
  if (!ok) throw new Error('This browser has no WebGPU adapter; see web/README.md (GPU tests)');
});

after(async () => {
  await browser?.close();
  server.close();
});

test('engine info: backend, adapter, maxQubits; createEngine prefers WebGPU', async () => {
  const r = await call('info');
  console.log(`adapter: ${r.info.adapter}, maxQubits: ${r.info.maxQubits}`);
  assert.equal(r.info.backend, 'webgpu');
  assert.ok(r.info.adapter.length > 0);
  assert.ok(r.info.maxQubits >= 20, `maxQubits ${r.info.maxQubits}`); // the default 128 MiB limit gives 24
  assert.equal(r.viaCreateEngine, 'webgpu');
  assert.equal(r.viaPreferCpu, 'cpu');
});

test('engine info limits: values and invariants', async () => {
  const { info } = await call('info');
  const n = Math.min(20, info.maxQubits);
  assert.equal(info.maxReadbackQubits, n);
  assert.equal(info.maxTopQubits, info.maxQubits);
  assert.equal(info.maxSamplingQubits, info.maxQubits);
  assert.ok(info.maxReadbackQubits <= info.maxTopQubits && info.maxTopQubits <= info.maxQubits);
  assert.ok(info.maxSamplingQubits <= info.maxQubits);
  assert.equal(typeof info.gpuTimestamps, 'boolean');
});

for (const opts of [{ readback: false }, {}, { shots: 10 }]) {
  test(`a GPU error makes run() reject (${JSON.stringify(opts)})`, async () => {
    const r = await call('forcedGpuError', opts);
    assert.match(r.tooBig ?? 'resolved',
      /Not enough GPU memory for a \d+-qubit state \(|The GPU rejected the \d+-qubit run \(validation error\)/);
    assert.equal(r.afterwards, null, 'the engine still works after a failed run');
  });
}

/** @param {any} r @param {string} label */
function assertMatches(r, label) {
  assert.ok(r.maxProbErr < TOL, `${label}: probability error ${r.maxProbErr}`);
  assert.ok(r.maxAmpErr < TOL, `${label}: amplitude error ${r.maxAmpErr}`);
  assert.ok(r.sorted, `${label}: top is not sorted by probability, then index`);
  assert.equal(r.topLen, r.expectedTopLen, `${label}: top length`);
  assert.ok(r.timings.totalMs >= 0);
  assert.ok(r.timings.gpuMs === null || r.timings.gpuMs >= 0, `${label}: gpuMs ${r.timings.gpuMs}`);
  assert.equal(r.counts, null);
}

test('every CPU-engine test circuit matches the CPU reference', async () => {
  for (const { name } of cpuTestCircuits()) assertMatches(await call('checkNamed', name), name);
});

test('amplitudes match the CPU reference for every test circuit and agree with probabilities', async () => {
  for (const { name, circuit } of cpuTestCircuits()) {
    const r = await call('checkAmplitudes', circuit);
    assert.equal(r.isNull, false, name);
    assert.equal(r.length, 2 * 2 ** circuit.numQubits, name);
    assert.ok(r.maxAmpErr < TOL, `${name}: amplitude error ${r.maxAmpErr}`);
    assert.ok(r.maxProbErr < 1e-6, `${name}: probability mismatch ${r.maxProbErr}`);
  }
});

test('amplitudes are null when not asked, with readback: false, and above the limit', async () => {
  const circuit = { numQubits: 4, ops: [{ gate: 'h', targets: [0], controls: [], params: [] }] };
  assert.equal((await call('checkAmplitudes', circuit, { readback: false })).isNull, true);
  assert.equal((await call('checkAmplitudes', circuit, { readback: false, shots: 3 })).isNull, true);
  assert.deepEqual(await call('amplitudesNullCases', circuit), { notAsked: true, aboveLimit: true });
});

test('top ties are ordered by index (h on 6 qubits)', async () => {
  const r = await call('checkNamed', 'h on 6 qubits');
  assert.deepEqual(r.topIndices, Array.from({ length: 32 }, (_, i) => i));
});

test('random 10-qubit circuits (all gates, mat up to 5 targets) match the CPU reference', async () => {
  for (let seed = 1; seed <= 25; seed++)
    assertMatches(await call('checkRandom', 10, 80, seed, 5), `seed ${seed}`);
});

test('mat with 6 targets', async () => {
  for (let seed = 101; seed <= 103; seed++)
    assertMatches(await call('checkRandom', 8, 30, seed, 6), `seed ${seed}`);
});

test('WebGPU fused (K = 2..6) matches the unfused CPU reference', async () => {
  for (let k = 2; k <= 6; k++)
    for (let seed = 301; seed <= 303; seed++) {
      const r = await call('checkRandom', 10, 80, seed, 3, undefined, k);
      assertMatches(r, `fuse ${k}, seed ${seed}`);
      assert.equal(r.fusion.maxQubits, k);
      assert.equal(r.fusion.opsIn, 80);
      assert.ok(r.fusion.opsOut <= 80);
    }
});

test('benchmark() with fuse reports fusion and runs the fused op count', async () => {
  const circuit = randomCircuit(10, 60, 5, 3);
  const r = await call('benchmarkFused', circuit, 5);
  assert.equal(r.opsRun, r.fusion.opsOut);
  assert.equal(r.fusion.opsIn, 60);
});

test('2D dispatch (workgroup limit lowered to 3 per dimension) matches the CPU reference', async () => {
  for (let seed = 201; seed <= 205; seed++)
    assertMatches(await call('checkRandom', 10, 60, seed, 5, 3), `seed ${seed}`);
});

test('readback: false returns timings only', async () => {
  const circuit = { numQubits: 12, ops: [{ gate: 'h', targets: [0], controls: [], params: [] }] };
  const r = await call('runPlain', circuit, { readback: false });
  assert.equal(r.probabilities, null);
  assert.equal(r.top, 0);
  assert.equal(r.numQubits, 12);
  assert.ok(r.timings.totalMs >= 0);
  assert.ok(r.timings.gpuMs === null || r.timings.gpuMs >= 0);
});

test('above 20 qubits: no probabilities, top from the GPU; readback: false skips it', async () => {
  const circuit = { numQubits: 21, ops: [{ gate: 'h', targets: [20], controls: [], params: [] }] };
  const r = await call('runPlain', circuit);
  assert.equal(r.probabilities, null);
  assert.equal(r.top, 2);
  const plain = await call('runTraced', circuit, { readback: false });
  assert.equal(plain.top.length, 0);
  assert.deepEqual(plain.reads.filter((/** @type {[string, number]} */ [what]) => what !== 'timestamps'), []);
});

/** @param {any} r @param {string} label */
function assertTopMatches(r, label) {
  assert.ok(r.maxProbErr < TOL, `${label}: probability error ${r.maxProbErr}`);
  assert.ok(r.maxAmpErr < TOL, `${label}: amplitude error ${r.maxAmpErr}`);
  assert.ok(r.maxRankErr < TOL, `${label}: k-th probability error ${r.maxRankErr}`);
  assert.ok(r.sorted, `${label}: top is not sorted by probability, then index`);
  assert.ok(r.bitstrings, `${label}: bitstring does not match index`);
  assert.equal(r.topLen, r.expectedTopLen, `${label}: top length`);
  assert.equal(r.probabilities, null, `${label}: probabilities above the readback limit`);
  assert.equal(r.counts, null);
  assert.ok(r.timings.totalMs >= 0);
  assert.ok(!r.reads.some((/** @type {[string, number]} */ [what]) => what === 'state'), `${label}: read back the state`);
}

// The GPU top-state path at small n: the readback limit lowered to 4. topChunk 64 forces several
// reduction passes. The workgroup limit 6 forces 2D dispatches with idle workgroups (32 groups on a
// 6 x 6 grid at n = 12); it allows 36 workgroups, enough for every dispatch here.
const TOP_CONFIGS = [
  { maxReadbackQubits: 4 },
  { maxReadbackQubits: 4, topChunk: 64 },
  { maxReadbackQubits: 4, topChunk: 128, maxWorkgroupsPerDimension: 6 },
];

test('GPU top states: every CPU-engine test circuit, n = 8 to 12, matches the CPU reference', async () => {
  for (const opts of TOP_CONFIGS)
    for (let n = 8; n <= 12; n++)
      for (const r of await call('checkTopNamed', n, opts)) {
        assert.equal(r.info.maxReadbackQubits, 4);
        assert.equal(r.info.maxTopQubits, r.info.maxQubits);
        assertTopMatches(r, `${r.name}, n = ${n}, ${JSON.stringify(opts)}`);
      }
});

test('GPU top states: ties are ordered by index (h on 6 qubits, widened to 8)', async () => {
  for (const opts of TOP_CONFIGS) {
    const r = await call('checkTop',
      { numQubits: 8, ops: Array.from({ length: 6 }, (_, q) => ({ gate: 'h', targets: [q], controls: [], params: [] })) },
      opts);
    assert.deepEqual(r.topIndices, Array.from({ length: 32 }, (_, i) => i), JSON.stringify(opts));
  }
});

test('GPU top states: random circuits, n = 8 to 12, match the CPU reference', async () => {
  for (const opts of TOP_CONFIGS)
    for (let n = 8; n <= 12; n++)
      for (let seed = 1; seed <= 4; seed++) {
        const r = await call('checkTopRandom', n, 60, 1000 * n + seed, 5, opts);
        assertTopMatches(r, `n = ${n}, seed ${seed}, ${JSON.stringify(opts)}`);
      }
});

test('GPU top states: GHZ-22 on the default limits returns exactly the two expected states', async () => {
  const n = 22;
  const ops = [{ gate: 'h', targets: [0], controls: [], params: [] }];
  for (let q = 1; q < n; q++) ops.push({ gate: 'cx', targets: [q], controls: [q - 1], params: [] });
  const r = await call('runTraced', { numQubits: n, ops });
  assert.equal(r.info.maxReadbackQubits, 20);
  assert.equal(r.probabilities, null);
  assert.deepEqual(r.top.map((/** @type {any} */ s) => s.index), [0, 2 ** n - 1]);
  assert.deepEqual(r.top.map((/** @type {any} */ s) => s.bitstring), ['0'.repeat(n), '1'.repeat(n)]);
  for (const s of r.top) assert.ok(Math.abs(s.probability - 0.5) < TOL, `probability ${s.probability}`);
});

test('GPU top states: the readback at the largest n stays under the stated bound', async () => {
  const { info } = await call('info');
  const n = info.maxQubits;
  const r = await call('runTraced',
    { numQubits: n, ops: [{ gate: 'h', targets: [0], controls: [], params: [] }, { gate: 'h', targets: [n - 1], controls: [], params: [] }] });
  assert.equal(r.top.length, 4);
  const reads = /** @type {[string, number][]} */ (r.reads);
  assert.ok(!reads.some(([what]) => what === 'state'), 'read back the state');
  const topBytes = reads.filter(([what]) => what.startsWith('top-')).reduce((s, [, b]) => s + b, 0);
  console.log(`top readback at ${n} qubits: ${topBytes} B`);
  assert.ok(topBytes > 0 && topBytes <= TOP_READBACK_MAX_BYTES, `${topBytes} B`);
  assert.ok(TOP_READBACK_MAX_BYTES <= 33 * 1024, 'the bound stated in api.js: 32 KiB of candidates + 256 B');
});

test('seeded shot counts are identical on the WebGPU and CPU engines', async () => {
  const h = (/** @type {number} */ q) => ({ gate: 'h', targets: [q], controls: [], params: [] });
  const cx = (/** @type {number} */ t, /** @type {number} */ c) => ({ gate: 'cx', targets: [t], controls: [c], params: [] });
  const circuits = [
    { numQubits: 2, ops: [h(0), cx(1, 0)] },
    { numQubits: 4, ops: [h(0), cx(1, 0), cx(2, 1), cx(3, 2)] },
  ];
  for (const circuit of circuits)
    for (const seed of [1, 42]) {
      const r = await call('sampleBoth', circuit, 10000, seed);
      assert.ok(r.gpu && r.cpu);
      assert.deepEqual(r.gpu, r.cpu, `${circuit.numQubits} qubits, seed ${seed}`);
    }
});

// GPU sampling at small n: the readback limit lowered to 4. sampleBlockQubits 3 gives 8-qubit states
// 32 blocks; the workgroup limit 6 forces 2D dispatches with idle workgroups (32 on a 6 x 6 grid).
const SAMPLE_CONFIGS = [
  { maxReadbackQubits: 4 },
  { maxReadbackQubits: 4, sampleBlockQubits: 3 },
  { maxReadbackQubits: 4, sampleBlockQubits: 3, maxWorkgroupsPerDimension: 6 },
];
const H = (/** @type {number} */ q) => ({ gate: 'h', targets: [q], controls: [], params: [] });
const CX = (/** @type {number} */ t, /** @type {number} */ c) => ({ gate: 'cx', targets: [t], controls: [c], params: [] });
/** @param {number} n */
const ghz = (n) => ({ numQubits: n, ops: [H(0), ...Array.from({ length: n - 1 }, (_, q) => CX(q + 1, q))] });
/** @param {Record<string, number>} counts */
const total = (counts) => Object.values(counts).reduce((s, v) => s + v, 0);

/** @param {any} r @param {number} shots @param {string} label */
function assertGpuSampled(r, shots, label) {
  assert.ok(r.gpu, `${label}: no counts`);
  assert.equal(total(r.gpu), shots, `${label}: total`);
  assert.equal(r.probabilities, null, `${label}: probabilities above the readback limit`);
  const reads = /** @type {[string, number][]} */ (r.reads);
  assert.ok(!reads.some(([what]) => what === 'state'), `${label}: read back the state`);
  assert.deepEqual(reads.filter(([what]) => what === 'sample-picks'), [['sample-picks', 4 * shots]], label);
}

test('GPU sampling: the same seed gives the same counts twice; counts add up to shots', async () => {
  for (const opts of SAMPLE_CONFIGS) {
    const circuit = { numQubits: 8, ops: qftOps(8) };
    const a = await call('sampleCompare', circuit, 10000, 7, opts);
    const b = await call('sampleCompare', circuit, 10000, 7, opts);
    const c = await call('sampleCompare', circuit, 10000, 8, opts);
    const label = JSON.stringify(opts);
    assertGpuSampled(a, 10000, label);
    assert.deepEqual(a.gpu, b.gpu, label);
    assert.notDeepEqual(a.gpu, c.gpu, label);
    assert.equal(a.info.maxSamplingQubits, a.info.maxQubits);
  }
});

test('GPU sampling: Bell and GHZ-8 give only the two expected keys and the CPU counts', async () => {
  const bell = { numQubits: 8, ops: [H(0), CX(1, 0)] };
  const cases = [[bell, ['00000000', '00000011']], [ghz(8), ['00000000', '11111111']]];
  for (const opts of SAMPLE_CONFIGS)
    for (const [circuit, keys] of /** @type {[any, string[]][]} */ (cases))
      for (const seed of [1, 42]) {
        const label = `${keys[1]}, seed ${seed}, ${JSON.stringify(opts)}`;
        const r = await call('sampleCompare', circuit, 10000, seed, opts);
        assertGpuSampled(r, 10000, label);
        assert.deepEqual(Object.keys(r.gpu).sort(), keys, label);
        assert.deepEqual(r.gpu, r.cpu, label);
      }
});

test('GPU sampling: QFT-8 at 10,000 shots is uniform (chi-squared)', async () => {
  for (const opts of SAMPLE_CONFIGS) {
    const r = await call('sampleCompare', { numQubits: 8, ops: qftOps(8) }, 10000, 3, opts);
    assertGpuSampled(r, 10000, JSON.stringify(opts));
    const expected = 10000 / 256;
    let chi2 = 0;
    for (let i = 0; i < 256; i++) chi2 += ((r.gpu[i.toString(2).padStart(8, '0')] ?? 0) - expected) ** 2 / expected;
    // 255 degrees of freedom: 330.5 is the p = 0.001 point, as sampling.test.js uses for 1.
    assert.ok(chi2 < 330.5, `chi-squared ${chi2}, ${JSON.stringify(opts)}`);
  }
});

test('GPU sampling: readback: false still samples and skips the top states', async () => {
  const r = await call('sampleCompare', ghz(8), 1000, 5, SAMPLE_CONFIGS[1], { readback: false });
  assertGpuSampled(r, 1000, 'readback: false');
  assert.equal(r.top, 0);
  assert.deepEqual(r.gpu, r.cpu);
});

test('GPU sampling: 1,000,000 shots', async () => {
  const r = await call('sampleCompare', ghz(8), 1_000_000, 11, SAMPLE_CONFIGS[1]);
  assertGpuSampled(r, 1_000_000, '1e6 shots');
  assert.deepEqual(Object.keys(r.gpu).sort(), ['00000000', '11111111']);
  assert.deepEqual(r.gpu, r.cpu);
});

test('GPU sampling: GHZ-22 on the default limits at 10,000 shots gives only all-zeros and all-ones', async () => {
  const n = 22;
  const r = await call('sampleCompare', ghz(n), 10000, 1, {});
  assert.equal(r.info.maxReadbackQubits, 20);
  assertGpuSampled(r, 10000, 'GHZ-22');
  assert.deepEqual(Object.keys(r.gpu).sort(), ['0'.repeat(n), '1'.repeat(n)]);
  const blockSums = r.reads.find((/** @type {[string, number]} */ [what]) => what === 'sample-block-sums');
  assert.deepEqual(blockSums, ['sample-block-sums', 4 * 2 ** (n - 10)]);
});

test('parse() works on the WebGPU engine and matches the CPU engine', async () => {
  const ok = await call('parseBoth', 'OPENQASM 2.0;\nqreg q[2];\nh q[0];\ncx q[0],q[1];\n');
  assert.deepEqual(ok.gpu, ok.cpu);
  assert.equal(ok.gpu.errors.length, 0);
  assert.equal(ok.gpu.circuit?.numQubits, 2);
  assert.equal(ok.gpu.circuit?.ops.length, 2);
  const bad = await call('parseBoth', 'OPENQASM 2.0;\nqreg q[2];\nfoo q[0];\n');
  assert.deepEqual(bad.gpu, bad.cpu);
  assert.equal(bad.gpu.circuit, null);
  assert.equal(bad.gpu.errors.length, 1);
});

test('benchmark(): shape, invariants and gpuMs; run() afterwards still matches the CPU reference', async () => {
  const circuit = randomCircuit(10, 40, 7, 4);
  const { result: r, info, after } = await call('benchmarkThenRun', circuit, { reps: 4, warmup: 1 });
  assert.equal(r.numQubits, 10);
  assert.equal(r.opsRun, circuit.ops.length);
  assert.equal(r.reps, 4);
  assert.equal(r.wallMs.length, 4);
  assert.ok(r.wallMs.every((/** @type {number} */ ms) => ms >= 0));
  assert.ok(r.medianMs >= r.minMs);
  assert.equal(r.minMs, Math.min(...r.wallMs));
  assert.equal(r.gpuMs === null, !info.gpuTimestamps);
  if (r.gpuMs) assert.equal(r.gpuMs.length, 4);
  assertMatches(after, 'run() after benchmark()');
});

test('benchmark() on a QFT does not change what run() returns', async () => {
  const circuit = { numQubits: 8, ops: qftOps(8) };
  const { after } = await call('benchmarkThenRun', circuit, { reps: 3, warmup: 2 });
  assertMatches(after, 'qft-8');
});

test('benchmark() rejects with an AbortError when aborted between repetitions', async () => {
  const circuit = { numQubits: 14, ops: qftOps(14) };
  const { abortedWith, after } = await call('benchmarkThenRun', circuit, { reps: 3 }, 5);
  assert.equal(abortedWith, 'AbortError');
  assertMatches(after, 'run() after an aborted benchmark()');
});

test('benchmark() calls onProgress for warmup 1..W then timed 1..R, outside the timing', async () => {
  const circuit = { numQubits: 8, ops: qftOps(8) };
  const { events, wallMs, delayMs } = await call('benchmarkProgress', circuit, { reps: 3, warmup: 2 });
  assert.deepEqual(events.map((/** @type {any} */ p) => [p.phase, p.rep, p.reps]), [
    ['warmup', 1, 2], ['warmup', 2, 2], ['timed', 1, 3], ['timed', 2, 3], ['timed', 3, 3],
  ]);
  assert.ok(events.every((/** @type {any} */ p, /** @type {number} */ i) => i === 0 || p.elapsedMs >= events[i - 1].elapsedMs));
  assert.ok(events[2].elapsedMs - events[1].elapsedMs >= delayMs * 0.9, 'the awaited callback delays the next repetition');
  assert.ok(wallMs.every((/** @type {number} */ ms) => ms < delayMs), 'the callback is not in wallMs');
});

test('benchmark() rejects bad reps, warmup and circuits', async () => {
  const circuit = { numQubits: 2, ops: [{ gate: 'h', targets: [0], controls: [], params: [] }] };
  assert.match(await call('benchmarkError', circuit, { reps: 0 }), /reps must be/);
  assert.match(await call('benchmarkError', circuit, { warmup: 6 }), /warmup must be/);
  const { info } = await call('info');
  assert.match(await call('benchmarkError', { numQubits: info.maxQubits + 1, ops: [] }),
    new RegExp(`at most ${info.maxQubits} qubits`));
});

test('maxQubits defaults to 24, opts in to 26 or 28 within the device limits', async () => {
  const c = await call('caps');
  const dev = c.undefined.optInMaxQubits;
  assert.equal(c.undefined.maxQubits, Math.min(24, dev));
  assert.equal(c['24'].maxQubits, Math.min(24, dev));
  assert.equal(c['26'].maxQubits, Math.min(26, dev));
  assert.equal(c['28'].maxQubits, Math.min(28, dev));
  assert.equal(c.undefined.defaultMaxQubits, Math.min(24, dev));
  assert.ok(dev <= 28 && dev >= 24, `optInMaxQubits ${dev}`);
  assert.equal(c.undefined.bytes24, 8 * 2 ** 24);
  assert.equal(c.undefined.bytes28, 2 ** 31);
  assert.match(c.invalid, /maxQubits must be 24, 26, 28/);
});

test('circuits split across command buffers match the CPU reference', async () => {
  const n = 8;
  const circuit = randomCircuit(n, 40, 11, 4);
  for (const budget of [2 ** n, 4 * 2 ** n, 2 ** 33]) {
    const r = await call('checkSplit', circuit, budget);
    assert.ok(r.maxProbErr < TOL, `budget ${budget}: probability error ${r.maxProbErr}`);
    assert.equal(r.opsRun, 40);
  }
});

test('device loss: in-flight calls reject with DeviceLostError, info.lost, a fresh engine works', async () => {
  const r = await call('deviceLoss');
  assert.equal(r.lostBefore, false);
  assert.equal(r.lostAfter, true);
  assert.equal(r.flight.name, 'DeviceLostError', r.flight.message);
  assert.match(r.flight.message, /device was lost/);
  assert.equal(r.after, 'DeviceLostError');
  assert.equal(r.freshBackend, 'webgpu');
  assert.equal(r.freshLost, false);
  assert.ok(Math.abs(r.freshProb - 0.5) < TOL);
});

// A 28-qubit QFT needs 2 GiB of GPU memory and takes a while; run it with QSIM_LARGE=1.
test('28-qubit QFT on the opt-in cap', { skip: !process.env.QSIM_LARGE }, async () => {
  const { info } = await call('info');
  if (info.optInMaxQubits < 28) return;
  const r = await call('benchmarkQft', 28, 28, 2);
  console.log(`qft28 medianMs ${r.medianMs.toFixed(0)} (${r.opsRun} ops)`);
  assert.ok(r.medianMs > 0);
});

test('bad circuits throw clear errors', async () => {
  const { info } = await call('info');
  assert.match(await call('runError', { numQubits: info.maxQubits + 1, ops: [] }),
    new RegExp(`at most ${info.maxQubits} qubits, got ${info.maxQubits + 1}`));
  assert.match(await call('runError',
    { numQubits: 2, ops: [{ gate: 'cx', targets: [2], controls: [0], params: [] }] }),
    /qubit 2 is out of range for 2 qubits/);
  assert.match(await call('runError',
    { numQubits: 2, ops: [{ gate: 'cx', targets: [1], controls: [1], params: [] }] }), /repeated qubit/);
});
