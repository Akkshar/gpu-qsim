// @ts-check
// WebGPU engine tests: serve web/, open it in headless Chromium through Playwright, and compare the
// GPU engine with the CPU reference to 1e-5. See web/README.md for how to run them.
//
// Environment:
//   QSIM_BROWSER_CHANNEL  Playwright channel: 'chromium' (Playwright's own build), 'chrome' or 'msedge';
//                         unset, the first of these that launches
//   QSIM_SWIFTSHADER=1    force Chrome's SwiftShader software adapter (what CI uses)

import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { cpuTestCircuits, qftOps, randomCircuit } from '../circuits.js';

const TOL = 1e-5;
const WEB_ROOT = fileURLToPath(new URL('../../', import.meta.url));
const TYPES = { '.js': 'text/javascript', '.html': 'text/html', '.css': 'text/css', '.json': 'application/json' };

const server = createServer(async (req, res) => {
  const path = normalize(join(WEB_ROOT, decodeURIComponent(new URL(req.url ?? '/', 'http://x').pathname)));
  if (!path.startsWith(WEB_ROOT) || path.includes(`${sep}node_modules${sep}`)) {
    res.writeHead(403).end();
    return;
  }
  try {
    const body = await readFile(path);
    res.writeHead(200, { 'content-type': TYPES[/** @type {keyof TYPES} */ (extname(path))] ?? 'application/octet-stream' });
    res.end(body);
  } catch {
    res.writeHead(404).end();
  }
});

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
  await new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(undefined)));
  const address = server.address();
  const port = typeof address === 'object' && address ? address.port : 0;
  const args = ['--enable-unsafe-webgpu'];
  if (process.platform === 'linux') args.push('--enable-features=Vulkan');
  if (process.env.QSIM_SWIFTSHADER === '1')
    args.push('--use-webgpu-adapter=swiftshader', '--use-vulkan=swiftshader', '--use-angle=swiftshader');
  // Without a channel set, use Playwright's Chromium, else an installed Chrome or Edge.
  const channels = process.env.QSIM_BROWSER_CHANNEL ? [process.env.QSIM_BROWSER_CHANNEL]
    : ['chromium', 'chrome', 'msedge'];
  for (const channel of channels) {
    try {
      browser = await chromium.launch({ channel, args });
      console.log(`browser: ${channel} ${browser.version()}`);
      break;
    } catch (err) {
      if (channel === channels[channels.length - 1]) throw err;
    }
  }
  page = await browser.newPage();
  page.on('console', (msg) => { if (msg.type() === 'error') console.error('[page]', msg.text()); });
  await page.goto(`http://127.0.0.1:${port}/test/gpu/blank.html`);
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
  assert.equal(info.maxTopQubits, n);
  assert.equal(info.maxSamplingQubits, n);
  assert.ok(info.maxReadbackQubits <= info.maxTopQubits && info.maxTopQubits <= info.maxQubits);
  assert.ok(info.maxSamplingQubits <= info.maxQubits);
  assert.equal(typeof info.gpuTimestamps, 'boolean');
});

for (const opts of [{ readback: false }, {}]) {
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

test('no readback above 20 qubits', async () => {
  const circuit = { numQubits: 21, ops: [{ gate: 'h', targets: [20], controls: [], params: [] }] };
  const r = await call('runPlain', circuit);
  assert.equal(r.probabilities, null);
  assert.equal(r.top, 0);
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

test('benchmark() rejects bad reps, warmup and circuits', async () => {
  const circuit = { numQubits: 2, ops: [{ gate: 'h', targets: [0], controls: [], params: [] }] };
  assert.match(await call('benchmarkError', circuit, { reps: 0 }), /reps must be/);
  assert.match(await call('benchmarkError', circuit, { warmup: 6 }), /warmup must be/);
  const { info } = await call('info');
  assert.match(await call('benchmarkError', { numQubits: info.maxQubits + 1, ops: [] }),
    new RegExp(`at most ${info.maxQubits} qubits`));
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
