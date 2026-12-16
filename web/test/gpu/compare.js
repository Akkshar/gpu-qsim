// @ts-check
// Runs inside the browser page that webgpu.test.js opens: runs circuits on the WebGPU engine and
// on the CPU reference, and returns the differences for the Node side to assert on.

import { createWebGpuEngine } from '../../src/engine/webgpu.js';
import { createEngine } from '../../src/engine/api.js';
import { createCpuEngine, simulate } from '../../src/engine/cpu.js';
import { cpuTestCircuits, qftOps, randomCircuit } from '../circuits.js';

/** @typedef {import('../../src/engine/api.js').Engine} Engine */
/** @typedef {import('../../src/engine/api.js').Circuit} Circuit */

/** @type {Map<string, Engine>} */
const engines = new Map();

/** @param {number | undefined} maxWorkgroupsPerDimension */
async function engineFor(maxWorkgroupsPerDimension) {
  const key = String(maxWorkgroupsPerDimension);
  let e = engines.get(key);
  if (!e) {
    const created = await createWebGpuEngine({ maxWorkgroupsPerDimension });
    if (!created) throw new Error('no WebGPU adapter in this browser');
    engines.set(key, (e = created));
  }
  return e;
}

/** @returns {Promise<{ info: Engine['info'], viaCreateEngine: string, viaPreferCpu: string }>} */
export async function info() {
  const e = await engineFor(undefined);
  const a = await createEngine();
  const b = await createEngine({ prefer: 'cpu' });
  const result = { info: e.info, viaCreateEngine: a.info.backend, viaPreferCpu: b.info.backend };
  a.dispose();
  b.dispose();
  return result;
}

/** Compare one circuit with the CPU reference.
 *  The reference is always the unfused CPU simulation.
 *  @param {Circuit} circuit @param {number} [maxWorkgroupsPerDimension] @param {number} [fuse] */
export async function check(circuit, maxWorkgroupsPerDimension, fuse) {
  const r = await (await engineFor(maxWorkgroupsPerDimension)).run(circuit, { fuse });
  const state = simulate(circuit);
  const size = 2 ** circuit.numQubits;
  const p = (/** @type {number} */ i) => state[2 * i] ** 2 + state[2 * i + 1] ** 2;
  let maxProbErr = 0, maxAmpErr = 0, expectedTopLen = 0, sorted = true;
  if (!r.probabilities || r.probabilities.length !== size) throw new Error('missing probabilities');
  for (let i = 0; i < size; i++) {
    maxProbErr = Math.max(maxProbErr, Math.abs(r.probabilities[i] - p(i)));
    if (p(i) >= 1e-12) expectedTopLen++;
  }
  r.top.forEach((s, j) => {
    maxAmpErr = Math.max(maxAmpErr, Math.abs(s.re - state[2 * s.index]),
      Math.abs(s.im - state[2 * s.index + 1]), Math.abs(s.probability - p(s.index)));
    if (s.bitstring !== s.index.toString(2).padStart(circuit.numQubits, '0')) sorted = false;
    const prev = r.top[j - 1];
    if (prev && (prev.probability < s.probability ||
                 (prev.probability === s.probability && prev.index > s.index))) sorted = false;
  });
  return {
    maxProbErr, maxAmpErr, sorted,
    topLen: r.top.length, expectedTopLen: Math.min(32, expectedTopLen),
    topIndices: r.top.map((s) => s.index), timings: r.timings, counts: r.counts, fusion: r.fusion,
  };
}

/** @typedef {{ maxReadbackQubits?: number, topChunk?: number, maxWorkgroupsPerDimension?: number,
 *              sampleBlockQubits?: number }} TopOptions */

/** @type {Map<string, { engine: Engine, reads: [string, number][] }>} */
const topEngines = new Map();

/** An engine with test options for the GPU top-state path; `reads` collects its readbacks.
 *  @param {TopOptions} opts */
async function topEngineFor(opts) {
  const key = JSON.stringify(opts);
  let entry = topEngines.get(key);
  if (!entry) {
    /** @type {[string, number][]} */
    const reads = [];
    const engine = await createWebGpuEngine({ ...opts, traceReadback: (what, bytes) => reads.push([what, bytes]) });
    if (!engine) throw new Error('no WebGPU adapter in this browser');
    topEngines.set(key, (entry = { engine, reads }));
  }
  return entry;
}

/** Run a circuit above the readback limit and compare `top` with the CPU reference: each state's
 *  probability and amplitude with the CPU's for that index, and the k-th probability with the CPU's
 *  k-th largest, so near-ties (which f32 may order either way) pass. `sorted`: ordered by the
 *  returned probabilities, then index.
 *  @param {Circuit} circuit @param {TopOptions} opts */
export async function checkTop(circuit, opts) {
  const { engine, reads } = await topEngineFor(opts);
  reads.length = 0;
  const r = await engine.run(circuit);
  const state = simulate(circuit);
  const p = (/** @type {number} */ i) => state[2 * i] ** 2 + state[2 * i + 1] ** 2;
  const cpuProbs = [];
  for (let i = 0; i < 2 ** circuit.numQubits; i++) if (p(i) >= 1e-12) cpuProbs.push(p(i));
  cpuProbs.sort((a, b) => b - a);
  let maxProbErr = 0, maxAmpErr = 0, maxRankErr = 0, sorted = true, bitstrings = true;
  r.top.forEach((s, k) => {
    maxProbErr = Math.max(maxProbErr, Math.abs(s.probability - p(s.index)));
    maxAmpErr = Math.max(maxAmpErr, Math.abs(s.re - state[2 * s.index]), Math.abs(s.im - state[2 * s.index + 1]));
    maxRankErr = Math.max(maxRankErr, Math.abs(s.probability - cpuProbs[k]));
    if (s.bitstring !== s.index.toString(2).padStart(circuit.numQubits, '0')) bitstrings = false;
    const prev = r.top[k - 1];
    if (prev && (prev.probability < s.probability ||
                 (prev.probability === s.probability && prev.index > s.index))) sorted = false;
  });
  return {
    maxProbErr, maxAmpErr, maxRankErr, sorted, bitstrings,
    topLen: r.top.length, expectedTopLen: Math.min(32, cpuProbs.length),
    topIndices: r.top.map((s) => s.index), probabilities: r.probabilities, counts: r.counts,
    timings: r.timings, reads: [...reads], info: engine.info,
  };
}

/** checkTop on every CPU-engine test circuit, widened to `n` qubits when it has fewer. With a
 *  lowered workgroup limit, circuits wider than `n` are skipped: their dispatches would not fit.
 *  @param {number} n @param {TopOptions} opts */
export async function checkTopNamed(n, opts) {
  const out = [];
  for (const { name, circuit } of cpuTestCircuits()) {
    if (opts.maxWorkgroupsPerDimension && circuit.numQubits > n) continue;
    const wide = { numQubits: Math.max(n, circuit.numQubits), ops: circuit.ops };
    out.push({ name, ...(await checkTop(wide, opts)) });
  }
  return out;
}

/** checkTop on a random circuit. @param {number} n @param {number} numOps @param {number} seed
 *  @param {number} maxMat @param {TopOptions} opts */
export async function checkTopRandom(n, numOps, seed, maxMat, opts) {
  return checkTop(randomCircuit(n, numOps, seed, maxMat), opts);
}

/** Run a circuit on the default engine with readbacks traced; returns `top` and the readbacks.
 *  @param {Circuit} circuit @param {{ readback?: boolean }} [runOpts] */
export async function runTraced(circuit, runOpts) {
  const { engine, reads } = await topEngineFor({});
  reads.length = 0;
  const r = await engine.run(circuit, runOpts);
  return { top: r.top, probabilities: r.probabilities, reads: [...reads], info: engine.info };
}

/** @param {string} name */
export async function checkNamed(name) {
  const entry = cpuTestCircuits().find((c) => c.name === name);
  if (!entry) throw new Error(`no circuit named ${name}`);
  return check(entry.circuit);
}

/** @param {number} n @param {number} numOps @param {number} seed @param {number} maxMat
 *  @param {number} [maxWorkgroupsPerDimension] @param {number} [fuse] */
export async function checkRandom(n, numOps, seed, maxMat, maxWorkgroupsPerDimension, fuse) {
  return check(randomCircuit(n, numOps, seed, maxMat), maxWorkgroupsPerDimension, fuse);
}

/** benchmark() with a fuse option on the WebGPU engine. @param {Circuit} circuit @param {number} fuse */
export async function benchmarkFused(circuit, fuse) {
  const r = await (await engineFor(undefined)).benchmark(circuit, { reps: 2, warmup: 0, fuse });
  return { opsRun: r.opsRun, fusion: r.fusion, medianMs: r.medianMs };
}

/** Run without comparing; returns the result minus the big arrays.
 *  @param {Circuit} circuit @param {{ readback?: boolean }} [opts] */
export async function runPlain(circuit, opts) {
  const r = await (await engineFor(undefined)).run(circuit, opts);
  return { probabilities: r.probabilities === null ? null : r.probabilities.length, top: r.top.length,
           timings: r.timings, numQubits: r.numQubits };
}

/** Run with `amplitudes: true` and compare with the CPU reference and with `probabilities`.
 *  @param {Circuit} circuit @param {{ readback?: boolean, shots?: number }} [runOpts] */
export async function checkAmplitudes(circuit, runOpts) {
  const r = await (await engineFor(undefined)).run(circuit, { ...runOpts, amplitudes: true });
  if (!r.amplitudes) return { isNull: true, length: 0, maxAmpErr: 0, maxProbErr: 0 };
  const state = simulate(circuit);
  let maxAmpErr = 0, maxProbErr = 0;
  for (let i = 0; i < r.amplitudes.length; i++)
    maxAmpErr = Math.max(maxAmpErr, Math.abs(r.amplitudes[i] - state[i]));
  for (let i = 0; i < r.amplitudes.length / 2; i++)
    maxProbErr = Math.max(maxProbErr, Math.abs(
      r.amplitudes[2 * i] ** 2 + r.amplitudes[2 * i + 1] ** 2 - (r.probabilities?.[i] ?? NaN)));
  return { isNull: false, length: r.amplitudes.length, maxAmpErr, maxProbErr };
}

/** Amplitudes above the readback limit, and when not asked. @param {Circuit} circuit */
export async function amplitudesNullCases(circuit) {
  const e = await engineFor(undefined);
  const low = await createWebGpuEngine({ maxReadbackQubits: circuit.numQubits - 1 });
  if (!low) throw new Error('no WebGPU adapter in this browser');
  try {
    return {
      notAsked: (await e.run(circuit)).amplitudes === null,
      aboveLimit: (await low.run(circuit, { amplitudes: true })).amplitudes === null,
    };
  } finally {
    low.dispose();
  }
}

/** Counts from the WebGPU engine and the CPU engine for the same shots and seed.
 *  @param {Circuit} circuit @param {number} shots @param {number} seed */
export async function sampleBoth(circuit, shots, seed) {
  const gpu = await (await engineFor(undefined)).run(circuit, { shots, seed });
  const cpu = await createCpuEngine().run(circuit, { shots, seed });
  return { gpu: gpu.counts, cpu: cpu.counts };
}

/** Counts from a WebGPU engine with test options (readbacks traced) and, up to 16 qubits, from the
 *  CPU engine, for the same shots and seed.
 *  @param {Circuit} circuit @param {number} shots @param {number} seed @param {TopOptions} opts
 *  @param {{ readback?: boolean }} [runOpts] */
export async function sampleCompare(circuit, shots, seed, opts, runOpts) {
  const { engine, reads } = await topEngineFor(opts);
  reads.length = 0;
  const r = await engine.run(circuit, { ...runOpts, shots, seed });
  const cpu = circuit.numQubits <= 16 ? (await createCpuEngine().run(circuit, { shots, seed })).counts : null;
  return {
    gpu: r.counts, cpu, reads: [...reads], top: r.top.length,
    probabilities: r.probabilities === null ? null : r.probabilities.length, info: engine.info,
  };
}

/** Parse the same QASM text on the WebGPU and CPU engines.
 *  @param {string} source */
export async function parseBoth(source) {
  const gpu = (await engineFor(undefined)).parse(source);
  const cpu = createCpuEngine().parse(source);
  return { gpu, cpu };
}

/** Runs a state twice the device's buffer limit on an engine whose maxQubits is raised past it, then
 *  a small circuit on the same engine. Returns each outcome as an error message or null.
 *  @param {{ readback?: boolean, shots?: number }} opts */
export async function forcedGpuError(opts) {
  const real = await engineFor(undefined);
  const big = real.info.optInMaxQubits;
  const e = await createWebGpuEngine({ testMaxQubits: big + 4 });
  if (!e) throw new Error('no WebGPU adapter in this browser');
  const h = (/** @type {number} */ q) => ({ gate: 'h', targets: [q], controls: [], params: [] });
  const attempt = async (/** @type {Circuit} */ circuit) => {
    try {
      await e.run(circuit, opts);
      return null;
    } catch (err) {
      return String(/** @type {Error} */ (err).message);
    }
  };
  const result = {
    maxQubits: e.info.maxQubits,
    tooBig: await attempt({ numQubits: big + 2, ops: [h(0)] }),
    afterwards: await attempt({ numQubits: 4, ops: [h(0)] }),
  };
  e.dispose();
  return result;
}

/** Benchmark a circuit, then run() it and compare with the CPU reference (no state may leak).
 *  @param {Circuit} circuit @param {import('../../src/engine/api.js').BenchmarkOptions} opts
 *  @param {number} [abortAfterMs] when set, first start a benchmark that is aborted after this long */
export async function benchmarkThenRun(circuit, opts, abortAfterMs) {
  const e = await engineFor(undefined);
  let abortedWith = null;
  if (abortAfterMs !== undefined) {
    const controller = new AbortController();
    // Fifty repetitions take far longer than the timer, so the abort lands between two of them.
    setTimeout(() => controller.abort(), abortAfterMs);
    try {
      await e.benchmark(circuit, { ...opts, reps: 50, signal: controller.signal });
    } catch (err) {
      abortedWith = /** @type {Error} */ (err).name;
    }
  }
  const result = await e.benchmark(circuit, opts);
  const after = await check(circuit);
  return { result, abortedWith, info: e.info, after };
}

/** The onProgress events of a benchmark, with an awaited callback on the second one.
 *  @param {Circuit} circuit @param {{ reps: number, warmup: number }} opts */
export async function benchmarkProgress(circuit, opts) {
  const e = await engineFor(undefined);
  /** @type {import('../../src/engine/api.js').BenchmarkProgress[]} */
  const events = [];
  const delayMs = 100;
  const r = await e.benchmark(circuit, {
    ...opts,
    onProgress: async (p) => {
      events.push(p);
      if (events.length === 2) await new Promise((resolve) => setTimeout(resolve, delayMs));
    },
  });
  return { events, wallMs: r.wallMs, delayMs };
}

/** The error message of a failing benchmark, or null. @param {Circuit} circuit @param {any} opts */
export async function benchmarkError(circuit, opts) {
  try {
    await (await engineFor(undefined)).benchmark(circuit, opts);
    return null;
  } catch (err) {
    return String(/** @type {Error} */ (err).message);
  }
}

/** The error message of a failing run, or null if it succeeds. @param {Circuit} circuit */
export async function runError(circuit) {
  try {
    await (await engineFor(undefined)).run(circuit);
    return null;
  } catch (err) {
    return String(/** @type {Error} */ (err).message);
  }
}

/** The size caps with and without the opt-in, and what an invalid opt-in does. */
export async function caps() {
  const out = /** @type {Record<string, any>} */ ({});
  for (const q of [undefined, 24, 26, 28]) {
    const e = await createEngine({ maxQubits: q });
    const { info } = e;
    out[String(q)] = {
      backend: info.backend, maxQubits: info.maxQubits, defaultMaxQubits: info.defaultMaxQubits,
      optInMaxQubits: info.optInMaxQubits, bytes24: info.stateBytes(24), bytes28: info.stateBytes(28),
    };
    e.dispose();
  }
  try {
    await createEngine({ maxQubits: 25 });
    out.invalid = null;
  } catch (err) {
    out.invalid = String(/** @type {Error} */ (err).message);
  }
  return out;
}

/** Run a circuit with a tiny submit budget, so it is split across command buffers, and compare it
 *  with the CPU reference. @param {Circuit} circuit @param {number} budget */
export async function checkSplit(circuit, budget) {
  const e = await createWebGpuEngine({ submitBudget: budget });
  if (!e) throw new Error('no WebGPU adapter in this browser');
  const r = await e.run(circuit);
  const b = await e.benchmark(circuit, { reps: 2, warmup: 0 });
  const state = simulate(circuit);
  let maxProbErr = 0;
  for (let i = 0; i < 2 ** circuit.numQubits; i++)
    maxProbErr = Math.max(maxProbErr,
      Math.abs(/** @type {Float32Array} */ (r.probabilities)[i] - (state[2 * i] ** 2 + state[2 * i + 1] ** 2)));
  e.dispose();
  return { maxProbErr, opsRun: b.opsRun, gpuMs: r.timings.gpuMs };
}

/** Destroy the device while a benchmark is in flight, then try the dead engine and a fresh one. */
export async function deviceLoss() {
  const e = await createWebGpuEngine();
  if (!e) throw new Error('no WebGPU adapter in this browser');
  const qft = { numQubits: 20, ops: qftOps(20) };
  const inFlight = e.benchmark(qft, { reps: 50, warmup: 0 }).then(
    () => ({ name: null, message: 'resolved' }),
    (/** @type {Error} */ err) => ({ name: err.name, message: err.message }));
  await new Promise((r) => setTimeout(r, 20));
  const lostBefore = e.info.lost;
  e.dispose();
  const flight = await inFlight;
  const after = await e.run({ numQubits: 2, ops: [] }).then(
    () => null, (/** @type {Error} */ err) => err.name);
  const fresh = await createEngine();
  const ok = await fresh.run({ numQubits: 3, ops: [{ gate: 'h', targets: [0], controls: [], params: [] }] });
  const result = {
    lostBefore, lostAfter: e.info.lost, flight, after,
    freshBackend: fresh.info.backend, freshLost: fresh.info.lost, freshProb: ok.probabilities?.[1],
  };
  fresh.dispose();
  return result;
}

/** Warm benchmark of an n-qubit QFT on an engine with the given opt-in cap.
 *  @param {number} n @param {number} maxQubits @param {number} reps */
export async function benchmarkQft(n, maxQubits, reps) {
  const e = await createWebGpuEngine({ maxQubits });
  if (!e) throw new Error('no WebGPU adapter in this browser');
  const r = await e.benchmark({ numQubits: n, ops: qftOps(n) }, { reps, warmup: 1 });
  e.dispose();
  return { medianMs: r.medianMs, minMs: r.minMs, wallMs: r.wallMs, opsRun: r.opsRun };
}
