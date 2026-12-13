// @ts-check
// WebGPU engine: an f32 (complex64) state vector on the GPU, a port of the CUDA paths in
// src/cuda/statevector.cu. One compute dispatch per op; ops run in one compute pass, and WebGPU
// orders the storage-buffer writes between dispatches.
// WebGPU globals (GPUBufferUsage, ...) are only touched inside functions, so Node can import this
// module (through api.js) without a GPU.

import { gateMatrix } from './gates.js';
import { parse as parseQasm } from './qasm.js';
import { hostLimits, sizeInfo, checkedMaxQubits, stateBytes } from './limits.js';
import { checkShots, sampleCounts } from './random.js';
import { benchmarkOptions, benchmarkResult, checkAborted } from './benchmark.js';
import { applyFusion, fuseOption } from './fusion.js';

/** @typedef {import('./api.js').Engine} Engine */
/** @typedef {import('./api.js').Circuit} Circuit */
/** @typedef {import('./api.js').Op} Op */
/** @typedef {import('./api.js').RunResult} RunResult */
/** @typedef {import('./api.js').BasisState} BasisState */
/** @typedef {import('./api.js').BenchmarkOptions} BenchmarkOptions */
/** @typedef {import('./api.js').BenchmarkResult} BenchmarkResult */

const MAX_TARGETS = 6; // dense kernel: k = 2..6 (k = 6 only reachable through 'mat')
const LOST_MESSAGE = 'The WebGPU device was lost; create a new engine';
const TOP_K = 32;
const MIN_PROBABILITY = 1e-12;
const WORKGROUP_SIZE = 64;
const PARAMS_BYTES = 80; // size of struct Params below
// One command buffer gets at most this much work, in amplitudes touched (2^n per one-target op, 2^(k-1)
// times that for a dense k-target op). 2^32 amplitudes of 8 B, read and written, is 64 GiB of memory
// traffic: about 0.2 s to 0.7 s on a GPU with 100 to 400 GB/s, under a typical 2 s OS watchdog. That
// is an estimate from bandwidth; it has not been timed on a 28-qubit QFT (see the QSIM_LARGE test).
const SUBMIT_BUDGET = 2 ** 32;

/** Thrown by engine calls when the GPU device is lost (driver reset, watchdog, dispose()).
 *  Recognise it by `err.name === 'DeviceLostError'`. */
export class DeviceLostError extends Error {
  /** @param {string} [reason] @param {string} [detail] */
  constructor(reason = 'unknown', detail = '') {
    super(`${LOST_MESSAGE} (${reason}${detail ? `: ${detail}` : ''})`);
    this.name = 'DeviceLostError';
    this.reason = reason;
  }
}

const SHADER = /* wgsl */ `
struct Params {
  k: u32,
  ctrl_mask: u32,
  mat_offset: u32,                 // first matrix entry in mats, row-major
  count: u32,                      // invocations that do work: 2^(n - k)
  sorted: array<vec4<u32>, 2>,     // target positions, ascending (where a zero bit is inserted)
  targets: array<vec4<u32>, 2>,    // target positions in matrix-index order (targets[0] = bit 0)
}

@group(0) @binding(0) var<storage, read_write> amps: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> mats: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p: Params;

const WG: u32 = ${WORKGROUP_SIZE}u;
const MAX_DIM: u32 = ${1 << MAX_TARGETS}u;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Shift the bits of i at and above pos up by one, leaving a 0 at pos.
fn insert_zero(i: u32, pos: u32) -> u32 {
  let low = i & ((1u << pos) - 1u);
  return ((i ^ low) << 1u) | low;
}

fn sorted_at(j: u32) -> u32 { return p.sorted[j / 4u][j % 4u]; }
fn target_at(j: u32) -> u32 { return p.targets[j / 4u][j % 4u]; }

// Past 65,535 workgroups the dispatch is 2D: rows of num_workgroups.x workgroups.
fn invocation(wid: vec3<u32>, lid: vec3<u32>, nwg: vec3<u32>) -> u32 {
  return (wid.y * nwg.x + wid.x) * WG + lid.x;
}

// One target: one invocation per amplitude pair.
@compute @workgroup_size(WG)
fn apply_1t(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(num_workgroups) nwg: vec3<u32>) {
  let g = invocation(wid, lid, nwg);
  if (g >= p.count) { return; }
  let t = p.sorted[0].x;
  let i0 = insert_zero(g, t);
  if ((i0 & p.ctrl_mask) != p.ctrl_mask) { return; }
  let i1 = i0 | (1u << t);
  let a0 = amps[i0];
  let a1 = amps[i1];
  let m = p.mat_offset;
  amps[i0] = cmul(mats[m], a0) + cmul(mats[m + 1u], a1);
  amps[i1] = cmul(mats[m + 2u], a0) + cmul(mats[m + 3u], a1);
}

// Dense k targets: one invocation per group of 2^k amplitudes.
@compute @workgroup_size(WG)
fn apply_kt(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(num_workgroups) nwg: vec3<u32>) {
  let g = invocation(wid, lid, nwg);
  if (g >= p.count) { return; }
  var base = g;
  for (var j = 0u; j < p.k; j++) { base = insert_zero(base, sorted_at(j)); }
  if ((base & p.ctrl_mask) != p.ctrl_mask) { return; }
  let dim = 1u << p.k;
  var offs: array<u32, MAX_DIM>;
  var inp: array<vec2<f32>, MAX_DIM>;
  for (var r = 0u; r < dim; r++) {
    var o = 0u;
    for (var b = 0u; b < p.k; b++) {
      if (((r >> b) & 1u) != 0u) { o |= 1u << target_at(b); }
    }
    offs[r] = o;
    inp[r] = amps[base | o];
  }
  for (var r = 0u; r < dim; r++) {
    let row = p.mat_offset + r * dim;
    var s = vec2<f32>(0.0, 0.0);
    for (var c = 0u; c < dim; c++) { s += cmul(mats[row + c], inp[c]); }
    amps[base | offs[r]] = s;
  }
}
`;

/** Check qubit indices and arity; returns the op's matrix.
 *  @param {Op} op @param {number} n @returns {Float64Array} */
function checkedMatrix(op, n) {
  const qubits = [...op.targets, ...op.controls];
  for (const q of qubits)
    if (!Number.isInteger(q) || q < 0 || q >= n)
      throw new Error(`${op.gate}: qubit ${q} is out of range for ${n} qubits`);
  if (new Set(qubits).size !== qubits.length) throw new Error(`${op.gate}: repeated qubit`);
  const k = op.targets.length;
  if (k < 1 || k > MAX_TARGETS) throw new Error(`${op.gate}: 1 to ${MAX_TARGETS} targets, got ${k}`);
  const m = gateMatrix(op.gate, op.params);
  if (m.length !== 2 * 4 ** k)
    throw new Error(`${op.gate}: a ${k}-target gate needs a ${1 << k}x${1 << k} matrix`);
  return m;
}

/** @param {number} bytes @returns {string} e.g. "1.0 GiB" */
function formatBytes(bytes) {
  return bytes >= 2 ** 30 ? `${(bytes / 2 ** 30).toFixed(1)} GiB` : `${(bytes / 2 ** 20).toFixed(1)} MiB`;
}

/** The `k` most likely states, sorted by probability then index, without sorting all 2^n.
 *  @param {Float32Array} amps interleaved re,im @param {Float32Array} prob @param {number} n
 *  @returns {BasisState[]} */
function topStates(amps, prob, n) {
  /** @type {number[]} */
  let cand = [];
  let threshold = MIN_PROBABILITY;
  const cmp = (/** @type {number} */ a, /** @type {number} */ b) => prob[b] - prob[a] || a - b;
  for (let i = 0; i < prob.length; i++) {
    // Indices rise, so a later state that only ties the threshold loses the tie.
    if (prob[i] < threshold || (cand.length >= TOP_K && prob[i] === threshold)) continue;
    cand.push(i);
    if (cand.length >= 4 * TOP_K) {
      cand.sort(cmp);
      cand.length = TOP_K;
      threshold = prob[cand[TOP_K - 1]];
    }
  }
  cand.sort(cmp);
  return cand.slice(0, TOP_K).map((index) => ({
    index,
    bitstring: index.toString(2).padStart(n, '0'),
    probability: prob[index],
    re: amps[2 * index],
    im: amps[2 * index + 1],
  }));
}

/** Create the WebGPU engine, or return null when there is no WebGPU adapter.
 *  `maxWorkgroupsPerDimension` lowers the 2D-dispatch threshold; tests use it to reach the 2D path
 *  with small circuits. `testMaxQubits` raises `maxQubits` past the device limit so tests can force
 *  a real GPU error; createEngine() never sets it. `maxQubits` is the opt-in cap (24, 26 or 28), within
 *  the device limits. `submitBudget` lowers SUBMIT_BUDGET so tests can split small circuits.
 *  @param {{ maxQubits?: number, maxWorkgroupsPerDimension?: number, testMaxQubits?: number, submitBudget?: number }} [opts] @returns {Promise<Engine | null>} */
export async function createWebGpuEngine(opts = {}) {
  /** @type {any} */
  const gpu = /** @type {any} */ (globalThis.navigator)?.gpu;
  if (!gpu) return null;
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return null;

  const timestamps = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({
    requiredFeatures: timestamps ? ['timestamp-query'] : [],
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  let lost = false;
  /** @type {DeviceLostError | null} */
  let lostError = null;
  // Rejects with DeviceLostError when the device is lost, so calls in flight don't wait on a dead queue.
  const lostRejection = device.lost.then((/** @type {any} */ l) => {
    lost = true;
    lostError = new DeviceLostError(l?.reason, l?.message);
    throw lostError;
  });
  lostRejection.catch(() => {});

  const limits = device.limits;
  const deviceMaxQubits = Math.floor(
    Math.log2(Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) / 8));
  const sizes = sizeInfo(deviceMaxQubits);
  const maxQubits = opts.testMaxQubits ??
    Math.min(deviceMaxQubits, checkedMaxQubits(opts.maxQubits));
  const submitBudget = opts.submitBudget ?? SUBMIT_BUDGET;
  const maxPerDim = Math.min(
    opts.maxWorkgroupsPerDimension ?? Infinity, limits.maxComputeWorkgroupsPerDimension);
  const align = limits.minUniformBufferOffsetAlignment;
  const paramsStride = Math.ceil(PARAMS_BYTES / align) * align;

  const adapterInfo = adapter.info ?? {};
  const adapterName =
    adapterInfo.description ||
    [adapterInfo.vendor, adapterInfo.architecture, adapterInfo.device].filter(Boolean).join(' ') ||
    'WebGPU adapter';

  const S = /** @type {any} */ (globalThis).GPUShaderStage;
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: S.COMPUTE, buffer: { type: 'storage' } },
      { binding: 1, visibility: S.COMPUTE, buffer: { type: 'read-only-storage' } },
      {
        binding: 2, visibility: S.COMPUTE,
        buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: PARAMS_BYTES },
      },
    ],
  });
  const module = device.createShaderModule({ code: SHADER });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const [pipe1, pipeK] = await Promise.all(['apply_1t', 'apply_kt'].map((entryPoint) =>
    device.createComputePipelineAsync({
      layout: pipelineLayout, compute: { module, entryPoint },
    })));

  /** @param {number} count invocations @returns {[number, number]} workgroups in x and y */
  function grid(count) {
    const groups = Math.ceil(count / WORKGROUP_SIZE);
    if (groups <= maxPerDim) return [groups, 1];
    const y = Math.ceil(groups / maxPerDim);
    if (y > maxPerDim) throw new Error(`dispatch of ${groups} workgroups is too large`);
    return [maxPerDim, y];
  }

  /** @type {Engine['info']} */
  const info = {
    backend: 'webgpu', adapter: adapterName, ...hostLimits(maxQubits), ...sizes,
    get lost() { return lost; },
    gpuTimestamps: timestamps,
  };

  /** Split ops into runs that each stay within the submit budget; one run when they all fit.
   *  @param {Op[]} ops @param {number} n @returns {[number, number][]} [start, end) per command buffer */
  function splitOps(ops, n) {
    /** @type {[number, number][]} */
    const runs = [];
    let start = 0, work = 0;
    ops.forEach((op, i) => {
      const cost = 2 ** n * 2 ** (op.targets.length - 1);
      if (i > start && work + cost > submitBudget) {
        runs.push([start, i]);
        start = i;
        work = 0;
      }
      work += cost;
    });
    runs.push([start, ops.length]);
    return runs;
  }

  /** Encode and submit the ops, one compute pass per command buffer. The timestamps span the first
   *  pass's start to the last pass's end. Between buffers it waits for the GPU, so a long circuit
   *  never queues more than one buffer's work.
   *  @param {Op[]} ops @param {number} n @param {any} bindGroup @param {any} querySet
   *  @param {(encoder: any) => void} finish adds commands to the last buffer */
  async function submitOps(ops, n, bindGroup, querySet, finish) {
    const runs = splitOps(ops, n);
    for (const [r, [start, end]] of runs.entries()) {
      if (lost) throw lostError ?? new DeviceLostError();
      const first = r === 0, last = r === runs.length - 1;
      const encoder = device.createCommandEncoder();
      /** @type {Record<string, any>} */
      const desc = {};
      if (querySet && (first || last)) {
        desc.timestampWrites = { querySet };
        if (first) desc.timestampWrites.beginningOfPassWriteIndex = 0;
        if (last) desc.timestampWrites.endOfPassWriteIndex = 1;
      }
      const pass = encoder.beginComputePass(desc);
      for (let j = start; j < end; j++) {
        const k = ops[j].targets.length;
        pass.setPipeline(k === 1 ? pipe1 : pipeK);
        pass.setBindGroup(0, bindGroup, [j * paramsStride]);
        pass.dispatchWorkgroups(...grid(2 ** (n - k)));
      }
      pass.end();
      if (last) finish(encoder);
      device.queue.submit([encoder.finish()]);
      if (!last) await device.queue.onSubmittedWorkDone();
    }
  }

  /** Matrices (f32, concatenated) and one uniform slot per op.
   *  @param {Op[]} ops @param {number} n */
  function packOps(ops, n) {
    const matrices = ops.map((op) => checkedMatrix(op, n));
    const mats = new Float32Array(Math.max(2, matrices.reduce((s, m) => s + m.length, 0)));
    const params = new ArrayBuffer(Math.max(1, ops.length) * paramsStride);
    let matOffset = 0;
    ops.forEach((op, i) => {
      mats.set(matrices[i], 2 * matOffset);
      const u = new Uint32Array(params, i * paramsStride, PARAMS_BYTES / 4);
      const k = op.targets.length;
      u[0] = k;
      u[1] = op.controls.reduce((mask, c) => mask | (1 << c), 0) >>> 0;
      u[2] = matOffset;
      u[3] = 2 ** (n - k);
      u.set([...op.targets].sort((a, b) => a - b), 4);
      u.set(op.targets, 12);
      matOffset += 4 ** k;
    });
    return { mats, params };
  }

  /** Runs `body` inside GPU error scopes: createBuffer, submit and mapAsync report out-of-memory and
   *  validation errors there instead of throwing, so without the scopes a call can resolve with
   *  timings for work that never happened.
   *  @template T @param {number} n @param {string} what @param {() => Promise<T>} body
   *  @returns {Promise<T>} */
  async function inErrorScopes(n, what, body) {
    if (lost) throw lostError ?? new DeviceLostError();
    const scopes = /** @type {const} */ (['out-of-memory', 'validation', 'internal']);
    for (const s of scopes) device.pushErrorScope(s);
    /** @type {T | undefined} */
    let result;
    /** @type {unknown} */
    let failure;
    try {
      result = await Promise.race([body(), lostRejection]);
    } catch (err) {
      failure = err;
    }
    if (failure instanceof DeviceLostError) throw failure;
    /** @type {Record<string, any>} */
    const errors = {};
    for (const s of [...scopes].reverse()) errors[s] = await device.popErrorScope().catch(() => null);
    if (lost) throw lostError ?? new DeviceLostError();
    if (errors['out-of-memory'])
      throw new Error(`Not enough GPU memory for a ${n}-qubit state (${formatBytes(8 * 2 ** n)})`);
    if (errors.validation)
      throw new Error(`The GPU rejected the ${n}-qubit ${what} (validation error): ${errors.validation.message}`);
    if (errors.internal)
      throw new Error(`The GPU failed during the ${n}-qubit ${what} (internal error): ${errors.internal.message}`);
    if (failure) throw failure;
    return /** @type {T} */ (result);
  }

  /** @param {Circuit} circuit @param {BenchmarkOptions} [opts] @returns {Promise<BenchmarkResult>} */
  async function timeRepetitions(circuit, opts) {
    const { reps, warmup, signal, fuse } = benchmarkOptions(opts);
    checkAborted(signal);
    const n = circuit.numQubits;
    if (!Number.isInteger(n) || n < 0) throw new Error(`numQubits must be >= 0, got ${n}`);
    if (n > maxQubits) throw new Error(`This GPU supports at most ${maxQubits} qubits, got ${n}`);
    const B = /** @type {any} */ (globalThis).GPUBufferUsage;
    const M = /** @type {any} */ (globalThis).GPUMapMode;
    const { circuit: toRun, fusion } = applyFusion(circuit, fuse);
    const ops = toRun.ops;
    const { mats, params } = packOps(ops, n);
    const bytes = 8 * 2 ** n;
    const state = device.createBuffer({ size: bytes, usage: B.STORAGE | B.COPY_DST });
    const matBuf = device.createBuffer({ size: mats.byteLength, usage: B.STORAGE | B.COPY_DST });
    const parBuf = device.createBuffer({ size: params.byteLength, usage: B.UNIFORM | B.COPY_DST });
    /** @type {any[]} */
    const temps = [state, matBuf, parBuf];
    try {
      device.queue.writeBuffer(matBuf, 0, mats);
      device.queue.writeBuffer(parBuf, 0, params);
      const bindGroup = device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: state } },
          { binding: 1, resource: { buffer: matBuf } },
          { binding: 2, resource: { buffer: parBuf, size: PARAMS_BYTES } },
        ],
      });
      let querySet = null, resolve = null, queryRead = null;
      if (timestamps) {
        querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
        resolve = device.createBuffer({ size: 16, usage: B.QUERY_RESOLVE | B.COPY_SRC });
        queryRead = device.createBuffer({ size: 16, usage: B.MAP_READ | B.COPY_DST });
        temps.push(querySet, resolve, queryRead);
      }

      /** Reset the state to |0...0> and wait, so the reset is outside the timed region. */
      const reset = async () => {
        const encoder = device.createCommandEncoder();
        encoder.clearBuffer(state);
        device.queue.submit([encoder.finish()]);
        device.queue.writeBuffer(state, 0, new Float32Array([1, 0]));
        await device.queue.onSubmittedWorkDone();
      };

      /** @type {number[]} */
      const wallMs = [];
      /** @type {number[]} */
      const gpuMs = [];
      for (let i = 0; i < warmup + reps; i++) {
        checkAborted(signal);
        if (lost) throw lostError ?? new DeviceLostError();
        await reset();
        const t0 = performance.now();
        await submitOps(ops, n, bindGroup, querySet, (encoder) => {
          if (!querySet) return;
          encoder.resolveQuerySet(querySet, 0, 2, resolve, 0);
          encoder.copyBufferToBuffer(resolve, 0, queryRead, 0, 16);
        });
        await device.queue.onSubmittedWorkDone();
        const ms = performance.now() - t0;
        if (queryRead && i >= warmup) {
          await queryRead.mapAsync(M.READ);
          const [begin, end] = new BigUint64Array(queryRead.getMappedRange());
          queryRead.unmap();
          // NaN when the implementation reports no usable timing for this repetition.
          gpuMs.push(end > begin ? Number(end - begin) / 1e6 : NaN);
        }
        if (i >= warmup) wallMs.push(ms);
      }
      return benchmarkResult(n, ops.length, wallMs, timestamps ? gpuMs : null, fusion);
    } finally {
      for (const t of temps) t.destroy();
    }
  }

  /** @param {Circuit} circuit @param {{ shots?: number, seed?: number, readback?: boolean, fuse?: number }} opts
   *  @returns {Promise<RunResult>} */
  async function execute(circuit, opts) {
    {
      const t0 = performance.now();
      const n = circuit.numQubits;
      if (!Number.isInteger(n) || n < 0) throw new Error(`numQubits must be >= 0, got ${n}`);
      if (n > maxQubits)
        throw new Error(`This GPU supports at most ${maxQubits} qubits, got ${n}`);
      const shots = opts.shots ?? 0;
      checkShots(shots, n, info.maxSamplingQubits);
      // Sampling needs the probabilities, so shots force the readback.
      const readback = (opts.readback !== false || shots > 0) && n <= info.maxReadbackQubits;
      const B = /** @type {any} */ (globalThis).GPUBufferUsage;
      const { circuit: toRun, fusion } = applyFusion(circuit, fuseOption(opts.fuse));
      const ops = toRun.ops;

      const { mats, params } = packOps(ops, n);

      const bytes = 8 * 2 ** n;
      const state = device.createBuffer({ size: bytes, usage: B.STORAGE | B.COPY_SRC | B.COPY_DST });
      const matBuf = device.createBuffer({ size: mats.byteLength, usage: B.STORAGE | B.COPY_DST });
      const parBuf = device.createBuffer({ size: params.byteLength, usage: B.UNIFORM | B.COPY_DST });
      /** @type {any[]} */
      const temps = [state, matBuf, parBuf];
      try {
        device.queue.writeBuffer(state, 0, new Float32Array([1, 0])); // |0...0>; the rest is zeroed
        device.queue.writeBuffer(matBuf, 0, mats);
        device.queue.writeBuffer(parBuf, 0, params);
        const bindGroup = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: state } },
            { binding: 1, resource: { buffer: matBuf } },
            { binding: 2, resource: { buffer: parBuf, size: PARAMS_BYTES } },
          ],
        });

        /** @type {any} */
        let querySet = null, queryRead = null, stateRead = null;
        if (timestamps) {
          querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
          temps.push(querySet);
        }
        await submitOps(ops, n, bindGroup, querySet, (encoder) => {
          if (querySet) {
            const resolve = device.createBuffer({ size: 16, usage: B.QUERY_RESOLVE | B.COPY_SRC });
            queryRead = device.createBuffer({ size: 16, usage: B.MAP_READ | B.COPY_DST });
            temps.push(resolve, queryRead);
            encoder.resolveQuerySet(querySet, 0, 2, resolve, 0);
            encoder.copyBufferToBuffer(resolve, 0, queryRead, 0, 16);
          }
          if (readback) {
            stateRead = device.createBuffer({ size: bytes, usage: B.MAP_READ | B.COPY_DST });
            temps.push(stateRead);
            encoder.copyBufferToBuffer(state, 0, stateRead, 0, bytes);
          }
        });

        const M = /** @type {any} */ (globalThis).GPUMapMode;
        await Promise.all([
          device.queue.onSubmittedWorkDone(),
          queryRead?.mapAsync(M.READ),
          stateRead?.mapAsync(M.READ),
        ]);

        /** @type {number | null} */
        let gpuMs = null;
        if (queryRead) {
          const [begin, end] = new BigUint64Array(queryRead.getMappedRange());
          // Some implementations report 0 or an end before the beginning when timing is unavailable.
          if (end > begin) gpuMs = Number(end - begin) / 1e6;
        }
        if (!stateRead)
          return {
            numQubits: n, probabilities: null, top: [], counts: null,
            timings: { totalMs: performance.now() - t0, gpuMs }, fusion,
          };

        const amps = new Float32Array(stateRead.getMappedRange().slice(0));
        const probabilities = new Float32Array(2 ** n);
        for (let i = 0; i < probabilities.length; i++)
          probabilities[i] = amps[2 * i] ** 2 + amps[2 * i + 1] ** 2;
        const top = n <= info.maxTopQubits ? topStates(amps, probabilities, n) : [];
        const counts = shots > 0 ? sampleCounts(probabilities, n, shots, opts.seed) : null;
        return {
          numQubits: n, probabilities, top, counts,
          timings: { totalMs: performance.now() - t0, gpuMs }, fusion,
        };
      } finally {
        for (const t of temps) t.destroy();
      }
    }
  }

  return {
    info,

    parse: (text) => parseQasm(text, info.maxQubits),

    /** @param {Circuit} circuit @param {{ shots?: number, seed?: number, readback?: boolean, fuse?: number }} [opts]
     *  @returns {Promise<RunResult>} */
    run(circuit, opts = {}) {
      return inErrorScopes(circuit.numQubits, 'run', () => execute(circuit, opts));
    },

    /** Warm, repeated timing of the gate pass only; see "Timing method" in docs/dev-notes/WEB.md.
     *  @param {Circuit} circuit @param {BenchmarkOptions} [opts] @returns {Promise<BenchmarkResult>} */
    benchmark(circuit, opts) {
      return inErrorScopes(circuit.numQubits, 'benchmark', () => timeRepetitions(circuit, opts));
    },

    dispose() {
      device.destroy();
    },
  };
}
