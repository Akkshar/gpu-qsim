// @ts-check
// WebGPU engine: an f32 (complex64) state vector on the GPU, a port of the CUDA paths in
// src/cuda/statevector.cu. One compute dispatch per op; ops run in one compute pass, and WebGPU
// orders the storage-buffer writes between dispatches.
// WebGPU globals (GPUBufferUsage, ...) are only touched inside functions, so Node can import this
// module (through api.js) without a GPU.

import { gateMatrix } from './gates.js';
import { parse as parseQasm } from './qasm.js';
import { gpuLimits, sizeInfo, checkedMaxQubits } from './limits.js';
import { checkShots, countIndices, drawBlockShots, sampleCounts } from './random.js';
import { benchmarkOptions, benchmarkResult, checkAborted, reportProgress } from './benchmark.js';
import { checkQubits, createBusyGuard, runOptions } from './args.js';
import { applyFusion } from './fusion.js';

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
// Top states above the readback limit: each reduction pass gives every workgroup TOP_CHUNK inputs
// (amplitudes, then candidates) and writes its TOP_K best as candidates, until at most TOP_CHUNK
// candidates remain. The host reads those back, merges them and fetches the winners' amplitudes.
const TOP_CHUNK = 4096;
const REDUCE_WG = 32; // workgroup memory: REDUCE_WG * TOP_K candidates of 8 B = 8 KiB
const CANDIDATE_BYTES = 8; // vec2<u32>: index, probability as f32 bits
const REDUCE_PARAMS_BYTES = 16; // size of struct ReduceParams
const NO_INDEX = 0xffffffff;
/** Most bytes the top-state path reads back for any n: the candidates plus TOP_K amplitudes. */
export const TOP_READBACK_MAX_BYTES = TOP_CHUNK * CANDIDATE_BYTES + TOP_K * 8;
// Shots above the readback limit: the GPU sums the probabilities of each block of 2^SAMPLE_BLOCK_QUBITS
// amplitudes (1 MiB of block sums at 28 qubits), the host draws the shots over the blocks, and one
// workgroup per block that got shots finds each shot's state inside it.
const SAMPLE_BLOCK_QUBITS = 10;
const SAMPLE_WG = 256;
const SAMPLE_PARAMS_BYTES = 16; // size of struct SampleParams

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

// One reduction pass: workgroup g takes inputs [g * chunk, (g + 1) * chunk) and writes its K best
// candidates, best first, to cand_out[g * K ..]. "Best" is the order of the host path: higher
// probability, then lower index. Probabilities are never negative, so their f32 bits compare as u32.
// Unused slots hold NONE, which every real candidate beats.
const REDUCE_SHADER = /* wgsl */ `
struct ReduceParams {
  count: u32,   // inputs
  chunk: u32,   // inputs per workgroup
  groups: u32,  // workgroups that do work
  pad: u32,
}

@group(0) @binding(0) var<storage, read> amps: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> cand_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> cand_out: array<vec2<u32>>;
@group(0) @binding(3) var<uniform> rp: ReduceParams;

const K: u32 = ${TOP_K}u;
const RWG: u32 = ${REDUCE_WG}u;
const MIN_P: f32 = ${MIN_PROBABILITY};
const NONE = vec2<u32>(${NO_INDEX}u, 0u);

var<private> best: array<vec2<u32>, ${TOP_K}>;
var<workgroup> lists: array<vec2<u32>, ${REDUCE_WG * TOP_K}>;

fn better(a: vec2<u32>, b: vec2<u32>) -> bool {
  return a.y > b.y || (a.y == b.y && a.x < b.x);
}

// Put c into this invocation's sorted list if it beats the last entry.
fn offer(c: vec2<u32>) {
  if (!better(c, best[K - 1u])) { return; }
  var j = K - 1u;
  while (j > 0u && better(c, best[j - 1u])) {
    best[j] = best[j - 1u];
    j--;
  }
  best[j] = c;
}

fn clear_best() {
  for (var j = 0u; j < K; j++) { best[j] = NONE; }
}

// Merge the invocations' lists pairwise in workgroup memory, then store the workgroup's K best.
fn merge_and_store(g: u32, lid: u32) {
  for (var j = 0u; j < K; j++) { lists[lid * K + j] = best[j]; }
  workgroupBarrier();
  for (var s = 1u; s < RWG; s *= 2u) {
    if (lid % (2u * s) == 0u) {
      let a0 = lid * K;
      let b0 = (lid + s) * K;
      var a = 0u;
      var b = 0u;
      for (var j = 0u; j < K; j++) {
        let x = lists[a0 + a];
        let y = lists[b0 + b];
        if (better(y, x)) { best[j] = y; b++; } else { best[j] = x; a++; }
      }
      for (var j = 0u; j < K; j++) { lists[a0 + j] = best[j]; }
    }
    workgroupBarrier();
  }
  if (lid < K) { cand_out[g * K + lid] = lists[lid]; }
}

// First pass: the inputs are amplitudes; states below MIN_P are never candidates.
@compute @workgroup_size(RWG)
fn top_amps(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(num_workgroups) nwg: vec3<u32>) {
  let g = wid.y * nwg.x + wid.x;
  if (g >= rp.groups) { return; }
  clear_best();
  let hi = min(g * rp.chunk + rp.chunk, rp.count);
  for (var i = g * rp.chunk + lid.x; i < hi; i += RWG) {
    let a = amps[i];
    let p = dot(a, a);
    if (p >= MIN_P) { offer(vec2<u32>(i, bitcast<u32>(p))); }
  }
  merge_and_store(g, lid.x);
}

// Later passes: the inputs are the previous pass's candidates.
@compute @workgroup_size(RWG)
fn top_cands(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
             @builtin(num_workgroups) nwg: vec3<u32>) {
  let g = wid.y * nwg.x + wid.x;
  if (g >= rp.groups) { return; }
  clear_best();
  let hi = min(g * rp.chunk + rp.chunk, rp.count);
  for (var i = g * rp.chunk + lid.x; i < hi; i += RWG) { offer(cand_in[i]); }
  merge_and_store(g, lid.x);
}
`;

// Hierarchical sampling. Both kernels build the same f32 inclusive prefix of one block's
// probabilities in workgroup memory: each invocation sums a contiguous chunk in order, then the
// chunk totals are scanned. block_sums stores each block's total; sample_blocks takes the blocks
// that got shots, with each shot's residual (the host's uniform minus the blocks before it, rounded
// down to f32), and picks the first state whose prefix exceeds the residual. When rounding leaves a
// residual at or above the block's total, it picks the block's last state with nonzero probability.
const SAMPLE_SHADER = /* wgsl */ `
struct SampleParams {
  len: u32,     // amplitudes per block: a power of two, at most MAX_BLOCK
  groups: u32,  // workgroups that do work: blocks (block_sums) or blocks with shots (sample_blocks)
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<storage, read> amps: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> sums: array<f32>;
@group(0) @binding(2) var<storage, read> hits: array<vec4<u32>>;  // block, first shot, end shot, unused
@group(0) @binding(3) var<storage, read> residuals: array<f32>;
@group(0) @binding(4) var<storage, read_write> picks: array<u32>;
@group(0) @binding(5) var<uniform> sp: SampleParams;

const SWG: u32 = ${SAMPLE_WG}u;
const MAX_BLOCK: u32 = ${1 << SAMPLE_BLOCK_QUBITS}u;

var<workgroup> pre: array<f32, MAX_BLOCK>;
var<workgroup> part: array<f32, SWG>;
var<workgroup> last_nz: atomic<u32>;  // workgroup memory starts zeroed

// Fill pre[0 .. sp.len) with the inclusive prefix of block g's probabilities; returns its total.
fn scan_block(g: u32, lid: u32) -> f32 {
  let base = g * sp.len;
  let chunk = (sp.len + SWG - 1u) / SWG;
  let lo = min(lid * chunk, sp.len);
  let hi = min(lo + chunk, sp.len);
  var s = 0.0;
  for (var i = lo; i < hi; i++) {
    let a = amps[base + i];
    let p = dot(a, a);
    if (p > 0.0) { atomicMax(&last_nz, i); }
    s += p;
    pre[i] = s;
  }
  part[lid] = s;
  workgroupBarrier();
  for (var off = 1u; off < SWG; off *= 2u) {
    var v = part[lid];
    if (lid >= off) { v += part[lid - off]; }
    workgroupBarrier();
    part[lid] = v;
    workgroupBarrier();
  }
  if (lid > 0u) {
    let before = part[lid - 1u];
    for (var i = lo; i < hi; i++) { pre[i] += before; }
  }
  workgroupBarrier();
  return part[SWG - 1u];
}

@compute @workgroup_size(SWG)
fn block_sums(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
              @builtin(num_workgroups) nwg: vec3<u32>) {
  let g = wid.y * nwg.x + wid.x;
  if (g >= sp.groups) { return; }
  let total = scan_block(g, lid.x);
  if (lid.x == 0u) { sums[g] = total; }
}

@compute @workgroup_size(SWG)
fn sample_blocks(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
                 @builtin(num_workgroups) nwg: vec3<u32>) {
  let g = wid.y * nwg.x + wid.x;
  if (g >= sp.groups) { return; }
  let h = hits[g];
  scan_block(h.x, lid.x);
  let fallback = atomicLoad(&last_nz);
  for (var s = h.y + lid.x; s < h.z; s += SWG) {
    let r = residuals[s];
    var lo = 0u;
    var hi = sp.len;
    while (lo < hi) {
      let mid = (lo + hi) / 2u;
      if (pre[mid] > r) { hi = mid; } else { lo = mid + 1u; }
    }
    picks[s] = h.x * sp.len + select(lo, fallback, lo == sp.len);
  }
}
`;

/** The reduction passes for 2^n amplitudes: pass i reduces `count` inputs with `groups`
 *  workgroups to `groups * TOP_K` candidates, and the last pass leaves `readbackEntries`.
 *  @param {number} n @param {number} [chunk] @returns {{ passes: { count: number, groups: number }[], readbackEntries: number }} */
export function topReductionPlan(n, chunk = TOP_CHUNK) {
  if (chunk < 2 * TOP_K || chunk % REDUCE_WG !== 0)
    throw new Error(`top chunk must be a multiple of ${REDUCE_WG} and at least ${2 * TOP_K}`);
  const passes = [];
  let count = 2 ** n;
  do {
    const groups = Math.ceil(count / chunk);
    passes.push({ count, groups });
    count = groups * TOP_K;
  } while (count > chunk);
  return { passes, readbackEntries: count };
}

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
 *  Also for tests: `maxReadbackQubits` lowers the readback limit so the GPU top-state path runs at
 *  small n, `topChunk` lowers TOP_CHUNK so it takes several passes, `sampleBlockQubits` (1 to 10)
 *  shrinks the sampling blocks so small states have many, and `traceReadback` is called with the
 *  size of every buffer the engine reads back.
 *  @param {{ maxQubits?: number, maxWorkgroupsPerDimension?: number, testMaxQubits?: number, submitBudget?: number,
 *            maxReadbackQubits?: number, topChunk?: number, sampleBlockQubits?: number,
 *            traceReadback?: (what: string, bytes: number) => void }} [opts]
 *  @returns {Promise<Engine | null>} */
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
  const topChunk = opts.topChunk ?? TOP_CHUNK;
  topReductionPlan(0, topChunk); // checks topChunk
  const sampleBlockQubits = opts.sampleBlockQubits ?? SAMPLE_BLOCK_QUBITS;
  if (!Number.isInteger(sampleBlockQubits) || sampleBlockQubits < 1 || sampleBlockQubits > SAMPLE_BLOCK_QUBITS)
    throw new Error(`sampleBlockQubits must be 1 to ${SAMPLE_BLOCK_QUBITS}`);
  const trace = opts.traceReadback ?? (() => {});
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
  const reduceModule = device.createShaderModule({ code: REDUCE_SHADER });
  const sampleModule = device.createShaderModule({ code: SAMPLE_SHADER });
  const [pipe1, pipeK, topAmps, topCands, blockSums, sampleBlocks] = await Promise.all([
    ...['apply_1t', 'apply_kt'].map((entryPoint) => device.createComputePipelineAsync({
      layout: pipelineLayout, compute: { module, entryPoint },
    })),
    ...['top_amps', 'top_cands'].map((entryPoint) => device.createComputePipelineAsync({
      layout: 'auto', compute: { module: reduceModule, entryPoint },
    })),
    ...['block_sums', 'sample_blocks'].map((entryPoint) => device.createComputePipelineAsync({
      layout: 'auto', compute: { module: sampleModule, entryPoint },
    })),
  ]).catch((err) => {
    device.destroy(); // no engine will own it, and createEngine() falls back to the CPU one
    throw err;
  });

  /** @param {number} count invocations @returns {[number, number]} workgroups in x and y */
  function grid(count) {
    return gridOf(Math.ceil(count / WORKGROUP_SIZE));
  }

  /** @param {number} groups workgroups @returns {[number, number]} workgroups in x and y */
  function gridOf(groups) {
    if (groups <= maxPerDim) return [groups, 1];
    const y = Math.ceil(groups / maxPerDim);
    if (y > maxPerDim) throw new Error(`dispatch of ${groups} workgroups is too large`);
    return [maxPerDim, y];
  }

  /** @type {Engine['info']} */
  const info = {
    backend: 'webgpu', adapter: adapterName, ...gpuLimits(maxQubits, opts.maxReadbackQubits), ...sizes,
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
   *  @param {(encoder: any) => void} finish adds commands to the last buffer
   *  @param {AbortSignal} [signal] checked before each submission */
  async function submitOps(ops, n, bindGroup, querySet, finish, signal) {
    const runs = splitOps(ops, n);
    for (const [r, [start, end]] of runs.entries()) {
      if (lost) throw lostError ?? new DeviceLostError();
      checkAborted(signal, 'run()');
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

  /** Encode the top-state reduction of `state` in its own compute pass (outside the timestamps) and
   *  copy the last pass's candidates to a mappable buffer, which it returns.
   *  @param {any} encoder @param {any} state @param {number} n @param {any[]} temps gets the new buffers */
  function encodeTop(encoder, state, n, temps) {
    const B = /** @type {any} */ (globalThis).GPUBufferUsage;
    const { passes, readbackEntries } = topReductionPlan(n, topChunk);
    const params = new Uint32Array(passes.length * paramsStride / 4);
    passes.forEach(({ count, groups }, i) => params.set([count, topChunk, groups, 0], i * paramsStride / 4));
    const parBuf = device.createBuffer({ size: params.byteLength, usage: B.UNIFORM | B.COPY_DST });
    temps.push(parBuf);
    device.queue.writeBuffer(parBuf, 0, params);
    const pass = encoder.beginComputePass();
    /** @type {any} */
    let input = state;
    passes.forEach(({ groups }, i) => {
      const output = device.createBuffer({
        size: groups * TOP_K * CANDIDATE_BYTES, usage: B.STORAGE | B.COPY_SRC });
      temps.push(output);
      const pipeline = i === 0 ? topAmps : topCands;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: i === 0 ? 0 : 1, resource: { buffer: input } },
          { binding: 2, resource: { buffer: output } },
          { binding: 3, resource: { buffer: parBuf, offset: i * paramsStride, size: REDUCE_PARAMS_BYTES } },
        ],
      }));
      pass.dispatchWorkgroups(...gridOf(groups));
      input = output;
    });
    pass.end();
    const bytes = readbackEntries * CANDIDATE_BYTES;
    const read = device.createBuffer({ size: bytes, usage: B.MAP_READ | B.COPY_DST });
    temps.push(read);
    encoder.copyBufferToBuffer(input, 0, read, 0, bytes);
    return read;
  }

  /** Merge the mapped candidates, fetch the winners' amplitudes from `state`, and build `top` with
   *  probabilities computed as on the readback path.
   *  @param {any} candRead mapped @param {any} state @param {number} n @param {any[]} temps
   *  @returns {Promise<BasisState[]>} */
  async function topFromCandidates(candRead, state, n, temps) {
    const raw = new Uint32Array(candRead.getMappedRange().slice(0));
    trace('top-candidates', raw.byteLength);
    const prob = new Float32Array(raw.buffer);
    /** @type {number[]} */
    const slots = [];
    for (let j = 0; j < raw.length; j += 2) if (raw[j] !== NO_INDEX) slots.push(j);
    slots.sort((a, b) => prob[b + 1] - prob[a + 1] || raw[a] - raw[b]);
    const winners = slots.slice(0, TOP_K).map((j) => raw[j]);
    if (winners.length === 0) return [];

    const B = /** @type {any} */ (globalThis).GPUBufferUsage;
    const M = /** @type {any} */ (globalThis).GPUMapMode;
    const ampRead = device.createBuffer({ size: 8 * winners.length, usage: B.MAP_READ | B.COPY_DST });
    temps.push(ampRead);
    const encoder = device.createCommandEncoder();
    winners.forEach((index, j) => encoder.copyBufferToBuffer(state, 8 * index, ampRead, 8 * j, 8));
    device.queue.submit([encoder.finish()]);
    await ampRead.mapAsync(M.READ);
    const amps = new Float32Array(ampRead.getMappedRange().slice(0));
    trace('top-amplitudes', amps.byteLength);
    const top = winners.map((index, j) => ({
      index,
      bitstring: index.toString(2).padStart(n, '0'),
      probability: Math.fround(amps[2 * j] ** 2 + amps[2 * j + 1] ** 2),
      re: amps[2 * j],
      im: amps[2 * j + 1],
    }));
    return top
      .filter((s) => s.probability >= MIN_PROBABILITY)
      .sort((a, b) => b.probability - a.probability || a.index - b.index);
  }

  /** A uniform buffer holding SampleParams. @param {number} len @param {number} groups @param {any[]} temps */
  function sampleParams(len, groups, temps) {
    const B = /** @type {any} */ (globalThis).GPUBufferUsage;
    const buf = device.createBuffer({ size: SAMPLE_PARAMS_BYTES, usage: B.UNIFORM | B.COPY_DST });
    temps.push(buf);
    device.queue.writeBuffer(buf, 0, new Uint32Array([len, groups, 0, 0]));
    return buf;
  }

  /** @param {any} pipeline @param {Record<number, any>} buffers by binding */
  function bindBuffers(pipeline, buffers) {
    return device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: Object.entries(buffers).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } })),
    });
  }

  /** Amplitudes per sampling block for an n-qubit state. @param {number} n */
  function sampleBlockLength(n) {
    return 2 ** Math.min(n, sampleBlockQubits);
  }

  /** Encode the block sums of `state` in their own compute pass and copy them to a mappable buffer,
   *  which it returns. @param {any} encoder @param {any} state @param {number} n @param {any[]} temps */
  function encodeBlockSums(encoder, state, n, temps) {
    const B = /** @type {any} */ (globalThis).GPUBufferUsage;
    const len = sampleBlockLength(n);
    const blocks = 2 ** n / len;
    const sums = device.createBuffer({ size: 4 * blocks, usage: B.STORAGE | B.COPY_SRC });
    const read = device.createBuffer({ size: 4 * blocks, usage: B.MAP_READ | B.COPY_DST });
    temps.push(sums, read);
    const pass = encoder.beginComputePass();
    pass.setPipeline(blockSums);
    pass.setBindGroup(0, bindBuffers(blockSums, { 0: state, 1: sums, 5: sampleParams(len, blocks, temps) }));
    pass.dispatchWorkgroups(...gridOf(blocks));
    pass.end();
    encoder.copyBufferToBuffer(sums, 0, read, 0, 4 * blocks);
    return read;
  }

  /** Draw the shots over the mapped block sums on the host, find their states on the GPU, and count them.
   *  @param {any} sumsRead mapped @param {any} state @param {number} n @param {number} shots
   *  @param {number | undefined} seed @param {any[]} temps @returns {Promise<Record<string, number>>} */
  async function countsFromBlocks(sumsRead, state, n, shots, seed, temps) {
    const sums = new Float32Array(sumsRead.getMappedRange().slice(0));
    trace('sample-block-sums', sums.byteLength);
    const { blocks, starts, residuals } = drawBlockShots(sums, shots, seed);
    const hits = new Uint32Array(4 * blocks.length);
    blocks.forEach((b, j) => hits.set([b, starts[j], starts[j + 1]], 4 * j));

    const B = /** @type {any} */ (globalThis).GPUBufferUsage;
    const M = /** @type {any} */ (globalThis).GPUMapMode;
    const hitBuf = device.createBuffer({ size: hits.byteLength, usage: B.STORAGE | B.COPY_DST });
    const resBuf = device.createBuffer({ size: residuals.byteLength, usage: B.STORAGE | B.COPY_DST });
    const pickBuf = device.createBuffer({ size: 4 * shots, usage: B.STORAGE | B.COPY_SRC });
    const pickRead = device.createBuffer({ size: 4 * shots, usage: B.MAP_READ | B.COPY_DST });
    temps.push(hitBuf, resBuf, pickBuf, pickRead);
    device.queue.writeBuffer(hitBuf, 0, hits);
    device.queue.writeBuffer(resBuf, 0, residuals);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(sampleBlocks);
    pass.setBindGroup(0, bindBuffers(sampleBlocks, {
      0: state, 2: hitBuf, 3: resBuf, 4: pickBuf, 5: sampleParams(sampleBlockLength(n), blocks.length, temps),
    }));
    pass.dispatchWorkgroups(...gridOf(blocks.length));
    pass.end();
    encoder.copyBufferToBuffer(pickBuf, 0, pickRead, 0, 4 * shots);
    device.queue.submit([encoder.finish()]);
    await pickRead.mapAsync(M.READ);
    const picks = new Uint32Array(pickRead.getMappedRange().slice(0));
    trace('sample-picks', picks.byteLength);
    return countIndices(picks, n);
  }

  /** @param {Circuit} circuit @param {BenchmarkOptions} [opts] @returns {Promise<BenchmarkResult>} */
  async function timeRepetitions(circuit, opts) {
    const { reps, warmup, signal, fuse, onProgress } = benchmarkOptions(opts);
    const startMs = performance.now();
    checkAborted(signal);
    const n = checkQubits(circuit.numQubits, maxQubits, 'This GPU');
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
        await reportProgress(onProgress, i, warmup, reps, startMs);
      }
      return benchmarkResult(n, ops.length, wallMs, timestamps ? gpuMs : null, fusion);
    } finally {
      for (const t of temps) t.destroy();
    }
  }

  /** @param {Circuit} circuit @param {import('./api.js').RunOptions | undefined} opts
   *  @returns {Promise<RunResult>} */
  async function execute(circuit, opts) {
    {
      const t0 = performance.now();
      const { shots, seed, readback: wantReadback, amplitudes: wantAmps, fuse, signal } = runOptions(opts);
      const n = checkQubits(circuit.numQubits, maxQubits, 'This GPU');
      checkShots(shots, n, info.maxSamplingQubits);
      checkAborted(signal, 'run()');
      // Sampling needs the probabilities, so shots force the readback.
      const readback = (wantReadback || shots > 0) && n <= info.maxReadbackQubits;
      // Above the readback limit, the top states come from a reduction on the GPU, and shots are
      // sampled hierarchically (block sums on the GPU, draws on the host, states on the GPU).
      const gpuTop = wantReadback && n > info.maxReadbackQubits;
      const gpuSample = shots > 0 && n > info.maxReadbackQubits;
      const B = /** @type {any} */ (globalThis).GPUBufferUsage;
      const { circuit: toRun, fusion } = applyFusion(circuit, fuse);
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
        let querySet = null, queryRead = null, stateRead = null, candRead = null, sumsRead = null;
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
          if (gpuTop) candRead = encodeTop(encoder, state, n, temps);
          if (gpuSample) sumsRead = encodeBlockSums(encoder, state, n, temps);
        }, signal);

        const M = /** @type {any} */ (globalThis).GPUMapMode;
        await Promise.all([
          device.queue.onSubmittedWorkDone(),
          queryRead?.mapAsync(M.READ),
          stateRead?.mapAsync(M.READ),
          candRead?.mapAsync(M.READ),
          sumsRead?.mapAsync(M.READ),
        ]);
        checkAborted(signal, 'run()');

        /** @type {number | null} */
        let gpuMs = null;
        if (queryRead) {
          trace('timestamps', 16);
          const [begin, end] = new BigUint64Array(queryRead.getMappedRange());
          // Some implementations report 0 or an end before the beginning when timing is unavailable.
          if (end > begin) gpuMs = Number(end - begin) / 1e6;
        }
        if (!stateRead) {
          const top = candRead ? await topFromCandidates(candRead, state, n, temps) : [];
          const counts = sumsRead ? await countsFromBlocks(sumsRead, state, n, shots, seed, temps) : null;
          return {
            numQubits: n, probabilities: null, amplitudes: null, top, counts,
            timings: { totalMs: performance.now() - t0, gpuMs }, fusion,
          };
        }

        trace('state', bytes);
        const amps = new Float32Array(stateRead.getMappedRange().slice(0));
        const probabilities = new Float32Array(2 ** n);
        for (let i = 0; i < probabilities.length; i++)
          probabilities[i] = amps[2 * i] ** 2 + amps[2 * i + 1] ** 2;
        const top = topStates(amps, probabilities, n);
        const counts = shots > 0 ? sampleCounts(probabilities, n, shots, seed) : null;
        // `amps` is already a private copy; hand it over when asked (not when shots forced the readback).
        const amplitudes = wantAmps && wantReadback ? amps : null;
        return {
          numQubits: n, probabilities, amplitudes, top, counts,
          timings: { totalMs: performance.now() - t0, gpuMs }, fusion,
        };
      } finally {
        for (const t of temps) t.destroy();
      }
    }
  }

  const exclusive = createBusyGuard();
  return {
    info,

    parse: (text) => parseQasm(text, info.maxQubits),

    /** @param {Circuit} circuit @param {import('./api.js').RunOptions} [opts]
     *  @returns {Promise<RunResult>} */
    run: (circuit, opts) =>
      exclusive(() => inErrorScopes(circuit.numQubits, 'run', () => execute(circuit, opts))),

    /** Warm, repeated timing of the gate pass only; see "Timing method" in docs/dev-notes/WEB.md.
     *  @param {Circuit} circuit @param {BenchmarkOptions} [opts] @returns {Promise<BenchmarkResult>} */
    benchmark: (circuit, opts) =>
      exclusive(() => inErrorScopes(circuit.numQubits, 'benchmark', () => timeRepetitions(circuit, opts))),

    dispose() {
      device.destroy();
    },
  };
}
