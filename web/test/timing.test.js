// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CUDA_REFERENCE } from '../src/engine/api.js';
import { quantile, summarizeSamples, summarizeGpuSamples, formatRatio, formatFusionSummary, buildReferenceText, estimateScaledTime } from '../src/ui/timing-view.js';
import { dotStripDomain } from '../src/ui/charts.js';

const approx = (/** @type {number} */ actual, /** @type {number} */ expected, eps = 1e-9) => {
  assert.ok(Math.abs(actual - expected) <= eps, `expected ${actual} ≈ ${expected} (±${eps})`);
};

test('quantile uses linear interpolation (NumPy default)', () => {
  assert.ok(Number.isNaN(quantile([], 0.5)));
  assert.equal(quantile([7], 0.25), 7);
  assert.equal(quantile([7], 0.5), 7);
  assert.equal(quantile([7], 0.75), 7);

  // [1, 2, 3, 4]: pos = 0.75, 1.5, 2.25
  approx(quantile([1, 2, 3, 4], 0.25), 1.75);
  approx(quantile([1, 2, 3, 4], 0.5), 2.5);
  approx(quantile([1, 2, 3, 4], 0.75), 3.25);

  // [10, 20, 30]: pos = 0.5, 1.0, 1.5
  approx(quantile([10, 20, 30], 0.25), 15);
  approx(quantile([10, 20, 30], 0.5), 20);
  approx(quantile([10, 20, 30], 0.75), 25);
});

test('summarizeSamples returns median, IQR, min–max and n without mutating input', () => {
  const input = [44.0, 41.8, 43.4, 44.1, 41.0];
  const copy = [...input];
  const s = summarizeSamples(input);
  assert.ok(s !== null);
  assert.deepEqual(input, copy);
  assert.equal(s.n, 5);
  approx(s.min, 41.0);
  approx(s.q1, 41.8);
  approx(s.median, 43.4);
  approx(s.q3, 44.0);
  approx(s.max, 44.1);
  approx(s.iqr, 2.2);
  assert.deepEqual(s.sorted, [41.0, 41.8, 43.4, 44.0, 44.1]);

  assert.equal(summarizeSamples([]), null);
  assert.equal(summarizeSamples([NaN, Infinity]), null);
});

test('summarizeGpuSamples excludes and counts NaN values', () => {
  const res = summarizeGpuSamples([10, NaN, 20, NaN, 30]);
  assert.equal(res.total, 5);
  assert.equal(res.excluded, 2);
  assert.ok(res.stats !== null);
  assert.equal(res.stats.n, 3);
  approx(res.stats.median, 20);

  const none = summarizeGpuSamples([NaN, NaN]);
  assert.equal(none.total, 2);
  assert.equal(none.excluded, 2);
  assert.equal(none.stats, null);
});

test('dotStripDomain starts at 0 when near zero and zooms when detail would be hidden', () => {
  const zoomed = dotStripDomain([41.0, 41.8, 43.4, 44.0, 44.1]);
  assert.equal(zoomed.startsAtZero, false);
  assert.ok(zoomed.lo <= 41.0 && zoomed.lo > 0);
  assert.ok(zoomed.hi >= 44.1);
  assert.ok(zoomed.ticks.length >= 2);

  const fromZero = dotStripDomain([1.0, 2.0, 5.0, 8.0]);
  assert.equal(fromZero.startsAtZero, true);
  assert.equal(fromZero.lo, 0);
  assert.ok(fromZero.hi >= 8.0);

  const identical = dotStripDomain([5, 5, 5]);
  assert.equal(identical.startsAtZero, true);
  assert.equal(identical.lo, 0);
  assert.ok(identical.hi > 5);
});

test('buildReferenceText omits CUDA line on CPU and avoids faster/slower wording on WebGPU', () => {
  /** @type {import('../src/engine/api.js').BenchmarkResult} */
  const bench = {
    numQubits: 20, opsRun: 220, reps: 5,
    wallMs: [10, 10, 10, 10, 10], gpuMs: null,
    medianMs: 10, minMs: 10, fusion: null,
  };
  const cpuInfo = /** @type {import('../src/engine/api.js').EngineInfo} */ ({ backend: 'cpu' });
  const gpuInfo = /** @type {import('../src/engine/api.js').EngineInfo} */ ({ backend: 'webgpu' });

  assert.equal(buildReferenceText(cpuInfo, 'qft', bench), null);

  const gpuRef = buildReferenceText(gpuInfo, 'qft', bench);
  assert.ok(gpuRef !== null);
  assert.match(gpuRef.line, /CUDA qsim/);
  assert.match(gpuRef.line, /above 1 means WebGPU took longer/);
  assert.doesNotMatch(gpuRef.line, /\b(faster|slower)\b/i);
  assert.match(gpuRef.note, /mixes hardware, browser and API overhead/);

  assert.equal(formatRatio(1.054), '1.05');
  assert.equal(formatRatio(12.34), '12.3');
  assert.equal(formatRatio(123.4), '123');
});

test('formatFusionSummary and fused buildReferenceText use pairReference', () => {
  assert.equal(formatFusionSummary(null), null);
  const info = { maxQubits: CUDA_REFERENCE.meta.fuse, opsIn: 220, opsOut: 40, ms: 1.25 };
  assert.equal(
    formatFusionSummary(info),
    `Fusion K=${CUDA_REFERENCE.meta.fuse} (${CUDA_REFERENCE.meta.fuseMode}): 220 → 40 ops, fused in 1.25 ms`,
  );

  const gpuInfo = /** @type {import('../src/engine/api.js').EngineInfo} */ ({ backend: 'webgpu' });
  /** @type {import('../src/engine/api.js').BenchmarkResult} */
  const fusedM4 = {
    numQubits: 20, opsRun: 40, reps: 5,
    wallMs: [5, 5, 5, 5, 5], gpuMs: null,
    medianMs: 5, minMs: 5, fusion: info,
  };
  const paired = buildReferenceText(gpuInfo, 'qft', fusedM4);
  assert.ok(paired !== null);
  assert.match(paired.line, /CUDA qsim-fused/);
  assert.match(paired.line, new RegExp(`fused K=${CUDA_REFERENCE.meta.fuse}, ${CUDA_REFERENCE.meta.fuseMode}`));
  assert.doesNotMatch(paired.line, /\b(faster|slower)\b/i);

  const nonM4K = CUDA_REFERENCE.meta.fuse === 3 ? 2 : 3;
  /** @type {import('../src/engine/api.js').BenchmarkResult} */
  const fusedOther = {
    ...fusedM4,
    fusion: { maxQubits: nonM4K, opsIn: 220, opsOut: 80, ms: 0.9 },
  };
  const unpaired = buildReferenceText(gpuInfo, 'qft', fusedOther);
  assert.ok(unpaired !== null);
  assert.match(unpaired.line, new RegExp(`No CUDA reference at K=${nonM4K}; M4 used K=${CUDA_REFERENCE.meta.fuse}`));
  assert.equal(unpaired.note, '');
});

test('estimateScaledTime uses closest smaller matching measurement on the same adapter', () => {
  /** @type {import('../src/ui/timing-view.js').MeasuredMedian[]} */
  const history = [
    { adapter: 'gpu-a', family: 'ghz', numQubits: 16, fuse: 0, medianMs: 1.0, reps: 5 },
    { adapter: 'gpu-a', family: 'ghz', numQubits: 20, fuse: 0, medianMs: 2.0, reps: 5 },
    { adapter: 'gpu-b', family: 'ghz', numQubits: 22, fuse: 0, medianMs: 5.0, reps: 5 },
    { adapter: 'gpu-a', family: 'qft', numQubits: 22, fuse: 0, medianMs: 9.0, reps: 5 },
    { adapter: 'gpu-a', family: 'ghz', numQubits: 22, fuse: 4, medianMs: 3.0, reps: 5 },
  ];

  const est = estimateScaledTime(history, { adapter: 'gpu-a', family: 'ghz', numQubits: 24, fuse: 0 });
  assert.ok(est !== null);
  assert.equal(est.baseQubits, 20);
  assert.equal(est.delta, 4);
  assert.equal(est.estimatedMs, 32.0);
  assert.match(est.text, /Est\./);
  assert.match(est.text, /20q median 2\.00 ms × 2\^4/);

  // Returns null when an exact measurement exists for the target size, or when none is smaller.
  assert.equal(estimateScaledTime(history, { adapter: 'gpu-a', family: 'ghz', numQubits: 20, fuse: 0 }), null);
  assert.equal(estimateScaledTime(history, { adapter: 'gpu-a', family: 'ghz', numQubits: 16, fuse: 0 }), null);
  assert.equal(estimateScaledTime(history, { adapter: 'gpu-a', family: 'ghz', numQubits: 12, fuse: 0 }), null);
  assert.equal(estimateScaledTime(history, { adapter: 'gpu-c', family: 'ghz', numQubits: 24, fuse: 0 }), null);
});
