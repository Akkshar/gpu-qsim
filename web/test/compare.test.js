// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BENCH_FAMILIES, CUDA_REFERENCE, referenceTimes, stateBytes } from '../src/engine/api.js';
import { formatLogTick, logRatioDomain } from '../src/ui/charts.js';
import {
  COMPARE_REPS,
  COMPARE_WARMUP,
  classifySize,
  compareFuseModes,
  formatCompareCaptureHeader,
  formatFuseModeLabel,
  formatReferenceLine,
  formatSuiteCancelled,
  formatSuiteProgress,
  m4SizesForFamily,
  secondaryBackendsFor,
} from '../src/ui/compare-view.js';

test('m4SizesForFamily discovers sizes from referenceTimes for every family', () => {
  for (const fam of BENCH_FAMILIES) {
    const sizes = m4SizesForFamily(fam.id);
    assert.ok(sizes.length > 0, `${fam.id} should have M4 sizes`);
    for (const n of sizes) {
      assert.ok(referenceTimes(fam.id, n) !== null, `${fam.id} ${n} should exist`);
    }
    assert.deepEqual(sizes, [16, 20, 24, 26, 28]);
  }
});

test('classifySize reads limits from EngineInfo without hard-coding caps', () => {
  /** @type {import('../src/engine/api.js').EngineInfo} */
  const info27 = {
    backend: 'webgpu',
    adapter: 'test-adapter',
    maxQubits: 24,
    defaultMaxQubits: 24,
    optInMaxQubits: 27,
    stateBytes,
    lost: false,
    maxReadbackQubits: 20,
    maxTopQubits: 24,
    maxSamplingQubits: 24,
    gpuTimestamps: true,
  };
  assert.deepEqual(classifySize(20, info27), { status: 'ready', selectedByDefault: true, memoryBytes: stateBytes(20) });
  assert.deepEqual(classifySize(24, info27), { status: 'ready', selectedByDefault: true, memoryBytes: stateBytes(24) });
  assert.deepEqual(classifySize(26, info27), { status: 'opt-in', selectedByDefault: false, memoryBytes: stateBytes(26) });
  assert.deepEqual(classifySize(28, info27), { status: 'unavailable', selectedByDefault: false, memoryBytes: stateBytes(28) });

  // After opting in to 26, 26 is ready (no confirm needed) while 24 remains the default selection.
  const optedIn = { ...info27, maxQubits: 26 };
  assert.deepEqual(classifySize(26, optedIn), { status: 'ready', selectedByDefault: false, memoryBytes: stateBytes(26) });
  assert.deepEqual(classifySize(24, optedIn), { status: 'ready', selectedByDefault: true, memoryBytes: stateBytes(24) });
  assert.deepEqual(classifySize(28, optedIn), { status: 'unavailable', selectedByDefault: false, memoryBytes: stateBytes(28) });

  // Smaller defaultMaxQubits (e.g. a constrained device).
  const small = { ...info27, maxQubits: 22, defaultMaxQubits: 22, optInMaxQubits: 22 };
  assert.deepEqual(classifySize(20, small), { status: 'ready', selectedByDefault: true, memoryBytes: stateBytes(20) });
  assert.deepEqual(classifySize(24, small), { status: 'unavailable', selectedByDefault: false, memoryBytes: stateBytes(24) });
});

test('compareFuseModes and formatFuseModeLabel read CUDA_REFERENCE.meta', () => {
  assert.deepEqual(compareFuseModes(), [0, CUDA_REFERENCE.meta.fuse]);
  assert.equal(formatFuseModeLabel(0), 'off');
  assert.equal(
    formatFuseModeLabel(CUDA_REFERENCE.meta.fuse),
    `K=${CUDA_REFERENCE.meta.fuse} (${CUDA_REFERENCE.meta.fuseMode})`,
  );
});

test('formatReferenceLine uses CUDA_REFERENCE.meta and stays neutral', () => {
  const ref = formatReferenceLine();
  assert.ok(ref.line.includes(CUDA_REFERENCE.meta.gpu));
  assert.ok(ref.line.includes(CUDA_REFERENCE.meta.precision));
  assert.ok(ref.line.includes(`median of ${CUDA_REFERENCE.meta.rounds} rounds`));
  assert.ok(ref.line.includes(CUDA_REFERENCE.meta.date));
  assert.equal(ref.method, CUDA_REFERENCE.meta.method);
  assert.ok(ref.note.includes('qsim'));
  assert.ok(ref.note.includes('qsim-fused'));
  assert.ok(ref.note.includes(`K=${CUDA_REFERENCE.meta.fuse}`));
  assert.match(ref.note, /mixes hardware, browser and API overhead/);
  assert.doesNotMatch(`${ref.line} ${ref.note}`, /\b(faster|slower|speedup)\b/i);
});

test('secondaryBackendsFor lists every backend except qsim and qsim-fused with its times', () => {
  const times = referenceTimes('qft', 20);
  const rows = secondaryBackendsFor(times);
  assert.equal(rows.some((r) => r.id === 'qsim'), false);
  assert.equal(rows.some((r) => r.id === 'qsim-fused'), false);
  const expectedIds = Object.keys(CUDA_REFERENCE.backends).filter((id) => id !== 'qsim' && id !== 'qsim-fused');
  assert.deepEqual(rows.map((r) => r.id), expectedIds);
  for (const r of rows) {
    assert.equal(r.label, CUDA_REFERENCE.backends[r.id]);
    assert.equal(r.ms, times?.[r.id] ?? null);
  }
  const missing = secondaryBackendsFor(null);
  assert.ok(missing.every((r) => r.ms === null));
});

test('logRatioDomain defaults to 0.1..100 and widens by powers of 10', () => {
  const def = logRatioDomain([1.0, 2.5, 10]);
  assert.equal(def.lo, 0.1);
  assert.equal(def.hi, 100);
  assert.deepEqual(def.ticks, [0.1, 1, 10, 100]);

  const wide = logRatioDomain([0.04, 250]);
  assert.equal(wide.lo, 0.01);
  assert.equal(wide.hi, 1000);
  assert.deepEqual(wide.ticks, [0.01, 0.1, 1, 10, 100, 1000]);

  const ignoresBad = logRatioDomain([0, -5, NaN, Infinity]);
  assert.deepEqual(ignoresBad.ticks, [0.1, 1, 10, 100]);

  assert.equal(formatLogTick(0.01), '0.01');
  assert.equal(formatLogTick(0.1), '0.1');
  assert.equal(formatLogTick(1), '1');
  assert.equal(formatLogTick(10), '10');
  assert.equal(formatLogTick(100), '100');
  assert.equal(formatLogTick(1000), '1000');
});

test('progress, cancel, and capture header formatting', () => {
  assert.equal(formatSuiteProgress(7, 12, 'QFT', 24, null), '7 of 12 · QFT 24 · starting…');
  assert.equal(
    formatSuiteProgress(7, 12, 'QFT', 24, { phase: 'warmup', rep: 1, reps: 1, elapsedMs: 100 }),
    '7 of 12 · QFT 24 · warm-up 1/1',
  );
  assert.equal(
    formatSuiteProgress(7, 12, 'QFT', 24, { phase: 'timed', rep: 2, reps: 3, elapsedMs: 500 }),
    '7 of 12 · QFT 24 · rep 2/3',
  );
  assert.equal(
    formatSuiteCancelled(7, 12, 'QFT', 24, { phase: 'timed', rep: 2, reps: 3, elapsedMs: 500 }),
    'Cancelled at 7 of 12 · QFT 24 · rep 2/3',
  );
  assert.equal(
    formatSuiteProgress(8, 24, 'QFT', 24, { phase: 'timed', rep: 2, reps: 3, elapsedMs: 500 }, CUDA_REFERENCE.meta.fuse),
    `8 of 24 · QFT 24 (fusion K=${CUDA_REFERENCE.meta.fuse}) · rep 2/3`,
  );
  assert.equal(
    formatSuiteCancelled(7, 24, 'QFT', 24, null, 0),
    'Cancelled at 7 of 24 · QFT 24 (fusion off)',
  );

  /** @type {import('../src/engine/api.js').EngineInfo} */
  const info = {
    backend: 'webgpu',
    adapter: 'test-gpu',
    maxQubits: 24,
    defaultMaxQubits: 24,
    optInMaxQubits: 28,
    stateBytes,
    lost: false,
    maxReadbackQubits: 20,
    maxTopQubits: 24,
    maxSamplingQubits: 24,
    gpuTimestamps: true,
  };
  const idle = formatCompareCaptureHeader(info, null);
  assert.match(idle, /WebGPU/);
  assert.match(idle, /test-gpu/);
  assert.match(idle, /GPU timestamps/);
  const ran = formatCompareCaptureHeader(info, '2026-12-21 12:00 UTC');
  assert.match(ran, new RegExp(`${COMPARE_REPS} reps`));
  assert.match(ran, new RegExp(`${COMPARE_WARMUP} warm-up`));
  assert.match(ran, new RegExp(`fusion off \\+ K=${CUDA_REFERENCE.meta.fuse} \\(${CUDA_REFERENCE.meta.fuseMode}\\)`));
  assert.match(ran, /2026-12-21 12:00 UTC/);
});
