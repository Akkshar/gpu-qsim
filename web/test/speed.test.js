// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BENCH_FAMILIES, CUDA_REFERENCE, referenceTimes } from '../src/engine/api.js';
import { buildFusionSceneData, formatFusionCounts } from '../src/ui/story/fusion-scene.js';
import {
  buildFusionCopy,
  buildSpeedCopy,
  cudaUnfusedSeries,
  formatGrowth,
  speedChartDomain,
  speedGrowthStats,
  userUnfusedSeries,
} from '../src/ui/speed.js';

test('cudaUnfusedSeries reads qsim medians directly from m4-reference.js', () => {
  const series = cudaUnfusedSeries();
  assert.deepEqual(series.map((s) => s.id), BENCH_FAMILIES.map((f) => f.id));
  for (const s of series) {
    assert.ok(s.points.length > 0);
    for (const p of s.points) {
      assert.equal(p.ms, referenceTimes(s.id, p.n)?.qsim);
    }
  }
});

test('speed copy growth numbers match m4-reference.js and separate <=20 from >20', () => {
  const stats = speedGrowthStats();
  /** @type {number[]} */
  const expBelow = [];
  /** @type {number[]} */
  const expAbove = [];
  for (const fam of BENCH_FAMILIES) {
    const t16 = referenceTimes(fam.id, 16)?.qsim;
    const t20 = referenceTimes(fam.id, 20)?.qsim;
    const t24 = referenceTimes(fam.id, 24)?.qsim;
    const t28 = referenceTimes(fam.id, 28)?.qsim;
    assert.ok(t16 && t20 && t24 && t28);
    expBelow.push(t20 / t16);
    expAbove.push(t24 / t20, t28 / t24);
  }
  assert.equal(stats.below20.min, Math.min(...expBelow));
  assert.equal(stats.below20.max, Math.max(...expBelow));
  assert.equal(stats.above20.min, Math.min(...expAbove));
  assert.equal(stats.above20.max, Math.max(...expAbove));

  const copy = buildSpeedCopy();
  assert.ok(copy.headline.includes('Past 20 qubits'));
  assert.ok(copy.headline.includes(formatGrowth(stats.above20.min)));
  assert.ok(copy.headline.includes(formatGrowth(stats.above20.max)));
  assert.ok(copy.lead.includes(formatGrowth(stats.below20.min)));
  assert.ok(copy.lead.includes(formatGrowth(stats.below20.max)));
  assert.ok(copy.provenance.includes(CUDA_REFERENCE.meta.gpu));
  assert.ok(copy.provenance.includes(CUDA_REFERENCE.meta.precision));
  assert.ok(copy.provenance.includes(CUDA_REFERENCE.meta.date));
  assert.doesNotMatch(`${copy.headline} ${copy.lead} ${copy.provenance}`, /\b(faster|slower|speedup)\b/i);
});

test('userUnfusedSeries filters to fuse === 0 and speedChartDomain widens for outliers', () => {
  const user = userUnfusedSeries([
    { family: 'qft', n: 20, fuse: 0, medianMs: 12, reps: 3 },
    { family: 'qft', n: 20, fuse: 5, medianMs: 9, reps: 3 },
    { family: 'qft', n: 16, fuse: 0, medianMs: 2.5, reps: 3 },
    { family: 'ghz', n: 24, fuse: 0, medianMs: 15000, reps: 3 },
  ]);
  assert.equal(user.length, 2);
  assert.deepEqual(user[0], { id: 'qft', label: 'QFT', points: [{ n: 16, ms: 2.5 }, { n: 20, ms: 12 }] });
  const cuda = cudaUnfusedSeries();
  const base = speedChartDomain(cuda, []);
  assert.equal(base.minExp, -1);
  assert.equal(base.maxExp, 4);
  const widened = speedChartDomain(cuda, user);
  assert.equal(widened.maxExp, 5);
});

test('fusion copy matches previewFusion data and stays neutral', () => {
  const expected = buildFusionSceneData();
  const got = buildFusionCopy();
  assert.ok(got.headline.includes(formatFusionCounts(expected)));
  assert.ok(got.copy.includes(`K=${expected.maxQubits}`));
  assert.ok(got.copy.includes(expected.strategy));
  assert.ok(got.copy.includes(String(expected.opsIn)));
  assert.ok(got.copy.includes(String(expected.opsOut)));
  assert.ok(got.copy.includes(`${expected.reductionPct}%`));
  assert.doesNotMatch(`${got.headline} ${got.copy}`, /\b(faster|slower|speedup)\b/i);
});
