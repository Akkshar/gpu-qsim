// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BENCH_FAMILIES, CUDA_REFERENCE, referenceTimes } from '../src/engine/api.js';
import { buildFusionSceneData, formatFusionCounts } from '../src/ui/story/fusion-scene.js';
import {
  FUSION_STRIP_WIDTH,
  SERIES_STYLE,
  SPEED_CHART_WIDTH,
  buildFusionCopy,
  buildSpeedCopy,
  cudaUnfusedSeries,
  formatGrowth,
  placeEndLabels,
  renderSpeedChart,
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

test('SERIES_STYLE assigns four distinct shapes including diamond for GHZ', () => {
  const shapes = BENCH_FAMILIES.map((f) => SERIES_STYLE[f.id].shape);
  assert.equal(new Set(shapes).size, 4);
  assert.equal(SERIES_STYLE.layered.shape, 'circle');
  assert.equal(SERIES_STYLE.qft.shape, 'square');
  assert.equal(SERIES_STYLE.qaoa.shape, 'triangle');
  assert.equal(SERIES_STYLE.ghz.shape, 'diamond');
});

test('placeEndLabels spaces overlapping labels and clamps to bounds', () => {
  const placed = placeEndLabels([
    { x: 744, y: 100, text: 'QFT 12 ms', isUser: false },
    { x: 744, y: 102, text: 'Yours: QFT', isUser: true },
    { x: 744, y: 365, text: 'GHZ 1 ms', isUser: false },
    { x: 744, y: 366, text: 'Yours: GHZ', isUser: true },
  ], { minGap: 16, minY: 32, maxY: 368 });
  assert.ok(placed[1].y - placed[0].y >= 16);
  assert.ok(placed[3].y - placed[2].y >= 16);
  for (const lbl of placed) {
    assert.ok(lbl.y >= 32 && lbl.y <= 368);
  }
});

test('renderSpeedChart gives the four visitor series four distinct hollow markers and wide labels only', () => {
  /** Minimal SVG element stub for Node tests. */
  function makeSvgEl(/** @type {string} */ tag) {
    /** @type {Map<string, string>} */
    const attrs = new Map();
    /** @type {any[]} */
    const children = [];
    return {
      tagName: tag,
      textContent: '',
      setAttribute: (/** @type {string} */ k, /** @type {string} */ v) => attrs.set(k, v),
      getAttribute: (/** @type {string} */ k) => attrs.get(k) ?? null,
      appendChild: (/** @type {any} */ c) => { children.push(c); return c; },
      replaceChildren: (.../** @type {any[]} */ next) => { children.length = 0; children.push(...next); },
      findAll(/** @type {(n: any) => boolean} */ pred) {
        /** @type {any[]} */
        const out = [];
        for (const c of children) {
          if (pred(c)) out.push(c);
          out.push(...c.findAll(pred));
        }
        return out;
      },
    };
  }

  const savedDoc = globalThis.document;
  globalThis.document = /** @type {any} */ ({
    createElementNS: (_ns, tag) => makeSvgEl(tag),
  });
  try {
    const cuda = cudaUnfusedSeries();
    const user = cuda.map((s) => ({
      id: s.id,
      label: s.label,
      points: s.points.slice(0, 2).map((p) => ({ n: p.n, ms: p.ms * 2 })),
    }));
    const svg = makeSvgEl('svg');
    renderSpeedChart(/** @type {any} */ (svg), { cuda, user, compact: false, adapter: 'Test GPU' });

    const userMarkers = svg.findAll((el) => el.getAttribute('class') === 'speed-marker-user');
    assert.equal(userMarkers.length, 8);
    const sig = (/** @type {any} */ el) => (
      el.tagName === 'polygon'
        ? `polygon:${(el.getAttribute('points') ?? '').trim().split(/\s+/).length}`
        : el.tagName
    );
    assert.equal(new Set(userMarkers.map(sig)).size, 4);
    assert.deepEqual(
      new Set(userMarkers.map((el) => el.getAttribute('data-shape'))),
      new Set(['circle', 'square', 'triangle', 'diamond']),
    );
    const userLabels = svg.findAll((el) => (el.getAttribute('class') ?? '').includes('speed-series-label-user'));
    assert.deepEqual(
      userLabels.map((el) => el.textContent).sort(),
      ['Yours: GHZ', 'Yours: Layered random', 'Yours: QAOA ring', 'Yours: QFT'],
    );

    renderSpeedChart(/** @type {any} */ (svg), { cuda, user, compact: true, adapter: 'Test GPU' });
    assert.equal(svg.getAttribute('viewBox'), `0 0 ${SPEED_CHART_WIDTH.compact} 300`);
    assert.equal(svg.findAll((el) => (el.getAttribute('class') ?? '').includes('speed-series-label')).length, 0);
    // At 390 px wide (320 px inner width), compact chart fits 1:1 (12 px text) and fusion strip scrolls at 590 px (12 px text).
    assert.ok(12 * (320 / SPEED_CHART_WIDTH.compact) >= 11);
    assert.ok(12 * (FUSION_STRIP_WIDTH / 590) >= 11);
  } finally {
    globalThis.document = savedDoc;
  }
});
