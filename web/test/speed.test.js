// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { BENCH_FAMILIES, CUDA_REFERENCE, referenceTimes } from '../src/engine/api.js';
import { buildFusionSceneData, formatFusionCounts } from '../src/ui/story/fusion-scene.js';
import {
  CHART_MAX_WIDTH,
  CHART_MIN_WIDTH,
  CHART_WIDE_MIN_WIDTH,
  SERIES_STYLE,
  buildFusionCopy,
  buildSpeedCopy,
  cudaUnfusedSeries,
  formatGrowth,
  layoutSeriesLabels,
  renderSpeedChart,
  speedChartDomain,
  speedChartLayout,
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

test('SERIES_STYLE assigns four distinct shapes and replaces plus with diamond for GHZ', () => {
  const shapes = BENCH_FAMILIES.map((f) => SERIES_STYLE[f.id].shape);
  assert.equal(new Set(shapes).size, 4);
  assert.equal(SERIES_STYLE.ghz.shape, 'diamond');
  assert.equal(SERIES_STYLE.layered.shape, 'circle');
  assert.equal(SERIES_STYLE.qft.shape, 'square');
  assert.equal(SERIES_STYLE.qaoa.shape, 'triangle');
});

test('layoutSeriesLabels spaces overlapping labels within bounds without shifting separate columns', () => {
  const placed = layoutSeriesLabels([
    { x: 520, y: 150, text: 'Yours: Layered', anchor: 'start', isUser: true, family: 'layered', maxY: 358 },
    { x: 520, y: 152, text: 'Yours: QFT', anchor: 'start', isUser: true, family: 'qft', maxY: 358 },
    { x: 520, y: 154, text: 'Yours: QAOA', anchor: 'start', isUser: true, family: 'qaoa', maxY: 358 },
    { x: 520, y: 156, text: 'Yours: GHZ', anchor: 'start', isUser: true, family: 'ghz', maxY: 358 },
    { x: 744, y: 152, text: 'Layered 10 s', anchor: 'start', isUser: false, family: 'layered', maxY: 402 },
  ], { minY: 32, minGap: 18 });

  const user = placed.filter((l) => l.isUser).sort((a, b) => a.y - b.y);
  for (let i = 1; i < user.length; i++) {
    assert.ok(user[i].y - user[i - 1].y >= 18, `labels too close: ${user[i - 1].y} vs ${user[i].y}`);
  }
  const cuda = placed.find((l) => !l.isUser);
  assert.equal(cuda?.y, 152);
});

test('speedChartLayout clamps width, picks compact below 700 px, and falls back to wide on 0', () => {
  assert.deepEqual(speedChartLayout(0), { width: CHART_MAX_WIDTH, height: 410, compact: false });
  assert.deepEqual(speedChartLayout(-50), { width: CHART_MAX_WIDTH, height: 410, compact: false });
  assert.deepEqual(speedChartLayout(NaN), { width: CHART_MAX_WIDTH, height: 410, compact: false });
  assert.deepEqual(speedChartLayout(320), { width: CHART_MIN_WIDTH, height: 320, compact: true });
  assert.deepEqual(speedChartLayout(461.4), { width: 461, height: 320, compact: true });
  assert.deepEqual(speedChartLayout(CHART_WIDE_MIN_WIDTH - 1), { width: 699, height: 320, compact: true });
  assert.deepEqual(speedChartLayout(CHART_WIDE_MIN_WIDTH), { width: 700, height: 410, compact: false });
  assert.deepEqual(speedChartLayout(737.2), { width: 737, height: 410, compact: false });
  assert.deepEqual(speedChartLayout(1197), { width: CHART_MAX_WIDTH, height: 410, compact: false });
});

test('renderSpeedChart draws end labels inside the viewBox without overlap across wide widths', () => {
  const prevDoc = globalThis.document;
  const makeNode = (/** @type {string} */ tag) => {
    /** @type {Map<string, string>} */
    const attrs = new Map();
    /** @type {any[]} */
    const children = [];
    return {
      tag,
      attrs,
      children,
      textContent: '',
      setAttribute(/** @type {string} */ k, /** @type {string} */ v) { attrs.set(k, v); },
      getAttribute(/** @type {string} */ k) { return attrs.get(k) ?? null; },
      appendChild(/** @type {any} */ c) { children.push(c); return c; },
      replaceChildren() { children.length = 0; },
    };
  };
  /** @type {any} */ (globalThis).document = { createElementNS: (/** @type {string} */ _ns, /** @type {string} */ tag) => makeNode(tag) };
  try {
    const cuda = cudaUnfusedSeries();
    const userSets = [
      userUnfusedSeries([
        { family: 'layered', n: 16, fuse: 0, medianMs: 1.5, reps: 3 },
        { family: 'layered', n: 20, fuse: 0, medianMs: 12, reps: 3 },
        { family: 'layered', n: 24, fuse: 0, medianMs: 140, reps: 3 },
        { family: 'qft', n: 16, fuse: 0, medianMs: 1.1, reps: 3 },
        { family: 'qft', n: 20, fuse: 0, medianMs: 10, reps: 3 },
        { family: 'qft', n: 24, fuse: 0, medianMs: 130, reps: 3 },
        { family: 'qaoa', n: 16, fuse: 0, medianMs: 0.9, reps: 3 },
        { family: 'qaoa', n: 20, fuse: 0, medianMs: 9, reps: 3 },
        { family: 'qaoa', n: 24, fuse: 0, medianMs: 125, reps: 3 },
        { family: 'ghz', n: 16, fuse: 0, medianMs: 0.5, reps: 3 },
        { family: 'ghz', n: 20, fuse: 0, medianMs: 5, reps: 3 },
        { family: 'ghz', n: 24, fuse: 0, medianMs: 80, reps: 3 },
      ]),
      userUnfusedSeries([
        { family: 'layered', n: 24, fuse: 0, medianMs: 400, reps: 3 },
        { family: 'layered', n: 28, fuse: 0, medianMs: 7000, reps: 3 },
        { family: 'qft', n: 24, fuse: 0, medianMs: 120, reps: 3 },
        { family: 'qft', n: 28, fuse: 0, medianMs: 2600, reps: 3 },
        { family: 'qaoa', n: 24, fuse: 0, medianMs: 115, reps: 3 },
        { family: 'qaoa', n: 28, fuse: 0, medianMs: 2300, reps: 3 },
        { family: 'ghz', n: 24, fuse: 0, medianMs: 10, reps: 3 },
        { family: 'ghz', n: 28, fuse: 0, medianMs: 180, reps: 3 },
      ]),
    ];

    for (const width of [700, 716, 737, 773, 886, 960]) {
      for (const user of userSets) {
        const svg = makeNode('svg');
        renderSpeedChart(/** @type {any} */ (svg), { cuda, user, width, adapter: 'Test GPU' });
        assert.equal(svg.getAttribute('viewBox'), `0 0 ${width} 410`);
        const labels = svg.children
          .filter((c) => c.tag === 'text' && (c.getAttribute('class') ?? '').includes('speed-series-label'))
          .map((c) => {
            const x = Number(c.getAttribute('x'));
            const y = Number(c.getAttribute('y'));
            const estW = c.textContent.length * 8.8;
            const anchor = c.getAttribute('text-anchor');
            const x0 = anchor === 'end' ? x - estW : x;
            const x1 = anchor === 'end' ? x : x + estW;
            return { text: c.textContent, x0, x1, y };
          });
        assert.equal(labels.length, 8);
        for (const l of labels) {
          assert.ok(l.x0 >= 0 && l.x1 <= width, `width ${width}: "${l.text}" [${l.x0.toFixed(1)}, ${l.x1.toFixed(1)}] outside [0, ${width}]`);
          assert.ok(l.y >= 12 && l.y <= 406, `width ${width}: "${l.text}" y=${l.y} outside vertical bounds`);
        }
        for (let i = 0; i < labels.length; i++) {
          for (let j = i + 1; j < labels.length; j++) {
            const a = labels[i];
            const b = labels[j];
            const hitX = a.x0 < b.x1 && b.x0 < a.x1;
            const hitY = Math.abs(a.y - b.y) < 18;
            assert.ok(!(hitX && hitY), `width ${width}: "${a.text}" overlaps "${b.text}"`);
          }
        }
      }
    }

    const compactSvg = makeNode('svg');
    renderSpeedChart(/** @type {any} */ (compactSvg), { cuda, user: userSets[0], width: 607, adapter: 'Test GPU' });
    assert.equal(compactSvg.getAttribute('viewBox'), '0 0 607 320');
    assert.equal(
      compactSvg.children.filter((c) => c.tag === 'text' && (c.getAttribute('class') ?? '').includes('speed-series-label')).length,
      0,
    );
  } finally {
    globalThis.document = prevDoc;
  }
});

test('legend figure is named, hollow diamond copy is gone, and phone SVG min-widths keep text >= 11 px', () => {
  const html = readFileSync(fileURLToPath(new URL('../index.html', import.meta.url)), 'utf8');
  const css = readFileSync(fileURLToPath(new URL('../style.css', import.meta.url)), 'utf8');
  const js = readFileSync(fileURLToPath(new URL('../src/ui/speed.js', import.meta.url)), 'utf8');

  assert.match(html, /<figure class="legend" aria-labelledby="legend-caption">/);
  assert.match(html, /<figcaption id="legend-caption">[^<]+<\/figcaption>/);
  assert.match(html, /class="speed-chart-scroll"/);

  assert.doesNotMatch(js, /hollow diamond/i);
  assert.match(js, /hollow shapes/i);
  assert.match(css, /\.speed-series-label-user\s*\{[^}]*paint-order:\s*stroke/);

  // Fusion strip: 590-unit viewBox, 12 px SVG font, min-width >= 541 px guarantees >= 11 px on screen.
  const fusionMin = Number(css.match(/\.fusion-strip-svg\s*\{[^}]*min-width:\s*(\d+)px/)?.[1]);
  assert.ok(fusionMin >= 541 && 12 * (fusionMin / 590) >= 11, `fusion-strip-svg min-width ${fusionMin} too small`);

  // Compact speed chart: 372-unit viewBox, 12 px SVG font, min-width >= 341 px guarantees >= 11 px on screen.
  const chartMin = Number(css.match(/\.speed-chart\s*\{\s*min-width:\s*(\d+)px/)?.[1]);
  assert.ok(chartMin >= 341 && 12 * (chartMin / 372) >= 11, `speed-chart min-width ${chartMin} too small`);
});
