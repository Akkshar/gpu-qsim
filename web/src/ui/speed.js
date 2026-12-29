// @ts-check
// Speed section (#speed in web/index.html): CUDA qsim (unfused) log-scale SVG chart with the
// reader's GPU as a second series, short fusion explanation replacing story scene 3, and the
// reused Compare view table and runner.

import { BENCH_FAMILIES, CUDA_REFERENCE, referenceTimes } from '../engine/api.js';
import { createCompareView, m4SizesForFamily } from './compare-view.js';
import { formatMs } from './format.js';
import { buildFusionSceneData, formatFusionCounts } from './story/fusion-scene.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('./session.js').Session} Session */
/** @typedef {{ family: BenchFamily, n: number, fuse: number, medianMs: number, reps: number }} MeasuredRow */
/** @typedef {{ id: BenchFamily, label: string, points: { n: number, ms: number }[] }} ChartSeries */

const SVG_NS = 'http://www.w3.org/2000/svg';

/** @typedef {'circle' | 'square' | 'triangle' | 'diamond'} SeriesShape */
/** Visual encoding per family using stroke width, dash pattern, and shape (never colour alone).
 *  @type {Record<BenchFamily, { width: number, dash: string, shape: SeriesShape }>} */
export const SERIES_STYLE = {
  layered: { width: 2.6, dash: '', shape: 'circle' },
  qft: { width: 2, dash: '', shape: 'square' },
  qaoa: { width: 2, dash: '6 4', shape: 'triangle' },
  ghz: { width: 1.8, dash: '2 4', shape: 'diamond' },
};

const LABEL_MIN_GAP = 18;
const LABEL_CHAR_WIDTH = 8.8;

export const CHART_MIN_WIDTH = 372;
export const CHART_MAX_WIDTH = 960;
export const CHART_WIDE_MIN_WIDTH = 700;

/** Pick the SVG drawing size and layout from the chart box width in CSS pixels.
 *  Falls back to the wide drawing when width reads as 0 (or is not positive/finite).
 *  @param {number} availableWidth @returns {{ width: number, height: number, compact: boolean }} */
export function speedChartLayout(availableWidth) {
  const rounded = Number.isFinite(availableWidth) && availableWidth > 0
    ? Math.round(availableWidth)
    : CHART_MAX_WIDTH;
  const width = Math.max(CHART_MIN_WIDTH, Math.min(CHART_MAX_WIDTH, rounded));
  const compact = width < CHART_WIDE_MIN_WIDTH;
  return { width, height: compact ? 320 : 410, compact };
}

/** @param {string} id @returns {HTMLElement} */
function byId(id) {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el;
}

/** @param {string} tag @param {Record<string, string | number>} attrs @param {string} [text] */
function svgEl(tag, attrs, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== '') el.setAttribute(k, String(v));
  }
  if (text !== undefined) el.textContent = text;
  return el;
}

/** Format a growth factor to one decimal place. @param {number} v */
export function formatGrowth(v) {
  return `${v.toFixed(1)}×`;
}

/** Format a time axis tick label cleanly in ms or s. @param {number} ms */
function formatAxisMs(ms) {
  if (ms >= 1000) return `${ms >= 10000 ? Math.round(ms / 1000) : +(ms / 1000).toFixed(1)} s`;
  return `${ms < 1 ? ms.toFixed(1) : Math.round(ms)} ms`;
}

/** Build unfused `qsim` CUDA series directly from `m4-reference.js`. @returns {ChartSeries[]} */
export function cudaUnfusedSeries() {
  return BENCH_FAMILIES.map((fam) => ({
    id: fam.id,
    label: fam.label,
    points: m4SizesForFamily(fam.id)
      .map((n) => ({ n, ms: referenceTimes(fam.id, n)?.qsim }))
      .filter((p) => typeof p.ms === 'number' && Number.isFinite(p.ms) && p.ms > 0)
      .map((p) => ({ n: p.n, ms: /** @type {number} */ (p.ms) })),
  })).filter((s) => s.points.length > 0);
}

/** Filter completed Compare rows down to unfused (`fuse === 0`) medians grouped by family.
 *  @param {MeasuredRow[]} rows @returns {ChartSeries[]} */
export function userUnfusedSeries(rows) {
  /** @type {Map<BenchFamily, { n: number, ms: number }[]>} */
  const byFam = new Map();
  for (const r of rows) {
    if (r.fuse !== 0 || !Number.isFinite(r.medianMs) || r.medianMs <= 0) continue;
    const list = byFam.get(r.family) ?? [];
    list.push({ n: r.n, ms: r.medianMs });
    byFam.set(r.family, list);
  }
  return BENCH_FAMILIES
    .filter((f) => byFam.has(f.id))
    .map((f) => ({
      id: f.id,
      label: f.label,
      points: (byFam.get(f.id) ?? []).sort((a, b) => a.n - b.n),
    }));
}

/** Compute exact 4-qubit step growth ratios from the unfused CUDA `qsim` series.
 *  @param {ChartSeries[]} [series] */
export function speedGrowthStats(series = cudaUnfusedSeries()) {
  /** @type {number[]} */
  const below20 = [];
  /** @type {number[]} */
  const above20 = [];
  for (const s of series) {
    const byN = new Map(s.points.map((p) => [p.n, p.ms]));
    for (const [n, ms] of byN) {
      const next = byN.get(n + 4);
      if (next === undefined || !(ms > 0)) continue;
      if (n < 20) below20.push(next / ms);
      else above20.push(next / ms);
    }
  }
  const range = (/** @type {number[]} */ xs) => ({ min: Math.min(...xs), max: Math.max(...xs) });
  return {
    below20: range(below20),
    above20: range(above20),
    allQubits: [...new Set(series.flatMap((s) => s.points.map((p) => p.n)))].sort((a, b) => a - b),
  };
}

/** Build verified, neutral heading and provenance copy from `m4-reference.js`.
 *  @param {typeof CUDA_REFERENCE.meta} [meta] */
export function buildSpeedCopy(meta = CUDA_REFERENCE.meta) {
  const { below20, above20 } = speedGrowthStats();
  const hiRange = `${formatGrowth(above20.min)} to ${formatGrowth(above20.max)}`;
  const loRange = `${formatGrowth(below20.min)} to ${formatGrowth(below20.max)}`;
  return {
    headline: `Past 20 qubits, four more take ${hiRange} as long`,
    lead:
      `From 16 to 20 qubits, four more take ${loRange} as long while launch overhead still matters. `
      + `Past 20 qubits, four more take ${hiRange} as long: sixteen times the amplitudes, plus more gates.`,
    provenance:
      `CUDA qsim (unfused) · ${meta.gpu} · ${meta.precision} · median of ${meta.rounds} rounds · measured ${meta.date}`,
    below20,
    above20,
  };
}

/** Build the concise fusion explanation from QFT 16 `previewFusion` (replaces story scene 3). */
export function buildFusionCopy() {
  const data = buildFusionSceneData();
  const counts = formatFusionCounts(data);
  return {
    data,
    headline: `Gate fusion: ${counts} on ${data.family.toUpperCase()} ${data.numQubits}`,
    copy:
      `With fusion K=${data.maxQubits} (${data.strategy}), ${data.family.toUpperCase()} ${data.numQubits} drops from `
      + `${data.opsIn} to ${data.opsOut} ops (${data.reductionPct}% fewer state-vector passes) by merging nearby gates `
      + `into multi-qubit matrices. Fusion runs once on the host before timing and does not always reduce wall time on small circuits; `
      + `the table below compares unfused and fused rows side by side.`,
  };
}

/** Compute power-of-10 y-axis bounds covering CUDA and any measured WebGPU series.
 *  @param {ChartSeries[]} cuda @param {ChartSeries[]} user */
export function speedChartDomain(cuda, user) {
  const all = [...cuda, ...user].flatMap((s) => s.points);
  let minExp = -1;
  let maxExp = 4;
  for (const p of all) {
    if (!(p.ms > 0) || !Number.isFinite(p.ms)) continue;
    const e = Math.log10(p.ms);
    if (e < minExp) minExp = Math.floor(e);
    if (e > maxExp) maxExp = Math.ceil(e);
  }
  /** @type {number[]} */
  const yTicks = [];
  for (let e = minExp; e <= maxExp; e++) yTicks.push(10 ** e);
  const qs = [...new Set(all.map((p) => p.n))].sort((a, b) => a - b);
  return { minExp, maxExp, yTicks, xTicks: qs, xMin: qs[0] ?? 16, xMax: qs[qs.length - 1] ?? 28 };
}

/** Append one marker glyph to an SVG chart. Hollow shapes mark the reader's GPU series.
 *  @param {SVGElement} svg @param {SeriesShape} shape @param {number} cx @param {number} cy
 *  @param {boolean} isUser @param {string} label @param {string} [family] */
function addMarker(svg, shape, cx, cy, isUser, label, family) {
  const x = Number(cx.toFixed(1));
  const y = Number(cy.toFixed(1));
  const cls = isUser ? 'speed-marker-user' : 'speed-marker';
  /** @type {SVGElement} */
  let el;
  if (shape === 'square') {
    const half = isUser ? 4.5 : 4;
    el = svgEl('rect', { class: cls, x: x - half, y: y - half, width: half * 2, height: half * 2 });
  } else if (shape === 'triangle') {
    const top = isUser ? 6 : 5.2;
    const side = isUser ? 5.5 : 5;
    const bot = isUser ? 4.5 : 4;
    el = svgEl('polygon', { class: cls, points: `${x},${y - top} ${x + side},${y + bot} ${x - side},${y + bot}` });
  } else if (shape === 'diamond') {
    const r = isUser ? 6 : 5.5;
    el = svgEl('polygon', { class: cls, points: `${x},${y - r} ${x + r},${y} ${x},${y + r} ${x - r},${y}` });
  } else {
    el = svgEl('circle', { class: cls, cx: x, cy: y, r: isUser ? 5 : 4.5 });
  }
  el.setAttribute('data-series', isUser ? 'user' : 'cuda');
  el.setAttribute('data-shape', shape);
  if (family) el.setAttribute('data-family', family);
  el.appendChild(svgEl('title', {}, label));
  svg.appendChild(el);
}

/** @typedef {{ x: number, y: number, text: string, anchor: 'start' | 'end', isUser: boolean, family: BenchFamily, maxY: number }} EndLabel */

/** Space SVG end labels vertically so labels whose horizontal spans overlap keep at least `minGap` px apart.
 *  @param {EndLabel[]} labels @param {{ minY: number, minGap?: number }} opts
 *  @returns {EndLabel[]} */
export function layoutSeriesLabels(labels, { minY, minGap = LABEL_MIN_GAP }) {
  const placed = labels
    .map((lbl) => {
      const estW = lbl.text.length * LABEL_CHAR_WIDTH;
      const x0 = lbl.anchor === 'end' ? lbl.x - estW : lbl.x;
      const x1 = lbl.anchor === 'end' ? lbl.x : lbl.x + estW;
      return { ...lbl, x0, x1, y: Math.max(minY, Math.min(lbl.maxY, lbl.y)) };
    })
    .sort((a, b) => a.y - b.y);

  const overlapsX = (/** @type {typeof placed[number]} */ a, /** @type {typeof placed[number]} */ b) =>
    a.x0 < b.x1 + 4 && b.x0 < a.x1 + 4;

  // Forward pass: push overlapping labels down.
  for (let i = 1; i < placed.length; i++) {
    for (let j = 0; j < i; j++) {
      if (overlapsX(placed[j], placed[i]) && placed[i].y - placed[j].y < minGap) {
        placed[i].y = placed[j].y + minGap;
      }
    }
  }
  // Reverse pass: pull back inside maxY without overlapping earlier labels.
  for (let i = placed.length - 1; i >= 0; i--) {
    if (placed[i].y > placed[i].maxY) placed[i].y = placed[i].maxY;
    for (let j = i + 1; j < placed.length; j++) {
      if (overlapsX(placed[i], placed[j]) && placed[j].y - placed[i].y < minGap) {
        placed[i].y = Math.max(minY, placed[j].y - minGap);
      }
    }
  }
  return placed.map(({ x, y, text, anchor, isUser, family, maxY }) => ({ x, y, text, anchor, isUser, family, maxY }));
}

/** Render the log-scale SVG chart with CUDA `qsim` and optional WebGPU series.
 *  @param {SVGElement} svg
 *  @param {{ cuda: ChartSeries[], user: ChartSeries[], width?: number, compact?: boolean, adapter?: string }} opts */
export function renderSpeedChart(svg, { cuda, user, width: requestedWidth, compact: requestedCompact, adapter }) {
  const { width, height, compact } = requestedWidth !== undefined
    ? speedChartLayout(requestedWidth)
    : { width: requestedCompact ? CHART_MIN_WIDTH : 940, height: requestedCompact ? 320 : 410, compact: Boolean(requestedCompact) };
  const padL = compact ? 66 : 68;
  const padR = compact ? 20 : 210;
  const padT = 22;
  const padB = compact ? 44 : 46;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const domain = speedChartDomain(cuda, user);
  const xSpan = Math.max(1, domain.xMax - domain.xMin);
  const ySpan = Math.max(1, domain.maxExp - domain.minExp);
  const xOf = (/** @type {number} */ n) => padL + ((n - domain.xMin) / xSpan) * plotW;
  const yOf = (/** @type {number} */ ms) => padT + (1 - (Math.log10(ms) - domain.minExp) / ySpan) * plotH;

  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const meta = CUDA_REFERENCE.meta;
  svg.setAttribute(
    'aria-label',
    `Run time in milliseconds against qubits on a log scale for unfused CUDA qsim (${meta.gpu}, ${meta.precision}, ${meta.date})`
    + (user.length > 0 ? ` and your GPU (${adapter || 'WebGPU'}, unfused)` : ''),
  );
  svg.replaceChildren();

  for (const ms of domain.yTicks) {
    const y = yOf(ms).toFixed(1);
    svg.appendChild(svgEl('line', { class: 'speed-grid-line', x1: padL, x2: width - padR, y1: y, y2: y }));
    svg.appendChild(svgEl('text', { class: 'speed-axis-label', x: padL - 10, y: Number(y) + 4, 'text-anchor': 'end' }, formatAxisMs(ms)));
  }
  for (const n of domain.xTicks) {
    const x = xOf(n).toFixed(1);
    svg.appendChild(svgEl('line', { class: 'svg-tick-line', x1: x, x2: x, y1: padT + plotH, y2: padT + plotH + 5 }));
    const label = !compact && n === domain.xTicks[0] ? `${n} qubits` : String(n);
    svg.appendChild(svgEl('text', { class: 'speed-axis-label', x, y: padT + plotH + 22, 'text-anchor': 'middle' }, label));
  }
  svg.appendChild(svgEl('line', { class: 'svg-axis-line', x1: padL, x2: width - padR, y1: padT + plotH, y2: padT + plotH }));

  // Plot CUDA qsim series (solid markers, family dashes) and collect wide-screen end labels.
  /** @type {EndLabel[]} */
  const endLabels = [];
  for (const s of cuda) {
    const st = SERIES_STYLE[s.id];
    const pts = s.points.map((p) => `${xOf(p.n).toFixed(1)},${yOf(p.ms).toFixed(1)}`).join(' ');
    svg.appendChild(svgEl('polyline', {
      class: 'speed-line',
      points: pts,
      'stroke-width': st.width,
      'stroke-dasharray': st.dash,
      'data-series': 'cuda',
      'data-family': s.id,
    }));
    for (const p of s.points) {
      addMarker(svg, st.shape, xOf(p.n), yOf(p.ms), false, `${s.label} ${p.n}q · CUDA qsim: ${formatMs(p.ms)}`, s.id);
    }
    const last = s.points[s.points.length - 1];
    endLabels.push({
      x: width - padR + 14,
      y: yOf(last.ms) + 4,
      text: `${s.label} ${formatAxisMs(last.ms)}`,
      anchor: 'start',
      isUser: false,
      family: s.id,
      maxY: height - 8,
    });
  }

  // Plot the reader's GPU unfused medians (hollow version of each family's marker + dashed line).
  for (const s of user) {
    const st = SERIES_STYLE[s.id];
    if (s.points.length >= 2) {
      const pts = s.points.map((p) => `${xOf(p.n).toFixed(1)},${yOf(p.ms).toFixed(1)}`).join(' ');
      svg.appendChild(svgEl('polyline', {
        class: 'speed-line-user',
        points: pts,
        'data-series': 'user',
        'data-family': s.id,
      }));
    }
    for (const p of s.points) {
      addMarker(svg, st.shape, xOf(p.n), yOf(p.ms), true, `${s.label} ${p.n}q · Your GPU (unfused): ${formatMs(p.ms)}`, s.id);
    }
    const last = s.points[s.points.length - 1];
    const text = `Yours: ${s.label}`;
    const lastX = xOf(last.n);
    const estW = text.length * LABEL_CHAR_WIDTH;
    const atRightEdge = last.n === domain.xMax;
    const fitsRight = lastX + 10 + estW <= width - padR - 4;
    endLabels.push({
      x: atRightEdge ? width - padR + 14 : (fitsRight ? lastX + 10 : lastX - 10),
      y: yOf(last.ms) + 4,
      text,
      anchor: atRightEdge || fitsRight ? 'start' : 'end',
      isUser: true,
      family: s.id,
      maxY: atRightEdge ? height - 8 : padT + plotH - 6,
    });
  }

  if (!compact) {
    for (const lbl of layoutSeriesLabels(endLabels, { minY: padT + 10 })) {
      const attrs = {
        class: lbl.isUser ? 'speed-series-label speed-series-label-user' : 'speed-series-label',
        x: lbl.x.toFixed(1),
        y: lbl.y.toFixed(1),
        'text-anchor': lbl.anchor,
        'data-series': lbl.isUser ? 'user' : 'cuda',
        'data-family': lbl.family,
      };
      svg.appendChild(svgEl('text', attrs, lbl.text));
    }
  }
}

/** Render the compact shape/dash legend below the chart so series never rely on colour alone.
 *  @param {HTMLElement} list @param {ChartSeries[]} cuda @param {boolean} hasUser */
export function renderSpeedLegend(list, cuda, hasUser) {
  const frag = document.createDocumentFragment();
  for (const s of cuda) {
    const st = SERIES_STYLE[s.id];
    const li = document.createElement('li');
    const swatch = svgEl('svg', { class: 'speed-legend-swatch', viewBox: '0 0 32 14', 'aria-hidden': 'true' });
    swatch.appendChild(svgEl('line', { class: 'speed-line', x1: 1, x2: 31, y1: 7, y2: 7, 'stroke-width': st.width, 'stroke-dasharray': st.dash }));
    addMarker(swatch, st.shape, 16, 7, false, s.label, s.id);
    const text = document.createElement('span');
    text.textContent = `${s.label} (CUDA qsim)`;
    li.append(swatch, text);
    frag.appendChild(li);
  }
  const userLi = document.createElement('li');
  const userSwatch = svgEl('svg', { class: 'speed-legend-swatch speed-legend-swatch-user', viewBox: '0 0 56 14', 'aria-hidden': 'true' });
  userSwatch.appendChild(svgEl('line', { class: 'speed-line-user', x1: 1, x2: 55, y1: 7, y2: 7 }));
  userSwatch.appendChild(svgEl('circle', { class: 'speed-marker-user', cx: 8, cy: 7, r: 4 }));
  userSwatch.appendChild(svgEl('rect', { class: 'speed-marker-user', x: 18, y: 3, width: 8, height: 8 }));
  userSwatch.appendChild(svgEl('polygon', { class: 'speed-marker-user', points: '36,2.5 40.5,10.5 31.5,10.5' }));
  userSwatch.appendChild(svgEl('polygon', { class: 'speed-marker-user', points: '48,2.5 52.5,7 48,11.5 43.5,7' }));
  const userText = document.createElement('span');
  userText.textContent = hasUser ? 'Your GPU (unfused, hollow shapes)' : 'Your GPU (hollow shapes, after suite runs)';
  userLi.append(userSwatch, userText);
  frag.appendChild(userLi);
  list.replaceChildren(frag);
}

/** Render a compact two-row SVG tick strip showing unfused vs fused op counts for QFT 16.
 *  @param {HTMLElement} container @param {ReturnType<typeof buildFusionSceneData>} data */
function renderFusionStrip(container, data) {
  const width = 590;
  const height = 84;
  const padL = 94;
  const trackW = width - padL - 84;
  const maxOps = Math.max(data.opsIn, data.opsOut, 1);
  const svg = svgEl('svg', {
    class: 'fusion-strip-svg',
    viewBox: `0 0 ${width} ${height}`,
    role: 'img',
    'aria-label': `Gate fusion tick strip: ${data.opsIn} unfused ops merged into ${data.opsOut} fused ops at K=${data.maxQubits}`,
  });

  const drawRow = (/** @type {string} */ label, /** @type {{ width: number }[]} */ ops, /** @type {number} */ y) => {
    svg.appendChild(svgEl('text', { class: 'speed-axis-label', x: 0, y: y + 14 }, label));
    svg.appendChild(svgEl('rect', { class: 'fusion-track', x: padL, y, width: trackW, height: 18, rx: 2 }));
    const step = trackW / maxOps;
    ops.forEach((op, idx) => {
      const w = Math.max(1.2, Math.min(step * 0.82, op.width > 1 ? step * 0.9 : 1.5));
      svg.appendChild(svgEl('rect', {
        class: op.width > 2 ? 'fusion-tick-wide' : 'fusion-tick',
        x: (padL + idx * step).toFixed(2),
        y: y + 2,
        width: w.toFixed(2),
        height: 14,
      }));
    });
    svg.appendChild(svgEl('text', { class: 'speed-series-label', x: padL + trackW + 10, y: y + 14 }, `${ops.length} ops`));
  };

  drawRow('Unfused', data.unfusedOps, 10);
  drawRow(`Fused K=${data.maxQubits}`, data.fusedOps, 46);
  container.replaceChildren(svg);
}

/** Initialize the v5 `#speed` section: chart, fusion block, and reused Compare view.
 *  @param {{
 *    forceCpu: boolean,
 *    session: Session,
 *    onRestartEngine: (maxQubits?: number) => Promise<EngineInfo>,
 *    onSuiteRunningChange?: (running: boolean) => void,
 *    onLayoutChange?: () => void,
 *  }} deps */
export function createSpeedSection(deps) {
  const copy = buildSpeedCopy();
  const fusion = buildFusionCopy();
  const cudaSeries = cudaUnfusedSeries();
  const chartSvg = /** @type {SVGElement} */ (/** @type {unknown} */ (byId('speed-chart')));
  const chartScrollEl = chartSvg.parentElement;
  if (!chartScrollEl) throw new Error('Missing scroll container for #speed-chart');
  const legendEl = byId('speed-legend');
  const chartNoteEl = byId('speed-chart-note');

  byId('speed-title').textContent = copy.headline;
  byId('speed-lead').textContent = copy.lead;
  byId('speed-provenance').textContent = copy.provenance;
  byId('fusion-title').textContent = fusion.headline;
  byId('fusion-copy').textContent = fusion.copy;
  renderFusionStrip(byId('fusion-strip'), fusion.data);

  /** @type {MeasuredRow[]} */
  let userRows = [];
  /** @type {string} */
  let currentAdapter = '';
  let lastChartWidth = 0;

  const redrawChart = (width = speedChartLayout(chartScrollEl.clientWidth).width) => {
    lastChartWidth = width;
    const userSeries = userUnfusedSeries(userRows);
    renderSpeedChart(chartSvg, { cuda: cudaSeries, user: userSeries, width, adapter: currentAdapter });
    renderSpeedLegend(legendEl, cudaSeries, userSeries.length > 0);
    chartNoteEl.textContent = userSeries.length > 0
      ? `Hollow shapes show your GPU (${currentAdapter || 'WebGPU'}, unfused medians). Filled shapes show CUDA qsim (${CUDA_REFERENCE.meta.gpu}).`
      : `Run the suite below on WebGPU to plot your GPU's unfused medians as hollow shapes on this chart.`;
  };

  const handleChartResize = () => {
    const { width } = speedChartLayout(chartScrollEl.clientWidth);
    if (width === lastChartWidth) return;
    redrawChart(width);
  };

  if (typeof ResizeObserver === 'function') {
    const ro = new ResizeObserver(handleChartResize);
    ro.observe(chartScrollEl);
  } else {
    window.addEventListener('resize', handleChartResize);
  }
  redrawChart();

  const compareView = createCompareView(
    {
      lcdScreen: byId('compare-lcd-screen'),
      captureHeader: byId('compare-capture-header'),
      cpuNotice: byId('compare-cpu-notice'),
      cpuNoticeText: byId('compare-cpu-notice-text'),
      lostNotice: byId('compare-lost-notice'),
      lostText: byId('compare-lost-text'),
      restartBtn: /** @type {HTMLButtonElement} */ (byId('compare-restart-btn')),
      runBtn: /** @type {HTMLButtonElement} */ (byId('compare-run-btn')),
      cancelBtn: /** @type {HTMLButtonElement} */ (byId('compare-cancel-btn')),
      status: byId('compare-status'),
      progressStrip: byId('compare-progress-strip'),
      progressText: byId('compare-progress-text'),
      progressMeta: byId('compare-progress-meta'),
      progressFill: byId('compare-progress-fill'),
      refLine: byId('compare-ref-line'),
      refMethod: byId('compare-ref-method'),
      refNote: byId('compare-ref-note'),
      familiesRoot: byId('compare-families'),
      optInDialog: /** @type {HTMLDialogElement} */ (byId('compare-optin-dialog')),
      optInTitle: byId('compare-optin-title'),
      optInBody: byId('compare-optin-body'),
      optInConfirmBtn: /** @type {HTMLButtonElement} */ (byId('compare-optin-confirm-btn')),
      optInCancelBtn: /** @type {HTMLButtonElement} */ (byId('compare-optin-cancel-btn')),
    },
    {
      forceCpu: deps.forceCpu,
      session: deps.session,
      onRestartEngine: deps.onRestartEngine,
      onSuiteRunningChange: deps.onSuiteRunningChange,
      onResultsChange(rows) {
        userRows = rows;
        redrawChart();
        deps.onLayoutChange?.();
      },
    },
  );

  return {
    /** @param {EngineInfo} info */
    bindInfo(info) {
      currentAdapter = info.adapter;
      compareView.bindInfo(info);
      compareView.onViewActivated();
      redrawChart();
      deps.onLayoutChange?.();
    },
    /** @param {string} detail */
    handleDeviceLost(detail) {
      compareView.handleDeviceLost(detail);
      deps.onLayoutChange?.();
    },
    /** @param {boolean} busy */
    setExternalBusy(busy) {
      compareView.setExternalBusy(busy);
    },
  };
}
