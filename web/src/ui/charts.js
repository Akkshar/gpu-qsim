// @ts-check

const SVG_NS = 'http://www.w3.org/2000/svg';

/** @typedef {{ n: number, min: number, q1: number, median: number, q3: number, max: number, iqr: number }} SampleStats */
/** @typedef {{ lo: number, hi: number, step: number, ticks: number[], startsAtZero: boolean }} AxisDomain */

/** Pick a clean 1/2/5 × 10^k tick step for `span` targeting `targetTicks` intervals.
 *  @param {number} span @param {number} targetTicks @returns {number} */
function niceStep(span, targetTicks) {
  if (!(span > 0) || !Number.isFinite(span)) return 1;
  const rough = span / Math.max(1, targetTicks);
  const mag = 10 ** Math.floor(Math.log10(rough));
  const norm = rough / mag;
  const base = norm <= 1.5 ? 1 : norm <= 3 ? 2 : norm <= 7 ? 5 : 10;
  return base * mag;
}

/** Round to avoid floating-point artifacts like `0.30000000000000004`.
 *  @param {number} value @param {number} step @returns {number} */
function snap(value, step) {
  const decimals = step > 0 && step < 1 ? Math.max(0, Math.ceil(-Math.log10(step)) + 2) : 6;
  return Number(value.toFixed(decimals));
}

/** Compute an honest axis domain and tick positions for a dot strip.
 *  Starts at 0 unless doing so would compress the points into a narrow band.
 *  @param {number[]} values @returns {AxisDomain} */
export function dotStripDomain(values) {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) return { lo: 0, hi: 1, step: 0.25, ticks: [0, 0.25, 0.5, 0.75, 1], startsAtZero: true };

  const min = Math.min(...finite);
  const max = Math.max(...finite);
  if (max <= 0) return { lo: 0, hi: 1, step: 0.25, ticks: [0, 0.25, 0.5, 0.75, 1], startsAtZero: true };

  const startZero = min <= 0 || min === max || min / max <= 0.35;
  const rawSpan = startZero ? max : (max - min);
  const pad = startZero ? max * 0.08 : rawSpan * 0.12;
  const step = niceStep(rawSpan + pad * 2, 5);
  const lo = startZero ? 0 : Math.max(0, snap(Math.floor((min - pad) / step) * step, step));
  let hi = snap(Math.ceil((max + pad) / step) * step, step);
  if (hi <= lo) hi = snap(lo + step, step);

  /** @type {number[]} */
  const ticks = [];
  for (let t = lo; t <= hi + step * 0.001; t += step) ticks.push(snap(t, step));
  return { lo, hi, step, ticks, startsAtZero: lo === 0 };
}

/** Format an axis tick with enough decimals for `step`.
 *  @param {number} value @param {number} step @returns {string} */
function formatTick(value, step) {
  const decimals = step >= 1 ? 0 : Math.min(4, Math.max(1, Math.ceil(-Math.log10(step))));
  return value.toFixed(decimals);
}

/** Create an SVG element with class/presentation attributes (never inline style).
 *  @param {string} tag @param {Record<string, string | number>} attrs @returns {SVGElement} */
function svgEl(tag, attrs) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}

/** Render an SVG dot strip of repetition timings with IQR band, median tick, and vertical stacking.
 *  @param {number[]} sortedValues
 *  @param {SampleStats} stats
 *  @param {AxisDomain} domain
 *  @param {(ms: number) => string} formatValue
 *  @returns {SVGElement} */
export function renderDotStrip(sortedValues, stats, domain, formatValue) {
  const width = 640;
  const padL = 28;
  const padR = 28;
  const axisW = width - padL - padR;
  const r = 4;
  const minDx = r * 2 + 1;
  const span = domain.hi - domain.lo || 1;
  const xOf = (/** @type {number} */ v) => padL + ((v - domain.lo) / span) * axisW;

  // Assign each dot to the lowest row whose last dot is at least minDx away.
  /** @type {number[]} */
  const rowLastX = [];
  /** @type {{ x: number, row: number, value: number }[]} */
  const placed = [];
  for (const value of sortedValues) {
    const x = xOf(value);
    let row = 0;
    while (row < rowLastX.length && x - rowLastX[row] < minDx) row++;
    rowLastX[row] = x;
    placed.push({ x, row, value });
  }

  const maxRow = placed.reduce((m, d) => Math.max(m, d.row), 0);
  const rowStep = maxRow > 8 ? Math.max(4, Math.floor(80 / maxRow)) : 10;
  const bandHeight = Math.max(28, maxRow * rowStep + r * 2 + 12);
  const bandTop = 18;
  const axisY = bandTop + bandHeight + 4;
  const height = axisY + 28;
  const baseCy = axisY - 10;

  const loLabel = formatTick(domain.lo, domain.step);
  const hiLabel = formatTick(domain.hi, domain.step);
  const valsLabel = sortedValues.map((v) => formatValue(v)).join(', ');
  const svg = svgEl('svg', {
    class: 'dot-strip-svg',
    viewBox: `0 0 ${width} ${height}`,
    role: 'img',
    'aria-label': `Repetition timings dot strip from ${loLabel} to ${hiLabel} ms`
      + `${domain.startsAtZero ? ' (from 0)' : ' (zoomed axis, not from 0)'}: `
      + `${valsLabel}; median ${formatValue(stats.median)}; IQR ${formatValue(stats.q1)} to ${formatValue(stats.q3)}`,
  });

  // Median label above the band, clamped so it never clips at the left/right edges.
  const medX = xOf(stats.median);
  const medLabelX = Math.max(padL + 26, Math.min(width - padR - 26, medX));
  const medText = svgEl('text', { class: 'svg-label-strong', x: medLabelX.toFixed(1), y: 12, 'text-anchor': 'middle' });
  medText.textContent = `med ${formatValue(stats.median).replace(/\s*ms$/, '')}`;
  svg.appendChild(medText);

  if (stats.n >= 2 && stats.q3 > stats.q1) {
    const x1 = xOf(stats.q1);
    const x2 = xOf(stats.q3);
    svg.appendChild(svgEl('rect', {
      class: 'svg-iqr-band',
      x: x1.toFixed(1),
      y: bandTop,
      width: Math.max(2, x2 - x1).toFixed(1),
      height: bandHeight,
      rx: 2,
    }));
  }

  svg.appendChild(svgEl('line', { class: 'svg-axis-line', x1: padL, y1: axisY, x2: width - padR, y2: axisY }));

  domain.ticks.forEach((tick, i) => {
    const tx = xOf(tick).toFixed(1);
    svg.appendChild(svgEl('line', { class: 'svg-tick-line', x1: tx, y1: axisY, x2: tx, y2: axisY + 5 }));
    const label = svgEl('text', { class: 'svg-label', x: tx, y: axisY + 19, 'text-anchor': 'middle' });
    label.textContent = i === domain.ticks.length - 1 ? `${formatTick(tick, domain.step)} ms` : formatTick(tick, domain.step);
    svg.appendChild(label);
  });

  svg.appendChild(svgEl('line', {
    class: 'svg-median-line',
    x1: medX.toFixed(1),
    y1: bandTop - 2,
    x2: medX.toFixed(1),
    y2: axisY - 2,
  }));

  for (const dot of placed) {
    const circle = svgEl('circle', {
      class: 'svg-dot',
      cx: dot.x.toFixed(1),
      cy: (baseCy - dot.row * rowStep).toFixed(1),
      r,
    });
    const title = svgEl('title', {});
    title.textContent = formatValue(dot.value);
    circle.appendChild(title);
    svg.appendChild(circle);
  }

  return svg;
}

/** Hard upper bound on bars rendered by any histogram or counts chart. */
export const MAX_BARS = 32;

/** @typedef {{ label: string, value: number, valueText: string, ariaLabel: string, fillClass?: string }} BarItem */

/** Render a bounded list of horizontal SVG bars (`createElementNS` + presentation attributes only).
 *  @param {BarItem[]} items
 *  @param {{ maxBars?: number, maxValue?: number }} [opts]
 *  @returns {DocumentFragment} */
export function renderHistogram(items, opts = {}) {
  const maxBars = Math.max(0, opts.maxBars ?? MAX_BARS);
  const shown = items.slice(0, maxBars);
  const maxValue = opts.maxValue ?? Math.max(...shown.map((item) => item.value), 1e-12);
  const frag = document.createDocumentFragment();

  for (const item of shown) {
    const row = document.createElement('div');
    row.className = item.label.length >= 25 ? 'hist-row is-long-bits' : 'hist-row';

    const label = document.createElement('code');
    label.className = 'hist-label';
    label.textContent = item.label;

    const svg = svgEl('svg', {
      class: 'hist-bar-svg',
      viewBox: '0 0 100 10',
      preserveAspectRatio: 'none',
      role: 'img',
      'aria-label': item.ariaLabel,
    });
    svg.appendChild(svgEl('rect', { class: 'hist-bar-bg', x: 0, y: 0, width: 100, height: 10 }));
    const pct = item.value > 0 ? Math.max(0.8, Math.min(100, (item.value / maxValue) * 100)) : 0;
    svg.appendChild(svgEl('rect', {
      class: item.fillClass ? `hist-bar-fill ${item.fillClass}` : 'hist-bar-fill',
      x: 0,
      y: 0,
      width: pct.toFixed(2),
      height: 10,
    }));

    const value = document.createElement('span');
    value.className = 'hist-value';
    value.textContent = item.valueText;

    row.append(label, svg, value);
    frag.appendChild(row);
  }

  return frag;
}

/** @typedef {{ lo: number, hi: number, minExp: number, maxExp: number, ticks: number[] }} LogRatioDomain */

/** Compute a base-10 log axis domain for ratios centred on 1.
 *  Defaults to 0.1..100 and widens by powers of 10 if any value falls outside.
 *  @param {number[]} ratios @returns {LogRatioDomain} */
export function logRatioDomain(ratios) {
  let minExp = -1;
  let maxExp = 2;
  for (const r of ratios) {
    if (!(r > 0) || !Number.isFinite(r)) continue;
    const exp = Math.log10(r);
    if (exp < minExp) minExp = Math.floor(exp);
    if (exp > maxExp) maxExp = Math.ceil(exp);
  }
  /** @type {number[]} */
  const ticks = [];
  for (let e = minExp; e <= maxExp; e++) {
    ticks.push(e < 0 ? Number((10 ** e).toFixed(-e)) : 10 ** e);
  }
  return { lo: ticks[0], hi: ticks[ticks.length - 1], minExp, maxExp, ticks };
}

/** Format a power-of-10 tick cleanly without scientific notation for common ranges.
 *  @param {number} value @returns {string} */
export function formatLogTick(value) {
  if (value >= 1 && value < 1e6) return String(Math.round(value));
  if (value >= 0.0001 && value < 1) {
    const exp = Math.round(-Math.log10(value));
    return value.toFixed(Math.max(1, exp));
  }
  return value.toExponential(0);
}

/** Map a positive ratio onto an x coordinate in `[padL, width - padR]`.
 *  @param {number} value @param {LogRatioDomain} domain @param {number} padL @param {number} axisW */
function logXOf(value, domain, padL, axisW) {
  const span = domain.maxExp - domain.minExp || 1;
  const clamped = Math.max(domain.minExp, Math.min(domain.maxExp, Math.log10(value)));
  return padL + ((clamped - domain.minExp) / span) * axisW;
}

/** Render the log ratio axis tick header SVG (decorative; column header carries the text).
 *  @param {LogRatioDomain} domain @returns {SVGElement} */
export function renderLogRatioHeaderSvg(domain) {
  const width = 240;
  const height = 18;
  const padL = 16;
  const padR = 16;
  const axisW = width - padL - padR;

  const svg = svgEl('svg', {
    class: 'log-axis-header-svg',
    viewBox: `0 0 ${width} ${height}`,
    'aria-hidden': 'true',
  });
  svg.appendChild(svgEl('line', { class: 'svg-axis-line', x1: padL, y1: 15, x2: width - padR, y2: 15 }));

  for (const tick of domain.ticks) {
    const tx = logXOf(tick, domain, padL, axisW).toFixed(1);
    const label = svgEl('text', {
      class: tick === 1 ? 'svg-label-strong' : 'svg-label',
      x: tx,
      y: 11,
      'text-anchor': 'middle',
    });
    label.textContent = formatLogTick(tick);
    svg.appendChild(label);
  }
  return svg;
}

/** Render a single row's log ratio stem + dot on the shared log axis centred on 1.
 *  @param {number} ratio @param {LogRatioDomain} domain @param {string} ariaLabel @param {string} [titleText]
 *  @returns {SVGElement} */
export function renderLogRatioCellSvg(ratio, domain, ariaLabel, titleText) {
  const width = 240;
  const height = 20;
  const padL = 16;
  const padR = 16;
  const axisW = width - padL - padR;

  const svg = svgEl('svg', {
    class: 'log-axis-svg',
    viewBox: `0 0 ${width} ${height}`,
    role: 'img',
    'aria-label': ariaLabel,
  });

  for (const tick of domain.ticks) {
    const tx = logXOf(tick, domain, padL, axisW).toFixed(1);
    svg.appendChild(svgEl('line', {
      class: tick === 1 ? 'svg-ratio-zero' : 'svg-grid-line',
      x1: tx,
      y1: 2,
      x2: tx,
      y2: 18,
    }));
  }

  if (ratio > 0 && Number.isFinite(ratio)) {
    const x1 = logXOf(1, domain, padL, axisW);
    const x2 = logXOf(ratio, domain, padL, axisW);
    svg.appendChild(svgEl('line', {
      class: 'svg-ratio-stem',
      x1: x1.toFixed(1),
      y1: 10,
      x2: x2.toFixed(1),
      y2: 10,
    }));
    const dot = svgEl('circle', {
      class: 'svg-dot',
      cx: x2.toFixed(1),
      cy: 10,
      r: 3.5,
    });
    if (titleText) {
      const title = svgEl('title', {});
      title.textContent = titleText;
      dot.appendChild(title);
    }
    svg.appendChild(dot);
  }

  return svg;
}
