// @ts-check
// Scroll-driven story page: scenes 1 (state vector), 2 (gate sweep), 3 (fusion wipe) and 5 (links).
// Uses only engine-free exports from api.js and never creates an engine or touches navigator.gpu.

import { OPT_IN_QUBITS, stateBytes } from '../../engine/api.js';
import { formatByteSize, formatMs, indexToBitstring } from '../format.js';
import { formatRatio } from '../timing-view.js';
import { buildBenchmarksSceneData, buildBenchmarksSteps, formatMsTick, logBarFraction } from './benchmarks-scene.js';
import { buildFusionSceneData, buildFusionSteps, formatFusionCounts } from './fusion-scene.js';
import { SCENE2_QUBITS, gatePairs, gateStride } from './gate-pairs.js';

const SVG_NS = 'http://www.w3.org/2000/svg';

const MIN_QUBITS = 1;
const MAX_QUBITS = OPT_IN_QUBITS[OPT_IN_QUBITS.length - 1];
const DOT_CAP_EXP = 12;
const DOT_CAP = 2 ** DOT_CAP_EXP;
const BYTES_PER_AMP = stateBytes(0);
const CANVAS_PAD = 8;
const CANVAS_INNER = 256;
const CANVAS_SIZE = CANVAS_INNER + CANVAS_PAD * 2;
const REDUCED_QUERY = '(prefers-reduced-motion: reduce)';

/** @type {Set<number>} */
const MILESTONES = new Set([
  MIN_QUBITS,
  4,
  8,
  DOT_CAP_EXP,
  Math.round((DOT_CAP_EXP + MAX_QUBITS) / 2) - 4,
  Math.round((DOT_CAP_EXP + MAX_QUBITS) / 2),
  ...OPT_IN_QUBITS,
  MAX_QUBITS,
]);

/** Format an integer with thousands separators.
 *  @param {number} value @returns {string} */
function formatInt(value) {
  return value.toLocaleString('en-US');
}

/** Create an HTML element with optional class and textContent.
 *  @param {string} tag @param {string} [className] @param {string} [text] @returns {HTMLElement} */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Read current CSS theme colours once for flat canvas rendering.
 *  @returns {{ fill: string, bg: string, border: string }} */
function readPalette() {
  const styles = getComputedStyle(document.documentElement);
  return {
    fill: styles.getPropertyValue('--accent-fill').trim(),
    bg: styles.getPropertyValue('--surface-alt').trim(),
    border: styles.getPropertyValue('--border').trim(),
  };
}

/** Draw one state-vector matrix frame once onto its canvas.
 *  @param {HTMLCanvasElement} canvas @param {number} n
 *  @param {{ fill: string, bg: string, border: string }} palette */
function drawStateFrame(canvas, n, palette) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, w, h);

  const displayExp = Math.min(n, DOT_CAP_EXP);
  const cols = 2 ** Math.ceil(displayExp / 2);
  const rows = 2 ** Math.floor(displayExp / 2);
  const cellW = CANVAS_INNER / cols;
  const cellH = CANVAS_INNER / rows;
  const gap = cellW <= 4 ? 1 : Math.min(4, Math.floor(Math.min(cellW, cellH) * 0.14));

  const drawW = cellW - gap;
  const drawH = cellH - gap;
  const isCapped = n > DOT_CAP_EXP;

  // Fill cells flat with theme accent on an exact power-of-2 pitch so no moiré appears.
  ctx.fillStyle = palette.fill;
  for (let r = 0; r < rows; r++) {
    const y = CANVAS_PAD + r * cellH;
    for (let c = 0; c < cols; c++) {
      const x = CANVAS_PAD + c * cellW;
      ctx.fillRect(x, y, drawW, drawH);
    }
  }

  if (isCapped) {
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = 2;
    ctx.strokeRect(CANVAS_PAD - 3, CANVAS_PAD - 3, CANVAS_INNER + 6 - gap, CANVAS_INNER + 6 - gap);
  }
}

/** Build description copy for a step at `n` qubits.
 *  @param {number} n @returns {string} */
function describeStep(n) {
  const amps = 2 ** n;
  const bytes = stateBytes(n);
  if (n === MIN_QUBITS) {
    return `${formatInt(amps)} complex amplitudes (${formatByteSize(BYTES_PER_AMP)} each, f32): ${formatByteSize(bytes)}.`;
  }
  if (n === DOT_CAP_EXP) {
    return `Dot limit reached at ${formatInt(DOT_CAP)} dots (${formatInt(amps)} amplitudes). Above this, each dot groups multiple amplitudes.`;
  }
  if (n > DOT_CAP_EXP) {
    const perDot = 2 ** (n - DOT_CAP_EXP);
    return `${formatInt(amps)} amplitudes. Memory doubles again; each dot stands for ${formatInt(perDot)} amplitudes.`;
  }
  return `${formatInt(amps)} amplitudes. Adding a qubit doubles the vector size and memory footprint.`;
}

/** Build a single frame card for `n` qubits.
 *  @param {number} n @param {number} index @param {number} total
 *  @returns {{ node: HTMLElement, canvas: HTMLCanvasElement }} */
function createFrame(n, index, total) {
  const amps = 2 ** n;
  const bytes = stateBytes(n);
  const perDot = n <= DOT_CAP_EXP ? 1 : 2 ** (n - DOT_CAP_EXP);
  const dots = Math.min(amps, DOT_CAP);

  const frame = el('div', 'state-frame');
  frame.dataset.n = String(n);
  frame.dataset.step = String(n);
  if (index === 0) frame.classList.add('is-first');
  if (index === total - 1) frame.classList.add('is-last');
  if (MILESTONES.has(n)) frame.classList.add('is-milestone');
  assignFrameRange(frame, index, total);

  const readout = el('div', 'frame-readout');
  readout.append(
    el('span', 'frame-qubits', `n = ${n}`),
    el('span', 'frame-memory', formatByteSize(bytes)),
  );

  const stats = el(
    'p',
    'frame-stats',
    `${formatInt(amps)} amplitudes · ${formatByteSize(BYTES_PER_AMP)} each`,
  );

  const canvas = /** @type {HTMLCanvasElement} */ (document.createElement('canvas'));
  canvas.className = 'frame-canvas';
  canvas.width = CANVAS_SIZE;
  canvas.height = CANVAS_SIZE;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute(
    'aria-label',
    `State vector at ${n} qubits: ${formatInt(amps)} amplitudes, ${formatByteSize(bytes)}. ${perDot === 1 ? '1 dot per amplitude' : `${formatInt(dots)} dots, 1 dot per ${formatInt(perDot)} amplitudes`}.`,
  );

  const legend = el(
    'p',
    'frame-legend',
    perDot === 1
      ? `${formatInt(dots)} dots · 1 dot = 1 amplitude`
      : `${formatInt(dots)} dots (capped) · 1 dot = ${formatInt(perDot)} amplitudes`,
  );

  const ruler = el('div', 'mem-ruler');
  const track = el('div', 'mem-ruler-track');
  const fill = el('div', 'mem-ruler-fill');
  fill.style.width = `${((n / MAX_QUBITS) * 100).toFixed(2)}%`;
  track.append(fill);

  const labels = el('div', 'mem-ruler-labels');
  labels.append(
    el('span', '', formatByteSize(stateBytes(MIN_QUBITS))),
    el('span', 'mem-ruler-mid', 'log2 scale'),
    el('span', '', formatByteSize(stateBytes(MAX_QUBITS))),
  );
  ruler.append(track, labels);

  frame.append(readout, stats, canvas, legend, ruler);
  return { node: frame, canvas };
}

/** Build one scrolling step row for `n` qubits.
 *  @param {number} n @returns {HTMLElement} */
function createStep(n) {
  const item = el('li', 'step');
  item.dataset.n = String(n);
  item.dataset.step = String(n);

  const head = el('div', 'step-head');
  head.append(
    el('span', 'step-title', `${n} ${n === 1 ? 'qubit' : 'qubits'}`),
    el('span', 'step-bytes', formatByteSize(stateBytes(n))),
  );

  item.append(head, el('p', 'step-copy', describeStep(n)));
  if (OPT_IN_QUBITS.includes(n)) {
    item.append(el('span', 'step-tag', 'Opt-in limit'));
  }
  return item;
}

/** Create an SVG element with presentation attributes and optional class.
 *  @param {string} tag @param {Record<string, string | number>} attrs @param {string} [className]
 *  @returns {SVGElement} */
function svgEl(tag, attrs, className) {
  const node = document.createElementNS(SVG_NS, tag);
  if (className) node.setAttribute('class', className);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  return node;
}

/** Assign the scroll-timeline range string for one frame slot.
 *  @param {HTMLElement} frame @param {number} index @param {number} total */
function assignFrameRange(frame, index, total) {
  const startPct = (index / total) * 100;
  const endPct = ((index + 1) / total) * 100;
  const rangeStart = index === 0 ? 'entry 0%' : `contain ${startPct.toFixed(3)}%`;
  const rangeEnd = index === total - 1 ? 'exit 100%' : `contain ${endPct.toFixed(3)}%`;
  frame.dataset.range = `${rangeStart} ${rangeEnd}`;
}

/** Build the 16-amplitude butterfly SVG for a Hadamard acting on qubit `k`.
 *  @param {number} k @param {Array<[number, number]>} pairs @returns {SVGElement} */
function createGateDiagram(k, pairs) {
  const size = 2 ** SCENE2_QUBITS;
  const stride = gateStride(k);
  const padX = 8;
  const pitch = 33;
  const cellW = 29;
  const cellH = 30;
  const cellY = 92;
  const width = padX * 2 + pitch * size;
  const height = 166;
  const activeBitPos = SCENE2_QUBITS - 1 - k;
  const pairDesc = pairs.map(([lo, hi]) => `(${lo}, ${hi})`).join(', ');

  const svg = svgEl('svg', {
    viewBox: `0 0 ${width} ${height}`,
    role: 'img',
    'aria-label': `Hadamard on qubit ${k}, stride ${stride}. Updated pairs: ${pairDesc}.`,
  }, 'gate-svg');

  const laneStep = stride === 1 ? 0 : Math.min(14, Math.floor(58 / (stride - 1)));
  const baseLaneY = stride === 1 ? 62 : 76;

  for (let p = 0; p < pairs.length; p++) {
    const [lo, hi] = pairs[p];
    const lane = lo % stride;
    const laneY = baseLaneY - lane * laneStep;
    const x0 = padX + lo * pitch + cellW / 2;
    const x1 = padX + hi * pitch + cellW / 2;
    const primary = p === 0 ? ' is-primary' : '';

    svg.append(
      svgEl('path', { d: `M ${x0} ${cellY} V ${laneY} H ${x1} V ${cellY}` }, `gate-bracket${primary}`),
      svgEl('circle', { cx: x0, cy: cellY, r: p === 0 ? 2.8 : 2.1 }, 'gate-anchor'),
      svgEl('circle', { cx: x1, cy: cellY, r: p === 0 ? 2.8 : 2.1 }, 'gate-anchor'),
    );
  }

  for (let i = 0; i < size; i++) {
    const x = padX + i * pitch;
    const cx = x + cellW / 2;
    const isOne = ((i >> k) & 1) === 1;
    const bits = indexToBitstring(i, SCENE2_QUBITS);

    svg.append(svgEl('rect', { x, y: cellY, width: cellW, height: cellH, rx: 2 }, isOne ? 'gate-cell-one' : 'gate-cell-zero'));

    const indexText = svgEl('text', { x: cx, y: cellY + 19, 'text-anchor': 'middle' }, isOne ? 'gate-cell-index gate-cell-one-text' : 'gate-cell-index');
    indexText.textContent = String(i);
    svg.append(indexText);

    const bitsText = svgEl('text', { x: cx, y: cellY + cellH + 16, 'text-anchor': 'middle' }, 'gate-cell-bits');
    for (let b = 0; b < bits.length; b++) {
      const span = svgEl('tspan', {}, b === activeBitPos ? 'gate-bit-active' : undefined);
      span.textContent = bits[b];
      bitsText.append(span);
    }
    svg.append(bitsText);
  }

  const axisNote = svgEl('text', { x: width / 2, y: height - 10, 'text-anchor': 'middle' }, 'gate-axis-note');
  axisNote.textContent = `basis labels q3 q2 q1 q0 (q0 = LSB) · bit ${k} highlighted · ${stride === 1 ? 'adjacent pairs' : `stride 2^${k} = ${stride}`}`;
  svg.append(axisNote);

  return svg;
}

/** Build one scene-2 frame card for Hadamard on qubit `k`.
 *  @param {number} k @param {number} index @param {number} total @returns {HTMLElement} */
function createGateFrame(k, index, total) {
  const stride = gateStride(k);
  const pairs = gatePairs(SCENE2_QUBITS, k);
  const frame = el('div', 'gate-frame');
  frame.dataset.step = String(k);
  if (index === 0) frame.classList.add('is-first');
  if (index === total - 1) frame.classList.add('is-last');
  assignFrameRange(frame, index, total);

  const readout = el('div', 'frame-readout');
  readout.append(el('span', 'frame-qubits', `H on q${k}`), el('span', 'frame-memory', `stride = ${stride} (2^${k})`));

  const stats = el('p', 'frame-stats', `n = ${SCENE2_QUBITS} · ${2 ** SCENE2_QUBITS} amplitudes · ${pairs.length} independent pairs`);
  const list = el('ul', 'gate-pair-list');
  list.setAttribute('aria-label', `Amplitude pairs for qubit ${k}`);
  for (let p = 0; p < pairs.length; p++) {
    const [lo, hi] = pairs[p];
    list.append(el('li', p === 0 ? 'gate-pair-chip is-primary' : 'gate-pair-chip', `(${lo}, ${hi})`));
  }

  const legend = el('p', 'frame-legend', `Pairs connect bit ${k} = 0 to bit ${k} = 1; q0 is the least significant bit (rightmost).`);
  frame.append(readout, stats, createGateDiagram(k, pairs), list, legend);
  return frame;
}

/** Build one scrolling step row for Hadamard on qubit `k`.
 *  @param {number} k @returns {HTMLElement} */
function createGateStep(k) {
  const stride = gateStride(k);
  const item = el('li', 'step');
  item.dataset.step = String(k);

  const head = el('div', 'step-head');
  head.append(el('span', 'step-title', `Qubit ${k}${k === 0 ? ' (LSB)' : k === SCENE2_QUBITS - 1 ? ' (MSB)' : ''}`), el('span', 'step-bytes', `stride ${stride}`));

  const copy = k === 0
    ? `Hadamard pairs adjacent amplitudes (i, i + 1) because qubit 0 is the least significant bit.`
    : `Hadamard pairs amplitudes separated by 2^${k} = ${stride}: every index with bit ${k} = 0 pairs with i + ${stride}.`;
  item.append(head, el('p', 'step-copy', copy));
  return item;
}

/** Activate a single step and matching frame (IntersectionObserver fallback).
 *  @param {string} target @param {HTMLElement[]} frames @param {HTMLElement[]} steps */
function setActive(target, frames, steps) {
  for (const frame of frames) frame.classList.toggle('is-active', frame.dataset.step === target);
  for (const step of steps) step.classList.toggle('is-active', step.dataset.step === target);
}

/** Wire view()-timeline animation ranges or IntersectionObserver fallback for one scene.
 *  @param {HTMLElement[]} frames @param {HTMLElement[]} steps
 *  @param {boolean} supportsViewTimeline @param {boolean} reducedMotion */
function bindSceneScroll(frames, steps, supportsViewTimeline, reducedMotion) {
  if (supportsViewTimeline && !reducedMotion) {
    for (const frame of frames) {
      if (frame.dataset.range) frame.style.animationRange = frame.dataset.range;
    }
    return;
  }
  if (reducedMotion || frames.length === 0) return;
  setActive(frames[0].dataset.step ?? '', frames, steps);
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const stepKey = /** @type {HTMLElement} */ (entry.target).dataset.step;
          if (stepKey !== undefined) setActive(stepKey, frames, steps);
        }
      },
      { rootMargin: '-35% 0px -45% 0px', threshold: 0 },
    );
    for (const step of steps) observer.observe(step);
  }
}

/** Build the SVG tick strip for either the unfused or fused op list on the shared opsIn axis.
 *  @param {import('./fusion-scene.js').FusionSceneData} data @param {'unfused' | 'fused'} kind
 *  @returns {SVGElement} */
function createFusionSvg(data, kind) {
  const ops = kind === 'unfused' ? data.unfusedOps : data.fusedOps;
  const width = 600;
  const height = 132;
  const padX = 12;
  const plotW = width - padX * 2;
  const plotTop = 14;
  const plotH = 92;
  const baseY = plotTop + plotH;
  const slotW = plotW / data.opsIn;
  const tickW = Math.max(1.6, slotW - 1.2);

  const label = kind === 'unfused'
    ? `Unfused ${data.family.toUpperCase()} ${data.numQubits}: ${data.opsIn} ops on the shared ${data.opsIn}-slot axis.`
    : `Fused ${data.family.toUpperCase()} ${data.numQubits} at K=${data.maxQubits} (${data.strategy}): ${data.opsOut} ops on the shared ${data.opsIn}-slot axis.`;
  const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': label }, 'fusion-svg');

  svg.append(
    svgEl('line', { x1: padX, y1: plotTop, x2: padX + plotW, y2: plotTop }, 'fusion-guide'),
    svgEl('line', { x1: padX, y1: baseY, x2: padX + plotW, y2: baseY }, 'fusion-baseline'),
  );

  for (let i = 0; i < ops.length; i++) {
    const h = Math.max(8, (ops[i].width / data.maxQubits) * plotH);
    const x = padX + i * slotW;
    svg.append(svgEl('rect', {
      x: x.toFixed(2),
      y: (baseY - h).toFixed(2),
      width: tickW.toFixed(2),
      height: h.toFixed(2),
    }, kind === 'unfused' ? 'fusion-tick-unfused' : 'fusion-tick-fused'));
  }

  if (kind === 'fused') {
    const cutX = padX + data.opsOut * slotW;
    svg.append(svgEl('line', { x1: cutX.toFixed(2), y1: plotTop - 4, x2: cutX.toFixed(2), y2: baseY + 4 }, 'fusion-cut-line'));
    const cutLabel = svgEl('text', { x: (cutX + 6).toFixed(2), y: plotTop + 10 }, 'fusion-cut-label');
    cutLabel.textContent = `${data.opsOut} ops (−${data.eliminatedOps})`;
    svg.append(cutLabel);
  }

  const startLabel = svgEl('text', { x: padX, y: height - 8, 'text-anchor': 'start' }, 'fusion-axis-label');
  startLabel.textContent = '1';
  const endLabel = svgEl('text', { x: padX + plotW, y: height - 8, 'text-anchor': 'end' }, 'fusion-axis-label');
  endLabel.textContent = `${data.opsIn}`;
  svg.append(startLabel, endLabel);
  return svg;
}

/** Populate scene 3 (fusion wipe) once at load from `data`.
 *  @param {HTMLElement} stage @param {HTMLElement} stepList
 *  @param {import('./fusion-scene.js').FusionSceneData} data
 *  @returns {{ wipeStage: HTMLElement, steps: HTMLElement[] }} */
function renderFusionScene(stage, stepList, data) {
  const readout = el('div', 'frame-readout');
  readout.append(
    el('span', 'frame-qubits', `${data.family.toUpperCase()} ${data.numQubits}`),
    el('span', 'frame-memory', formatFusionCounts(data)),
  );
  const stats = el(
    'p',
    'frame-stats',
    `K = ${data.maxQubits} · strategy ${data.strategy} · ${data.eliminatedOps} eliminated (−${data.reductionPct}%) · fused in ${formatMs(data.fusionMs)}`,
  );

  const axisRow = el('div', 'fusion-axis-row');
  axisRow.append(
    el('span', '', 'op 1'),
    el('span', '', `op ${Math.round(data.opsIn / 2)}`),
    el('span', '', `op ${data.opsIn}`),
  );

  const wipeStage = el('div', 'fusion-wipe-stage');
  wipeStage.dataset.wipe = '0';

  const unfusedLayer = el('div', 'fusion-layer fusion-layer-unfused');
  const unfusedHead = el('div', 'fusion-layer-head fusion-layer-head-unfused', `Unfused · ${data.opsIn} ops`);
  unfusedLayer.append(unfusedHead, createFusionSvg(data, 'unfused'));

  const fusedLayer = el('div', 'fusion-layer fusion-layer-fused');
  const fusedHead = el('div', 'fusion-layer-head fusion-layer-head-fused', `Fused (K=${data.maxQubits}, ${data.strategy}) · ${data.opsOut} ops`);
  fusedLayer.append(fusedHead, createFusionSvg(data, 'fused'));

  wipeStage.append(unfusedLayer, fusedLayer, el('div', 'fusion-wipe-rule'));

  const key = el('div', 'fusion-key');
  const unfusedItem = el('span');
  unfusedItem.append(el('span', 'fusion-swatch fusion-swatch-unfused'), `Unfused (${data.opsIn})`);
  const fusedItem = el('span');
  fusedItem.append(el('span', 'fusion-swatch fusion-swatch-fused'), `Fused (${data.opsOut})`);
  key.append(unfusedItem, fusedItem, el('span', '', `Tick height = qubits touched (1 to ${data.maxQubits}).`));

  const legend = el('p', 'frame-legend', `Fusion runs once at load using M4 settings (K = ${data.maxQubits}, ${data.strategy}). Nothing runs on scroll.`);
  stage.append(readout, stats, axisRow, wipeStage, key, legend);

  /** @type {HTMLElement[]} */
  const steps = [];
  for (const def of buildFusionSteps(data)) {
    const item = el('li', 'step');
    item.dataset.step = def.key;
    item.dataset.wipe = def.wipe;
    const head = el('div', 'step-head');
    head.append(el('span', 'step-title', def.title), el('span', 'step-bytes', def.badge));
    item.append(head, el('p', 'step-copy', def.copy));
    stepList.append(item);
    steps.push(item);
  }
  return { wipeStage, steps };
}

/** Fallback wipe progression via IntersectionObserver when animation-timeline: view() is absent.
 *  @param {HTMLElement} wipeStage @param {HTMLElement[]} steps
 *  @param {boolean} supportsViewTimeline @param {boolean} reducedMotion */
function bindFusionWipe(wipeStage, steps, supportsViewTimeline, reducedMotion) {
  if (supportsViewTimeline || reducedMotion || steps.length === 0) return;
  const applyStep = (/** @type {HTMLElement} */ target) => {
    const wipe = target.dataset.wipe ?? '0';
    wipeStage.dataset.wipe = wipe;
    for (const step of steps) step.classList.toggle('is-active', step === target);
  };
  applyStep(steps[0]);
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) applyStep(/** @type {HTMLElement} */ (entry.target));
        }
      },
      { rootMargin: '-35% 0px -45% 0px', threshold: 0 },
    );
    for (const step of steps) observer.observe(step);
  }
}

/** Build the log-axis SVG bar for one benchmark row.
 *  @param {import('./benchmarks-scene.js').BenchmarkBar} bar
 *  @param {import('./benchmarks-scene.js').LogMsDomain} domain @returns {SVGElement} */
function createBenchBarSvg(bar, domain) {
  const width = 260;
  const height = 14;
  const frac = logBarFraction(bar.ms, domain);
  const ratioDesc = bar.ratio !== null ? `, ratio ${formatRatio(bar.ratio)} (above 1 means WebGPU took longer)` : '';
  const svg = svgEl('svg', {
    viewBox: `0 0 ${width} ${height}`,
    preserveAspectRatio: 'none',
    role: 'img',
    'aria-label': `${bar.label}: ${formatMs(bar.ms)}${ratioDesc}`,
  }, 'bench-bar-svg');
  svg.append(svgEl('rect', { x: 0, y: 1, width, height: 12, rx: 1 }, 'bench-bar-bg'));
  const span = domain.maxExp - domain.minExp || 1;
  for (const tick of domain.ticks) {
    const tx = ((Math.log10(tick) - domain.minExp) / span) * width;
    if (tx > 2 && tx < width - 2) {
      svg.append(svgEl('line', { x1: tx.toFixed(1), y1: 0, x2: tx.toFixed(1), y2: height }, 'bench-grid-line'));
    }
  }
  svg.append(svgEl('rect', { x: 0, y: 1, width: (frac * width).toFixed(2), height: 12, rx: 1 }, `bench-bar-fill is-${bar.kind}`));
  return svg;
}

/** Populate scene 4 (WebGPU medians vs CUDA qsim / qsim-fused) once at load.
 *  @param {HTMLElement} stage @param {HTMLElement} stepList
 *  @param {import('./benchmarks-scene.js').BenchmarksSceneData} data @returns {HTMLElement[]} */
function renderBenchmarksScene(stage, stepList, data) {
  const readout = el('div', 'frame-readout');
  readout.append(
    el('span', 'frame-qubits', data.hasMeasurements ? 'Your GPU vs CUDA' : 'CUDA reference only'),
    el('span', 'frame-memory', `${data.domain.lo}–${data.domain.hi} ms`),
  );

  const refBox = el('div', 'bench-meta');
  refBox.append(el('p', 'frame-stats', data.referenceLine), el('p', 'frame-stats', data.overheadLine));
  if (data.adapters.length > 0) {
    refBox.append(el('p', 'frame-stats', `This tab: ${data.adapters.join(', ')}`));
  }
  stage.append(readout, refBox);

  if (!data.hasMeasurements) {
    const notice = el('p', 'bench-empty');
    notice.append('No WebGPU benchmarks saved in this tab yet. Showing CUDA reference bars only. ');
    const link = /** @type {HTMLAnchorElement} */ (el('a', 'bench-link', 'Open Simulator'));
    link.href = './index.html';
    notice.append(link, ' to run a benchmark.');
    stage.append(notice);
  }

  const chart = el('div', 'bench-chart');
  const axisRow = el('div', 'bench-axis-row');
  axisRow.append(el('span', 'bench-axis-spacer', 'Series'));
  const ticks = el('div', 'bench-axis-ticks');
  for (const tick of data.domain.ticks) ticks.append(el('span', '', formatMsTick(tick)));
  axisRow.append(ticks, el('span', 'bench-axis-right', 'ms / ratio'));
  chart.append(axisRow);

  for (const group of data.groups) {
    const block = el('div', 'bench-group');
    block.append(el('div', 'bench-group-head', `${group.familyLabel} · ${group.n}q`));
    for (const bar of group.bars) {
      const row = el('div', `bench-row is-${bar.kind}`);
      const meta = bar.ratio !== null
        ? `${formatMs(bar.ms)} · ratio ${formatRatio(bar.ratio)}`
        : formatMs(bar.ms);
      const val = el('span', 'bench-val', meta);
      if (bar.reps !== null) val.title = `n=${bar.reps} reps, ${bar.date ?? ''}`;
      row.append(el('span', 'bench-label', bar.label), createBenchBarSvg(bar, data.domain), val);
      block.append(row);
    }
    for (const item of group.unmatched) {
      block.append(el('p', 'bench-unmatched', `WebGPU (K=${item.fuse}): ${formatMs(item.ms)} — ${item.reason}`));
    }
    chart.append(block);
  }

  const key = el('div', 'fusion-key');
  const kQsim = el('span');
  kQsim.append(el('span', 'fusion-swatch bench-swatch-qsim'), 'CUDA qsim (off)');
  const kFused = el('span');
  kFused.append(el('span', 'fusion-swatch bench-swatch-fused'), `CUDA qsim-fused (K=${data.meta.fuse})`);
  const kWeb = el('span');
  kWeb.append(el('span', 'fusion-swatch bench-swatch-webgpu'), 'WebGPU');
  key.append(kQsim, kFused, kWeb, el('span', '', data.ratioNote));
  stage.append(chart, key);

  /** @type {HTMLElement[]} */
  const steps = [];
  for (const def of buildBenchmarksSteps(data)) {
    const item = el('li', 'step');
    item.dataset.step = def.key;
    item.dataset.focus = def.focus;
    const head = el('div', 'step-head');
    head.append(el('span', 'step-title', def.title), el('span', 'step-bytes', def.badge));
    item.append(head, el('p', 'step-copy', def.copy));
    stepList.append(item);
    steps.push(item);
  }
  return steps;
}

/** Highlight the active scene-4 step and matching bar series without animations on reduced motion.
 *  @param {HTMLElement} stage @param {HTMLElement[]} steps @param {boolean} reducedMotion */
function bindBenchFocus(stage, steps, reducedMotion) {
  if (reducedMotion || steps.length === 0) return;
  const apply = (/** @type {HTMLElement} */ target) => {
    stage.dataset.focus = target.dataset.focus ?? 'all';
    for (const step of steps) step.classList.toggle('is-active', step === target);
  };
  apply(steps[0]);
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) apply(/** @type {HTMLElement} */ (entry.target));
        }
      },
      { rootMargin: '-35% 0px -45% 0px', threshold: 0 },
    );
    for (const step of steps) observer.observe(step);
  }
}

function init() {
  const introCopy = document.getElementById('story-intro-copy');
  const scene1Lead = document.getElementById('scene-1-lead');
  const scene2Lead = document.getElementById('scene-2-lead');
  const scene3Lead = document.getElementById('scene-3-lead');
  const scene4Lead = document.getElementById('scene-4-lead');
  const scene5Copy = document.getElementById('scene-5-copy');
  const stage = document.getElementById('state-stage');
  const stepList = document.getElementById('scene-1-steps');
  const gateStage = document.getElementById('gate-stage');
  const gateStepList = document.getElementById('scene-2-steps');
  const fusionStage = document.getElementById('fusion-stage');
  const fusionStepList = document.getElementById('scene-3-steps');
  const benchStage = document.getElementById('bench-stage');
  const benchStepList = document.getElementById('scene-4-steps');
  if (!introCopy || !scene1Lead || !scene2Lead || !scene3Lead || !scene4Lead || !scene5Copy || !stage || !stepList || !gateStage || !gateStepList || !fusionStage || !fusionStepList || !benchStage || !benchStepList) return;

  const fusionData = buildFusionSceneData();
  const benchData = buildBenchmarksSceneData();
  scene3Lead.textContent =
    `${fusionData.family.toUpperCase()} ${fusionData.numQubits} has ${fusionData.opsIn} unfused ops. ` +
    `Fusing blocks up to K = ${fusionData.maxQubits} (${fusionData.strategy}) reduces that to ${fusionData.opsOut} ops (${formatFusionCounts(fusionData)}).`;
  scene4Lead.textContent = benchData.hasMeasurements
    ? `Saved WebGPU medians from this tab sit beside CUDA qsim and qsim-fused (K=${benchData.meta.fuse}, ${benchData.meta.fuseMode}) on a shared log axis.`
    : `CUDA qsim and qsim-fused (K=${benchData.meta.fuse}, ${benchData.meta.fuseMode}) medians on a shared log axis. Run a WebGPU benchmark to add your GPU beside them.`;

  introCopy.textContent =
    `A state-vector simulator stores one complex f32 amplitude (${formatByteSize(BYTES_PER_AMP)}) per basis state. ` +
    `From ${MIN_QUBITS} to ${MAX_QUBITS} qubits, every added qubit doubles the memory required.`;
  scene1Lead.textContent =
    `Individual dots represent one amplitude each up to ${formatInt(DOT_CAP)} amplitudes (n = ${DOT_CAP_EXP}). ` +
    `Above n = ${DOT_CAP_EXP}, the grid stays at ${formatInt(DOT_CAP)} dots and each dot stands for the amplitudes grouped beneath it.`;
  scene2Lead.textContent =
    `On a ${SCENE2_QUBITS}-qubit vector (${2 ** SCENE2_QUBITS} amplitudes), a Hadamard on qubit k updates ` +
    `disjoint pairs (i, i + 2^k) in place. Qubit 0 is the least significant bit, so its stride is 1.`;
  scene5Copy.textContent =
    `Launch the interactive simulator to run circuits on WebGPU or the CPU reference engine, ` +
    `with opt-in sizing up to ${OPT_IN_QUBITS.join(' or ')} qubits (${formatByteSize(stateBytes(MAX_QUBITS))} of state), ` +
    `or open Compare to benchmark against CUDA reference runs.`;

  const sizes = Array.from({ length: MAX_QUBITS - MIN_QUBITS + 1 }, (_, i) => MIN_QUBITS + i);
  /** @type {HTMLElement[]} */
  const frames = [];
  /** @type {HTMLElement[]} */
  const steps = [];
  /** @type {{ canvas: HTMLCanvasElement, n: number }[]} */
  const canvases = [];

  for (let i = 0; i < sizes.length; i++) {
    const n = sizes[i];
    const { node, canvas } = createFrame(n, i, sizes.length);
    stage.append(node);
    frames.push(node);
    canvases.push({ canvas, n });

    const step = createStep(n);
    stepList.append(step);
    steps.push(step);
  }

  const drawAll = () => {
    const palette = readPalette();
    for (const entry of canvases) drawStateFrame(entry.canvas, entry.n, palette);
  };
  drawAll();

  const colorScheme = window.matchMedia('(prefers-color-scheme: light)');
  colorScheme.addEventListener('change', drawAll);

  /** @type {HTMLElement[]} */
  const gateFrames = [];
  /** @type {HTMLElement[]} */
  const gateSteps = [];
  for (let k = 0; k < SCENE2_QUBITS; k++) {
    const frame = createGateFrame(k, k, SCENE2_QUBITS);
    gateStage.append(frame);
    gateFrames.push(frame);

    const step = createGateStep(k);
    gateStepList.append(step);
    gateSteps.push(step);
  }

  const { wipeStage, steps: fusionSteps } = renderFusionScene(fusionStage, fusionStepList, fusionData);
  const benchSteps = renderBenchmarksScene(benchStage, benchStepList, benchData);

  const supportsViewTimeline =
    typeof CSS !== 'undefined' && typeof CSS.supports === 'function' && CSS.supports('animation-timeline: view()');
  const reducedMotion = window.matchMedia(REDUCED_QUERY).matches;

  bindSceneScroll(frames, steps, supportsViewTimeline, reducedMotion);
  bindSceneScroll(gateFrames, gateSteps, supportsViewTimeline, reducedMotion);
  bindFusionWipe(wipeStage, fusionSteps, supportsViewTimeline, reducedMotion);
  bindBenchFocus(benchStage, benchSteps, reducedMotion);
}

init();
