// @ts-check
// Scroll-driven story page: scene 1 (state vector growth) and scene 5 (links into the simulator).
// Uses only engine-free exports from api.js and never creates an engine or touches navigator.gpu.

import { OPT_IN_QUBITS, stateBytes } from '../../engine/api.js';
import { formatByteSize } from '../format.js';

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
  if (index === 0) frame.classList.add('is-first');
  if (index === total - 1) frame.classList.add('is-last');
  if (MILESTONES.has(n)) frame.classList.add('is-milestone');

  const startPct = (index / total) * 100;
  const endPct = ((index + 1) / total) * 100;
  const rangeStart = index === 0 ? 'entry 0%' : `contain ${startPct.toFixed(3)}%`;
  const rangeEnd = index === total - 1 ? 'exit 100%' : `contain ${endPct.toFixed(3)}%`;
  frame.dataset.range = `${rangeStart} ${rangeEnd}`;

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

/** Activate a single step and matching frame (IntersectionObserver fallback).
 *  @param {number} n @param {HTMLElement[]} frames @param {HTMLElement[]} steps */
function setActive(n, frames, steps) {
  const target = String(n);
  for (const frame of frames) frame.classList.toggle('is-active', frame.dataset.n === target);
  for (const step of steps) step.classList.toggle('is-active', step.dataset.n === target);
}

function init() {
  const introCopy = document.getElementById('story-intro-copy');
  const scene1Lead = document.getElementById('scene-1-lead');
  const scene5Copy = document.getElementById('scene-5-copy');
  const stage = document.getElementById('state-stage');
  const stepList = document.getElementById('scene-1-steps');
  if (!introCopy || !scene1Lead || !scene5Copy || !stage || !stepList) return;

  introCopy.textContent =
    `A state-vector simulator stores one complex f32 amplitude (${formatByteSize(BYTES_PER_AMP)}) per basis state. ` +
    `From ${MIN_QUBITS} to ${MAX_QUBITS} qubits, every added qubit doubles the memory required.`;
  scene1Lead.textContent =
    `Individual dots represent one amplitude each up to ${formatInt(DOT_CAP)} amplitudes (n = ${DOT_CAP_EXP}). ` +
    `Above n = ${DOT_CAP_EXP}, the grid stays at ${formatInt(DOT_CAP)} dots and each dot stands for the amplitudes grouped beneath it.`;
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

  const supportsViewTimeline =
    typeof CSS !== 'undefined' && typeof CSS.supports === 'function' && CSS.supports('animation-timeline: view()');
  const reducedMotion = window.matchMedia(REDUCED_QUERY).matches;

  if (supportsViewTimeline && !reducedMotion) {
    for (const frame of frames) {
      if (frame.dataset.range) frame.style.animationRange = frame.dataset.range;
    }
  } else if (!reducedMotion) {
    setActive(sizes[0], frames, steps);
    if ('IntersectionObserver' in window) {
      const observer = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (!entry.isIntersecting) continue;
            const n = Number(/** @type {HTMLElement} */ (entry.target).dataset.n);
            if (Number.isInteger(n)) setActive(n, frames, steps);
          }
        },
        { rootMargin: '-35% 0px -45% 0px', threshold: 0 },
      );
      for (const step of steps) observer.observe(step);
    }
  }
}

init();
