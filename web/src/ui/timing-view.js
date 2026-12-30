// @ts-check

import { BENCH_FAMILIES, CUDA_REFERENCE, pairReference } from '../engine/api.js';
import { dotStripDomain, renderDotStrip } from './charts.js';
import { formatFusionSkipped, formatMs } from './format.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../engine/api.js').BenchmarkResult} BenchmarkResult */
/** @typedef {import('../engine/api.js').Circuit} Circuit */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('../engine/api.js').FusionInfo} FusionInfo */
/** @typedef {import('../engine/api.js').RunResult} RunResult */
/** @typedef {{ n: number, min: number, q1: number, median: number, q3: number, max: number, iqr: number, sorted: number[] }} SampleSummary */
/** @typedef {{ bezel: HTMLElement, screen: HTMLElement, live: HTMLElement }} LcdElements */
/** @typedef {
 *    | { kind: 'empty', info?: EngineInfo, note?: string, cancelled?: boolean }
 *    | { kind: 'lost' }
 *    | { kind: 'running', info: EngineInfo, mode: 'run' | 'benchmark', label: string, progress?: { phase: 'warmup' | 'timed', rep: number, reps: number, elapsedMs: number } | null }
 *    | { kind: 'error', info?: EngineInfo, message: string, previousState?: TimingState | null }
 *    | { kind: 'run', info: EngineInfo, circuit: Circuit, result: RunResult, previous?: boolean, cancelled?: boolean, note?: string }
 *    | { kind: 'benchmark', info: EngineInfo, family: BenchFamily | null, result: BenchmarkResult, warmup: number, previous?: boolean, cancelled?: boolean, note?: string }
 *  } TimingState */

/** Quantile of an ascending-sorted non-empty numeric array using linear interpolation (NumPy default).
 *  @param {number[]} sorted @param {number} q @returns {number} */
export function quantile(sorted, q) {
  if (sorted.length === 0) return NaN;
  if (sorted.length === 1) return sorted[0];
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return lo === hi ? sorted[lo] : sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

/** Summary statistics (median, IQR, min–max, n) for finite samples. Returns null when empty.
 *  @param {number[]} values @returns {SampleSummary | null} */
export function summarizeSamples(values) {
  const sorted = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (sorted.length === 0) return null;
  const q1 = quantile(sorted, 0.25);
  const median = quantile(sorted, 0.5);
  const q3 = quantile(sorted, 0.75);
  return {
    n: sorted.length,
    min: sorted[0],
    q1,
    median,
    q3,
    max: sorted[sorted.length - 1],
    iqr: q3 - q1,
    sorted,
  };
}

/** Summarize GPU timestamp samples, counting excluded NaN / non-finite values.
 *  @param {number[]} values @returns {{ stats: SampleSummary | null, total: number, excluded: number }} */
export function summarizeGpuSamples(values) {
  const stats = summarizeSamples(values);
  const total = values.length;
  return { stats, total, excluded: total - (stats?.n ?? 0) };
}

/** Format a ratio neutrally without green/red or faster/slower wording.
 *  @param {number} ratio @returns {string} */
export function formatRatio(ratio) {
  if (!Number.isFinite(ratio)) return '—';
  if (ratio >= 100) return ratio.toFixed(0);
  if (ratio >= 10) return ratio.toFixed(1);
  return ratio.toFixed(2);
}

/** @typedef {{ adapter: string, family: BenchFamily, numQubits: number, fuse: number, medianMs: number, reps: number }} MeasuredMedian */

/** Estimate warm execution time for a larger circuit by scaling this adapter's closest smaller
 *  measured benchmark median by 2^Δn. Returns null when no smaller matching measurement exists.
 *  @param {MeasuredMedian[]} history
 *  @param {{ adapter: string, family: BenchFamily, numQubits: number, fuse: number }} query
 *  @returns {{ estimatedMs: number, baseMs: number, baseQubits: number, delta: number, text: string } | null} */
export function estimateScaledTime(history, query) {
  /** @type {MeasuredMedian | null} */
  let best = null;
  for (const entry of history) {
    if (entry.adapter !== query.adapter) continue;
    if (entry.family !== query.family) continue;
    if (entry.fuse !== query.fuse) continue;
    if (!Number.isFinite(entry.medianMs) || entry.medianMs <= 0) continue;
    if (entry.numQubits === query.numQubits) return null;
    if (entry.numQubits > query.numQubits) continue;
    if (!best || entry.numQubits > best.numQubits) best = entry;
  }
  if (!best) return null;
  const delta = query.numQubits - best.numQubits;
  const estimatedMs = best.medianMs * 2 ** delta;
  if (!Number.isFinite(estimatedMs)) return null;
  return {
    estimatedMs,
    baseMs: best.medianMs,
    baseQubits: best.numQubits,
    delta,
    text: `Est. ~${formatMs(estimatedMs)} (${best.numQubits}q median ${formatMs(best.medianMs)} × 2^${delta}; state-size scaling only)`,
  };
}

/** Format a concise fusion summary with op counts and host fusion time.
 *  @param {FusionInfo | null} fusion @returns {string | null} */
export function formatFusionSummary(fusion) {
  if (!fusion) return null;
  if (fusion.skippedAbove !== undefined) {
    const text = formatFusionSkipped(fusion.skippedAbove);
    return text[0].toUpperCase() + text.slice(1);
  }
  return `Fusion K=${fusion.maxQubits} (${CUDA_REFERENCE.meta.fuseMode}): `
    + `${fusion.opsIn} → ${fusion.opsOut} ops, fused in ${formatMs(fusion.ms)}`;
}

/** The fusion part of the timing section's meta line; empty when fusion is off.
 *  @param {FusionInfo | null} fusion @returns {string} */
function fusionMetaText(fusion) {
  if (!fusion) return '';
  if (fusion.skippedAbove !== undefined) return ` · ${formatFusionSkipped(fusion.skippedAbove)}`;
  return ` · fusion K=${fusion.maxQubits}: ${fusion.opsIn} → ${fusion.opsOut} ops`;
}

/** Build the reference comparison line and method note for a benchmark result.
 *  Returns null for the CPU backend (no CUDA line is shown for CPU timings).
 *  @param {EngineInfo} info
 *  @param {BenchFamily | null} family
 *  @param {BenchmarkResult} result
 *  @returns {{ line: string, note: string } | null} */
export function buildReferenceText(info, family, result) {
  if (info.backend === 'cpu') return null;
  if (family === null) return { line: 'Custom circuit: no M4 reference row.', note: '' };
  const pair = pairReference(family, result);
  if (pair.backend === null) return { line: pair.reason, note: '' };
  const fuseLabel = pair.fuse === null
    ? 'unfused'
    : `fused K=${pair.fuse}, ${pair.meta.fuseMode}`;
  return {
    line: `CUDA ${pair.backend} (${fuseLabel}; ${pair.meta.gpu}, ${pair.meta.precision}, `
      + `median of ${pair.meta.rounds} rounds, ${pair.meta.date}): ${formatMs(pair.cudaMs)} `
      + `· ratio ${formatRatio(pair.ratio)}: above 1 means WebGPU took longer`,
    note: 'The ratio mixes hardware, browser and API overhead.',
  };
}

/** @param {string} text @param {string} [className] @returns {HTMLParagraphElement} */
function lineEl(text, className = 'timing-detail mono') {
  const p = document.createElement('p');
  p.className = className;
  p.textContent = text;
  return p;
}

/** @param {string} text @returns {HTMLParagraphElement} */
function previousBanner(text) {
  const p = document.createElement('p');
  p.className = 'timing-note';
  const tag = document.createElement('span');
  tag.className = 'tag-inline';
  tag.textContent = 'Previous';
  p.append(tag, document.createTextNode(text));
  return p;
}

/** @param {number} warmup @returns {string} */
function warmupPhrase(warmup) {
  return `after ${warmup} warm-up run${warmup === 1 ? '' : 's'}`;
}

/** Toggle the dimmed "previous" marker on an already-rendered timing view without rebuilding it.
 *  @param {HTMLElement} containerEl @param {boolean} isPrevious @param {LcdElements} [lcdEls] */
export function setTimingDimmed(containerEl, isPrevious, lcdEls) {
  containerEl.classList.toggle('is-previous', isPrevious);
  if (lcdEls) lcdEls.bezel.classList.toggle('is-previous', isPrevious);
}

/** Format milliseconds into short digits plus unit so `< 1 ms` to minutes fit in <= 6 chars.
 *  @param {number} ms @returns {{ value: string, unit: string }} */
export function formatLcdTime(ms) {
  if (!Number.isFinite(ms) || ms < 0) return { value: '----', unit: '' };
  if (ms < 0.01) return { value: ms.toFixed(4), unit: 'ms' };
  if (ms < 10) return { value: ms.toFixed(2), unit: 'ms' };
  if (ms < 10_000) return { value: ms.toFixed(1), unit: 'ms' };
  if (ms < 100_000) return { value: (ms / 1000).toFixed(2), unit: 's' };
  return { value: (ms / 1000).toFixed(1), unit: 's' };
}

/** @param {string} tag @param {string} className @param {string} [text] */
function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

/** @param {EngineInfo | undefined} info @param {number | null | undefined} gpuMs @returns {string} */
function formatGpuValue(info, gpuMs) {
  if (info?.backend === 'cpu') return 'none (CPU)';
  if (info && !info.gpuTimestamps) return 'not supported';
  if (gpuMs === undefined) return '—';
  return gpuMs !== null && Number.isFinite(gpuMs) ? formatMs(gpuMs) : 'unavailable';
}

/** @param {string} label @param {string} value @returns {HTMLDivElement} */
function secItemEl(label, value) {
  const wrap = /** @type {HTMLDivElement} */ (makeEl('div', 'lcd-sec-item'));
  wrap.append(makeEl('span', 'lcd-sec-lbl', label), makeEl('span', 'lcd-sec-val', value));
  return wrap;
}

/** @param {string} value @param {string} unit @param {string | null} [srOnly] @returns {HTMLDivElement} */
function lcdPrimaryEl(value, unit, srOnly = null) {
  const wrap = /** @type {HTMLDivElement} */ (makeEl('div', 'lcd-primary-num'));
  const digits = makeEl('span', 'seg-digits', value);
  if (srOnly) {
    digits.setAttribute('aria-hidden', 'true');
    wrap.append(digits, makeEl('span', 'sr-only', srOnly));
    return wrap;
  }
  wrap.appendChild(digits);
  if (unit) wrap.append(document.createTextNode(' '), makeEl('span', 'lcd-unit mono', unit));
  return wrap;
}

/** @param {number} a @param {number} b @returns {string} */
function fmtMsRange(a, b) {
  return `${formatMs(a).replace(/\s*ms$/, '')}–${formatMs(b)}`;
}

/** Render the reflective LCD readout window at the top of the Simulator column.
 *  @param {LcdElements} lcdEls @param {TimingState} state */
export function renderLcdReadout(lcdEls, state) {
  const info = 'info' in state ? state.info : undefined;
  const isCpu = info?.backend === 'cpu';
  const noGpuTs = info ? (isCpu || !info.gpuTimestamps) : false;
  const cudaIdle = isCpu ? 'not compared (CPU)' : '—';
  /** @type {HTMLElement[]} */
  const anns = [];
  /** @type {HTMLDivElement} */
  let primary;
  /** @type {HTMLDivElement[]} */
  let secItems;
  /** @type {string[]} */
  const bottom = [];
  let dimBody = false;
  let liveText = '';

  const addAnn = (/** @type {string} */ t, /** @type {string} */ c = '') => anns.push(makeEl('span', c ? `ann ${c}` : 'ann', t));
  const addEngineAnns = () => {
    if (isCpu) addAnn('CPU');
    if (noGpuTs) addAnn('NO GPU TS');
  };

  if (state.kind === 'empty') {
    addAnn(state.cancelled ? 'CANCELLED' : 'IDLE', 'ann-active');
    addEngineAnns();
    addAnn('NO READING', 'ann-right');
    primary = lcdPrimaryEl('----', '', state.cancelled ? 'Cancelled, no timing yet' : 'No timing yet');
    secItems = [secItemEl('GPU TS', formatGpuValue(info, undefined)), secItemEl('CUDA', cudaIdle), secItemEl('WebGPU ÷ CUDA', '—')];
    bottom.push(`${state.note ? `${state.note}. ` : ''}Not run yet. Choose a circuit and press Run (Ctrl+Enter).`);
  } else if (state.kind === 'lost') {
    addAnn('DEVICE LOST', 'ann-active');
    addAnn('ENGINE STOPPED', 'ann-right');
    primary = lcdPrimaryEl('----', '', 'WebGPU device lost');
    secItems = [secItemEl('GPU TS', 'lost'), secItemEl('CUDA', '—'), secItemEl('WebGPU ÷ CUDA', '—')];
    bottom.push('WebGPU device was lost. Click "Restart engine" to create a fresh engine.');
  } else if (state.kind === 'running') {
    const p = state.progress;
    const isWarm = p?.phase === 'warmup';
    addAnn('RUNNING', 'ann-active');
    addAnn(state.mode === 'run' ? 'SINGLE RUN' : (p ? (isWarm ? 'WARM-UP' : 'TIMED') : 'BENCHMARK'));
    addEngineAnns();
    addAnn(state.label, 'ann-right');
    if (state.mode === 'benchmark' && p) {
      const secs = (p.elapsedMs / 1000).toFixed(1);
      primary = lcdPrimaryEl(String(p.rep), `of ${p.reps}`);
      secItems = [secItemEl('PHASE', isWarm ? 'WARM-UP' : 'TIMED'), secItemEl('ELAPSED', `${secs} s`), secItemEl('REPS', `${p.rep} / ${p.reps}`)];
      bottom.push(`Running ${state.label} · ${isWarm ? 'warm-up' : 'rep'} ${p.rep}/${p.reps} · ${secs} s`);
      liveText = `Running ${state.label}, ${isWarm ? 'warm-up' : 'timed rep'} ${p.rep} of ${p.reps}`;
    } else {
      primary = lcdPrimaryEl('----', '', `Running ${state.label}`);
      secItems = [secItemEl('MODE', state.mode === 'run' ? 'SINGLE RUN' : 'BENCHMARK'), secItemEl('ELAPSED', '—'), secItemEl('STATUS', 'in flight')];
      bottom.push(`Running ${state.label} · press Cancel to abort`);
      liveText = `Running ${state.label}`;
    }
  } else if (state.kind === 'error') {
    const prev = state.previousState;
    const prevMs = prev?.kind === 'run'
      ? prev.result.timings.totalMs
      : (prev?.kind === 'benchmark' ? summarizeSamples(prev.result.wallMs)?.median ?? NaN : NaN);
    const hasPrev = prev?.kind === 'run' || prev?.kind === 'benchmark';
    addAnn('ERROR', 'ann-active');
    if (hasPrev) addAnn('PREVIOUS');
    addEngineAnns();
    addAnn('FAILED', 'ann-right');
    if (hasPrev && Number.isFinite(prevMs)) {
      const t = formatLcdTime(prevMs);
      primary = lcdPrimaryEl(t.value, t.unit);
      dimBody = true;
    } else {
      primary = lcdPrimaryEl('----', '', `Error: ${state.message}`);
    }
    secItems = [secItemEl('GPU TS', isCpu ? 'none (CPU)' : '—'), secItemEl('CUDA', cudaIdle), secItemEl('WebGPU ÷ CUDA', '—')];
    bottom.push(hasPrev ? `${state.message} · showing previous reading` : state.message);
  } else if (state.kind === 'run') {
    const { result, circuit } = state;
    dimBody = Boolean(state.previous);
    addAnn(state.cancelled ? 'CANCELLED' : 'SINGLE RUN', 'ann-active');
    if (state.previous) addAnn('PREVIOUS');
    addEngineAnns();
    addAnn(result.fusion ? `FUSION K=${result.fusion.maxQubits}` : 'FUSION OFF');
    addAnn(`${circuit.numQubits}q · ${circuit.ops.length} OPS`, 'ann-right');
    const t = formatLcdTime(result.timings.totalMs);
    primary = lcdPrimaryEl(t.value, t.unit);
    secItems = [
      secItemEl('GPU TS', formatGpuValue(info, result.timings.gpuMs)),
      secItemEl('CUDA', isCpu ? 'not compared (CPU)' : 'not compared'),
      secItemEl('WebGPU ÷ CUDA', 'not compared'),
    ];
    bottom.push('Single cold run (allocation, upload, gate pass, readback)', isCpu ? 'CPU reference engine · host clock' : 'host clock');
    if (state.previous && state.note) bottom.push(state.note);
  } else {
    const { family, result, warmup } = state;
    dimBody = Boolean(state.previous);
    const famLabel = family ? (BENCH_FAMILIES.find((f) => f.id === family)?.label ?? family) : 'Custom QASM';
    const stats = summarizeSamples(result.wallMs);
    const gpu = info?.gpuTimestamps ? summarizeGpuSamples(result.gpuMs ?? []) : null;
    const pair = info && info.backend !== 'cpu' && family !== null ? pairReference(family, result) : null;
    addAnn(state.cancelled ? 'CANCELLED' : 'MEDIAN', 'ann-active');
    if (state.previous) addAnn('PREVIOUS');
    if (stats) addAnn(`n=${stats.n}`);
    addAnn(`WARM ${warmup}`);
    if (isCpu) addAnn('CPU');
    addAnn(info?.gpuTimestamps && gpu?.stats ? 'GPU TS' : 'NO GPU TS');
    addAnn(result.fusion ? `FUSION K=${result.fusion.maxQubits}` : 'FUSION OFF');
    addAnn(`${famLabel} ${result.numQubits}q · ${result.opsRun} OPS`, 'ann-right');
    const t = stats ? formatLcdTime(stats.median) : { value: '----', unit: '' };
    primary = stats ? lcdPrimaryEl(t.value, t.unit) : lcdPrimaryEl('----', '', 'No finite timing samples');
    if (stats) bottom.push(`IQR ${formatMs(stats.iqr)} (${fmtMsRange(stats.q1, stats.q3)})`, `min–max ${fmtMsRange(stats.min, stats.max)}`);
    else bottom.push('No finite wallMs samples returned.');
    secItems = [
      secItemEl('GPU TS (MED)', formatGpuValue(info, gpu?.stats?.median ?? null)),
      secItemEl(pair?.backend ? `CUDA ${pair.backend}` : 'CUDA', pair?.backend ? formatMs(pair.cudaMs) : (isCpu ? 'not compared (CPU)' : 'no ref')),
      secItemEl('WebGPU ÷ CUDA', pair?.backend ? formatRatio(pair.ratio) : '—'),
    ];
    bottom.push(isCpu ? 'CPU reference engine · host clock' : 'host clock (performance.now, may be coarsened)');
    if (pair?.backend) bottom.push('above 1: WebGPU took longer');
    if (state.previous && state.note) bottom.push(state.note);
  }

  const annRow = makeEl('div', 'annunciator-row');
  annRow.append(...anns);
  const mainRow = makeEl('div', 'lcd-main-row');
  const secGrid = makeEl('div', 'lcd-secondary-grid mono');
  secGrid.append(...secItems);
  mainRow.append(primary, secGrid);
  const bottomRow = makeEl('div', 'lcd-bottom-row mono');
  bottomRow.append(...bottom.map((part) => makeEl('span', '', part)));

  lcdEls.bezel.classList.toggle('is-previous', dimBody);
  lcdEls.screen.replaceChildren(annRow, mainRow, bottomRow);
  if (lcdEls.live.textContent !== liveText) lcdEls.live.textContent = liveText;
}

/** Render the timing section for empty, lost, cold `run()`, or warm `benchmark()` state.
 *  @param {HTMLElement} containerEl @param {HTMLElement} metaEl @param {TimingState} state @param {LcdElements} [lcdEls] */
export function renderTimingView(containerEl, metaEl, state, lcdEls) {
  if (lcdEls) renderLcdReadout(lcdEls, state);
  if (state.kind === 'running' || state.kind === 'error') return;

  if (state.kind === 'empty') {
    containerEl.classList.remove('is-previous');
    metaEl.textContent = 'Empty';
    const note = state.note
      ? `Not run yet. ${state.note}. Choose a circuit and press Run (Ctrl+Enter).`
      : 'Not run yet. Choose a circuit and press Run (Ctrl+Enter).';
    containerEl.replaceChildren(lineEl(note, 'empty-note'));
    return;
  }

  if (state.kind === 'lost') {
    containerEl.classList.remove('is-previous');
    metaEl.textContent = 'Device lost';
    containerEl.replaceChildren(
      lineEl('WebGPU device was lost. Click "Restart engine" to create a fresh engine.', 'empty-note'),
    );
    return;
  }

  containerEl.classList.toggle('is-previous', Boolean(state.previous));
  /** @type {Node[]} */
  const children = [];

  if (state.previous) {
    children.push(previousBanner(state.note ?? 'Showing previous result'));
  }

  if (state.kind === 'run') {
    const { info, circuit, result } = state;
    const fusionText = fusionMetaText(result.fusion);
    metaEl.textContent = `${circuit.numQubits}q · ${circuit.ops.length} ops${fusionText}`;

    const totalText = `total ${formatMs(result.timings.totalMs)} · single cold run (allocation, upload, gate pass, readback)`;
    children.push(lineEl(totalText, 'timing-note'));

    const fusionLine = formatFusionSummary(result.fusion);
    if (fusionLine) children.push(lineEl(fusionLine));

    if (info.gpuTimestamps) {
      const gpuText = result.timings.gpuMs !== null ? formatMs(result.timings.gpuMs) : 'unavailable';
      children.push(lineEl(`GPU timestamps: ${gpuText}`));
    }
    containerEl.replaceChildren(...children);
    return;
  }

  // Warm benchmark() result
  const { info, family, result, warmup } = state;
  const famLabel = family ? (BENCH_FAMILIES.find((f) => f.id === family)?.label ?? family) : 'Custom QASM';
  const fusionMeta = fusionMetaText(result.fusion);
  metaEl.textContent = `${famLabel} ${result.numQubits}q · ${result.opsRun} ops${fusionMeta} · ${warmupPhrase(warmup)}`;

  const stats = summarizeSamples(result.wallMs);
  if (!stats) {
    containerEl.replaceChildren(...children, lineEl('No finite wallMs samples returned.', 'empty-note'));
    return;
  }

  const domain = dotStripDomain(stats.sorted);
  const stripWrap = document.createElement('div');
  stripWrap.className = 'dot-strip-wrap';
  const stripScroll = document.createElement('div');
  stripScroll.className = 'dot-strip-scroll';
  stripScroll.appendChild(renderDotStrip(stats.sorted, stats, domain, formatMs));
  stripWrap.appendChild(stripScroll);
  const axisLabel = domain.startsAtZero ? 'from 0' : 'zoomed; does not start at 0';
  const loText = formatMs(domain.lo).replace(/\s*ms$/, '');
  const hiText = formatMs(domain.hi);
  stripWrap.appendChild(lineEl(
    `wallMs, host clock (performance.now, may be coarsened) · axis ${loText}–${hiText} (${axisLabel})`,
    'timing-note mono',
  ));
  children.push(stripWrap);

  const fusionLine = formatFusionSummary(result.fusion);
  if (fusionLine) children.push(lineEl(fusionLine));

  if (info.gpuTimestamps) {
    const gpu = summarizeGpuSamples(result.gpuMs ?? []);
    if (gpu.stats) {
      const nPart = gpu.excluded > 0
        ? ` (n = ${gpu.stats.n}/${gpu.total}; ${gpu.excluded} NaN excluded)`
        : ` (n = ${gpu.stats.n})`;
      children.push(lineEl(`GPU timestamps: median ${formatMs(gpu.stats.median)}${nPart}`));
    } else {
      const nPart = gpu.total > 0
        ? ` (n = 0/${gpu.total}; ${gpu.excluded} NaN excluded)`
        : '';
      children.push(lineEl(`GPU timestamps: unavailable${nPart}`));
    }
  }

  const ref = buildReferenceText(info, family, result);
  if (ref) {
    children.push(lineEl(ref.line));
    if (ref.note) children.push(lineEl(ref.note, 'timing-note'));
  }

  containerEl.replaceChildren(...children);
}
