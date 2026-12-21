// @ts-check

import { BENCH_FAMILIES, CUDA_REFERENCE, pairReference } from '../engine/api.js';
import { dotStripDomain, renderDotStrip } from './charts.js';
import { formatMs } from './format.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../engine/api.js').BenchmarkResult} BenchmarkResult */
/** @typedef {import('../engine/api.js').Circuit} Circuit */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('../engine/api.js').FusionInfo} FusionInfo */
/** @typedef {import('../engine/api.js').RunResult} RunResult */
/** @typedef {{ n: number, min: number, q1: number, median: number, q3: number, max: number, iqr: number, sorted: number[] }} SampleSummary */
/** @typedef {
 *    | { kind: 'empty', note?: string }
 *    | { kind: 'lost' }
 *    | { kind: 'run', info: EngineInfo, circuit: Circuit, result: RunResult, previous?: boolean, note?: string }
 *    | { kind: 'benchmark', info: EngineInfo, family: BenchFamily | null, result: BenchmarkResult, warmup: number, previous?: boolean, note?: string }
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
  return `Fusion K=${fusion.maxQubits} (${CUDA_REFERENCE.meta.fuseMode}): `
    + `${fusion.opsIn} → ${fusion.opsOut} ops, fused in ${formatMs(fusion.ms)}`;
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
 *  @param {HTMLElement} containerEl @param {boolean} isPrevious */
export function setTimingDimmed(containerEl, isPrevious) {
  containerEl.classList.toggle('is-previous', isPrevious);
}

/** Render the timing section for empty, lost, cold `run()`, or warm `benchmark()` state.
 *  @param {HTMLElement} containerEl @param {HTMLElement} metaEl @param {TimingState} state */
export function renderTimingView(containerEl, metaEl, state) {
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
    const fusionText = result.fusion
      ? ` · fusion K=${result.fusion.maxQubits}: ${result.fusion.opsIn} → ${result.fusion.opsOut} ops`
      : '';
    metaEl.textContent = `${circuit.numQubits}q · ${circuit.ops.length} ops${fusionText}`;

    const statsRow = document.createElement('div');
    statsRow.className = 'timing-stats';
    const item = document.createElement('span');
    item.className = 'stat-item';
    const strong = document.createElement('strong');
    strong.textContent = formatMs(result.timings.totalMs);
    item.append(document.createTextNode('total '), strong);
    statsRow.appendChild(item);
    children.push(statsRow);

    children.push(lineEl('single cold run (allocation, upload, gate pass, readback)', 'timing-note'));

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
  const fusionMeta = result.fusion
    ? ` · fusion K=${result.fusion.maxQubits}: ${result.fusion.opsIn} → ${result.fusion.opsOut} ops`
    : '';
  metaEl.textContent = `${famLabel} ${result.numQubits}q · ${result.opsRun} ops${fusionMeta} · ${warmupPhrase(warmup)}`;

  const stats = summarizeSamples(result.wallMs);
  if (!stats) {
    containerEl.replaceChildren(...children, lineEl('No finite wallMs samples returned.', 'empty-note'));
    return;
  }

  const fmtRange = (/** @type {number} */ a, /** @type {number} */ b) =>
    `${formatMs(a).replace(/\s*ms$/, '')}–${formatMs(b)}`;

  const statsRow = document.createElement('div');
  statsRow.className = 'timing-stats';

  const medSpan = document.createElement('span');
  medSpan.className = 'stat-item';
  const medStrong = document.createElement('strong');
  medStrong.textContent = formatMs(stats.median);
  medSpan.append(document.createTextNode('median '), medStrong);

  const iqrSpan = document.createElement('span');
  iqrSpan.className = 'stat-item';
  iqrSpan.textContent = `IQR ${formatMs(stats.iqr)} (${fmtRange(stats.q1, stats.q3)})`;

  const rangeSpan = document.createElement('span');
  rangeSpan.className = 'stat-item';
  rangeSpan.textContent = `min–max ${fmtRange(stats.min, stats.max)}`;

  const nSpan = document.createElement('span');
  nSpan.className = 'stat-item';
  nSpan.textContent = `n = ${stats.n}`;

  statsRow.append(medSpan, iqrSpan, rangeSpan, nSpan);
  children.push(statsRow);

  const domain = dotStripDomain(stats.sorted);
  const stripWrap = document.createElement('div');
  stripWrap.className = 'dot-strip-wrap';
  stripWrap.appendChild(renderDotStrip(stats.sorted, stats, domain, formatMs));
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
