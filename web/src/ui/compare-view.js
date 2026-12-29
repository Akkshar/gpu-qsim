// @ts-check

import {
  BENCH_FAMILIES,
  CUDA_REFERENCE,
  benchmarkQasm,
  pairReference,
  parseQasm,
  referenceTimes,
} from '../engine/api.js';
import { formatCaptureHeader, idleSnapshot } from './capture-header.js';
import {
  dotStripDomain,
  logRatioDomain,
  renderDotStrip,
  renderLogRatioCellSvg,
  renderLogRatioHeaderSvg,
} from './charts.js';
import { formatByteSize, formatMs } from './format.js';
import { saveMeasurement } from './measurements.js';
import { canOptIn, isAbortError, isDeviceLostError, optInCapFor } from './session.js';
import { formatRatio, formatFusionSummary, summarizeGpuSamples, summarizeSamples } from './timing-view.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../engine/api.js').BenchmarkProgress} BenchmarkProgress */
/** @typedef {import('../engine/api.js').BenchmarkResult} BenchmarkResult */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('./session.js').Session} Session */
/** @typedef {
 *    | { kind: 'ok', result: BenchmarkResult, pair: ReturnType<typeof pairReference>, ops: number }
 *    | { kind: 'error', message: string }
 *  } CellOutcome */
/** @typedef {{ status: 'ready' | 'opt-in' | 'unavailable', selectedByDefault: boolean, memoryBytes: number }} SizeClass */

export const COMPARE_REPS = 3;
export const COMPARE_WARMUP = 1;

const PROBE_MIN_QUBITS = 2;
const PROBE_MAX_QUBITS = 30;

/** Discover M4 benchmark sizes for a family from `referenceTimes()` without hard-coding sizes.
 *  @param {BenchFamily} family @returns {number[]} */
export function m4SizesForFamily(family) {
  /** @type {number[]} */
  const sizes = [];
  for (let n = PROBE_MIN_QUBITS; n <= PROBE_MAX_QUBITS; n++) {
    if (referenceTimes(family, n) !== null) sizes.push(n);
  }
  return sizes;
}

/** Classify a circuit size strictly against `info`'s limits.
 *  @param {number} n @param {EngineInfo} info @returns {SizeClass} */
export function classifySize(n, info) {
  const memoryBytes = info.stateBytes(n);
  if (n <= info.maxQubits) {
    return { status: 'ready', selectedByDefault: n <= info.defaultMaxQubits, memoryBytes };
  }
  if (canOptIn(info) && n <= info.optInMaxQubits) {
    return { status: 'opt-in', selectedByDefault: false, memoryBytes };
  }
  return { status: 'unavailable', selectedByDefault: false, memoryBytes };
}

/** Fusion modes compared side by side for each M4 circuit size.
 *  @param {typeof CUDA_REFERENCE.meta} [meta]
 *  @returns {number[]} */
export function compareFuseModes(meta = CUDA_REFERENCE.meta) {
  return [0, meta.fuse];
}

/** Format a fusion mode label for the Compare table.
 *  @param {number} fuse @param {typeof CUDA_REFERENCE.meta} [meta] @returns {string} */
export function formatFuseModeLabel(fuse, meta = CUDA_REFERENCE.meta) {
  return fuse === 0 ? 'off' : `K=${fuse} (${meta.fuseMode})`;
}

/** Reference backend id, label and time for a fusion mode before `pairReference` runs.
 *  @param {Record<string, number> | null} times @param {number} fuse
 *  @param {typeof CUDA_REFERENCE.meta} [meta]
 *  @returns {{ backend: string, ms: number | null, subLabel: string }} */
function referenceForMode(times, fuse, meta = CUDA_REFERENCE.meta) {
  if (fuse === 0) {
    const ms = times && Object.prototype.hasOwnProperty.call(times, 'qsim') ? times.qsim : null;
    return { backend: 'qsim', ms, subLabel: 'qsim (off)' };
  }
  const ms = times && Object.prototype.hasOwnProperty.call(times, 'qsim-fused') ? times['qsim-fused'] : null;
  return { backend: 'qsim-fused', ms, subLabel: `qsim-fused (K=${meta.fuse})` };
}

/** Build the reference metadata header strings solely from `CUDA_REFERENCE.meta`.
 *  @param {typeof CUDA_REFERENCE.meta} [meta]
 *  @returns {{ line: string, method: string, note: string }} */
export function formatReferenceLine(meta = CUDA_REFERENCE.meta) {
  return {
    line: `Reference: ${meta.gpu}, ${meta.precision}, median of ${meta.rounds} rounds, measured ${meta.date}.`,
    method: meta.method,
    note: `Ratio = WebGPU median / CUDA median (unfused vs qsim; fusion K=${meta.fuse} (${meta.fuseMode}) vs qsim-fused). The ratio mixes hardware, browser and API overhead.`,
  };
}

/** Return secondary CUDA backends (all except `qsim` and `qsim-fused`, which are in the primary table).
 *  @param {Record<string, number> | null} times
 *  @returns {{ id: string, label: string, ms: number | null }[]} */
export function secondaryBackendsFor(times) {
  return Object.entries(CUDA_REFERENCE.backends)
    .filter(([id]) => id !== 'qsim' && id !== 'qsim-fused')
    .map(([id, label]) => ({
      id,
      label,
      ms: times && Object.prototype.hasOwnProperty.call(times, id) ? times[id] : null,
    }));
}

/** Format a compact UTC run timestamp for the Compare capture header.
 *  @param {Date} [date] @returns {string} */
export function formatRunTimestamp(date = new Date()) {
  return `${date.toISOString().slice(0, 16).replace('T', ' ')} UTC`;
}

/** Format the Compare capture header line from engine info and optional suite run date.
 *  @param {EngineInfo} info @param {string | null} runDate
 *  @param {typeof CUDA_REFERENCE.meta} [meta] @returns {string} */
export function formatCompareCaptureHeader(info, runDate, meta = CUDA_REFERENCE.meta) {
  if (info.lost) return formatCaptureHeader(idleSnapshot(info));
  if (!runDate) return formatCaptureHeader(idleSnapshot(info));
  const base = formatCaptureHeader({
    backend: info.backend,
    adapter: info.adapter,
    lost: info.lost,
    gpuTimestamps: info.gpuTimestamps,
    mode: 'benchmark',
    reps: COMPARE_REPS,
    warmup: COMPARE_WARMUP,
    fusion: null,
  });
  const fusionLabel = `fusion off + K=${meta.fuse} (${meta.fuseMode})`;
  return `${base.replace(/fusion off$/, fusionLabel)} · ${runDate}`;
}

/** Format live suite progress between repetitions.
 *  @param {number} index 1-based task index
 *  @param {number} total total tasks
 *  @param {string} familyLabel
 *  @param {number} qubits
 *  @param {BenchmarkProgress | null} p
 *  @param {number} [fuse]
 *  @returns {string} */
export function formatSuiteProgress(index, total, familyLabel, qubits, p, fuse) {
  const mode = fuse === undefined ? '' : (fuse === 0 ? ' (fusion off)' : ` (fusion K=${fuse})`);
  if (!p) return `${index} of ${total} · ${familyLabel} ${qubits}${mode} · starting…`;
  const phase = p.phase === 'warmup' ? 'warm-up' : 'rep';
  return `${index} of ${total} · ${familyLabel} ${qubits}${mode} · ${phase} ${p.rep}/${p.reps}`;
}

/** Format cancellation status for the suite.
 *  @param {number} index 1-based task index
 *  @param {number} total total tasks
 *  @param {string} familyLabel
 *  @param {number} qubits
 *  @param {BenchmarkProgress | null} p
 *  @param {number} [fuse]
 *  @returns {string} */
export function formatSuiteCancelled(index, total, familyLabel, qubits, p, fuse) {
  const mode = fuse === undefined ? '' : (fuse === 0 ? ' (fusion off)' : ` (fusion K=${fuse})`);
  if (!p) return `Cancelled at ${index} of ${total} · ${familyLabel} ${qubits}${mode}`;
  const phase = p.phase === 'warmup' ? 'warm-up' : 'rep';
  return `Cancelled at ${index} of ${total} · ${familyLabel} ${qubits}${mode} · ${phase} ${p.rep}/${p.reps}`;
}

/** @param {BenchFamily} family @param {number} n */
function cellKey(family, n) {
  return `${family}:${n}`;
}

/** @param {BenchFamily} family @param {number} n @param {number} fuse */
function resultKey(family, n, fuse) {
  return `${family}:${n}:${fuse}`;
}

/** @param {number} a @param {number} b */
function fmtRange(a, b) {
  return `${formatMs(a).replace(/\s*ms$/, '')}–${formatMs(b)}`;
}

/** Resolve after the browser paints so progress updates stay outside timed repetitions.
 *  @returns {Promise<void>} */
function waitNextFrame() {
  return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
}

/** @param {string} text @param {string} [className] */
function makeSpan(text, className) {
  const span = document.createElement('span');
  if (className) span.className = className;
  span.textContent = text;
  return span;
}

/** @param {Iterable<CellOutcome>} outcomes @returns {{ min: number, max: number, count: number } | null} */
function ratioRange(outcomes) {
  let min = Infinity;
  let max = -Infinity;
  let count = 0;
  for (const outcome of outcomes) {
    if (outcome.kind === 'ok' && outcome.pair.backend !== null && Number.isFinite(outcome.pair.ratio)) {
      const r = outcome.pair.ratio;
      if (r < min) min = r;
      if (r > max) max = r;
      count++;
    }
  }
  return count > 0 ? { min, max, count } : null;
}

/** @param {EngineInfo} info @returns {string} */
function skippedSizesSummary(info) {
  /** @type {Set<number>} */
  const optIn = new Set();
  /** @type {Set<number>} */
  const unavailable = new Set();
  for (const fam of BENCH_FAMILIES) {
    for (const n of m4SizesForFamily(fam.id)) {
      const status = classifySize(n, info).status;
      if (status === 'opt-in') optIn.add(n);
      else if (status === 'unavailable') unavailable.add(n);
    }
  }
  const cap = canOptIn(info) ? info.optInMaxQubits : info.maxQubits;
  const parts = [];
  if (optIn.size > 0) parts.push(`${[...optIn].sort((a, b) => a - b).map((n) => `${n}q`).join(', ')} opt-in`);
  if (unavailable.size > 0) parts.push(`${[...unavailable].sort((a, b) => a - b).map((n) => `${n}q`).join(', ')} >${cap}q`);
  return parts.length > 0 ? parts.join(' · ') : 'none';
}

/** @param {string} label @param {string} value */
function lcdSecItem(label, value) {
  const wrap = document.createElement('div');
  wrap.className = 'lcd-sec-item';
  wrap.append(makeSpan(label, 'lcd-sec-lbl'), makeSpan(value, 'lcd-sec-val'));
  return wrap;
}

/** Build the expandable dot-strip detail body for one completed cell.
 *  @param {EngineInfo} info
 *  @param {string} familyLabel
 *  @param {BenchmarkResult} result
 *  @returns {HTMLElement} */
function buildDetailContent(info, familyLabel, result) {
  const wrap = document.createElement('div');
  wrap.className = 'compare-detail-body';

  const stats = summarizeSamples(result.wallMs);
  if (!stats) {
    const empty = document.createElement('p');
    empty.className = 'timing-note';
    empty.textContent = 'No finite wallMs samples returned.';
    wrap.appendChild(empty);
    return wrap;
  }

  const statsRow = document.createElement('div');
  statsRow.className = 'timing-stats';
  const med = makeSpan('', 'stat-item');
  const medStrong = document.createElement('strong');
  medStrong.textContent = formatMs(stats.median);
  med.append(document.createTextNode('median '), medStrong);
  statsRow.append(
    med,
    makeSpan(`IQR ${formatMs(stats.iqr)} (${fmtRange(stats.q1, stats.q3)})`, 'stat-item'),
    makeSpan(`min–max ${fmtRange(stats.min, stats.max)}`, 'stat-item'),
    makeSpan(`n = ${stats.n}`, 'stat-item'),
    makeSpan(`after ${COMPARE_WARMUP} warm-up run${COMPARE_WARMUP === 1 ? '' : 's'}`, 'stat-item timing-note'),
  );
  wrap.appendChild(statsRow);

  const domain = dotStripDomain(stats.sorted);
  const stripWrap = document.createElement('div');
  stripWrap.className = 'dot-strip-wrap';
  const stripScroll = document.createElement('div');
  stripScroll.className = 'dot-strip-scroll';
  stripScroll.appendChild(renderDotStrip(stats.sorted, stats, domain, formatMs));
  stripWrap.appendChild(stripScroll);
  const axisMode = domain.startsAtZero ? 'from 0' : 'zoomed; does not start at 0';
  const loText = formatMs(domain.lo).replace(/\s*ms$/, '');
  const hiText = formatMs(domain.hi);
  const note = document.createElement('p');
  note.className = 'timing-note mono';
  note.textContent = `${familyLabel} ${result.numQubits}q · wallMs, host clock (performance.now, may be coarsened) · axis ${loText}–${hiText} (${axisMode})`;
  stripWrap.appendChild(note);
  wrap.appendChild(stripWrap);

  const fusionLine = formatFusionSummary(result.fusion);
  if (fusionLine) {
    const p = document.createElement('p');
    p.className = 'timing-detail mono';
    p.textContent = fusionLine;
    wrap.appendChild(p);
  }

  if (info.gpuTimestamps) {
    const gpu = summarizeGpuSamples(result.gpuMs ?? []);
    const gpuLine = document.createElement('p');
    gpuLine.className = 'timing-detail mono';
    if (gpu.stats) {
      const nPart = gpu.excluded > 0
        ? ` (n = ${gpu.stats.n}/${gpu.total}; ${gpu.excluded} NaN excluded)`
        : ` (n = ${gpu.stats.n})`;
      gpuLine.textContent = `GPU timestamps: median ${formatMs(gpu.stats.median)}${nPart}`;
    } else {
      const nPart = gpu.total > 0 ? ` (n = 0/${gpu.total}; ${gpu.excluded} NaN excluded)` : '';
      gpuLine.textContent = `GPU timestamps: unavailable${nPart}`;
    }
    wrap.appendChild(gpuLine);
  }

  return wrap;
}

/** Creates and manages the `#compare` view inside `web/index.html`.
 *  @param {{
 *    lcdScreen: HTMLElement,
 *    captureHeader: HTMLElement,
 *    cpuNotice: HTMLElement,
 *    cpuNoticeText: HTMLElement,
 *    lostNotice: HTMLElement,
 *    lostText: HTMLElement,
 *    restartBtn: HTMLButtonElement,
 *    runBtn: HTMLButtonElement,
 *    cancelBtn: HTMLButtonElement,
 *    status: HTMLElement,
 *    progressStrip: HTMLElement,
 *    progressText: HTMLElement,
 *    progressMeta: HTMLElement,
 *    progressFill: HTMLElement,
 *    refLine: HTMLElement,
 *    refMethod: HTMLElement,
 *    refNote: HTMLElement,
 *    familiesRoot: HTMLElement,
 *    optInDialog: HTMLDialogElement,
 *    optInTitle: HTMLElement,
 *    optInBody: HTMLElement,
 *    optInConfirmBtn: HTMLButtonElement,
 *    optInCancelBtn: HTMLButtonElement,
 *  }} els
 *  @param {{
 *    forceCpu: boolean,
 *    session: Session,
 *    onRestartEngine: (maxQubits?: number) => Promise<EngineInfo>,
 *    onSuiteRunningChange?: (running: boolean) => void,
 *    onResultsChange?: (rows: { family: BenchFamily, n: number, fuse: number, medianMs: number, reps: number }[]) => void,
 *  }} deps */
export function createCompareView(els, deps) {
  /** @type {EngineInfo | null} */
  let info = null;
  /** @type {Set<string>} */
  const selected = new Set();
  /** @type {Map<string, CellOutcome>} */
  const results = new Map();
  /** @type {Map<string, number>} */
  const opsCache = new Map();
  /** @type {Set<string>} */
  const expanded = new Set();

  let selectionInitialized = false;
  let opsLoaded = false;
  let suiteRunning = false;
  let externalBusy = false;
  let cancelRequested = false;
  let secondaryOpen = false;
  let lastRunTotal = 0;
  let lastRunCompleted = 0;
  let lastRunCancelled = false;
  let liveTaskIndex = 0;
  let liveTaskLabel = '';
  /** @type {string | null} */
  let lastRunDate = null;
  /** @type {{ cells: { family: BenchFamily, n: number }[], targetCap: number } | null} */
  let pendingOptIn = null;

  // Populate static CUDA reference metadata lines from CUDA_REFERENCE.meta.
  const ref = formatReferenceLine();
  els.refLine.textContent = ref.line;
  els.refMethod.textContent = ref.method;
  els.refNote.textContent = ref.note;

  const notifyResults = () => {
    if (!deps.onResultsChange) return;
    /** @type {{ family: BenchFamily, n: number, fuse: number, medianMs: number, reps: number }[]} */
    const rows = [];
    for (const [key, outcome] of results) {
      if (outcome.kind !== 'ok') continue;
      const [family, nStr, fuseStr] = key.split(':');
      rows.push({
        family: /** @type {BenchFamily} */ (family),
        n: Number(nStr),
        fuse: Number(fuseStr),
        medianMs: outcome.result.medianMs,
        reps: outcome.result.reps,
      });
    }
    deps.onResultsChange(rows);
  };

  const ensureOpsLoaded = () => {
    if (opsLoaded) return;
    opsLoaded = true;
    for (const fam of BENCH_FAMILIES) {
      for (const n of m4SizesForFamily(fam.id)) {
        const key = cellKey(fam.id, n);
        try {
          const parsed = parseQasm(benchmarkQasm(fam.id, n));
          if (parsed.circuit) opsCache.set(key, parsed.circuit.ops.length);
        } catch {
          // Leave ops blank if parsing fails.
        }
      }
    }
  };

  /** @returns {{ family: BenchFamily, n: number }[]} */
  const getSelectedRunnableCells = () => {
    if (!info || info.backend !== 'webgpu' || info.lost) return [];
    /** @type {{ family: BenchFamily, n: number }[]} */
    const cells = [];
    for (const fam of BENCH_FAMILIES) {
      for (const n of m4SizesForFamily(fam.id)) {
        const cls = classifySize(n, info);
        if (cls.status !== 'unavailable' && selected.has(cellKey(fam.id, n))) {
          cells.push({ family: fam.id, n });
        }
      }
    }
    return cells;
  };

  const renderLcd = () => {
    if (!info) return;
    const meta = CUDA_REFERENCE.meta;
    const modes = compareFuseModes(meta);
    const isCpu = info.backend !== 'webgpu';
    const range = isCpu ? null : ratioRange(results.values());
    const completedTotal = isCpu ? 0 : [...results.values()].filter((o) => o.kind === 'ok').length;
    const plannedRuns = suiteRunning ? lastRunTotal : (getSelectedRunnableCells().length * modes.length);

    let stateText = 'IDLE';
    if (info.lost) stateText = 'DEVICE LOST';
    else if (isCpu) stateText = 'CPU';
    else if (suiteRunning) stateText = 'RUNNING';
    else if (lastRunCancelled) stateText = 'CANCELLED';
    else if (completedTotal > 0 && completedTotal >= plannedRuns) stateText = 'DONE';
    else if (completedTotal > 0) stateText = 'PARTIAL';

    const annRow = document.createElement('div');
    annRow.className = 'annunciator-row';
    const addAnn = (/** @type {string} */ t, /** @type {string} */ cls = '') => annRow.appendChild(makeSpan(t, cls ? `ann ${cls}` : 'ann'));
    addAnn(stateText, 'ann-active');
    if (suiteRunning) {
      addAnn(`${lastRunCompleted} OF ${lastRunTotal} RUNS`);
    } else if (completedTotal > 0) {
      addAnn(`${completedTotal} OF ${Math.max(plannedRuns, completedTotal)} RUNS`);
    } else {
      addAnn(`${plannedRuns} RUNS PLANNED`);
    }
    addAnn(`${COMPARE_REPS} REPS`);
    addAnn(`WARM ${COMPARE_WARMUP}`);
    addAnn(`FUSION OFF + K=${meta.fuse}`);
    addAnn(`REF: ${meta.gpu}`, 'ann-right');

    const mainRow = document.createElement('div');
    mainRow.className = 'lcd-main-row';
    const primary = document.createElement('div');
    primary.className = 'lcd-primary-num';
    if (range) {
      const minText = formatRatio(range.min);
      const maxText = formatRatio(range.max);
      if (minText === maxText) {
        primary.append(makeSpan(minText, 'seg-digits seg-digits-sm'), makeSpan('×', 'lcd-unit mono'));
      } else {
        primary.append(
          makeSpan(minText, 'seg-digits seg-digits-sm'),
          makeSpan('–', 'lcd-unit mono'),
          makeSpan(maxText, 'seg-digits seg-digits-sm'),
          makeSpan('×', 'lcd-unit mono'),
        );
      }
    } else if (suiteRunning && lastRunTotal > 0) {
      primary.append(
        makeSpan(String(liveTaskIndex), 'seg-digits seg-digits-sm'),
        makeSpan(`OF ${lastRunTotal}`, 'lcd-unit lcd-unit-lg'),
      );
    } else {
      const dashes = makeSpan('----', 'seg-digits seg-digits-sm');
      dashes.setAttribute('aria-hidden', 'true');
      primary.append(dashes, makeSpan('No ratio range measured yet', 'sr-only'));
    }

    const secGrid = document.createElement('div');
    secGrid.className = 'lcd-secondary-grid mono';
    if (suiteRunning) {
      secGrid.append(
        lcdSecItem('PROGRESS', `${liveTaskIndex} of ${lastRunTotal}`),
        lcdSecItem('CURRENT', liveTaskLabel || 'starting…'),
      );
    } else {
      secGrid.append(
        lcdSecItem('RATIO RANGE', range ? `${range.count} paired · WebGPU ÷ CUDA` : 'not measured'),
        lcdSecItem('NOT RUN', skippedSizesSummary(info)),
      );
    }
    mainRow.append(primary, secGrid);

    const bottom = document.createElement('div');
    bottom.className = 'lcd-bottom-row mono';
    bottom.append(
      makeSpan(els.status.textContent || ''),
      makeSpan(`CUDA ${meta.gpu} · ${meta.precision} · ${meta.date}`),
    );

    els.lcdScreen.replaceChildren(annRow, mainRow, bottom);
  };

  /** @param {string} text */
  const setStatus = (text) => {
    els.status.textContent = text;
    renderLcd();
  };

  const syncHeader = () => {
    if (!info) return;
    els.captureHeader.textContent = formatCompareCaptureHeader(info, lastRunDate);
  };

  const syncControls = () => {
    const isWebGpu = Boolean(info && info.backend === 'webgpu');
    const isLost = Boolean(info?.lost);
    const blocked = !isWebGpu || isLost || suiteRunning || externalBusy;
    els.runBtn.disabled = blocked;
    els.runBtn.textContent = suiteRunning ? 'Running…' : 'Run suite';
    els.cancelBtn.disabled = !suiteRunning;
    els.restartBtn.disabled = suiteRunning || externalBusy;
  };

  const computeSharedDomain = () => {
    /** @type {number[]} */
    const ratios = [];
    for (const outcome of results.values()) {
      if (outcome.kind === 'ok' && outcome.pair.backend !== null) {
        ratios.push(outcome.pair.ratio);
      }
    }
    return logRatioDomain(ratios);
  };

  const renderSummaryStatus = () => {
    if (!info) return;
    if (info.lost) {
      setStatus('WebGPU device lost. Click "Restart engine" to continue.');
      return;
    }
    if (info.backend !== 'webgpu') {
      setStatus('Comparison requires WebGPU; no CPU numbers are compared with CUDA.');
      return;
    }
    const modes = compareFuseModes();
    const chosen = getSelectedRunnableCells().length;
    const readyCount = BENCH_FAMILIES.reduce((acc, fam) => {
      return acc + m4SizesForFamily(fam.id).filter((n) => classifySize(n, info).status === 'ready').length;
    }, 0);
    setStatus(
      `Ready · ${chosen} size${chosen === 1 ? '' : 's'} (${chosen * modes.length} runs; `
      + `${readyCount} within ${info.maxQubits}q cap) · `
      + `${COMPARE_REPS} reps, ${COMPARE_WARMUP} warm-up, fusion off + K=${CUDA_REFERENCE.meta.fuse} (${CUDA_REFERENCE.meta.fuseMode})`,
    );
  };

  const renderFamilies = () => {
    if (!info) return;
    const currentInfo = info;
    const isCpu = currentInfo.backend !== 'webgpu';
    const domain = computeSharedDomain();
    const modes = compareFuseModes();
    const frag = document.createDocumentFragment();

    const scroll = document.createElement('div');
    scroll.className = 'table-scroll compare-table-scroll';
    const table = document.createElement('table');
    table.className = 'data-table compare-table';

    const colgroup = document.createElement('colgroup');
    for (const cls of ['col-family', 'col-size', 'col-mode', 'col-ops', 'col-webgpu', 'col-cuda', 'col-ratio', 'col-plot']) {
      const col = document.createElement('col');
      col.className = cls;
      colgroup.appendChild(col);
    }
    table.appendChild(colgroup);

    const thead = document.createElement('thead');
    const headerRow = document.createElement('tr');
    const addTh = (/** @type {string} */ label, /** @type {string} */ className = '') => {
      const th = document.createElement('th');
      th.scope = 'col';
      if (className) th.className = className;
      th.textContent = label;
      headerRow.appendChild(th);
      return th;
    };
    addTh('Family', 'col-family sticky-col');
    addTh('Size', 'col-size sticky-col-2');
    addTh('Fusion');
    addTh('Ops', 'num');
    addTh('WebGPU', 'num');
    addTh('CUDA', 'num');
    addTh('Ratio', 'num');
    const plotTh = addTh('');
    plotTh.appendChild(makeSpan('Log ratio '));
    plotTh.appendChild(makeSpan('(above 1: WebGPU took longer)', 'th-sub'));
    plotTh.appendChild(renderLogRatioHeaderSvg(domain));
    thead.appendChild(headerRow);
    table.appendChild(thead);

    /** @type {{ familyLabel: string, sizes: { n: number, times: Record<string, number> | null }[] }[]} */
    const secondaryGroups = [];

    for (const fam of BENCH_FAMILIES) {
      const sizes = m4SizesForFamily(fam.id);
      /** @type {{ n: number, times: Record<string, number> | null }[]} */
      const secondaryRows = [];
      const tbody = document.createElement('tbody');
      tbody.className = 'compare-family-group';
      const familySpan = sizes.reduce((total, n) => {
        const openCount = modes.reduce((acc, fuse) => acc + (expanded.has(resultKey(fam.id, n, fuse)) ? 1 : 0), 0);
        return total + modes.length + openCount;
      }, 0);

      sizes.forEach((n, sizeIdx) => {
        const key = cellKey(fam.id, n);
        const times = referenceTimes(fam.id, n);
        secondaryRows.push({ n, times });
        const cls = classifySize(n, currentInfo);
        const memText = formatByteSize(cls.memoryBytes);
        const openCount = modes.reduce((acc, fuse) => acc + (expanded.has(resultKey(fam.id, n, fuse)) ? 1 : 0), 0);
        const pairSpan = modes.length + openCount;

        modes.forEach((fuse, modeIdx) => {
          const rKey = resultKey(fam.id, n, fuse);
          const outcome = isCpu ? undefined : results.get(rKey);
          const modeLabel = formatFuseModeLabel(fuse);
          const refInfo = referenceForMode(times, fuse);

          const tr = document.createElement('tr');
          if (sizeIdx === 0 && modeIdx === 0) tr.classList.add('group-start');
          else if (modeIdx === 0) tr.classList.add('size-start');
          if (sizeIdx === sizes.length - 1 && modeIdx === 0) tr.classList.add('is-last-size');
          if (!isCpu && !outcome && (cls.status === 'opt-in' || cls.status === 'unavailable')) {
            tr.classList.add('is-note-row');
          }

          if (sizeIdx === 0 && modeIdx === 0) {
            const thFam = document.createElement('th');
            thFam.scope = 'rowgroup';
            thFam.rowSpan = familySpan;
            thFam.className = 'family-cell sticky-col';
            thFam.textContent = fam.label;
            thFam.title = fam.description;
            tr.appendChild(thFam);
          }

          if (modeIdx === 0) {
            const thSize = document.createElement('th');
            thSize.scope = 'row';
            thSize.rowSpan = pairSpan;
            thSize.className = 'size-cell sticky-col-2';
            const inner = document.createElement('div');
            inner.className = 'size-cell-inner';
            const cb = document.createElement('input');
            cb.type = 'checkbox';
            cb.checked = !isCpu && cls.status !== 'unavailable' && selected.has(key);
            cb.disabled = isCpu || currentInfo.lost || suiteRunning || cls.status === 'unavailable';
            cb.setAttribute('aria-label', `Include ${fam.label} ${n} qubits (fusion off and K=${CUDA_REFERENCE.meta.fuse}) in suite`);
            cb.addEventListener('change', () => {
              if (cb.checked) selected.add(key);
              else selected.delete(key);
              if (!suiteRunning) renderSummaryStatus();
            });
            inner.append(cb, makeSpan(`${n}q`, 'mono'));
            thSize.appendChild(inner);
            if (cls.status === 'opt-in' || cls.status === 'unavailable') {
              thSize.appendChild(makeSpan(memText, 'compare-size-sub'));
            }
            tr.appendChild(thSize);
          }

          // Fusion mode (WebGPU side)
          const tdMode = document.createElement('td');
          tdMode.className = 'mono';
          tdMode.textContent = modeLabel;

          // Ops (with fusion time on fused rows when completed)
          const tdOps = document.createElement('td');
          tdOps.className = 'num';
          if (outcome?.kind === 'ok' && outcome.result.fusion) {
            tdOps.textContent = `${outcome.result.fusion.opsIn} → ${outcome.result.fusion.opsOut}`;
            tdOps.appendChild(makeSpan(`fused ${formatMs(outcome.result.fusion.ms)}`, 'compare-cell-sub'));
          } else if (fuse === 0) {
            const opsVal = outcome?.kind === 'ok' ? outcome.ops : opsCache.get(key);
            tdOps.textContent = opsVal !== undefined ? String(opsVal) : '—';
          } else {
            tdOps.textContent = '—';
          }

          // WebGPU
          const tdWeb = document.createElement('td');
          tdWeb.className = 'num';

          // CUDA reference (always displays backend + fusion setting)
          const tdCuda = document.createElement('td');
          tdCuda.className = 'num';
          if (outcome?.kind === 'ok' && outcome.pair.backend !== null) {
            tdCuda.textContent = formatMs(outcome.pair.cudaMs);
            tdCuda.appendChild(makeSpan(
              outcome.pair.fuse === null
                ? `${outcome.pair.backend} (off)`
                : `${outcome.pair.backend} (K=${outcome.pair.fuse})`,
              'compare-cell-sub',
            ));
          } else {
            tdCuda.textContent = refInfo.ms !== null ? formatMs(refInfo.ms) : '—';
            tdCuda.appendChild(makeSpan(refInfo.subLabel, 'compare-cell-sub'));
          }

          const tdRatio = document.createElement('td');
          tdRatio.className = 'num';
          const tdPlot = document.createElement('td');

          if (isCpu) {
            tdWeb.textContent = 'Needs WebGPU';
            tdWeb.classList.add('timing-note');
            tdRatio.textContent = '—';
            tdPlot.textContent = 'No CPU vs CUDA comparison';
            tdPlot.className = 'timing-note';
          } else if (outcome?.kind === 'ok') {
            const detailId = `cmp-detail-${fam.id}-${n}-${fuse}`;
            const isOpen = expanded.has(rKey);
            const toggleBtn = document.createElement('button');
            toggleBtn.type = 'button';
            toggleBtn.className = 'compare-cell-toggle mono';
            toggleBtn.setAttribute('aria-expanded', String(isOpen));
            toggleBtn.setAttribute('aria-controls', detailId);
            toggleBtn.append(document.createTextNode(formatMs(outcome.result.medianMs)), makeSpan(` (n=${outcome.result.reps})`, 'timing-note'));
            toggleBtn.addEventListener('click', () => {
              if (expanded.has(rKey)) expanded.delete(rKey);
              else expanded.add(rKey);
              renderFamilies();
            });
            tdWeb.appendChild(toggleBtn);

            if (outcome.pair.backend !== null) {
              const ratioText = formatRatio(outcome.pair.ratio);
              tdRatio.textContent = ratioText;
              const sideDesc = outcome.pair.fuse === null
                ? 'fusion off vs qsim'
                : `fusion K=${outcome.pair.fuse} (${outcome.pair.meta.fuseMode}) vs qsim-fused`;
              const aria = `${fam.label} ${n} qubits (${sideDesc}) ratio ${ratioText}: above 1 means WebGPU took longer`;
              const title = `ratio ${ratioText} (WebGPU ${formatMs(outcome.pair.webMs)} / CUDA ${outcome.pair.backend} ${formatMs(outcome.pair.cudaMs)}; ${sideDesc}; above 1: WebGPU took longer)`;
              tdPlot.appendChild(renderLogRatioCellSvg(outcome.pair.ratio, domain, aria, title));
            } else {
              tdRatio.textContent = '—';
              tdPlot.textContent = outcome.pair.reason;
              tdPlot.className = 'timing-note';
            }
          } else if (outcome?.kind === 'error') {
            tdWeb.textContent = 'Error';
            tdWeb.classList.add('compare-cell-error');
            tdRatio.textContent = '—';
            tdPlot.textContent = outcome.message;
            tdPlot.className = 'compare-cell-error timing-note';
          } else if (cls.status === 'unavailable') {
            const cap = canOptIn(currentInfo) ? currentInfo.optInMaxQubits : currentInfo.maxQubits;
            tdWeb.textContent = `unavailable (>${cap}q cap)`;
            tdWeb.classList.add('timing-note');
            tdRatio.textContent = '—';
            tdPlot.textContent = `${memText} exceeds ${cap}q adapter limit`;
            tdPlot.className = 'timing-note';
          } else if (cls.status === 'opt-in') {
            tdWeb.textContent = `opt-in (${memText})`;
            tdWeb.classList.add('timing-note');
            tdRatio.textContent = '—';
            tdPlot.textContent = selected.has(key) ? 'Opt-in selected · confirms on run' : 'Opt-in · unchecked by default';
            tdPlot.className = 'timing-note';
          } else {
            tdWeb.textContent = selected.has(key) ? 'Not run' : 'Skipped';
            tdWeb.classList.add('timing-note');
            tdRatio.textContent = '—';
            tdPlot.textContent = '';
          }

          tr.append(tdMode, tdOps, tdWeb, tdCuda, tdRatio, tdPlot);
          tbody.appendChild(tr);

          if (!isCpu && outcome?.kind === 'ok' && expanded.has(rKey)) {
            const detailTr = document.createElement('tr');
            detailTr.className = 'compare-detail-row';
            detailTr.id = `cmp-detail-${fam.id}-${n}-${fuse}`;
            const detailTd = document.createElement('td');
            detailTd.colSpan = 6;
            detailTd.appendChild(buildDetailContent(currentInfo, `${fam.label} · ${modeLabel}`, outcome.result));
            detailTr.appendChild(detailTd);
            tbody.appendChild(detailTr);
          }
        });
      });

      secondaryGroups.push({ familyLabel: fam.label, sizes: secondaryRows });
      table.appendChild(tbody);
    }

    scroll.appendChild(table);
    frag.appendChild(scroll);

    // One collapsed <details> for secondary CUDA backends across all families (times only, no ratio).
    const details = document.createElement('details');
    details.className = 'secondary-details';
    details.open = secondaryOpen;
    details.addEventListener('toggle', () => {
      secondaryOpen = details.open;
    });
    const summary = document.createElement('summary');
    const secondaryCols = secondaryBackendsFor(null);
    summary.textContent = `Secondary CUDA backends (${secondaryCols.map((c) => c.id).join(', ')} — times only, no ratio)`;
    details.appendChild(summary);

    const secScroll = document.createElement('div');
    secScroll.className = 'table-scroll';
    const secTable = document.createElement('table');
    secTable.className = 'data-table compare-secondary-table';
    const secHead = document.createElement('thead');
    const secHeadRow = document.createElement('tr');
    const famTh = document.createElement('th');
    famTh.scope = 'col';
    famTh.textContent = 'Family';
    const sizeTh = document.createElement('th');
    sizeTh.scope = 'col';
    sizeTh.textContent = 'Size';
    secHeadRow.append(famTh, sizeTh);
    for (const col of secondaryCols) {
      const th = document.createElement('th');
      th.scope = 'col';
      th.className = 'num';
      th.textContent = col.label;
      secHeadRow.appendChild(th);
    }
    secHead.appendChild(secHeadRow);
    secTable.appendChild(secHead);

    for (const group of secondaryGroups) {
      const secBody = document.createElement('tbody');
      group.sizes.forEach((row, idx) => {
        const tr = document.createElement('tr');
        if (idx === 0) {
          tr.className = 'group-start';
          const thFam = document.createElement('th');
          thFam.scope = 'rowgroup';
          thFam.rowSpan = group.sizes.length;
          thFam.className = 'family-cell';
          thFam.textContent = group.familyLabel;
          tr.appendChild(thFam);
        }
        const tdS = document.createElement('th');
        tdS.scope = 'row';
        tdS.className = 'mono size-cell-plain';
        tdS.textContent = `${row.n}q`;
        tr.appendChild(tdS);
        for (const col of secondaryBackendsFor(row.times)) {
          const td = document.createElement('td');
          td.className = 'num';
          td.textContent = col.ms !== null ? formatMs(col.ms) : '—';
          tr.appendChild(td);
        }
        secBody.appendChild(tr);
      });
      secTable.appendChild(secBody);
    }
    secScroll.appendChild(secTable);
    details.appendChild(secScroll);
    frag.appendChild(details);

    els.familiesRoot.replaceChildren(frag);
    renderLcd();
  };

  /** Execute the selected benchmark suite sequentially.
   *  @param {{ family: BenchFamily, n: number }[]} cells */
  const runSuite = async (cells) => {
    if (suiteRunning || externalBusy || !info || info.backend !== 'webgpu' || info.lost) return;
    if (cells.length === 0) {
      setStatus('Select at least one circuit size to run.');
      return;
    }

    suiteRunning = true;
    cancelRequested = false;
    lastRunDate = formatRunTimestamp();
    deps.onSuiteRunningChange?.(true);
    syncHeader();
    syncControls();
    renderFamilies();

    const modes = compareFuseModes();
    const tasks = cells.flatMap(({ family, n }) => modes.map((fuse) => ({ family, n, fuse })));
    /** @type {Map<string, import('../engine/api.js').Circuit>} */
    const circuitCache = new Map();

    els.progressStrip.hidden = false;
    els.progressFill.style.width = '0%';
    let completed = 0;
    let cancelled = false;
    const total = tasks.length;
    lastRunTotal = total;
    lastRunCompleted = 0;
    lastRunCancelled = false;
    liveTaskIndex = 0;
    liveTaskLabel = '';

    try {
      for (let i = 0; i < total; i++) {
        const { family, n, fuse } = tasks[i];
        const key = cellKey(family, n);
        const rKey = resultKey(family, n, fuse);
        const famLabel = BENCH_FAMILIES.find((f) => f.id === family)?.label ?? family;
        liveTaskIndex = i + 1;
        liveTaskLabel = `${famLabel} ${n}q · ${fuse === 0 ? 'off' : `K=${fuse}`}`;

        if (cancelRequested) {
          cancelled = true;
          lastRunCancelled = true;
          setStatus(formatSuiteCancelled(i + 1, total, famLabel, n, null, fuse));
          break;
        }

        /** @type {import('../engine/api.js').Circuit | undefined} */
        let circuit = circuitCache.get(key);
        if (!circuit) {
          try {
            const parsed = parseQasm(benchmarkQasm(family, n));
            if (!parsed.circuit || parsed.errors.length > 0) {
              throw new Error(parsed.errors[0]?.message ?? 'Failed to parse benchmark circuit.');
            }
            circuit = parsed.circuit;
            circuitCache.set(key, circuit);
            opsCache.set(key, circuit.ops.length);
          } catch (err) {
            results.set(rKey, { kind: 'error', message: err instanceof Error ? err.message : String(err) });
            renderFamilies();
            continue;
          }
        }

        const startMsg = formatSuiteProgress(i + 1, total, famLabel, n, null, fuse);
        els.progressText.textContent = startMsg;
        els.progressMeta.textContent = `${circuit.ops.length} ops · fusion ${formatFuseModeLabel(fuse)} · updates between repetitions`;
        els.progressFill.style.width = `${((i / total) * 100).toFixed(1)}%`;
        setStatus(startMsg);

        /** @type {BenchmarkProgress | null} */
        let lastProgress = null;
        try {
          const result = await deps.session.benchmark(circuit, {
            reps: COMPARE_REPS,
            warmup: COMPARE_WARMUP,
            fuse,
            onProgress: async (p) => {
              lastProgress = p;
              const phaseLabel = p.phase === 'warmup' ? 'warm-up' : 'rep';
              liveTaskLabel = `${famLabel} ${n}q · ${phaseLabel} ${p.rep}/${p.reps}`;
              const msg = formatSuiteProgress(i + 1, total, famLabel, n, p, fuse);
              els.progressText.textContent = msg;
              setStatus(msg);
              const totalSteps = COMPARE_WARMUP + COMPARE_REPS;
              const doneSteps = p.phase === 'warmup' ? p.rep : COMPARE_WARMUP + p.rep;
              const frac = ((i + doneSteps / totalSteps) / total) * 100;
              els.progressFill.style.width = `${Math.min(100, frac).toFixed(1)}%`;
              await waitNextFrame();
            },
          });
          const pair = pairReference(family, result);
          results.set(rKey, { kind: 'ok', result, pair, ops: result.opsRun });
          saveMeasurement({
            family,
            n: result.numQubits,
            fuse,
            medianMs: result.medianMs,
            reps: result.reps,
            adapter: deps.session.getInfo().adapter,
            date: new Date().toISOString().slice(0, 10),
          });
          completed++;
          lastRunCompleted = completed;
          notifyResults();
          renderFamilies();
        } catch (err) {
          if (isDeviceLostError(err) || deps.session.getInfo().lost) {
            cancelled = true;
            return;
          }
          if (isAbortError(err) || cancelRequested) {
            cancelled = true;
            lastRunCancelled = true;
            const cancelMsg = formatSuiteCancelled(i + 1, total, famLabel, n, lastProgress, fuse);
            setStatus(cancelMsg);
            break;
          }
          results.set(rKey, { kind: 'error', message: err instanceof Error ? err.message : String(err) });
          renderFamilies();
        }
      }
    } finally {
      suiteRunning = false;
      cancelRequested = false;
      els.progressStrip.hidden = true;
      els.progressFill.style.width = '0%';
      deps.onSuiteRunningChange?.(false);
      syncControls();
      renderFamilies();
      if (!cancelled && !deps.session.getInfo().lost) {
        setStatus(`Done · ${completed} of ${total} runs (${lastRunDate}).`);
      }
    }
  };

  /** Start the suite or open the opt-in memory confirmation `<dialog>` when needed. */
  const requestRunSuite = () => {
    if (!info || info.backend !== 'webgpu' || info.lost || suiteRunning || externalBusy) return;
    const cells = getSelectedRunnableCells();
    if (cells.length === 0) {
      setStatus('Select at least one circuit size to run.');
      return;
    }
    const maxN = Math.max(...cells.map((c) => c.n));
    if (canOptIn(info) && maxN > info.maxQubits && maxN <= info.optInMaxQubits) {
      const targetCap = optInCapFor(maxN);
      const memText = formatByteSize(info.stateBytes(maxN));
      pendingOptIn = { cells, targetCap };
      els.optInTitle.textContent = `Confirm ${maxN}-qubit GPU allocation (${memText})`;
      els.optInBody.textContent = `${maxN} qubits needs ${memText} of GPU memory (2^${maxN} × 8 B). The tab may stall while it runs.`;
      if (typeof els.optInDialog.showModal === 'function') {
        els.optInDialog.showModal();
      } else {
        els.optInDialog.setAttribute('open', '');
      }
      return;
    }
    void runSuite(cells);
  };

  const closeOptInDialog = () => {
    pendingOptIn = null;
    if (els.optInDialog.open && typeof els.optInDialog.close === 'function') {
      els.optInDialog.close();
    } else {
      els.optInDialog.removeAttribute('open');
    }
  };

  // Wire controls.
  els.runBtn.addEventListener('click', requestRunSuite);
  els.cancelBtn.addEventListener('click', () => {
    if (!suiteRunning) return;
    cancelRequested = true;
    deps.session.cancel();
    setStatus('Cancelling…');
  });
  els.optInConfirmBtn.addEventListener('click', async () => {
    if (!pendingOptIn || suiteRunning || externalBusy) return;
    const { cells, targetCap } = pendingOptIn;
    closeOptInDialog();
    setStatus(`Enabling ${Math.min(targetCap, info?.optInMaxQubits ?? targetCap)}-qubit GPU mode…`);
    try {
      const nextInfo = await deps.onRestartEngine(targetCap);
      if (nextInfo.maxQubits < Math.max(...cells.map((c) => c.n))) {
        setStatus(`This adapter supports at most ${nextInfo.maxQubits} qubits.`);
        return;
      }
    } catch (err) {
      if (!isDeviceLostError(err)) {
        setStatus(`Failed to enable opt-in cap: ${err instanceof Error ? err.message : String(err)}`);
      }
      return;
    }
    void runSuite(cells);
  });
  els.optInCancelBtn.addEventListener('click', closeOptInDialog);
  els.optInDialog.addEventListener('cancel', () => {
    pendingOptIn = null;
  });
  els.restartBtn.addEventListener('click', async () => {
    if (suiteRunning || externalBusy) return;
    els.restartBtn.disabled = true;
    els.restartBtn.textContent = 'Restarting…';
    try {
      await deps.onRestartEngine();
    } catch (err) {
      els.lostText.textContent = `Failed to restart engine: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      els.restartBtn.disabled = false;
      els.restartBtn.textContent = 'Restart engine';
    }
  });

  return {
    /** @param {EngineInfo} nextInfo */
    bindInfo(nextInfo) {
      const prevBackend = info?.backend;
      info = nextInfo;
      if (prevBackend && prevBackend !== nextInfo.backend) {
        results.clear();
        expanded.clear();
        lastRunDate = null;
        lastRunCompleted = 0;
        lastRunTotal = 0;
        lastRunCancelled = false;
        notifyResults();
      }
      if (!selectionInitialized) {
        selectionInitialized = true;
        for (const fam of BENCH_FAMILIES) {
          for (const n of m4SizesForFamily(fam.id)) {
            if (classifySize(n, nextInfo).selectedByDefault) {
              selected.add(cellKey(fam.id, n));
            }
          }
        }
      }

      els.lostNotice.hidden = true;
      els.lostText.textContent = '';

      if (nextInfo.backend !== 'webgpu') {
        els.cpuNoticeText.textContent = deps.forceCpu
          ? `The M4 comparison needs WebGPU (this tab loaded with ?cpu). No CPU numbers are compared against CUDA. `
          : `The M4 comparison needs WebGPU, which is unavailable in this browser. No CPU numbers are compared against CUDA. `;
        els.cpuNotice.hidden = false;
      } else {
        els.cpuNotice.hidden = true;
      }

      syncHeader();
      syncControls();
      renderFamilies();
      if (!suiteRunning) renderSummaryStatus();
    },

    onViewActivated() {
      ensureOpsLoaded();
      if (info) renderFamilies();
    },

    /** @param {boolean} busy */
    setExternalBusy(busy) {
      externalBusy = busy;
      syncControls();
    },

    /** @param {string} detail */
    handleDeviceLost(detail) {
      cancelRequested = true;
      if (info) info = { ...info, lost: true };
      const summary = /^The WebGPU device was lost/i.test(detail)
        ? detail.replace(/;\s*create a new engine/i, '')
        : `WebGPU device lost: ${detail}`;
      els.lostText.textContent = `${summary}. Click "Restart engine" to create a fresh GPU device.`;
      els.lostNotice.hidden = false;
      syncHeader();
      syncControls();
      renderFamilies();
      setStatus('WebGPU device lost. Click "Restart engine" to continue.');
    },
  };
}

/** @typedef {ReturnType<typeof createCompareView>} CompareView */
