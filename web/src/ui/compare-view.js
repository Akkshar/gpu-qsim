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
import { formatByteSize, formatMs } from './render.js';
import { canOptIn, isAbortError, isDeviceLostError, optInCapFor } from './session.js';
import { formatRatio, summarizeGpuSamples, summarizeSamples } from './timing-view.js';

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

/** Build the reference metadata header strings solely from `CUDA_REFERENCE.meta`.
 *  @param {typeof CUDA_REFERENCE.meta} [meta]
 *  @returns {{ line: string, method: string, note: string }} */
export function formatReferenceLine(meta = CUDA_REFERENCE.meta) {
  return {
    line: `Reference: ${meta.gpu}, ${meta.precision}, median of ${meta.rounds} rounds, measured ${meta.date}.`,
    method: meta.method,
    note: 'Ratio = WebGPU median / CUDA qsim median (unfused vs unfused). The ratio mixes hardware, browser and API overhead.',
  };
}

/** Return secondary CUDA backends (all except `qsim`, which is shown in the primary table).
 *  @param {Record<string, number> | null} times
 *  @returns {{ id: string, label: string, ms: number | null }[]} */
export function secondaryBackendsFor(times) {
  return Object.entries(CUDA_REFERENCE.backends)
    .filter(([id]) => id !== 'qsim')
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
 *  @param {EngineInfo} info @param {string | null} runDate @returns {string} */
export function formatCompareCaptureHeader(info, runDate) {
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
  return `${base} · ${runDate}`;
}

/** Format live suite progress between repetitions.
 *  @param {number} index 1-based cell index
 *  @param {number} total total selected cells
 *  @param {string} familyLabel
 *  @param {number} qubits
 *  @param {BenchmarkProgress | null} p
 *  @returns {string} */
export function formatSuiteProgress(index, total, familyLabel, qubits, p) {
  if (!p) return `${index} of ${total} · ${familyLabel} ${qubits} · starting…`;
  const phase = p.phase === 'warmup' ? 'warm-up' : 'rep';
  return `${index} of ${total} · ${familyLabel} ${qubits} · ${phase} ${p.rep}/${p.reps}`;
}

/** Format cancellation status for the suite.
 *  @param {number} index 1-based cell index
 *  @param {number} total total selected cells
 *  @param {string} familyLabel
 *  @param {number} qubits
 *  @param {BenchmarkProgress | null} p
 *  @returns {string} */
export function formatSuiteCancelled(index, total, familyLabel, qubits, p) {
  if (!p) return `Cancelled at ${index} of ${total} · ${familyLabel} ${qubits}`;
  const phase = p.phase === 'warmup' ? 'warm-up' : 'rep';
  return `Cancelled at ${index} of ${total} · ${familyLabel} ${qubits} · ${phase} ${p.rep}/${p.reps}`;
}

/** @param {BenchFamily} family @param {number} n */
function cellKey(family, n) {
  return `${family}:${n}`;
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
  stripWrap.appendChild(renderDotStrip(stats.sorted, stats, domain, formatMs));
  const axisMode = domain.startsAtZero ? 'from 0' : 'zoomed; does not start at 0';
  const loText = formatMs(domain.lo).replace(/\s*ms$/, '');
  const hiText = formatMs(domain.hi);
  const note = document.createElement('p');
  note.className = 'timing-note mono';
  note.textContent = `${familyLabel} ${result.numQubits}q · wallMs, host clock (performance.now, may be coarsened) · axis ${loText}–${hiText} (${axisMode})`;
  stripWrap.appendChild(note);
  wrap.appendChild(stripWrap);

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
  /** @type {string | null} */
  let lastRunDate = null;
  /** @type {{ cells: { family: BenchFamily, n: number }[], targetCap: number } | null} */
  let pendingOptIn = null;

  // Populate static CUDA reference metadata lines from CUDA_REFERENCE.meta.
  const ref = formatReferenceLine();
  els.refLine.textContent = ref.line;
  els.refMethod.textContent = ref.method;
  els.refNote.textContent = ref.note;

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

  /** @param {string} text */
  const setStatus = (text) => {
    els.status.textContent = text;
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
    const chosen = getSelectedRunnableCells().length;
    const readyCount = BENCH_FAMILIES.reduce((acc, fam) => {
      return acc + m4SizesForFamily(fam.id).filter((n) => classifySize(n, info).status === 'ready').length;
    }, 0);
    setStatus(
      `Ready · ${chosen} selected (${readyCount} within ${info.maxQubits}q cap) · `
      + `${COMPARE_REPS} reps, ${COMPARE_WARMUP} warm-up, fusion off`,
    );
  };

  const renderFamilies = () => {
    if (!info) return;
    const currentInfo = info;
    const isCpu = currentInfo.backend !== 'webgpu';
    const domain = computeSharedDomain();
    const frag = document.createDocumentFragment();

    for (const fam of BENCH_FAMILIES) {
      const sizes = m4SizesForFamily(fam.id);
      const section = document.createElement('section');
      section.className = 'compare-family';
      section.setAttribute('aria-labelledby', `cmp-${fam.id}-title`);

      const head = document.createElement('div');
      head.className = 'compare-family-head';
      const h3 = document.createElement('h3');
      h3.id = `cmp-${fam.id}-title`;
      h3.textContent = fam.label;
      head.append(h3, makeSpan(fam.description, 'timing-note'));
      section.appendChild(head);

      const scroll = document.createElement('div');
      scroll.className = 'table-scroll';
      const table = document.createElement('table');
      table.className = 'data-table compare-table';

      const colgroup = document.createElement('colgroup');
      for (const cls of ['col-check', 'col-size', 'col-ops', 'col-webgpu', 'col-cuda', 'col-ratio', 'col-plot']) {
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
      addTh('Run', 'col-check-cell');
      addTh('Size');
      addTh('Ops', 'num');
      addTh('WebGPU (fusion off)', 'num');
      addTh('CUDA qsim (unfused)', 'num');
      addTh('Ratio', 'num');
      const plotTh = addTh('');
      plotTh.appendChild(makeSpan('Log ratio (above 1: WebGPU took longer)'));
      plotTh.appendChild(renderLogRatioHeaderSvg(domain));
      thead.appendChild(headerRow);
      table.appendChild(thead);

      const tbody = document.createElement('tbody');
      /** @type {{ n: number, times: Record<string, number> | null }[]} */
      const secondaryRows = [];

      for (const n of sizes) {
        const key = cellKey(fam.id, n);
        const times = referenceTimes(fam.id, n);
        secondaryRows.push({ n, times });
        const cls = classifySize(n, currentInfo);
        const outcome = isCpu ? undefined : results.get(key);
        const opsVal = outcome?.kind === 'ok' ? outcome.ops : opsCache.get(key);
        const memText = formatByteSize(cls.memoryBytes);

        const tr = document.createElement('tr');

        // Run checkbox
        const tdCheck = document.createElement('td');
        tdCheck.className = 'col-check-cell';
        const cb = document.createElement('input');
        cb.type = 'checkbox';
        cb.checked = !isCpu && cls.status !== 'unavailable' && selected.has(key);
        cb.disabled = isCpu || currentInfo.lost || suiteRunning || cls.status === 'unavailable';
        cb.setAttribute('aria-label', `Include ${fam.label} ${n} qubits in suite`);
        cb.addEventListener('change', () => {
          if (cb.checked) selected.add(key);
          else selected.delete(key);
          if (!suiteRunning) renderSummaryStatus();
        });
        tdCheck.appendChild(cb);
        tr.appendChild(tdCheck);

        // Size
        const tdSize = document.createElement('td');
        tdSize.className = 'mono';
        tdSize.textContent = `${n}q`;
        if (cls.status === 'opt-in' || cls.status === 'unavailable') {
          const sub = document.createElement('span');
          sub.className = 'compare-size-sub';
          sub.textContent = memText;
          tdSize.appendChild(sub);
        }
        tr.appendChild(tdSize);

        // Ops
        const tdOps = document.createElement('td');
        tdOps.className = 'num';
        tdOps.textContent = opsVal !== undefined ? String(opsVal) : '—';
        tr.appendChild(tdOps);

        // WebGPU (fusion off)
        const tdWeb = document.createElement('td');
        tdWeb.className = 'num';
        // CUDA qsim (unfused)
        const tdCuda = document.createElement('td');
        tdCuda.className = 'num';
        const cudaQsimMs = outcome?.kind === 'ok' && outcome.pair.backend === 'qsim'
          ? outcome.pair.cudaMs
          : times?.qsim;
        tdCuda.textContent = cudaQsimMs !== undefined ? formatMs(cudaQsimMs) : '—';
        // Ratio
        const tdRatio = document.createElement('td');
        tdRatio.className = 'num';
        // Plot
        const tdPlot = document.createElement('td');

        if (isCpu) {
          tdWeb.textContent = 'Needs WebGPU';
          tdWeb.classList.add('timing-note');
          tdRatio.textContent = '—';
          tdPlot.textContent = 'No CPU vs CUDA comparison';
          tdPlot.className = 'timing-note';
        } else if (outcome?.kind === 'ok') {
          const detailId = `cmp-detail-${fam.id}-${n}`;
          const isOpen = expanded.has(key);
          const toggleBtn = document.createElement('button');
          toggleBtn.type = 'button';
          toggleBtn.className = 'compare-cell-toggle mono';
          toggleBtn.setAttribute('aria-expanded', String(isOpen));
          toggleBtn.setAttribute('aria-controls', detailId);
          const nSpan = makeSpan(` (n=${outcome.result.reps})`, 'timing-note');
          toggleBtn.append(document.createTextNode(formatMs(outcome.result.medianMs)), nSpan);
          toggleBtn.addEventListener('click', () => {
            if (expanded.has(key)) expanded.delete(key);
            else expanded.add(key);
            renderFamilies();
          });
          tdWeb.appendChild(toggleBtn);

          if (outcome.pair.backend !== null) {
            const ratioText = formatRatio(outcome.pair.ratio);
            tdRatio.textContent = ratioText;
            const aria = `${fam.label} ${n} qubits ratio ${ratioText}: above 1 means WebGPU took longer`;
            const title = `ratio ${ratioText} (WebGPU ${formatMs(outcome.pair.webMs)} / CUDA qsim ${formatMs(outcome.pair.cudaMs)}; above 1: WebGPU took longer)`;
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

        tr.append(tdCheck, tdSize, tdOps, tdWeb, tdCuda, tdRatio, tdPlot);
        tbody.appendChild(tr);

        // Expandable dot-strip detail row for completed WebGPU cells.
        if (!isCpu && outcome?.kind === 'ok' && expanded.has(key)) {
          const detailTr = document.createElement('tr');
          detailTr.className = 'compare-detail-row';
          detailTr.id = `cmp-detail-${fam.id}-${n}`;
          const detailTd = document.createElement('td');
          detailTd.colSpan = 7;
          detailTd.appendChild(buildDetailContent(currentInfo, fam.label, outcome.result));
          detailTr.appendChild(detailTd);
          tbody.appendChild(detailTr);
        }
      }

      table.appendChild(tbody);
      scroll.appendChild(table);
      section.appendChild(scroll);

      // Collapsed secondary CUDA backends (<details>, closed by default, times only, no ratio).
      const details = document.createElement('details');
      details.className = 'secondary-details';
      const summary = document.createElement('summary');
      const secondaryCols = secondaryBackendsFor(null);
      summary.textContent = `Secondary CUDA backends (${secondaryCols.map((c) => c.id).join(', ')} — times only, no ratio)`;
      details.appendChild(summary);

      const secScroll = document.createElement('div');
      secScroll.className = 'table-scroll';
      const secTable = document.createElement('table');
      secTable.className = 'data-table';
      const secHead = document.createElement('thead');
      const secHeadRow = document.createElement('tr');
      const sizeTh = document.createElement('th');
      sizeTh.scope = 'col';
      sizeTh.textContent = 'Size';
      secHeadRow.appendChild(sizeTh);
      for (const col of secondaryCols) {
        const th = document.createElement('th');
        th.scope = 'col';
        th.className = 'num';
        th.textContent = col.label;
        secHeadRow.appendChild(th);
      }
      secHead.appendChild(secHeadRow);
      secTable.appendChild(secHead);

      const secBody = document.createElement('tbody');
      for (const row of secondaryRows) {
        const tr = document.createElement('tr');
        const tdS = document.createElement('td');
        tdS.className = 'mono';
        tdS.textContent = `${row.n}q`;
        tr.appendChild(tdS);
        for (const col of secondaryBackendsFor(row.times)) {
          const td = document.createElement('td');
          td.className = 'num';
          td.textContent = col.ms !== null ? formatMs(col.ms) : '—';
          tr.appendChild(td);
        }
        secBody.appendChild(tr);
      }
      secTable.appendChild(secBody);
      secScroll.appendChild(secTable);
      details.appendChild(secScroll);
      section.appendChild(details);

      frag.appendChild(section);
    }

    els.familiesRoot.replaceChildren(frag);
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

    els.progressStrip.hidden = false;
    els.progressFill.style.width = '0%';
    let completed = 0;
    let cancelled = false;
    const total = cells.length;

    try {
      for (let i = 0; i < total; i++) {
        if (cancelRequested) {
          cancelled = true;
          const fam = BENCH_FAMILIES.find((f) => f.id === cells[i].family);
          setStatus(formatSuiteCancelled(i + 1, total, fam?.label ?? cells[i].family, cells[i].n, null));
          break;
        }
        const { family, n } = cells[i];
        const key = cellKey(family, n);
        const famLabel = BENCH_FAMILIES.find((f) => f.id === family)?.label ?? family;

        /** @type {import('../engine/api.js').Circuit | null} */
        let circuit = null;
        try {
          const parsed = parseQasm(benchmarkQasm(family, n));
          if (!parsed.circuit || parsed.errors.length > 0) {
            throw new Error(parsed.errors[0]?.message ?? 'Failed to parse benchmark circuit.');
          }
          circuit = parsed.circuit;
          opsCache.set(key, circuit.ops.length);
        } catch (err) {
          results.set(key, { kind: 'error', message: err instanceof Error ? err.message : String(err) });
          renderFamilies();
          continue;
        }

        const startMsg = formatSuiteProgress(i + 1, total, famLabel, n, null);
        els.progressText.textContent = startMsg;
        els.progressMeta.textContent = `${circuit.ops.length} ops · updates between repetitions`;
        els.progressFill.style.width = `${((i / total) * 100).toFixed(1)}%`;
        setStatus(startMsg);

        /** @type {BenchmarkProgress | null} */
        let lastProgress = null;
        try {
          const result = await deps.session.benchmark(circuit, {
            reps: COMPARE_REPS,
            warmup: COMPARE_WARMUP,
            fuse: 0,
            onProgress: async (p) => {
              lastProgress = p;
              const msg = formatSuiteProgress(i + 1, total, famLabel, n, p);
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
          results.set(key, { kind: 'ok', result, pair, ops: result.opsRun });
          completed++;
          renderFamilies();
        } catch (err) {
          if (isDeviceLostError(err) || deps.session.getInfo().lost) {
            cancelled = true;
            return;
          }
          if (isAbortError(err) || cancelRequested) {
            cancelled = true;
            const cancelMsg = formatSuiteCancelled(i + 1, total, famLabel, n, lastProgress);
            setStatus(cancelMsg);
            break;
          }
          results.set(key, { kind: 'error', message: err instanceof Error ? err.message : String(err) });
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
        setStatus(`Done · ${completed} of ${total} circuits (${lastRunDate}).`);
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
