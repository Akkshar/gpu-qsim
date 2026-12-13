// @ts-check

import {
  formatBenchmarkMethodology,
  formatCudaRatio,
  formatStateBytes,
} from './benchmarks.js';

/** @typedef {import('../engine/api.js').BenchmarkResult} BenchmarkResult */
/** @typedef {import('../engine/api.js').Circuit} Circuit */
/** @typedef {import('../engine/api.js').Engine} Engine */
/** @typedef {import('../engine/api.js').ParseError} ParseError */
/** @typedef {import('../engine/api.js').RunResult} RunResult */

/** Normalize -0 to +0 and format with fixed decimals and explicit sign.
 *  @param {number} value @param {number} [digits] @returns {string} */
function formatSigned(value, digits = 6) {
  const clean = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
  const sign = clean < 0 ? '-' : '+';
  return `${sign}${Math.abs(clean).toFixed(digits)}`;
}

/** Format milliseconds cleanly for display.
 *  @param {number} ms @returns {string} */
function formatMs(ms) {
  if (ms < 0.01) return `${ms.toFixed(4)} ms`;
  if (ms < 10) return `${ms.toFixed(2)} ms`;
  return `${ms.toFixed(1)} ms`;
}

/** @param {number[]} values @returns {number} */
function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/** Render synchronized line numbers in the editor gutter and mark any error line.
 *  @param {HTMLElement} gutterEl @param {string} text @param {number | null} errorLine */
export function renderLineNumbers(gutterEl, text, errorLine) {
  const lineCount = Math.max(1, text.split('\n').length);
  const frag = document.createDocumentFragment();
  for (let line = 1; line <= lineCount; line++) {
    const span = document.createElement('span');
    span.className = 'line-num';
    if (errorLine === line) {
      span.classList.add('is-error');
      span.title = `Error on line ${line}`;
    }
    span.textContent = String(line);
    frag.appendChild(span);
  }
  gutterEl.replaceChildren(frag);
}

/** Render parse or runtime errors in the editor alert panel.
 *  @param {HTMLElement} panelEl
 *  @param {{ line?: number, col?: number, message: string } | null} error
 *  @param {string} sourceText
 *  @param {(line: number, col: number) => void} [onJump] */
export function renderError(panelEl, error, sourceText, onJump) {
  if (!error) {
    panelEl.hidden = true;
    panelEl.replaceChildren();
    return;
  }

  panelEl.hidden = false;
  const header = document.createElement('div');
  header.className = 'error-header';

  const title = document.createElement('strong');
  title.textContent = error.line != null
    ? `Line ${error.line}, Col ${error.col ?? 1}: `
    : 'Error: ';

  const msg = document.createElement('span');
  msg.textContent = error.message;
  header.append(title, msg);

  const children = [header];

  if (error.line != null) {
    const lines = sourceText.split('\n');
    const lineText = lines[error.line - 1];
    if (lineText !== undefined) {
      const col = Math.max(1, error.col ?? 1);
      const snippet = document.createElement('pre');
      snippet.className = 'error-snippet';
      const prefix = `${String(error.line).padStart(3, ' ')} | `;
      const pointer = `${' '.repeat(prefix.length + Math.min(col - 1, lineText.length))}^`;
      snippet.textContent = `${prefix}${lineText}\n${pointer}`;
      children.push(snippet);
    }

    if (onJump) {
      const jumpBtn = document.createElement('button');
      jumpBtn.type = 'button';
      jumpBtn.className = 'btn-link error-jump';
      jumpBtn.textContent = `Go to line ${error.line}`;
      jumpBtn.addEventListener('click', () => onJump(error.line ?? 1, error.col ?? 1));
      children.push(jumpBtn);
    }
  }

  panelEl.replaceChildren(...children);
}

/** Render backend, adapter, circuit size, and run timings.
 *  @param {HTMLElement} containerEl
 *  @param {Engine['info']} info
 *  @param {Circuit | null} circuit
 *  @param {RunResult | null} result */
export function renderTelemetry(containerEl, info, circuit, result) {
  const gpuTimeValue = !info.gpuTimestamps
    ? 'Not measured'
    : (result ? (result.timings.gpuMs !== null ? formatMs(result.timings.gpuMs) : 'Unavailable') : '—');
  const gpuTimeSub = info.gpuTimestamps
    ? 'Single-run GPU timestamps'
    : (info.backend === 'webgpu' ? 'GPU timestamps unavailable' : 'CPU backend');

  const items = [
    { label: 'Backend', value: info.backend.toUpperCase() },
    { label: 'Adapter', value: info.adapter },
    {
      label: 'Max qubits',
      value: String(info.maxQubits),
      sub: `top ≤${info.maxTopQubits}q · shots ≤${info.maxSamplingQubits}q`,
    },
    {
      label: 'Circuit',
      value: circuit ? `${circuit.numQubits}q · ${circuit.ops.length} ops` : '—',
    },
    {
      label: 'Run time',
      value: result ? formatMs(result.timings.totalMs) : '—',
      sub: 'Single run (includes setup)',
    },
    {
      label: 'GPU time',
      value: gpuTimeValue,
      sub: gpuTimeSub,
    },
  ];

  const frag = document.createDocumentFragment();
  for (const item of items) {
    const card = document.createElement('div');
    card.className = 'metric';

    const dt = document.createElement('span');
    dt.className = 'metric-label';
    dt.textContent = item.label;

    const dd = document.createElement('span');
    dd.className = 'metric-value';
    dd.textContent = item.value;

    card.append(dt, dd);
    if (item.sub) {
      const sub = document.createElement('span');
      sub.className = 'metric-sub';
      sub.textContent = item.sub;
      card.appendChild(sub);
    }
    frag.appendChild(card);
  }
  containerEl.replaceChildren(frag);
}

/** Hide and clear the benchmark panel.
 *  @param {HTMLElement} panelEl @param {HTMLElement} metaEl @param {HTMLElement} bodyEl */
export function clearBenchmarkResult(panelEl, metaEl, bodyEl) {
  panelEl.hidden = true;
  metaEl.textContent = '';
  bodyEl.replaceChildren();
}

/** Show an in-progress status in the benchmark panel while repetitions run.
 *  @param {HTMLElement} panelEl @param {HTMLElement} metaEl @param {HTMLElement} bodyEl
 *  @param {Circuit} circuit @param {string | null} familyLabel @param {number} reps @param {number} warmup */
export function renderBenchmarkPending(panelEl, metaEl, bodyEl, circuit, familyLabel, reps, warmup) {
  panelEl.hidden = false;
  metaEl.textContent = `${familyLabel ? `${familyLabel} · ` : ''}${circuit.numQubits}q · ${circuit.ops.length} ops`;
  const p = document.createElement('p');
  p.className = 'bench-status';
  p.textContent = `Running benchmark (${warmup} warmup, ${reps} timed repetitions)…`;
  bodyEl.replaceChildren(p);
}

/** Show a cancelled status in the benchmark panel when aborted via AbortController.
 *  @param {HTMLElement} panelEl @param {HTMLElement} metaEl @param {HTMLElement} bodyEl */
export function renderBenchmarkCancelled(panelEl, metaEl, bodyEl) {
  panelEl.hidden = false;
  metaEl.textContent = 'Cancelled';
  const p = document.createElement('p');
  p.className = 'bench-status';
  p.textContent = 'Benchmark cancelled.';
  bodyEl.replaceChildren(p);
}

/** Create a single metric card element for the benchmark grid.
 *  @param {string} label @param {string} value @param {string} sub @param {boolean} isCurrent */
function makeCompareCard(label, value, sub, isCurrent) {
  const card = document.createElement('div');
  card.className = isCurrent ? 'compare-card is-current' : 'compare-card';

  const dt = document.createElement('span');
  dt.className = 'metric-label';
  dt.textContent = label;

  const dd = document.createElement('span');
  dd.className = 'metric-value';
  dd.textContent = value;

  const subEl = document.createElement('span');
  subEl.className = 'compare-sub';
  subEl.textContent = sub;

  card.append(dt, dd, subEl);
  return card;
}

/** Render warm benchmark timings, optional GPU-timestamp median, CUDA qsim (unfused) comparison
 *  (WebGPU only), and the methodology line.
 *  @param {HTMLElement} panelEl
 *  @param {HTMLElement} metaEl
 *  @param {HTMLElement} bodyEl
 *  @param {Engine['info']} info
 *  @param {BenchmarkResult} result
 *  @param {number | null} cudaQsimMs
 *  @param {string | null} familyLabel
 *  @param {number} warmup */
export function renderBenchmarkResult(panelEl, metaEl, bodyEl, info, result, cudaQsimMs, familyLabel, warmup) {
  panelEl.hidden = false;
  metaEl.textContent = `${familyLabel ? `${familyLabel} · ` : ''}${result.numQubits}q · ${result.opsRun} ops · ${result.reps} reps`;

  const backendLabel = info.backend === 'webgpu' ? 'WebGPU' : 'CPU';
  const grid = document.createElement('div');
  grid.className = 'bench-grid';

  grid.appendChild(makeCompareCard(
    `${backendLabel} median`,
    formatMs(result.medianMs),
    `host clock · ${result.reps} reps`,
    true,
  ));

  grid.appendChild(makeCompareCard(
    `${backendLabel} min`,
    formatMs(result.minMs),
    `fastest of ${result.reps}`,
    false,
  ));

  const validGpu = result.gpuMs ? result.gpuMs.filter(Number.isFinite) : [];
  if (result.gpuMs !== null) {
    const gpuMedian = validGpu.length > 0 ? median(validGpu) : null;
    const gpuMin = validGpu.length > 0 ? Math.min(...validGpu) : null;
    grid.appendChild(makeCompareCard(
      'GPU timestamp median',
      gpuMedian !== null ? formatMs(gpuMedian) : 'Unavailable',
      gpuMin !== null ? `compute pass · min ${formatMs(gpuMin)}` : 'timestamp unusable',
      false,
    ));
  }

  const showCuda = info.backend === 'webgpu' && cudaQsimMs !== null;
  if (showCuda) {
    grid.appendChild(makeCompareCard(
      'CUDA qsim (unfused)',
      formatMs(cudaQsimMs),
      formatCudaRatio(result.medianMs, cudaQsimMs),
      false,
    ));
  }

  const repsLine = document.createElement('p');
  repsLine.className = 'bench-reps';
  const wallText = `wallMs: ${result.wallMs.map(formatMs).join(', ')}`;
  const gpuText = result.gpuMs !== null && validGpu.length > 0
    ? ` · gpuMs: ${result.gpuMs.map((v) => (Number.isFinite(v) ? formatMs(v) : 'n/a')).join(', ')}`
    : '';
  repsLine.textContent = wallText + gpuText;

  const methodLine = document.createElement('p');
  methodLine.className = 'bench-method';
  methodLine.textContent = formatBenchmarkMethodology(info, result.reps, warmup, showCuda);

  bodyEl.replaceChildren(grid, repsLine, methodLine);
}

/** Render or hide the explanation when readback is skipped (`numQubits > info.maxTopQubits`).
 *  @param {HTMLElement} panelEl
 *  @param {HTMLElement} metaEl
 *  @param {HTMLElement} textEl
 *  @param {Engine['info']} info
 *  @param {RunResult | null} result
 *  @param {number} requestedShots */
export function renderBenchmarkOnlyNotice(panelEl, metaEl, textEl, info, result, requestedShots) {
  if (!result || result.numQubits <= info.maxTopQubits) {
    panelEl.hidden = true;
    return;
  }

  panelEl.hidden = false;
  const size = formatStateBytes(result.numQubits);
  metaEl.textContent = `${result.numQubits}q · ${size} state · timings only`;
  const shotsNote = requestedShots > 0 && result.numQubits > info.maxSamplingQubits
    ? ` Shot sampling is disabled above ${info.maxSamplingQubits} qubits (${requestedShots.toLocaleString()} requested shots not run).`
    : '';
  textEl.textContent = `Top-state readback is limited to ${info.maxTopQubits} qubits `
    + `(full statevector readback: ${info.maxReadbackQubits} qubits). `
    + `This ${result.numQubits}-qubit run skips the ${size} statevector copy and reports timings only.${shotsNote}`;
}

/** Render the probability histogram for `result.top`.
 *  @param {HTMLElement} containerEl @param {HTMLElement} metaEl @param {RunResult} result */
export function renderHistogram(containerEl, metaEl, result) {
  const totalStates = 2 ** result.numQubits;
  if (result.probabilities === null && result.top.length === 0) {
    metaEl.textContent = `${result.numQubits} qubits · readback disabled`;
    const p = document.createElement('p');
    p.className = 'empty-note';
    p.textContent = 'Statevector readback was disabled for this run.';
    containerEl.replaceChildren(p);
    return;
  }

  metaEl.textContent = result.top.length < totalStates
    ? `Top ${result.top.length} of ${totalStates.toLocaleString()} states · q(${result.numQubits - 1})…q0`
    : `${result.top.length} states · q(${result.numQubits - 1})…q0`;

  if (result.top.length === 0) {
    const p = document.createElement('p');
    p.className = 'empty-note';
    p.textContent = 'No basis states above the probability threshold.';
    containerEl.replaceChildren(p);
    return;
  }

  const maxProb = Math.max(...result.top.map((s) => s.probability), 1e-12);
  const frag = document.createDocumentFragment();

  for (const state of result.top) {
    const row = document.createElement('div');
    row.className = 'hist-row';

    const label = document.createElement('code');
    label.className = 'hist-label';
    label.textContent = `|${state.bitstring}⟩`;

    const track = document.createElement('div');
    track.className = 'hist-track';
    track.setAttribute('role', 'img');
    track.setAttribute(
      'aria-label',
      `State ${state.bitstring}: ${(state.probability * 100).toFixed(2)}%`,
    );

    const fill = document.createElement('div');
    fill.className = 'hist-fill';
    // Scale to the largest displayed bar while keeping tiny non-zero bars visible.
    const widthPct = Math.max(1, (state.probability / maxProb) * 100);
    fill.style.width = `${widthPct.toFixed(2)}%`;
    track.appendChild(fill);

    const value = document.createElement('span');
    value.className = 'hist-value';
    value.textContent = `${(state.probability * 100).toFixed(2)}%`;

    row.append(label, track, value);
    frag.appendChild(row);
  }

  containerEl.replaceChildren(frag);
}

/** Render the amplitude table (state, probability, re, im) for `result.top`.
 *  @param {HTMLElement} tbodyEl @param {HTMLElement} emptyEl @param {RunResult} result */
export function renderAmplitudeTable(tbodyEl, emptyEl, result) {
  if (result.top.length === 0) {
    tbodyEl.replaceChildren();
    emptyEl.hidden = false;
    return;
  }

  emptyEl.hidden = true;
  const frag = document.createDocumentFragment();

  for (const state of result.top) {
    const tr = document.createElement('tr');

    const tdState = document.createElement('td');
    const code = document.createElement('code');
    code.textContent = `|${state.bitstring}⟩`;
    tdState.appendChild(code);

    const tdProb = document.createElement('td');
    tdProb.className = 'num';
    tdProb.textContent = state.probability.toFixed(6);

    const tdRe = document.createElement('td');
    tdRe.className = 'num';
    tdRe.textContent = formatSigned(state.re, 6);

    const tdIm = document.createElement('td');
    tdIm.className = 'num';
    tdIm.textContent = formatSigned(state.im, 6);

    tr.append(tdState, tdProb, tdRe, tdIm);
    frag.appendChild(tr);
  }

  tbodyEl.replaceChildren(frag);
}

/** Render sampled counts when `shots > 0`.
 *  @param {HTMLElement} sectionEl
 *  @param {HTMLElement} metaEl
 *  @param {HTMLElement} bodyEl
 *  @param {RunResult} result
 *  @param {number} shots
 *  @param {number} seed */
export function renderCounts(sectionEl, metaEl, bodyEl, result, shots, seed) {
  if (shots <= 0) {
    sectionEl.hidden = true;
    bodyEl.replaceChildren();
    return;
  }

  sectionEl.hidden = false;
  metaEl.textContent = `${shots.toLocaleString()} shots · seed ${seed}`;

  if (result.counts === null) {
    const note = document.createElement('p');
    note.className = 'empty-note';
    note.textContent = `Requested ${shots.toLocaleString()} shots (seed ${seed}), `
      + 'but this engine build does not return sampled counts yet.';
    bodyEl.replaceChildren(note);
    return;
  }

  const entries = Object.entries(result.counts).sort(
    (a, b) => b[1] - a[1] || a[0].localeCompare(b[0]),
  );

  if (entries.length === 0) {
    const note = document.createElement('p');
    note.className = 'empty-note';
    note.textContent = 'No counts returned.';
    bodyEl.replaceChildren(note);
    return;
  }

  const maxCount = Math.max(...entries.map(([, count]) => count), 1);
  const frag = document.createDocumentFragment();

  for (const [bitstring, count] of entries) {
    const row = document.createElement('div');
    row.className = 'hist-row';

    const label = document.createElement('code');
    label.className = 'hist-label';
    label.textContent = `|${bitstring}⟩`;

    const track = document.createElement('div');
    track.className = 'hist-track';
    track.setAttribute('role', 'img');
    const pct = ((count / shots) * 100).toFixed(1);
    track.setAttribute('aria-label', `State ${bitstring}: ${count} of ${shots} shots (${pct}%)`);

    const fill = document.createElement('div');
    fill.className = 'hist-fill is-counts';
    fill.style.width = `${Math.max(1, (count / maxCount) * 100).toFixed(2)}%`;
    track.appendChild(fill);

    const value = document.createElement('span');
    value.className = 'hist-value';
    value.textContent = `${count} (${pct}%)`;

    row.append(label, track, value);
    frag.appendChild(row);
  }

  bodyEl.replaceChildren(frag);
}
