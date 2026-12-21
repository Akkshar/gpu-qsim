// @ts-check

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

/** Format a byte count cleanly in GiB, MiB, KiB, or B.
 *  @param {number} bytes @returns {string} */
export function formatByteSize(bytes) {
  const GiB = 1024 ** 3;
  const MiB = 1024 ** 2;
  if (bytes >= GiB) {
    const g = bytes / GiB;
    return Number.isInteger(g) ? `${g} GiB` : `${g.toFixed(2)} GiB`;
  }
  if (bytes >= MiB) {
    const m = bytes / MiB;
    return Number.isInteger(m) ? `${m} MiB` : `${m.toFixed(1)} MiB`;
  }
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KiB`;
  return `${bytes} B`;
}

/** Format milliseconds cleanly for display.
 *  @param {number} ms @returns {string} */
export function formatMs(ms) {
  if (ms < 0.01) return `${ms.toFixed(4)} ms`;
  if (ms < 10) return `${ms.toFixed(2)} ms`;
  return `${ms.toFixed(1)} ms`;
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
  const size = formatByteSize(info.stateBytes(result.numQubits));
  metaEl.textContent = `${result.numQubits}q · ${size} state · timings only`;
  const shotsNote = requestedShots > 0 && result.numQubits > info.maxSamplingQubits
    ? ` Shot sampling is disabled above ${info.maxSamplingQubits} qubits (${requestedShots.toLocaleString()} requested shots not run).`
    : '';
  textEl.textContent = `Top-state readback is limited to ${info.maxTopQubits} qubits `
    + `(full statevector readback: ${info.maxReadbackQubits} qubits). `
    + `This ${result.numQubits}-qubit run skips the ${size} statevector copy and reports timings only.${shotsNote}`;
}

/** Render non-blank empty/status states for State Probabilities and Top Amplitudes panels.
 *  @param {HTMLElement} histogramEl
 *  @param {HTMLElement} histogramMetaEl
 *  @param {HTMLElement} tableWrapEl
 *  @param {HTMLElement} tbodyEl
 *  @param {HTMLElement} emptyEl
 *  @param {string} metaText
 *  @param {string} histogramMessage
 *  @param {string} amplitudesMessage */
export function renderIdlePanels(
  histogramEl,
  histogramMetaEl,
  tableWrapEl,
  tbodyEl,
  emptyEl,
  metaText,
  histogramMessage,
  amplitudesMessage,
) {
  histogramMetaEl.textContent = metaText;
  const p = document.createElement('p');
  p.className = 'empty-note';
  p.textContent = histogramMessage;
  histogramEl.replaceChildren(p);

  tableWrapEl.hidden = true;
  tbodyEl.replaceChildren();
  emptyEl.textContent = amplitudesMessage;
  emptyEl.hidden = false;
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
 *  @param {HTMLElement} tableWrapEl @param {HTMLElement} tbodyEl @param {HTMLElement} emptyEl @param {RunResult} result */
export function renderAmplitudeTable(tableWrapEl, tbodyEl, emptyEl, result) {
  if (result.top.length === 0) {
    tableWrapEl.hidden = true;
    tbodyEl.replaceChildren();
    emptyEl.textContent = 'No amplitudes to display.';
    emptyEl.hidden = false;
    return;
  }

  tableWrapEl.hidden = false;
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
 *  @param {number | undefined} seed */
export function renderCounts(sectionEl, metaEl, bodyEl, result, shots, seed) {
  if (shots <= 0) {
    sectionEl.hidden = true;
    bodyEl.replaceChildren();
    return;
  }

  sectionEl.hidden = false;
  metaEl.textContent = seed === undefined
    ? `${shots.toLocaleString()} shots · random seed`
    : `${shots.toLocaleString()} shots · seed ${seed}`;

  if (result.counts === null) {
    const note = document.createElement('p');
    note.className = 'empty-note';
    note.textContent = `Requested ${shots.toLocaleString()} shots, `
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
