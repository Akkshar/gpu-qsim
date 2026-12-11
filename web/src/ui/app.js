// @ts-check

import { createEngine } from '../engine/api.js';
import { EXAMPLES } from './examples.js';
import {
  renderAmplitudeTable,
  renderCounts,
  renderError,
  renderHistogram,
  renderLineNumbers,
  renderTelemetry,
} from './render.js';

/** @param {string} id @returns {HTMLElement} */
function byId(id) {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el;
}

/** Move editor selection to the given 1-based line and column.
 *  @param {HTMLTextAreaElement} textarea @param {number} line @param {number} col */
function jumpToLine(textarea, line, col) {
  const lines = textarea.value.split('\n');
  const clampedLine = Math.max(1, Math.min(line, lines.length));
  let offset = 0;
  for (let i = 0; i < clampedLine - 1; i++) offset += lines[i].length + 1;
  const lineLen = lines[clampedLine - 1].length;
  const start = offset + Math.max(0, Math.min(col - 1, lineLen));
  const end = offset + lineLen;
  textarea.focus();
  textarea.setSelectionRange(start, end);
}

/** Parse a non-negative integer input field.
 *  @param {HTMLInputElement} input @param {number} fallback @param {string} name
 *  @returns {{ value: number, error: string | null }} */
function readIntInput(input, fallback, name) {
  const raw = input.value.trim();
  if (raw === '') return { value: fallback, error: null };
  const n = Number(raw);
  if (!Number.isInteger(n)) return { value: fallback, error: `${name} must be an integer.` };
  return { value: n, error: null };
}

async function main() {
  const cpuNoticeEl = byId('cpu-notice');
  const cpuMaxQubitsEl = byId('cpu-max-qubits');
  const backendBadgeEl = byId('backend-badge');
  const exampleSelect = /** @type {HTMLSelectElement} */ (byId('example-select'));
  const exampleDescEl = byId('example-description');
  const runBtn = /** @type {HTMLButtonElement} */ (byId('run-btn'));
  const shotsInput = /** @type {HTMLInputElement} */ (byId('shots-input'));
  const seedInput = /** @type {HTMLInputElement} */ (byId('seed-input'));
  const editorEl = /** @type {HTMLTextAreaElement} */ (byId('qasm-editor'));
  const lineNumbersEl = byId('line-numbers');
  const errorPanelEl = byId('error-panel');
  const telemetryEl = byId('telemetry');
  const histogramMetaEl = byId('histogram-meta');
  const histogramEl = byId('histogram');
  const countsSectionEl = byId('counts-section');
  const countsMetaEl = byId('counts-meta');
  const countsBodyEl = byId('counts-body');
  const amplitudesTbodyEl = byId('amplitudes-tbody');
  const amplitudesEmptyEl = byId('amplitudes-empty');

  const engine = await createEngine();
  window.addEventListener('pagehide', () => engine.dispose());

  // Surface backend info and WebGPU fallback notice.
  backendBadgeEl.textContent = engine.info.backend === 'webgpu' ? 'WebGPU' : 'CPU fallback';
  backendBadgeEl.classList.toggle('is-webgpu', engine.info.backend === 'webgpu');
  if (engine.info.backend === 'cpu') {
    cpuMaxQubitsEl.textContent = String(engine.info.maxQubits);
    cpuNoticeEl.hidden = false;
  } else {
    cpuNoticeEl.hidden = true;
  }

  // Populate example circuits.
  for (const ex of EXAMPLES) {
    const opt = document.createElement('option');
    opt.value = ex.id;
    opt.textContent = ex.label;
    exampleSelect.appendChild(opt);
  }

  let activeErrorLine = /** @type {number | null} */ (null);
  let running = false;

  const syncLineNumbers = () => {
    renderLineNumbers(lineNumbersEl, editorEl.value, activeErrorLine);
    lineNumbersEl.scrollTop = editorEl.scrollTop;
  };

  /** @param {string} id */
  const loadExample = (id) => {
    const ex = EXAMPLES.find((item) => item.id === id) ?? EXAMPLES[0];
    exampleSelect.value = ex.id;
    exampleDescEl.textContent = ex.description;
    editorEl.value = ex.qasm;
    activeErrorLine = null;
    renderError(errorPanelEl, null, editorEl.value);
    syncLineNumbers();
  };

  const runCurrent = async () => {
    if (running) return;

    const shotsParsed = readIntInput(shotsInput, 0, 'Shots');
    if (shotsParsed.error || shotsParsed.value < 0) {
      activeErrorLine = null;
      syncLineNumbers();
      renderError(
        errorPanelEl,
        { message: shotsParsed.error ?? 'Shots must be 0 or greater.' },
        editorEl.value,
      );
      return;
    }

    const seedParsed = readIntInput(seedInput, 7, 'Seed');
    if (seedParsed.error) {
      activeErrorLine = null;
      syncLineNumbers();
      renderError(errorPanelEl, { message: seedParsed.error }, editorEl.value);
      return;
    }

    const source = editorEl.value;
    const parsed = engine.parse(source);
    if (!parsed.circuit || parsed.errors.length > 0) {
      const firstError = parsed.errors[0] ?? { line: 1, col: 1, message: 'Failed to parse QASM.' };
      activeErrorLine = firstError.line;
      syncLineNumbers();
      renderError(errorPanelEl, firstError, source, (l, c) => jumpToLine(editorEl, l, c));
      return;
    }

    activeErrorLine = null;
    syncLineNumbers();
    renderError(errorPanelEl, null, source);

    running = true;
    runBtn.disabled = true;
    runBtn.textContent = 'Running…';

    try {
      const shots = shotsParsed.value;
      const seed = seedParsed.value;
      const opts = shots > 0 ? { shots, seed } : {};
      const result = await engine.run(parsed.circuit, opts);
      renderTelemetry(telemetryEl, engine.info, parsed.circuit, result);
      renderHistogram(histogramEl, histogramMetaEl, result);
      renderCounts(countsSectionEl, countsMetaEl, countsBodyEl, result, shots, seed);
      renderAmplitudeTable(amplitudesTbodyEl, amplitudesEmptyEl, result);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      renderError(errorPanelEl, { message }, source);
      renderTelemetry(telemetryEl, engine.info, parsed.circuit, null);
    } finally {
      running = false;
      runBtn.disabled = false;
      runBtn.textContent = 'Run circuit';
    }
  };

  exampleSelect.addEventListener('change', () => {
    loadExample(exampleSelect.value);
    void runCurrent();
  });

  editorEl.addEventListener('input', () => {
    if (activeErrorLine !== null) {
      activeErrorLine = null;
      renderError(errorPanelEl, null, editorEl.value);
    }
    syncLineNumbers();
  });

  editorEl.addEventListener('scroll', () => {
    lineNumbersEl.scrollTop = editorEl.scrollTop;
  });

  editorEl.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      void runCurrent();
    }
  });

  runBtn.addEventListener('click', () => {
    void runCurrent();
  });

  renderTelemetry(telemetryEl, engine.info, null, null);
  loadExample(EXAMPLES[0].id);
  await runCurrent();
}

main().catch((err) => {
  const errorPanel = document.getElementById('error-panel');
  if (errorPanel) {
    errorPanel.hidden = false;
    errorPanel.textContent = err instanceof Error ? err.message : String(err);
  }
});
