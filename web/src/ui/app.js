// @ts-check

import { createEngine } from '../engine/api.js';
import {
  BENCHMARK_QUBIT_SIZES,
  MAX_READBACK_QUBITS,
  generateBenchmarkQasm,
  lookupCudaBenchmark,
} from './benchmarks.js';
import { EXAMPLES } from './examples.js';
import {
  renderAmplitudeTable,
  renderBenchmarkOnlyNotice,
  renderCounts,
  renderCudaComparison,
  renderError,
  renderHistogram,
  renderLineNumbers,
  renderTelemetry,
} from './render.js';

/** @typedef {import('./benchmarks.js').BenchmarkFamily} BenchmarkFamily */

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

/** Human-readable description for a generated benchmark circuit.
 *  @param {BenchmarkFamily} family @param {number} qubits @returns {string} */
function benchmarkDescription(family, qubits) {
  const base = family === 'ghz'
    ? `${qubits}-qubit GHZ state: equal 50% probability on |${'0'.repeat(Math.min(qubits, 8))}${qubits > 8 ? '…' : ''}⟩ and |${'1'.repeat(Math.min(qubits, 8))}${qubits > 8 ? '…' : ''}⟩.`
    : `${qubits}-qubit QFT of |0…0⟩: uniform magnitude across all 2^${qubits} basis states.`;
  return qubits > MAX_READBACK_QUBITS
    ? `${base} Above ${MAX_READBACK_QUBITS} qubits: runs with readback: false (timings only).`
    : base;
}

async function main() {
  const cpuNoticeEl = byId('cpu-notice');
  const cpuMaxQubitsEl = byId('cpu-max-qubits');
  const cpuNoticeReasonEl = byId('cpu-notice-reason');
  const backendBadgeEl = byId('backend-badge');
  const exampleSelect = /** @type {HTMLSelectElement} */ (byId('example-select'));
  const exampleDescEl = byId('example-description');
  const genGhzBtn = /** @type {HTMLButtonElement} */ (byId('gen-ghz-btn'));
  const genQftBtn = /** @type {HTMLButtonElement} */ (byId('gen-qft-btn'));
  const qubitSlider = /** @type {HTMLInputElement} */ (byId('qubit-slider'));
  const qubitValueEl = byId('qubit-value');
  const readbackPillEl = byId('readback-pill');
  const cudaPresetsEl = byId('cuda-presets');
  const runBtn = /** @type {HTMLButtonElement} */ (byId('run-btn'));
  const shotsInput = /** @type {HTMLInputElement} */ (byId('shots-input'));
  const seedInput = /** @type {HTMLInputElement} */ (byId('seed-input'));
  const editorEl = /** @type {HTMLTextAreaElement} */ (byId('qasm-editor'));
  const lineNumbersEl = byId('line-numbers');
  const errorPanelEl = byId('error-panel');
  const telemetryEl = byId('telemetry');
  const cudaComparisonEl = byId('cuda-comparison');
  const benchmarkOnlyPanelEl = byId('benchmark-only-panel');
  const benchmarkOnlyMetaEl = byId('benchmark-only-meta');
  const benchmarkOnlyTextEl = byId('benchmark-only-text');
  const histogramSectionEl = byId('histogram-section');
  const histogramMetaEl = byId('histogram-meta');
  const histogramEl = byId('histogram');
  const countsSectionEl = byId('counts-section');
  const countsMetaEl = byId('counts-meta');
  const countsBodyEl = byId('counts-body');
  const amplitudesSectionEl = byId('amplitudes-section');
  const amplitudesTbodyEl = byId('amplitudes-tbody');
  const amplitudesEmptyEl = byId('amplitudes-empty');

  const urlParams = new URLSearchParams(window.location.search);
  const forceCpu = urlParams.has('cpu')
    && urlParams.get('cpu') !== '0'
    && urlParams.get('cpu') !== 'false';
  const engine = forceCpu ? await createEngine({ prefer: 'cpu' }) : await createEngine();
  window.addEventListener('pagehide', () => engine.dispose());

  // Surface backend info and WebGPU fallback notice.
  const isWebGpu = engine.info.backend === 'webgpu';
  backendBadgeEl.textContent = isWebGpu ? 'WebGPU' : (forceCpu ? 'CPU (?cpu)' : 'CPU fallback');
  backendBadgeEl.classList.toggle('is-webgpu', isWebGpu);
  if (!isWebGpu) {
    cpuMaxQubitsEl.textContent = String(engine.info.maxQubits);
    cpuNoticeReasonEl.textContent = forceCpu
      ? 'Forced onto the CPU fallback via ?cpu.'
      : 'WebGPU is not active in this build or browser.';
    cpuNoticeEl.hidden = false;
  } else {
    cpuNoticeEl.hidden = true;
  }

  // Populate circuit selector with static examples and generated benchmarks.
  const examplesGroup = document.createElement('optgroup');
  examplesGroup.label = 'Examples';
  for (const ex of EXAMPLES) {
    const opt = document.createElement('option');
    opt.value = ex.id;
    opt.textContent = ex.label;
    examplesGroup.appendChild(opt);
  }
  const benchGroup = document.createElement('optgroup');
  benchGroup.label = 'Generated benchmarks';
  for (const [id, label] of [
    ['gen:ghz', `GHZ state (generated, 2–${engine.info.maxQubits} qubits)`],
    ['gen:qft', `QFT on |0…0⟩ (generated, 2–${engine.info.maxQubits} qubits)`],
  ]) {
    const opt = document.createElement('option');
    opt.value = id;
    opt.textContent = label;
    benchGroup.appendChild(opt);
  }
  exampleSelect.append(examplesGroup, benchGroup);

  // Configure qubit-count slider and quick-jump CUDA M4 size chips.
  const initialQubits = Math.min(8, engine.info.maxQubits);
  qubitSlider.min = '2';
  qubitSlider.max = String(engine.info.maxQubits);
  qubitSlider.value = String(initialQubits);

  const availableSizes = BENCHMARK_QUBIT_SIZES.filter((q) => q <= engine.info.maxQubits);
  /** @type {HTMLButtonElement[]} */
  const presetButtons = [];
  for (const q of availableSizes) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'chip-btn';
    btn.dataset.qubits = String(q);
    btn.textContent = `${q}q`;
    cudaPresetsEl.appendChild(btn);
    presetButtons.push(btn);
  }
  if (availableSizes.length === 0) {
    const none = document.createElement('span');
    none.className = 'hint';
    none.textContent = 'None within maxQubits';
    cudaPresetsEl.appendChild(none);
  }

  let activeErrorLine = /** @type {number | null} */ (null);
  let activeBenchmark = /** @type {{ family: BenchmarkFamily, qubits: number } | null} */ (null);
  let running = false;
  let rerunPending = false;

  const syncLineNumbers = () => {
    renderLineNumbers(lineNumbersEl, editorEl.value, activeErrorLine);
    lineNumbersEl.scrollTop = editorEl.scrollTop;
  };

  const syncBenchmarkControls = () => {
    const q = Number(qubitSlider.value);
    qubitValueEl.textContent = `${q}q`;
    readbackPillEl.hidden = q <= MAX_READBACK_QUBITS;

    const activeFamily = activeBenchmark?.family ?? null;
    genGhzBtn.classList.toggle('is-active', activeFamily === 'ghz');
    genGhzBtn.setAttribute('aria-pressed', String(activeFamily === 'ghz'));
    genQftBtn.classList.toggle('is-active', activeFamily === 'qft');
    genQftBtn.setAttribute('aria-pressed', String(activeFamily === 'qft'));

    for (const btn of presetButtons) {
      const btnQ = Number(btn.dataset.qubits);
      btn.classList.toggle('is-active', activeBenchmark !== null && btnQ === activeBenchmark.qubits);
    }
  };

  /** @param {string} id */
  const loadExample = (id) => {
    if (id === 'gen:ghz' || id === 'gen:qft') {
      const family = /** @type {BenchmarkFamily} */ (id.slice(4));
      loadBenchmark(family, Number(qubitSlider.value));
      return;
    }
    const ex = EXAMPLES.find((item) => item.id === id) ?? EXAMPLES[0];
    activeBenchmark = null;
    exampleSelect.value = ex.id;
    exampleDescEl.textContent = ex.description;
    editorEl.value = ex.qasm;
    activeErrorLine = null;
    renderError(errorPanelEl, null, editorEl.value);
    syncLineNumbers();
    syncBenchmarkControls();
  };

  /** @param {BenchmarkFamily} family @param {number} qubits */
  const loadBenchmark = (family, qubits) => {
    const clamped = Math.max(2, Math.min(engine.info.maxQubits, qubits));
    qubitSlider.value = String(clamped);
    activeBenchmark = { family, qubits: clamped };
    exampleSelect.value = `gen:${family}`;
    exampleDescEl.textContent = benchmarkDescription(family, clamped);
    editorEl.value = generateBenchmarkQasm(family, clamped);
    activeErrorLine = null;
    renderError(errorPanelEl, null, editorEl.value);
    syncLineNumbers();
    syncBenchmarkControls();
  };

  const runCurrent = async () => {
    if (running) {
      rerunPending = true;
      return;
    }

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
      const n = parsed.circuit.numQubits;
      const benchmarkMode = n > MAX_READBACK_QUBITS;
      const requestedShots = shotsParsed.value;
      const effectiveShots = benchmarkMode ? 0 : requestedShots;
      const seed = seedParsed.value;
      const opts = benchmarkMode
        ? { readback: false }
        : (effectiveShots > 0 ? { shots: effectiveShots, seed } : {});

      const result = await engine.run(parsed.circuit, opts);
      const cudaMatch = activeBenchmark && activeBenchmark.qubits === n
        ? lookupCudaBenchmark(activeBenchmark.family, n)
        : null;

      renderTelemetry(telemetryEl, engine.info, parsed.circuit, result);
      renderCudaComparison(cudaComparisonEl, engine.info, cudaMatch, result);
      renderBenchmarkOnlyNotice(
        benchmarkOnlyPanelEl,
        benchmarkOnlyMetaEl,
        benchmarkOnlyTextEl,
        result,
        requestedShots,
      );

      const hasReadback = result.probabilities !== null;
      histogramSectionEl.hidden = !hasReadback;
      amplitudesSectionEl.hidden = !hasReadback;
      if (hasReadback) {
        renderHistogram(histogramEl, histogramMetaEl, result);
        renderCounts(countsSectionEl, countsMetaEl, countsBodyEl, result, effectiveShots, seed);
        renderAmplitudeTable(amplitudesTbodyEl, amplitudesEmptyEl, result);
      } else {
        renderCounts(countsSectionEl, countsMetaEl, countsBodyEl, result, 0, seed);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      renderError(errorPanelEl, { message }, source);
      renderTelemetry(telemetryEl, engine.info, parsed.circuit, null);
      renderCudaComparison(cudaComparisonEl, engine.info, null, null);
      renderBenchmarkOnlyNotice(benchmarkOnlyPanelEl, benchmarkOnlyMetaEl, benchmarkOnlyTextEl, null, 0);
    } finally {
      running = false;
      runBtn.disabled = false;
      runBtn.textContent = 'Run circuit';
      if (rerunPending) {
        rerunPending = false;
        void runCurrent();
      }
    }
  };

  exampleSelect.addEventListener('change', () => {
    loadExample(exampleSelect.value);
    void runCurrent();
  });

  genGhzBtn.addEventListener('click', () => {
    loadBenchmark('ghz', Number(qubitSlider.value));
    void runCurrent();
  });

  genQftBtn.addEventListener('click', () => {
    loadBenchmark('qft', Number(qubitSlider.value));
    void runCurrent();
  });

  qubitSlider.addEventListener('input', () => {
    const family = activeBenchmark?.family ?? 'ghz';
    loadBenchmark(family, Number(qubitSlider.value));
  });

  qubitSlider.addEventListener('change', () => {
    const family = activeBenchmark?.family ?? 'ghz';
    loadBenchmark(family, Number(qubitSlider.value));
    void runCurrent();
  });

  for (const btn of presetButtons) {
    btn.addEventListener('click', () => {
      const family = activeBenchmark?.family ?? 'ghz';
      loadBenchmark(family, Number(btn.dataset.qubits));
      void runCurrent();
    });
  }

  editorEl.addEventListener('input', () => {
    if (activeBenchmark !== null) {
      activeBenchmark = null;
      exampleDescEl.textContent = 'Custom OpenQASM 2.0 circuit (edited).';
      syncBenchmarkControls();
    }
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
  syncBenchmarkControls();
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
