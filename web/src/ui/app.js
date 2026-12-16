// @ts-check

import { createEngine, DeviceLostError } from '../engine/api.js';
import {
  BENCHMARK_QUBIT_SIZES,
  generateBenchmarkQasm,
  lookupCudaBenchmark,
} from './benchmarks.js';
import { EXAMPLES } from './examples.js';
import {
  formatByteSize,
  renderAmplitudeTable,
  renderBenchmarkOnlyNotice,
  renderCounts,
  renderCudaComparison,
  renderError,
  renderHistogram,
  renderIdlePanels,
  renderLineNumbers,
  renderTelemetry,
} from './render.js';

/** @typedef {import('./benchmarks.js').BenchmarkFamily} BenchmarkFamily */
/** @typedef {import('../engine/api.js').Engine} Engine */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */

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

/** Read a numeric `<input>` without swallowing invalid or out-of-range values.
 *  @param {HTMLInputElement} input
 *  @returns {{ provided: boolean, value: number | undefined }} */
function readNumericInput(input) {
  if (input.validity.badInput) return { provided: true, value: NaN };
  const raw = input.value.trim();
  if (raw === '') return { provided: false, value: undefined };
  return { provided: true, value: Number(raw) };
}

/** Sum declared `qreg` sizes in QASM source so opt-in >defaultMaxQubits requests can be confirmed.
 *  @param {string} source @returns {number | null} */
function estimateDeclaredQubits(source) {
  const stripped = source.replace(/\/\/[^\n]*/g, '');
  let total = 0;
  let found = false;
  for (const stmt of stripped.split(';')) {
    const match = /^\s*qreg\s+[A-Za-z_][A-Za-z0-9_]*\s*\[\s*(\d+)\s*\]\s*$/.exec(stmt);
    if (!match) continue;
    const size = Number.parseInt(match[1], 10);
    if (!Number.isFinite(size) || size < 1) return null;
    total += size;
    found = true;
  }
  return found ? total : null;
}

/** Whether `info` allows opting in above `defaultMaxQubits`.
 *  @param {EngineInfo} info @returns {boolean} */
function canOptIn(info) {
  return info.optInMaxQubits > info.defaultMaxQubits;
}

/** Opt-in `maxQubits` argument for `createEngine()` covering `qubits`.
 *  @param {number} qubits @returns {number} */
function optInCapFor(qubits) {
  return [26, 28].find((cap) => qubits <= cap) ?? 28;
}

/** Human-readable description for a generated benchmark circuit.
 *  @param {BenchmarkFamily} family @param {number} qubits @param {EngineInfo} info @returns {string} */
function benchmarkDescription(family, qubits, info) {
  const base = family === 'ghz'
    ? `${qubits}-qubit GHZ state: equal 50% probability on |${'0'.repeat(Math.min(qubits, 8))}${qubits > 8 ? '…' : ''}⟩ and |${'1'.repeat(Math.min(qubits, 8))}${qubits > 8 ? '…' : ''}⟩.`
    : `${qubits}-qubit QFT of |0…0⟩: uniform magnitude across all 2^${qubits} basis states.`;
  if (qubits > info.maxQubits && qubits <= info.optInMaxQubits) {
    return `${base} Needs ${formatByteSize(info.stateBytes(qubits))} GPU memory confirmation to run.`;
  }
  return qubits > info.maxTopQubits
    ? `${base} Above ${info.maxTopQubits} qubits: timings only (top-state limit: ${info.maxTopQubits}q).`
    : base;
}

/** @param {unknown} err @returns {boolean} */
function isDeviceLostError(err) {
  return err instanceof DeviceLostError || (err instanceof Error && err.name === 'DeviceLostError');
}

/** @param {unknown} err @returns {boolean} */
function isAbortError(err) {
  return err instanceof Error && err.name === 'AbortError';
}

async function main() {
  const cpuNoticeEl = byId('cpu-notice');
  const cpuMaxQubitsEl = byId('cpu-max-qubits');
  const cpuNoticeReasonEl = byId('cpu-notice-reason');
  const deviceLostNoticeEl = byId('device-lost-notice');
  const deviceLostTextEl = byId('device-lost-text');
  const restartEngineBtn = /** @type {HTMLButtonElement} */ (byId('restart-engine-btn'));
  const backendBadgeEl = byId('backend-badge');
  const exampleSelect = /** @type {HTMLSelectElement} */ (byId('example-select'));
  const exampleDescEl = byId('example-description');
  const genGhzBtn = /** @type {HTMLButtonElement} */ (byId('gen-ghz-btn'));
  const genQftBtn = /** @type {HTMLButtonElement} */ (byId('gen-qft-btn'));
  const qubitSlider = /** @type {HTMLInputElement} */ (byId('qubit-slider'));
  const qubitValueEl = byId('qubit-value');
  const readbackPillEl = byId('readback-pill');
  const cudaPresetsEl = byId('cuda-presets');
  const qubitErrorEl = byId('qubit-error');
  const runBtn = /** @type {HTMLButtonElement} */ (byId('run-btn'));
  const cancelBtn = /** @type {HTMLButtonElement} */ (byId('cancel-btn'));
  const runStatusEl = byId('run-status');
  const shotsInput = /** @type {HTMLInputElement} */ (byId('shots-input'));
  const shotsErrorEl = byId('shots-error');
  const shotsLimitNoteEl = byId('shots-limit-note');
  const seedInput = /** @type {HTMLInputElement} */ (byId('seed-input'));
  const seedErrorEl = byId('seed-error');
  const largeConfirmEl = byId('large-qubit-confirm');
  const confirmTitleEl = byId('confirm-title');
  const confirmBodyEl = byId('confirm-body');
  const confirmLargeBtn = /** @type {HTMLButtonElement} */ (byId('confirm-large-btn'));
  const cancelLargeBtn = /** @type {HTMLButtonElement} */ (byId('cancel-large-btn'));
  const editorShellEl = /** @type {HTMLElement} */ (byId('qasm-editor').parentElement);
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
  const amplitudesTableWrapEl = byId('amplitudes-table-wrap');
  const amplitudesTbodyEl = byId('amplitudes-tbody');
  const amplitudesEmptyEl = byId('amplitudes-empty');

  const urlParams = new URLSearchParams(window.location.search);
  const forceCpu = urlParams.has('cpu')
    && urlParams.get('cpu') !== '0'
    && urlParams.get('cpu') !== 'false';

  /** @param {number} [maxQubits] @returns {Promise<Engine>} */
  const makeEngine = (maxQubits) => {
    /** @type {{ prefer?: 'cpu', maxQubits?: number }} */
    const opts = {};
    if (forceCpu) opts.prefer = 'cpu';
    if (maxQubits !== undefined) opts.maxQubits = maxQubits;
    return createEngine(Object.keys(opts).length > 0 ? opts : undefined);
  };

  let engine = await makeEngine();
  window.addEventListener('pagehide', () => engine.dispose());

  let activeErrorLine = /** @type {number | null} */ (null);
  let activeBenchmark = /** @type {{ family: BenchmarkFamily, qubits: number } | null} */ (null);
  let currentCircuitQubits = /** @type {number | null} */ (null);
  let inFlight = false;
  let activeAbort = /** @type {AbortController | null} */ (null);
  let pendingLargeConfirm = /** @type {{ qubits: number, targetCap: number } | null} */ (null);
  /** @type {HTMLButtonElement[]} */
  let presetButtons = [];

  /** @param {HTMLElement} inputEl @param {HTMLElement} errorEl @param {string | null} message */
  const setFieldError = (inputEl, errorEl, message) => {
    if (!message) {
      errorEl.hidden = true;
      errorEl.textContent = '';
      inputEl.removeAttribute('aria-invalid');
      return;
    }
    errorEl.hidden = false;
    errorEl.textContent = message;
    inputEl.setAttribute('aria-invalid', 'true');
  };

  const clearFieldErrors = () => {
    setFieldError(shotsInput, shotsErrorEl, null);
    setFieldError(seedInput, seedErrorEl, null);
    setFieldError(qubitSlider, qubitErrorEl, null);
    editorShellEl.classList.remove('is-error');
    editorEl.removeAttribute('aria-invalid');
  };

  /** @param {string | null} message */
  const setRunStatus = (message) => {
    if (!message) {
      runStatusEl.hidden = true;
      runStatusEl.textContent = '';
      return;
    }
    runStatusEl.hidden = false;
    runStatusEl.textContent = message;
  };

  const clearLargeQubitConfirm = () => {
    pendingLargeConfirm = null;
    largeConfirmEl.hidden = true;
    confirmTitleEl.textContent = '';
    confirmBodyEl.textContent = '';
  };

  /** @param {number} qubits */
  const showLargeQubitConfirm = (qubits) => {
    const info = engine.info;
    if (!canOptIn(info) || qubits <= info.maxQubits || qubits > info.optInMaxQubits) return;
    const targetCap = optInCapFor(qubits);
    const effectiveCap = Math.min(targetCap, info.optInMaxQubits);
    const memText = formatByteSize(info.stateBytes(qubits));
    const capText = formatByteSize(info.stateBytes(effectiveCap));
    const capNote = qubits !== effectiveCap
      ? ` and raises the GPU cap to ${effectiveCap} qubits (${capText})`
      : '';

    pendingLargeConfirm = { qubits, targetCap };
    confirmTitleEl.textContent = `Confirm ${qubits}-qubit GPU allocation (${memText})`;
    confirmBodyEl.textContent = `Running ${qubits} qubits needs ${memText} of GPU memory `
      + `(2^${qubits} × 8 B)${capNote}. The browser tab may stall or reset the GPU device.`;
    largeConfirmEl.hidden = false;
  };

  const syncLineNumbers = () => {
    renderLineNumbers(lineNumbersEl, editorEl.value, activeErrorLine);
    lineNumbersEl.scrollTop = editorEl.scrollTop;
  };

  /** Disable the shots input and show a one-line reason when `numQubits > info.maxSamplingQubits`.
   *  @param {number | null} numQubits */
  const syncShotsControl = (numQubits) => {
    if (numQubits !== null) currentCircuitQubits = numQubits;
    const n = currentCircuitQubits;
    const overLimit = n !== null && n > engine.info.maxSamplingQubits;
    shotsInput.disabled = overLimit;
    if (!overLimit) {
      shotsLimitNoteEl.hidden = true;
      shotsLimitNoteEl.textContent = '';
      shotsInput.removeAttribute('title');
      return;
    }
    const raw = shotsInput.value.trim();
    const parsedVal = raw === '' ? 0 : Number(raw);
    const hasPendingShots = Number.isInteger(parsedVal) && parsedVal > 0;
    const reason = hasPendingShots
      ? `Sampling limited to ${engine.info.maxSamplingQubits} qubits (${n}q circuit; ${parsedVal.toLocaleString()} shots will not run).`
      : `Sampling limited to ${engine.info.maxSamplingQubits} qubits (${n}q circuit).`;
    shotsLimitNoteEl.textContent = reason;
    shotsLimitNoteEl.hidden = false;
    shotsInput.title = reason;
  };

  const syncBenchmarkControls = () => {
    const q = Number(qubitSlider.value);
    const info = engine.info;
    qubitValueEl.textContent = `${q}q`;
    if (q > info.maxQubits && q <= info.optInMaxQubits) {
      readbackPillEl.textContent = `confirm needed (${formatByteSize(info.stateBytes(q))})`;
      readbackPillEl.hidden = false;
    } else {
      readbackPillEl.textContent = `timings only (>${info.maxTopQubits}q)`;
      readbackPillEl.hidden = q <= info.maxTopQubits;
    }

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

  /** @param {boolean} running */
  const setFlightState = (running) => {
    inFlight = running;
    runBtn.disabled = running || engine.info.lost;
    runBtn.textContent = running ? 'Running…' : 'Run circuit';
    cancelBtn.disabled = !running;
    cancelBtn.textContent = 'Cancel';
    exampleSelect.disabled = running;
    genGhzBtn.disabled = running;
    genQftBtn.disabled = running;
    qubitSlider.disabled = running;
    for (const btn of presetButtons) btn.disabled = running;
    confirmLargeBtn.disabled = running;
    cancelLargeBtn.disabled = running;
  };

  /** @param {string} detailMessage */
  const handleDeviceLost = (detailMessage) => {
    clearLargeQubitConfirm();
    clearFieldErrors();
    setRunStatus(null);
    activeErrorLine = null;
    syncLineNumbers();
    renderError(errorPanelEl, null, editorEl.value);

    backendBadgeEl.textContent = 'WebGPU (lost)';
    backendBadgeEl.classList.remove('is-webgpu');
    backendBadgeEl.classList.add('is-lost');

    const summary = /^The WebGPU device was lost/i.test(detailMessage)
      ? detailMessage.replace(/;\s*create a new engine/i, '')
      : `WebGPU device lost: ${detailMessage}`;
    deviceLostTextEl.textContent = `${summary}. Click "Restart engine" to create a fresh GPU device.`;
    deviceLostNoticeEl.hidden = false;

    runBtn.disabled = true;
    cancelBtn.disabled = true;

    renderTelemetry(telemetryEl, engine.info, null, null);
    renderCudaComparison(cudaComparisonEl, engine.info, null, null);
    renderBenchmarkOnlyNotice(
      benchmarkOnlyPanelEl,
      benchmarkOnlyMetaEl,
      benchmarkOnlyTextEl,
      engine.info,
      null,
      0,
    );
    countsSectionEl.hidden = true;
    histogramSectionEl.hidden = false;
    amplitudesSectionEl.hidden = false;
    renderIdlePanels(
      histogramEl,
      histogramMetaEl,
      amplitudesTableWrapEl,
      amplitudesTbodyEl,
      amplitudesEmptyEl,
      'Device lost',
      'WebGPU device was lost. Click "Restart engine" above to create a fresh engine.',
      'No amplitudes — click "Restart engine" to continue.',
    );
  };

  /** Populate circuit selector, slider, and presets from `engine.info`.
   *  @param {Engine} nextEngine @param {boolean} [keepQubits] */
  const bindEngine = (nextEngine, keepQubits = false) => {
    engine = nextEngine;
    const info = engine.info;
    const isWebGpu = info.backend === 'webgpu';

    backendBadgeEl.textContent = isWebGpu ? 'WebGPU' : (forceCpu ? 'CPU (?cpu)' : 'CPU fallback');
    backendBadgeEl.classList.toggle('is-webgpu', isWebGpu);
    backendBadgeEl.classList.remove('is-lost');
    deviceLostNoticeEl.hidden = true;
    deviceLostTextEl.textContent = '';

    if (!isWebGpu) {
      cpuMaxQubitsEl.textContent = String(info.maxQubits);
      cpuNoticeReasonEl.textContent = forceCpu
        ? 'Forced onto the CPU fallback via ?cpu.'
        : 'WebGPU is not active in this build or browser.';
      cpuNoticeEl.hidden = false;
    } else {
      cpuNoticeEl.hidden = true;
    }

    const sliderMax = canOptIn(info) ? info.optInMaxQubits : info.maxQubits;
    const prevSelection = exampleSelect.value;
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
      ['gen:ghz', `GHZ state (generated, 2–${sliderMax} qubits)`],
      ['gen:qft', `QFT on |0…0⟩ (generated, 2–${sliderMax} qubits)`],
    ]) {
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = label;
      benchGroup.appendChild(opt);
    }
    exampleSelect.replaceChildren(examplesGroup, benchGroup);
    if (prevSelection) exampleSelect.value = prevSelection;

    const currentSlider = keepQubits ? Number(qubitSlider.value) : Math.min(8, sliderMax);
    qubitSlider.min = '2';
    qubitSlider.max = String(sliderMax);
    qubitSlider.value = String(Math.max(2, Math.min(sliderMax, currentSlider || 2)));

    const availableSizes = BENCHMARK_QUBIT_SIZES.filter((q) => q <= sliderMax);
    presetButtons = [];
    const chipFrag = document.createDocumentFragment();
    for (const q of availableSizes) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip-btn';
      btn.dataset.qubits = String(q);
      btn.textContent = `${q}q`;
      btn.addEventListener('click', () => {
        if (inFlight) return;
        const family = activeBenchmark?.family ?? 'ghz';
        loadBenchmark(family, Number(btn.dataset.qubits));
        void runCurrent();
      });
      chipFrag.appendChild(btn);
      presetButtons.push(btn);
    }
    if (availableSizes.length === 0) {
      const none = document.createElement('span');
      none.className = 'hint';
      none.textContent = 'None within maxQubits';
      chipFrag.appendChild(none);
    }
    cudaPresetsEl.replaceChildren(chipFrag);

    runBtn.disabled = info.lost;
    cancelBtn.disabled = true;
    renderTelemetry(telemetryEl, info, null, null);
    syncBenchmarkControls();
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
    clearLargeQubitConfirm();
    clearFieldErrors();
    setRunStatus(null);
    exampleSelect.value = ex.id;
    exampleDescEl.textContent = ex.description;
    editorEl.value = ex.qasm;
    activeErrorLine = null;
    renderError(errorPanelEl, null, editorEl.value);
    syncLineNumbers();
    syncBenchmarkControls();
    const parsed = engine.parse(editorEl.value);
    syncShotsControl(parsed.circuit?.numQubits ?? estimateDeclaredQubits(editorEl.value));
  };

  /** @param {BenchmarkFamily} family @param {number} qubits */
  const loadBenchmark = (family, qubits) => {
    const maxAllowed = canOptIn(engine.info) ? engine.info.optInMaxQubits : engine.info.maxQubits;
    const clamped = Math.max(2, Math.min(maxAllowed, qubits));
    qubitSlider.value = String(clamped);
    activeBenchmark = { family, qubits: clamped };
    clearLargeQubitConfirm();
    clearFieldErrors();
    setRunStatus(null);
    exampleSelect.value = `gen:${family}`;
    exampleDescEl.textContent = benchmarkDescription(family, clamped, engine.info);
    editorEl.value = generateBenchmarkQasm(family, clamped);
    activeErrorLine = null;
    renderError(errorPanelEl, null, editorEl.value);
    syncLineNumbers();
    syncBenchmarkControls();
    syncShotsControl(clamped);
  };

  const runCurrent = async () => {
    if (inFlight) return;
    if (engine.info.lost) {
      handleDeviceLost('the GPU device is no longer active');
      return;
    }

    clearFieldErrors();
    clearLargeQubitConfirm();
    setRunStatus(null);

    const source = editorEl.value;
    const parsed = engine.parse(source);
    if (!parsed.circuit || parsed.errors.length > 0) {
      const firstError = parsed.errors[0] ?? { line: 1, col: 1, message: 'Failed to parse QASM.' };
      if (canOptIn(engine.info) && firstError.message.includes('brings the total past the limit of')) {
        const requestedQubits = activeBenchmark?.qubits ?? estimateDeclaredQubits(source);
        if (
          requestedQubits !== null
          && requestedQubits > engine.info.maxQubits
          && requestedQubits <= engine.info.optInMaxQubits
        ) {
          activeErrorLine = null;
          syncLineNumbers();
          renderError(errorPanelEl, null, source);
          showLargeQubitConfirm(requestedQubits);
          return;
        }
      }
      activeErrorLine = firstError.line;
      syncLineNumbers();
      editorShellEl.classList.add('is-error');
      editorEl.setAttribute('aria-invalid', 'true');
      renderError(errorPanelEl, firstError, source, (l, c) => jumpToLine(editorEl, l, c));
      return;
    }

    const n = parsed.circuit.numQubits;
    syncShotsControl(n);

    if (canOptIn(engine.info) && n > engine.info.maxQubits && n <= engine.info.optInMaxQubits) {
      showLargeQubitConfirm(n);
      return;
    }

    const samplingAllowed = n <= engine.info.maxSamplingQubits;
    const shotsField = samplingAllowed
      ? readNumericInput(shotsInput)
      : { provided: false, value: undefined };
    const seedField = samplingAllowed
      ? readNumericInput(seedInput)
      : { provided: false, value: undefined };
    const rawShots = readNumericInput(shotsInput);
    const requestedShots = rawShots.provided && Number.isInteger(rawShots.value) && (rawShots.value ?? 0) > 0
      ? /** @type {number} */ (rawShots.value)
      : 0;

    activeErrorLine = null;
    syncLineNumbers();
    renderError(errorPanelEl, null, source);

    const controller = new AbortController();
    activeAbort = controller;
    setFlightState(true);

    try {
      const readback = n <= engine.info.maxTopQubits;
      /** @type {{ shots?: number, seed?: number, readback: boolean, signal: AbortSignal }} */
      const opts = { readback, signal: controller.signal };
      if (shotsField.provided) opts.shots = shotsField.value;
      if (seedField.provided) opts.seed = seedField.value;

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
        engine.info,
        result,
        requestedShots,
      );

      const hasTop = result.top.length > 0;
      histogramSectionEl.hidden = !hasTop;
      amplitudesSectionEl.hidden = !hasTop;
      if (hasTop) {
        renderHistogram(histogramEl, histogramMetaEl, result);
        renderAmplitudeTable(amplitudesTableWrapEl, amplitudesTbodyEl, amplitudesEmptyEl, result);
      }
      const effectiveShots = shotsField.provided ? (shotsField.value ?? 0) : 0;
      renderCounts(countsSectionEl, countsMetaEl, countsBodyEl, result, effectiveShots, seedField.value);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);

      if (isDeviceLostError(err) || engine.info.lost) {
        handleDeviceLost(message);
        return;
      }

      if (isAbortError(err)) {
        setRunStatus('Run cancelled.');
        renderTelemetry(telemetryEl, engine.info, parsed.circuit, null);
        renderCudaComparison(cudaComparisonEl, engine.info, null, null);
        renderBenchmarkOnlyNotice(
          benchmarkOnlyPanelEl,
          benchmarkOnlyMetaEl,
          benchmarkOnlyTextEl,
          engine.info,
          null,
          0,
        );
        countsSectionEl.hidden = true;
        histogramSectionEl.hidden = false;
        amplitudesSectionEl.hidden = false;
        renderIdlePanels(
          histogramEl,
          histogramMetaEl,
          amplitudesTableWrapEl,
          amplitudesTbodyEl,
          amplitudesEmptyEl,
          'Cancelled',
          'Run cancelled.',
          'Run cancelled.',
        );
        return;
      }

      if (err instanceof RangeError) {
        if (/^shots\b/i.test(message)) {
          setFieldError(shotsInput, shotsErrorEl, message);
          return;
        }
        if (/^seed\b/i.test(message)) {
          setFieldError(seedInput, seedErrorEl, message);
          return;
        }
        if (/(numQubits|qubits)/i.test(message) && activeBenchmark !== null) {
          setFieldError(qubitSlider, qubitErrorEl, message);
          return;
        }
        renderError(errorPanelEl, { message }, source);
        return;
      }

      renderError(errorPanelEl, { message }, source);
      renderTelemetry(telemetryEl, engine.info, parsed.circuit, null);
      renderCudaComparison(cudaComparisonEl, engine.info, null, null);
      renderBenchmarkOnlyNotice(
        benchmarkOnlyPanelEl,
        benchmarkOnlyMetaEl,
        benchmarkOnlyTextEl,
        engine.info,
        null,
        0,
      );
      countsSectionEl.hidden = true;
      histogramSectionEl.hidden = false;
      amplitudesSectionEl.hidden = false;
      renderIdlePanels(
        histogramEl,
        histogramMetaEl,
        amplitudesTableWrapEl,
        amplitudesTbodyEl,
        amplitudesEmptyEl,
        'Error',
        'Run failed — see the error details in the editor panel.',
        'No amplitudes — run failed.',
      );
    } finally {
      activeAbort = null;
      setFlightState(false);
    }
  };

  confirmLargeBtn.addEventListener('click', async () => {
    if (inFlight || !pendingLargeConfirm) return;
    const { qubits, targetCap } = pendingLargeConfirm;
    setFlightState(true);
    setRunStatus(`Enabling ${Math.min(targetCap, engine.info.optInMaxQubits)}-qubit GPU mode…`);
    try {
      engine.dispose();
      const nextEngine = await makeEngine(targetCap);
      bindEngine(nextEngine, true);
      if (activeBenchmark) {
        exampleDescEl.textContent = benchmarkDescription(
          activeBenchmark.family,
          activeBenchmark.qubits,
          engine.info,
        );
      }
      clearLargeQubitConfirm();
      setRunStatus(null);
      if (engine.info.maxQubits < qubits) {
        renderError(
          errorPanelEl,
          { message: `This engine supports at most ${engine.info.maxQubits} qubits.` },
          editorEl.value,
        );
        return;
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      clearLargeQubitConfirm();
      setRunStatus(null);
      if (isDeviceLostError(err) || engine.info.lost) {
        handleDeviceLost(message);
      } else {
        renderError(errorPanelEl, { message }, editorEl.value);
      }
      return;
    } finally {
      setFlightState(false);
    }
    void runCurrent();
  });

  cancelLargeBtn.addEventListener('click', () => {
    clearLargeQubitConfirm();
  });

  restartEngineBtn.addEventListener('click', async () => {
    if (inFlight) return;
    restartEngineBtn.disabled = true;
    restartEngineBtn.textContent = 'Restarting…';
    try {
      engine.dispose();
      const nextEngine = await makeEngine();
      bindEngine(nextEngine, true);
      clearFieldErrors();
      renderError(errorPanelEl, null, editorEl.value);
      setRunStatus('Engine restarted.');
      if (activeBenchmark) {
        exampleDescEl.textContent = benchmarkDescription(
          activeBenchmark.family,
          activeBenchmark.qubits,
          engine.info,
        );
      }
      const parsed = engine.parse(editorEl.value);
      syncShotsControl(parsed.circuit?.numQubits ?? estimateDeclaredQubits(editorEl.value));
      countsSectionEl.hidden = true;
      histogramSectionEl.hidden = false;
      amplitudesSectionEl.hidden = false;
      renderIdlePanels(
        histogramEl,
        histogramMetaEl,
        amplitudesTableWrapEl,
        amplitudesTbodyEl,
        amplitudesEmptyEl,
        'Ready',
        'Engine restarted. Click Run circuit (or press Ctrl/⌘ + Enter) to simulate.',
        'Run a circuit to inspect the top amplitudes.',
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      deviceLostTextEl.textContent = `Failed to restart engine: ${message}`;
    } finally {
      restartEngineBtn.disabled = false;
      restartEngineBtn.textContent = 'Restart engine';
    }
  });

  exampleSelect.addEventListener('change', () => {
    if (inFlight) return;
    loadExample(exampleSelect.value);
    void runCurrent();
  });

  genGhzBtn.addEventListener('click', () => {
    if (inFlight) return;
    loadBenchmark('ghz', Number(qubitSlider.value));
    void runCurrent();
  });

  genQftBtn.addEventListener('click', () => {
    if (inFlight) return;
    loadBenchmark('qft', Number(qubitSlider.value));
    void runCurrent();
  });

  qubitSlider.addEventListener('input', () => {
    setFieldError(qubitSlider, qubitErrorEl, null);
    if (activeBenchmark !== null) {
      loadBenchmark(activeBenchmark.family, Number(qubitSlider.value));
    } else {
      syncBenchmarkControls();
    }
  });

  qubitSlider.addEventListener('change', () => {
    if (inFlight) return;
    if (activeBenchmark !== null) {
      loadBenchmark(activeBenchmark.family, Number(qubitSlider.value));
      void runCurrent();
    } else {
      syncBenchmarkControls();
    }
  });

  shotsInput.addEventListener('input', () => {
    setFieldError(shotsInput, shotsErrorEl, null);
  });

  seedInput.addEventListener('input', () => {
    setFieldError(seedInput, seedErrorEl, null);
  });

  editorEl.addEventListener('input', () => {
    if (activeBenchmark !== null) {
      activeBenchmark = null;
      exampleDescEl.textContent = 'Custom OpenQASM 2.0 circuit (edited).';
      syncBenchmarkControls();
    }
    clearLargeQubitConfirm();
    if (activeErrorLine !== null) {
      activeErrorLine = null;
      editorShellEl.classList.remove('is-error');
      editorEl.removeAttribute('aria-invalid');
      renderError(errorPanelEl, null, editorEl.value);
    }
    syncLineNumbers();
    const parsed = engine.parse(editorEl.value);
    syncShotsControl(parsed.circuit?.numQubits ?? estimateDeclaredQubits(editorEl.value));
  });

  editorEl.addEventListener('scroll', () => {
    lineNumbersEl.scrollTop = editorEl.scrollTop;
  });

  editorEl.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      if (!inFlight) void runCurrent();
    }
  });

  runBtn.addEventListener('click', () => {
    void runCurrent();
  });

  cancelBtn.addEventListener('click', () => {
    if (!inFlight || !activeAbort) return;
    cancelBtn.disabled = true;
    cancelBtn.textContent = 'Cancelling…';
    activeAbort.abort();
  });

  const checkLostOnResume = () => {
    if (!inFlight && engine.info.lost && deviceLostNoticeEl.hidden) {
      handleDeviceLost('the GPU device was lost');
    }
  };
  window.addEventListener('focus', checkLostOnResume);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) checkLostOnResume();
  });

  bindEngine(engine);
  loadExample(EXAMPLES[0].id);
  renderIdlePanels(
    histogramEl,
    histogramMetaEl,
    amplitudesTableWrapEl,
    amplitudesTbodyEl,
    amplitudesEmptyEl,
    'Idle',
    'Not run yet. Click Run circuit (or press Ctrl/⌘ + Enter) to simulate.',
    'Run a circuit to inspect the top amplitudes.',
  );
}

main().catch((err) => {
  const errorPanel = document.getElementById('error-panel');
  if (errorPanel) {
    errorPanel.hidden = false;
    errorPanel.textContent = err instanceof Error ? err.message : String(err);
  }
});
