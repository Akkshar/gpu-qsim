// @ts-check

import {
  BENCH_FAMILIES,
  benchmarkQasm,
  createEngine,
} from '../engine/api.js';
import {
  M4_QUBIT_SIZES,
  formatStateBytes,
  lookupCudaQsim,
} from './benchmarks.js';
import { EXAMPLES } from './examples.js';
import {
  clearBenchmarkResult,
  renderAmplitudeTable,
  renderBenchmarkCancelled,
  renderBenchmarkOnlyNotice,
  renderBenchmarkPending,
  renderBenchmarkResult,
  renderCounts,
  renderError,
  renderHistogram,
  renderLineNumbers,
  renderTelemetry,
} from './render.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../engine/api.js').Circuit} Circuit */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */

const BENCH_REPS = 5;
const BENCH_WARMUP = 1;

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

/** Human-readable description for a generated M4 benchmark circuit.
 *  @param {BenchFamily} family @param {number} qubits @param {EngineInfo} info @returns {string} */
function benchmarkDescription(family, qubits, info) {
  const meta = BENCH_FAMILIES.find((f) => f.id === family);
  const base = meta ? `${qubits}q ${meta.label}: ${meta.description}` : `${qubits}q benchmark circuit.`;
  const notes = [];
  if (qubits > info.maxTopQubits) {
    notes.push(`single Run is timings-only above ${info.maxTopQubits}q`);
  }
  if (qubits > 24) {
    notes.push(`state size ${formatStateBytes(qubits)} (8 bytes × 2^${qubits})`);
  }
  return notes.length > 0 ? `${base} (${notes.join('; ')}.)` : base;
}

async function main() {
  const cpuNoticeEl = byId('cpu-notice');
  const cpuMaxQubitsEl = byId('cpu-max-qubits');
  const cpuNoticeReasonEl = byId('cpu-notice-reason');
  const backendBadgeEl = byId('backend-badge');
  const exampleSelect = /** @type {HTMLSelectElement} */ (byId('example-select'));
  const exampleDescEl = byId('example-description');
  const benchFamilyGroupEl = byId('bench-family-group');
  const qubitSlider = /** @type {HTMLInputElement} */ (byId('qubit-slider'));
  const qubitValueEl = byId('qubit-value');
  const readbackPillEl = byId('readback-pill');
  const cudaPresetsEl = byId('cuda-presets');
  const presetsLimitNoteEl = byId('presets-limit-note');
  const runBtn = /** @type {HTMLButtonElement} */ (byId('run-btn'));
  const benchBtn = /** @type {HTMLButtonElement} */ (byId('bench-btn'));
  const cancelBenchBtn = /** @type {HTMLButtonElement} */ (byId('cancel-bench-btn'));
  const shotsInput = /** @type {HTMLInputElement} */ (byId('shots-input'));
  const shotsLimitNoteEl = byId('shots-limit-note');
  const benchNoteEl = byId('bench-note');
  const seedInput = /** @type {HTMLInputElement} */ (byId('seed-input'));
  const editorEl = /** @type {HTMLTextAreaElement} */ (byId('qasm-editor'));
  const lineNumbersEl = byId('line-numbers');
  const errorPanelEl = byId('error-panel');
  const telemetryEl = byId('telemetry');
  const benchmarkPanelEl = byId('benchmark-panel');
  const benchmarkMetaEl = byId('benchmark-meta');
  const benchmarkBodyEl = byId('benchmark-body');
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

  // Populate circuit selector with static examples and all M4 benchmark families.
  const examplesGroup = document.createElement('optgroup');
  examplesGroup.label = 'Examples';
  for (const ex of EXAMPLES) {
    const opt = document.createElement('option');
    opt.value = ex.id;
    opt.textContent = ex.label;
    examplesGroup.appendChild(opt);
  }
  const benchGroup = document.createElement('optgroup');
  benchGroup.label = 'Generated benchmarks (M4)';
  for (const fam of BENCH_FAMILIES) {
    const opt = document.createElement('option');
    opt.value = `gen:${fam.id}`;
    opt.textContent = `${fam.label} (generated, 2–${engine.info.maxQubits} qubits)`;
    benchGroup.appendChild(opt);
  }
  exampleSelect.append(examplesGroup, benchGroup);

  // Build segmented family buttons from BENCH_FAMILIES.
  /** @type {Map<BenchFamily, HTMLButtonElement>} */
  const familyButtons = new Map();
  for (const fam of BENCH_FAMILIES) {
    const btn = document.createElement('button');
    btn.id = `gen-${fam.id}-btn`;
    btn.type = 'button';
    btn.className = 'seg-btn';
    btn.dataset.family = fam.id;
    btn.setAttribute('aria-pressed', 'false');
    btn.textContent = fam.label;
    benchFamilyGroupEl.appendChild(btn);
    familyButtons.set(fam.id, btn);
  }

  // Configure qubit-count slider and M4 size chips (marking sizes above maxQubits unavailable).
  const initialQubits = Math.min(8, engine.info.maxQubits);
  qubitSlider.min = '2';
  qubitSlider.max = String(engine.info.maxQubits);
  qubitSlider.value = String(initialQubits);

  /** @type {HTMLButtonElement[]} */
  const presetButtons = [];
  for (const q of M4_QUBIT_SIZES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'chip-btn';
    btn.dataset.qubits = String(q);
    btn.textContent = `${q}q`;
    if (q > engine.info.maxQubits) {
      btn.disabled = true;
      btn.title = `Unavailable: ${q}q exceeds ${engine.info.backend.toUpperCase()} maxQubits (${engine.info.maxQubits}q)`;
    }
    cudaPresetsEl.appendChild(btn);
    presetButtons.push(btn);
  }
  const blockedSizes = M4_QUBIT_SIZES.filter((q) => q > engine.info.maxQubits);
  if (blockedSizes.length > 0) {
    presetsLimitNoteEl.hidden = false;
    presetsLimitNoteEl.textContent = `> ${engine.info.maxQubits}q unavailable (maxQubits: ${engine.info.maxQubits}q)`;
  }

  let activeErrorLine = /** @type {number | null} */ (null);
  let activeBenchmark = /** @type {{ family: BenchFamily, qubits: number } | null} */ (null);
  let currentCircuitQubits = /** @type {number | null} */ (null);
  let running = false;
  let benchmarking = false;
  let rerunPending = false;
  let benchAbortController = /** @type {AbortController | null} */ (null);

  const syncLineNumbers = () => {
    renderLineNumbers(lineNumbersEl, editorEl.value, activeErrorLine);
    lineNumbersEl.scrollTop = editorEl.scrollTop;
  };

  const syncActionButtons = () => {
    const overMaxQubits = currentCircuitQubits !== null && currentCircuitQubits > engine.info.maxQubits;
    const busy = running || benchmarking;
    runBtn.disabled = busy;
    runBtn.textContent = running ? 'Running…' : 'Run circuit';
    benchBtn.disabled = busy || overMaxQubits;
    benchBtn.textContent = benchmarking ? 'Benchmarking…' : 'Benchmark';
    cancelBenchBtn.hidden = !benchmarking;
    if (!benchmarking) {
      cancelBenchBtn.disabled = false;
      cancelBenchBtn.textContent = 'Cancel';
    }
    exampleSelect.disabled = benchmarking;
    qubitSlider.disabled = benchmarking;
    for (const btn of familyButtons.values()) btn.disabled = benchmarking;
    for (const btn of presetButtons) {
      const q = Number(btn.dataset.qubits);
      btn.disabled = benchmarking || q > engine.info.maxQubits;
    }
  };

  /** Update shots limit note, benchmark availability / state-size note, and action buttons.
   *  @param {number | null} numQubits */
  const syncCircuitControls = (numQubits) => {
    if (numQubits !== null) currentCircuitQubits = numQubits;
    const n = currentCircuitQubits;

    const overSamplingLimit = n !== null && n > engine.info.maxSamplingQubits;
    shotsInput.disabled = overSamplingLimit;
    if (!overSamplingLimit) {
      shotsLimitNoteEl.hidden = true;
      shotsLimitNoteEl.textContent = '';
      shotsInput.removeAttribute('title');
    } else {
      const raw = shotsInput.value.trim();
      const parsedVal = raw === '' ? 0 : Number(raw);
      const hasPendingShots = Number.isInteger(parsedVal) && parsedVal > 0;
      const reason = hasPendingShots
        ? `Sampling limited to ${engine.info.maxSamplingQubits} qubits (${n}q circuit; ${parsedVal.toLocaleString()} shots will not run).`
        : `Sampling limited to ${engine.info.maxSamplingQubits} qubits (${n}q circuit).`;
      shotsLimitNoteEl.textContent = reason;
      shotsLimitNoteEl.hidden = false;
      shotsInput.title = reason;
    }

    if (n !== null && n > engine.info.maxQubits) {
      benchNoteEl.hidden = false;
      benchNoteEl.classList.remove('is-info');
      benchNoteEl.textContent = `Benchmark unavailable for ${n}q: exceeds ${engine.info.backend.toUpperCase()} maxQubits (${engine.info.maxQubits}q; ${formatStateBytes(n)} state).`;
    } else if (n !== null && n > 24) {
      benchNoteEl.hidden = false;
      benchNoteEl.classList.add('is-info');
      benchNoteEl.textContent = `State size for ${n}q: ${formatStateBytes(n)} (8 bytes × 2^${n}).`;
    } else {
      benchNoteEl.hidden = true;
      benchNoteEl.textContent = '';
      benchNoteEl.classList.remove('is-info');
    }

    syncActionButtons();
  };

  const syncBenchmarkControls = () => {
    const q = Number(qubitSlider.value);
    qubitValueEl.textContent = `${q}q`;
    readbackPillEl.textContent = `timings only (>${engine.info.maxTopQubits}q)`;
    readbackPillEl.hidden = q <= engine.info.maxTopQubits;

    const activeFamily = activeBenchmark?.family ?? null;
    for (const [family, btn] of familyButtons) {
      const isActive = activeFamily === family;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-pressed', String(isActive));
    }

    for (const btn of presetButtons) {
      const btnQ = Number(btn.dataset.qubits);
      btn.classList.toggle('is-active', activeBenchmark !== null && btnQ === activeBenchmark.qubits);
    }
  };

  /** Reset result panels when switching to a circuit that won't auto-run.
   *  @param {Circuit | null} circuit */
  const clearRunDisplays = (circuit) => {
    renderTelemetry(telemetryEl, engine.info, circuit, null);
    renderBenchmarkOnlyNotice(
      benchmarkOnlyPanelEl,
      benchmarkOnlyMetaEl,
      benchmarkOnlyTextEl,
      engine.info,
      null,
      0,
    );
    histogramSectionEl.hidden = true;
    amplitudesSectionEl.hidden = true;
    countsSectionEl.hidden = true;
  };

  /** @param {string} id @returns {boolean} */
  const loadExample = (id) => {
    clearBenchmarkResult(benchmarkPanelEl, benchmarkMetaEl, benchmarkBodyEl);
    if (id.startsWith('gen:')) {
      const candidate = /** @type {BenchFamily} */ (id.slice(4));
      if (BENCH_FAMILIES.some((f) => f.id === candidate)) {
        return loadBenchmark(candidate, Number(qubitSlider.value));
      }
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
    const parsed = engine.parse(editorEl.value);
    syncCircuitControls(parsed.circuit?.numQubits ?? null);
    clearRunDisplays(parsed.circuit);
    return (parsed.circuit?.numQubits ?? 0) <= engine.info.maxTopQubits;
  };

  /** @param {BenchFamily} family @param {number} qubits @returns {boolean} */
  const loadBenchmark = (family, qubits) => {
    clearBenchmarkResult(benchmarkPanelEl, benchmarkMetaEl, benchmarkBodyEl);
    const clamped = Math.max(2, Math.min(engine.info.maxQubits, qubits));
    qubitSlider.value = String(clamped);
    activeBenchmark = { family, qubits: clamped };
    exampleSelect.value = `gen:${family}`;
    exampleDescEl.textContent = benchmarkDescription(family, clamped, engine.info);
    editorEl.value = benchmarkQasm(family, clamped);
    activeErrorLine = null;
    renderError(errorPanelEl, null, editorEl.value);
    syncLineNumbers();
    syncBenchmarkControls();
    syncCircuitControls(clamped);
    const parsed = engine.parse(editorEl.value);
    clearRunDisplays(parsed.circuit);
    return clamped <= engine.info.maxTopQubits;
  };

  const runCurrent = async () => {
    if (benchmarking) return;
    if (running) {
      rerunPending = true;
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

    const n = parsed.circuit.numQubits;
    syncCircuitControls(n);

    const samplingAllowed = n <= engine.info.maxSamplingQubits;
    const shotsParsed = samplingAllowed
      ? readIntInput(shotsInput, 0, 'Shots')
      : { value: 0, error: null };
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
    const rawShots = readIntInput(shotsInput, 0, 'Shots');
    const requestedShots = rawShots.error ? 0 : Math.max(0, rawShots.value);

    const seedParsed = readIntInput(seedInput, 7, 'Seed');
    if (samplingAllowed && shotsParsed.value > 0 && seedParsed.error) {
      activeErrorLine = null;
      syncLineNumbers();
      renderError(errorPanelEl, { message: seedParsed.error }, editorEl.value);
      return;
    }

    activeErrorLine = null;
    syncLineNumbers();
    renderError(errorPanelEl, null, source);

    running = true;
    syncActionButtons();

    try {
      const readback = n <= engine.info.maxTopQubits;
      const effectiveShots = samplingAllowed ? shotsParsed.value : 0;
      const seed = seedParsed.value;
      /** @type {{ shots?: number, seed?: number, readback: boolean }} */
      const opts = { readback };
      if (effectiveShots > 0) {
        opts.shots = effectiveShots;
        opts.seed = seed;
      }

      const result = await engine.run(parsed.circuit, opts);

      renderTelemetry(telemetryEl, engine.info, parsed.circuit, result);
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
        renderAmplitudeTable(amplitudesTbodyEl, amplitudesEmptyEl, result);
      }
      renderCounts(countsSectionEl, countsMetaEl, countsBodyEl, result, effectiveShots, seed);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      renderError(errorPanelEl, { message }, source);
      clearRunDisplays(parsed.circuit);
    } finally {
      running = false;
      syncActionButtons();
      if (rerunPending) {
        rerunPending = false;
        void runCurrent();
      }
    }
  };

  const benchmarkCurrent = async () => {
    if (running || benchmarking) return;

    const source = editorEl.value;
    const parsed = engine.parse(source);
    if (!parsed.circuit || parsed.errors.length > 0) {
      const firstError = parsed.errors[0] ?? { line: 1, col: 1, message: 'Failed to parse QASM.' };
      activeErrorLine = firstError.line;
      syncLineNumbers();
      renderError(errorPanelEl, firstError, source, (l, c) => jumpToLine(editorEl, l, c));
      return;
    }

    const n = parsed.circuit.numQubits;
    syncCircuitControls(n);
    if (n > engine.info.maxQubits) return;

    activeErrorLine = null;
    syncLineNumbers();
    renderError(errorPanelEl, null, source);

    const familyMatch = activeBenchmark && activeBenchmark.qubits === n
      ? activeBenchmark.family
      : null;
    const familyLabel = familyMatch
      ? (BENCH_FAMILIES.find((f) => f.id === familyMatch)?.label ?? null)
      : null;

    const controller = new AbortController();
    benchAbortController = controller;
    benchmarking = true;
    syncActionButtons();
    renderBenchmarkPending(
      benchmarkPanelEl,
      benchmarkMetaEl,
      benchmarkBodyEl,
      parsed.circuit,
      familyLabel,
      BENCH_REPS,
      BENCH_WARMUP,
    );

    try {
      const result = await engine.benchmark(parsed.circuit, {
        reps: BENCH_REPS,
        warmup: BENCH_WARMUP,
        signal: controller.signal,
      });
      const cudaQsimMs = engine.info.backend === 'webgpu'
        ? lookupCudaQsim(familyMatch, n)
        : null;
      renderBenchmarkResult(
        benchmarkPanelEl,
        benchmarkMetaEl,
        benchmarkBodyEl,
        engine.info,
        result,
        cudaQsimMs,
        familyLabel,
        BENCH_WARMUP,
      );
    } catch (err) {
      const isAbort = (err instanceof Error && err.name === 'AbortError')
        || (typeof DOMException !== 'undefined' && err instanceof DOMException && err.name === 'AbortError');
      if (isAbort) {
        renderBenchmarkCancelled(benchmarkPanelEl, benchmarkMetaEl, benchmarkBodyEl);
      } else {
        const message = err instanceof Error ? err.message : String(err);
        renderError(errorPanelEl, { message }, source);
        clearBenchmarkResult(benchmarkPanelEl, benchmarkMetaEl, benchmarkBodyEl);
      }
    } finally {
      if (benchAbortController === controller) benchAbortController = null;
      benchmarking = false;
      syncActionButtons();
    }
  };

  exampleSelect.addEventListener('change', () => {
    if (loadExample(exampleSelect.value)) void runCurrent();
  });

  for (const [family, btn] of familyButtons) {
    btn.addEventListener('click', () => {
      if (loadBenchmark(family, Number(qubitSlider.value))) void runCurrent();
    });
  }

  qubitSlider.addEventListener('input', () => {
    if (activeBenchmark !== null) {
      loadBenchmark(activeBenchmark.family, Number(qubitSlider.value));
    } else {
      syncBenchmarkControls();
    }
  });

  qubitSlider.addEventListener('change', () => {
    if (activeBenchmark !== null) {
      if (loadBenchmark(activeBenchmark.family, Number(qubitSlider.value))) void runCurrent();
    } else {
      syncBenchmarkControls();
    }
  });

  for (const btn of presetButtons) {
    btn.addEventListener('click', () => {
      const family = activeBenchmark?.family ?? BENCH_FAMILIES[0].id;
      if (loadBenchmark(family, Number(btn.dataset.qubits))) void runCurrent();
    });
  }

  editorEl.addEventListener('input', () => {
    if (activeBenchmark !== null) {
      activeBenchmark = null;
      exampleDescEl.textContent = 'Custom OpenQASM 2.0 circuit (edited).';
      syncBenchmarkControls();
    }
    clearBenchmarkResult(benchmarkPanelEl, benchmarkMetaEl, benchmarkBodyEl);
    if (activeErrorLine !== null) {
      activeErrorLine = null;
      renderError(errorPanelEl, null, editorEl.value);
    }
    syncLineNumbers();
    const parsed = engine.parse(editorEl.value);
    if (parsed.circuit) {
      syncCircuitControls(parsed.circuit.numQubits);
    }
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

  benchBtn.addEventListener('click', () => {
    void benchmarkCurrent();
  });

  cancelBenchBtn.addEventListener('click', () => {
    if (!benchAbortController) return;
    cancelBenchBtn.disabled = true;
    cancelBenchBtn.textContent = 'Cancelling…';
    benchAbortController.abort();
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
