// @ts-check
// Wires the v5 circuit runner (#run in web/index.html) on top of the existing Simulator modules
// (session, store, rail, editor, capture-header, timing-view, results-view).

import { BENCH_FAMILIES, benchmarkQasm, stateBytes } from '../engine/api.js';
import { EXAMPLES } from './examples.js';
import { createEditor, estimateDeclaredQubits } from './editor.js';
import { createRail } from './rail.js';
import { canOptIn, isAbortError, isDeviceLostError, optInCapFor } from './session.js';
import { idleSnapshot, renderCaptureHeader } from './capture-header.js';
import { formatByteSize } from './format.js';
import { createResultsView } from './results-view.js';
import { estimateScaledTime, renderTimingView, setTimingDimmed } from './timing-view.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../engine/api.js').BenchmarkProgress} BenchmarkProgress */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('./session.js').Session} Session */
/** @typedef {import('./store.js').Store} Store */
/** @typedef {import('./timing-view.js').TimingState} TimingState */
/** @typedef {{ pause(): void, resume(): void }} PausableField */

/** @param {string} id @returns {HTMLElement} */
function byId(id) {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el;
}

/** Run an async engine call with the background field paused for its entire duration.
 *  Resumes the field in `finally`, even on cancel or error.
 *  @template T
 *  @param {PausableField | null} field
 *  @param {() => Promise<T>} fn
 *  @returns {Promise<T>} */
export async function withFieldPaused(field, fn) {
  field?.pause();
  try {
    return await fn();
  } finally {
    field?.resume();
  }
}

/** Wait two frames so progress text paints outside timed repetitions. @returns {Promise<void>} */
const waitNextFrame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r())));

/** @param {BenchmarkProgress} p */
const formatProgress = (p) => `${p.phase === 'warmup' ? 'warm-up' : 'rep'} ${p.rep}/${p.reps} · ${(p.elapsedMs / 1000).toFixed(1)} s`;

/** @param {BenchmarkProgress | null} p */
const formatCancelledAt = (p) => (p ? `Cancelled at ${p.phase === 'warmup' ? 'warm-up' : 'rep'} ${p.rep}/${p.reps}` : 'Cancelled before first repetition');

/** @param {BenchFamily} family @param {number} qubits @param {EngineInfo} info */
function benchmarkDescription(family, qubits, info) {
  const fam = BENCH_FAMILIES.find((f) => f.id === family);
  const mem = formatByteSize(info.stateBytes(qubits) || stateBytes(qubits));
  const base = `${qubits}-qubit ${fam?.label ?? family} (${mem} state). ${fam?.description ?? ''}`;
  if (qubits > info.maxQubits && qubits <= info.optInMaxQubits) return `${base} Needs ${mem} GPU memory confirmation.`;
  return qubits > info.maxTopQubits ? `${base} Above ${info.maxTopQubits} qubits: timings only.` : base;
}

/** Initialize the v5 circuit runner bound to the page's shared session, store, and field.
 *  @param {{
 *    session: Session,
 *    store: Store,
 *    field: PausableField | null,
 *    forceCpu: boolean,
 *    onLayoutChange?: () => void,
 *  }} deps */
export function createRunner({ session, store, field, forceCpu, onLayoutChange }) {
  const captureHeaderEl = byId('capture-header-text');
  const cpuNoticeEl = byId('cpu-notice');
  const cpuNoticeTextEl = byId('cpu-notice-text');
  const deviceLostNoticeEl = byId('device-lost-notice');
  const deviceLostTextEl = byId('device-lost-text');
  const restartEngineBtn = /** @type {HTMLButtonElement} */ (byId('restart-engine-btn'));
  const largeConfirmEl = byId('large-qubit-confirm');
  const confirmTitleEl = byId('confirm-title');
  const confirmBodyEl = byId('confirm-body');
  const confirmLargeBtn = /** @type {HTMLButtonElement} */ (byId('confirm-large-btn'));
  const cancelLargeBtn = /** @type {HTMLButtonElement} */ (byId('cancel-large-btn'));
  const telemetryEl = byId('telemetry');
  const timingMetaEl = byId('timing-meta');
  const resultsView = createResultsView({
    resultsPanel: byId('results-panel'),
    resultsMeta: byId('results-meta'),
    previousNote: byId('results-previous-note'),
    limitNotice: byId('results-limit-notice'),
    benchmarkOnlyPanel: byId('benchmark-only-panel'),
    benchmarkOnlyMeta: byId('benchmark-only-meta'),
    benchmarkOnlyText: byId('benchmark-only-text'),
    resultsSplit: byId('results-split'),
    histogramMeta: byId('histogram-meta'),
    histogram: byId('histogram'),
    amplitudesHeading: byId('amplitudes-heading'),
    amplitudesView: byId('amplitudes-view'),
    countsSection: byId('counts-section'),
    countsMeta: byId('counts-meta'),
    countsBody: byId('counts-body'),
  });

  /** @type {import('./timing-view.js').MeasuredMedian[]} */
  const benchmarkHistory = [];
  /** @type {{ family: BenchFamily, qubits: number } | null} */
  let activeBenchmark = null;
  /** @type {number | null} */
  let lastBenchmarkQubits = null;
  /** @type {{ qubits: number, targetCap: number, action: 'run' | 'benchmark' } | null} */
  let pendingLargeConfirm = null;
  /** @type {string | null} */
  let lastRunSource = null;
  /** @type {TimingState} */
  let lastTiming = { kind: 'empty' };

  /** @param {TimingState} next */
  const setTiming = (next) => {
    lastTiming = next;
    renderTimingView(telemetryEl, timingMetaEl, next);
  };

  store.subscribe((state, prev) => {
    if (state.capture && state.capture !== prev.capture) renderCaptureHeader(captureHeaderEl, state.capture);
  });

  const clearConfirm = () => {
    pendingLargeConfirm = null;
    largeConfirmEl.hidden = true;
    confirmTitleEl.textContent = '';
    confirmBodyEl.textContent = '';
    onLayoutChange?.();
  };

  /** @param {number} qubits @param {'run' | 'benchmark'} action */
  const showConfirm = (qubits, action) => {
    const info = session.getInfo();
    if (!canOptIn(info) || qubits <= info.maxQubits || qubits > info.optInMaxQubits) return;
    const targetCap = optInCapFor(qubits);
    const effectiveCap = Math.min(targetCap, info.optInMaxQubits);
    const memText = formatByteSize(info.stateBytes(qubits));
    const capNote = qubits !== effectiveCap ? ` and raises the GPU cap to ${effectiveCap} qubits (${formatByteSize(info.stateBytes(effectiveCap))})` : '';
    pendingLargeConfirm = { qubits, targetCap, action };
    confirmTitleEl.textContent = `Confirm ${qubits}-qubit GPU allocation (${memText})`;
    confirmBodyEl.textContent = `${action === 'benchmark' ? 'Benchmarking' : 'Running'} ${qubits} qubits needs ${memText} of GPU memory (2^${qubits} × 8 B)${capNote}. The tab may stall while it runs.`;
    largeConfirmEl.hidden = false;
    onLayoutChange?.();
  };

  const editor = createEditor(
    {
      panel: byId('editor-panel'),
      shell: /** @type {HTMLElement} */ (byId('qasm-editor').parentElement),
      textarea: /** @type {HTMLTextAreaElement} */ (byId('qasm-editor')),
      lineNumbers: byId('line-numbers'),
      errorPanel: byId('error-panel'),
    },
    {
      onInput: () => {
        activeBenchmark = null;
        clearConfirm();
        const parsed = session.parse(editor.getValue());
        rail.setCircuitQubits(parsed.circuit?.numQubits ?? estimateDeclaredQubits(editor.getValue()));
        updateEstimate();
      },
      onRunShortcut: () => { if (!session.isBusy()) void runCurrent(); },
    },
  );

  const updateEstimate = () => {
    if (!activeBenchmark) return rail.setQubitEstimate(null);
    const est = estimateScaledTime(benchmarkHistory, {
      adapter: session.getInfo().adapter,
      family: activeBenchmark.family,
      numQubits: activeBenchmark.qubits,
      fuse: rail.getValues().fuse,
    });
    rail.setQubitEstimate(est ? est.text : null);
  };

  /** @param {string} id */
  const loadExample = (id) => {
    const ex = EXAMPLES.find((item) => item.id === id) ?? EXAMPLES[0];
    activeBenchmark = null;
    clearConfirm();
    rail.setExample(ex.id, ex.description);
    editor.setValue(ex.qasm);
    const parsed = session.parse(ex.qasm);
    rail.setCircuitQubits(parsed.circuit?.numQubits ?? estimateDeclaredQubits(ex.qasm));
    updateEstimate();
    onLayoutChange?.();
  };

  /** @param {BenchFamily} family @param {number} qubits */
  const loadBenchmark = (family, qubits) => {
    const info = session.getInfo();
    const clamped = Math.max(2, Math.min(canOptIn(info) ? info.optInMaxQubits : info.maxQubits, qubits));
    activeBenchmark = { family, qubits: clamped };
    lastBenchmarkQubits = clamped;
    clearConfirm();
    editor.clearError();
    editor.setValue(benchmarkQasm(family, clamped));
    rail.setCircuitQubits(clamped);
    rail.setFamilyDescription(benchmarkDescription(family, clamped, info));
    updateEstimate();
  };

  /** @param {'run' | 'benchmark'} action */
  const parseForAction = (action) => {
    const info = session.getInfo();
    const source = editor.getValue();
    const parsed = session.parse(source);
    if (!parsed.circuit || parsed.errors.length > 0) {
      const first = parsed.errors[0] ?? { line: 1, col: 1, message: 'Failed to parse QASM.' };
      if (canOptIn(info) && first.message.includes('brings the total past the limit of')) {
        const req = activeBenchmark?.qubits ?? estimateDeclaredQubits(source);
        if (req !== null && req > info.maxQubits && req <= info.optInMaxQubits) {
          editor.clearError();
          showConfirm(req, action);
          return null;
        }
      }
      editor.showError(first, source);
      onLayoutChange?.();
      return null;
    }
    const n = parsed.circuit.numQubits;
    rail.setCircuitQubits(n);
    if (canOptIn(info) && n > info.maxQubits && n <= info.optInMaxQubits) {
      showConfirm(n, action);
      return null;
    }
    return { circuit: parsed.circuit, source };
  };

  /** @param {string} detail */
  const handleDeviceLost = (detail) => {
    const info = session.getInfo();
    clearConfirm();
    rail.clearFieldErrors();
    rail.setStatus(null);
    rail.setDisabledForLost();
    editor.clearError();
    store.setState({ capture: idleSnapshot(info) });
    const summary = /^The WebGPU device was lost/i.test(detail) ? detail.replace(/;\s*create a new engine/i, '') : `WebGPU device lost: ${detail}`;
    deviceLostTextEl.textContent = `${summary}. Click "Restart engine" to create a fresh GPU device.`;
    deviceLostNoticeEl.hidden = false;
    setTiming({ kind: 'lost' });
    resultsView.renderIdle('Device lost', 'WebGPU device was lost. Click "Restart engine" above to create a fresh engine.');
    onLayoutChange?.();
  };

  /** @param {EngineInfo} info */
  const bindInfo = (info) => {
    deviceLostNoticeEl.hidden = true;
    deviceLostTextEl.textContent = '';
    if (info.backend === 'cpu') {
      cpuNoticeTextEl.textContent = forceCpu
        ? `Running on the CPU reference engine via ?cpu (up to ${info.maxQubits} qubits). `
        : `WebGPU unavailable in this browser; running on the CPU reference engine (up to ${info.maxQubits} qubits). `;
      cpuNoticeEl.hidden = false;
    } else {
      cpuNoticeEl.hidden = true;
    }
    rail.bindInfo(info, true);
    setTiming({ kind: 'empty', info });
    onLayoutChange?.();
  };

  const runCurrent = async () => {
    if (session.isBusy() || !rail.validateAll()) return;
    const info = session.getInfo();
    if (info.lost) return handleDeviceLost('the GPU device is no longer active');
    clearConfirm();
    rail.setStatus(null);
    const ready = parseForAction('run');
    if (!ready) return;

    const { circuit, source } = ready;
    const n = circuit.numQubits;
    const vals = rail.getValues();
    const samplingAllowed = n <= info.maxSamplingQubits;
    const requestedShots = vals.shotsProvided && Number.isInteger(vals.shots) && (vals.shots ?? 0) > 0 ? /** @type {number} */ (vals.shots) : 0;

    /** After a failed or cancelled run, the results on screen belong to the run before it. */
    const markPrevious = () => {
      if (lastRunSource === null) return;
      resultsView.setPrevious(true, lastRunSource === source
        ? 'Results from the previous run.'
        : 'Results from the previous run; the circuit has changed since.');
    };

    editor.clearError();
    if (lastTiming.kind === 'run' || lastTiming.kind === 'benchmark') setTimingDimmed(telemetryEl, true);
    rail.setStatus(`Running ${n}q · ${circuit.ops.length} ops…`);
    const started = performance.now();
    try {
      /** @type {{ shots?: number, seed?: number, readback: boolean, amplitudes: boolean, fuse: number }} */
      const opts = { readback: n <= info.maxTopQubits, amplitudes: true, fuse: vals.fuse };
      if (samplingAllowed && vals.shotsProvided) opts.shots = vals.shots;
      if (samplingAllowed && vals.seedProvided) opts.seed = vals.seed;
      const result = await withFieldPaused(field, () => session.run(circuit, opts));
      lastRunSource = source;
      store.setState({
        lastResult: result,
        capture: { backend: info.backend, adapter: info.adapter, lost: info.lost, gpuTimestamps: info.gpuTimestamps, mode: 'run', fusion: result.fusion },
      });
      setTiming({ kind: 'run', info, circuit, result });
      resultsView.renderResult(info, result, samplingAllowed ? requestedShots : 0, vals.seed);
      rail.setStatus(`Done in ${((performance.now() - started) / 1000).toFixed(2)} s.`);
    } catch (err) {
      if (isDeviceLostError(err) || session.getInfo().lost) return;
      const message = err instanceof Error ? err.message : String(err);
      markPrevious();
      if (isAbortError(err)) {
        rail.setStatus('Run cancelled.');
        if (lastTiming.kind === 'run' || lastTiming.kind === 'benchmark') {
          renderTimingView(telemetryEl, timingMetaEl, { ...lastTiming, previous: true, cancelled: true, note: 'Run cancelled' });
        } else {
          setTiming({ kind: 'empty', info, cancelled: true, note: 'Run cancelled' });
        }
        return;
      }
      setTimingDimmed(telemetryEl, false);
      if (err instanceof RangeError) {
        if (/^shots\b/i.test(message)) rail.setFieldError('shots', message);
        else if (/^seed\b/i.test(message)) rail.setFieldError('seed', message);
        else if (/(numQubits|qubits)/i.test(message) && activeBenchmark !== null) rail.setFieldError('qubits', message);
        else editor.showRuntimeError(message);
        return;
      }
      editor.showError({ message }, source);
      rail.setStatus('Run failed.');
    } finally {
      onLayoutChange?.();
    }
  };

  const benchmarkCurrent = async () => {
    if (session.isBusy() || !rail.validateAll()) return;
    const info = session.getInfo();
    if (info.lost) return handleDeviceLost('the GPU device is no longer active');
    clearConfirm();
    rail.setStatus(null);
    const ready = parseForAction('benchmark');
    if (!ready) return;

    const { circuit, source } = ready;
    const n = circuit.numQubits;
    const vals = rail.getValues();
    const { reps, warmup, fuse } = vals;
    const matchedFamily = activeBenchmark && activeBenchmark.qubits === n ? activeBenchmark.family : null;
    const famLabel = matchedFamily ? (BENCH_FAMILIES.find((f) => f.id === matchedFamily)?.label ?? matchedFamily) : 'circuit';

    editor.clearError();
    /** @type {BenchmarkProgress | null} */
    let lastProgress = null;
    if (lastTiming.kind === 'run' || lastTiming.kind === 'benchmark') setTimingDimmed(telemetryEl, true);
    rail.setStatus(`Running ${famLabel} ${n}q · starting…`);
    const started = performance.now();
    try {
      const result = await withFieldPaused(field, () => session.benchmark(circuit, {
        reps,
        warmup,
        fuse,
        onProgress: async (p) => {
          lastProgress = p;
          rail.setStatus(`Running ${famLabel} ${n}q · ${formatProgress(p)}`);
          await waitNextFrame();
        },
      }));
      store.setState({
        lastResult: result,
        capture: { backend: info.backend, adapter: info.adapter, lost: info.lost, gpuTimestamps: info.gpuTimestamps, mode: 'benchmark', reps, warmup, fusion: result.fusion },
      });
      setTiming({ kind: 'benchmark', info, family: matchedFamily, result, warmup });
      if (matchedFamily) {
        const entry = { adapter: info.adapter, family: matchedFamily, numQubits: result.numQubits, fuse, medianMs: result.medianMs, reps: result.reps };
        const idx = benchmarkHistory.findIndex((e) => e.adapter === info.adapter && e.family === matchedFamily && e.numQubits === result.numQubits && e.fuse === fuse);
        if (idx >= 0) benchmarkHistory[idx] = entry;
        else benchmarkHistory.push(entry);
        updateEstimate();
      }
      if (lastRunSource !== null && lastRunSource !== source) resultsView.setPrevious(true, 'Results from the previous run; the circuit has changed since.');
      rail.setStatus(`Done in ${((performance.now() - started) / 1000).toFixed(2)} s.`);
    } catch (err) {
      if (isDeviceLostError(err) || session.getInfo().lost) return;
      const message = err instanceof Error ? err.message : String(err);
      if (isAbortError(err)) {
        const cancelMsg = formatCancelledAt(lastProgress);
        rail.setStatus(cancelMsg);
        if (lastTiming.kind === 'run' || lastTiming.kind === 'benchmark') {
          renderTimingView(telemetryEl, timingMetaEl, { ...lastTiming, previous: true, cancelled: true, note: cancelMsg });
        } else {
          setTiming({ kind: 'empty', info, cancelled: true, note: cancelMsg });
        }
        return;
      }
      setTimingDimmed(telemetryEl, false);
      if (err instanceof RangeError) {
        if (/^reps\b/i.test(message)) rail.setFieldError('reps', message);
        else if (/^warmup\b/i.test(message)) rail.setFieldError('warmup', message);
        else editor.showRuntimeError(message);
        return;
      }
      editor.showError({ message }, source);
      rail.setStatus('Benchmark failed.');
    } finally {
      onLayoutChange?.();
    }
  };

  const rail = createRail(
    {
      sourceBenchmark: /** @type {HTMLInputElement} */ (byId('source-benchmark')),
      sourceQasm: /** @type {HTMLInputElement} */ (byId('source-qasm')),
      benchFamilyWrap: byId('bench-family-wrap'),
      benchFamilySelect: /** @type {HTMLSelectElement} */ (byId('bench-family-select')),
      benchFamilyDesc: byId('bench-family-desc'),
      exampleWrap: byId('example-wrap'),
      exampleSelect: /** @type {HTMLSelectElement} */ (byId('example-select')),
      exampleDesc: byId('example-description'),
      qubitInput: /** @type {HTMLInputElement} */ (byId('qubit-input')),
      qubitMemory: byId('qubit-memory'),
      qubitEstimate: byId('qubit-estimate'),
      qubitError: byId('qubit-error'),
      shotsInput: /** @type {HTMLInputElement} */ (byId('shots-input')),
      shotsError: byId('shots-error'),
      shotsLimitNote: byId('shots-limit-note'),
      seedInput: /** @type {HTMLInputElement} */ (byId('seed-input')),
      seedError: byId('seed-error'),
      repsInput: /** @type {HTMLInputElement} */ (byId('reps-input')),
      repsError: byId('reps-error'),
      warmupInput: /** @type {HTMLInputElement} */ (byId('warmup-input')),
      warmupError: byId('warmup-error'),
      fusionSelect: /** @type {HTMLSelectElement} */ (byId('fusion-select')),
      fusionNote: byId('fusion-note'),
      runBtn: /** @type {HTMLButtonElement} */ (byId('run-btn')),
      benchBtn: /** @type {HTMLButtonElement} */ (byId('bench-btn')),
      cancelBtn: /** @type {HTMLButtonElement} */ (byId('cancel-btn')),
      runStatus: byId('run-status'),
    },
    {
      onSourceChange: (nextSource) => {
        store.setState({ source: nextSource });
        const isQasm = nextSource === 'qasm';
        editor.setVisible(isQasm);
        if (isQasm) {
          loadExample(/** @type {HTMLSelectElement} */ (byId('example-select')).value || EXAMPLES[0].id);
        } else {
          const q = lastBenchmarkQubits ?? Math.min(8, session.getInfo().maxQubits);
          rail.setBenchmarkQubits(q);
          loadBenchmark(rail.getFamily(), q);
        }
        onLayoutChange?.();
      },
      onFamilyChange: (family, qubits) => loadBenchmark(family, qubits),
      onExampleChange: (id) => loadExample(id),
      onBenchmarkQubitsChange: (qubits) => loadBenchmark(rail.getFamily(), qubits),
      onFusionChange: () => updateEstimate(),
      onRun: () => void runCurrent(),
      onBenchmark: () => void benchmarkCurrent(),
      onCancel: () => { if (session.cancel()) rail.setStatus('Cancelling…'); },
    },
  );

  confirmLargeBtn.addEventListener('click', async () => {
    if (session.isBusy() || !pendingLargeConfirm) return;
    const { qubits, targetCap, action } = pendingLargeConfirm;
    rail.setFlightState(true, action);
    rail.setStatus(`Enabling ${Math.min(targetCap, session.getInfo().optInMaxQubits)}-qubit GPU mode…`);
    try {
      const nextInfo = await session.restart(targetCap);
      clearConfirm();
      rail.setStatus(null);
      if (nextInfo.maxQubits < qubits) return editor.showRuntimeError(`This engine supports at most ${nextInfo.maxQubits} qubits.`);
    } catch (err) {
      clearConfirm();
      rail.setStatus(null);
      if (!isDeviceLostError(err)) editor.showRuntimeError(err instanceof Error ? err.message : String(err));
      return;
    } finally {
      rail.setFlightState(false);
    }
    if (action === 'benchmark') void benchmarkCurrent();
    else void runCurrent();
  });

  cancelLargeBtn.addEventListener('click', clearConfirm);

  restartEngineBtn.addEventListener('click', async () => {
    if (session.isBusy()) return;
    restartEngineBtn.disabled = true;
    restartEngineBtn.textContent = 'Restarting…';
    try {
      const nextInfo = await session.restart();
      store.setState({ capture: idleSnapshot(nextInfo) });
      rail.clearFieldErrors();
      editor.clearError();
      rail.setStatus('Engine restarted.');
      const parsed = session.parse(editor.getValue());
      rail.setCircuitQubits(parsed.circuit?.numQubits ?? estimateDeclaredQubits(editor.getValue()));
      lastRunSource = null;
      resultsView.renderIdle('Ready', 'Engine restarted. Choose a circuit and press Run (Ctrl+Enter).');
    } catch (err) {
      deviceLostTextEl.textContent = `Failed to restart engine: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      restartEngineBtn.disabled = false;
      restartEngineBtn.textContent = 'Restart engine';
      onLayoutChange?.();
    }
  });

  return {
    bindInfo,
    handleDeviceLost,
    setFlightState(/** @type {boolean} */ busy, /** @type {'run' | 'benchmark'} */ mode) {
      rail.setFlightState(busy, mode);
      confirmLargeBtn.disabled = busy;
      cancelLargeBtn.disabled = busy;
    },
    init(/** @type {EngineInfo} */ info) {
      store.setState({ capture: idleSnapshot(info) });
      rail.setSource('qasm');
      editor.setVisible(true);
      loadExample(EXAMPLES[0].id);
      resultsView.renderIdle('Empty', 'Not run yet. Choose a circuit and press Run (Ctrl+Enter).');
    },
  };
}
