// @ts-check

import { BENCH_FAMILIES, benchmarkQasm, stateBytes } from '../engine/api.js';
import { EXAMPLES } from './examples.js';
import { initRouter } from './router.js';
import { createStore } from './store.js';
import { createEditor, estimateDeclaredQubits } from './editor.js';
import { createRail } from './rail.js';
import { canOptIn, createSession, isAbortError, isDeviceLostError, optInCapFor } from './session.js';
import { createCompareView } from './compare-view.js';
import { idleSnapshot, renderCaptureHeader } from './capture-header.js';
import { formatByteSize } from './format.js';
import { saveMeasurement } from './measurements.js';
import { createResultsView } from './results-view.js';
import { renderLcdReadout, renderTimingView, setTimingDimmed, estimateScaledTime } from './timing-view.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../engine/api.js').BenchmarkProgress} BenchmarkProgress */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('./timing-view.js').TimingState} TimingState */

/** @param {string} id @returns {HTMLElement} */
function byId(id) {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el;
}

/** Resolve after the browser paints the next frame so progress updates stay outside timed reps.
 *  Two animation frames ensure layout and paint commit before the engine times the next repetition.
 *  @returns {Promise<void>} */
function waitNextFrame() {
  return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
}

/** @param {BenchmarkProgress} p @returns {string} */
function formatProgress(p) {
  const secs = (p.elapsedMs / 1000).toFixed(1);
  return p.phase === 'warmup'
    ? `warm-up ${p.rep}/${p.reps} · ${secs} s`
    : `rep ${p.rep}/${p.reps} · ${secs} s`;
}

/** @param {BenchmarkProgress | null} p @returns {string} */
function formatCancelledAt(p) {
  if (!p) return 'Cancelled before first repetition';
  return p.phase === 'warmup'
    ? `Cancelled at warm-up ${p.rep}/${p.reps}`
    : `Cancelled at rep ${p.rep}/${p.reps}`;
}

/** @param {BenchFamily} family @param {number} qubits @param {EngineInfo} info @returns {string} */
function benchmarkDescription(family, qubits, info) {
  const fam = BENCH_FAMILIES.find((f) => f.id === family);
  const mem = formatByteSize(info.stateBytes(qubits) || stateBytes(qubits));
  const base = `${qubits}-qubit ${fam?.label ?? family} (${mem} state). ${fam?.description ?? ''}`;
  if (qubits > info.maxQubits && qubits <= info.optInMaxQubits) {
    return `${base} Needs ${mem} GPU memory confirmation.`;
  }
  return qubits > info.maxTopQubits
    ? `${base} Above ${info.maxTopQubits} qubits: timings only.`
    : base;
}

async function main() {
  const store = createStore();
  initRouter(store, {
    tablist: byId('view-tabs'),
    tabs: {
      simulator: /** @type {HTMLButtonElement} */ (byId('tab-simulator')),
      compare: /** @type {HTMLButtonElement} */ (byId('tab-compare')),
    },
    panels: {
      simulator: byId('view-simulator'),
      compare: byId('view-compare'),
    },
  });

  const backendBadgeEl = byId('backend-badge');
  const captureHeaderEl = byId('capture-header-text');
  const lcdEls = {
    bezel: byId('lcd-readout'),
    screen: byId('lcd-screen'),
    live: byId('lcd-live'),
  };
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

  const urlParams = new URLSearchParams(window.location.search);
  const forceCpu = urlParams.has('cpu')
    && urlParams.get('cpu') !== '0'
    && urlParams.get('cpu') !== 'false';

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
  /** @type {import('./compare-view.js').CompareView | null} */
  let compareView = null;
  let compareSuiteRunning = false;

  /** @param {TimingState} next */
  const setTiming = (next) => {
    lastTiming = next;
    renderTimingView(telemetryEl, timingMetaEl, next, lcdEls);
  };

  /** @param {TimingState} next */
  const showLcd = (next) => {
    renderLcdReadout(lcdEls, next);
  };

  store.subscribe((state, prev) => {
    if (state.capture && state.capture !== prev.capture) {
      renderCaptureHeader(captureHeaderEl, state.capture);
    }
    if (state.view === 'compare' && prev.view !== 'compare') {
      compareView?.onViewActivated();
    }
  });

  const clearLargeQubitConfirm = () => {
    pendingLargeConfirm = null;
    largeConfirmEl.hidden = true;
    confirmTitleEl.textContent = '';
    confirmBodyEl.textContent = '';
  };

  /** @param {number} qubits @param {'run' | 'benchmark'} action */
  const showLargeQubitConfirm = (qubits, action) => {
    const info = session.getInfo();
    if (!canOptIn(info) || qubits <= info.maxQubits || qubits > info.optInMaxQubits) return;
    const targetCap = optInCapFor(qubits);
    const effectiveCap = Math.min(targetCap, info.optInMaxQubits);
    const memText = formatByteSize(info.stateBytes(qubits));
    const capNote = qubits !== effectiveCap
      ? ` and raises the GPU cap to ${effectiveCap} qubits (${formatByteSize(info.stateBytes(effectiveCap))})`
      : '';
    pendingLargeConfirm = { qubits, targetCap, action };
    confirmTitleEl.textContent = `Confirm ${qubits}-qubit GPU allocation (${memText})`;
    confirmBodyEl.textContent = `${action === 'benchmark' ? 'Benchmarking' : 'Running'} ${qubits} qubits needs `
      + `${memText} of GPU memory (2^${qubits} × 8 B)${capNote}. The tab may stall while it runs.`;
    largeConfirmEl.hidden = false;
  };

  /** @param {string} detail */
  const handleDeviceLost = (detail) => {
    const info = session.getInfo();
    clearLargeQubitConfirm();
    rail.clearFieldErrors();
    rail.setStatus(null);
    rail.setDisabledForLost();
    editor.clearError();

    backendBadgeEl.textContent = 'WebGPU (lost)';
    backendBadgeEl.classList.remove('is-webgpu');
    backendBadgeEl.classList.add('is-lost');
    store.setState({ capture: idleSnapshot(info) });

    const summary = /^The WebGPU device was lost/i.test(detail)
      ? detail.replace(/;\s*create a new engine/i, '')
      : `WebGPU device lost: ${detail}`;
    deviceLostTextEl.textContent = `${summary}. Click "Restart engine" to create a fresh GPU device.`;
    deviceLostNoticeEl.hidden = false;

    setTiming({ kind: 'lost' });
    resultsView.renderIdle('Device lost', 'WebGPU device was lost. Click "Restart engine" above to create a fresh engine.');
    compareView?.handleDeviceLost(detail);
  };

  /** @param {EngineInfo} info */
  const bindInfo = (info) => {
    const isWebGpu = info.backend === 'webgpu';
    backendBadgeEl.textContent = isWebGpu ? 'WebGPU' : (forceCpu ? 'CPU (?cpu)' : 'CPU fallback');
    backendBadgeEl.classList.toggle('is-webgpu', isWebGpu);
    backendBadgeEl.classList.remove('is-lost');
    deviceLostNoticeEl.hidden = true;
    deviceLostTextEl.textContent = '';

    if (!isWebGpu) {
      cpuNoticeTextEl.textContent = forceCpu
        ? `Running on the CPU reference engine via ?cpu (up to ${info.maxQubits} qubits). `
        : `WebGPU unavailable in this browser; running on the CPU reference engine (up to ${info.maxQubits} qubits). `;
      cpuNoticeEl.hidden = false;
    } else {
      cpuNoticeEl.hidden = true;
    }

    rail.bindInfo(info, true);
    compareView?.bindInfo(info);
    setTiming({ kind: 'empty', info });
  };

  const session = createSession({
    forceCpu,
    store,
    onInfo: bindInfo,
    onLost: handleDeviceLost,
    onFlightChange: (busy, mode) => {
      rail.setFlightState(busy || compareSuiteRunning, mode);
      compareView?.setExternalBusy(busy && !compareSuiteRunning);
      confirmLargeBtn.disabled = busy || compareSuiteRunning;
      cancelLargeBtn.disabled = busy || compareSuiteRunning;
    },
  });

  /** @param {number} [maxQubits] @returns {Promise<EngineInfo>} */
  const restartEngineShared = async (maxQubits) => {
    const nextInfo = await session.restart(maxQubits);
    store.setState({ capture: idleSnapshot(nextInfo) });
    rail.clearFieldErrors();
    editor.clearError();
    if (maxQubits === undefined) {
      rail.setStatus('Engine restarted.');
      const parsed = session.parse(editor.getValue());
      rail.setCircuitQubits(parsed.circuit?.numQubits ?? estimateDeclaredQubits(editor.getValue()));
      lastRunSource = null;
      resultsView.renderIdle('Ready', 'Engine restarted. Choose a circuit and press Run (Ctrl+Enter).');
    }
    return nextInfo;
  };

  compareView = createCompareView(
    {
      lcdScreen: byId('compare-lcd-screen'),
      captureHeader: byId('compare-capture-header'),
      cpuNotice: byId('compare-cpu-notice'),
      cpuNoticeText: byId('compare-cpu-notice-text'),
      lostNotice: byId('compare-lost-notice'),
      lostText: byId('compare-lost-text'),
      restartBtn: /** @type {HTMLButtonElement} */ (byId('compare-restart-btn')),
      runBtn: /** @type {HTMLButtonElement} */ (byId('compare-run-btn')),
      cancelBtn: /** @type {HTMLButtonElement} */ (byId('compare-cancel-btn')),
      status: byId('compare-status'),
      progressStrip: byId('compare-progress-strip'),
      progressText: byId('compare-progress-text'),
      progressMeta: byId('compare-progress-meta'),
      progressFill: byId('compare-progress-fill'),
      refLine: byId('compare-ref-line'),
      refMethod: byId('compare-ref-method'),
      refNote: byId('compare-ref-note'),
      familiesRoot: byId('compare-families'),
      optInDialog: /** @type {HTMLDialogElement} */ (byId('compare-optin-dialog')),
      optInTitle: byId('compare-optin-title'),
      optInBody: byId('compare-optin-body'),
      optInConfirmBtn: /** @type {HTMLButtonElement} */ (byId('compare-optin-confirm-btn')),
      optInCancelBtn: /** @type {HTMLButtonElement} */ (byId('compare-optin-cancel-btn')),
    },
    {
      forceCpu,
      session,
      onRestartEngine: restartEngineShared,
      onSuiteRunningChange: (active) => {
        compareSuiteRunning = active;
        rail.setFlightState(active || session.isBusy(), 'benchmark');
        confirmLargeBtn.disabled = active || session.isBusy();
        cancelLargeBtn.disabled = active || session.isBusy();
      },
    },
  );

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
        clearLargeQubitConfirm();
        const parsed = session.parse(editor.getValue());
        rail.setCircuitQubits(parsed.circuit?.numQubits ?? estimateDeclaredQubits(editor.getValue()));
        updateQubitEstimate();
      },
      onRunShortcut: () => {
        if (!session.isBusy()) void runCurrent();
      },
    },
  );

  const updateQubitEstimate = () => {
    if (!activeBenchmark) {
      rail.setQubitEstimate(null);
      return;
    }
    const info = session.getInfo();
    const est = estimateScaledTime(benchmarkHistory, {
      adapter: info.adapter,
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
    clearLargeQubitConfirm();
    rail.setExample(ex.id, ex.description);
    editor.setValue(ex.qasm);
    const parsed = session.parse(ex.qasm);
    rail.setCircuitQubits(parsed.circuit?.numQubits ?? estimateDeclaredQubits(ex.qasm));
    updateQubitEstimate();
  };

  /** @param {BenchFamily} family @param {number} qubits */
  const loadBenchmark = (family, qubits) => {
    const info = session.getInfo();
    const maxAllowed = canOptIn(info) ? info.optInMaxQubits : info.maxQubits;
    const clamped = Math.max(2, Math.min(maxAllowed, qubits));
    activeBenchmark = { family, qubits: clamped };
    lastBenchmarkQubits = clamped;
    clearLargeQubitConfirm();
    editor.clearError();
    editor.setValue(benchmarkQasm(family, clamped));
    rail.setCircuitQubits(clamped);
    rail.setFamilyDescription(benchmarkDescription(family, clamped, info));
    updateQubitEstimate();
  };

  /** @param {'run' | 'benchmark'} action */
  const parseForAction = (action) => {
    const info = session.getInfo();
    const source = editor.getValue();
    const parsed = session.parse(source);
    if (!parsed.circuit || parsed.errors.length > 0) {
      const firstError = parsed.errors[0] ?? { line: 1, col: 1, message: 'Failed to parse QASM.' };
      if (canOptIn(info) && firstError.message.includes('brings the total past the limit of')) {
        const req = activeBenchmark?.qubits ?? estimateDeclaredQubits(source);
        if (req !== null && req > info.maxQubits && req <= info.optInMaxQubits) {
          editor.clearError();
          showLargeQubitConfirm(req, action);
          return null;
        }
      }
      editor.showError(firstError, source);
      showLcd({
        kind: 'error',
        info,
        message: `Parse error at line ${firstError.line ?? 1}: ${firstError.message}`,
        previousState: lastTiming,
      });
      return null;
    }
    const n = parsed.circuit.numQubits;
    rail.setCircuitQubits(n);
    if (canOptIn(info) && n > info.maxQubits && n <= info.optInMaxQubits) {
      showLargeQubitConfirm(n, action);
      return null;
    }
    return { circuit: parsed.circuit, source };
  };

  const runCurrent = async () => {
    if (session.isBusy() || !rail.validateAll()) return;
    const info = session.getInfo();
    if (info.lost) {
      handleDeviceLost('the GPU device is no longer active');
      return;
    }
    clearLargeQubitConfirm();
    rail.setStatus(null);
    const ready = parseForAction('run');
    if (!ready) return;

    const { circuit, source } = ready;
    const n = circuit.numQubits;
    const vals = rail.getValues();
    const samplingAllowed = n <= info.maxSamplingQubits;
    const requestedShots = vals.shotsProvided && Number.isInteger(vals.shots) && (vals.shots ?? 0) > 0
      ? /** @type {number} */ (vals.shots)
      : 0;

    editor.clearError();
    if (lastTiming.kind === 'run' || lastTiming.kind === 'benchmark') {
      setTimingDimmed(telemetryEl, true);
    }
    showLcd({ kind: 'running', info, mode: 'run', label: `${n}q · ${circuit.ops.length} ops` });
    const started = performance.now();
    try {
      /** @type {{ shots?: number, seed?: number, readback: boolean, amplitudes: boolean, fuse: number }} */
      const opts = { readback: n <= info.maxTopQubits, amplitudes: true, fuse: vals.fuse };
      if (samplingAllowed && vals.shotsProvided) opts.shots = vals.shots;
      if (samplingAllowed && vals.seedProvided) opts.seed = vals.seed;

      const result = await session.run(circuit, opts);
      lastRunSource = source;
      store.setState({
        lastResult: result,
        capture: {
          backend: info.backend,
          adapter: info.adapter,
          lost: info.lost,
          gpuTimestamps: info.gpuTimestamps,
          mode: 'run',
          fusion: result.fusion,
        },
      });
      setTiming({ kind: 'run', info, circuit, result });
      resultsView.renderResult(info, result, samplingAllowed ? requestedShots : 0, vals.seed);
      rail.setStatus(`Done in ${((performance.now() - started) / 1000).toFixed(2)} s.`);
    } catch (err) {
      if (isDeviceLostError(err) || session.getInfo().lost) return;
      const message = err instanceof Error ? err.message : String(err);
      if (isAbortError(err)) {
        rail.setStatus('Run cancelled.');
        if (lastTiming.kind === 'run' || lastTiming.kind === 'benchmark') {
          renderTimingView(telemetryEl, timingMetaEl, { ...lastTiming, previous: true, cancelled: true, note: 'Run cancelled' }, lcdEls);
        } else {
          setTiming({ kind: 'empty', info, cancelled: true, note: 'Run cancelled' });
        }
        return;
      }
      setTimingDimmed(telemetryEl, false);
      showLcd({ kind: 'error', info, message, previousState: lastTiming });
      if (err instanceof RangeError) {
        if (/^shots\b/i.test(message)) rail.setFieldError('shots', message);
        else if (/^seed\b/i.test(message)) rail.setFieldError('seed', message);
        else if (/(numQubits|qubits)/i.test(message) && activeBenchmark !== null) rail.setFieldError('qubits', message);
        else editor.showRuntimeError(message);
        return;
      }
      editor.showError({ message }, source);
      rail.setStatus('Run failed.');
    }
  };

  const benchmarkCurrent = async () => {
    if (session.isBusy() || !rail.validateAll()) return;
    const info = session.getInfo();
    if (info.lost) {
      handleDeviceLost('the GPU device is no longer active');
      return;
    }
    clearLargeQubitConfirm();
    rail.setStatus(null);
    const ready = parseForAction('benchmark');
    if (!ready) return;

    const { circuit, source } = ready;
    const n = circuit.numQubits;
    const vals = rail.getValues();
    const reps = vals.reps;
    const warmup = vals.warmup;
    const matchedFamily = activeBenchmark && activeBenchmark.qubits === n ? activeBenchmark.family : null;
    const famLabel = matchedFamily ? (BENCH_FAMILIES.find((f) => f.id === matchedFamily)?.label ?? matchedFamily) : 'circuit';

    editor.clearError();
    /** @type {BenchmarkProgress | null} */
    let lastProgress = null;
    if (lastTiming.kind === 'run' || lastTiming.kind === 'benchmark') {
      setTimingDimmed(telemetryEl, true);
    }
    showLcd({ kind: 'running', info, mode: 'benchmark', label: `${famLabel} ${n}q`, progress: null });
    rail.setStatus(`Running ${famLabel} ${n}q · starting…`);

    const started = performance.now();
    try {
      const result = await session.benchmark(circuit, {
        reps,
        warmup,
        fuse: vals.fuse,
        onProgress: async (p) => {
          lastProgress = p;
          showLcd({ kind: 'running', info, mode: 'benchmark', label: `${famLabel} ${n}q`, progress: p });
          rail.setStatus(`Running ${famLabel} ${n}q · ${formatProgress(p)}`);
          await waitNextFrame();
        },
      });
      store.setState({
        lastResult: result,
        capture: {
          backend: info.backend,
          adapter: info.adapter,
          lost: info.lost,
          gpuTimestamps: info.gpuTimestamps,
          mode: 'benchmark',
          reps,
          warmup,
          fusion: result.fusion,
        },
      });
      setTiming({ kind: 'benchmark', info, family: matchedFamily, result, warmup });
      if (matchedFamily) {
        const idx = benchmarkHistory.findIndex(
          (e) => e.adapter === info.adapter
            && e.family === matchedFamily
            && e.numQubits === result.numQubits
            && e.fuse === vals.fuse,
        );
        const entry = {
          adapter: info.adapter,
          family: matchedFamily,
          numQubits: result.numQubits,
          fuse: vals.fuse,
          medianMs: result.medianMs,
          reps: result.reps,
        };
        if (idx >= 0) benchmarkHistory[idx] = entry;
        else benchmarkHistory.push(entry);
        if (info.backend === 'webgpu') {
          saveMeasurement({
            family: matchedFamily,
            n: result.numQubits,
            fuse: vals.fuse,
            medianMs: result.medianMs,
            reps: result.reps,
            adapter: info.adapter,
            date: new Date().toISOString().slice(0, 10),
          });
        }
        updateQubitEstimate();
      }
      if (lastRunSource !== null && lastRunSource !== source) {
        resultsView.setPrevious(true, 'Results from the previous run; the circuit has changed since.');
      }
      rail.setStatus(`Done in ${((performance.now() - started) / 1000).toFixed(2)} s.`);
    } catch (err) {
      if (isDeviceLostError(err) || session.getInfo().lost) return;
      const message = err instanceof Error ? err.message : String(err);
      if (isAbortError(err)) {
        const cancelMsg = formatCancelledAt(lastProgress);
        rail.setStatus(cancelMsg);
        if (lastTiming.kind === 'run' || lastTiming.kind === 'benchmark') {
          renderTimingView(telemetryEl, timingMetaEl, { ...lastTiming, previous: true, cancelled: true, note: cancelMsg }, lcdEls);
        } else {
          setTiming({ kind: 'empty', info, cancelled: true, note: cancelMsg });
        }
        return;
      }
      setTimingDimmed(telemetryEl, false);
      showLcd({ kind: 'error', info, message, previousState: lastTiming });
      if (err instanceof RangeError) {
        if (/^reps\b/i.test(message)) rail.setFieldError('reps', message);
        else if (/^warmup\b/i.test(message)) rail.setFieldError('warmup', message);
        else editor.showRuntimeError(message);
        return;
      }
      editor.showError({ message }, source);
      rail.setStatus('Benchmark failed.');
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
          const info = session.getInfo();
          const q = lastBenchmarkQubits ?? Math.min(8, info.maxQubits);
          rail.setBenchmarkQubits(q);
          loadBenchmark(rail.getFamily(), q);
        }
      },
      onFamilyChange: (family, qubits) => loadBenchmark(family, qubits),
      onExampleChange: (id) => loadExample(id),
      onBenchmarkQubitsChange: (qubits) => loadBenchmark(rail.getFamily(), qubits),
      onFusionChange: () => updateQubitEstimate(),
      onRun: () => void runCurrent(),
      onBenchmark: () => void benchmarkCurrent(),
      onCancel: () => {
        if (session.cancel()) rail.setStatus('Cancelling…');
      },
    },
  );

  confirmLargeBtn.addEventListener('click', async () => {
    if (session.isBusy() || !pendingLargeConfirm) return;
    const { qubits, targetCap, action } = pendingLargeConfirm;
    rail.setFlightState(true, action);
    rail.setStatus(`Enabling ${Math.min(targetCap, session.getInfo().optInMaxQubits)}-qubit GPU mode…`);
    try {
      const nextInfo = await session.restart(targetCap);
      clearLargeQubitConfirm();
      rail.setStatus(null);
      if (nextInfo.maxQubits < qubits) {
        editor.showRuntimeError(`This engine supports at most ${nextInfo.maxQubits} qubits.`);
        return;
      }
    } catch (err) {
      clearLargeQubitConfirm();
      rail.setStatus(null);
      if (!isDeviceLostError(err)) editor.showRuntimeError(err instanceof Error ? err.message : String(err));
      return;
    } finally {
      rail.setFlightState(false);
    }
    if (action === 'benchmark') void benchmarkCurrent();
    else void runCurrent();
  });

  cancelLargeBtn.addEventListener('click', clearLargeQubitConfirm);

  restartEngineBtn.addEventListener('click', async () => {
    if (session.isBusy() || compareSuiteRunning) return;
    restartEngineBtn.disabled = true;
    restartEngineBtn.textContent = 'Restarting…';
    try {
      await restartEngineShared();
    } catch (err) {
      deviceLostTextEl.textContent = `Failed to restart engine: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      restartEngineBtn.disabled = false;
      restartEngineBtn.textContent = 'Restart engine';
    }
  });

  window.addEventListener('focus', () => session.checkLostOnResume());
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) session.checkLostOnResume();
  });

  const info = await session.init();
  store.setState({ capture: idleSnapshot(info) });
  rail.setSource('qasm');
  editor.setVisible(true);
  loadExample(EXAMPLES[0].id);
  resultsView.renderIdle('Empty', 'Not run yet. Choose a circuit and press Run (Ctrl+Enter).');
  if (store.getState().view === 'compare') {
    compareView?.onViewActivated();
  }
}

main().catch((err) => {
  const errorPanel = document.getElementById('error-panel');
  if (errorPanel) {
    errorPanel.hidden = false;
    errorPanel.textContent = err instanceof Error ? err.message : String(err);
  }
});
