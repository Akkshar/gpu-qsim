// @ts-check

import { BENCH_FAMILIES, BENCHMARK_LIMITS, CUDA_REFERENCE, MAX_FUSE_QUBITS, OPT_IN_QUBITS, stateBytes } from '../engine/api.js';
import { EXAMPLES } from './examples.js';
import { formatByteSize } from './format.js';
import { canOptIn } from './session.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {'qubits' | 'shots' | 'seed' | 'reps' | 'warmup'} FieldName */

// Contract bounds from web/src/engine/api.js RunOptions JSDoc (not yet exported as constants).
const MAX_SHOTS = 10_000_000;
const MAX_SEED = 4_294_967_295;
const MIN_BENCH_QUBITS = 2;

/** Read a numeric `<input>` without swallowing invalid text.
 *  @param {HTMLInputElement} input @returns {{ provided: boolean, value: number }} */
function readNum(input) {
  if (input.validity.badInput) return { provided: true, value: NaN };
  const raw = input.value.trim();
  if (raw === '') return { provided: false, value: NaN };
  return { provided: true, value: Number(raw) };
}

/** Validate an integer field value against `[min, max]`.
 *  @param {HTMLInputElement} input @param {string} label @param {number} min @param {number} max
 *  @param {boolean} optional @returns {string | null} */
function checkIntField(input, label, min, max, optional) {
  const { provided, value } = readNum(input);
  if (!provided) return optional ? null : `${label} must be an integer from ${min} to ${max.toLocaleString()}.`;
  if (!Number.isInteger(value) || value < min || value > max) {
    return `${label} must be an integer from ${min} to ${max.toLocaleString()}.`;
  }
  return null;
}

/** Manages the left control rail: source radios, fields, live validation, actions, and status.
 *  @param {{
 *    sourceBenchmark: HTMLInputElement,
 *    sourceQasm: HTMLInputElement,
 *    benchFamilyWrap: HTMLElement,
 *    benchFamilySelect: HTMLSelectElement,
 *    benchFamilyDesc: HTMLElement,
 *    exampleWrap: HTMLElement,
 *    exampleSelect: HTMLSelectElement,
 *    exampleDesc: HTMLElement,
 *    qubitInput: HTMLInputElement,
 *    qubitMemory: HTMLElement,
 *    qubitEstimate: HTMLElement,
 *    qubitError: HTMLElement,
 *    shotsInput: HTMLInputElement,
 *    shotsError: HTMLElement,
 *    shotsLimitNote: HTMLElement,
 *    seedInput: HTMLInputElement,
 *    seedError: HTMLElement,
 *    repsInput: HTMLInputElement,
 *    repsError: HTMLElement,
 *    warmupInput: HTMLInputElement,
 *    warmupError: HTMLElement,
 *    fusionSelect: HTMLSelectElement,
 *    fusionNote: HTMLElement,
 *    runBtn: HTMLButtonElement,
 *    benchBtn: HTMLButtonElement,
 *    cancelBtn: HTMLButtonElement,
 *    runStatus: HTMLElement,
 *  }} els
 *  @param {{
 *    onSourceChange: (source: 'benchmark' | 'qasm') => void,
 *    onFamilyChange: (family: BenchFamily, qubits: number) => void,
 *    onExampleChange: (id: string) => void,
 *    onBenchmarkQubitsChange: (qubits: number) => void,
 *    onFusionChange?: (fuse: number) => void,
 *    onRun: () => void,
 *    onBenchmark: () => void,
 *    onCancel: () => void,
 *  }} cb */
export function createRail(els, cb) {
  /** @type {EngineInfo | null} */
  let info = null;
  /** @type {'benchmark' | 'qasm'} */
  let source = 'qasm';
  let inFlight = false;
  /** @type {number | null} */
  let circuitQubits = null;
  /** @type {Record<FieldName, string | null>} */
  const errors = { qubits: null, shots: null, seed: null, reps: null, warmup: null };
  /** @type {Record<FieldName, { input: HTMLInputElement, error: HTMLElement }>} */
  const fields = {
    qubits: { input: els.qubitInput, error: els.qubitError },
    shots: { input: els.shotsInput, error: els.shotsError },
    seed: { input: els.seedInput, error: els.seedError },
    reps: { input: els.repsInput, error: els.repsError },
    warmup: { input: els.warmupInput, error: els.warmupError },
  };

  // Populate static family and example selects.
  const famOpts = BENCH_FAMILIES.map((f) => {
    const opt = document.createElement('option');
    opt.value = f.id;
    opt.textContent = f.label;
    return opt;
  });
  els.benchFamilySelect.replaceChildren(...famOpts);

  const exOpts = EXAMPLES.map((ex) => {
    const opt = document.createElement('option');
    opt.value = ex.id;
    opt.textContent = ex.label;
    return opt;
  });
  els.exampleSelect.replaceChildren(...exOpts);

  // Populate fusion select dynamically from MAX_FUSE_QUBITS (default Off = 0).
  const fuseOpts = [];
  const offOpt = document.createElement('option');
  offOpt.value = '0';
  offOpt.textContent = 'Off';
  fuseOpts.push(offOpt);
  for (let k = 1; k <= MAX_FUSE_QUBITS; k++) {
    const opt = document.createElement('option');
    opt.value = String(k);
    opt.textContent = String(k);
    fuseOpts.push(opt);
  }
  els.fusionSelect.replaceChildren(...fuseOpts);
  els.fusionSelect.value = '0';

  const syncFusionNote = () => {
    const k = Number(els.fusionSelect.value);
    if (k > 0) {
      els.fusionNote.textContent = `Strategy: ${CUDA_REFERENCE.meta.fuseMode}`;
      els.fusionNote.hidden = false;
    } else {
      els.fusionNote.textContent = '';
      els.fusionNote.hidden = true;
    }
  };
  syncFusionNote();

  // Set benchmark limits from BENCHMARK_LIMITS.
  els.repsInput.min = String(BENCHMARK_LIMITS.reps.min);
  els.repsInput.max = String(BENCHMARK_LIMITS.reps.max);
  els.repsInput.value = String(BENCHMARK_LIMITS.reps.default);
  els.warmupInput.min = String(BENCHMARK_LIMITS.warmup.min);
  els.warmupInput.max = String(BENCHMARK_LIMITS.warmup.max);
  els.warmupInput.value = String(BENCHMARK_LIMITS.warmup.default);
  els.shotsInput.min = '0';
  els.shotsInput.max = String(MAX_SHOTS);
  els.seedInput.min = '0';
  els.seedInput.max = String(MAX_SEED);

  const maxAllowedQubits = () => {
    if (!info) return MIN_BENCH_QUBITS;
    return canOptIn(info) ? info.optInMaxQubits : info.maxQubits;
  };

  /** @param {FieldName} name @param {string | null} message */
  const setFieldError = (name, message) => {
    errors[name] = message;
    const { input, error } = fields[name];
    if (!message) {
      error.hidden = true;
      error.textContent = '';
      input.removeAttribute('aria-invalid');
    } else {
      error.hidden = false;
      error.textContent = message;
      input.setAttribute('aria-invalid', 'true');
    }
  };

  const hasValidationError = () => Object.values(errors).some((msg) => msg !== null);

  const syncButtons = () => {
    const blocked = inFlight || Boolean(info?.lost) || hasValidationError();
    els.runBtn.disabled = blocked;
    els.benchBtn.disabled = blocked;
    els.cancelBtn.disabled = !inFlight;
  };

  const syncQubitMemory = () => {
    if (!info) {
      els.qubitMemory.textContent = '';
      return;
    }
    const raw = readNum(els.qubitInput);
    const n = source === 'benchmark'
      ? (Number.isInteger(raw.value) ? raw.value : null)
      : circuitQubits;
    if (n === null || n < 0 || !Number.isInteger(n)) {
      els.qubitMemory.textContent = source === 'qasm' ? 'From QASM source' : '';
      return;
    }
    if (n > maxAllowedQubits()) {
      els.qubitMemory.textContent = `Exceeds limit (${maxAllowedQubits()}q)`;
      return;
    }
    const mem = formatByteSize(info.stateBytes(n) || stateBytes(n));
    if (canOptIn(info) && n > info.maxQubits && n <= info.optInMaxQubits) {
      els.qubitMemory.textContent = `${mem} of state · opt-in confirm`;
    } else if (source === 'benchmark' && canOptIn(info)) {
      const steps = OPT_IN_QUBITS.filter((q) => q > info.maxQubits && q <= info.optInMaxQubits);
      els.qubitMemory.textContent = steps.length > 0
        ? `${mem} of state (opt-in: ${steps.join(', ')})`
        : `${mem} of state`;
    } else {
      els.qubitMemory.textContent = `${mem} of state`;
    }
  };

  const syncShotsControl = () => {
    if (!info) return;
    const canOptInSampling = canOptIn(info)
      && info.maxSamplingQubits === info.maxQubits
      && circuitQubits !== null
      && circuitQubits <= info.optInMaxQubits;
    const overLimit = circuitQubits !== null && circuitQubits > info.maxSamplingQubits && !canOptInSampling;
    els.shotsInput.disabled = overLimit || inFlight;
    if (canOptInSampling && circuitQubits !== null && circuitQubits > info.maxSamplingQubits) {
      els.shotsLimitNote.textContent = `Sampling runs after opt-in to ${circuitQubits} qubits.`;
      els.shotsLimitNote.hidden = false;
      els.shotsInput.removeAttribute('title');
      return;
    }
    if (!overLimit) {
      els.shotsLimitNote.hidden = true;
      els.shotsLimitNote.textContent = '';
      els.shotsInput.removeAttribute('title');
      return;
    }
    const { provided, value } = readNum(els.shotsInput);
    const pending = provided && Number.isInteger(value) && value > 0;
    const reason = pending
      ? `Sampling limited to ${info.maxSamplingQubits} qubits (${circuitQubits}q circuit; ${value.toLocaleString()} shots will not run).`
      : `Sampling limited to ${info.maxSamplingQubits} qubits (${circuitQubits}q circuit).`;
    els.shotsLimitNote.textContent = reason;
    els.shotsLimitNote.hidden = false;
    els.shotsInput.title = reason;
  };

  const validateAll = () => {
    if (!info) return false;
    setFieldError(
      'qubits',
      source === 'benchmark'
        ? checkIntField(els.qubitInput, 'Qubits', MIN_BENCH_QUBITS, maxAllowedQubits(), false)
        : null,
    );
    setFieldError(
      'shots',
      els.shotsInput.disabled
        ? null
        : checkIntField(els.shotsInput, 'Shots', 0, MAX_SHOTS, true),
    );
    setFieldError('seed', checkIntField(els.seedInput, 'Seed', 0, MAX_SEED, true));
    setFieldError(
      'reps',
      checkIntField(els.repsInput, 'Reps', BENCHMARK_LIMITS.reps.min, BENCHMARK_LIMITS.reps.max, false),
    );
    setFieldError(
      'warmup',
      checkIntField(els.warmupInput, 'Warm-up', BENCHMARK_LIMITS.warmup.min, BENCHMARK_LIMITS.warmup.max, false),
    );
    syncQubitMemory();
    syncButtons();
    return !hasValidationError();
  };

  /** @param {'benchmark' | 'qasm'} nextSource */
  const applySource = (nextSource) => {
    source = nextSource;
    const isBench = source === 'benchmark';
    els.sourceBenchmark.checked = isBench;
    els.sourceQasm.checked = !isBench;
    els.benchFamilyWrap.hidden = !isBench;
    els.exampleWrap.hidden = isBench;
    els.qubitInput.disabled = !isBench || inFlight;
    if (!isBench && circuitQubits !== null) {
      els.qubitInput.value = String(circuitQubits);
    }
    validateAll();
  };

  /** @param {EngineInfo} nextInfo @param {boolean} [keepQubits] */
  const bindInfo = (nextInfo, keepQubits = false) => {
    info = nextInfo;
    const maxQ = maxAllowedQubits();
    els.qubitInput.min = String(MIN_BENCH_QUBITS);
    els.qubitInput.max = String(maxQ);
    const current = Number.parseInt(els.qubitInput.value, 10);
    if (!keepQubits || !Number.isInteger(current)) {
      els.qubitInput.value = String(Math.min(8, maxQ));
    }
    applySource(source);
    syncShotsControl();
    validateAll();
  };

  // Wire events.
  els.sourceBenchmark.addEventListener('change', () => {
    if (!els.sourceBenchmark.checked || inFlight) return;
    applySource('benchmark');
    cb.onSourceChange('benchmark');
  });
  els.sourceQasm.addEventListener('change', () => {
    if (!els.sourceQasm.checked || inFlight) return;
    applySource('qasm');
    cb.onSourceChange('qasm');
  });
  els.benchFamilySelect.addEventListener('change', () => {
    if (inFlight) return;
    const family = /** @type {BenchFamily} */ (els.benchFamilySelect.value);
    const q = readNum(els.qubitInput).value;
    if (Number.isInteger(q)) cb.onFamilyChange(family, q);
  });
  els.exampleSelect.addEventListener('change', () => {
    if (inFlight) return;
    cb.onExampleChange(els.exampleSelect.value);
  });
  els.qubitInput.addEventListener('input', () => {
    validateAll();
    if (source === 'benchmark' && !errors.qubits) {
      cb.onBenchmarkQubitsChange(Number(els.qubitInput.value));
    }
  });
  for (const name of /** @type {FieldName[]} */ (['shots', 'seed', 'reps', 'warmup'])) {
    fields[name].input.addEventListener('input', () => {
      validateAll();
    });
  }
  els.fusionSelect.addEventListener('change', () => {
    syncFusionNote();
    cb.onFusionChange?.(Number(els.fusionSelect.value) || 0);
  });
  els.runBtn.addEventListener('click', () => cb.onRun());
  els.benchBtn.addEventListener('click', () => cb.onBenchmark());
  els.cancelBtn.addEventListener('click', () => cb.onCancel());

  return {
    bindInfo,
    validateAll,
    setFieldError(/** @type {FieldName} */ name, /** @type {string | null} */ msg) {
      setFieldError(name, msg);
      syncButtons();
    },
    clearFieldErrors() {
      for (const name of /** @type {FieldName[]} */ (Object.keys(errors))) {
        setFieldError(name, null);
      }
      syncButtons();
    },
    setSource(/** @type {'benchmark' | 'qasm'} */ next) {
      applySource(next);
    },
    getSource: () => source,
    getFamily: () => /** @type {BenchFamily} */ (els.benchFamilySelect.value),
    setExample(/** @type {string} */ id, /** @type {string} */ description) {
      els.exampleSelect.value = id;
      els.exampleDesc.textContent = description;
    },
    setFamilyDescription(/** @type {string} */ description) {
      els.benchFamilyDesc.textContent = description;
    },
    setBenchmarkQubits(/** @type {number} */ n) {
      els.qubitInput.value = String(n);
      validateAll();
    },
    setCircuitQubits(/** @type {number | null} */ n) {
      circuitQubits = n;
      if (source === 'qasm' && n !== null) els.qubitInput.value = String(n);
      syncQubitMemory();
      syncShotsControl();
    },
    setQubitEstimate(/** @type {string | null} */ text) {
      if (!text) {
        els.qubitEstimate.hidden = true;
        els.qubitEstimate.textContent = '';
      } else {
        els.qubitEstimate.hidden = false;
        els.qubitEstimate.textContent = text;
      }
    },
    setFlightState(/** @type {boolean} */ running, /** @type {'run' | 'benchmark'} */ mode = 'run') {
      inFlight = running;
      els.runBtn.textContent = running && mode === 'run' ? 'Running…' : 'Run';
      els.benchBtn.textContent = running && mode === 'benchmark' ? 'Benchmarking…' : 'Benchmark';
      els.cancelBtn.textContent = 'Cancel';
      els.sourceBenchmark.disabled = running;
      els.sourceQasm.disabled = running;
      els.benchFamilySelect.disabled = running;
      els.exampleSelect.disabled = running;
      els.qubitInput.disabled = running || source !== 'benchmark';
      els.seedInput.disabled = running;
      els.repsInput.disabled = running;
      els.warmupInput.disabled = running;
      els.fusionSelect.disabled = running;
      syncShotsControl();
      syncButtons();
    },
    setStatus(/** @type {string | null} */ message) {
      if (!message) {
        els.runStatus.hidden = true;
        els.runStatus.textContent = '';
      } else {
        els.runStatus.hidden = false;
        els.runStatus.textContent = message;
      }
    },
    getValues() {
      const shots = readNum(els.shotsInput);
      const seed = readNum(els.seedInput);
      const reps = readNum(els.repsInput);
      const warmup = readNum(els.warmupInput);
      const qubits = readNum(els.qubitInput);
      return {
        qubits: qubits.provided ? qubits.value : NaN,
        shotsProvided: shots.provided,
        shots: shots.provided ? shots.value : undefined,
        seedProvided: seed.provided,
        seed: seed.provided ? seed.value : undefined,
        reps: reps.provided ? reps.value : BENCHMARK_LIMITS.reps.default,
        warmup: warmup.provided ? warmup.value : BENCHMARK_LIMITS.warmup.default,
        fuse: Number(els.fusionSelect.value) || 0,
      };
    },
    setDisabledForLost() {
      els.runBtn.disabled = true;
      els.benchBtn.disabled = true;
      els.cancelBtn.disabled = true;
    },
  };
}

/** @typedef {ReturnType<typeof createRail>} Rail */
