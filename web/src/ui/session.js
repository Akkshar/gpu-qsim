// @ts-check

import { createEngine, DeviceLostError, OPT_IN_QUBITS } from '../engine/api.js';

/** @typedef {import('../engine/api.js').BenchmarkOptions} BenchmarkOptions */
/** @typedef {import('../engine/api.js').BenchmarkResult} BenchmarkResult */
/** @typedef {import('../engine/api.js').Circuit} Circuit */
/** @typedef {import('../engine/api.js').Engine} Engine */
/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('../engine/api.js').ParseResult} ParseResult */
/** @typedef {import('../engine/api.js').RunOptions} RunOptions */
/** @typedef {import('../engine/api.js').RunResult} RunResult */
/** @typedef {import('./store.js').Store} Store */

/** Whether `info` allows opting in above `defaultMaxQubits`.
 *  @param {EngineInfo} info @returns {boolean} */
export function canOptIn(info) {
  return info.optInMaxQubits > info.defaultMaxQubits;
}

/** Opt-in `maxQubits` argument for `createEngine()` covering `qubits`.
 *  @param {number} qubits @returns {number} */
export function optInCapFor(qubits) {
  return OPT_IN_QUBITS.find((cap) => qubits <= cap) ?? OPT_IN_QUBITS[OPT_IN_QUBITS.length - 1];
}

/** @param {unknown} err @returns {boolean} */
export function isDeviceLostError(err) {
  return err instanceof DeviceLostError || (err instanceof Error && err.name === 'DeviceLostError');
}

/** @param {unknown} err @returns {boolean} */
export function isAbortError(err) {
  return err instanceof Error && err.name === 'AbortError';
}

/** Manages the engine lifecycle (create, opt-in recreate, restart, dispose on pagehide)
 *  and enforces single-flight `run()` / `benchmark()` calls with one `AbortController`.
 *  @param {{
 *    forceCpu: boolean,
 *    store: Store,
 *    onInfo?: (info: EngineInfo) => void,
 *    onLost?: (message: string) => void,
 *    onFlightChange?: (busy: boolean, mode: 'run' | 'benchmark') => void,
 *  }} deps */
export function createSession({ forceCpu, store, onInfo, onLost, onFlightChange }) {
  /** @type {Engine | null} */
  let engine = null;
  let busy = false;
  /** @type {AbortController | null} */
  let activeAbort = null;

  /** @param {number} [maxQubits] @returns {Promise<Engine>} */
  const makeEngine = (maxQubits) => {
    /** @type {{ prefer?: 'cpu', maxQubits?: number }} */
    const opts = {};
    if (forceCpu) opts.prefer = 'cpu';
    if (maxQubits !== undefined) opts.maxQubits = maxQubits;
    return createEngine(Object.keys(opts).length > 0 ? opts : undefined);
  };

  /** @param {Engine} next */
  const attach = (next) => {
    engine = next;
    store.setState({ info: next.info });
    onInfo?.(next.info);
  };

  const requireEngine = () => {
    if (!engine) throw new Error('Engine is not initialized');
    return engine;
  };

  const onPageHide = (/** @type {PageTransitionEvent} */ e) => {
    if (e.persisted) return; // kept in the back/forward cache: Back must find a live engine
    engine?.dispose();
  };

  /** @template T @param {'run' | 'benchmark'} mode @param {(eng: Engine, signal: AbortSignal) => Promise<T>} fn */
  const singleFlight = async (mode, fn) => {
    const eng = requireEngine();
    if (busy) throw new Error('Another run is already in progress.');
    if (eng.info.lost) {
      onLost?.('the GPU device is no longer active');
      throw new DeviceLostError('The WebGPU device was lost');
    }
    const controller = new AbortController();
    activeAbort = controller;
    busy = true;
    store.setState({ status: 'running' });
    onFlightChange?.(true, mode);
    try {
      const result = await fn(eng, controller.signal);
      store.setState({ status: 'done' });
      return result;
    } catch (err) {
      if (isDeviceLostError(err) || eng.info.lost) {
        store.setState({ status: 'lost', info: eng.info });
        onLost?.(err instanceof Error ? err.message : String(err));
      } else if (isAbortError(err)) {
        store.setState({ status: 'cancelled' });
      } else {
        store.setState({ status: 'error' });
      }
      throw err;
    } finally {
      activeAbort = null;
      busy = false;
      onFlightChange?.(false, mode);
    }
  };

  return {
    async init() {
      const next = await makeEngine();
      window.addEventListener('pagehide', onPageHide);
      attach(next);
      return next.info;
    },

    /** Dispose the current engine and create a fresh one (optionally at an opt-in qubit cap).
     *  @param {number} [maxQubits] @returns {Promise<EngineInfo>} */
    async restart(maxQubits) {
      engine?.dispose();
      const next = await makeEngine(maxQubits);
      attach(next);
      store.setState({ status: 'idle' });
      return next.info;
    },

    /** @returns {EngineInfo} */
    getInfo() {
      return requireEngine().info;
    },

    /** @returns {boolean} */
    isBusy() {
      return busy;
    },

    /** @param {string} qasm @returns {ParseResult} */
    parse(qasm) {
      return requireEngine().parse(qasm);
    },

    /** @param {Circuit} circuit @param {Omit<RunOptions, 'signal'>} [opts] @returns {Promise<RunResult>} */
    run(circuit, opts) {
      return singleFlight('run', (eng, signal) => eng.run(circuit, { ...opts, signal }));
    },

    /** @param {Circuit} circuit @param {Omit<BenchmarkOptions, 'signal'>} [opts] @returns {Promise<BenchmarkResult>} */
    benchmark(circuit, opts) {
      return singleFlight('benchmark', (eng, signal) => eng.benchmark(circuit, { ...opts, signal }));
    },

    cancel() {
      if (!busy || !activeAbort) return false;
      activeAbort.abort();
      return true;
    },

    checkLostOnResume() {
      if (!busy && engine?.info.lost) {
        onLost?.('the GPU device was lost');
        return true;
      }
      return false;
    },

    dispose() {
      window.removeEventListener('pagehide', onPageHide);
      engine?.dispose();
    },
  };
}

/** @typedef {ReturnType<typeof createSession>} Session */
