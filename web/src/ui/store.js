// @ts-check

/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('./capture-header.js').CaptureSnapshot} CaptureSnapshot */
/** @typedef {'simulator' | 'compare'} ViewId */
/** @typedef {{
 *    view: ViewId,
 *    source: 'benchmark' | 'qasm',
 *    info: EngineInfo | null,
 *    capture: CaptureSnapshot | null,
 *    settings: Record<string, unknown>,
 *    lastResult: unknown,
 *    status: string,
 *  }} AppState */
/** @typedef {(state: Readonly<AppState>, prev: Readonly<AppState>) => void} Listener */

/** @returns {AppState} */
function defaultState() {
  return {
    view: 'simulator',
    source: 'qasm',
    info: null,
    capture: null,
    settings: {},
    lastResult: null,
    status: 'idle',
  };
}

/** Minimal observable store with no DOM dependencies.
 *  @param {Partial<AppState>} [initial] */
export function createStore(initial) {
  /** @type {AppState} */
  let state = { ...defaultState(), ...initial };
  /** @type {Set<Listener>} */
  const listeners = new Set();

  return {
    /** @returns {Readonly<AppState>} */
    getState() {
      return state;
    },

    /** @param {Partial<AppState> | ((curr: Readonly<AppState>) => Partial<AppState>)} patch */
    setState(patch) {
      const nextPatch = typeof patch === 'function' ? patch(state) : patch;
      const keys = /** @type {(keyof AppState)[]} */ (Object.keys(nextPatch));
      if (keys.every((k) => Object.is(state[k], nextPatch[k]))) return;
      const prev = state;
      state = { ...state, ...nextPatch };
      for (const listener of listeners) listener(state, prev);
    },

    /** @param {Listener} listener @returns {() => void} */
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

/** @typedef {ReturnType<typeof createStore>} Store */
