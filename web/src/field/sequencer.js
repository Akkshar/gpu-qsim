// @ts-check
// Orders the cube's animations. A state change moves the points to a new state and can be replaced by the
// next one at once. A collapse (a measurement) must finish, so anything submitted during one waits its turn
// and is applied afterwards, in order. Nothing is dropped. No DOM, so `node --test` can check it.

/** @typedef {{ kind: 'state' | 'collapse' }} Action */

/**
 * @template {Action} A
 * @param {{ duration: (a: A) => number }} opts duration in ms; 0 applies the action in the same tick.
 */
export function createSequencer({ duration }) {
  /** @type {A[]} */ const queue = [];
  /** @type {{ action: A, elapsed: number, length: number } | null} */ let current = null;

  /** @param {(a: A) => void} start called for each action as it begins */
  function pump(start) {
    while (!current && queue.length) {
      const action = /** @type {A} */ (queue.shift());
      const length = duration(action);
      start(action);
      if (length > 0) current = { action, elapsed: 0, length };
    }
  }

  return {
    /** Submit an action. `start` is called now if it can begin now, otherwise later from `tick`.
     * @param {A} action
     * @param {(a: A) => void} start */
    submit(action, start) {
      if (current && current.action.kind === 'state') current = null; // a move in flight is replaced, from where it is
      queue.push(action);
      pump(start);
    },
    /** Advance by dt ms; returns the progress 0..1 of the running action, or 1 when idle.
     * @param {number} dt
     * @param {(a: A) => void} start */
    tick(dt, start) {
      if (current) {
        current.elapsed += dt;
        if (current.elapsed >= current.length) current = null;
      }
      pump(start);
      return current ? current.elapsed / current.length : 1;
    },
    get busy() {
      return current !== null;
    },
    get pending() {
      return queue.length;
    },
  };
}
