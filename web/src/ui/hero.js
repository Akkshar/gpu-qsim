// @ts-check
// Live hero for web/next.html: connects the five gate buttons to createEngine() and web/src/field/.
// Starts once, after the first paint. Nothing else runs on load.

import { createEngine, DeviceLostError } from '../engine/api.js';
import { MAX_FIELD_QUBITS } from '../field/layout.js';
import { createField } from '../field/cube.js';
import {
  backendLabel,
  createHeroRunner,
  formatCircuitReadout,
  formatMeasureReadout,
} from './hero-circuits.js';

/** @typedef {import('../engine/api.js').Engine} Engine */
/** @typedef {import('./hero-circuits.js').CircuitId} CircuitId */

const canvas = /** @type {HTMLCanvasElement | null} */ (document.getElementById('field'));
const logEl = /** @type {HTMLElement | null} */ (document.getElementById('hero-log'));
const qubitsEl = document.getElementById('hero-qubits');
const ampsEl = document.getElementById('hero-amps');
const buttons = /** @type {HTMLButtonElement[]} */ ([...document.querySelectorAll('[data-op]')]);

const forceCpu = new URLSearchParams(location.search).has('cpu');
/** @type {Engine | null} */
let engine = null;
/** @type {string} */
let fieldNote = '';

/** @param {string} message @param {boolean} [isError] */
function setLog(message, isError = false) {
  if (!logEl) return;
  logEl.textContent = fieldNote && !isError ? `${message} ${fieldNote}` : message;
  logEl.classList.toggle('is-error', isError);
}

/** @param {CircuitId | null} activeId */
function setPressed(activeId) {
  for (const btn of buttons) {
    if (btn.dataset.op === 'measure') continue;
    btn.setAttribute('aria-pressed', String(btn.dataset.op === activeId));
  }
}

/** @param {number} n */
function syncHeroCounts(n) {
  if (qubitsEl) qubitsEl.textContent = String(n);
  if (ampsEl) ampsEl.textContent = (2 ** n).toLocaleString('en');
}

const field = canvas
  ? createField(canvas, {
      onStatus(status, reason) {
        fieldNote = status === 'ready' ? '' : reason || 'WebGL2 is unavailable, so the field is off.';
      },
    })
  : null;

const quietSelectors = ['.bar', '.hero-copy', '.legend', '#doubling .chapter-copy', '#pairs .chapter-copy'];
let quietRaf = 0;
function updateQuiet() {
  quietRaf = 0;
  if (!field) return;
  const rects = quietSelectors
    .map((sel) => document.querySelector(sel)?.getBoundingClientRect())
    .filter((r) => r != null && r.width > 0 && r.height > 0)
    .map((r) => ({ left: r.left, right: r.right, top: r.top, bottom: r.bottom }));
  field.setQuiet(rects);
  // beside the text on a wide page, above it on a phone
  if (matchMedia('(max-width: 820px)').matches) field.setPlace(0, 0.42, 1.05);
  else field.setPlace(0.46, 0.04, 0.8);
}
function scheduleQuiet() {
  if (!quietRaf) quietRaf = requestAnimationFrame(updateQuiet);
}

/** Ensure we have a live engine (re-creating automatically after device loss). @returns {Promise<Engine>} */
async function ensureEngine() {
  if (!engine || engine.info.lost) {
    engine?.dispose();
    engine = await createEngine(forceCpu ? { prefer: 'cpu' } : undefined);
    syncHeroCounts(Math.min(MAX_FIELD_QUBITS, engine.info.maxReadbackQubits));
  }
  return engine;
}

const runner = createHeroRunner({
  async runCircuit(circuit, opts) {
    const eng = await ensureEngine();
    const result = await eng.run(circuit, opts);
    return { result, info: eng.info };
  },
  async getNumQubits() {
    const eng = await ensureEngine();
    return Math.min(MAX_FIELD_QUBITS, eng.info.maxReadbackQubits);
  },
  onCommit(commit) {
    // Commit wires, state/collapse, button state and readout synchronously so they never diverge.
    if (commit.kind === 'circuit') {
      field?.setCircuit(commit.gates, commit.circuit.numQubits);
      field?.setState(commit.amplitudes, commit.circuit.numQubits);
      setPressed(commit.id);
      setLog(
        formatCircuitReadout({
          id: commit.id,
          numQubits: commit.circuit.numQubits,
          gateCount: commit.circuit.ops.length,
          totalMs: commit.result.timings.totalMs,
          backend: backendLabel(commit.info, forceCpu),
        }),
      );
    } else {
      field?.setCircuit(commit.gates, commit.circuit.numQubits);
      field?.collapse(commit.outcomeIndex);
      setPressed(null);
      setLog(
        formatMeasureReadout({
          index: commit.outcomeIndex,
          numQubits: commit.circuit.numQubits,
          probability: commit.probability,
          gateCount: commit.circuit.ops.length,
          totalMs: commit.result.timings.totalMs,
          backend: backendLabel(commit.info, forceCpu),
          repeated: commit.repeated,
        }),
      );
    }
    scheduleQuiet();
  },
  onError(err) {
    if (err instanceof DeviceLostError || (err instanceof Error && err.name === 'DeviceLostError')) {
      engine = null;
    }
    const msg = err instanceof Error ? err.message : String(err);
    setLog(`Run failed: ${msg}`, true);
  },
});

for (const btn of buttons) {
  btn.addEventListener('click', () => {
    const op = btn.dataset.op;
    if (op === 'measure') runner.enqueue({ kind: 'measure' });
    else if (op === 'qft' || op === 'super' || op === 'ghz' || op === 'random') runner.enqueue({ kind: 'circuit', id: op });
  });
}

window.addEventListener('resize', scheduleQuiet, { passive: true });
window.addEventListener('scroll', scheduleQuiet, { passive: true });
window.addEventListener('pagehide', () => {
  field?.dispose();
  engine?.dispose();
});

// Start once after the first paint. Nothing else runs on load.
requestAnimationFrame(() => {
  requestAnimationFrame(() => {
    updateQuiet();
    runner.enqueue({ kind: 'circuit', id: 'qft' });
  });
});
