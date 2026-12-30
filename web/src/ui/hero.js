// @ts-check
// Live hero and scroll chapters for web/index.html: connects the five gate buttons, the two scroll
// chapters, the target-qubit slider and the pale-half transition to createEngine() and web/src/field/.
// Starts once, after the first paint. Nothing else runs on load.

import { OPT_IN_QUBITS } from '../engine/api.js';
import { MAX_FIELD_QUBITS } from '../field/layout.js';
import { createField } from '../field/cube.js';
import {
  backendLabel,
  createHeroRunner,
  formatCircuitReadout,
  formatMeasureReadout,
} from './hero-circuits.js';
import { doublingCopy, mix, partnerCopy, sceneForScroll, smoothstep } from './chapters.js';
import { createSession, isDeviceLostError } from './session.js';
import { createStore } from './store.js';
import { createRunner } from './runner.js';
import { createSpeedSection } from './speed.js';

/** @typedef {import('./hero-circuits.js').CircuitId} CircuitId */

const MAX_DOUBLING_QUBITS = OPT_IN_QUBITS[OPT_IN_QUBITS.length - 1];
const reducedMq = matchMedia('(prefers-reduced-motion: reduce)');
const mobileMq = matchMedia('(max-width: 820px)');

const canvas = /** @type {HTMLCanvasElement | null} */ (document.getElementById('field'));
const barEl = document.querySelector('.bar');
const paleEl = document.querySelector('.pale');
const logEl = /** @type {HTMLElement | null} */ (document.getElementById('hero-log'));
const qubitsEl = document.getElementById('hero-qubits');
const ampsEl = document.getElementById('hero-amps');
const buttons = /** @type {HTMLButtonElement[]} */ ([...document.querySelectorAll('[data-op]')]);

const dnEl = document.getElementById('dn');
const dcountEl = document.getElementById('dcount');
const dbytesEl = document.getElementById('dbytes');
const dnoteEl = document.getElementById('dnote');
const kInput = /** @type {HTMLInputElement | null} */ (document.getElementById('k'));
const kValEl = document.getElementById('kval');
const kStrideEl = document.getElementById('kstride');
const kBytesEl = document.getElementById('kbytes');
const kPairsEl = document.getElementById('kpairs');
const kAnnounceEl = document.getElementById('k-announce');
const plateEl = document.getElementById('plate');

const forceCpu = new URLSearchParams(location.search).has('cpu');
const store = createStore();
/** @type {string} */
let fieldNote = '';
let fieldQubits = MAX_FIELD_QUBITS;
let targetK = kInput ? Number(kInput.value) || 5 : 5;
let lastDoublingN = -1;
/** @type {{ amps: Float32Array, n: number } | null} */
let chapterState = null;
/** @type {{ amps: Float32Array, n: number, sparse: boolean } | null} */
let heroState = null;
let showingChapterState = false;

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

/** @param {boolean} [announce] */
function updatePartnerReadout(announce = false) {
  const info = partnerCopy(targetK, fieldQubits);
  targetK = info.k;
  if (kInput) {
    kInput.max = String(info.maxK);
    kInput.value = String(info.k);
    kInput.setAttribute('aria-valuetext', info.announcement);
  }
  if (kValEl) kValEl.textContent = info.valueText;
  if (kStrideEl) kStrideEl.textContent = info.strideText;
  if (kBytesEl) kBytesEl.textContent = info.bytesText;
  if (kPairsEl) kPairsEl.textContent = info.pairsText;
  if (announce && kAnnounceEl) kAnnounceEl.textContent = info.announcement;
}

/** @param {number} n */
function syncHeroCounts(n) {
  fieldQubits = n;
  if (qubitsEl) qubitsEl.textContent = String(n);
  if (ampsEl) ampsEl.textContent = (2 ** n).toLocaleString('en');
  updatePartnerReadout(false);
  lastDoublingN = -1;
}

const field = canvas
  ? createField(canvas, {
      onStatus(status, reason) {
        fieldNote = status === 'ready' ? '' : reason || 'WebGL2 is unavailable, so the field is off.';
      },
    })
  : null;

const darkQuiet = ['.bar', '.hero-copy', '.legend', '#doubling .count', '#doubling .note', '#pairs .note'];
const paleQuiet = ['.bar', '#run .section-head', '#run .runner-grid', '#speed .section-head', '#speed .speed-chart-wrap', '#speed .speed-fusion', '#speed .speed-compare', '.footer'];

/** Measure bounding boxes of page sections relative to document top. */
function measureSections() {
  const y = window.scrollY;
  const read = (/** @type {string} */ sel) => {
    const el = document.querySelector(sel);
    if (!el) return { top: 0, h: 0 };
    const r = el.getBoundingClientRect();
    return { top: r.top + y, h: r.height };
  };
  return {
    hero: read('.hero'),
    doubling: read('#doubling'),
    pairs: read('#pairs'),
    open: read('#open'),
    pale: read('.pale'),
  };
}

/** @param {boolean} isPale */
function updateQuiet(isPale) {
  if (!field) return;
  const rects = (isPale ? paleQuiet : darkQuiet)
    .flatMap((sel) => [...document.querySelectorAll(sel)].map((el) => el.getBoundingClientRect()))
    .filter((r) => r.width > 0 && r.height > 0)
    .map((r) => ({ left: r.left, right: r.right, top: r.top, bottom: r.bottom }));
  field.setQuiet(rects);
}

/** Ensure the cube uses a dense state during chapters and restores the hero state on #top.
 * @param {import('./chapters.js').SceneMode} mode */
function syncFieldStateForMode(mode) {
  if (!field || !heroState || !chapterState) return;
  const inChapter = mode === 'doubling' || mode === 'pairs' || mode === 'open';
  if (inChapter && heroState.sparse && !showingChapterState) {
    showingChapterState = true;
    field.setState(chapterState.amps, chapterState.n);
  } else if (mode === 'hero' && showingChapterState) {
    showingChapterState = false;
    field.setState(heroState.amps, heroState.n);
  }
}

/** Cube placement on a page wider than the phone layout. On the first screen it is above the text on an
 * upright screen, otherwise centred in the space to the right of the hero text and shrunk to fit it. The
 * chapters keep the usual place, because their panels don't follow the hero's layout.
 * @param {import('./chapters.js').SceneMode} mode
 * @returns {[number, number, number]} x, y, size as setPlace takes them */
function widePlace(mode) {
  if (mode !== 'hero') return [0.46, 0.04, 0.8];
  const copy = document.querySelector('.hero-copy')?.getBoundingClientRect();
  if (!copy || matchMedia('(orientation: portrait)').matches) return [0, 0.41, 0.78];
  const free = 1 - copy.right / innerWidth; // half the free width, where the canvas is 2 wide
  return [Math.max(0.46, 1 - free), 0.04, Math.min(0.8, (free * innerWidth) / innerHeight / 0.9)];
}

function applyScroll() {
  const reduced = reducedMq.matches;
  const mobile = mobileMq.matches;
  const s = sceneForScroll({
    scrollY: window.scrollY,
    viewH: window.innerHeight,
    reduced,
    sections: measureSections(),
    fieldQubits,
    maxDoublingQubits: MAX_DOUBLING_QUBITS,
    k: targetK,
  });

  if (s.shownQubits !== lastDoublingN) {
    lastDoublingN = s.shownQubits;
    const copy = doublingCopy(s.shownQubits, fieldQubits, MAX_DOUBLING_QUBITS);
    if (dnEl) dnEl.textContent = copy.qubitsLabel;
    if (dcountEl) dcountEl.textContent = copy.countText;
    if (dbytesEl) dbytesEl.textContent = copy.bytesText;
    if (dnoteEl) dnoteEl.textContent = copy.noteText;
  }

  barEl?.classList.toggle('is-pale', s.paleBar);
  const livePale = s.paleActive && field?.status === 'ready';
  document.documentElement.classList.toggle('is-pale', livePale);
  document.body.classList.toggle('is-pale', livePale);
  canvas?.classList.toggle('is-pale', livePale);
  paleEl?.classList.toggle('is-live', livePale);

  if (plateEl) {
    if (reduced) {
      plateEl.style.clipPath = '';
      plateEl.style.opacity = '';
      plateEl.classList.remove('is-clear');
      plateEl.classList.add('is-visible');
    } else {
      const yInset = mix(18, 0, smoothstep(0.35, 1, s.plateOpen));
      const xInset = mix(49.6, 0, s.plateOpen);
      plateEl.style.clipPath = `inset(${yInset}% ${xInset}%)`;
      plateEl.style.opacity = String(s.plateOpacity);
      plateEl.style.setProperty('--plate-w', mix(54, 128, s.plateOpen).toFixed(1));
      plateEl.classList.toggle('is-visible', s.plateOpacity > 0.005);
      plateEl.classList.toggle('is-clear', livePale);
    }
  }

  if (field) {
    syncFieldStateForMode(s.mode);
    field.setScroll(s.scroll);
    field.setGates(s.gates);
    field.setLight(s.light);
    if (s.mode === 'doubling') {
      field.setWires(s.wires);
      field.setPartners(null, s.cubeQubits);
    } else {
      field.setWires(null);
      field.setPartners(s.target, s.cubeQubits);
    }
    if (mobile) {
      if (s.mode === 'hero') {
        const aspect = window.innerWidth / Math.max(1, window.innerHeight);
        // Phones (aspect ~0.46) keep size 1.05 at y 0.42; cap fit on wider upright tablets (e.g. 820x1180)
        // so the cube stays above the headline at 47svh.
        const size = Math.min(1.05, 0.5 / Math.min(1, aspect));
        const y = size < 0.9 ? 0.46 : 0.42;
        field.setPlace(0, y, size);
      } else {
        const y = s.mode === 'pairs' ? 0.42 : 0.36;
        const size = s.mode === 'pairs' ? 0.72 : 0.88;
        field.setPlace(0, y, size);
      }
    } else if (s.mode === 'pairs') {
      field.setPlace(0.44, 0.04, 0.72);
    } else {
      const [x, y, size] = widePlace(s.mode);
      field.setPlace(x, y, size);
    }
    updateQuiet(livePale);
  }
}

let scrollRaf = 0;
function scheduleScroll() {
  if (!scrollRaf) scrollRaf = requestAnimationFrame(() => { scrollRaf = 0; applyScroll(); });
}

/** @type {ReturnType<typeof createRunner>} */
let circuitRunner;
/** @type {ReturnType<typeof createSpeedSection>} */
let speedSection;
let compareSuiteRunning = false;
/** A run the hero buttons started is in flight; they stay enabled, since the hero queues its clicks. */
let heroRunInFlight = false;

const session = createSession({
  forceCpu,
  store,
  onInfo(info) {
    syncHeroCounts(Math.min(MAX_FIELD_QUBITS, info.maxReadbackQubits));
    circuitRunner?.bindInfo(info);
    speedSection?.bindInfo(info);
    applyScroll();
  },
  onLost(message) {
    circuitRunner?.handleDeviceLost(message);
    speedSection?.handleDeviceLost(message);
  },
  onFlightChange(busy, mode) {
    circuitRunner?.setFlightState(busy || compareSuiteRunning, mode);
    speedSection?.setExternalBusy(busy && !compareSuiteRunning);
    for (const btn of buttons) btn.disabled = compareSuiteRunning || (busy && !heroRunInFlight);
  },
});

circuitRunner = createRunner({
  session,
  store,
  field,
  forceCpu,
  onLayoutChange: scheduleScroll,
});

speedSection = createSpeedSection({
  forceCpu,
  session,
  onRestartEngine: (maxQubits) => session.restart(maxQubits),
  onSuiteRunningChange(running) {
    compareSuiteRunning = running;
    if (running) field?.pause();
    else field?.resume();
    circuitRunner?.setFlightState(running || session.isBusy(), 'benchmark');
    for (const btn of buttons) btn.disabled = running;
    scheduleScroll();
  },
  onLayoutChange: scheduleScroll,
});

const runner = createHeroRunner({
  async runCircuit(circuit, opts) {
    heroRunInFlight = true;
    try {
      const result = await session.run(circuit, opts);
      return { result, info: session.getInfo() };
    } finally {
      heroRunInFlight = false;
    }
  },
  getNumQubits() {
    return Math.min(MAX_FIELD_QUBITS, session.getInfo().maxReadbackQubits);
  },
  onCommit(commit) {
    if (commit.kind === 'circuit') {
      const n = commit.circuit.numQubits;
      if (!chapterState || commit.id === 'qft') chapterState = { amps: commit.amplitudes, n };
      heroState = { amps: commit.amplitudes, n, sparse: commit.id === 'ghz' };
      showingChapterState = false;
      field?.setCircuit(commit.gates, n);
      field?.setState(commit.amplitudes, n);
      setPressed(commit.id);
      setLog(
        formatCircuitReadout({
          id: commit.id,
          numQubits: n,
          gateCount: commit.circuit.ops.length,
          totalMs: commit.result.timings.totalMs,
          backend: backendLabel(commit.info, forceCpu),
        }),
      );
    } else {
      const n = commit.circuit.numQubits;
      const basis = new Float32Array(2 * 2 ** n);
      basis[2 * commit.outcomeIndex] = 1;
      heroState = { amps: basis, n, sparse: true };
      showingChapterState = false;
      field?.setCircuit(commit.gates, n);
      field?.collapse(commit.outcomeIndex);
      setPressed(null);
      setLog(
        formatMeasureReadout({
          index: commit.outcomeIndex,
          numQubits: n,
          probability: commit.probability,
          gateCount: commit.circuit.ops.length,
          totalMs: commit.result.timings.totalMs,
          backend: backendLabel(commit.info, forceCpu),
          repeated: commit.repeated,
        }),
      );
    }
    applyScroll();
  },
  onError(err) {
    if (isDeviceLostError(err)) {
      circuitRunner.handleDeviceLost(err instanceof Error ? err.message : String(err));
    }
    const msg = err instanceof Error ? err.message : String(err);
    setLog(`Run failed: ${msg}`, true);
  },
});

for (const btn of buttons) {
  btn.addEventListener('click', () => {
    if (compareSuiteRunning) return;
    const op = btn.dataset.op;
    if (op === 'measure') runner.enqueue({ kind: 'measure' });
    else if (op === 'qft' || op === 'super' || op === 'ghz' || op === 'random') runner.enqueue({ kind: 'circuit', id: op });
  });
}

kInput?.addEventListener('input', () => {
  targetK = Number(kInput.value) || 0;
  updatePartnerReadout(true);
  applyScroll();
});

reducedMq.addEventListener('change', applyScroll);
window.addEventListener('resize', scheduleScroll, { passive: true });
window.addEventListener('scroll', () => applyScroll(), { passive: true });
window.addEventListener('hashchange', () => applyScroll(), { passive: true });
window.addEventListener('focus', () => session.checkLostOnResume());
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) session.checkLostOnResume();
});
window.addEventListener('pagehide', (e) => {
  if (e.persisted) return; // kept in the back/forward cache: Back must find a live page
  field?.dispose();
  session.dispose();
});

// Old links to the Compare tab (index.html#compare) now land on the speed section.
function followOldCompareLink() {
  if (location.hash !== '#compare') return;
  history.replaceState(null, '', `${location.pathname}${location.search}#speed`);
  document.getElementById('speed')?.scrollIntoView();
}
window.addEventListener('hashchange', followOldCompareLink);

// Populate initial readouts synchronously, create the shared engine, then run the hero state.
updatePartnerReadout(false);
applyScroll();
followOldCompareLink();
session.init().then((info) => {
  circuitRunner.init(info);
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      applyScroll();
      void runner.enqueue({ kind: 'circuit', id: 'qft' });
    });
  });
}).catch((err) => {
  setLog(`Engine failed to start: ${err instanceof Error ? err.message : String(err)}`, true);
});
