// @ts-check

import { bitstringDisplayLength, formatProb, formatSigned, indexToBitstring } from './format.js';

/** @typedef {import('../engine/api.js').BasisState} BasisState */

export const ROW_HEIGHT = 28;
export const HEADER_HEIGHT = 28;
export const MAX_DOM_ROWS = 200;
export const MAX_SCROLL_HEIGHT = 4_000_000;
const DEFAULT_VIEWPORT_HEIGHT = HEADER_HEIGHT + 12 * ROW_HEIGHT;

/** @typedef {{ maxDomRows?: number, maxScrollHeight?: number, rowHeight?: number, headerHeight?: number }} WindowOpts */
/** @typedef {{
 *    startRow: number,
 *    endRow: number,
 *    visibleCount: number,
 *    virtualHeight: number,
 *    maxScroll: number,
 *    maxStart: number,
 *    renderedCount: number,
 *  }} VirtualWindow */

/** Compute the visible slice and virtual scroll geometry for a fixed-height table.
 *  Caps rendered DOM rows at `maxDomRows` and spacer height at `maxScrollHeight` so
 *  2^20+ rows stay well inside every browser's element-height limit.
 *  @param {number} totalRows
 *  @param {number} viewportHeight
 *  @param {number} scrollTop
 *  @param {WindowOpts} [opts]
 *  @returns {VirtualWindow} */
export function computeVirtualWindow(totalRows, viewportHeight, scrollTop, opts = {}) {
  const rowH = opts.rowHeight ?? ROW_HEIGHT;
  const headH = opts.headerHeight ?? HEADER_HEIGHT;
  const maxDom = opts.maxDomRows ?? MAX_DOM_ROWS;
  const maxH = opts.maxScrollHeight ?? MAX_SCROLL_HEIGHT;

  if (totalRows <= 0) {
    return { startRow: 0, endRow: 0, visibleCount: 0, virtualHeight: headH, maxScroll: 0, maxStart: 0, renderedCount: 0 };
  }

  const bodyH = Math.max(rowH, viewportHeight - headH);
  const fullVisible = Math.max(1, Math.floor(bodyH / rowH));
  const visibleCount = Math.min(totalRows, maxDom, Math.max(1, Math.ceil(bodyH / rowH)));
  const maxStart = Math.max(0, totalRows - Math.min(maxDom, fullVisible));

  const rawHeight = headH + totalRows * rowH;
  const virtualHeight = Math.min(rawHeight, maxH);
  const maxScroll = Math.max(0, virtualHeight - viewportHeight);
  const clampedScroll = Math.max(0, Math.min(scrollTop, maxScroll));

  let startRow = 0;
  if (maxStart > 0 && maxScroll > 0) {
    startRow = rawHeight <= maxH
      ? Math.round(clampedScroll / rowH)
      : Math.round((clampedScroll / maxScroll) * maxStart);
  }
  startRow = Math.max(0, Math.min(maxStart, startRow));
  const endRow = Math.min(totalRows, startRow + visibleCount);

  return {
    startRow,
    endRow,
    visibleCount,
    virtualHeight,
    maxScroll,
    maxStart,
    renderedCount: endRow - startRow,
  };
}

/** Map a logical row index back to the `scrollTop` that places it at the top of the viewport.
 *  @param {number} row
 *  @param {number} totalRows
 *  @param {number} viewportHeight
 *  @param {WindowOpts} [opts]
 *  @returns {number} */
export function scrollTopForRow(row, totalRows, viewportHeight, opts = {}) {
  const win = computeVirtualWindow(totalRows, viewportHeight, 0, opts);
  if (win.maxStart <= 0 || win.maxScroll <= 0) return 0;
  const clamped = Math.max(0, Math.min(win.maxStart, Math.round(row)));
  const rowH = opts.rowHeight ?? ROW_HEIGHT;
  const headH = opts.headerHeight ?? HEADER_HEIGHT;
  const maxH = opts.maxScrollHeight ?? MAX_SCROLL_HEIGHT;
  const rawHeight = headH + totalRows * rowH;
  return rawHeight <= maxH
    ? Math.min(win.maxScroll, clamped * rowH)
    : Math.round((clamped / win.maxStart) * win.maxScroll);
}

/** Sort state indices descending by probability, then ascending by index.
 *  @param {Float32Array} probabilities @returns {Int32Array} */
function buildSortedIndices(probabilities) {
  const n = probabilities.length;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => probabilities[b] - probabilities[a] || a - b);
  return order;
}

/** @param {string} tag @param {string} className @param {string} [text] */
function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

/** Create a reusable virtualised amplitude table with pooled `<tr>` rows and keyboard scrolling.
 *  @param {HTMLElement} containerEl */
export function createVirtualTable(containerEl) {
  const controls = makeEl('div', 'vtable-controls');
  const sortBtn = /** @type {HTMLButtonElement} */ (makeEl('button', 'btn-secondary vtable-sort-btn', 'Sort by probability'));
  sortBtn.type = 'button';
  sortBtn.setAttribute('aria-pressed', 'false');
  const noteEl = makeEl('span', 'hint vtable-note');
  controls.append(noteEl, sortBtn);

  const viewport = makeEl('div', 'vtable-viewport');
  viewport.tabIndex = 0;
  viewport.setAttribute('role', 'region');
  viewport.setAttribute('aria-label', 'Amplitude table (arrow keys, Page Up/Down, Home, End to scroll)');

  const spacer = makeEl('div', 'vtable-spacer');
  const stage = makeEl('div', 'vtable-stage');
  const table = makeEl('table', 'vtable');

  const colgroup = document.createElement('colgroup');
  for (const cls of ['col-index', 'col-bitstring', 'col-prob', 'col-re', 'col-im']) {
    colgroup.appendChild(makeEl('col', cls));
  }

  const thead = document.createElement('thead');
  const headRow = document.createElement('tr');
  const thIndex = makeEl('th', 'num', 'Index');
  thIndex.setAttribute('scope', 'col');
  const thBits = makeEl('th', '', 'Bitstring');
  thBits.setAttribute('scope', 'col');
  const thProb = makeEl('th', 'num', 'Probability');
  thProb.setAttribute('scope', 'col');
  const thRe = makeEl('th', 'num', 'Re');
  thRe.setAttribute('scope', 'col');
  const thIm = makeEl('th', 'num', 'Im');
  thIm.setAttribute('scope', 'col');
  headRow.append(thIndex, thBits, thProb, thRe, thIm);
  thead.appendChild(headRow);

  const tbody = makeEl('tbody', 'vtable-tbody');
  table.append(colgroup, thead, tbody);
  stage.appendChild(table);
  spacer.appendChild(stage);
  viewport.appendChild(spacer);

  const footer = makeEl('div', 'vtable-footer mono');
  const emptyEl = makeEl('p', 'empty-note');
  emptyEl.hidden = true;

  containerEl.replaceChildren(controls, viewport, footer, emptyEl);

  /** @type {{
   *    mode: 'empty' | 'full' | 'top',
   *    numQubits: number,
   *    probabilities: Float32Array | null,
   *    amplitudes: Float32Array | null,
   *    top: BasisState[],
   *    sortByProb: boolean,
   *    sortedOrder: Int32Array | null,
   *    totalRows: number,
   *  }} */
  const state = {
    mode: 'empty',
    numQubits: 0,
    probabilities: null,
    amplitudes: null,
    top: [],
    sortByProb: false,
    sortedOrder: null,
    totalRows: 0,
  };

  /** @type {HTMLTableRowElement[]} */
  const rowPool = [];
  let currentStart = 0;
  let syncingScroll = false;

  /** @param {number} count */
  const ensurePool = (count) => {
    while (rowPool.length < count) {
      const tr = document.createElement('tr');
      tr.append(
        makeEl('td', 'num mono'),
        makeEl('td', 'mono'),
        makeEl('td', 'num mono'),
        makeEl('td', 'num mono'),
        makeEl('td', 'num mono'),
      );
      rowPool.push(tr);
    }
    while (tbody.children.length > count) tbody.lastElementChild?.remove();
    while (tbody.children.length < count) tbody.appendChild(rowPool[tbody.children.length]);
  };

  const getViewportHeight = () => viewport.clientHeight || DEFAULT_VIEWPORT_HEIGHT;

  /** @param {number} [explicitStart] */
  const render = (explicitStart) => {
    if (state.mode === 'empty' || state.totalRows === 0) {
      controls.hidden = true;
      viewport.hidden = true;
      footer.hidden = true;
      emptyEl.hidden = false;
      ensurePool(0);
      return;
    }

    controls.hidden = sortBtn.hidden && noteEl.hidden;
    viewport.hidden = false;
    footer.hidden = false;
    emptyEl.hidden = true;

    const prelim = computeVirtualWindow(state.totalRows, DEFAULT_VIEWPORT_HEIGHT, 0);
    spacer.style.height = `${prelim.virtualHeight}px`;

    const vpHeight = getViewportHeight();
    const win = computeVirtualWindow(state.totalRows, vpHeight, viewport.scrollTop);
    spacer.style.height = `${win.virtualHeight}px`;

    const startRow = explicitStart !== undefined
      ? Math.max(0, Math.min(win.maxStart, explicitStart))
      : win.startRow;
    currentStart = startRow;
    const endRow = Math.min(state.totalRows, startRow + win.visibleCount);
    const rendered = endRow - startRow;

    ensurePool(rendered);

    for (let i = 0; i < rendered; i++) {
      const logical = startRow + i;
      const tr = rowPool[i];
      const cells = tr.children;

      if (state.mode === 'full' && state.probabilities) {
        const idx = state.sortByProb && state.sortedOrder ? state.sortedOrder[logical] : logical;
        cells[0].textContent = String(idx);
        cells[1].textContent = indexToBitstring(idx, state.numQubits) || '∅';
        cells[2].textContent = formatProb(state.probabilities[idx]);
        if (state.amplitudes) {
          cells[3].textContent = formatSigned(state.amplitudes[2 * idx], 6);
          cells[4].textContent = formatSigned(state.amplitudes[2 * idx + 1], 6);
        } else {
          cells[3].textContent = '—';
          cells[4].textContent = '—';
        }
      } else {
        const s = state.top[logical];
        cells[0].textContent = String(s.index);
        cells[1].textContent = indexToBitstring(s.index, state.numQubits) || s.bitstring || '∅';
        cells[2].textContent = formatProb(s.probability);
        cells[3].textContent = formatSigned(s.re, 6);
        cells[4].textContent = formatSigned(s.im, 6);
      }
    }

    const orderLabel = state.mode === 'top'
      ? 'Sorted by probability'
      : (state.sortByProb ? 'Sorted by probability' : 'Index order');
    footer.textContent = `Rows ${startRow.toLocaleString()}–${(endRow - 1).toLocaleString()} `
      + `of ${state.totalRows.toLocaleString()} · ${orderLabel} · ${rendered} DOM rows (max ${MAX_DOM_ROWS})`;
  };

  /** @param {number} row */
  const scrollToRow = (row) => {
    if (state.totalRows === 0) return;
    const vpHeight = getViewportHeight();
    const win = computeVirtualWindow(state.totalRows, vpHeight, viewport.scrollTop);
    const clamped = Math.max(0, Math.min(win.maxStart, Math.round(row)));
    syncingScroll = true;
    viewport.scrollTop = scrollTopForRow(clamped, state.totalRows, vpHeight);
    render(clamped);
    syncingScroll = false;
  };

  viewport.addEventListener('scroll', () => {
    if (syncingScroll) return;
    render();
  });

  viewport.addEventListener('keydown', (e) => {
    if (state.totalRows === 0) return;
    const win = computeVirtualWindow(state.totalRows, getViewportHeight(), viewport.scrollTop);
    const page = Math.max(1, win.visibleCount - 1);
    /** @type {number | null} */
    let target = null;
    if (e.key === 'ArrowDown') target = currentStart + 1;
    else if (e.key === 'ArrowUp') target = currentStart - 1;
    else if (e.key === 'PageDown') target = currentStart + page;
    else if (e.key === 'PageUp') target = currentStart - page;
    else if (e.key === 'Home') target = 0;
    else if (e.key === 'End') target = win.maxStart;
    if (target === null) return;
    e.preventDefault();
    scrollToRow(target);
  });

  sortBtn.addEventListener('click', () => {
    if (state.mode !== 'full' || !state.probabilities) return;
    state.sortByProb = !state.sortByProb;
    if (state.sortByProb && !state.sortedOrder) {
      state.sortedOrder = buildSortedIndices(state.probabilities);
    }
    sortBtn.setAttribute('aria-pressed', state.sortByProb ? 'true' : 'false');
    sortBtn.textContent = state.sortByProb ? 'Index order' : 'Sort by probability';
    scrollToRow(0);
  });

  const updateBitsHeader = (/** @type {number} */ n) => {
    const dispLen = bitstringDisplayLength(n);
    table.classList.toggle('is-long-bits', dispLen > 20 && dispLen <= 30);
    table.classList.toggle('is-very-long-bits', dispLen > 30);
    if (n > 0) {
      const sub = makeEl('span', 'th-sub', ` (q${n - 1}…q0)`);
      thBits.replaceChildren(document.createTextNode('Bitstring'), sub);
    } else {
      thBits.textContent = 'Bitstring';
    }
  };

  return {
    /** @param {number} numQubits @param {Float32Array} probabilities @param {Float32Array | null} amplitudes */
    setFullState(numQubits, probabilities, amplitudes) {
      state.mode = 'full';
      state.numQubits = numQubits;
      state.probabilities = probabilities;
      state.amplitudes = amplitudes;
      state.top = [];
      state.sortByProb = false;
      state.sortedOrder = null;
      state.totalRows = probabilities.length;
      sortBtn.hidden = false;
      sortBtn.setAttribute('aria-pressed', 'false');
      sortBtn.textContent = 'Sort by probability';
      noteEl.hidden = false;
      noteEl.textContent = amplitudes
        ? `All ${probabilities.length.toLocaleString()} states`
        : `All ${probabilities.length.toLocaleString()} states (re/im unavailable)`;
      updateBitsHeader(numQubits);
      viewport.scrollTop = 0;
      render(0);
    },

    /** @param {number} numQubits @param {BasisState[]} states @param {string} note */
    setTopStates(numQubits, states, note) {
      state.mode = 'top';
      state.numQubits = numQubits;
      state.probabilities = null;
      state.amplitudes = null;
      state.top = states;
      state.sortByProb = false;
      state.sortedOrder = null;
      state.totalRows = states.length;
      sortBtn.hidden = true;
      noteEl.hidden = !note;
      noteEl.textContent = note;
      updateBitsHeader(numQubits);
      viewport.scrollTop = 0;
      render(0);
    },

    /** @param {string} message */
    setEmpty(message) {
      state.mode = 'empty';
      state.probabilities = null;
      state.amplitudes = null;
      state.top = [];
      state.sortedOrder = null;
      state.totalRows = 0;
      emptyEl.textContent = message;
      render();
    },

    scrollToRow,
  };
}
