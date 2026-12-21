// @ts-check

import { MAX_BARS, renderHistogram } from './charts.js';
import { bitstringDisplayLength, formatBitstring, formatByteSize, formatHistProb } from './format.js';
import { createVirtualTable } from './virtual-table.js';

/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('../engine/api.js').RunResult} RunResult */
/** @typedef {'full' | 'top-only' | 'timings-only'} ResultsMode */

/** Choose the results layout strictly from `engine.info` limits.
 *  @param {Pick<EngineInfo, 'maxReadbackQubits' | 'maxTopQubits' | 'maxSamplingQubits'>} info
 *  @param {number} numQubits
 *  @param {boolean} hasCounts
 *  @returns {{ mode: ResultsMode, showCounts: boolean, countsAllowed: boolean }} */
export function selectResultsLayout(info, numQubits, hasCounts) {
  /** @type {ResultsMode} */
  const mode = numQubits <= info.maxReadbackQubits
    ? 'full'
    : numQubits <= info.maxTopQubits
      ? 'top-only'
      : 'timings-only';
  const countsAllowed = numQubits <= info.maxSamplingQubits;
  return { mode, showCounts: countsAllowed && hasCounts, countsAllowed };
}

/** Single notice explaining what is and isn't read back above `info.maxReadbackQubits`.
 *  Returns null at or below `info.maxReadbackQubits`.
 *  @param {Pick<EngineInfo, 'maxReadbackQubits' | 'maxTopQubits' | 'maxSamplingQubits'>} info
 *  @param {number} numQubits
 *  @returns {string | null} */
export function formatResultsLimitNotice(info, numQubits) {
  if (numQubits <= info.maxReadbackQubits) return null;
  if (numQubits <= info.maxTopQubits) {
    if (numQubits <= info.maxSamplingQubits) {
      return `Above ${info.maxReadbackQubits} qubits, full probabilities aren't read back; `
        + `top ${MAX_BARS} states and sampled counts are.`;
    }
    return `Above ${info.maxReadbackQubits} qubits, full probabilities aren't read back; `
      + `top ${MAX_BARS} states are (sampling is limited to ${info.maxSamplingQubits} qubits).`;
  }
  if (numQubits <= info.maxSamplingQubits) {
    return `Above ${info.maxReadbackQubits} qubits, full probabilities aren't read back; `
      + `top states are limited to ${info.maxTopQubits} qubits, but sampled counts are read back.`;
  }
  return null;
}

/** Sort and bound sampled counts to at most `maxBars` outcomes.
 *  @param {Record<string, number>} counts
 *  @param {number} [maxBars]
 *  @param {number} [fallbackShots]
 *  @returns {{ shown: [string, number][], extraCount: number, totalOutcomes: number, totalShots: number, maxCount: number }} */
export function summarizeCounts(counts, maxBars = MAX_BARS, fallbackShots = 0) {
  const entries = Object.entries(counts).sort(
    (a, b) => b[1] - a[1] || a[0].localeCompare(b[0]),
  );
  const totalShots = entries.reduce((sum, [, count]) => sum + count, 0) || fallbackShots;
  const shown = entries.slice(0, Math.max(0, maxBars));
  const maxCount = shown.length > 0 ? Math.max(...shown.map(([, count]) => count), 1) : 1;
  return {
    shown,
    extraCount: Math.max(0, entries.length - shown.length),
    totalOutcomes: entries.length,
    totalShots,
    maxCount,
  };
}

/** Manages the results section (histogram, virtualised table, counts, timings-only notice).
 *  @param {{
 *    resultsPanel: HTMLElement,
 *    resultsMeta: HTMLElement,
 *    previousNote: HTMLElement,
 *    limitNotice: HTMLElement,
 *    benchmarkOnlyPanel: HTMLElement,
 *    benchmarkOnlyMeta: HTMLElement,
 *    benchmarkOnlyText: HTMLElement,
 *    resultsSplit: HTMLElement,
 *    histogramMeta: HTMLElement,
 *    histogram: HTMLElement,
 *    amplitudesHeading: HTMLElement,
 *    amplitudesView: HTMLElement,
 *    countsSection: HTMLElement,
 *    countsMeta: HTMLElement,
 *    countsBody: HTMLElement,
 *  }} els */
export function createResultsView(els) {
  const vtable = createVirtualTable(els.amplitudesView);

  /** @param {string} metaText @param {string} message */
  const renderIdle = (metaText, message) => {
    els.resultsPanel.classList.remove('is-previous');
    els.previousNote.hidden = true;
    els.previousNote.textContent = '';
    els.limitNotice.hidden = true;
    els.limitNotice.textContent = '';
    els.benchmarkOnlyPanel.hidden = true;
    els.resultsSplit.hidden = false;
    els.resultsSplit.classList.remove('is-wide-bits');
    els.countsSection.hidden = true;
    els.countsBody.replaceChildren();
    els.resultsMeta.textContent = '';
    els.histogramMeta.textContent = metaText;
    const p = document.createElement('p');
    p.className = 'empty-note';
    p.textContent = message;
    els.histogram.replaceChildren(p);
    els.amplitudesHeading.textContent = 'Amplitudes';
    vtable.setEmpty(message);
  };

  /** @param {EngineInfo} info @param {RunResult} result @param {number} requestedShots @param {number | undefined} seed */
  const renderResult = (info, result, requestedShots, seed) => {
    const n = result.numQubits;
    const hasCounts = requestedShots > 0 || result.counts !== null;
    const layout = selectResultsLayout(info, n, hasCounts);

    els.resultsPanel.classList.remove('is-previous');
    els.previousNote.hidden = true;
    els.previousNote.textContent = '';
    const limitNotice = formatResultsLimitNotice(info, n);
    if (limitNotice) {
      els.limitNotice.textContent = limitNotice;
      els.limitNotice.hidden = false;
    } else {
      els.limitNotice.textContent = '';
      els.limitNotice.hidden = true;
    }

    // Timings-only mode above info.maxTopQubits.
    if (layout.mode === 'timings-only') {
      const size = formatByteSize(info.stateBytes(n));
      els.benchmarkOnlyPanel.hidden = false;
      els.benchmarkOnlyMeta.textContent = `${n}q · ${size} state · timings only`;
      const shotsNote = requestedShots > 0 && !layout.countsAllowed
        ? ` Sampling is limited to ${info.maxSamplingQubits} qubits (${requestedShots.toLocaleString()} requested shots not run).`
        : '';
      els.benchmarkOnlyText.textContent =
        `Timings only: n = ${n} is above this adapter's top-state limit of ${info.maxTopQubits} qubits.`
        + shotsNote;
      els.resultsSplit.hidden = true;
      els.resultsSplit.classList.remove('is-wide-bits');
      els.resultsMeta.textContent = `n = ${n} > maxTopQubits (${info.maxTopQubits}) · timings only`;
      els.histogram.replaceChildren();
      vtable.setEmpty('');
    } else {
      els.benchmarkOnlyPanel.hidden = true;
      els.resultsSplit.hidden = false;
      els.resultsSplit.classList.toggle('is-wide-bits', bitstringDisplayLength(n) > 30);

      const totalStates = 2 ** n;
      const limitLabel = layout.mode === 'full'
        ? `n = ${n} ≤ maxReadbackQubits (${info.maxReadbackQubits}) · ${totalStates.toLocaleString()} states`
        : `maxReadbackQubits (${info.maxReadbackQubits}) < n = ${n} ≤ maxTopQubits (${info.maxTopQubits}) · top states only`;
      els.resultsMeta.textContent = limitLabel;

      const top = result.top.slice(0, MAX_BARS);
      els.histogramMeta.textContent = top.length < totalStates
        ? `Top ${top.length} of ${totalStates.toLocaleString()} states · q(${Math.max(0, n - 1)})…q0`
        : `${top.length} state${top.length === 1 ? '' : 's'} · q(${Math.max(0, n - 1)})…q0`;

      if (top.length === 0) {
        const p = document.createElement('p');
        p.className = 'empty-note';
        p.textContent = 'No basis states above the probability threshold.';
        els.histogram.replaceChildren(p);
      } else {
        const bars = top.map((s) => {
          const grouped = formatBitstring(s.bitstring);
          return {
            label: grouped,
            value: s.probability,
            valueText: formatHistProb(s.probability),
            ariaLabel: `State ${grouped}: ${formatHistProb(s.probability)}`,
          };
        });
        els.histogram.replaceChildren(renderHistogram(bars, { maxBars: MAX_BARS }));
      }

      if (layout.mode === 'full' && result.probabilities !== null) {
        els.amplitudesHeading.textContent = 'Amplitudes (virtualised)';
        vtable.setFullState(n, result.probabilities, result.amplitudes);
      } else {
        els.amplitudesHeading.textContent = `Top ${top.length} States`;
        if (top.length === 0) vtable.setEmpty('No basis states above the probability threshold.');
        else vtable.setTopStates(n, top, limitNotice ? '' : `Full probabilities aren't read back above ${info.maxReadbackQubits} qubits.`);
      }
    }

    // Sampled counts (strictly bounded to MAX_BARS = 32 outcomes).
    if (!layout.showCounts) {
      els.countsSection.hidden = true;
      els.countsBody.replaceChildren();
      return;
    }

    els.countsSection.hidden = false;
    els.countsMeta.textContent = seed === undefined
      ? `${requestedShots.toLocaleString()} shots · random seed`
      : `${requestedShots.toLocaleString()} shots · seed ${seed}`;

    if (result.counts === null) {
      const p = document.createElement('p');
      p.className = 'empty-note';
      p.textContent = `Requested ${requestedShots.toLocaleString()} shots, but no sampled counts were returned.`;
      els.countsBody.replaceChildren(p);
      return;
    }

    const summary = summarizeCounts(result.counts, MAX_BARS, requestedShots);
    if (summary.shown.length === 0) {
      const p = document.createElement('p');
      p.className = 'empty-note';
      p.textContent = 'No counts returned.';
      els.countsBody.replaceChildren(p);
      return;
    }

    const bars = summary.shown.map(([bitstring, count]) => {
      const grouped = formatBitstring(bitstring);
      const pct = summary.totalShots > 0 ? ((count / summary.totalShots) * 100).toFixed(1) : '0.0';
      return {
        label: grouped,
        value: count,
        valueText: `${count} (${pct}%)`,
        ariaLabel: `State ${grouped}: ${count} of ${summary.totalShots} shots (${pct}%)`,
        fillClass: 'is-counts',
      };
    });

    const frag = document.createDocumentFragment();
    frag.appendChild(renderHistogram(bars, { maxBars: MAX_BARS, maxValue: summary.maxCount }));

    if (summary.extraCount > 0) {
      const more = document.createElement('p');
      more.className = 'timing-note mono counts-more';
      more.textContent = `and ${summary.extraCount.toLocaleString()} more outcome`
        + `${summary.extraCount === 1 ? '' : 's'}, ${summary.totalShots.toLocaleString()} shots`;
      frag.appendChild(more);
    }

    els.countsBody.replaceChildren(frag);
  };

  /** @param {boolean} isPrevious @param {string} [note] */
  const setPrevious = (isPrevious, note) => {
    els.resultsPanel.classList.toggle('is-previous', isPrevious);
    if (isPrevious && note) {
      els.previousNote.hidden = false;
      els.previousNote.textContent = note;
    } else {
      els.previousNote.hidden = true;
      els.previousNote.textContent = '';
    }
  };

  return { renderIdle, renderResult, setPrevious };
}
