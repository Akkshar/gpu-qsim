// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { bitstringDisplayLength, formatBitstring, formatByteSize, formatHistProb, formatMs, formatProb, formatSigned, indexToBitstring } from '../src/ui/format.js';
import { formatResultsLimitNotice, selectResultsLayout, summarizeCounts } from '../src/ui/results-view.js';
import { computeVirtualWindow, MAX_DOM_ROWS, MAX_SCROLL_HEIGHT, ROW_HEIGHT, HEADER_HEIGHT, scrollTopForRow } from '../src/ui/virtual-table.js';
import { MAX_BARS } from '../src/ui/charts.js';

test('formatBitstring groups q(n-1)..q0 in fours from the right', () => {
  assert.equal(formatBitstring(''), '');
  assert.equal(formatBitstring('0'), '0');
  assert.equal(formatBitstring('00'), '00');
  assert.equal(formatBitstring('1011'), '1011');
  assert.equal(formatBitstring('10110'), '1 0110');
  assert.equal(formatBitstring('10110010'), '1011 0010');
  assert.equal(formatBitstring('0'.repeat(20)), '0000 0000 0000 0000 0000');
  assert.equal(indexToBitstring(0b10110, 5), '1 0110');
  assert.equal(indexToBitstring(1, 20), '0000 0000 0000 0000 0001');
  assert.equal(indexToBitstring((1 << 20) - 1, 20), '1111 1111 1111 1111 1111');
  assert.equal(indexToBitstring(0, 0), '');
});

test('bitstring grouping and display length handle 21 to 30 qubits', () => {
  assert.equal(indexToBitstring(1, 24), '0000 0000 0000 0000 0000 0001');
  assert.equal(bitstringDisplayLength(24), indexToBitstring(0, 24).length);
  assert.equal(indexToBitstring(0b10101, 26), '00 0000 0000 0000 0000 0001 0101');
  assert.equal(bitstringDisplayLength(26), indexToBitstring(0, 26).length);
  assert.equal(indexToBitstring(0x0fffffff, 28), '1111 1111 1111 1111 1111 1111 1111');
  assert.equal(bitstringDisplayLength(28), indexToBitstring(0, 28).length);
  assert.equal(indexToBitstring(0x3fffffff, 30), '11 1111 1111 1111 1111 1111 1111 1111');
  assert.equal(bitstringDisplayLength(30), indexToBitstring(0, 30).length);
  assert.equal(bitstringDisplayLength(0), 0);
});

test('formatResultsLimitNotice reads limits from engine.info and returns null below maxReadbackQubits', () => {
  const gpuLike = { maxReadbackQubits: 12, maxTopQubits: 15, maxSamplingQubits: 14 };
  assert.equal(formatResultsLimitNotice(gpuLike, 12), null);
  assert.equal(
    formatResultsLimitNotice(gpuLike, 13),
    "Above 12 qubits, full probabilities aren't read back; top 32 states and sampled counts are.",
  );
  assert.equal(
    formatResultsLimitNotice(gpuLike, 15),
    "Above 12 qubits, full probabilities aren't read back; top 32 states are (sampling is limited to 14 qubits).",
  );
  assert.equal(formatResultsLimitNotice(gpuLike, 16), null);

  const samplingBeyondTop = { maxReadbackQubits: 10, maxTopQubits: 12, maxSamplingQubits: 14 };
  assert.equal(
    formatResultsLimitNotice(samplingBeyondTop, 13),
    "Above 10 qubits, full probabilities aren't read back; top states are limited to 12 qubits, but sampled counts are read back.",
  );
});

test('format helpers format probabilities, signed values, bytes, and ms', () => {
  assert.equal(formatProb(0), '0.000000');
  assert.equal(formatProb(0.5), '0.500000');
  assert.equal(formatProb(1 / (1 << 20)), '9.537e-7');
  assert.equal(formatHistProb(0.5), '50.00%');
  assert.equal(formatHistProb(0), '0.00%');
  assert.equal(formatHistProb(1 / (1 << 20)), '9.54e-7');
  assert.equal(formatSigned(-1e-12), '+0.000000');
  assert.equal(formatSigned(-0.25), '-0.250000');
  assert.equal(formatByteSize(512), '512 B');
  assert.equal(formatByteSize(8 * 1024 ** 2), '8 MiB');
  assert.equal(formatByteSize(2 * 1024 ** 3), '2 GiB');
  assert.equal(formatMs(6.412), '6.41 ms');
  assert.equal(formatMs(42.34), '42.3 ms');
});

test('selectResultsLayout reads every limit from engine.info', () => {
  const gpuLike = { maxReadbackQubits: 12, maxTopQubits: 15, maxSamplingQubits: 14 };
  assert.deepEqual(selectResultsLayout(gpuLike, 12, true), { mode: 'full', showCounts: true, countsAllowed: true });
  assert.deepEqual(selectResultsLayout(gpuLike, 13, true), { mode: 'top-only', showCounts: true, countsAllowed: true });
  assert.deepEqual(selectResultsLayout(gpuLike, 15, true), { mode: 'top-only', showCounts: false, countsAllowed: false });
  assert.deepEqual(selectResultsLayout(gpuLike, 16, true), { mode: 'timings-only', showCounts: false, countsAllowed: false });

  const samplingBeyondTop = { maxReadbackQubits: 10, maxTopQubits: 12, maxSamplingQubits: 14 };
  assert.deepEqual(selectResultsLayout(samplingBeyondTop, 13, true), { mode: 'timings-only', showCounts: true, countsAllowed: true });
  assert.deepEqual(selectResultsLayout(samplingBeyondTop, 13, false), { mode: 'timings-only', showCounts: false, countsAllowed: true });
});

test('summarizeCounts caps bars at MAX_BARS and reports remaining outcomes and total shots', () => {
  /** @type {Record<string, number>} */
  const counts = {};
  for (let i = 0; i < 100; i++) counts[i.toString(2).padStart(8, '0')] = i + 1;
  const s = summarizeCounts(counts, MAX_BARS, 0);
  assert.equal(s.shown.length, 32);
  assert.equal(s.extraCount, 68);
  assert.equal(s.totalOutcomes, 100);
  assert.equal(s.totalShots, (100 * 101) / 2);
  assert.equal(s.shown[0][1], 100);
  assert.equal(s.maxCount, 100);
});

test('computeVirtualWindow handles 2^20 rows with bounded DOM rows and spacer height', () => {
  const total = 1 << 20;
  const vpH = HEADER_HEIGHT + 12 * ROW_HEIGHT;

  const top = computeVirtualWindow(total, vpH, 0);
  assert.equal(top.startRow, 0);
  assert.equal(top.renderedCount, 12);
  assert.ok(top.renderedCount <= MAX_DOM_ROWS);
  assert.equal(top.virtualHeight, MAX_SCROLL_HEIGHT);

  const bottom = computeVirtualWindow(total, vpH, top.maxScroll);
  assert.equal(bottom.endRow, total);
  assert.equal(bottom.startRow, total - 12);
  assert.ok(bottom.renderedCount <= MAX_DOM_ROWS);

  const midScroll = scrollTopForRow(500_000, total, vpH);
  const mid = computeVirtualWindow(total, vpH, midScroll);
  assert.ok(Math.abs(mid.startRow - 500_000) <= 1, `expected ~500000, got ${mid.startRow}`);

  // Huge viewport must still cap DOM rows at MAX_DOM_ROWS.
  const huge = computeVirtualWindow(total, 10_000, 0);
  assert.equal(huge.renderedCount, MAX_DOM_ROWS);
});

test('computeVirtualWindow keeps small tables exact without scaling', () => {
  const vpH = HEADER_HEIGHT + 12 * ROW_HEIGHT;
  const win = computeVirtualWindow(4, vpH, 0);
  assert.equal(win.startRow, 0);
  assert.equal(win.endRow, 4);
  assert.equal(win.maxScroll, 0);
  assert.equal(win.virtualHeight, HEADER_HEIGHT + 4 * ROW_HEIGHT);
});
