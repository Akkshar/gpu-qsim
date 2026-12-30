// @ts-check

/** Normalize -0 to +0 and format with fixed decimals and explicit sign.
 *  @param {number} value @param {number} [digits] @returns {string} */
export function formatSigned(value, digits = 6) {
  const clean = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
  const sign = clean < 0 ? '-' : '+';
  return `${sign}${Math.abs(clean).toFixed(digits)}`;
}

/** Format a byte count cleanly in GiB, MiB, KiB, or B.
 *  @param {number} bytes @returns {string} */
export function formatByteSize(bytes) {
  const GiB = 1024 ** 3;
  const MiB = 1024 ** 2;
  if (bytes >= GiB) {
    const g = bytes / GiB;
    return Number.isInteger(g) ? `${g} GiB` : `${g.toFixed(2)} GiB`;
  }
  if (bytes >= MiB) {
    const m = bytes / MiB;
    return Number.isInteger(m) ? `${m} MiB` : `${m.toFixed(1)} MiB`;
  }
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KiB`;
  return `${bytes} B`;
}

/** Format milliseconds cleanly for display.
 *  @param {number} ms @returns {string} */
export function formatMs(ms) {
  if (ms < 0.01) return `${ms.toFixed(4)} ms`;
  if (ms < 10) return `${ms.toFixed(2)} ms`;
  return `${ms.toFixed(1)} ms`;
}

/** Format a basis-state probability for tables (scientific for tiny non-zero values).
 *  @param {number} value @returns {string} */
export function formatProb(value) {
  if (!Number.isFinite(value)) return '—';
  if (value === 0) return '0.000000';
  if (value < 1e-4) return value.toExponential(3);
  return value.toFixed(6);
}

/** Format a basis-state probability for histogram labels.
 *  @param {number} value @returns {string} */
export function formatHistProb(value) {
  if (!Number.isFinite(value)) return '—';
  if (value > 0 && value < 1e-4) return value.toExponential(2);
  return `${(value * 100).toFixed(2)}%`;
}

/** Group a q(n-1)…q0 bitstring in fours from the right (e.g. "10110010" -> "1011 0010").
 *  @param {string} bitstring @returns {string} */
export function formatBitstring(bitstring) {
  if (bitstring.length <= 4) return bitstring;
  /** @type {string[]} */
  const parts = [];
  for (let end = bitstring.length; end > 0; end -= 4) {
    parts.push(bitstring.slice(Math.max(0, end - 4), end));
  }
  return parts.reverse().join(' ');
}

/** Character length of a q(n-1)…q0 bitstring after grouping in fours from the right.
 *  @param {number} numQubits @returns {number} */
export function bitstringDisplayLength(numQubits) {
  if (numQubits <= 0) return 0;
  return numQubits + Math.floor((numQubits - 1) / 4);
}

/** Convert a state index to a q(n-1)…q0 bitstring grouped in fours from the right.
 *  @param {number} index @param {number} numQubits @returns {string} */
export function indexToBitstring(index, numQubits) {
  if (numQubits <= 0) return '';
  return formatBitstring(index.toString(2).padStart(numQubits, '0'));
}

/** What the fusion report says for a circuit that was too long to fuse.
 *  @param {number} limit @returns {string} */
export function formatFusionSkipped(limit) {
  return `fusion skipped: more than ${limit.toLocaleString('en')} gates`;
}
