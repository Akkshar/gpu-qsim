// @ts-check
// Pure maths for the phase field: where an amplitude's point sits, which index is its partner for a gate on
// one qubit, and what colour its phase gets. No DOM and no WebGL, so `node --test` can check it.
// Qubit order follows Qiskit: qubit 0 is the least significant bit of an index.

export const MAX_FIELD_QUBITS = 17;

/** Phase colours at 0, π/2, π and 3π/2 (sRGB, 0..255), the same four as the v5 prototype. */
export const PHASE_STOPS = /** @type {const} */ ([
  [255, 181, 46],
  [255, 79, 100],
  [76, 125, 255],
  [31, 214, 164],
]);

/** How many index bits go to each axis. 17 qubits give 64 x 64 x 32 points.
 * @param {number} n qubits, 0..MAX_FIELD_QUBITS
 * @returns {{ bx: number, by: number, bz: number }} */
export function axisBits(n) {
  if (!Number.isInteger(n) || n < 0 || n > MAX_FIELD_QUBITS) throw new RangeError(`qubits must be 0..${MAX_FIELD_QUBITS}`);
  const bx = Math.ceil(n / 3);
  const by = Math.ceil((n - bx) / 2);
  return { bx, by, bz: n - bx - by };
}

/** Grid cell of an index: x from the lowest bits, then y, then z.
 * @param {number} index
 * @param {number} n
 * @returns {[number, number, number]} */
export function cellOf(index, n) {
  const { bx, by } = axisBits(n);
  if (!Number.isInteger(index) || index < 0 || index >= 2 ** n) throw new RangeError('index out of range');
  return [index & ((1 << bx) - 1), (index >> bx) & ((1 << by) - 1), index >> (bx + by)];
}

/** Position of an index, in cube units: the longest side spans -1..1 and points are evenly spaced.
 * @param {number} index
 * @param {number} n
 * @returns {[number, number, number]} */
export function positionOf(index, n) {
  const { bx, by, bz } = axisBits(n);
  const half = Math.max(2 ** bx, 2 ** by, 2 ** bz) / 2;
  const c = cellOf(index, n);
  return [(c[0] + 0.5 - 2 ** bx / 2) / half, (c[1] + 0.5 - 2 ** by / 2) / half, (c[2] + 0.5 - 2 ** bz / 2) / half];
}

/** The index a gate on `qubit` pairs this one with: the same index with that bit flipped.
 * @param {number} index
 * @param {number} qubit
 * @param {number} n */
export function partnerOf(index, qubit, n) {
  if (!Number.isInteger(qubit) || qubit < 0 || qubit >= n) throw new RangeError('qubit out of range');
  if (!Number.isInteger(index) || index < 0 || index >= 2 ** n) throw new RangeError('index out of range');
  return index ^ (1 << qubit);
}

/** Phase of an amplitude as a fraction of a turn, 0 <= t < 1.
 * @param {number} re
 * @param {number} im */
export function phaseTurns(re, im) {
  const t = Math.atan2(im, re) / (2 * Math.PI);
  return t < 0 ? t + 1 : t;
}

/** Colour of a phase: the four stops, blended in linear-ish light (square of each channel) between them.
 * @param {number} re
 * @param {number} im
 * @returns {[number, number, number]} */
export function phaseColour(re, im) {
  const t = phaseTurns(re, im) * 4;
  const i = Math.floor(t) % 4;
  const f = t - Math.floor(t);
  const s = f * f * (3 - 2 * f);
  const a = PHASE_STOPS[i];
  const b = PHASE_STOPS[(i + 1) % 4];
  return /** @type {[number, number, number]} */ (a.map((v, k) => Math.round(Math.sqrt(v * v + (b[k] * b[k] - v * v) * s))));
}

/** Largest probability in an interleaved amplitude array, looking at the first 2^n amplitudes.
 * @param {Float32Array} amps
 * @param {number} n */
export function maxProbability(amps, n) {
  let m = 0;
  for (let i = 0, end = 2 * 2 ** n; i < end; i += 2) m = Math.max(m, amps[i] * amps[i] + amps[i + 1] * amps[i + 1]);
  return m;
}

/** Smooth 0..1 ease for a transition.
 * @param {number} t */
export function ease(t) {
  const c = Math.min(1, Math.max(0, t));
  return c * c * (3 - 2 * c);
}
