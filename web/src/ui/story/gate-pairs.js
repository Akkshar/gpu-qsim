// @ts-check
// Pure helper for story scene 2: index pairs updated by a single-qubit gate.
// Matches Qiskit / include/qsim/circuit.hpp: qubit 0 is the least significant bit.

export const SCENE2_QUBITS = 4;

/** Return the amplitude stride 2^qubit for a single-qubit gate on `qubit`.
 *  @param {number} qubit @returns {number} */
export function gateStride(qubit) {
  if (!Number.isInteger(qubit) || qubit < 0 || qubit > 30) {
    throw new RangeError(`qubit must be an integer from 0 to 30, got ${qubit}`);
  }
  return 2 ** qubit;
}

/** Return the sorted list of (i, i + 2^qubit) basis-state index pairs updated when a single-qubit
 *  gate acts on `qubit` of a `numQubits`-qubit state vector (qubit 0 = least significant bit).
 *  @param {number} numQubits @param {number} qubit @returns {Array<[number, number]>} */
export function gatePairs(numQubits, qubit) {
  if (!Number.isInteger(numQubits) || numQubits < 1 || numQubits > 16) {
    throw new RangeError(`numQubits must be an integer from 1 to 16, got ${numQubits}`);
  }
  if (!Number.isInteger(qubit) || qubit < 0 || qubit >= numQubits) {
    throw new RangeError(`qubit must be an integer from 0 to ${numQubits - 1}, got ${qubit}`);
  }
  const size = 2 ** numQubits;
  const stride = 2 ** qubit;
  /** @type {Array<[number, number]>} */
  const pairs = [];
  for (let i = 0; i < size; i++) {
    if ((i & stride) === 0) pairs.push([i, i + stride]);
  }
  return pairs;
}
