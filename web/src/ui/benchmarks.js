// @ts-check
// Generated benchmark circuits (GHZ, QFT) and CUDA f32 reference medians from docs/m4_results.json.

export const MAX_READBACK_QUBITS = 20;

/** @typedef {'ghz' | 'qft'} BenchmarkFamily */

/** @typedef {{
 *    family: BenchmarkFamily,
 *    qubits: number,
 *    gates: number,
 *    qsimMs: number,
 *    qsimFusedMs: number,
 *  }} CudaBenchmark */

export const CUDA_BENCHMARK_META = {
  gpu: 'RTX 3070 Ti Laptop',
  precision: 'f32',
  rounds: 3,
  source: 'docs/m4_results.json',
};

export const BENCHMARK_QUBIT_SIZES = [16, 20, 24, 26, 28];

/** Median milliseconds (3 rounds, f32) copied from docs/m4_results.json for `ghz` and `qft`.
 *  @type {Record<BenchmarkFamily, Record<number, { gates: number, qsimMs: number, qsimFusedMs: number }>>} */
const CUDA_M4_DATA = {
  qft: {
    16: { gates: 144, qsimMs: 1.313, qsimFusedMs: 1.24 },
    20: { gates: 220, qsimMs: 6.09, qsimFusedMs: 5.354 },
    24: { gates: 312, qsimMs: 132.786, qsimFusedMs: 60.963 },
    26: { gates: 364, qsimMs: 609.49, qsimFusedMs: 303.118 },
    28: { gates: 420, qsimMs: 2792.914, qsimFusedMs: 1415.331 },
  },
  ghz: {
    16: { gates: 16, qsimMs: 0.12, qsimFusedMs: 0.344 },
    20: { gates: 20, qsimMs: 0.634, qsimFusedMs: 1.564 },
    24: { gates: 24, qsimMs: 10.283, qsimFusedMs: 6.712 },
    26: { gates: 26, qsimMs: 43.942, qsimFusedMs: 21.45 },
    28: { gates: 28, qsimMs: 187.275, qsimFusedMs: 92.041 },
  },
};

/** Generate an N-qubit GHZ state circuit in OpenQASM 2.0 (h q[0], then cx chain).
 *  @param {number} numQubits @returns {string} */
export function generateGhzQasm(numQubits) {
  const lines = [
    `// ${numQubits}-qubit GHZ state: equal 50% probability on |${'0'.repeat(numQubits)}> and |${'1'.repeat(numQubits)}>.`,
    'OPENQASM 2.0;',
    'include "qelib1.inc";',
    `qreg q[${numQubits}];`,
    'h q[0];',
  ];
  for (let i = 0; i < numQubits - 1; i++) {
    lines.push(`cx q[${i}], q[${i + 1}];`);
  }
  return lines.join('\n');
}

/** Generate an N-qubit textbook QFT on |0...0> in OpenQASM 2.0 (Qiskit qubit order, with swaps).
 *  @param {number} numQubits @returns {string} */
export function generateQftQasm(numQubits) {
  const lines = [
    `// ${numQubits}-qubit QFT on |0...0>: uniform magnitude across all 2^${numQubits} basis states.`,
    'OPENQASM 2.0;',
    'include "qelib1.inc";',
    `qreg q[${numQubits}];`,
  ];
  for (let j = numQubits - 1; j >= 0; j--) {
    lines.push(`h q[${j}];`);
    for (let k = j - 1; k >= 0; k--) {
      lines.push(`cp(pi/${2 ** (j - k)}) q[${k}], q[${j}];`);
    }
  }
  for (let i = 0; i < Math.floor(numQubits / 2); i++) {
    lines.push(`swap q[${i}], q[${numQubits - 1 - i}];`);
  }
  return lines.join('\n');
}

/** Generate OpenQASM 2.0 for a benchmark family and qubit count.
 *  @param {BenchmarkFamily} family @param {number} numQubits @returns {string} */
export function generateBenchmarkQasm(family, numQubits) {
  return family === 'ghz' ? generateGhzQasm(numQubits) : generateQftQasm(numQubits);
}

/** Look up the matching CUDA f32 M4 result if one exists for the same circuit and qubit count.
 *  @param {BenchmarkFamily | null} family @param {number} numQubits @returns {CudaBenchmark | null} */
export function lookupCudaBenchmark(family, numQubits) {
  if (!family) return null;
  const entry = CUDA_M4_DATA[family]?.[numQubits];
  if (!entry) return null;
  return {
    family,
    qubits: numQubits,
    gates: entry.gates,
    qsimMs: entry.qsimMs,
    qsimFusedMs: entry.qsimFusedMs,
  };
}
