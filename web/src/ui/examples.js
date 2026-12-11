// @ts-check

/** @typedef {{ id: string, label: string, description: string, qasm: string }} ExampleCircuit */

/** Built-in example circuits, including the files from `examples/`.
 *  @type {ExampleCircuit[]} */
export const EXAMPLES = [
  {
    id: 'bell',
    label: 'Bell (2 qubits — examples/bell.qasm)',
    description: 'Maximally entangled 2-qubit Bell pair: equal 50% probability on |00⟩ and |11⟩.',
    qasm: [
      '// Bell pair: measure both qubits -> 00 or 11, never 01 or 10.',
      'OPENQASM 2.0;',
      'include "qelib1.inc";',
      'qreg q[2];',
      'creg c[2];',
      'h q[0];',
      'cx q[0], q[1];',
      'measure q -> c;',
    ].join('\n'),
  },
  {
    id: 'ghz',
    label: 'GHZ (4 qubits)',
    description: '4-qubit Greenberger–Horne–Zeilinger state: equal 50% probability on |0000⟩ and |1111⟩.',
    qasm: [
      '// 4-qubit GHZ state: |0000> + |1111> (up to 1/sqrt(2)).',
      'OPENQASM 2.0;',
      'include "qelib1.inc";',
      'qreg q[4];',
      'creg c[4];',
      'h q[0];',
      'cx q[0], q[1];',
      'cx q[1], q[2];',
      'cx q[2], q[3];',
      'measure q -> c;',
    ].join('\n'),
  },
  {
    id: 'qft4',
    label: 'QFT-4 (4 qubits — examples/qft4.qasm)',
    description: '4-qubit Quantum Fourier Transform of |0011⟩: uniform magnitude 0.25 across all 16 states.',
    qasm: [
      '// 4-qubit QFT of |0011>: equal-magnitude amplitudes, so 1000 shots spread over all 16 outcomes.',
      'OPENQASM 2.0;',
      'include "qelib1.inc";',
      'qreg q[4];',
      'x q[0];',
      'x q[1];',
      'h q[3];',
      'cp(pi/2) q[2], q[3];',
      'cp(pi/4) q[1], q[3];',
      'cp(pi/8) q[0], q[3];',
      'h q[2];',
      'cp(pi/2) q[1], q[2];',
      'cp(pi/4) q[0], q[2];',
      'h q[1];',
      'cp(pi/2) q[0], q[1];',
      'h q[0];',
      'swap q[0], q[3];',
      'swap q[1], q[2];',
    ].join('\n'),
  },
];
