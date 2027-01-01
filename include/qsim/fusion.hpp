#pragma once
// Gate fusion: merge runs of consecutive ops into dense matrices on at most `max_qubits` qubits.
//
// Every kernel already runs at (or near) the memory floor: one pass over the state per op, whatever
// the op. So the only way to go faster is fewer passes. A fused block of m ops on q <= max_qubits
// qubits costs one pass instead of m, at the price of a 2^q x 2^q dense matrix (more arithmetic per
// amplitude, which is free while the kernel stays memory-bound).
//
// Two strategies:
//   InOrder (M3.2): one open block; keep adding ops while the union of touched qubits (targets +
//            controls) stays <= max_qubits, otherwise close it and start a new one.
//   Commuting (M3.4): several open blocks on disjoint qubit sets. Gates on disjoint qubits
//            commute, so a gate can join an earlier block past gates on other qubits; blocks it
//            touches are merged while they fit. Exact (no approximations), just fewer passes.
//            3-4x fewer passes on layered/random circuits, but its keep-the-biggest-blocks heuristic
//            does slightly worse than InOrder on QFT/QAOA ladders.
//   Best (default): run both, keep the one with the lower estimated cost (pass_cost below). Fusion is
//            host-side and takes milliseconds.
//
//   * A block with a single op is emitted unchanged (a lone cx keeps its control and touches half the
//     state, which is cheaper than a dense 4x4 over all of it).
//   * So is a block whose ops cost less one by one than as one dense pass: two cp gates are 1/4 pass each.
//     Fusion therefore never raises the estimated cost of a circuit.
//   * With RunKernels, Best also tries cutting the circuit, in order, into single ops, dense blocks, phase
//     chains (phase_chain.hpp) and qubit reversals (reversal.hpp), at the lowest total cost. A dense block
//     that swallows part of a chain is often a bad deal: the cp ladders of a QFT cost half a pass each,
//     whatever their length.
//   * Fused ops are named "fused", have no controls, and targets in ascending qubit order.

#include <cstddef>

#include "qsim/circuit.hpp"

namespace qsim {

enum class FusionStrategy { InOrder, Commuting, Best };

// The runs of ops that the backend does in one launch. The GPU backend has both by default, the CPU none.
struct RunKernels {
  bool chains = false;    // phase gates that share a qubit
  bool reversal = false;  // swaps that reverse all the qubits
};

Circuit fuse_circuit(const Circuit& c, int max_qubits,  // max_qubits in 1..6
                     FusionStrategy strategy = FusionStrategy::Best,
                     RunKernels runs = {});

// Estimated cost in full passes over the state. Each control halves it, and so do a phase gate's target and
// a swap, because the GPU kernels skip the amplitudes that don't change. Qubits 0 and 1 save nothing:
// memory moves in 32-byte sectors of 4 f32 amplitudes, and each sector holds some that change. (In f64 only
// qubit 0 is that low, so there the estimate is a little high for qubit 1.)
double pass_cost(const Op& op);
double pass_cost(const Circuit& c, RunKernels runs = {});  // counts each such run as one step

}  // namespace qsim
