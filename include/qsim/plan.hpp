#pragma once
// Cutting a list of ops, in order, into pieces that one kernel launch each can do, at the lowest estimated
// total cost (pass_cost in fusion.hpp). fuse_circuit uses it to choose dense blocks, and the GPU backend to
// decide what to launch. Both ask the same function, so what was planned is what runs.

#include <cstddef>
#include <span>
#include <vector>

#include "qsim/fusion.hpp"

namespace qsim {

enum class PieceKind {
  Single,    // one op by itself
  Chain,     // phase gates that share a qubit (phase_chain.hpp)
  Reversal,  // swaps that reverse all the qubits (reversal.hpp)
  Diagonal,  // a diagonal run (diagonal.hpp)
  Tile,      // a tile run (tile.hpp)
  Dense      // ops to multiply into one matrix
};

struct Piece {
  PieceKind kind = PieceKind::Single;
  std::size_t first = 0, length = 1;  // ops[first] ... ops[first + length - 1]
};

struct Plan {
  std::vector<Piece> pieces;  // in order, every op in one of them
  double cost = 0;            // in passes over the state
};

// dense_qubits: most qubits of a dense piece; 0: make none. Throws like validate_op on a bad op.
Plan plan_runs(std::span<const Op> ops, int num_qubits, RunKernels runs, int dense_qubits = 0);

}  // namespace qsim
