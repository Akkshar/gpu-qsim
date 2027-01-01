#pragma once
// Qubit reversal: the swaps that close a QFT (0 with n-1, 1 with n-2, ...). Together they move the amplitude
// at index i to the index with the same n bits in reverse order, so one kernel can do them all in one launch.

#include <cstddef>
#include <span>

#include "qsim/circuit.hpp"

namespace qsim {

// What the kernel costs, in passes over the state: it reads and writes nearly every amplitude once.
inline constexpr double kReversalCost = 1.0;

// How many ops, from ops[0] on, make up a full reversal: plain swaps, in any order, that together reverse all
// the qubits. 0: there is none here, or its swaps cost no more than that one by one (pass_cost).
// Throws like validate_op on a bad op.
std::size_t find_reversal(std::span<const Op> ops, int num_qubits);

}  // namespace qsim
