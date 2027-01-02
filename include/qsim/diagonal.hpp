#pragma once
// Diagonal runs: consecutive ops that only multiply each amplitude by a number, such as the cost layer of a
// QAOA circuit. Together they also multiply each amplitude by one number, so one kernel can apply them all in
// one pass over the state.
//
// With b_q for bit q of the index, that number is a product of factors u_q, each present where b_q = 1, and
// of factors w_qr, each present where b_q = b_r = 1. Most of it goes into tables: table c is looked up with
// the kDiagBits index bits from c * kDiagStep upwards. Neighbouring tables share one bit, so any two
// neighbouring qubits meet in a table. Pairs of qubits that share no table go into a short list.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "qsim/circuit.hpp"

namespace qsim {

inline constexpr int kDiagBits = 7;    // index bits per table
inline constexpr int kDiagStep = 6;    // table c covers bits 6c ... 6c + 6
inline constexpr int kDiagTables = 6;  // 37 bits: the GPU backend stops at 34 qubits
inline constexpr int kDiagEntries = 1 << kDiagBits;
inline constexpr int kDiagPairs = 16;  // longest list of pairs
inline constexpr std::size_t kDiagOps = 512;  // most ops in one run, so that planning stays quick

struct DiagonalPair {
  std::uint64_t mask = 0;  // two bits
  cdouble phase = 1.0;     // the factor where both are 1
};

struct DiagonalRun {
  std::size_t length = 0;    // ops in the run; 0: none here, and nothing else is set
  std::uint32_t active = 0;  // bit c set: table c is needed. The others hold only ones
  std::array<std::array<cdouble, kDiagEntries>, kDiagTables> table{};
  std::vector<DiagonalPair> pairs;  // at most kDiagPairs
};

// The longest run that starts at ops[0], worth it or not (plan.hpp decides that). It holds 1-target diagonal
// gates with at most one control (z, t, p, rz, cz, cp, crz, ...), and cx c t, a diagonal gate on t, cx c t.
// Throws like validate_op on a bad op.
DiagonalRun find_diagonal_run(std::span<const Op> ops, int num_qubits);

}  // namespace qsim
