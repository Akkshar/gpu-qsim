#pragma once
// Phase chains: runs of consecutive phase gates that share one qubit, like the cp ladder after each h of a
// QFT. Every gate in the run changes only amplitudes whose shared bit is 1, and all of them are diagonal, so
// together they multiply each of those amplitudes by one number. One kernel can then do the whole run in
// half a pass over the state, however long it is.
//
// The number depends on the index bits of the other qubits, so it is split into tables: the index is cut
// into chunks of kChainBits bits, and table[c][v] is the factor for chunk c holding the value v.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "qsim/circuit.hpp"

namespace qsim {

inline constexpr int kChainBits = 7;                     // index bits per table
inline constexpr int kChainTables = 5;                   // 35 bits: the GPU backend stops at 34 qubits
inline constexpr int kChainEntries = 1 << kChainBits;

// The run that starts at ops[0], if it costs less (pass_cost) than its gates one by one. Gates with two or
// more controls, and phases on another qubit alone, end a run. Throws like validate_op on a bad op.
struct PhaseSpan {
  std::size_t length = 0;  // ops in the run; 0: none worth it here
  int shared = -1;         // the qubit they all need to be 1
  double cost = 0;         // in passes over the state
};
PhaseSpan find_phase_span(std::span<const Op> ops, int num_qubits);

// The same run with its tables, ready for the kernel.
struct PhaseRun {
  std::size_t length = 0;    // as in PhaseSpan; 0: nothing else is set
  int shared = -1;
  std::uint32_t active = 0;  // bit c set: table c is needed. The others hold only ones
  std::array<std::array<cdouble, kChainEntries>, kChainTables> table{};
};

PhaseRun find_phase_run(std::span<const Op> ops, int num_qubits);

}  // namespace qsim
