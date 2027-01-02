#pragma once
// Pauli strings such as Z0 Z1 or X0 Y2 Z5: one of X, Y, Z on some qubits, nothing on the rest. Two masks hold
// a whole string: X and Y flip their qubit's bit, Z and Y change the sign where it is 1. So applied to basis
// state j, the string P gives
//   P |j> = i^(number of Y) * (-1)^popcount(j & z_mask) * |j ^ x_mask>

#include <cstdint>
#include <string_view>

namespace qsim {

struct PauliString {
  std::uint64_t x_mask = 0;  // qubits with X or Y
  std::uint64_t z_mask = 0;  // qubits with Z or Y
};

// "X0 Y2 Z5", in any order, upper or lower case, with or without spaces. "" or "I" is the identity. Throws
// std::invalid_argument on anything else, on a qubit named twice and on one outside 0..num_qubits-1.
PauliString parse_pauli(std::string_view text, int num_qubits);

}  // namespace qsim
