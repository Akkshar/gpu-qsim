#include "qsim/pauli.hpp"

#include <cctype>
#include <stdexcept>
#include <string>

namespace qsim {

PauliString parse_pauli(std::string_view text, int num_qubits) {
  auto fail = [&](const std::string& why) {
    throw std::invalid_argument("Pauli string \"" + std::string(text) + "\": " + why);
  };
  auto is = [&](std::size_t i, int (*kind)(int)) { return i < text.size() && kind(static_cast<unsigned char>(text[i])); };

  PauliString p;
  std::uint64_t seen = 0;
  bool identity = false;
  for (std::size_t i = 0; i < text.size();) {
    if (is(i, std::isspace)) {
      ++i;
      continue;
    }
    if (identity) fail("I stands alone");
    const char kind = static_cast<char>(std::toupper(static_cast<unsigned char>(text[i++])));
    if (kind == 'I' && !is(i, std::isdigit) && seen == 0) {
      identity = true;
      continue;
    }
    if (kind != 'X' && kind != 'Y' && kind != 'Z') fail("expected X, Y or Z and a qubit number");
    if (!is(i, std::isdigit)) fail(std::string(1, kind) + " needs a qubit number");
    int q = 0;
    for (; is(i, std::isdigit); ++i) {
      q = q * 10 + (text[i] - '0');
      if (q >= num_qubits) fail("the qubit must be below " + std::to_string(num_qubits));
    }
    const std::uint64_t bit = std::uint64_t{1} << q;
    if (seen & bit) fail("qubit " + std::to_string(q) + " appears twice");
    seen |= bit;
    if (kind != 'Z') p.x_mask |= bit;
    if (kind != 'X') p.z_mask |= bit;
  }
  return p;
}

}  // namespace qsim
