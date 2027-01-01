// Qubit reversal, host side: which runs of swaps count as one. The kernel is tested in test_cuda.cpp.
//   Run: qsim_tests "[reversal]"        Without a GPU: qsim_tests "[reversal]~[cuda]"

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "qsim/circuit.hpp"
#include "qsim/reversal.hpp"

using qsim::find_reversal;

namespace {

std::size_t find(const std::string& text) {
  const auto c = qsim::parse_circuit(text);
  return find_reversal(c.ops, c.num_qubits);
}

}  // namespace

TEST_CASE("The swaps that close a QFT are one reversal", "[reversal]") {
  CHECK(find("qubits 6\nswap 0 5\nswap 1 4\nswap 2 3\n") == 3);
  CHECK(find("qubits 7\nswap 0 6\nswap 1 5\nswap 2 4\n") == 3);               // the middle qubit stays
  CHECK(find("qubits 6\nswap 3 2\nswap 0 5\nswap 4 1\n") == 3);               // any order, either way round
  CHECK(find("qubits 4\nswap 0 3\nswap 0 1\nswap 0 2\nswap 0 1\n") == 4);     // the last three swap 1 and 2
  CHECK(find("qubits 6\nswap 0 5\nswap 1 4\nswap 2 3\nswap 0 5\nh 1\n") == 3);  // it ends as soon as it is complete
}

TEST_CASE("Anything else is not a reversal", "[reversal]") {
  CHECK(find("qubits 6\nswap 0 5\nswap 1 4\n") == 0);               // a pair missing
  CHECK(find("qubits 6\nswap 0 5\nswap 1 3\nswap 2 4\n") == 0);     // the wrong pairs
  CHECK(find("qubits 7\nswap 0 5\nswap 1 4\nswap 2 3\n") == 0);     // only 6 of the 7 qubits
  CHECK(find("qubits 6\nswap 0 5\nswap 1 4\nh 0\nswap 2 3\n") == 0);
  CHECK(find("qubits 6\nh 0\nswap 0 5\nswap 1 4\nswap 2 3\n") == 0);  // it starts later
  auto c = qsim::parse_circuit("qubits 7\nswap 0 6\nswap 1 5\nswap 2 4\n");
  c.ops[2].controls.push_back(3);
  CHECK(find_reversal(c.ops, 7) == 0);
  CHECK(find_reversal({}, 7) == 0);
}

TEST_CASE("A reversal has to cost more than one pass as separate swaps", "[reversal]") {
  CHECK(find("qubits 2\nswap 0 1\n") == 0);
  CHECK(find("qubits 3\nswap 0 2\n") == 0);
  CHECK(find("qubits 4\nswap 0 3\nswap 1 2\n") == 2);
}

TEST_CASE("Finding a reversal checks the ops it reads", "[reversal]") {
  auto c = qsim::parse_circuit("qubits 6\nswap 0 5\nswap 1 4\nswap 2 3\n");
  c.ops[1].targets[0] = 6;
  CHECK_THROWS_AS(find_reversal(c.ops, 6), std::invalid_argument);
}
