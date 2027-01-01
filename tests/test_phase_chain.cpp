// Phase chains, host side: which gates join a run, and what the tables hold. The kernel that reads the
// tables is tested in test_cuda.cpp.
//   Run: qsim_tests "[chain]"

#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "qsim/circuit.hpp"
#include "qsim/phase_chain.hpp"

using qsim::cdouble;
using qsim::find_phase_run;
using qsim::kChainBits;
using qsim::kChainEntries;
using qsim::kChainTables;
using qsim::PhaseRun;

namespace {

PhaseRun find(const std::string& text) {
  const auto c = qsim::parse_circuit(text);
  return find_phase_run(c.ops, c.num_qubits);
}

bool close_to(cdouble a, cdouble b) { return std::abs(a - b) < 1e-14; }

}  // namespace

TEST_CASE("A phase run takes every gate that needs the shared qubit", "[chain]") {
  // Target and control count alike, and z, s, t, p are all phase gates.
  const auto r = find("qubits 9\ncp 0.1 6 0\ncp 0.2 1 6\ncz 6 8\np 0.3 6\nt 6\ncp 0.4 6 2\nh 6\ncp 0.5 6 3\n");
  CHECK(r.length == 6);
  CHECK(r.shared == 6);
  CHECK(r.active == 0b11);  // qubits 0, 1, 2 in table 0 and 8 in table 1
}

TEST_CASE("A phase run ends at the first gate it cannot hold", "[chain]") {
  const std::string head = "qubits 9\ncp 0.1 6 2\ncp 0.2 6 3\ncp 0.3 6 4\n";
  for (const char* next : {"p 0.5 2", "cp 0.5 3 4", "crz 0.5 6 2", "rz 0.5 6", "cx 6 2", "h 1", "swap 6 2"}) {
    INFO(next);
    CHECK(find(head + next + "\ncp 0.7 6 5\n").length == 3);
  }
  auto c = qsim::parse_circuit(head + "cp 0.5 6 5\n");
  c.ops[3].controls.push_back(7);  // two controls: depends on two other qubits at once
  CHECK(find_phase_run(c.ops, 9).length == 3);
}

TEST_CASE("The longer of the two possible runs wins", "[chain]") {
  CHECK(find("qubits 9\ncp 0.1 5 7\ncp 0.1 5 2\ncp 0.1 5 3\ncp 0.1 7 2\n").shared == 5);
  CHECK(find("qubits 9\ncp 0.1 5 7\ncp 0.1 7 2\ncp 0.1 7 3\ncp 0.1 5 2\n").shared == 7);
  CHECK(find("qubits 9\ncp 0.1 5 7\ncp 0.1 5 7\ncp 0.1 7 5\n").shared == 7);  // a tie: the higher
}

TEST_CASE("A phase run has to cost less than its gates", "[chain]") {
  CHECK(find("qubits 9\ncp 0.1 6 2\n").length == 0);
  CHECK(find("qubits 9\ncp 0.1 6 2\ncp 0.1 6 3\n").length == 0);  // 2 x 1/4 pass against 1/2
  CHECK(find("qubits 9\ncp 0.1 6 2\ncp 0.1 6 3\ncp 0.1 6 4\n").length == 3);
  CHECK(find("qubits 9\np 0.1 6\n").length == 0);
  CHECK(find("qubits 9\np 0.1 6\ncp 0.1 6 3\n").length == 2);
  // Skipping half of every memory sector saves nothing, so on qubits 0 and 1 a run costs a full pass.
  CHECK(find("qubits 9\ncp 0.1 0 2\ncp 0.1 0 3\n").length == 0);
  CHECK(find("qubits 9\ncp 0.1 0 2\ncp 0.1 0 3\ncp 0.1 0 4\n").length == 3);
  CHECK(find("qubits 9\nh 6\ncp 0.1 6 2\ncp 0.1 6 3\ncp 0.1 6 4\n").length == 0);  // it starts later
  CHECK(find_phase_run({}, 9).length == 0);
}

TEST_CASE("Each table entry is the product of its qubits' phases", "[chain]") {
  // Every other qubit of a 34-qubit state, the most the GPU backend takes. No state is allocated here.
  constexpr int n = 34;
  for (int shared : {0, 6, 7, 20, 33}) {
    INFO("shared qubit " << shared);
    auto angle = [](int q) { return 0.1 + 0.037 * q; };  // small, so that adding them up stays exact enough
    std::string text = "qubits 34\n";
    for (int q = 0; q < n; ++q)
      if (q != shared)
        text += "cp " + std::to_string(angle(q)) + " " + std::to_string(shared) + " " + std::to_string(q) + "\n";
    const PhaseRun r = find(text);
    REQUIRE(r.length == n - 1);
    CHECK(r.shared == shared);
    CHECK(r.active == 0b11111);
    for (int c = 0; c < kChainTables; ++c)
      for (int v = 0; v < kChainEntries; ++v) {
        double sum = 0;
        for (int b = 0; b < kChainBits; ++b) {
          const int q = c * kChainBits + b;
          if (((v >> b) & 1) && q < n && q != shared) sum += angle(q);
        }
        if (!close_to(r.table[std::size_t(c)][std::size_t(v)], std::polar(1.0, sum)))
          FAIL_CHECK("table " << c << " entry " << v);
      }
  }
}

TEST_CASE("Phases on the shared qubit alone go into one table that is read anyway", "[chain]") {
  const std::string cps = "cp 0.1 16 2\ncp 0.2 16 9\ncp 0.3 16 10\n";
  const PhaseRun plain = find("qubits 17\n" + cps), with = find("qubits 17\n" + cps + "p 0.7 16\np 0.2 16\n");
  REQUIRE(with.length == 5);
  CHECK(with.active == plain.active);
  int changed = 0;
  for (std::size_t c = 0; c < kChainTables; ++c) {
    const cdouble factor = with.table[c][0] / plain.table[c][0];
    if (!close_to(factor, 1.0)) {
      ++changed;
      CHECK(close_to(factor, std::polar(1.0, 0.9)));
    }
    for (std::size_t v = 0; v < kChainEntries; ++v)
      if (!close_to(with.table[c][v], factor * plain.table[c][v])) FAIL_CHECK("table " << c << " entry " << v);
  }
  CHECK(changed == 1);

  const PhaseRun only = find("qubits 9\np 0.1 6\nz 6\ns 6\n");  // nothing else to read
  CHECK(only.length == 3);
  CHECK(std::popcount(only.active) == 1);
}

TEST_CASE("Phase runs check their ops and leave huge circuits alone", "[chain]") {
  auto c = qsim::parse_circuit("qubits 9\ncp 0.1 6 2\ncp 0.1 6 3\ncp 0.1 6 4\n");
  c.ops[1].controls[0] = 12;
  CHECK_THROWS_AS(find_phase_run(c.ops, 9), std::invalid_argument);
  CHECK(find("qubits 36\ncp 0.1 35 2\ncp 0.1 35 3\ncp 0.1 35 4\n").length == 0);  // past the last table
}
