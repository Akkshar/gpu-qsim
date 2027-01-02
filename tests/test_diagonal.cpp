// Runs of diagonal gates: finding them, and the GPU kernel that applies one in a single pass.

#include <algorithm>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstdint>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "max_diff.hpp"
#include "qsim/circuit.hpp"
#include "qsim/cpu_statevector.hpp"
#include "qsim/diagonal.hpp"
#ifdef QSIM_HAS_CUDA
#include "qsim/cuda_statevector.hpp"
#endif

using qsim::cdouble;
using qsim::DiagonalRun;
using qsim::find_diagonal_run;

namespace {

// What the kernel has to multiply amplitude i by.
cdouble factor(const DiagonalRun& run, std::uint64_t i) {
  cdouble f = 1;
  for (std::size_t c = 0; c < run.table.size(); ++c)
    if (run.active >> c & 1) f *= run.table[c][(i >> (c * qsim::kDiagStep)) % qsim::kDiagEntries];
  for (const auto& p : run.pairs)
    if ((i & p.mask) == p.mask) f *= p.phase;
  return f;
}

// The factor of every index, from the CPU reference: the circuit applied to a state of ones.
std::vector<cdouble> factors_on_cpu(const qsim::Circuit& c) {
  qsim::CpuStateVector<double> sv(c.num_qubits);
  std::fill(sv.amps().begin(), sv.amps().end(), 1.0);
  sv.run(c);
  return {sv.amps().begin(), sv.amps().end()};
}

qsim::Circuit parse(int n, const std::string& ops) {
  return qsim::parse_circuit("qubits " + std::to_string(n) + "\n" + ops);
}

std::string coupling(int c, int t, double angle) {
  const std::string cx = "cx " + std::to_string(c) + " " + std::to_string(t) + "\n";
  return cx + "rz " + std::to_string(angle) + " " + std::to_string(t) + "\n" + cx;
}

enum class Part { Singles, Near, Far, All };

// Random diagonal gates. Singles: on one qubit. Near: also on pairs at most one apart. Far: pairs 7 or more
// apart, which never share a table. No more than 12 pairs, so the list always has room.
std::string random_gates(int n, Part part, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> angle(-3, 3);
  auto pick = [&](int bound) { return static_cast<int>(rng() % static_cast<unsigned>(bound)); };
  const char* fixed[] = {"z", "s", "sdg", "t", "tdg"};
  std::string text;
  auto single = [&] {
    const std::string q = " " + std::to_string(pick(n)) + "\n";
    switch (pick(3)) {
      case 0: return fixed[pick(5)] + q;
      case 1: return "p " + std::to_string(angle(rng)) + q;
      default: return "rz " + std::to_string(angle(rng)) + q;
    }
  };
  auto pair = [&](int least, int most) {
    const int gap = least + pick(most - least + 1), low = pick(n - gap);
    const bool up = pick(2) == 1;
    const int c = up ? low : low + gap, t = up ? low + gap : low;
    const std::string qs = " " + std::to_string(c) + " " + std::to_string(t) + "\n";
    switch (pick(4)) {
      case 0: return "cz" + qs;
      case 1: return "cp " + std::to_string(angle(rng)) + qs;
      case 2: return "crz " + std::to_string(angle(rng)) + qs;
      default: return coupling(c, t, angle(rng));
    }
  };
  for (int i = 0; i < 12; ++i) {
    if (part != Part::Far) text += single();
    if (n == 1 || part == Part::Singles) text += single();
    else if (part == Part::Near) text += pair(1, 1);
    else if (part == Part::Far) text += pair(7, n - 1);
    else text += pair(1, n - 1);
  }
  return text;
}

}  // namespace

TEST_CASE("A diagonal run's tables and pairs give every index its factor", "[diagonal]") {
  for (int n : {1, 2, 6, 7, 8, 13, 14, 15}) {
    for (Part part : {Part::Singles, Part::Near, Part::Far, Part::All}) {
      if (part == Part::Far && n < 8) continue;
      const auto c = parse(n, random_gates(n, part, 5u + static_cast<unsigned>(n)));
      const DiagonalRun run = find_diagonal_run(c.ops, n);
      INFO("n " << n << ", part " << static_cast<int>(part));
      REQUIRE(run.length == c.ops.size());
      CHECK(run.pairs.empty() == (part == Part::Singles || part == Part::Near || n <= 7));
      const auto want = factors_on_cpu(c);
      double worst = 0;
      for (std::uint64_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::abs(factor(run, i) - want[i]));
      CHECK(worst < 1e-12);
    }
  }
}

TEST_CASE("Neighbouring qubits always share a table, up to the last qubit", "[diagonal]") {
  for (int q = 0; q + 1 < 34; ++q) {
    INFO("qubit " << q);
    const auto c = parse(34, coupling(q, q + 1, 0.8));
    const DiagonalRun run = find_diagonal_run(c.ops, 34);
    REQUIRE(run.length == 3);
    CHECK(run.pairs.empty());
    const std::uint64_t a = std::uint64_t{1} << q, b = a << 1;
    const cdouble same = std::polar(1.0, -0.4), differ = std::polar(1.0, 0.4);
    CHECK(std::abs(factor(run, 0) - same) < 1e-12);
    CHECK(std::abs(factor(run, a) - differ) < 1e-12);
    CHECK(std::abs(factor(run, b) - differ) < 1e-12);
    CHECK(std::abs(factor(run, a | b) - same) < 1e-12);
  }
}

TEST_CASE("A diagonal run ends at the first op it cannot hold", "[diagonal]") {
  auto length = [](const std::string& ops, int n = 9) { return find_diagonal_run(parse(n, ops).ops, n).length; };
  const std::string two = "rz 0.1 0\nrz 0.2 3\n";
  CHECK(length(two) == 2);
  for (const char* end : {"h 0\n", "x 1\n", "swap 0 1\n", "ccx 0 1 2\n", "cx 0 1\n", "cx 0 1\nrz 1 1\n",
                          "cx 0 1\nrz 1 1\ncx 1 0\n", "cx 0 1\nrz 1 0\ncx 0 1\n", "cx 0 1\ncz 2 1\ncx 0 1\n",
                          "mat 1 0 0 0 0 0 0 0 1 0\n"}) {
    INFO(end);
    CHECK(length(two + end + two) == 2);
  }
  CHECK(length(two + coupling(0, 1, 0.3) + two) == 7);
  CHECK(length("") == 0);

  // The list holds 16 pairs. One that is in it already, or that fits a table, still gets in after that.
  std::string far;
  for (int i = 0; i < 16; ++i) far += "cz " + std::to_string(i % 4) + " " + std::to_string(20 + i / 4) + "\n";
  CHECK(length(far, 26) == 16);
  CHECK(length(far + "cz 21 2\ncz 0 1\nrz 1 25\n", 26) == 19);
  CHECK(length(far + "cz 21 2\ncz 0 19\nrz 1 25\n", 26) == 17);
}

TEST_CASE("Diagonal runs check their ops and leave huge circuits alone", "[diagonal]") {
  auto c = parse(4, "rz 0.1 0\nrz 0.2 3\n");
  c.ops[1].targets[0] = 4;
  CHECK_THROWS_AS(find_diagonal_run(c.ops, 4), std::invalid_argument);
  CHECK(find_diagonal_run(parse(38, "rz 0.1 0\nrz 0.2 3\n").ops, 38).length == 0);
}

#ifdef QSIM_HAS_CUDA
namespace {

template <class T>
void check_on_gpu(const qsim::Circuit& c, unsigned max_blocks, bool all_one_run = true) {
  const int n = c.num_qubits;
  if (all_one_run) REQUIRE(find_diagonal_run(c.ops, n).length == c.ops.size());
  std::mt19937 rng(17u + static_cast<unsigned>(n));
  std::uniform_real_distribution<double> x(-1, 1);
  qsim::CpuStateVector<T> cpu(n);
  for (auto& z : cpu.amps()) z = {static_cast<T>(x(rng)), static_cast<T>(x(rng))};
  qsim::CudaStateVector<T> gpu(n);
  gpu.upload(cpu.amps());
  gpu.set_max_blocks(max_blocks);
  cpu.run(c);
  if (all_one_run) gpu.apply(find_diagonal_run(c.ops, n));  // one launch, also where run() would split it
  else gpu.run(c);
  INFO("n " << n << ", max blocks " << max_blocks);
  const auto got = gpu.download();
  CHECK(max_diff(got, cpu.amps()) < (std::is_same_v<T, float> ? 2e-5 : 1e-12));
}

}  // namespace

// The stages of the kernel, one test each: the tables, then the list of pairs, then both.
TEMPLATE_TEST_CASE("GPU diagonal run, tables only", "[cuda][diagonal][diagonal-tables]", float, double) {
  for (int n : {1, 2, 6, 7, 8, 13, 16, 19})
    for (Part part : {Part::Singles, Part::Near}) check_on_gpu<TestType>(parse(n, random_gates(n, part, 1)), 0);
}

TEMPLATE_TEST_CASE("GPU diagonal run, some tables unused", "[cuda][diagonal][diagonal-tables]", float, double) {
  check_on_gpu<TestType>(parse(17, "rz 0.4 14\nrz 0.7 15\n"), 0);
  check_on_gpu<TestType>(parse(17, "rz 0.4 1\ncrz 0.9 13 14\nrz 0.7 15\n"), 0);
}

TEMPLATE_TEST_CASE("GPU diagonal run, pairs that share no table", "[cuda][diagonal][diagonal-pairs]", float, double) {
  for (int n : {8, 9, 14, 18}) check_on_gpu<TestType>(parse(n, random_gates(n, Part::Far, 2)), 0);
  // No table at all: cz leaves nothing but the list.
  check_on_gpu<TestType>(parse(14, "cz 0 9\ncz 1 12\ncz 2 13\ncz 1 10\ncz 0 13\n"), 0);
}

TEMPLATE_TEST_CASE("GPU diagonal run, everything together", "[cuda][diagonal]", float, double) {
  for (int n : {2, 8, 12, 15, 18})
    for (unsigned blocks : {0u, 1u, 3u}) check_on_gpu<TestType>(parse(n, random_gates(n, Part::All, 3)), blocks);
}

TEMPLATE_TEST_CASE("GPU diagonal runs inside whole circuits", "[cuda][diagonal]", float, double) {
  // QAOA on a ring with a few chords: layers of cx-rz-cx between layers of rx.
  const int n = 14;
  std::string text;
  for (int layer = 0; layer < 3; ++layer) {
    for (int q = 0; q < n; ++q) text += coupling(q, (q + 1) % n, 0.3 + 0.1 * q);
    for (int q = 0; q < 4; ++q) text += coupling(q, q + 8, 0.9 - 0.2 * layer);
    for (int q = 0; q < n; ++q) text += "rx " + std::to_string(0.2 + 0.05 * q) + " " + std::to_string(q) + "\n";
  }
  check_on_gpu<TestType>(parse(n, text), 0, false);
}

TEST_CASE("GPU diagonal runs are on by default and can be turned off", "[cuda][diagonal]") {
  const auto c = parse(9, "rz 0.1 2\nrz 0.2 3\nrz 0.3 4\n");  // too small for a tile
  qsim::CudaStateVector<double> gpu(9);
  CHECK(gpu.touched_share(c) == 1.0);
  gpu.set_diagonal_runs(false);
  CHECK(gpu.touched_share(c) == 3.0);
  gpu.set_diagonal_runs(true);
  gpu.set_multi_target_kernel(qsim::MultiTargetKernel::Direct);
  CHECK(gpu.touched_share(c) == 3.0);
}
#endif  // QSIM_HAS_CUDA
