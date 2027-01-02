// Tile runs: planning them, and the GPU kernel that applies one tile by tile.

#include <algorithm>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "max_diff.hpp"
#include "qsim/circuit.hpp"
#include "qsim/cpu_statevector.hpp"
#include "qsim/tile.hpp"
#ifdef QSIM_HAS_CUDA
#include "qsim/cuda_statevector.hpp"
#endif

using qsim::find_tile_run;
using qsim::TileGateKind;
using qsim::TileRun;

namespace {

qsim::Circuit parse(int n, const std::string& ops) {
  return qsim::parse_circuit("qubits " + std::to_string(n) + "\n" + ops);
}

// What a circuit for the kernel may hold, one stage on top of the other.
enum class Stage { Matrices, Phases, Controls };

// Random gates that fit one tile: targets among qubits 0..3 and 6 others. Phases and controls go anywhere.
std::string random_gates(int n, Stage stage, int count, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> uniform(-3, 3);
  auto angle = [&] { return std::to_string(uniform(rng)) + " "; };
  std::vector<int> targets(static_cast<std::size_t>(n)), any(static_cast<std::size_t>(n));
  std::iota(targets.begin(), targets.end(), 0);
  std::iota(any.begin(), any.end(), 0);
  std::shuffle(targets.begin() + 4, targets.end(), rng);
  targets.resize(10);
  std::string text;
  for (int i = 0; i < count; ++i) {
    std::shuffle(any.begin(), any.end(), rng);
    const int target = targets[rng() % targets.size()];
    std::erase(any, target);
    const std::string t = std::to_string(target) + "\n", a = std::to_string(any[0]), b = std::to_string(any[1]);
    any.push_back(target);
    const unsigned kinds = stage == Stage::Matrices ? 4 : stage == Stage::Phases ? 8 : 13;
    switch (rng() % kinds) {
      case 0: text += "h " + t; break;
      case 1: text += "ry " + angle() + t; break;
      case 2: text += "u3 " + angle() + angle() + angle() + t; break;
      case 3: text += "y " + t; break;
      case 4: text += "t " + a + "\n"; break;
      case 5: text += "p " + angle() + a + "\n"; break;
      case 6: text += "cz " + a + " " + b + "\n"; break;
      case 7: text += "cp " + angle() + a + " " + t; break;
      case 8: text += "x " + t; break;
      case 9: text += "cx " + a + " " + t; break;
      case 10: text += "ccx " + a + " " + b + " " + t; break;
      case 11: text += "ch " + a + " " + t; break;
      default: text += "crz " + angle() + a + " " + t; break;
    }
  }
  return text;
}

template <class T>
void randomize(qsim::CpuStateVector<T>& sv, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> x(-1, 1);
  for (auto& z : sv.amps()) z = {static_cast<T>(x(rng)), static_cast<T>(x(rng))};
}

}  // namespace

TEST_CASE("A tile run's gates do what its ops do", "[tile]") {
  for (int n : {10, 11, 13}) {
    const auto c = parse(n, random_gates(n, Stage::Controls, 60, static_cast<unsigned>(n)));
    const TileRun run = find_tile_run(c.ops, n);
    INFO("n " << n);
    REQUIRE(run.length == c.ops.size());
    REQUIRE(run.qubits.size() == 10);
    CHECK(std::is_sorted(run.qubits.begin(), run.qubits.end()));
    CHECK(run.qubits[3] == 3);

    qsim::Circuit back;  // the same gates, rebuilt from the run
    back.num_qubits = n;
    for (const auto& g : run.gates) {
      qsim::Op op;
      for (int q = 0; q < n; ++q)
        if (g.outside_mask >> q & 1) op.controls.push_back(q);
      for (std::size_t b = 0; b < 10; ++b) {
        CHECK_FALSE((g.outside_mask >> run.qubits[b] & 1) != 0);
        if (g.tile_mask >> b & 1) op.controls.push_back(run.qubits[b]);
      }
      if (g.kind == TileGateKind::Phase && op.controls.empty()) {  // a factor for every amplitude
        CHECK(g.bit == -1);
        op.targets = {0};
        op.matrix = {g.m[0], 0, 0, g.m[0]};
      } else if (g.kind == TileGateKind::Phase) {
        CHECK(g.bit == -1);
        op.targets = {op.controls.back()};
        op.controls.pop_back();
        op.matrix = {1, 0, 0, g.m[0]};
      } else {
        op.targets = {run.qubits.at(static_cast<std::size_t>(g.bit))};
        op.matrix.assign(g.m.begin(), g.m.end());
        CHECK((g.kind == TileGateKind::Flip) == (op.matrix == qsim::Matrix{0, 1, 1, 0}));
      }
      back.ops.push_back(op);
    }
    qsim::CpuStateVector<double> a(n), b(n);
    randomize(a, 1);
    randomize(b, 1);
    a.run(c);
    b.run(back);
    CHECK(max_diff(a.amps(), b.amps()) < 1e-12);
  }
}

TEST_CASE("A tile takes the low qubits, then targets as they come", "[tile]") {
  auto run = [](const std::string& ops, int n = 20) { return find_tile_run(parse(n, ops).ops, n); };
  using Qubits = std::vector<int>;
  // Left-over places go to the lowest qubits that are free.
  CHECK(run("h 12\nh 15\n").qubits == Qubits{0, 1, 2, 3, 4, 5, 6, 7, 12, 15});
  // Six targets above qubit 3 fill the tile, and the seventh ends the run.
  const std::string six = "h 5\nh 7\nh 9\nh 11\nh 13\nh 15\n";
  CHECK(run(six + "h 2\nh 9\nh 17\nh 5\n").length == 8);
  CHECK(run(six + "h 2\nh 9\nh 17\nh 5\n").qubits == Qubits{0, 1, 2, 3, 5, 7, 9, 11, 13, 15});
  // Phases and controls need no place in the tile.
  const TileRun r = run(six + "cp 0.5 17 18\ncx 19 5\ncx 7 5\nccx 3 19 5\n");
  REQUIRE(r.length == 10);
  CHECK(r.gates[6].tile_mask == 0);
  CHECK(r.gates[6].outside_mask == (3u << 17));
  CHECK(r.gates[7].tile_mask == 0);
  CHECK(r.gates[7].outside_mask == (1u << 19));
  CHECK(r.gates[7].bit == 4);              // qubit 5 is the fifth qubit of the tile
  CHECK(r.gates[8].tile_mask == (1u << 5));  // and qubit 7 the sixth
  CHECK(r.gates[9].tile_mask == (1u << 3));
  CHECK(r.gates[9].outside_mask == (1u << 19));
}

TEST_CASE("A tile run ends at ops it cannot hold", "[tile]") {
  auto length = [](const std::string& ops, int n = 12) { return find_tile_run(parse(n, ops).ops, n).length; };
  const std::string two_qubits = "mat 2 0 1  1 0 0 0 0 0 0 0  0 0 1 0 0 0 0 0  0 0 0 0 1 0 0 0  0 0 0 0 0 0 0 1\n";
  CHECK(length("h 0\nh 1\n" + two_qubits + "h 2\n") == 2);
  CHECK(length(two_qubits) == 0);
  CHECK(length("h 0\nh 1\nmat 1 2 1 0 0 0 0 0 1 0\nh 2\n") == 4);
  CHECK(length("h 0\n") == 1);
  CHECK(length("h 0\nh 1\n", 10) == 2);
  CHECK(length("h 0\nh 1\n", 9) == 0);  // smaller than a tile
  CHECK(length("") == 0);
  std::string many;
  for (int i = 0; i < 70; ++i) many += "ch " + std::to_string((i + 1) % 10) + " " + std::to_string(i % 10) + "\n";
  CHECK(length(many) == 64);
  CHECK(length("swap 0 1\n" + many) == 62);          // three flips
  CHECK(length("rz 0.3 0\n" + many) == 63);          // a phase, and a factor that no gate here can take in
  CHECK(length("h 0\nrz 0.3 0\n" + many) == 65);     // but a matrix without controls can
  auto bad = parse(12, "h 0\nh 1\n");
  bad.ops[1].targets[0] = 12;
  CHECK_THROWS_AS(find_tile_run(bad.ops, 12), std::invalid_argument);
}

TEST_CASE("Gates on the same qubit alone become one gate of the tile", "[tile]") {
  auto kinds = [](const std::string& ops) {
    std::vector<TileGateKind> out;
    for (const auto& g : find_tile_run(parse(20, ops).ops, 20).gates) out.push_back(g.kind);
    return out;
  };
  using Kinds = std::vector<TileGateKind>;
  constexpr auto M = TileGateKind::Matrix, F = TileGateKind::Flip, P = TileGateKind::Phase;
  CHECK(kinds("h 5\nrx 0.2 5\nh 6\nry 0.1 5\n") == Kinds{M, M});
  CHECK(kinds("rz 0.1 5\nry 0.2 5\nrz 0.3 5\n") == Kinds{M});
  CHECK(kinds("x 5\nt 5\n") == Kinds{M});
  CHECK(kinds("t 15\ns 15\n") == Kinds{P});
  CHECK(kinds("h 5\ncx 5 6\nrz 0.1 5\n") == Kinds{M, F});         // rz passes the control
  CHECK(kinds("h 5\ncx 5 6\nh 5\n") == Kinds{M, F, M});          // h doesn't
  CHECK(kinds("h 6\ncx 5 6\nrz 0.1 6\n") == Kinds{M, F, P});      // nor does rz pass the target
  CHECK(kinds("rz 0.1 15\n") == Kinds{P, P});                     // the second one acts on everything
  CHECK(kinds("h 4\nrz 0.1 15\n") == Kinds{M, P});
  CHECK(kinds("crz 0.1 15 16\n") == Kinds{P, P});
  CHECK(kinds("cswap 15 5 6\n") == Kinds{F, F, F});
}

#ifdef QSIM_HAS_CUDA
namespace {

template <class T>
void check_on_gpu(const qsim::Circuit& c, unsigned max_blocks, bool all_one_run = true) {
  const int n = c.num_qubits;
  if (all_one_run) REQUIRE(find_tile_run(c.ops, n).length == c.ops.size());
  qsim::CpuStateVector<T> cpu(n);
  randomize(cpu, 23u + static_cast<unsigned>(n));
  qsim::CudaStateVector<T> gpu(n);
  gpu.upload(cpu.amps());
  gpu.set_max_blocks(max_blocks);
  cpu.run(c);
  if (all_one_run) gpu.apply(find_tile_run(c.ops, n));  // one launch, also where run() would split it
  else gpu.run(c);
  INFO("n " << n << ", " << c.ops.size() << " gates, max blocks " << max_blocks);
  const auto got = gpu.download();
  CHECK(max_diff(got, cpu.amps()) < (std::is_same_v<T, float> ? 5e-5 : 1e-12));
}

template <class T>
void check_stage(Stage stage) {
  for (int n : {10, 11, 14, 17})
    for (unsigned seed : {1u, 2u, 3u}) check_on_gpu<T>(parse(n, random_gates(n, stage, 40, seed)), 0);
  for (unsigned blocks : {1u, 3u}) check_on_gpu<T>(parse(14, random_gates(14, stage, 40, 4)), blocks);
}

}  // namespace

// Stage 1, and the place to start: loading and storing, with two gates that cancel.
TEMPLATE_TEST_CASE("GPU tile: two gates that cancel", "[cuda][tile][tile-1]", float, double) {
  for (int q : {0, 3, 4, 9, 12}) {
    const std::string h = "h " + std::to_string(q) + "\n";
    INFO("qubit " << q);
    check_on_gpu<TestType>(parse(13, h + h), 0);
  }
}

TEMPLATE_TEST_CASE("GPU tile: one matrix on each qubit", "[cuda][tile][tile-1]", float, double) {
  for (int q = 0; q < 13; ++q) {
    const std::string s = " " + std::to_string(q) + "\n";
    INFO("qubit " << q);
    check_on_gpu<TestType>(parse(13, "ry 0.7" + s + "u3 0.3 1.1 -0.6" + s), 0);
  }
}

TEMPLATE_TEST_CASE("GPU tile: many matrices", "[cuda][tile][tile-1]", float, double) {
  check_stage<TestType>(Stage::Matrices);
}

TEMPLATE_TEST_CASE("GPU tile: phases too", "[cuda][tile][tile-2]", float, double) {
  check_stage<TestType>(Stage::Phases);
}

TEMPLATE_TEST_CASE("GPU tile: flips and controls too", "[cuda][tile][tile-3]", float, double) {
  check_stage<TestType>(Stage::Controls);
}

TEMPLATE_TEST_CASE("GPU tiles inside whole circuits", "[cuda][tile][tile-3]", float, double) {
  std::string text;
  for (unsigned layer = 0; layer < 4; ++layer)
    text += random_gates(13, Stage::Controls, 30, 40 + layer) + "swap 2 11\ncswap 1 5 12\n";
  check_on_gpu<TestType>(parse(13, text), 0, false);
}

TEST_CASE("GPU tiles are on by default and can be turned off", "[cuda][tile]") {
  const auto c = parse(12, "h 2\nh 3\nh 4\n");
  qsim::CudaStateVector<double> gpu(12);
  CHECK(gpu.touched_share(c) == 1.0);
  gpu.set_tiles(false);
  CHECK(gpu.touched_share(c) == 3.0);
  gpu.set_tiles(true);
  gpu.set_multi_target_kernel(qsim::MultiTargetKernel::Direct);
  CHECK(gpu.touched_share(c) == 3.0);
}
#endif  // QSIM_HAS_CUDA
