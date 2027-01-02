// Cutting a circuit into pieces that one launch each can do (plan.hpp), and fusion around them.

#include <algorithm>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "max_diff.hpp"
#include "qsim/cpu_statevector.hpp"
#include "qsim/diagonal.hpp"
#include "qsim/phase_chain.hpp"
#include "qsim/plan.hpp"
#include "qsim/reversal.hpp"
#include "qsim/tile.hpp"

using qsim::Op;
using qsim::PieceKind;

namespace {

constexpr qsim::RunKernels kAll{.chains = true, .reversal = true, .diagonal = true, .tiles = true};
constexpr qsim::RunKernels kAllSlow{
    .chains = true, .reversal = true, .diagonal = true, .tiles = true, .slow_doubles = true};

qsim::Circuit random_circuit(int n, int ops, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> angle(-3, 3);
  std::string text = "qubits " + std::to_string(n) + "\n";
  for (int i = 0; i < ops; ++i) {
    int q[3];
    q[0] = static_cast<int>(rng() % static_cast<unsigned>(n));
    do q[1] = static_cast<int>(rng() % static_cast<unsigned>(n)); while (q[1] == q[0]);
    do q[2] = static_cast<int>(rng() % static_cast<unsigned>(n)); while (q[2] == q[0] || q[2] == q[1]);
    const std::string a = " " + std::to_string(q[0]), b = " " + std::to_string(q[1]), c = " " + std::to_string(q[2]),
                      x = " " + std::to_string(angle(rng));
    switch (rng() % 14) {
      case 0: text += "h" + a; break;
      case 1: text += "u3" + x + x + x + a; break;
      case 2: text += "x" + a; break;
      case 3: text += "t" + a; break;
      case 4: text += "rz" + x + a; break;
      case 5: text += "cp" + x + a + b; break;
      case 6: text += "crz" + x + a + b; break;
      case 7: text += "cx" + a + b + "\nrz" + x + b + "\ncx" + a + b; break;
      case 8: text += "cx" + a + b; break;
      case 9: text += "ccx" + a + b + c; break;
      case 10: text += "swap" + a + b; break;
      case 11: text += "cswap" + a + b + c; break;
      case 12: text += "ry" + x + a; break;
      default: text += "cz" + a + b; break;
    }
    text += "\n";
  }
  return qsim::parse_circuit(text);
}

// What a piece costs, worked out again from the run that the backend would launch. -1: no such piece.
double cost_of(PieceKind kind, std::span<const Op> ops, int n, qsim::RunKernels runs, int dense_qubits) {
  switch (kind) {
    case PieceKind::Single: return ops.size() == 1 ? qsim::pass_cost(ops[0], runs.slow_doubles) : -1;
    case PieceKind::Chain: {
      const auto span = qsim::find_phase_span(ops, n);
      return runs.chains && span.length == ops.size() ? span.cost : -1;
    }
    case PieceKind::Reversal: return runs.reversal && qsim::find_reversal(ops, n) == ops.size() ? qsim::kReversalCost : -1;
    case PieceKind::Diagonal: {
      const auto run = qsim::find_diagonal_run(ops, n);
      if (!runs.diagonal || run.length != ops.size()) return -1;
      const double pairs = static_cast<double>(run.pairs.size());
      const int tables = std::popcount(run.active);
      return std::max(1.0, runs.slow_doubles ? 0.3 + 0.42 * tables + 0.35 * pairs : 0.66 + 0.04 * (tables + pairs));
    }
    case PieceKind::Tile: {
      const auto run = qsim::find_tile_run(ops, n);
      if (!runs.tiles || run.length != ops.size()) return -1;
      double sum = 0;
      for (const auto& g : run.gates)
        sum += g.kind == qsim::TileGateKind::Matrix ? (runs.slow_doubles ? 0.78 : 0.095)
               : g.kind == qsim::TileGateKind::Phase ? (runs.slow_doubles ? 0.29 : 0.05)
                                                     : (runs.slow_doubles ? 0.045 : 0.055);
      return std::max(1.0, sum);
    }
    case PieceKind::Dense: {
      std::vector<int> qubits;
      for (const Op& op : ops) {
        qubits.insert(qubits.end(), op.targets.begin(), op.targets.end());
        qubits.insert(qubits.end(), op.controls.begin(), op.controls.end());
      }
      std::sort(qubits.begin(), qubits.end());
      const auto used = std::unique(qubits.begin(), qubits.end()) - qubits.begin();
      if (ops.size() < 2 || used > dense_qubits) return -1;
      constexpr double kSlow[] = {0, 1, 1.4, 2.75, 5.5};
      return runs.slow_doubles ? kSlow[used] : 1;
    }
  }
  return -1;
}

}  // namespace

TEST_CASE("A plan covers the ops in order and no other cut is cheaper", "[plan]") {
  for (unsigned seed = 1; seed <= 16; ++seed) {
    const int n = seed % 2 ? 12 : 10;
    const auto c = random_circuit(n, 24, seed);
    const std::span<const Op> ops(c.ops);
    for (const auto runs : {kAll, kAllSlow, qsim::RunKernels{.diagonal = true}, qsim::RunKernels{.tiles = true}})
      for (int dense : {0, 4}) {
        INFO("seed " << seed << ", dense " << dense << ", tiles " << runs.tiles << ", slow " << runs.slow_doubles);
        const auto plan = qsim::plan_runs(ops, n, runs, dense);
        std::size_t next = 0;
        double sum = 0;
        for (const auto& p : plan.pieces) {
          REQUIRE(p.first == next);
          const double cost = cost_of(p.kind, ops.subspan(p.first, p.length), n, runs, dense);
          REQUIRE(cost > 0);  // it is such a piece: the backend finds the same ops in it
          sum += cost;
          next += p.length;
        }
        REQUIRE(next == ops.size());
        CHECK(std::abs(sum - plan.cost) < 1e-9);

        std::vector<double> best(ops.size() + 1, 0.0);  // the cheapest for the ops from i on, trying everything
        for (std::size_t i = ops.size(); i-- > 0;) {
          best[i] = 1e9;
          for (std::size_t j = i + 1; j <= ops.size(); ++j)
            for (auto kind : {PieceKind::Single, PieceKind::Chain, PieceKind::Reversal, PieceKind::Diagonal,
                              PieceKind::Tile, PieceKind::Dense})
              if (const double cost = cost_of(kind, ops.subspan(i, j - i), n, runs, dense); cost > 0)
                best[i] = std::min(best[i], cost + best[j]);
        }
        CHECK(std::abs(plan.cost - best[0]) < 1e-9);
      }
  }
}

TEST_CASE("Runs are only used where they save something", "[plan]") {
  auto kinds = [](const std::string& ops) {
    std::vector<PieceKind> out;
    for (const auto& p : qsim::plan_runs(qsim::parse_circuit("qubits 12\n" + ops).ops, 12, kAll).pieces) out.push_back(p.kind);
    return out;
  };
  using Kinds = std::vector<PieceKind>;
  std::string ladder, far;
  for (int q = 0; q < 11; ++q) ladder += "cp 0.3 " + std::to_string(q) + " 11\n";
  for (int i = 0; i < 12; ++i) far += "rz 0.2 " + std::to_string(i) + "\ncz " + std::to_string(i % 4) + " " + std::to_string(8 + i % 3) + "\n";
  CHECK(kinds("rz 0.1 5\n") == Kinds{PieceKind::Single});
  CHECK(kinds("h 5\n") == Kinds{PieceKind::Single});
  CHECK(kinds("cx 4 5\n") == Kinds{PieceKind::Single});
  CHECK(kinds("h 4\nh 5\n") == Kinds{PieceKind::Tile});
  CHECK(kinds(ladder) == Kinds{PieceKind::Chain});
  CHECK(kinds(far) == Kinds{PieceKind::Diagonal});
  CHECK(kinds("") == Kinds{});
}

TEST_CASE("The planner takes one launch when two cost the same", "[plan]") {
  // 60 gates fit in one tile. Cut in two, their costs add up to the same sum but for rounding.
  std::string text = "qubits 12\n";
  for (int layer = 0; layer < 4; ++layer) {
    for (int q = 0; q < 10; ++q) text += "u3 0.3 0.2 0.1 " + std::to_string(q) + "\n";
    for (int q = 0; q < 5; ++q) text += "cx " + std::to_string(q) + " " + std::to_string(q + 5) + "\n";
  }
  const auto c = qsim::parse_circuit(text);
  const qsim::RunKernels tiles{.tiles = true};
  CHECK(qsim::plan_runs(c.ops, c.num_qubits, tiles).pieces.size() == 1);
}

TEST_CASE("Tables and listed pairs of a diagonal run cost something past the first few", "[plan]") {
  // rz on 25 qubits fills five tables. The cz are on qubits that share no table.
  auto cost = [](int pairs) {
    std::string text = "qubits 25\n";
    for (int q = 0; q < 25; ++q) text += "rz 0.3 " + std::to_string(q) + "\n";
    for (int i = 0; i < pairs; ++i) text += "cz " + std::to_string(i % 6) + " " + std::to_string(24 - i) + "\n";
    const auto c = qsim::parse_circuit(text);
    const auto plan = qsim::plan_runs(c.ops, c.num_qubits, {.diagonal = true});
    REQUIRE(plan.pieces.size() == 1);
    return plan.cost;
  };
  CHECK(cost(0) == 1);
  CHECK(std::abs(cost(4) - 1.02) < 1e-9);
  CHECK(std::abs(cost(16) - 1.50) < 1e-9);
}

TEST_CASE("Blocks of six qubits are only made where they pay", "[plan][fusion]") {
  auto sixes = [](const qsim::Circuit& c) {
    return std::count_if(c.ops.begin(), c.ops.end(), [](const Op& op) { return op.name == "fused" && op.arity() == 6; });
  };
  auto layers = [](int n, int count) {
    std::string text = "qubits " + std::to_string(n) + "\n";
    for (int i = 0; i < count; ++i)
      for (int q = 0; q < n; ++q)
        text += "u3 0.3 0.2 0.1 " + std::to_string(q) + "\ncx " + std::to_string(q) + " " + std::to_string((q + 1) % n) + "\n";
    return qsim::parse_circuit(text);
  };
  // Without tiles, or 40 layers on 6 qubits would be a few tiles.
  for (const auto runs : {qsim::RunKernels{}, qsim::RunKernels{.chains = true, .reversal = true, .diagonal = true}}) {
    INFO("runs " << runs.chains);
    const auto wide = layers(9, 4), deep = layers(6, 40);
    const auto five = qsim::fuse_circuit(wide, 5, qsim::FusionStrategy::Best, runs);
    const auto six = qsim::fuse_circuit(wide, 6, qsim::FusionStrategy::Best, runs);
    CHECK(sixes(six) == 0);
    CHECK(qsim::pass_cost(six, runs) <= qsim::pass_cost(five, runs));
    const auto one = qsim::fuse_circuit(deep, 6, qsim::FusionStrategy::Best, runs);
    CHECK(sixes(one) == 1);
    CHECK(one.ops.size() == 1);
  }
}

TEST_CASE("Slow doubles make large dense blocks a bad deal", "[plan][fusion]") {
  auto largest = [](const qsim::Circuit& c) {
    std::size_t k = 0;
    for (const auto& op : c.ops)
      if (op.name == "fused") k = std::max(k, op.targets.size());
    return k;
  };
  std::string layer;
  for (int q = 0; q < 5; ++q)
    layer += "u3 0.3 0.2 0.1 " + std::to_string(q) + "\ncx " + std::to_string(q) + " " + std::to_string((q + 1) % 5) + "\n";
  const auto c = qsim::parse_circuit("qubits 9\n" + layer);  // too small for a tile
  CHECK(largest(qsim::fuse_circuit(c, 5, qsim::FusionStrategy::Best, kAll)) == 5);
  const auto slow = qsim::fuse_circuit(c, 5, qsim::FusionStrategy::Best, kAllSlow);
  CHECK(largest(slow) < 5);
  const auto deep = qsim::parse_circuit("qubits 9\n" + layer + layer + layer);  // but enough gates pay for one
  CHECK(largest(qsim::fuse_circuit(deep, 5, qsim::FusionStrategy::Best, kAllSlow)) == 5);
  CHECK(qsim::pass_cost(slow, kAllSlow) < qsim::pass_cost(c, kAllSlow));
  // Asking for larger blocks never makes the plan dearer.
  double last = qsim::pass_cost(c, kAllSlow);
  for (int k = 1; k <= 6; ++k) {
    const double cost = qsim::pass_cost(qsim::fuse_circuit(c, k, qsim::FusionStrategy::Best, kAllSlow), kAllSlow);
    CHECK(cost <= last + 1e-9);
    last = cost;
  }
}

TEST_CASE("Fusion around all runs is exact, and runs as cheaply as planned", "[plan][fusion]") {
  int reordered = 0;
  for (unsigned seed = 1; seed <= 12; ++seed) {
    const int n = 11 + static_cast<int>(seed % 3);
    const auto c = random_circuit(n, 150, 100 + seed);
    qsim::CpuStateVector<double> want(n);
    want.run(qsim::parse_circuit("qubits " + std::to_string(n) + "\nh 0\nry 0.4 1\nh 2\nry 1 5\nh 7\nh 10\n"));
    qsim::CpuStateVector<double> start = want;
    want.run(c);
    for (const auto runs : {kAll, kAllSlow})
      for (int k : {1, 3, 5}) {
        INFO("seed " << seed << ", K " << k << ", slow " << runs.slow_doubles);
        const auto f = qsim::fuse_circuit(c, k, qsim::FusionStrategy::Best, runs);
        qsim::CpuStateVector<double> got = start;
        got.run(f);
        CHECK(max_diff(got.amps(), want.amps()) < 1e-12);
        const double cost = qsim::pass_cost(f, runs), in_order = qsim::plan_runs(c.ops, n, runs, k).cost;
        CHECK(cost <= in_order + 1e-9);
        reordered += cost < in_order - 1e-9;
        for (const auto& op : f.ops)
          if (op.name == "fused") CHECK(op.arity() <= k);
      }
  }
  CHECK(reordered > 36);  // of 72: changing the order of the ops usually helps
}
