// Gate fusion: fused circuits must give exactly the same state as the original, and the pass must
// follow its rules (block size cap, single ops untouched, order preserved).
//   Run: qsim_tests "[fusion]"

#include <algorithm>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstdio>
#include <numeric>
#include <random>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "max_diff.hpp"
#include "qsim/circuit.hpp"
#include "qsim/cpu_statevector.hpp"
#ifdef QSIM_HAS_CUDA
#include "qsim/cuda_statevector.hpp"
#endif
#include "qsim/fusion.hpp"
#include "qsim/phase_chain.hpp"
#include "qsim/reversal.hpp"

using qsim::Circuit;
using qsim::CpuStateVector;

namespace {

std::string num(double x) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

// Mixed circuit biased towards neighbouring qubits (so there is something to fuse), with every
// op kind: 1-qubit, parameterised, controlled, swap, ccx/cswap, explicit 1-3 qubit matrices.
std::string circuit_text(int n, int depth, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> ang(-6.3, 6.3);
  auto near = [&](int q, int d) { return (q + 1 + static_cast<int>(rng() % static_cast<unsigned>(d))) % n; };
  std::string t = "qubits " + std::to_string(n) + "\n";
  for (int i = 0; i < depth; ++i) {
    const int a = static_cast<int>(rng() % static_cast<unsigned>(n));
    int b = near(a, 2), c = near(b, 2);
    if (c == a) c = (b + 1) % n == a ? (b + 2) % n : (b + 1) % n;
    const std::string A = std::to_string(a), B = std::to_string(b), C = std::to_string(c);
    switch (rng() % 9) {
      case 0: t += "h " + A; break;
      case 1: t += "u3 " + num(ang(rng)) + " " + num(ang(rng)) + " " + num(ang(rng)) + " " + A; break;
      case 2: t += "p " + num(ang(rng)) + " " + A; break;
      case 3: t += "cx " + A + " " + B; break;
      case 4: t += "cp " + num(ang(rng)) + " " + A + " " + B; break;
      case 5: t += "swap " + A + " " + B; break;
      case 6: t += (c != a && c != b) ? "ccx " + A + " " + B + " " + C : "cz " + A + " " + B; break;
      case 7: t += (c != a && c != b) ? "cswap " + A + " " + B + " " + C : "cy " + A + " " + B; break;
      default: {  // 2-qubit permutation-with-phases matrix
        std::vector<int> perm(4);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<std::complex<double>> m(16);
        for (int col = 0; col < 4; ++col) m[static_cast<std::size_t>(perm[col] * 4 + col)] = std::polar(1.0, ang(rng));
        t += "mat 2 " + B + " " + A;
        for (const auto& z : m) t += " " + num(z.real()) + " " + num(z.imag());
      }
    }
    t += "\n";
  }
  return t;
}

std::vector<std::complex<double>> run_cpu(const Circuit& c) {
  CpuStateVector<double> sv(c.num_qubits);
  sv.run(c);
  return {sv.amps().begin(), sv.amps().end()};
}

int qubits_touched(const qsim::Op& op) { return op.arity() + static_cast<int>(op.controls.size()); }

}  // namespace

TEST_CASE("fusion never changes the result (both strategies)", "[fusion]") {
  using S = qsim::FusionStrategy;
  for (unsigned seed = 1; seed <= 8; ++seed) {
    const auto c = qsim::parse_circuit(circuit_text(8, 120, seed));
    const auto want = run_cpu(c);
    for (S s : {S::InOrder, S::Commuting, S::Best}) {
      for (int k = 1; k <= 6; ++k) {
        const auto f = qsim::fuse_circuit(c, k, s);
        CpuStateVector<double> sv(c.num_qubits);
        sv.run(f);
        INFO("seed " << seed << ", strategy " << static_cast<int>(s) << ", fuse " << k << ": " << c.ops.size()
                     << " -> " << f.ops.size() << " ops");
        CHECK(max_diff(want, sv.amps()) < 1e-11);
        for (const auto& op : f.ops)
          if (op.name == "fused") CHECK(op.arity() <= k);
      }
    }
  }
}

TEST_CASE("commuting fusion is exact on wide, shallow-layer circuits", "[fusion]") {
  // The case it exists for: layers of 1-qubit gates on every qubit plus neighbour 2-qubit gates.
  // Many blocks stay open at once; check the result and that it never needs more passes.
  for (int n : {6, 9, 12}) {
    std::string t = "qubits " + std::to_string(n) + "\n";
    for (int layer = 0; layer < 12; ++layer) {
      for (int q = 0; q < n; ++q)
        t += "u3 " + num(0.1 * (layer + 1)) + " " + num(0.07 * q) + " " + num(-0.3) + " " + std::to_string(q) + "\n";
      for (int q = layer % 2; q + 1 < n; q += 2) t += "cz " + std::to_string(q) + " " + std::to_string(q + 1) + "\n";
      if (layer % 3 == 2) t += "cx " + std::to_string(n - 1) + " 0\n";  // a long-range gate across all blocks
    }
    const auto c = qsim::parse_circuit(t);
    const auto want = run_cpu(c);
    for (int k = 2; k <= 5; ++k) {
      const auto fc = qsim::fuse_circuit(c, k, qsim::FusionStrategy::Commuting);
      const auto fi = qsim::fuse_circuit(c, k, qsim::FusionStrategy::InOrder);
      CpuStateVector<double> sv(n);
      sv.run(fc);
      INFO(n << " qubits, fuse " << k << ": in-order " << fi.ops.size() << " ops, commuting " << fc.ops.size());
      CHECK(max_diff(want, sv.amps()) < 1e-11);
      CHECK(fc.ops.size() <= fi.ops.size());
    }
  }
}

TEST_CASE("Best picks the cheaper of the two strategies", "[fusion]") {
  using S = qsim::FusionStrategy;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    const auto c = qsim::parse_circuit(circuit_text(10, 150, seed));
    for (int k = 2; k <= 5; ++k) {
      const double best = qsim::pass_cost(qsim::fuse_circuit(c, k, S::Best));
      const double in = qsim::pass_cost(qsim::fuse_circuit(c, k, S::InOrder));
      const double co = qsim::pass_cost(qsim::fuse_circuit(c, k, S::Commuting));
      INFO("seed " << seed << ", fuse " << k << ": in-order " << in << ", commuting " << co << ", best " << best);
      CHECK(best == std::min(in, co));
    }
  }
}

TEST_CASE("cost model: controls, phase gates and swaps skip state, but not on qubits 0 and 1", "[fusion]") {
  const std::pair<const char*, double> cases[] = {
      {"h 4", 1.0},       {"rz 0.3 4", 1.0},  {"cx 2 0", 0.5},   {"ccx 2 3 4", 0.25}, {"cx 1 4", 1.0},
      {"ccx 0 3 4", 0.5}, {"z 2", 0.5},       {"t 1", 1.0},      {"cz 2 3", 0.25},    {"cp 0.3 0 3", 0.5},
      {"cp 0.3 3 0", 0.5}, {"cz 0 1", 1.0},   {"swap 2 3", 0.5}, {"swap 1 3", 1.0},   {"cswap 4 2 3", 0.25},
      {"crz 0.3 2 3", 0.5}};
  double sum = 0;
  std::string all = "qubits 5\n";
  for (const auto& [line, want] : cases) {
    INFO(line);
    CHECK(qsim::pass_cost(qsim::parse_circuit("qubits 5\n" + std::string(line)).ops[0]) == want);
    sum += want;
    all += std::string(line) + "\n";
  }
  CHECK(qsim::pass_cost(qsim::parse_circuit(all)) == sum);
}

TEST_CASE("fusion keeps ops apart when one dense pass would cost more", "[fusion]") {
  using S = qsim::FusionStrategy;
  auto names = [](const std::string& text, S s) {
    std::string out;
    for (const auto& op : qsim::fuse_circuit(qsim::parse_circuit("qubits 7\n" + text), 5, s).ops) out += op.name + " ";
    return out;
  };
  for (S s : {S::InOrder, S::Commuting, S::Best}) {
    CHECK(names("cp 0.3 2 3\ncp 0.4 2 4", s) == "cp cp ");                                   // 1/2 pass < 1
    CHECK(names("cp 0.3 2 3\ncp 0.4 2 4\ncp 0.5 2 5\ncp 0.6 2 6", s) == "fused ");         // a tie: one launch
    CHECK(names("cp 0.3 0 3\ncp 0.4 0 4", s) == "fused ");                                   // 1/2 each: a tie
    CHECK(names("h 3\ncp 0.3 2 3", s) == "fused ");
  }
  // Never worse than not fusing, whatever the circuit.
  for (unsigned seed = 1; seed <= 8; ++seed) {
    const auto c = qsim::parse_circuit(circuit_text(9, 120, seed));
    for (S s : {S::InOrder, S::Commuting, S::Best})
      for (int k = 1; k <= 6; ++k) CHECK(qsim::pass_cost(qsim::fuse_circuit(c, k, s)) <= qsim::pass_cost(c));
  }
}

TEST_CASE("fusion merges what it should and leaves the rest alone", "[fusion]") {
  using qsim::fuse_circuit;
  using qsim::parse_circuit;

  // Same qubit, three gates -> one 1-qubit block.
  auto f = fuse_circuit(parse_circuit("qubits 3\nh 0\nt 0\nh 0"), 1);
  REQUIRE(f.ops.size() == 1);
  CHECK(f.ops[0].name == "fused");
  CHECK(f.ops[0].targets == std::vector<int>{0});

  // Block cap: with K = 1 each qubit change starts a new block.
  CHECK(fuse_circuit(parse_circuit("qubits 3\nh 0\nh 1\ncx 0 1"), 1).ops.size() == 3);
  // With K = 2, all three fit on {0, 1}; the control becomes part of the dense block.
  f = fuse_circuit(parse_circuit("qubits 3\nh 0\nh 1\ncx 0 1"), 2);
  REQUIRE(f.ops.size() == 1);
  CHECK(f.ops[0].targets == std::vector<int>{0, 1});
  CHECK(f.ops[0].controls.empty());

  // A lone op stays exactly as it was, controls and all.
  f = fuse_circuit(parse_circuit("qubits 3\ncx 2 0"), 4);
  REQUIRE(f.ops.size() == 1);
  CHECK(f.ops[0].name == "cx");
  CHECK(f.ops[0].controls == std::vector<int>{2});

  // An op wider than K passes through and splits the blocks around it.
  f = fuse_circuit(parse_circuit("qubits 4\nh 0\nh 0\nccx 0 1 2\nh 3\nh 3"), 2);
  REQUIRE(f.ops.size() == 3);
  CHECK(f.ops[1].name == "ccx");

  // A gate on qubit 1 between two gates on qubit 0: the in-order strategy can't skip over it...
  f = fuse_circuit(parse_circuit("qubits 2\nh 0\nx 1\nh 0"), 1, qsim::FusionStrategy::InOrder);
  CHECK(f.ops.size() == 3);
  // ...the commuting one can (x 1 commutes with h 0): {h 0, h 0} and {x 1}.
  f = fuse_circuit(parse_circuit("qubits 2\nh 0\nx 1\nh 0"), 1, qsim::FusionStrategy::Commuting);
  CHECK(f.ops.size() == 2);
  // Interleaved 1-qubit gates on two qubits: 4 passes in order, 2 commuting.
  CHECK(fuse_circuit(parse_circuit("qubits 2\nh 0\nh 1\nt 0\nt 1"), 1, qsim::FusionStrategy::InOrder).ops.size() == 4);
  CHECK(fuse_circuit(parse_circuit("qubits 2\nh 0\nh 1\nt 0\nt 1"), 1, qsim::FusionStrategy::Commuting).ops.size() == 2);
  // But never across a gate that shares a qubit: cx 0 1 sits between the two h 0's.
  f = fuse_circuit(parse_circuit("qubits 3\nh 0\ncx 0 1\nh 0\nh 2"), 1, qsim::FusionStrategy::Commuting);
  REQUIRE(f.ops.size() == 4);
  CHECK(f.ops[1].name == "cx");
}

TEST_CASE("fused blocks never touch more than K qubits", "[fusion]") {
  const auto c = qsim::parse_circuit(circuit_text(12, 300, 99));
  for (auto s : {qsim::FusionStrategy::InOrder, qsim::FusionStrategy::Commuting}) {
    for (int k = 1; k <= 6; ++k) {
      const auto f = qsim::fuse_circuit(c, k, s);
      INFO("fuse " << k << ", strategy " << static_cast<int>(s));
      for (const auto& op : f.ops) CHECK((op.name != "fused" || qubits_touched(op) <= k));
      CHECK(f.ops.size() <= c.ops.size());
    }
  }
  CHECK_THROWS(qsim::fuse_circuit(c, 0));
  CHECK_THROWS(qsim::fuse_circuit(c, 7));
}

#ifdef QSIM_HAS_CUDA
TEMPLATE_TEST_CASE("GPU runs fused circuits correctly", "[fusion][cuda]", float, double) {
  const double tol = std::is_same_v<TestType, float> ? 1e-4 : 1e-11;
  for (unsigned seed = 1; seed <= 4; ++seed) {
    const auto c = qsim::parse_circuit(circuit_text(14, 200, seed));
    const auto want = run_cpu(c);
    for (int k = 2; k <= 6; ++k) {
      const auto f = qsim::fuse_circuit(c, k);
      qsim::CudaStateVector<TestType> gpu(c.num_qubits);
      gpu.run(f);
      const auto got = gpu.download();
      INFO("seed " << seed << ", fuse " << k);
      CHECK(max_diff(got, want) < tol);
    }
  }
}
#endif  // QSIM_HAS_CUDA

// --- Fusion around phase chains and qubit reversals ---

namespace {

// Phase-heavy circuits: short ladders on random qubits, with other gates thrown in.
std::string chain_circuit(int n, int ops, unsigned seed) {
  std::mt19937 rng(seed);
  auto qubit = [&] { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
  std::string text = "qubits " + std::to_string(n) + "\n";
  for (int made = 0, shared = qubit(); made < ops; ++made) {
    if (rng() % 4 == 0) shared = qubit();
    int other = qubit();
    while (other == shared) other = qubit();
    const std::string s = std::to_string(shared), o = std::to_string(other);
    switch (rng() % 8) {
      case 0: text += "h " + s + "\n"; break;
      case 1: text += "swap " + s + " " + o + "\n"; break;
      case 2: text += "p " + num(0.1 + 0.2 * made) + " " + s + "\n"; break;
      default: text += "cp " + num(0.3 + 0.2 * made) + " " + (made % 2 ? s + " " + o : o + " " + s) + "\n";
    }
  }
  return text;
}

constexpr qsim::RunKernels kChains{.chains = true};
constexpr qsim::RunKernels kBoth{.chains = true, .reversal = true};

// The lowest cost of any way to cut ops[i..] into single ops, phase chains, reversals and dense blocks, by
// trying all.
double cheapest(const Circuit& c, int K, std::size_t i, qsim::RunKernels runs) {
  if (i == c.ops.size()) return 0;
  double best = qsim::pass_cost(c.ops[i]) + cheapest(c, K, i + 1, runs);
  std::vector<bool> seen(static_cast<std::size_t>(c.num_qubits), false);
  for (std::size_t j = i; j < c.ops.size(); ++j) {
    for (int q : c.ops[j].targets) seen[static_cast<std::size_t>(q)] = true;
    for (int q : c.ops[j].controls) seen[static_cast<std::size_t>(q)] = true;
    const double rest = cheapest(c, K, j + 1, runs);
    if (j > i && std::count(seen.begin(), seen.end(), true) <= K) best = std::min(best, 1 + rest);
    const auto piece = std::span<const qsim::Op>(c.ops).subspan(i, j + 1 - i);
    if (runs.reversal && qsim::find_reversal(piece, c.num_qubits) == piece.size())
      best = std::min(best, qsim::kReversalCost + rest);
    const auto span = qsim::find_phase_span(piece, c.num_qubits);
    if (span.length == piece.size()) best = std::min(best, span.cost + rest);
  }
  return best;
}

}  // namespace

TEST_CASE("cost model counts a phase chain once when asked to", "[fusion][chain]") {
  const auto c = qsim::parse_circuit("qubits 9\nh 6\ncp 0.1 2 6\ncp 0.1 3 6\ncp 0.1 4 6\ncp 0.1 5 6\nh 5\ncp 0.1 2 5\n");
  CHECK(qsim::pass_cost(c) == 2 + 5 * 0.25);
  CHECK(qsim::pass_cost(c, kChains) == 2 + 0.5 + 0.25);
}

TEST_CASE("fusion around phase chains finds the cheapest cut", "[fusion][chain]") {
  // The backend takes the longest chain at each op, not always the one the plan had in mind.
  int missed = 0;
  for (unsigned seed = 1; seed <= 40; ++seed) {
    const auto c = qsim::parse_circuit(chain_circuit(7, 9, seed));
    for (int k : {1, 2, 3, 5}) {
      INFO("seed " << seed << ", K " << k);
      const auto f = qsim::fuse_circuit(c, k, qsim::FusionStrategy::Best, kChains);
      const double over = qsim::pass_cost(f, kChains) - cheapest(c, k, 0, kChains);
      CHECK(over <= 0.25);
      if (over > 0) ++missed;
    }
  }
  CHECK(missed <= 2);  // of 160
}

TEST_CASE("fusion around phase chains is exact and never costs more", "[fusion][chain]") {
  for (unsigned seed = 1; seed <= 12; ++seed) {
    const auto c = qsim::parse_circuit(seed % 3 ? chain_circuit(9, 80, seed) : circuit_text(9, 80, seed));
    CpuStateVector<double> ref(9);
    ref.run(c);
    for (int k = 1; k <= 6; ++k) {
      INFO("seed " << seed << ", K " << k);
      const auto f = qsim::fuse_circuit(c, k, qsim::FusionStrategy::Best, kChains);
      CpuStateVector<double> got(9);
      got.run(f);
      CHECK(max_diff(got.amps(), ref.amps()) < 1e-12);
      CHECK(qsim::pass_cost(f, kChains) <= qsim::pass_cost(c, kChains));
      CHECK(qsim::pass_cost(f, kChains) <= qsim::pass_cost(qsim::fuse_circuit(c, k), kChains));
      for (const auto& op : f.ops)
        if (op.name == "fused") CHECK(op.arity() <= k);
    }
  }
}

TEST_CASE("fusion keeps the ladders of a QFT whole when the backend runs chains", "[fusion][chain]") {
  constexpr int n = 25;
  std::string text = "qubits 25\n";
  for (int q = n - 1; q >= 0; --q) {
    text += "h " + std::to_string(q) + "\n";
    for (int j = q - 1; j >= 0; --j)
      text += "cp " + num(0.1 + 0.01 * j) + " " + std::to_string(j) + " " + std::to_string(q) + "\n";
  }
  const auto c = qsim::parse_circuit(text);
  CHECK(qsim::pass_cost(c, kChains) == 25 + 23 * 0.5 + 1);  // h, the ladders of qubits 24..2, one cp on 0 and 1
  // At worst, 20 h and 20 ladders stay as they are and the last five qubits share a block.
  CHECK(qsim::pass_cost(qsim::fuse_circuit(c, 5, qsim::FusionStrategy::Best, kChains), kChains) <= 20 + 20 * 0.5 + 1);
  CHECK(qsim::pass_cost(qsim::fuse_circuit(c, 5)) > 60);  // without chains
}

TEST_CASE("fusion around qubit reversals finds the cheapest cut and stays exact", "[fusion][reversal]") {
  // 5 qubits: swaps 0-4 and 1-3 reverse them. Gates on all sides give dense blocks a reason to take a swap.
  int whole = 0;
  for (unsigned seed = 1; seed <= 40; ++seed) {
    const std::string other = chain_circuit(5, 4, seed + 100);
    const auto c = qsim::parse_circuit(chain_circuit(5, 4, seed) + "swap 0 4\nswap 1 3\n" +
                                       other.substr(other.find('\n') + 1));
    CpuStateVector<double> ref(5);
    ref.run(c);
    for (int k : {1, 2, 3, 4}) {
      INFO("seed " << seed << ", K " << k);
      const auto f = qsim::fuse_circuit(c, k, qsim::FusionStrategy::Best, kBoth);
      CHECK(qsim::pass_cost(f, kBoth) <= cheapest(c, k, 0, kBoth) + 0.25);
      CpuStateVector<double> got(5);
      got.run(f);
      CHECK(max_diff(got.amps(), ref.amps()) < 1e-12);
      if (qsim::pass_cost(f, kBoth) < qsim::pass_cost(f, kChains)) ++whole;
    }
  }
  CHECK(whole > 20);  // it does keep reversals
}

TEST_CASE("fusion keeps the closing swaps of a QFT whole", "[fusion][reversal]") {
  constexpr int n = 25;
  std::string text = "qubits 25\n", swaps;
  for (int q = n - 1; q >= 0; --q) {
    text += "h " + std::to_string(q) + "\n";
    for (int j = q - 1; j >= 0; --j)
      text += "cp " + num(0.1 + 0.01 * j) + " " + std::to_string(j) + " " + std::to_string(q) + "\n";
  }
  for (int q = 0; q < n / 2; ++q) swaps += "swap " + std::to_string(q) + " " + std::to_string(n - 1 - q) + "\n";
  const auto c = qsim::parse_circuit(text + swaps), no_swaps = qsim::parse_circuit(text);
  CHECK(qsim::pass_cost(c, kChains) == qsim::pass_cost(no_swaps, kChains) + 7);
  CHECK(qsim::pass_cost(c, kBoth) == qsim::pass_cost(no_swaps, kChains) + 1);
  for (int k : {2, 3, 4, 5, 6}) {
    const auto with = qsim::fuse_circuit(c, k, qsim::FusionStrategy::Best, kBoth);
    const auto without = qsim::fuse_circuit(no_swaps, k, qsim::FusionStrategy::Best, kChains);
    CHECK(qsim::pass_cost(with, kBoth) <= qsim::pass_cost(without, kChains) + 1);
  }
}
