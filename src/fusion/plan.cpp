#include "qsim/plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

#include "qsim/phase_chain.hpp"
#include "qsim/reversal.hpp"
#include "scan.hpp"

namespace qsim {
namespace {

std::uint64_t qubits_of(const Op& op) {
  std::uint64_t m = 0;
  for (int q : op.targets) m |= std::uint64_t{1} << q;
  for (int q : op.controls) m |= std::uint64_t{1} << q;
  return m;
}

// For each op, where the longest block starting there ends, if a block may touch at most K qubits. An op that
// is too wide for a block gets one to itself. Both ends of the window only move forward.
std::vector<std::size_t> block_ends(std::span<const Op> ops, int K) {
  std::vector<std::size_t> ends(ops.size());
  std::array<int, 64> uses{};
  std::uint64_t window = 0;
  auto count = [&](const Op& op, int by) {
    for (std::uint64_t m = qubits_of(op); m; m &= m - 1) {
      const int q = std::countr_zero(m);
      uses[static_cast<std::size_t>(q)] += by;
      if (uses[static_cast<std::size_t>(q)] > 0) window |= std::uint64_t{1} << q;
      else window &= ~(std::uint64_t{1} << q);
    }
  };
  for (std::size_t i = 0, end = 0; i < ops.size(); ++i) {
    while (end < ops.size() && std::popcount(window | qubits_of(ops[end])) <= K) count(ops[end++], 1);
    if (end == i) {
      ends[i] = end = i + 1;
      continue;
    }
    ends[i] = end;
    count(ops[i], -1);
  }
  return ends;
}

}  // namespace

// From the last op back to the first: the cheapest first piece, given the cheapest way to do what follows it.
// Chains and dense blocks of k qubits cost the same whatever their length, and dropping their first op never
// makes them dearer, so only the longest at each op needs a look. Tiles and diagonal runs cost more as they
// grow, so every length counts. And a reversal is no reversal without its first swap, so blocks that stop just
// before one are tried too.
Plan plan_runs(std::span<const Op> ops, int num_qubits, RunKernels runs, int dense_qubits) {
  const std::size_t n = ops.size();
  for (const Op& op : ops) validate_op(op, num_qubits);
  struct Blocks {  // of at most some number of qubits
    double cost;
    std::vector<std::size_t> end;
  };
  std::vector<Blocks> sizes;
  for (int k = runs.slow_doubles ? 1 : std::min(dense_qubits, kOnePassTargets); k > 0 && k <= dense_qubits; ++k)
    sizes.push_back({dense_cost(static_cast<std::size_t>(k), runs.slow_doubles), block_ends(ops, k)});
  std::vector<Brief> briefs;
  if (runs.diagonal || runs.tiles) briefs = briefs_of(ops, num_qubits);

  struct Step {  // for the ops from i on
    double cost = 0;
    std::size_t launches = 0;
    Piece piece;
  };
  std::vector<Step> best(n + 1);
  std::vector<std::size_t> reversals;  // where one starts, the last first
  for (std::size_t i = n; i-- > 0;) {
    Step& here = best[i];
    auto offer = [&](PieceKind kind, std::size_t length, double cost) {
      const Step& rest = best[i + length];
      const double total = cost + rest.cost;
      const std::size_t launches = 1 + rest.launches;
      // Sums of the same costs in another order differ by rounding. That's still a tie: take fewer launches.
      constexpr double kTie = 1e-12;
      if (here.launches == 0 || total < here.cost - kTie || (total <= here.cost + kTie && launches < here.launches))
        here = {total, launches, {kind, i, length}};
    };
    offer(PieceKind::Single, 1, pass_cost(ops[i], runs.slow_doubles));
    if (runs.chains)
      if (const PhaseSpan chain = find_phase_span(ops.subspan(i), num_qubits); chain.length > 0)
        offer(PieceKind::Chain, chain.length, chain.cost);
    for (const Blocks& b : sizes) {
      if (b.end[i] > i + 1) offer(PieceKind::Dense, b.end[i] - i, b.cost);
      for (auto r = reversals.rbegin(); r != reversals.rend() && *r < b.end[i]; ++r)
        if (*r > i + 1) offer(PieceKind::Dense, *r - i, b.cost);
    }
    if (runs.reversal)
      if (const std::size_t swaps = find_reversal(ops.subspan(i), num_qubits); swaps > 0) {
        offer(PieceKind::Reversal, swaps, kReversalCost);
        reversals.push_back(i);
      }
    if (runs.diagonal) {
      DiagonalScan scan(num_qubits);
      const auto rest = std::span<const Brief>(briefs).subspan(i, std::min(n - i, kDiagOps));
      for (std::size_t length = 0; length < rest.size();) {
        const std::size_t taken = scan.add(rest.subspan(length));
        if (taken == 0) break;
        length += taken;
        offer(PieceKind::Diagonal, length, scan.cost(runs.slow_doubles));
      }
    }
    if (runs.tiles) {
      TileScan scan(num_qubits);
      const std::size_t most = std::min(n - i, kTileOps);
      for (std::size_t length = 0; length < most && scan.add(briefs[i + length]);)
        offer(PieceKind::Tile, ++length, scan.cost(runs.slow_doubles));
    }
  }

  Plan plan;
  plan.cost = best[0].cost;
  for (std::size_t i = 0; i < n; i += best[i].piece.length) plan.pieces.push_back(best[i].piece);
  return plan;
}

}  // namespace qsim
