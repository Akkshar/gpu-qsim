// Greedy order-preserving gate fusion (see include/qsim/fusion.hpp).

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "qsim/fusion.hpp"
#include "qsim/phase_chain.hpp"
#include "qsim/reversal.hpp"

namespace qsim {
namespace {

std::vector<int> qubits_of(const Op& op) {
  std::vector<int> q(op.targets);
  q.insert(q.end(), op.controls.begin(), op.controls.end());
  std::sort(q.begin(), q.end());
  return q;
}

std::vector<int> merged(const std::vector<int>& a, const std::vector<int>& b) {
  std::vector<int> out;
  std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
  return out;
}

// U <- E(op) * U, where U is the D x D matrix of the block so far on qubits `qs` (bit j of a matrix
// index <-> qs[j]) and E(op) is op embedded on those qubits. Done column by column: each column of U
// is a 2^q-amplitude "state" and gets the op applied to it like in the simulator.
void apply_to_block(Matrix& U, const std::vector<int>& qs, const Op& op) {
  const std::size_t D = std::size_t{1} << qs.size();
  auto pos = [&](int q) {
    return static_cast<int>(std::lower_bound(qs.begin(), qs.end(), q) - qs.begin());
  };
  const int k = op.arity();
  const std::size_t K = std::size_t{1} << k;
  std::vector<int> tpos(static_cast<std::size_t>(k));
  std::size_t tmask = 0, cmask = 0;
  for (int j = 0; j < k; ++j) {
    tpos[static_cast<std::size_t>(j)] = pos(op.targets[static_cast<std::size_t>(j)]);
    tmask |= std::size_t{1} << tpos[static_cast<std::size_t>(j)];
  }
  for (int c : op.controls) cmask |= std::size_t{1} << pos(c);

  // member[m] = block-index bits for op-matrix index m (targets[j] <-> bit j of m).
  std::vector<std::size_t> member(K, 0);
  for (std::size_t m = 0; m < K; ++m)
    for (int j = 0; j < k; ++j)
      if ((m >> j) & 1) member[m] |= std::size_t{1} << tpos[static_cast<std::size_t>(j)];

  std::vector<cdouble> in(K), col(D);
  for (std::size_t c = 0; c < D; ++c) {  // each column of U
    for (std::size_t i = 0; i < D; ++i) col[i] = U[i * D + c];
    for (std::size_t base = 0; base < D; ++base) {
      if ((base & tmask) != 0 || (base & cmask) != cmask) continue;  // one visit per group, controls on
      for (std::size_t m = 0; m < K; ++m) in[m] = col[base | member[m]];
      for (std::size_t r = 0; r < K; ++r) {
        cdouble s = 0;
        for (std::size_t m = 0; m < K; ++m) s += op.matrix[r * K + m] * in[m];
        col[base | member[r]] = s;
      }
    }
    for (std::size_t i = 0; i < D; ++i) U[i * D + c] = col[i];
  }
}

Op fuse_block(const std::vector<const Op*>& block, const std::vector<int>& qs) {
  const std::size_t D = std::size_t{1} << qs.size();
  Op out;
  out.name = "fused";
  out.targets = qs;
  out.matrix.assign(D * D, cdouble{0});
  for (std::size_t i = 0; i < D; ++i) out.matrix[i * D + i] = 1;
  for (const Op* op : block) apply_to_block(out.matrix, qs, *op);
  return out;
}

}  // namespace

namespace {

// Appends the block to `out`: as one dense op, or op by op when that costs less.
void emit_block(Circuit& out, const std::vector<const Op*>& ops, const std::vector<int>& qs) {
  double apart = 0;
  for (const Op* op : ops) apart += pass_cost(*op);
  if (ops.size() > 1) {
    Op dense = fuse_block(ops, qs);
    if (pass_cost(dense) <= apart) {  // on a tie, fewer launches
      out.ops.push_back(std::move(dense));
      return;
    }
  }
  for (const Op* op : ops) out.ops.push_back(*op);
}

// Commutation-aware fusion (M3.4). Keeps several open blocks on pairwise-disjoint qubit sets; a gate
// joins (and if needed merges) the open blocks it touches as long as the union stays <= K qubits.
// Gates on disjoint qubits commute, so letting unrelated blocks stay open while others grow is exact.
// Invariant: for every qubit, the blocks that touch it are emitted in input order (a block is only
// closed when a later gate on one of its qubits can't join it, and that gate's block is emitted after).
Circuit fuse_commuting(const Circuit& c, int K) {
  struct Block {
    std::vector<int> qs;          // sorted
    std::vector<std::size_t> ops; // indices into c.ops, ascending
    bool open = false;
  };
  Circuit out;
  out.num_qubits = c.num_qubits;
  std::vector<Block> blocks;
  std::vector<int> owner(static_cast<std::size_t>(c.num_qubits), -1);  // qubit -> open block, or -1

  auto close = [&](int b) {
    Block& blk = blocks[static_cast<std::size_t>(b)];
    std::vector<const Op*> ops;
    for (std::size_t i : blk.ops) ops.push_back(&c.ops[i]);
    emit_block(out, ops, blk.qs);
    for (int q : blk.qs) owner[static_cast<std::size_t>(q)] = -1;
    blk.open = false;
  };

  for (std::size_t i = 0; i < c.ops.size(); ++i) {
    const std::vector<int> oq = qubits_of(c.ops[i]);
    std::vector<int> touched;
    for (int q : oq) {
      const int b = owner[static_cast<std::size_t>(q)];
      if (b >= 0 && std::find(touched.begin(), touched.end(), b) == touched.end()) touched.push_back(b);
    }

    if (static_cast<int>(oq.size()) > K) {  // too wide to fuse: flush what it depends on, pass it through
      for (int b : touched) close(b);
      out.ops.push_back(c.ops[i]);
      continue;
    }

    // Keep the biggest touched blocks that still fit together with this gate; close the rest (they
    // share a qubit with the gate, so they have to come before it anyway).
    std::sort(touched.begin(), touched.end(), [&](int a, int b) {
      return blocks[static_cast<std::size_t>(a)].qs.size() > blocks[static_cast<std::size_t>(b)].qs.size();
    });
    std::vector<int> keep, qs = oq;
    for (int b : touched) {
      std::vector<int> m = merged(qs, blocks[static_cast<std::size_t>(b)].qs);
      if (static_cast<int>(m.size()) <= K) {
        qs = std::move(m);
        keep.push_back(b);
      } else {
        close(b);
      }
    }

    Block nb;
    nb.qs = qs;
    nb.open = true;
    for (int b : keep) {
      Block& old = blocks[static_cast<std::size_t>(b)];
      nb.ops.insert(nb.ops.end(), old.ops.begin(), old.ops.end());
      old.open = false;
    }
    std::sort(nb.ops.begin(), nb.ops.end());  // kept blocks are disjoint: any order is valid; keep input order
    nb.ops.push_back(i);
    blocks.push_back(std::move(nb));
    for (int q : qs) owner[static_cast<std::size_t>(q)] = static_cast<int>(blocks.size() - 1);
  }

  // Remaining open blocks are pairwise disjoint; emit them in order of their first gate.
  std::vector<int> rest;
  for (std::size_t b = 0; b < blocks.size(); ++b)
    if (blocks[b].open) rest.push_back(static_cast<int>(b));
  std::sort(rest.begin(), rest.end(), [&](int a, int b) {
    return blocks[static_cast<std::size_t>(a)].ops.front() < blocks[static_cast<std::size_t>(b)].ops.front();
  });
  for (int b : rest) close(b);
  return out;
}

// The cheapest way to cut the op list, in order, into single ops, phase chains, reversals and dense blocks of
// at most K qubits. Dropping the first op of a chain or block never makes it dearer, so only the longest of
// each starting at an op need a look. A reversal is different: without its first swap it is no reversal. So
// blocks that stop just before one are tried too.
// The backend finds the chains again by itself and takes the longest at each op, so now and then the result
// costs a fraction of a pass more than planned. fuse_circuit compares what will really run.
Circuit fuse_around_runs(const Circuit& c, int K, RunKernels runs) {
  const std::size_t n = c.ops.size();
  const auto from = [&](std::size_t i) { return std::span<const Op>(c.ops).subspan(i); };

  // block_end[i]: how far a block starting at op i reaches. Both ends of the window only move forward.
  std::vector<std::size_t> block_end(n);
  std::array<int, kMaxQubits> uses{};
  std::uint64_t window = 0;
  auto mask_of = [](const Op& op) {
    std::uint64_t m = 0;
    for (int q : qubits_of(op)) m |= std::uint64_t{1} << q;
    return m;
  };
  for (std::size_t i = 0, end = 0; i < n; ++i) {
    for (; end < n && std::popcount(window | mask_of(c.ops[end])) <= K; ++end) {
      window |= mask_of(c.ops[end]);
      for (int q : qubits_of(c.ops[end])) ++uses[static_cast<std::size_t>(q)];
    }
    block_end[i] = end;
    if (end == i) {  // too wide for a block
      block_end[i] = end = i + 1;
      continue;
    }
    for (int q : qubits_of(c.ops[i]))
      if (--uses[static_cast<std::size_t>(q)] == 0) window &= ~(std::uint64_t{1} << q);
  }

  struct Plan {  // for the ops from i on
    double cost = 0;
    int launches = 0;
    std::size_t next = 0;  // where the second piece starts
    bool dense = false;
  };
  std::vector<Plan> best(n + 1);
  std::vector<std::size_t> reversals;  // where one starts, the last first
  for (std::size_t i = n; i-- > 0;) {
    auto offer = [&](double cost, std::size_t next, bool dense) {
      const Plan p{cost + best[next].cost, 1 + best[next].launches, next, dense};
      if (best[i].next == 0 || std::tie(p.cost, p.launches) < std::tie(best[i].cost, best[i].launches)) best[i] = p;
    };
    offer(pass_cost(c.ops[i]), i + 1, false);
    PhaseSpan chain;
    if (runs.chains) chain = find_phase_span(from(i), c.num_qubits);
    if (chain.length > 0) offer(chain.cost, i + chain.length, false);
    if (block_end[i] > i + 1) offer(1, block_end[i], true);
    for (auto r = reversals.rbegin(); r != reversals.rend() && *r < block_end[i]; ++r)
      if (*r > i + 1) offer(1, *r, true);
    const std::size_t swaps = runs.reversal ? find_reversal(from(i), c.num_qubits) : 0;
    if (swaps > 0) {
      offer(kReversalCost, i + swaps, false);
      reversals.push_back(i);
    }
  }

  Circuit out;
  out.num_qubits = c.num_qubits;
  for (std::size_t i = 0; i < n; i = best[i].next) {
    if (!best[i].dense) {
      for (std::size_t j = i; j < best[i].next; ++j) out.ops.push_back(c.ops[j]);
      continue;
    }
    std::vector<const Op*> ops;
    std::vector<int> qs;
    for (std::size_t j = i; j < best[i].next; ++j) {
      ops.push_back(&c.ops[j]);
      qs = merged(qs, qubits_of(c.ops[j]));
    }
    out.ops.push_back(fuse_block(ops, qs));
  }
  return out;
}

}  // namespace

double pass_cost(const Op& op) {
  constexpr int kSectorQubits = 2;  // a 32-byte sector holds 2^2 f32 amplitudes
  auto high = [](int q) { return q >= kSectorQubits; };
  auto halvings = std::count_if(op.controls.begin(), op.controls.end(), high);
  if (is_phase(op) && high(op.targets[0])) ++halvings;
  if (is_swap(op) && high(op.targets[0]) && high(op.targets[1])) ++halvings;
  return 1.0 / static_cast<double>(std::uint64_t{1} << halvings);
}

double pass_cost(const Circuit& c, RunKernels runs) {
  double cost = 0;
  for (std::size_t i = 0; i < c.ops.size();) {
    const auto rest = std::span<const Op>(c.ops).subspan(i);
    if (const std::size_t swaps = runs.reversal ? find_reversal(rest, c.num_qubits) : 0; swaps > 0) {
      cost += kReversalCost;
      i += swaps;
      continue;
    }
    PhaseSpan chain;
    if (runs.chains) chain = find_phase_span(rest, c.num_qubits);
    cost += chain.length > 0 ? chain.cost : pass_cost(c.ops[i]);
    i += std::max<std::size_t>(chain.length, 1);
  }
  return cost;
}

Circuit fuse_circuit(const Circuit& c, int max_qubits, FusionStrategy strategy, RunKernels runs) {
  if (max_qubits < 1 || max_qubits > 6)
    throw std::invalid_argument("fuse_circuit: max_qubits must be 1..6, got " + std::to_string(max_qubits));
  if (strategy == FusionStrategy::Best) {
    Circuit a = fuse_circuit(c, max_qubits, FusionStrategy::Commuting);
    Circuit b = fuse_circuit(c, max_qubits, FusionStrategy::InOrder);
    if (pass_cost(b, runs) < pass_cost(a, runs)) a = std::move(b);
    if (!runs.chains && !runs.reversal) return a;
    b = fuse_around_runs(c, max_qubits, runs);
    return pass_cost(b, runs) < pass_cost(a, runs) ? b : a;
  }
  if (strategy == FusionStrategy::Commuting) return fuse_commuting(c, max_qubits);

  // In-order greedy (M3.2): one open block; close it as soon as the next gate doesn't fit.
  Circuit out;
  out.num_qubits = c.num_qubits;
  std::vector<const Op*> block;
  std::vector<int> qs;

  auto flush = [&] {
    emit_block(out, block, qs);
    block.clear();
    qs.clear();
  };

  for (const Op& op : c.ops) {
    const std::vector<int> oq = qubits_of(op);
    if (static_cast<int>(oq.size()) > max_qubits) {  // too wide to fuse with anything
      flush();
      out.ops.push_back(op);
      continue;
    }
    std::vector<int> m = merged(qs, oq);
    if (static_cast<int>(m.size()) > max_qubits) {
      flush();
      m = oq;
    }
    block.push_back(&op);
    qs = std::move(m);
  }
  flush();
  return out;
}

}  // namespace qsim
