#include "qsim/tile.hpp"

#include <algorithm>

#include "scan.hpp"

namespace qsim {
namespace {

std::uint64_t bit_of(int q) { return std::uint64_t{1} << q; }

}  // namespace

Brief brief_of(const Op& op, int num_qubits) {
  validate_op(op, num_qubits);
  Brief b;
  for (int q : op.controls) b.controls |= bit_of(q);
  b.target = op.targets[0];
  if (is_swap(op)) {
    b.kind = Brief::Kind::Swap;
    b.second = op.targets[1];
  } else if (op.arity() == 1) {
    std::copy(op.matrix.begin(), op.matrix.end(), b.m.begin());
    const auto& m = b.m;
    if (m[1] == 0.0 && m[2] == 0.0 && m[0] != 0.0) b.kind = Brief::Kind::Diagonal;
    else if (m[0] == 0.0 && m[3] == 0.0 && m[1] == 1.0 && m[2] == 1.0) b.kind = Brief::Kind::Flip;
    else b.kind = Brief::Kind::Matrix;
  }
  return b;
}

std::vector<Brief> briefs_of(std::span<const Op> ops, int num_qubits) {
  std::vector<Brief> out;
  out.reserve(ops.size());
  for (const Op& op : ops) out.push_back(brief_of(op, num_qubits));
  return out;
}

bool TileScan::add(const Brief& b) {
  if (!open_ || b.kind == Brief::Kind::Other) return false;
  if (b.kind == Brief::Kind::Diagonal) {
    // first * ratio^(target's bit), so the target needs no place in the tile.
    const cdouble first = b.m[0], ratio = b.m[3] / first;
    const std::uint64_t target = bit_of(b.target);
    if (b.controls == 0) {
      if (const int g = joins_phase_[static_cast<std::size_t>(b.target)]; g >= 0) {
        if (gates_[static_cast<std::size_t>(g)].kind == TileGateKind::Phase && !has_room(0, first)) return false;
        merge(g, b);
        return true;
      }
      if (!has_room(1, first)) return false;
      always_ *= first;
      push(TileGateKind::Phase, -1, target, {ratio});
      joins_[static_cast<std::size_t>(b.target)] = joins_phase_[static_cast<std::size_t>(b.target)] =
          static_cast<std::int8_t>(count_ - 1);
      return true;
    }
    if (!has_room(first == 1.0 ? 1 : 2)) return false;
    if (first != 1.0) push(TileGateKind::Phase, -1, b.controls, {first});
    push(TileGateKind::Phase, -1, b.controls | target, {ratio});
    touch(b.controls | target, false);
    return true;
  }

  if (!fits(b.targets())) return false;
  if (b.kind == Brief::Kind::Swap) {
    if (!has_room(3)) return false;
    const std::uint64_t t = bit_of(b.target), s = bit_of(b.second);
    push(TileGateKind::Flip, b.target, s, b.m);
    push(TileGateKind::Flip, b.second, t | b.controls, b.m);
    push(TileGateKind::Flip, b.target, s, b.m);
    touch(t | s, true);
    touch(b.controls, false);
  } else if (const int g = b.controls ? -1 : joins_[static_cast<std::size_t>(b.target)]; g >= 0) {
    merge(g, b);
  } else {
    if (!has_room(1)) return false;
    push(b.kind == Brief::Kind::Flip ? TileGateKind::Flip : TileGateKind::Matrix, b.target, b.controls, b.m);
    touch(b.targets(), true);
    touch(b.controls, false);
    if (b.controls == 0) {
      const auto here = static_cast<std::int8_t>(count_ - 1);
      joins_[static_cast<std::size_t>(b.target)] = joins_phase_[static_cast<std::size_t>(b.target)] = here;
      if (b.kind == Brief::Kind::Matrix) absorber_ = here;
    }
  }
  tile_ |= b.targets();
  return true;
}

void TileScan::push(TileGateKind kind, int target, std::uint64_t mask, const std::array<cdouble, 4>& m) {
  gates_[static_cast<std::size_t>(count_++)] = {kind, target, mask, m};
  matrices_ += kind == TileGateKind::Matrix;
  flips_ += kind == TileGateKind::Flip;
}

// Gate `gate` becomes b after gate; both act on the same qubit alone.
void TileScan::merge(int gate, const Brief& b) {
  Gate& g = gates_[static_cast<std::size_t>(gate)];
  if (g.kind == TileGateKind::Phase) {
    if (b.kind == Brief::Kind::Diagonal) {
      always_ *= b.m[0];
      g.m[0] *= b.m[3] / b.m[0];
      return;
    }
    g.m = {1, 0, 0, g.m[0]};
  } else if (g.kind == TileGateKind::Flip) {
    g.m = {0, 1, 1, 0};
    --flips_;
  }
  if (g.kind != TileGateKind::Matrix) ++matrices_;
  const auto m = g.m;
  for (std::size_t r = 0; r < 2; ++r)
    for (std::size_t c = 0; c < 2; ++c) g.m[2 * r + c] = b.m[2 * r] * m[c] + b.m[2 * r + 1] * m[2 + c];
  g.kind = TileGateKind::Matrix;
  g.target = b.target;
  g.mask = 0;
  absorber_ = gate;
}

// A gate on more than one qubit was added. It moves amplitudes along `qubits` or only looks at those bits.
void TileScan::touch(std::uint64_t qubits, bool moves) {
  for (; qubits; qubits &= qubits - 1) {
    const auto q = static_cast<std::size_t>(std::countr_zero(qubits));
    joins_[q] = -1;
    if (moves) joins_phase_[q] = -1;
  }
}

// Measured at 25 qubits on an RTX 3070 Ti Laptop (BENCH.md): up to some ten gates the kernel waits for memory,
// after that every gate adds its share of a pass.
double TileScan::cost(bool slow_doubles) const {
  const int phases = count_ - matrices_ - flips_ + needs_extra_phase(always_);
  const double gates = slow_doubles ? 0.78 * matrices_ + 0.29 * phases + 0.045 * flips_
                                    : 0.095 * matrices_ + 0.05 * phases + 0.055 * flips_;
  return std::max(1.0, gates);
}

TileRun TileScan::finish(int num_qubits) const {
  TileRun run;
  std::uint64_t tile = tile_;
  for (int q = 0; std::popcount(tile) < kTileQubits; ++q) tile |= bit_of(q);  // spare places: the lowest qubits
  std::array<int, 64> place{};  // of each tile qubit inside the tile
  for (int q = 0; q < num_qubits; ++q) {
    if (!(tile & bit_of(q))) continue;
    place[static_cast<std::size_t>(q)] = static_cast<int>(run.qubits.size());
    run.qubits.push_back(q);
  }
  for (const Gate& from : std::span(gates_).first(static_cast<std::size_t>(count_))) {
    TileGate g;
    g.kind = from.kind;
    g.m = from.m;
    if (from.target >= 0) g.bit = place[static_cast<std::size_t>(from.target)];
    g.outside_mask = from.mask & ~tile;
    for (std::uint64_t in = from.mask & tile; in; in &= in - 1)
      g.tile_mask |= 1u << place[static_cast<std::size_t>(std::countr_zero(in))];
    run.gates.push_back(g);
  }
  if (needs_extra_phase(always_)) {
    TileGate g;
    g.kind = TileGateKind::Phase;
    g.m[0] = always_;
    run.gates.push_back(g);
  } else if (always_ != 1.0) {
    for (cdouble& x : run.gates[static_cast<std::size_t>(absorber_)].m) x *= always_;
  }
  return run;
}

TileRun find_tile_run(std::span<const Op> ops, int num_qubits) {
  TileScan scan(num_qubits);
  std::size_t length = 0;
  while (length < std::min(ops.size(), kTileOps) && scan.add(brief_of(ops[length], num_qubits))) ++length;
  if (length == 0) return {};
  TileRun run = scan.finish(num_qubits);
  run.length = length;
  return run;
}

std::vector<Op> order_for_tiles(std::span<const Op> ops, int num_qubits) {
  constexpr std::size_t kLookAhead = 2048;
  const std::vector<Brief> briefs = briefs_of(ops, num_qubits);
  const std::uint64_t everything = bit_of(num_qubits) - 1;
  std::vector<bool> done(ops.size());
  std::vector<Op> out;
  out.reserve(ops.size());
  for (std::size_t first = 0; first < ops.size();) {
    TileScan scan(num_qubits);
    // Qubits that a gate left behind moves amplitudes along, and those whose bit it only looks at.
    std::uint64_t moved = 0, read = 0;
    std::size_t taken = 0;
    for (std::size_t i = first; i < ops.size() && i < first + kLookAhead && taken < kTileOps && moved != everything; ++i) {
      if (done[i]) continue;
      const Brief& b = briefs[i];
      std::uint64_t moves = b.targets(), reads = b.controls;
      if (b.kind == Brief::Kind::Other)
        for (int q : ops[i].targets) moves |= bit_of(q);
      if (b.kind == Brief::Kind::Diagonal) {
        reads |= moves;
        moves = 0;
      }
      const bool passes = !(moves & (moved | read)) && !(reads & moved);
      if (passes && (scan.add(b) || i == first)) {
        out.push_back(ops[i]);
        done[i] = true;
        ++taken;
        if (b.kind == Brief::Kind::Other) break;  // only at i == first: it goes alone
      } else {
        moved |= moves;
        read |= reads;
      }
    }
    while (first < ops.size() && done[first]) ++first;
  }
  return out;
}

}  // namespace qsim
