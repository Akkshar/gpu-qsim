#pragma once
// Internal to the fusion code: growing a tile or a diagonal run op by op. The planner (plan.cpp) uses these to
// learn what each length would cost, and find_tile_run and find_diagonal_run to build the one that runs.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "qsim/circuit.hpp"
#include "qsim/diagonal.hpp"
#include "qsim/tile.hpp"

namespace qsim {

// What the scans need to know about an op.
struct Brief {
  enum class Kind {
    Diagonal,  // one target, diag(m[0], m[3]) with m[0] not 0
    Flip,      // X
    Matrix,    // any other 1-target gate
    Swap,
    Other
  };
  Kind kind = Kind::Other;
  int target = -1, second = -1;  // second: of a swap
  std::uint64_t controls = 0;    // as a mask
  std::array<cdouble, 4> m{};    // 1-target gates

  std::uint64_t targets() const {
    return (std::uint64_t{1} << target) | (second < 0 ? 0 : std::uint64_t{1} << second);
  }
};

Brief brief_of(const Op& op, int num_qubits);  // throws like validate_op
std::vector<Brief> briefs_of(std::span<const Op> ops, int num_qubits);

// The gates of a tile so far, over the qubits of the state.
class TileScan {
 public:
  explicit TileScan(int num_qubits) : open_(num_qubits >= kTileQubits) {
    joins_.fill(-1);
    joins_phase_.fill(-1);
  }

  bool add(const Brief& b);  // false if b doesn't fit. Changes nothing then
  double cost(bool slow_doubles) const;
  TileRun finish(int num_qubits) const;  // all but its length

 private:
  struct Gate {
    TileGateKind kind;
    int target;          // -1 for a phase
    std::uint64_t mask;  // the qubits that have to be 1
    std::array<cdouble, 4> m;
  };

  bool needs_extra_phase(cdouble always) const { return always != 1.0 && absorber_ < 0; }
  bool has_room(int more, cdouble always = 1.0) const {
    return count_ + more + needs_extra_phase(always_ * always) <= kTileGates;
  }
  bool fits(std::uint64_t targets) const { return std::popcount(tile_ | targets) <= kTileQubits; }
  void push(TileGateKind kind, int target, std::uint64_t mask, const std::array<cdouble, 4>& m);
  void merge(int gate, const Brief& b);
  void touch(std::uint64_t qubits, bool moves);

  bool open_;
  std::uint64_t tile_ = (std::uint64_t{1} << kTileLow) - 1;  // the tile's qubits so far
  int count_ = 0, matrices_ = 0, flips_ = 0;
  std::array<Gate, kTileGates> gates_;
  cdouble always_ = 1.0;  // a factor for every amplitude
  int absorber_ = -1;     // a matrix without controls, which can take that factor in
  // For each qubit: the gate that a later gate on this qubit alone can be multiplied into, or -1. The second
  // list is for later diagonal gates: those commute with controls and phases in between.
  std::array<std::int8_t, 64> joins_, joins_phase_;
};

// The factors of a diagonal run so far.
class DiagonalScan {
 public:
  explicit DiagonalScan(int num_qubits) : open_(num_qubits <= kQubits) {
    single_.fill(1.0);
    for (auto& row : near_) row.fill(1.0);
  }

  std::size_t add(std::span<const Brief> ops);  // takes what starts at ops[0]: 1 or 3 ops, or 0 if the run ends
  double cost(bool slow_doubles) const;
  DiagonalRun finish() const;  // all but its length

 private:
  static constexpr int kQubits = (kDiagTables - 1) * kDiagStep + kDiagBits;

  bool add_pair(int q, int r, cdouble w);
  void add_single(int q, cdouble u);

  bool open_;
  cdouble always_ = 1.0;
  std::array<cdouble, kQubits> single_;                     // for index bit q
  std::array<std::array<cdouble, kDiagBits>, kQubits> near_;  // [q][d]: for bits q and q + d, which share a table
  std::array<DiagonalPair, kDiagPairs> far_;                // the others
  int listed_ = 0;
  std::uint32_t tables_ = 0;  // bit c: table c has a factor
};

// The same ops in an order with longer tile runs: a gate moves into the tile before it when it commutes with
// every gate it passes.
std::vector<Op> order_for_tiles(std::span<const Op> ops, int num_qubits);

// Without slow doubles, dense ops of up to this many targets cost one pass.
inline constexpr int kOnePassTargets = 5;

// What a dense op costs with this many targets and no controls, in passes.
double dense_cost(std::size_t targets, bool slow_doubles);

}  // namespace qsim
