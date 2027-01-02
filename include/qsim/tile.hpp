#pragma once
// Tiles: a run of gates applied to small pieces of the state, one piece at a time, so the whole run reads and
// writes the GPU's memory once. A tile holds the 2^kTileQubits amplitudes whose indices differ only in the
// tile's qubits. A gate whose target is one of those qubits never leaves the tile. Its controls can be
// anywhere: a control outside the tile has the same value for the whole tile. Phase gates have no target that
// moves anything, so none of their qubits needs to be in the tile.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "qsim/circuit.hpp"

namespace qsim {

inline constexpr int kTileQubits = 10;  // 1024 amplitudes: 8 KB in f32, 16 KB in f64
inline constexpr int kTileLow = 4;      // every tile has qubits 0..3, so it moves whole 128-byte lines in f32
inline constexpr int kTileGates = 64;   // longest list of gates
inline constexpr std::size_t kTileOps = 256;  // most ops in one run, so that planning stays quick

enum class TileGateKind : int {
  Matrix,  // the 2x2 matrix m, row-major, on tile bit `bit`
  Flip,    // X on tile bit `bit`; m isn't used
  Phase    // multiply by m[0]; `bit` is -1
};

// A gate acts where all bits of both masks are 1. They hold its controls, and for a phase its target too.
struct TileGate {
  TileGateKind kind = TileGateKind::Matrix;
  int bit = -1;                    // 0 .. kTileQubits - 1
  std::uint32_t tile_mask = 0;     // over the index inside the tile
  std::uint64_t outside_mask = 0;  // over the index in the state; no tile qubit is in it
  std::array<cdouble, 4> m{};
};

struct TileRun {
  std::size_t length = 0;    // ops in the run; 0: none here, and nothing else is set
  std::vector<int> qubits;   // the tile's kTileQubits qubits, ascending; bit b inside a tile is qubits[b]
  std::vector<TileGate> gates;  // what the ops do together, in order
};

// The longest run that starts at ops[0], worth it or not (plan.hpp decides that). It holds 1-target gates and
// swaps with any controls, and ends at the first op that needs one qubit too many, or a gate too many. Gates
// that follow each other on the same qubit alone become one. A gate diag(a, b) becomes a phase b/a and a
// factor a for the whole tile, and a swap three flips. Throws like validate_op on a bad op.
TileRun find_tile_run(std::span<const Op> ops, int num_qubits);

}  // namespace qsim
