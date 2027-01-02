#include "qsim/diagonal.hpp"

#include <algorithm>

#include "scan.hpp"

namespace qsim {
namespace {

int table_of(int q) { return q / kDiagStep; }
bool in_one_table(int low, int high) { return high < table_of(low) * kDiagStep + kDiagBits; }

}  // namespace

// False if the pair needs a place in the list and there is none left. Changes nothing then.
bool DiagonalScan::add_pair(int q, int r, cdouble w) {
  if (q > r) std::swap(q, r);
  if (in_one_table(q, r)) {
    near_[static_cast<std::size_t>(q)][static_cast<std::size_t>(r - q)] *= w;
    tables_ |= 1u << table_of(q);
    return true;
  }
  const std::uint64_t mask = (std::uint64_t{1} << q) | (std::uint64_t{1} << r);
  const auto end = far_.begin() + listed_;
  const auto it = std::find_if(far_.begin(), end, [mask](const DiagonalPair& p) { return p.mask == mask; });
  if (it == end) {
    if (listed_ == kDiagPairs) return false;
    ++listed_;
    *it = {mask, 1.0};
  }
  it->phase *= w;
  return true;
}

void DiagonalScan::add_single(int q, cdouble u) {
  if (u == 1.0) return;
  single_[static_cast<std::size_t>(q)] *= u;
  tables_ |= 1u << table_of(q);
}

std::size_t DiagonalScan::add(std::span<const Brief> ops) {
  const Brief& b = ops[0];
  if (!open_ || std::popcount(b.controls) > 1) return 0;
  const int c = b.controls ? std::countr_zero(b.controls) : -1, t = b.target;
  if (b.kind == Brief::Kind::Diagonal) {
    const cdouble first = b.m[0], ratio = b.m[3] / first;  // first * ratio^b_t
    if (c < 0) {
      always_ *= first;
      add_single(t, ratio);
      return 1;
    }
    if (!add_pair(c, t, ratio)) return 0;
    add_single(c, first);
    return 1;
  }
  if (b.kind != Brief::Kind::Flip || c < 0 || ops.size() < 3) return 0;
  const Brief &mid = ops[1], &last = ops[2];
  if (last.kind != Brief::Kind::Flip || last.target != t || last.controls != b.controls) return 0;
  if (mid.kind != Brief::Kind::Diagonal || mid.controls || mid.target != t || mid.m[3] == 0.0) return 0;
  // first * ratio^(b_c xor b_t), and b_c xor b_t = b_c + b_t - 2 b_c b_t.
  const cdouble first = mid.m[0], ratio = mid.m[3] / first;
  if (!add_pair(c, t, 1.0 / (ratio * ratio))) return 0;
  always_ *= first;
  add_single(c, ratio);
  add_single(t, ratio);
  return 3;
}

// Measured at 25 qubits on an RTX 3070 Ti Laptop (BENCH.md). Each table and each pair costs a complex product.
// In f32 the kernel waits for memory until there are about nine of them. With slow doubles each takes a good
// part of a pass.
double DiagonalScan::cost(bool slow_doubles) const {
  const int tables = std::popcount(tables_);
  return std::max(1.0, slow_doubles ? 0.3 + 0.42 * tables + 0.35 * listed_ : 0.66 + 0.04 * (tables + listed_));
}

DiagonalRun DiagonalScan::finish() const {
  DiagonalRun run;
  for (auto& t : run.table) t.fill(1.0);
  auto fill = [&run](int c, std::uint32_t bits, cdouble x) {  // x where all of `bits` are set in the entry
    if (x == 1.0) return;
    run.active |= 1u << c;
    for (std::uint32_t v = 0; v < kDiagEntries; ++v)
      if ((v & bits) == bits) run.table[static_cast<std::size_t>(c)][v] *= x;
  };
  for (int q = 0; q < kQubits; ++q) {
    const int c = table_of(q), low = q % kDiagStep;
    fill(c, 1u << low, single_[static_cast<std::size_t>(q)]);
    for (int d = 1; low + d < kDiagBits; ++d)
      fill(c, (1u << low) | (1u << (low + d)), near_[static_cast<std::size_t>(q)][static_cast<std::size_t>(d)]);
  }
  run.pairs.assign(far_.begin(), far_.begin() + listed_);
  // `always` goes into a table that is read anyway, so the kernel needs no extra factor.
  int c = 0;
  while (run.active && !(run.active >> c & 1)) ++c;
  fill(c, 0, always_);
  return run;
}

DiagonalRun find_diagonal_run(std::span<const Op> ops, int num_qubits) {
  const std::vector<Brief> briefs = briefs_of(ops.first(std::min(ops.size(), kDiagOps)), num_qubits);
  DiagonalScan scan(num_qubits);
  std::size_t length = 0;
  while (length < briefs.size()) {
    const std::size_t taken = scan.add(std::span(briefs).subspan(length));
    if (taken == 0) break;
    length += taken;
  }
  if (length == 0) return {};
  DiagonalRun run = scan.finish();
  run.length = length;
  return run;
}

}  // namespace qsim
