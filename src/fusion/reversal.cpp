#include "qsim/reversal.hpp"

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include "qsim/fusion.hpp"  // pass_cost

namespace qsim {
namespace {

bool is_plain_swap(const Op& op, int num_qubits) {
  validate_op(op, num_qubits);  // is_swap needs a valid op
  return is_swap(op) && op.controls.empty();
}

}  // namespace

std::size_t find_reversal(std::span<const Op> ops, int num_qubits) {
  if (ops.empty() || !is_plain_swap(ops.front(), num_qubits)) return 0;

  const auto n = static_cast<std::size_t>(num_qubits);
  std::vector<int> from(n);  // from[q]: the qubit whose bit has moved to position q
  std::iota(from.begin(), from.end(), 0);
  auto reversed = [&] {
    for (std::size_t q = 0; q < n; ++q)
      if (from[q] != static_cast<int>(n - 1 - q)) return false;
    return true;
  };

  double apart = 0;
  // No reordering of n qubits needs more than n - 1 swaps, so a longer run is not worth following.
  for (std::size_t i = 0; i < std::min(ops.size(), n); ++i) {
    const Op& op = ops[i];
    if (!is_plain_swap(op, num_qubits)) return 0;
    std::swap(from[static_cast<std::size_t>(op.targets[0])], from[static_cast<std::size_t>(op.targets[1])]);
    apart += pass_cost(op);
    if (reversed()) return apart > kReversalCost ? i + 1 : 0;
  }
  return 0;
}

}  // namespace qsim
