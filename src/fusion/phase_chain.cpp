#include "qsim/phase_chain.hpp"

#include <bit>

#include "qsim/fusion.hpp"  // pass_cost

namespace qsim {
namespace {

// Phase gates are symmetric: cp a b and cp b a are the same gate, so target and control count alike.
bool joins(const Op& op, int shared) {
  if (!is_phase(op) || op.controls.size() > 1) return false;
  return op.targets[0] == shared || (!op.controls.empty() && op.controls[0] == shared);
}

std::size_t length_on(std::span<const Op> ops, int shared, int num_qubits) {
  std::size_t n = 0;
  for (; n < ops.size(); ++n) {
    validate_op(ops[n], num_qubits);  // is_phase needs a valid op
    if (!joins(ops[n], shared)) break;
  }
  return n;
}

}  // namespace

PhaseSpan find_phase_span(std::span<const Op> ops, int num_qubits) {
  if (ops.empty() || num_qubits > kChainBits * kChainTables) return {};
  const Op& first = ops.front();
  validate_op(first, num_qubits);
  if (!is_phase(first) || first.controls.size() > 1) return {};

  // Either qubit of the first gate can be the shared one. On a tie take the higher: see pass_cost.
  std::size_t length = length_on(ops, first.targets[0], num_qubits);
  int shared = first.targets[0];
  if (!first.controls.empty()) {
    const int q = first.controls[0];
    const std::size_t n = length_on(ops, q, num_qubits);
    if (n > length || (n == length && q > shared)) length = n, shared = q;
  }

  // The run costs what one phase gate on the shared qubit costs. A tie stays as separate gates: they need no
  // table lookups.
  double apart = 0;
  for (const Op& op : ops.first(length)) apart += pass_cost(op);
  Op one;
  one.targets = {shared};
  one.matrix = {1, 0, 0, 1};
  const double cost = pass_cost(one);
  if (apart <= cost) return {};
  return {length, shared, cost};
}

PhaseRun find_phase_run(std::span<const Op> ops, int num_qubits) {
  PhaseRun run;
  const PhaseSpan span = find_phase_span(ops, num_qubits);
  if (span.length == 0) return run;
  const int shared = run.shared = span.shared;
  run.length = span.length;
  for (auto& t : run.table) t.fill(1.0);
  cdouble always = 1.0;  // phase gates on the shared qubit alone
  for (const Op& op : ops.first(span.length)) {
    const cdouble phase = op.matrix[3];
    if (op.controls.empty()) {
      always *= phase;
      continue;
    }
    const int other = op.targets[0] == shared ? op.controls[0] : op.targets[0];
    const int chunk = other / kChainBits, bit = other % kChainBits;
    for (int v = 0; v < kChainEntries; ++v)
      if ((v >> bit) & 1) run.table[static_cast<std::size_t>(chunk)][static_cast<std::size_t>(v)] *= phase;
    run.active |= 1u << chunk;
  }
  // `always` goes into every entry of a table that is read anyway, so the kernel needs no extra factor.
  const int chunk = run.active ? std::bit_width(run.active) - 1 : kChainTables - 1;
  if (always != 1.0 || !run.active) {
    for (cdouble& x : run.table[static_cast<std::size_t>(chunk)]) x *= always;
    run.active |= 1u << chunk;
  }
  return run;
}

}  // namespace qsim
