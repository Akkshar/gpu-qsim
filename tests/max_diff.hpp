#pragma once
// Largest |got[i] - want[i]| between two states of the same size. A non-finite difference counts as
// infinitely wrong: std::max drops NaN, so an all-NaN state would otherwise pass any tolerance.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>

template <class A, class B>
double max_diff(const A& got, const B& want) {
  double worst = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::abs(std::complex<double>(got[i]) - std::complex<double>(want[i]));
    if (!std::isfinite(d)) return std::numeric_limits<double>::infinity();
    worst = std::max(worst, d);
  }
  return worst;
}
