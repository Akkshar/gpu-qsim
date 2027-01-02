// Pauli strings: parsing, the CPU reference, and the GPU kernels.

#include <algorithm>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstdint>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "qsim/circuit.hpp"
#include "qsim/cpu_statevector.hpp"
#include "qsim/pauli.hpp"
#ifdef QSIM_HAS_CUDA
#include "qsim/cuda_statevector.hpp"
#endif

using qsim::parse_pauli;
using qsim::PauliString;

namespace {

double on_cpu(const std::string& circuit, const std::string& pauli) {
  const auto c = qsim::parse_circuit(circuit);
  qsim::CpuStateVector<double> sv(c.num_qubits);
  sv.run(c);
  return sv.expectation(parse_pauli(pauli, c.num_qubits));
}

}  // namespace

TEST_CASE("Pauli strings parse into two masks", "[pauli]") {
  auto masks = [](const char* text, int n = 6) {
    const PauliString p = parse_pauli(text, n);
    return std::pair{p.x_mask, p.z_mask};
  };
  using M = std::pair<std::uint64_t, std::uint64_t>;
  CHECK(masks("Z0 Z1") == M{0, 3});
  CHECK(masks("X0 Y2 Z5") == M{0b000101, 0b100100});
  CHECK(masks("z5y2x0") == M{0b000101, 0b100100});
  CHECK(masks(" X33 ", 34) == M{std::uint64_t{1} << 33, 0});
  CHECK(masks("") == M{0, 0});
  CHECK(masks("I") == M{0, 0});
  for (const char* bad : {"Z", "Z6", "Z-1", "Q0", "0", "Z0 Z0", "X1 Z1", "Z0,Z1", "I Z0", "Z0 I", "I0", "Z99999999999"}) {
    INFO(bad);
    CHECK_THROWS_AS(parse_pauli(bad, 6), std::invalid_argument);
  }
}

TEST_CASE("CPU expectation values of known states", "[pauli]") {
  auto near = [](double x, double want) { return std::abs(x - want) < 1e-12; };
  CHECK(near(on_cpu("qubits 2\n", "Z0"), 1));
  CHECK(near(on_cpu("qubits 2\nx 0\n", "Z0"), -1));
  CHECK(near(on_cpu("qubits 2\nh 1\n", "X1"), 1));
  CHECK(near(on_cpu("qubits 2\nh 1\ns 1\n", "Y1"), 1));      // (|0> + i|1>) / sqrt 2
  CHECK(near(on_cpu("qubits 2\nh 1\nsdg 1\n", "Y1"), -1));
  const std::string bell = "qubits 2\nh 0\ncx 0 1\n";
  CHECK(near(on_cpu(bell, "Z0 Z1"), 1));
  CHECK(near(on_cpu(bell, "X0 X1"), 1));
  CHECK(near(on_cpu(bell, "Y0 Y1"), -1));
  CHECK(near(on_cpu(bell, "X0 Y1"), 0));
  CHECK(near(on_cpu(bell, "Z0"), 0));
  CHECK(near(on_cpu("qubits 1\nrx 0.7 0\n", "Y0"), -std::sin(0.7)));
  CHECK(near(on_cpu("qubits 3\nh 0\nry 0.4 2\n", ""), 1));
  CHECK_THROWS(qsim::CpuStateVector<double>(2).expectation({4, 0}));
}

#ifdef QSIM_HAS_CUDA
namespace {

template <class T>
void check_strings(int n, const std::vector<PauliString>& strings, unsigned max_blocks) {
  std::mt19937 rng(11u + static_cast<unsigned>(n));
  std::normal_distribution<double> x;
  qsim::CpuStateVector<T> cpu(n);
  for (auto& z : cpu.amps()) z = {static_cast<T>(x(rng)), static_cast<T>(x(rng))};
  qsim::CudaStateVector<T> gpu(n);
  gpu.upload(cpu.amps());
  gpu.set_max_blocks(max_blocks);
  const auto got = gpu.expectation(strings);
  REQUIRE(got.size() == strings.size());
  const double norm = cpu.norm_squared(), tol = std::is_same_v<T, float> ? 1e-6 : 1e-12;
  for (std::size_t s = 0; s < strings.size(); ++s) {
    INFO("n " << n << ", x mask " << strings[s].x_mask << ", z mask " << strings[s].z_mask << ", max blocks "
              << max_blocks);
    CHECK(std::abs(got[s] - cpu.expectation(strings[s])) < tol * norm);
  }
}

}  // namespace

TEMPLATE_TEST_CASE("GPU expectation of strings with X or Y matches the CPU", "[cuda][pauli][pauli-xy]", float, double) {
  for (int n : {1, 2, 5, 9, 14, 17}) {
    const std::uint64_t all = (std::uint64_t{1} << n) - 1, top = std::uint64_t{1} << (n - 1);
    std::vector<PauliString> strings{{1, 0}, {1, 1}, {top, 0}, {top, top}, {all, 0}, {all, all}, {1, all}, {top, all}};
    std::mt19937_64 rng(n);
    while (strings.size() < 16) strings.push_back({1 + rng() % all, rng() & all});
    for (unsigned blocks : {0u, 1u, 3u}) check_strings<TestType>(n, strings, blocks);
  }
}

TEMPLATE_TEST_CASE("GPU expectation of strings of Z matches the CPU", "[cuda][pauli][pauli-z]", float, double) {
  for (int n : {1, 2, 5, 9, 14, 17}) {
    const std::uint64_t all = (std::uint64_t{1} << n) - 1;
    std::vector<PauliString> strings{{0, 0}, {0, 1}, {0, all}};
    for (int q = 0; q < n; ++q) strings.push_back({0, (std::uint64_t{1} << q) | (std::uint64_t{1} << ((q + 1) % n))});
    std::mt19937_64 rng(n);
    while (strings.size() < 19) strings.push_back({0, rng() & all});  // not a multiple of the strings per pass
    for (unsigned blocks : {0u, 1u, 3u}) check_strings<TestType>(n, strings, blocks);
  }
}

TEST_CASE("GPU expectation: mixed strings keep their order, and errors", "[cuda][pauli][pauli-xy][pauli-z]") {
  check_strings<double>(10, {{0, 3}, {1, 0}, {0, 512}, {3, 1}, {0, 0}}, 0);
  qsim::CudaStateVector<double> gpu(4);
  CHECK(gpu.expectation({}).empty());
  const std::vector<PauliString> outside{{0, 16}};
  CHECK_THROWS(gpu.expectation(outside));
}
#endif  // QSIM_HAS_CUDA
