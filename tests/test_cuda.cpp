// GPU backend vs the CPU reference (itself checked against Qiskit). Needs an NVIDIA GPU, or for the HIP
// build an AMD GPU or AMD's emulator (docs/dev-notes/HIP.md).
//   Run: qsim_tests "[cuda]"        Skip on machines without a GPU: qsim_tests "~[cuda]"

#include <algorithm>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "max_diff.hpp"
#include "qsim/circuit.hpp"
#include "qsim/cpu_statevector.hpp"
#include "qsim/cuda_statevector.hpp"
#include "qsim/fusion.hpp"

using qsim::CpuStateVector;
using qsim::CudaStateVector;

namespace {

template <class T>
double tol() { return std::is_same_v<T, float> ? 2e-5 : 1e-12; }

std::string num(double x) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

// Unitary k-target matrix as `mat` text: a random permutation with random phases.
std::string random_mat(int k, const std::vector<int>& qubits, std::mt19937& rng) {
  const int dim = 1 << k;
  std::vector<int> perm(dim);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  std::uniform_real_distribution<double> ph(-3.14159, 3.14159);
  std::vector<std::complex<double>> m(static_cast<std::size_t>(dim * dim));
  for (int c = 0; c < dim; ++c) m[static_cast<std::size_t>(perm[c] * dim + c)] = std::polar(1.0, ph(rng));
  std::string s = "mat " + std::to_string(k);
  for (int j = 0; j < k; ++j) s += " " + std::to_string(qubits[static_cast<std::size_t>(j)]);
  for (const auto& z : m) s += " " + num(z.real()) + " " + num(z.imag());
  return s;
}

// Every op kind the parser knows, on random qubits.
std::string random_circuit(int n, int depth, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> ang(-6.3, 6.3);
  std::vector<int> qs(static_cast<std::size_t>(n));
  std::iota(qs.begin(), qs.end(), 0);
  const char* fixed1[] = {"h", "x", "y", "z", "s", "sdg", "t", "tdg"};
  const char* ctrl1[] = {"cx", "cy", "cz", "ch"};
  std::string text = "qubits " + std::to_string(n) + "\n";
  for (int d = 0; d < depth; ++d) {
    std::shuffle(qs.begin(), qs.end(), rng);
    const std::string a = std::to_string(qs[0]), b = std::to_string(qs[1]), c = std::to_string(qs[2]);
    switch (rng() % 10) {
      case 0: text += std::string(fixed1[rng() % 8]) + " " + a; break;
      case 1: text += "rx " + num(ang(rng)) + " " + a; break;
      case 2: text += "u3 " + num(ang(rng)) + " " + num(ang(rng)) + " " + num(ang(rng)) + " " + a; break;
      case 3: text += std::string(ctrl1[rng() % 4]) + " " + a + " " + b; break;
      case 4: text += "crz " + num(ang(rng)) + " " + a + " " + b; break;
      case 5: text += "swap " + a + " " + b; break;
      case 6: text += "ccx " + a + " " + b + " " + c; break;
      case 7: text += "cswap " + a + " " + b + " " + c; break;
      default: {
        const int k = 1 + static_cast<int>(rng() % static_cast<unsigned>(std::min(n, 4)));
        text += random_mat(k, qs, rng);
      }
    }
    text += "\n";
  }
  return text;
}

template <class T>
double max_diff_vs_cpu(const std::string& text, qsim::MultiTargetKernel mode = qsim::MultiTargetKernel::Auto) {
  const auto c = qsim::parse_circuit(text);
  CpuStateVector<double> ref(c.num_qubits);
  ref.run(c);
  CudaStateVector<T> gpu(c.num_qubits);
  gpu.set_multi_target_kernel(mode);
  gpu.run(c);
  const auto got = gpu.download();
  REQUIRE(got.size() == ref.size());
  return max_diff(got, ref.amps());
}

const std::string bell = "qubits 2\nh 0\ncx 0 1\n";

}  // namespace

TEMPLATE_TEST_CASE("GPU starts in |0>, round-trips upload/download", "[cuda]", float, double) {
  CudaStateVector<TestType> sv(5);
  auto a = sv.download();
  REQUIRE(a.size() == 32);
  CHECK(a[0] == std::complex<TestType>(1, 0));
  for (std::size_t i = 1; i < a.size(); ++i) CHECK(a[i] == std::complex<TestType>(0, 0));

  for (std::size_t i = 0; i < a.size(); ++i) a[i] = {TestType(i), TestType(-0.5 * double(i))};
  sv.upload(a);
  CHECK(sv.download() == a);
  sv.reset();
  CHECK(sv.download()[0] == std::complex<TestType>(1, 0));
  CHECK_THROWS(CudaStateVector<TestType>(0));
}

TEMPLATE_TEST_CASE("GPU matches CPU: a 1-qubit gate on every qubit position", "[cuda]", float, double) {
  for (int q = 0; q < 9; ++q) {
    std::string text = "qubits 9\n";
    for (int j = 0; j < 9; ++j) text += "ry " + num(0.3 + 0.1 * j) + " " + std::to_string(j) + "\n";
    text += "u3 1.1 -0.4 2.2 " + std::to_string(q) + "\n";
    INFO("target " << q);
    CHECK(max_diff_vs_cpu<TestType>(text) < tol<TestType>());
  }
}

TEMPLATE_TEST_CASE("GPU matches CPU: controls and multi-target ops", "[cuda]", float, double) {
  std::mt19937 rng(11);
  std::string text = "qubits 7\n";
  for (int j = 0; j < 7; ++j) text += "h " + std::to_string(j) + "\nt " + std::to_string(j) + "\n";
  text += "cx 0 6\ncx 6 0\ncy 3 5\nch 2 4\nccx 5 1 3\nccx 0 6 2\ncswap 2 6 0\ncrz 0.3 6 1\nswap 0 6\n";
  text += random_mat(2, {5, 1}, rng) + "\n";
  text += random_mat(3, {4, 0, 6}, rng) + "\n";
  text += random_mat(6, {6, 2, 0, 5, 3, 1}, rng) + "\n";  // largest op the parser allows
  CHECK(max_diff_vs_cpu<TestType>(text) < tol<TestType>());
}

TEMPLATE_TEST_CASE("GPU matches CPU: every matrix size, scattered and controlled", "[cuda]", float, double) {
  // One op of each target count 2..6 (each k has its own kernel), targets out of order and spread
  // over low and high qubits, plus controlled 2-target ops.
  std::mt19937 rng(23);
  std::string text = "qubits 10\n";
  for (int j = 0; j < 10; ++j) text += "ry " + num(0.2 + 0.15 * j) + " " + std::to_string(j) + "\n";
  text += random_mat(2, {9, 0}, rng) + "\n";
  text += random_mat(3, {1, 8, 4}, rng) + "\n";
  text += random_mat(4, {7, 0, 9, 3}, rng) + "\n";
  text += random_mat(5, {2, 9, 0, 6, 5}, rng) + "\n";
  text += random_mat(6, {8, 1, 3, 9, 0, 4}, rng) + "\n";
  text += random_mat(5, {0, 1, 2, 3, 4}, rng) + "\n";  // all low qubits
  text += random_mat(5, {9, 8, 7, 6, 5}, rng) + "\n";  // all high qubits, descending
  text += "cswap 0 9 5\ncswap 9 1 2\n";
  CHECK(max_diff_vs_cpu<TestType>(text) < tol<TestType>());
}

TEMPLATE_TEST_CASE("GPU shuffle and direct multi-target kernels both match CPU", "[cuda][shuffle]", float, double) {
  using K = qsim::MultiTargetKernel;
  const double t = std::is_same_v<TestType, float> ? 1e-4 : 1e-11;
  std::mt19937 rng(41);
  // From below the shuffle kernel's minimum (32 touched amplitudes; it then falls back to direct) up.
  // Targets: all low, low and high mixed in odd orders, all high. Plus controlled 2-target ops.
  for (int n : {4, 5, 6, 11, 12, 13, 15, 17}) {
    std::string text = "qubits " + std::to_string(n) + "\n";
    for (int j = 0; j < n; ++j) text += "u3 " + num(0.3 + 0.07 * j) + " 0.2 -0.4 " + std::to_string(j) + "\n";
    const int hi = n - 1, mid = n / 2;
    const std::vector<std::vector<int>> target_sets = {
        {0, 1}, {1, 0}, {0, hi}, {hi, 0}, {2, 0, 1}, {0, mid, hi}, {3, 1, 2, 0}, {hi, 0, mid, 1},
        {4, 3, 2, 1, 0}, {0, hi, 1, hi - 1, 2}, {hi, hi - 1}, {hi, hi - 1, hi - 2, hi - 3}};
    for (const auto& ts : target_sets) {
      std::vector<int> u(ts);
      std::sort(u.begin(), u.end());
      if (std::adjacent_find(u.begin(), u.end()) != u.end() || u.front() < 0 || u.back() >= n) continue;
      text += random_mat(static_cast<int>(ts.size()), ts, rng) + "\n";
    }
    if (n >= 6) text += "cswap 0 1 " + std::to_string(hi) + "\ncswap " + std::to_string(hi) + " 0 2\n";
    for (K m : {K::Shuffle, K::Direct, K::Auto}) {
      INFO(n << " qubits, mode " << static_cast<int>(m));
      CHECK(max_diff_vs_cpu<TestType>(text, m) < t);
    }
  }
  for (unsigned seed = 1; seed <= 4; ++seed) {
    INFO("random circuit seed " << seed);
    CHECK(max_diff_vs_cpu<TestType>(random_circuit(14, 120, seed), K::Shuffle) < t);
  }
}

// Auto sends these to the phase and swap kernels, Direct to the matrix kernels. Each op runs on its own, on
// a state whose amplitudes all differ, so a wrong index or a missed amplitude cannot cancel out.
TEMPLATE_TEST_CASE("GPU phase and swap kernels match CPU on every qubit", "[cuda][reduced]", float, double) {
  using K = qsim::MultiTargetKernel;
  const int n = 7;
  CpuStateVector<double> start(n);
  {
    std::string text = "qubits 7\n";
    for (int j = 0; j < n; ++j)
      text += "u3 " + num(0.5 + 0.13 * j) + " " + num(0.2 + 0.31 * j) + " -0.4 " + std::to_string(j) + "\n";
    start.run(qsim::parse_circuit(text + "cx 0 3\ncx 5 1\ncx 2 6\n"));
  }
  const std::vector<std::complex<double>> amps(start.amps().begin(), start.amps().end());
  const std::vector<std::complex<TestType>> amps_t(amps.begin(), amps.end());

  auto check = [&](const std::string& line, std::vector<int> more_controls, double share) {
    auto op = qsim::parse_circuit("qubits 7\n" + line).ops[0];
    op.controls.insert(op.controls.end(), more_controls.begin(), more_controls.end());
    CpuStateVector<double> ref = start;
    ref.apply(op);
    for (K m : {K::Auto, K::Direct}) {
      CudaStateVector<TestType> gpu(n);
      gpu.set_multi_target_kernel(m);
      gpu.upload(amps_t);
      gpu.apply(op);
      INFO(line << " + " << more_controls.size() << " controls, mode " << static_cast<int>(m));
      CHECK(max_diff(gpu.download(), ref.amps()) < tol<TestType>());
      const double controlled = 1.0 / double(1 << op.controls.size());
      CHECK(gpu.touched_share(op) == (m == K::Auto ? share : controlled));
    }
  };
  for (int q = 0; q < n; ++q) {
    const std::string t = std::to_string(q);
    for (const char* name : {"z ", "s ", "sdg ", "t ", "tdg ", "p 0.7 "}) check(name + t, {}, 0.5);
    check("rz 0.7 " + t, {}, 1.0);  // its first entry isn't 1, so every amplitude changes
    check("x " + t, {}, 1.0);
    for (int r = 0; r < n; ++r) {
      if (r == q) continue;
      const std::string two = std::to_string(r) + " " + t;
      check("cz " + two, {}, 0.25);
      check("cp 0.7 " + two, {}, 0.25);
      check("crz 0.7 " + two, {}, 0.5);
      check("swap " + two, {}, 0.5);
      const int c = (std::max(q, r) + 1) % n;
      if (c != q && c != r) {
        check("cp 0.7 " + two, {c}, 0.125);
        check("swap " + two, {c}, 0.25);
      }
    }
  }
}

TEMPLATE_TEST_CASE("GPU matches CPU: random circuits", "[cuda][random]", float, double) {
  const double t = std::is_same_v<TestType, float> ? 1e-4 : 1e-11;
  for (unsigned seed = 1; seed <= 12; ++seed) {
    const int n = 3 + static_cast<int>(seed);  // 4 .. 15 qubits
    INFO("seed " << seed << ", " << n << " qubits");
    CHECK(max_diff_vs_cpu<TestType>(random_circuit(n, 150, seed)) < t);
  }
}

TEMPLATE_TEST_CASE("GPU measurement matches CPU", "[cuda][measure]", float, double) {
  const auto c = qsim::parse_circuit(bell);
  CudaStateVector<TestType> gpu(2);
  gpu.run(c);
  CpuStateVector<TestType> cpu(2);
  cpu.run(c);

  CHECK(std::abs(gpu.norm_squared() - 1.0) < tol<TestType>());
  const auto p = gpu.probabilities();
  REQUIRE(p.size() == 4);
  CHECK(std::abs(p[0] - 0.5) < tol<TestType>());
  CHECK(std::abs(p[3] - 0.5) < tol<TestType>());

  // Same algorithm and the same uniform draws as the CPU, so the same seed gives the same samples.
  const auto s = gpu.sample(10000, 42);
  CHECK(s == cpu.sample(10000, 42));
  CHECK(gpu.sample(10000, 42) == s);

  for (std::uint64_t seed = 0; seed < 10; ++seed) {
    CudaStateVector<TestType> g(2);
    g.run(c);
    CpuStateVector<TestType> h(2);
    h.run(c);
    std::mt19937_64 rg(seed), rh(seed);
    const int r = g.measure(0, rg);
    INFO("seed " << seed);
    CHECK(r == h.measure(0, rh));
    const auto a = g.download();
    CHECK(std::abs(std::abs(std::complex<double>(a[r ? 3 : 0])) - 1.0) < tol<TestType>());
    CHECK(std::abs(g.norm_squared() - 1.0) < tol<TestType>());
  }
}

TEMPLATE_TEST_CASE("GPU sample on a larger random state matches CPU", "[cuda][measure]", float, double) {
  const auto c = qsim::parse_circuit(random_circuit(12, 120, 77));
  CudaStateVector<TestType> gpu(12);
  gpu.run(c);
  CpuStateVector<double> cpu(12);
  cpu.run(c);
  const auto gs = gpu.sample(4000, 5);
  const auto cs = cpu.sample(4000, 5);
  // The GPU's parallel scan rounds differently from the CPU's running sum, so a draw that lands
  // within rounding of a boundary can pick the neighbour. Expect (almost) all to agree.
  std::size_t same = 0;
  for (std::size_t i = 0; i < gs.size(); ++i) same += gs[i] == cs[i];
  CHECK(same >= gs.size() - (std::is_same_v<TestType, float> ? 40 : 2));
}

TEMPLATE_TEST_CASE("GPU grid-stride loops wrap correctly in every multi-target kernel", "[cuda][blocks]", float,
                   double) {
  using K = qsim::MultiTargetKernel;
  const double t = std::is_same_v<TestType, float> ? 1e-4 : 1e-11;
  const int n = 14;
  std::mt19937 rng(53);
  std::string text = "qubits 14\n";
  for (int j = 0; j < n; ++j) text += "u3 " + num(0.3 + 0.07 * j) + " 0.2 -0.4 " + std::to_string(j) + "\n";
  auto c = qsim::parse_circuit(text);
  // 1..6 targets, low, high and mixed; `mat` text has no controls, so add them to the parsed op.
  auto add = [&](const std::vector<int>& targets, const std::vector<int>& controls) {
    auto one = qsim::parse_circuit("qubits 14\n" + random_mat(static_cast<int>(targets.size()), targets, rng));
    one.ops[0].controls = controls;
    c.ops.push_back(one.ops[0]);
  };
  add({3}, {});
  add({13}, {0, 7});
  add({0, 1}, {});
  add({12, 2}, {5});
  add({2, 0, 1}, {});
  add({13, 6, 0}, {9, 4});
  add({0, 1, 2, 3}, {});
  add({11, 0, 7, 3}, {13});
  add({4, 3, 2, 1, 0}, {});
  add({13, 9, 0, 6, 5}, {1, 12});
  add({0, 1, 2, 3, 4, 5}, {});
  add({8, 1, 13, 9, 0, 4}, {2, 11});
  for (const char* line : {"t 0", "z 13", "cp 0.7 4 9", "swap 0 13", "swap 6 3", "cswap 2 1 10"})
    c.ops.push_back(qsim::parse_circuit("qubits 14\n" + std::string(line)).ops[0]);

  CpuStateVector<double> ref(n);
  ref.run(c);
  for (unsigned blocks : {1u, 3u}) {
    for (K m : {K::Auto, K::Direct, K::Shuffle, K::DirectShared}) {
      CudaStateVector<TestType> gpu(n);
      gpu.set_multi_target_kernel(m);
      gpu.set_max_blocks(blocks);
      CHECK(gpu.max_blocks() == blocks);
      gpu.run(c);
      INFO(blocks << " blocks, mode " << static_cast<int>(m));
      CHECK(max_diff(gpu.download(), ref.amps()) < t);
    }
  }
}

TEMPLATE_TEST_CASE("GPU chunked sample and probabilities match CPU", "[cuda][measure][chunks]", float, double) {
  const double t = std::is_same_v<TestType, float> ? 1e-5 : 1e-12;
  const auto c = qsim::parse_circuit(random_circuit(12, 120, 77));
  CudaStateVector<TestType> gpu(12);
  gpu.run(c);
  CpuStateVector<double> cpu(12);
  cpu.run(c);
  const auto want_p = cpu.probabilities();
  const auto want_s = cpu.sample(4000, 5);
  for (int chunk : {0, 3, 7, 11, 12, 26}) {
    INFO("chunk qubits " << chunk);
    const auto p = gpu.probabilities(chunk);
    REQUIRE(p.size() == want_p.size());
    double worst = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
      CHECK(std::isfinite(p[i]));
      worst = std::max(worst, std::abs(p[i] - want_p[i]));
    }
    CHECK(worst < t * 10);
    const auto s = gpu.sample(4000, 5, chunk);
    REQUIRE(s.size() == want_s.size());
    std::size_t same = 0;
    for (std::size_t i = 0; i < s.size(); ++i) same += s[i] == want_s[i];
    // As above: a draw within rounding of a boundary can pick the neighbour.
    CHECK(same >= s.size() - (std::is_same_v<TestType, float> ? 40 : 2));
  }

  // Mostly empty chunks: only the four outcomes with weight may come out.
  const auto sparse = qsim::parse_circuit("qubits 10\nh 2\nh 8\n");
  CudaStateVector<TestType> g(10);
  g.run(sparse);
  CpuStateVector<TestType> h(10);
  h.run(sparse);
  for (int chunk : {0, 4}) {
    INFO("chunk qubits " << chunk);
    const auto s = g.sample(2000, 9, chunk);
    CHECK(s == h.sample(2000, 9));
    for (const auto i : s) CHECK((i & ~std::uint64_t{0x104}) == 0);
  }
  CHECK_THROWS(g.sample(1, 1, -1));
  CHECK_THROWS(g.probabilities(-1));

  std::vector<std::complex<TestType>> zero(g.size());
  g.upload(zero);
  CHECK_THROWS(g.sample(1, 1, 4));
  zero[0] = std::numeric_limits<TestType>::infinity();
  g.upload(zero);
  CHECK_THROWS(g.sample(1, 1, 4));
}

TEST_CASE("GPU: a refused allocation does not fail the next state's first gate", "[cuda][errors]") {
  // 2^34 complex128 = 256 GiB: more than any current GPU has.
  CHECK_THROWS_AS(CudaStateVector<double>(34), std::runtime_error);
  CudaStateVector<double> sv(2);
  const auto c = qsim::parse_circuit("qubits 2\nx 0");
  REQUIRE_NOTHROW(sv.apply(c.ops[0]));
  CHECK(sv.amplitude(1) == std::complex<double>(1, 0));  // applied once
  CHECK(sv.amplitude(0) == std::complex<double>(0, 0));
}

TEMPLATE_TEST_CASE("GPU amplitude copies one value and checks the range", "[cuda]", float, double) {
  const auto c = qsim::parse_circuit(random_circuit(8, 60, 3));
  CudaStateVector<TestType> sv(8);
  sv.run(c);
  const auto all = sv.download();
  for (std::uint64_t i : {0u, 1u, 100u, 255u}) CHECK(sv.amplitude(i) == all[i]);
  CHECK_THROWS_AS(sv.amplitude(256), std::invalid_argument);
  CHECK_FALSE(CudaStateVector<TestType>::device_name().empty());
}

// --- Phase chains: runs of phase gates that share a qubit, applied by one kernel ---

namespace {

// Gates that leave every amplitude different from zero and from the others.
std::string spread(int n) {
  std::string text = "qubits " + std::to_string(n) + "\n";
  for (int q = 0; q < n; ++q)
    text += "u3 " + num(0.9 + 0.11 * q) + " " + num(0.2 + 0.31 * q) + " -0.4 " + std::to_string(q) + "\n";
  for (int q = 0; q + 1 < n; ++q) text += "cx " + std::to_string(q) + " " + std::to_string(q + 1) + "\n";
  return text;
}

// cp gates between `shared` and each of `others`, target and control swapped every other time.
std::string ladder(int shared, const std::vector<int>& others) {
  std::string text;
  for (std::size_t i = 0; i < others.size(); ++i) {
    const std::string a = std::to_string(shared), b = std::to_string(others[i]);
    text += "cp " + num(0.3 + 0.41 * double(i)) + " " + (i % 2 ? a + " " + b : b + " " + a) + "\n";
  }
  return text;
}

// Runs the gates on a spread-out state with chains on and compares with the CPU. They must form exactly
// one chain.
template <class T>
void check_chain(int n, const std::string& gates, unsigned max_blocks = 0) {
  const auto c = qsim::parse_circuit("qubits " + std::to_string(n) + "\n" + gates);
  CpuStateVector<double> ref(n);
  ref.run(qsim::parse_circuit(spread(n)));
  const std::vector<std::complex<T>> start(ref.amps().begin(), ref.amps().end());
  ref.run(c);
  CudaStateVector<T> gpu(n);
  gpu.set_phase_chains(true);
  gpu.set_diagonal_runs(false);
  gpu.set_tiles(false);
  gpu.set_max_blocks(max_blocks);
  REQUIRE(gpu.touched_share(c) == 0.5);
  gpu.upload(start);
  gpu.run(c);
  CHECK(max_diff(gpu.download(), ref.amps()) < tol<T>());
}

std::string qft(int n) {
  std::string text = "qubits " + std::to_string(n) + "\n";
  for (int q = n - 1; q >= 0; --q) {
    text += "h " + std::to_string(q) + "\n";
    for (int j = q - 1; j >= 0; --j)
      text += "cp " + num(3.14159265358979323846 / double(1 << (q - j))) + " " + std::to_string(j) + " " +
              std::to_string(q) + "\n";
  }
  for (int q = 0; q < n / 2; ++q) text += "swap " + std::to_string(q) + " " + std::to_string(n - 1 - q) + "\n";
  return text;
}

}  // namespace

TEMPLATE_TEST_CASE("GPU phase chain on every shared qubit", "[cuda][chain]", float, double) {
  constexpr int n = 15;  // qubit 14 is in the third table
  for (int shared = 0; shared < n; ++shared) {
    INFO("shared qubit " << shared);
    std::vector<int> others;
    for (int q = 0; q < n; ++q)
      if (q != shared) others.push_back(q);
    check_chain<TestType>(n, ladder(shared, others));
  }
}

TEMPLATE_TEST_CASE("GPU phase chain with some tables unused", "[cuda][chain]", float, double) {
  check_chain<TestType>(16, ladder(9, {0, 3, 5}));        // table 0 only
  check_chain<TestType>(16, ladder(2, {7, 10, 13}));      // table 1 only
  check_chain<TestType>(16, ladder(4, {14, 15, 14}));     // table 2 only, one pair twice
  check_chain<TestType>(16, ladder(8, {1, 6, 15}));       // tables 0 and 2
  check_chain<TestType>(16, ladder(5, {7, 8, 14}) + "p 0.7 5\nz 5\n");
  check_chain<TestType>(16, "p 0.7 11\ns 11\n");          // no second qubit at all
  check_chain<TestType>(2, "p 0.7 1\ncp 0.4 0 1\n");      // fewer amplitudes than threads in a block
}

TEMPLATE_TEST_CASE("GPU phase chain with fewer blocks than it needs", "[cuda][chain]", float, double) {
  for (unsigned blocks : {1u, 3u}) check_chain<TestType>(14, ladder(6, {0, 1, 5, 7, 12, 13}), blocks);
}

TEMPLATE_TEST_CASE("GPU phase chains inside whole circuits", "[cuda][chain]", float, double) {
  const auto c = qsim::parse_circuit(spread(13) + qft(13).substr(std::string("qubits 13\n").size()));
  CpuStateVector<double> ref(13);
  ref.run(c);
  for (int k : {0, 2, 3, 5})
    for (bool planned : {false, true}) {  // fusion that plans around chains, or that breaks them up
      const auto run = k ? qsim::fuse_circuit(c, k, qsim::FusionStrategy::Best, {.chains = planned}) : c;
      CudaStateVector<TestType> gpu(13);
      gpu.set_phase_chains(true);
      gpu.run(run);
      INFO("fusion " << k << ", planned " << planned);
      CHECK(max_diff(gpu.download(), ref.amps()) < tol<TestType>());
    }
}

TEST_CASE("GPU phase chains are on by default and can be turned off", "[cuda][chain]") {
  const auto c = qsim::parse_circuit(qft(10));
  CudaStateVector<float> gpu(10);
  gpu.set_reversal(false);
  gpu.set_diagonal_runs(false);
  gpu.set_tiles(false);
  // 10 h, 5 swaps, a chain for each of qubits 9..2, and the one cp gate left on qubit 1.
  CHECK(gpu.touched_share(c) == 10 + 5 * 0.5 + 8 * 0.5 + 0.25);
  gpu.set_phase_chains(false);
  double apart = 0;
  for (const auto& op : c.ops) apart += gpu.touched_share(op);
  CHECK(gpu.touched_share(c) == apart);
  gpu.set_phase_chains(true);
  gpu.set_multi_target_kernel(qsim::MultiTargetKernel::Direct);  // matrix kernels for everything
  CHECK(gpu.touched_share(c) == 10 + 5 + 45 * 0.5);
}

// --- Qubit reversal: the swaps that close a QFT, applied by one kernel ---

namespace {

std::string reversal_swaps(int n) {
  std::string text;
  for (int q = 0; q < n / 2; ++q) text += "swap " + std::to_string(q) + " " + std::to_string(n - 1 - q) + "\n";
  return text;
}

std::uint64_t reverse_bits(std::uint64_t i, int n) {
  std::uint64_t r = 0;
  for (int b = 0; b < n; ++b) r |= ((i >> b) & 1) << (n - 1 - b);
  return r;
}

// Every amplitude starts as its own index, so a wrong one says where it came from. Moving amplitudes does no
// arithmetic: the comparison is exact.
template <class T>
void check_reversal(int n, unsigned max_blocks = 0) {
  const auto c = qsim::parse_circuit("qubits " + std::to_string(n) + "\n" + reversal_swaps(n));
  const std::uint64_t size = std::uint64_t{1} << n;
  std::vector<std::complex<T>> start(size);
  for (std::uint64_t i = 0; i < size; ++i) start[i] = {T(i), -T(i) - T(0.5)};
  CudaStateVector<T> gpu(n);
  gpu.set_reversal(true);
  gpu.set_max_blocks(max_blocks);
  REQUIRE(gpu.touched_share(c) < 1);  // one launch: the swaps alone add up to a whole pass or more
  gpu.upload(start);
  gpu.run(c);
  const auto got = gpu.download();
  std::uint64_t wrong = 0, first = 0;
  for (std::uint64_t i = size; i-- > 0;)
    if (got[i] != start[reverse_bits(i, n)]) ++wrong, first = i;
  INFO(n << " qubits, " << wrong << " of " << size << " amplitudes wrong. The first is at index " << first
         << ": expected the one from " << reverse_bits(first, n) << ", found the one from " << got[first].real());
  CHECK(wrong == 0);
}

}  // namespace

TEMPLATE_TEST_CASE("GPU qubit reversal moves every amplitude to its reversed index", "[cuda][reversal]", float,
                   double) {
  for (int n : {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21}) check_reversal<TestType>(n);
}

TEMPLATE_TEST_CASE("GPU qubit reversal with fewer blocks than it needs", "[cuda][reversal]", float, double) {
  for (unsigned blocks : {1u, 3u})
    for (int n : {14, 15}) check_reversal<TestType>(n, blocks);
}

TEMPLATE_TEST_CASE("GPU qubit reversal inside whole circuits", "[cuda][reversal]", float, double) {
  // Gates before and after it, and a second reversal at the end.
  const std::string head = "qubits 13\n";
  const auto c = qsim::parse_circuit(spread(13) + qft(13).substr(head.size()) + "h 3\ncx 3 9\nt 12\n" +
                                     reversal_swaps(13));
  CpuStateVector<double> ref(13);
  ref.run(c);
  for (int k : {0, 2, 3, 5}) {
    CudaStateVector<TestType> gpu(13);
    gpu.set_reversal(true);
    gpu.run(k ? qsim::fuse_circuit(c, k, qsim::FusionStrategy::Best, {.chains = true, .reversal = true}) : c);
    INFO("fusion " << k);
    CHECK(max_diff(gpu.download(), ref.amps()) < tol<TestType>());
  }
}

TEST_CASE("GPU qubit reversal is on by default and can be turned off", "[cuda][reversal]") {
  const auto c = qsim::parse_circuit("qubits 10\n" + reversal_swaps(10));
  CudaStateVector<float> gpu(10);
  CHECK(gpu.touched_share(c) == 1.0 - 32.0 / 1024.0);  // 32 indices read the same both ways
  gpu.set_reversal(false);
  gpu.set_tiles(false);  // a swap is three flips to a tile
  CHECK(gpu.touched_share(c) == 5 * 0.5);
  gpu.set_reversal(true);
  gpu.set_multi_target_kernel(qsim::MultiTargetKernel::Direct);  // matrix kernels for everything
  CHECK(gpu.touched_share(c) == 5);
}
