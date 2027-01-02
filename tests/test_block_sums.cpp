// Block sums of |amp|^2 on the GPU, and sampling with them.

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#ifdef QSIM_HAS_CUDA
#include <algorithm>
#include <complex>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

#include "qsim/cpu_statevector.hpp"
#include "qsim/cuda_statevector.hpp"

namespace {

// Not normalised, and of very different sizes, so a sum in the wrong place shows.
template <class T>
std::vector<std::complex<T>> random_amps(int n, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<T> x(T(-1), T(1));
  std::vector<std::complex<T>> a(std::size_t{1} << n);
  for (std::size_t i = 0; i < a.size(); ++i) {
    const T scale = T(1 + i % 7) / T(1 + (i >> 12) % 5);
    a[i] = {scale * x(rng), scale * x(rng)};
  }
  return a;
}

}  // namespace

TEMPLATE_TEST_CASE("GPU block sums match sums on the host", "[cuda][blocksums]", float, double) {
  const double tol = std::is_same_v<TestType, float> ? 1e-6 : 1e-13;
  for (int n : {12, 13, 16, 20}) {
    const auto a = random_amps<TestType>(n, 7u + static_cast<unsigned>(n));
    qsim::CudaStateVector<TestType> gpu(n);
    gpu.upload(a);
    for (unsigned blocks : {0u, 1u, 3u}) {  // 0: the default; few blocks make each do many sums
      INFO("n " << n << ", max blocks " << blocks);
      gpu.set_max_blocks(blocks);
      const auto got = gpu.block_sums();
      REQUIRE(got.size() == a.size() / 4096);
      double worst = 0;
      for (std::size_t b = 0; b < got.size(); ++b) {
        double want = 0;
        for (std::size_t i = b * 4096; i < (b + 1) * 4096; ++i) {
          const std::complex<double> z(a[i]);
          want += std::norm(z);
        }
        worst = std::max(worst, std::abs(got[b] - want) / want);
      }
      CHECK(worst < tol);
    }
    CHECK(gpu.download() == a);  // read-only
  }
}

TEMPLATE_TEST_CASE("GPU block sums see every amplitude once", "[cuda][blocksums]", float, double) {
  // One amplitude at a time is not zero: a sum that skips or repeats an index can't be right.
  qsim::CudaStateVector<TestType> gpu(13);
  for (std::size_t i : {0u, 1u, 31u, 32u, 255u, 256u, 4095u, 4096u, 4097u, 5000u, 8191u}) {
    std::vector<std::complex<TestType>> a(8192);
    a[i] = {TestType(3), TestType(4)};
    gpu.upload(a);
    INFO("index " << i);
    CHECK(gpu.block_sums() == (i < 4096 ? std::vector<double>{25, 0} : std::vector<double>{0, 25}));
  }
}

TEMPLATE_TEST_CASE("GPU sampling with block sums matches the CPU", "[cuda][blocksums][measure]", float, double) {
  for (int n : {12, 15, 18}) {
    const auto a = random_amps<TestType>(n, 3u);
    qsim::CpuStateVector<TestType> cpu(n);
    std::copy(a.begin(), a.end(), cpu.amps().begin());
    qsim::CudaStateVector<TestType> gpu(n);
    gpu.upload(a);
    // With more shots than blocks, sample() scans the whole state instead. So: as many as there are blocks.
    const int blocks = 1 << (n - 12);
    for (std::uint64_t seed = 0; seed < 40; ++seed) {
      const auto want = cpu.sample(blocks, seed);
      for (int chunk : {26, 14, 3}) {
        INFO("n " << n << ", seed " << seed << ", chunk " << chunk);
        CHECK(gpu.sample(blocks, seed, chunk) == want);
      }
      CHECK(gpu.sample(blocks + 1, seed) == cpu.sample(blocks + 1, seed));
    }
  }
}

TEST_CASE("GPU sampling with block sums: sparse states and errors", "[cuda][blocksums][measure]") {
  qsim::CudaStateVector<double> gpu(16);
  std::vector<std::complex<double>> a(65536);
  a[4095] = 1;
  a[40000] = {0, 2};
  gpu.upload(a);
  std::ptrdiff_t low = 0, high = 0;
  for (std::uint64_t seed = 0; seed < 500; ++seed) {
    const auto s = gpu.sample(10, seed);
    low += std::count(s.begin(), s.end(), 4095u);
    high += std::count(s.begin(), s.end(), 40000u);
  }
  CHECK(low + high == 5000);  // never a zero amplitude
  CHECK(low > 850);           // 1/5 of them, give or take
  CHECK(low < 1150);

  gpu.upload(std::vector<std::complex<double>>(65536));
  CHECK_THROWS(gpu.sample(1, 1));  // zero norm
  CHECK_THROWS(qsim::CudaStateVector<double>(11).block_sums());
}
#endif  // QSIM_HAS_CUDA
