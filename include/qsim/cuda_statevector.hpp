#pragma once
// CUDA state-vector backend. Same interface and semantics as CpuStateVector, except the amplitudes
// live in GPU memory: read them with download(), set them with upload().
//
// M2 version: straightforward kernels, one launch per op, no fusion or shared-memory tricks yet.
// Kernels are queued asynchronously; anything that returns data (download, norm_squared, sample,
// measure, ...) waits for them. Time with synchronize().
//
// Plain C++ header (no CUDA types), so code that only uses the class compiles with any C++ compiler.

#include <complex>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "qsim/circuit.hpp"
#include "qsim/diagonal.hpp"
#include "qsim/fusion.hpp"
#include "qsim/pauli.hpp"
#include "qsim/tile.hpp"

namespace qsim {

// Which kernel runs ops with 2..5 targets (M3.3):
//   Direct:  one thread per group of 2^k amplitudes. At the memory floor unless a target is a low
//            qubit: then each group is contiguous, lanes sit 2^k amplitudes apart, and L1 thrashes.
//   Shuffle: one lane per amplitude; a group's members are adjacent lanes of one warp and exchange
//            values with warp shuffles, so loads are coalesced whatever the targets are.
//   Auto picks per op (rule in use_shuffle(), measured in BENCH.md, M3.3). It also runs phase gates and
//            swaps through kernels that touch only the amplitudes that change; the other choices always
//            use the matrix kernels.
//   DirectShared: Direct, but the matrix is read from shared memory for k = 2..4 too (k = 5 always is).
enum class MultiTargetKernel { Auto, Shuffle, Direct, DirectShared };

struct PhaseRun;  // phase_chain.hpp

template <class T>  // float or double
class CudaStateVector {
 public:
  using amp_t = std::complex<T>;

  explicit CudaStateVector(int num_qubits);  // 2^n amplitudes on the GPU, starts in |0...0>
  ~CudaStateVector();
  CudaStateVector(const CudaStateVector&) = delete;
  CudaStateVector& operator=(const CudaStateVector&) = delete;

  int num_qubits() const { return n_; }
  std::uint64_t size() const { return std::uint64_t{1} << n_; }

  void reset();                // back to |0...0>
  void run(const Circuit& c);  // queue every op in order, some runs of ops in one launch (see below)
  void apply(const Op& op);    // up to 6 targets, any controls
  void apply(const DiagonalRun& run);  // one launch, whatever it costs; run() decides where it pays
  void apply(const TileRun& run);      // the same
  void synchronize() const;    // wait for queued work
  void set_multi_target_kernel(MultiTargetKernel k) { mt_kernel_ = k; }
  // Whether run() applies a run of phase gates that share a qubit with one kernel (phase_chain.hpp). Needs
  // MultiTargetKernel::Auto. On by default; off is for comparisons.
  void set_phase_chains(bool on) { phase_chains_ = on; }
  // Whether run() applies swaps that together reverse all the qubits with one kernel (reversal.hpp). Needs
  // MultiTargetKernel::Auto. On by default; off is for comparisons.
  void set_reversal(bool on) { reversal_ = on; }
  // Whether run() applies a run of diagonal gates with one kernel (diagonal.hpp). Needs
  // MultiTargetKernel::Auto. On by default; off is for comparisons.
  void set_diagonal_runs(bool on) { diagonal_runs_ = on; }
  // Whether run() applies a run of 1-target gates tile by tile with one kernel (tile.hpp). Needs
  // MultiTargetKernel::Auto. On by default; off is for comparisons.
  void set_tiles(bool on) { tiles_ = on; }
  // The runs that run() uses as it is set now. It cuts the circuit with plan_runs (plan.hpp); give fuse_circuit
  // the same value to fuse around them.
  RunKernels run_kernels() const;
  static bool slow_doubles();  // for RunKernels: T is double, and this GPU is at least 16x slower in double
  // Caps the blocks per launch (0 = default): lets a small test make the grid-stride loops wrap; also for tuning.
  void set_max_blocks(unsigned blocks) { grid_cap_ = blocks ? blocks : default_cap_; }
  unsigned max_blocks() const { return grid_cap_; }  // the cap in force
  double touched_share(const Op& op) const;  // share of the amplitudes that apply(op) reads and writes
  double touched_share(const Circuit& c) const;      // the same for run(c), summed over its launches
  static std::string device_name();                  // the current GPU
  static bool is_hip();                              // built for AMD GPUs through HIP

  std::vector<amp_t> download() const;
  amp_t amplitude(std::uint64_t index) const;  // copies one amplitude, range-checked
  void upload(std::span<const amp_t> amps);

  double norm_squared() const;
  // Sums of |amp|^2 over 2^kSumQubits neighbours each: entry b covers indices b * 2^kSumQubits onwards. One
  // read-only pass. Needs at least kSumQubits qubits.
  static constexpr int kSumQubits = 12;
  std::vector<double> block_sums() const;
  // Whether sample() may find each shot's block with block_sums() and scan only the blocks that were hit. It
  // does so when there are no more shots than blocks: with more, one scan over the state is faster. The shots
  // are the same either way. On by default; off is for comparisons.
  void set_block_sums(bool on) { block_sums_ = on; }
  // Both work in chunks of 2^chunk_qubits amplitudes, to need at most 8 bytes x chunk of extra GPU memory.
  std::vector<double> probabilities(int chunk_qubits = 26) const;
  std::vector<std::uint64_t> sample(int shots, std::uint64_t seed, int chunk_qubits = 26) const;  // state unchanged
  int measure(int qubit, std::mt19937_64& rng);  // 0 or 1; collapses and renormalises

  // <psi|P|psi> for each string; the state isn't changed, or normalised first. Strings of only Z share a pass.
  std::vector<double> expectation(std::span<const PauliString> strings) const;

 private:
  bool use_shuffle(const Op& op) const;
  bool use_reduced(const Op& op) const;
  void apply_chain(const PhaseRun& run);
  void reverse_qubits();
  std::vector<std::uint64_t> sample_blocks(int shots, std::uint64_t seed, int chunk_qubits) const;

  int n_;
  MultiTargetKernel mt_kernel_ = MultiTargetKernel::Auto;
  bool phase_chains_ = true;
  bool reversal_ = true;
  bool diagonal_runs_ = true;
  bool tiles_ = true;
  bool block_sums_ = true;
  bool slow_doubles_ = false;  // slow_doubles(), asked once
  unsigned grid_cap_ = 0;   // max blocks per launch (grid-stride loops cover the rest)
  unsigned default_cap_ = 0;
  void* d_amps_ = nullptr;  // 2^n complex<T>
  void* d_op_ = nullptr;    // per-op scratch: matrix + member offsets for multi-target ops
};

extern template class CudaStateVector<float>;
extern template class CudaStateVector<double>;

}  // namespace qsim
