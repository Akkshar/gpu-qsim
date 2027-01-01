// CUDA backend, M2: one kernel launch per op, indexing identical to the CPU reference.
//
// Every op touches groups of 2^k amplitudes (k = number of targets). A group's base index has all
// control bits = 1 and all target bits = 0; thread g builds it from its group number by inserting a
// 0 at each target/control position (ascending) and OR-ing in the control mask. No thread ever
// skips work, and consecutive threads touch consecutive indices wherever the low bits allow.
// Phase gates and swaps leave part of each group unchanged, and have kernels that skip that part.

#include <thrust/binary_search.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qsim/bits.hpp"
#include "qsim/cuda_statevector.hpp"
#include "qsim/gpu_runtime.hpp"  // CUDA, or HIP under the same names; after Thrust
#include "qsim/phase_chain.hpp"
#include "qsim/random.hpp"
#include "qsim/reversal.hpp"

namespace qsim {
namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}
#define QSIM_CUDA(call) check((call), #call)

constexpr int kBlock = 256;
constexpr int kMaxTargets = 6;    // same limit as the parser's `mat`
constexpr int kMaxFixed = 40;     // targets + controls; states are at most 34 qubits
constexpr std::size_t kOpScratch = (std::size_t{1} << (2 * kMaxTargets)) * 16 + 64 * 8;  // matrix + offsets

// Same memory layout as std::complex<T> (two T's, real first), so buffers convert by memcpy.
template <class T>
struct alignas(2 * sizeof(T)) cplx {
  T re, im;
};

template <class T>
__host__ __device__ inline cplx<T> cmul(cplx<T> a, cplx<T> b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
// s + m * x in 4 fused operations. Written as cadd(s, cmul(m, x)) it takes 6: the brackets around the
// product keep the compiler from fusing the last addition. Explicit fma, so no compiler flag changes it.
template <class T>
__device__ __forceinline__ cplx<T> cfma(cplx<T> m, cplx<T> x, cplx<T> s) {
  return {fma(-m.im, x.im, fma(m.re, x.re, s.re)),
          fma(m.im, x.re, fma(m.re, x.im, s.im))};
}

// Positions where a 0 gets inserted (targets and controls, ascending) plus the control mask.
// Passed by value as a kernel argument.
struct FixedBits {
  int count;
  int pos[kMaxFixed];
  std::uint64_t ctrl_mask;
};

__device__ inline std::uint64_t group_base(std::uint64_t g, const FixedBits& f) {
  for (int i = 0; i < f.count; ++i) g = insert_zero_bit(g, f.pos[i]);
  return g | f.ctrl_mask;
}

#define GRID_STRIDE(i, n)                                                         \
  for (std::uint64_t i = blockIdx.x * std::uint64_t(blockDim.x) + threadIdx.x; i < (n); \
       i += std::uint64_t(gridDim.x) * blockDim.x)

// One target: each thread owns one amplitude pair; the 2x2 matrix arrives in registers.
template <class T>
__global__ void apply_1t(cplx<T>* __restrict__ a, std::uint64_t groups, FixedBits f, std::uint64_t bit,
                         cplx<T> m00, cplx<T> m01, cplx<T> m10, cplx<T> m11) {
  GRID_STRIDE(g, groups) {
    const std::uint64_t i0 = group_base(g, f), i1 = i0 | bit;
    const cplx<T> a0 = a[i0], a1 = a[i1];
    a[i0] = cfma(m01, a1, cmul(m00, a0));
    a[i1] = cfma(m11, a1, cmul(m10, a0));
  }
}

// diag(1, phase) on one target (z, s, t, p, and with controls cz, cp, ...): only amplitudes whose target
// bit is 1 change. The caller puts that bit in f.ctrl_mask as if the target were one more control, so
// group_base returns exactly the index to multiply.
template <class T>
__global__ void apply_phase(cplx<T>* __restrict__ a, std::uint64_t groups, FixedBits f, cplx<T> phase) {
  GRID_STRIDE(g, groups) {
    const std::uint64_t i = group_base(g, f);
    a[i] = cmul(phase, a[i]);
  }
}

// A whole run of phase gates that share one qubit (see phase_chain.hpp), in one pass over half the state.
// f holds only the shared qubit, in ctrl_mask too, so group_base returns the index to multiply, as in
// apply_phase. Its factor is the product, over the active tables c, of table[c][bits 7c..7c+6 of the index].
template <class T>
struct PhaseChain {
  cplx<T> table[kChainTables][kChainEntries];  // 10 KB in double
  std::uint32_t active;                        // bit c set: table c is needed
};

template <class T>
__global__ void apply_phase_chain(cplx<T>* __restrict__ a, std::uint64_t groups, FixedBits f,
                                  const __grid_constant__ PhaseChain<T> chain) {
  GRID_STRIDE(g, groups) {
    const std::uint64_t i = group_base(g, f);
    cplx<T> factor{T(1), T(0)};
#pragma unroll
    for (int c = 0; c < kChainTables; ++c) {
      if (chain.active & (1u << c)) {
        const auto entry = (i >> (c * kChainBits)) & (kChainEntries - 1);
        factor = cmul(factor, chain.table[c][entry]);
      }
    }
    a[i] = cmul(factor, a[i]);
  }
}

// swap / cswap: members 01 and 10 of each group trade places; 00 and 11 are never loaded.
template <class T>
__global__ void apply_swap(cplx<T>* __restrict__ a, std::uint64_t groups, FixedBits f, std::uint64_t bit0,
                           std::uint64_t bit1) {
  GRID_STRIDE(g, groups) {
    const std::uint64_t base = group_base(g, f), i0 = base | bit0, i1 = base | bit1;
    const cplx<T> a0 = a[i0], a1 = a[i1];
    a[i0] = a1;
    a[i1] = a0;
  }
}

// All the swaps of a qubit reversal at once (see reversal.hpp): the amplitudes at i and at the index with the
// same n bits in reverse order trade places. size is 2^n. An index is [4 high bits | mid | 4 low bits], and
// one block holds the 16x16 tile of one mid, plus the tile of the reversed mid, where its amplitudes go. So
// every load and store covers whole rows of 16 neighbours.
template <class T>
__global__ void apply_reversal(cplx<T>* __restrict__ a, std::uint64_t size, int n) {
  if (n < 8) {
    GRID_STRIDE(i, size) {
      const std::uint64_t j = __brevll(static_cast<unsigned long long>(i)) >> (64 - n);
      if (i < j) {
        const cplx<T> tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
      }
    }
    return;
  }

  // Pad to 17 columns so transposed column reads avoid 16-way shared-memory bank conflicts.
  __shared__ cplx<T> sA[16][17];
  __shared__ cplx<T> sB[16][17];

  const int r = static_cast<int>(threadIdx.x >> 4);
  const int c = static_cast<int>(threadIdx.x & 15);
  const int rr = static_cast<int>(__brev(static_cast<unsigned>(r)) >> 28);
  const int rc = static_cast<int>(__brev(static_cast<unsigned>(c)) >> 28);

  const int m = n - 8;
  const int hi_shift = n - 4;
  const std::uint64_t num_tiles = size >> 8;

  for (std::uint64_t mid = blockIdx.x; mid < num_tiles; mid += gridDim.x) {
    const std::uint64_t mid_rev =
        (m > 0) ? (__brevll(static_cast<unsigned long long>(mid)) >> (64 - m)) : 0;
    if (mid > mid_rev) continue;

    const std::uint64_t idxA = (static_cast<std::uint64_t>(r) << hi_shift) | (mid << 4) | c;
    if (mid == mid_rev) {
      // Self-partner tile: reverse within the same tile.
      sA[r][c] = a[idxA];
      __syncthreads();
      a[idxA] = sA[rc][rr];
      __syncthreads();
    } else {
      const std::uint64_t idxB = (static_cast<std::uint64_t>(r) << hi_shift) | (mid_rev << 4) | c;
      sA[r][c] = a[idxA];
      sB[r][c] = a[idxB];
      __syncthreads();
      a[idxA] = sB[rc][rr];
      a[idxB] = sA[rc][rr];
      __syncthreads();
    }
  }
}

// k = 2..5 targets, k known at compile time (M3). Loops fully unroll, so in[] lives in registers
// instead of a local-memory stack array, and every matrix index is a constant: the matrix and member
// offsets travel in the kernel's argument block (constant bank), read by all threads of a warp at
// once as a broadcast. __grid_constant__ stops the compiler copying the big argument to local memory.
// Argument size: k=5 in double is 32*32*16 + 32*8 = 16.6 KB, inside the 32 KB limit (CUDA 12.1+, sm_70+).
template <class T, int K>
struct DenseOp {
  cplx<T> m[(1 << K) * (1 << K)];  // row-major, already converted to T
  std::uint64_t offs[1 << K];      // member r of a group sits at base | offs[r]
};

template <class T, int K>
__global__ void apply_kt_fixed(cplx<T>* __restrict__ a, std::uint64_t groups, FixedBits f,
                               const __grid_constant__ DenseOp<T, K> op) {
  constexpr int D = 1 << K;
  GRID_STRIDE(g, groups) {
    const std::uint64_t base = group_base(g, f);
    cplx<T> in[D];
#pragma unroll
    for (int r = 0; r < D; ++r) in[r] = a[base | op.offs[r]];
#pragma unroll
    for (int r = 0; r < D; ++r) {
      cplx<T> s{T(0), T(0)};
#pragma unroll
      for (int c = 0; c < D; ++c) s = cfma(op.m[r * D + c], in[c], s);
      a[base | op.offs[r]] = s;
    }
  }
}

// Same as apply_kt_fixed, but each block first copies the matrix into shared memory. For k = 5 the
// matrix (8 KB in f32, 16 KB in f64) is larger than the per-SM constant cache, so constant-bank
// reads keep missing; a shared-memory read where all lanes use the same address is a broadcast.
template <class T, int K>
__global__ void apply_kt_smem(cplx<T>* __restrict__ a, std::uint64_t groups, FixedBits f,
                              const __grid_constant__ DenseOp<T, K> op) {
  constexpr int D = 1 << K;
  __shared__ cplx<T> m[D * D];
  for (int i = threadIdx.x; i < D * D; i += blockDim.x) m[i] = op.m[i];
  __syncthreads();
  GRID_STRIDE(g, groups) {
    const std::uint64_t base = group_base(g, f);
    cplx<T> in[D];
#pragma unroll
    for (int r = 0; r < D; ++r) in[r] = a[base | op.offs[r]];
    // Only the inner loop unrolls (in[c] needs constant indices to stay in registers). Unrolling
    // the row loop too makes the compiler hoist all D*D shared loads and spill ~8-16 KB per thread.
#pragma unroll 1
    for (int r = 0; r < D; ++r) {
      cplx<T> s{T(0), T(0)};
#pragma unroll
      for (int c = 0; c < D; ++c) s = cfma(m[r * D + c], in[c], s);
      a[base | op.offs[r]] = s;
    }
  }
}

// ---- One lane per amplitude, warp shuffles (M3.3) ----
//
// The direct kernels give each thread a whole group of 2^k amplitudes. When the targets include low
// qubits, a group is a run of 2^k contiguous amplitudes, so the 32 lanes of a warp sit 2^k * 8 bytes
// apart and every load instruction pulls 32 different lines through L1 (which then thrashes).
//
// Here a group's 2^k members live in 2^k adjacent lanes instead (k <= 5, so a group fits in a warp).
// Lane r of a group loads member r (for low targets: consecutive lanes, consecutive addresses), gets
// the other members' values with __shfl_sync (registers only, no shared memory, no __syncthreads),
// and computes output r with its own matrix row, which it keeps in registers for the whole kernel:
// the grid-stride step is a multiple of 2^k, so a lane's member index never changes.
// Requires >= 32 amplitudes touched (n >= 5) so every warp is full when it shuffles.
template <class T, int K>
__global__ void apply_kt_shfl(cplx<T>* __restrict__ a, std::uint64_t total, FixedBits f,
                              const __grid_constant__ DenseOp<T, K> op) {
  constexpr int D = 1 << K;
  const int r = static_cast<int>(threadIdx.x) & (D - 1);
  cplx<T> row[D];
#pragma unroll
  for (int c = 0; c < D; ++c) row[c] = op.m[r * D + c];
  const std::uint64_t roff = op.offs[r];

  GRID_STRIDE(t, total) {  // total and the stride are multiples of 32: whole warps stay together
    const std::uint64_t idx = group_base(t >> K, f) | roff;
    const cplx<T> v = a[idx];
    cplx<T> s{T(0), T(0)};
#pragma unroll
    for (int c = 0; c < D; ++c) {
      const cplx<T> x{__shfl_sync(0xffffffffu, v.re, c, D), __shfl_sync(0xffffffffu, v.im, c, D)};
      s = cfma(row[c], x, s);
    }
    a[idx] = s;
  }
}

// Any k up to 6, k known only at run time (M2 version, now only used for k = 6). Matrix and member
// offsets come from global memory; in[] is a 64-entry local-memory array (see BENCH.md, M3).
template <class T>
__global__ void apply_kt(cplx<T>* __restrict__ a, std::uint64_t groups, FixedBits f, int dim,
                         const cplx<T>* __restrict__ m, const std::uint64_t* __restrict__ offsets) {
  GRID_STRIDE(g, groups) {
    const std::uint64_t base = group_base(g, f);
    cplx<T> in[1 << kMaxTargets];
    for (int r = 0; r < dim; ++r) in[r] = a[base | offsets[r]];
    for (int r = 0; r < dim; ++r) {
      cplx<T> s{T(0), T(0)};
      for (int c = 0; c < dim; ++c) s = cfma(m[r * dim + c], in[c], s);
      a[base | offsets[r]] = s;
    }
  }
}

// Keep the half where (i & bit) == keep, scaled; zero the other half.
template <class T>
__global__ void collapse(cplx<T>* __restrict__ a, std::uint64_t n, std::uint64_t bit, std::uint64_t keep, T scale) {
  GRID_STRIDE(i, n) {
    if ((i & bit) == keep) {
      a[i].re *= scale;
      a[i].im *= scale;
    } else {
      a[i] = cplx<T>{T(0), T(0)};
    }
  }
}

template <class T>
struct NormSq {
  __host__ __device__ double operator()(const cplx<T>& z) const {
    return double(z.re) * double(z.re) + double(z.im) * double(z.im);
  }
};

template <class T>
struct NormSqIfBit {
  const cplx<T>* a;
  std::uint64_t bit;
  __host__ __device__ double operator()(std::uint64_t i) const {
    return (i & bit) ? NormSq<T>{}(a[i]) : 0.0;
  }
};

unsigned grid_for(std::uint64_t work, unsigned cap) {
  const std::uint64_t blocks = (work + kBlock - 1) / kBlock;
  return static_cast<unsigned>(std::max<std::uint64_t>(1, std::min<std::uint64_t>(blocks, cap)));
}

// offs[r] = the target bits set in member r of a group. targets[j] maps to bit j of r (matrix order).
void member_offsets(const Op& op, std::uint64_t* offs) {
  const int k = op.arity();
  for (int r = 0; r < (1 << k); ++r) {
    std::uint64_t off = 0;
    for (int j = 0; j < k; ++j)
      if ((r >> j) & 1) off |= std::uint64_t{1} << op.targets[static_cast<std::size_t>(j)];
    offs[r] = off;
  }
}

template <class T, int K>
void launch_dense(cplx<T>* amps, std::uint64_t groups, const FixedBits& f, const Op& op, unsigned grid,
                  [[maybe_unused]] bool shared) {
  constexpr int D = 1 << K;
  DenseOp<T, K> d{};
  for (int i = 0; i < D * D; ++i) d.m[i] = {T(op.matrix[i].real()), T(op.matrix[i].imag())};
  member_offsets(op, d.offs);
  if constexpr (K >= 5) {
    apply_kt_smem<T, K><<<grid, kBlock>>>(amps, groups, f, d);  // matrix too big for the constant cache
  } else if (shared) {
    apply_kt_smem<T, K><<<grid, kBlock>>>(amps, groups, f, d);
  } else {
    apply_kt_fixed<T, K><<<grid, kBlock>>>(amps, groups, f, d);
  }
}

template <class T, int K>
void launch_shfl(cplx<T>* amps, std::uint64_t groups, const FixedBits& f, const Op& op, unsigned cap) {
  constexpr int D = 1 << K;
  DenseOp<T, K> d{};
  for (int i = 0; i < D * D; ++i) d.m[i] = {T(op.matrix[i].real()), T(op.matrix[i].imag())};
  member_offsets(op, d.offs);
  const std::uint64_t total = groups << K;  // one thread per touched amplitude
  apply_kt_shfl<T, K><<<grid_for(total, cap), kBlock>>>(amps, total, f, d);
}

}  // namespace

template <class T>
CudaStateVector<T>::CudaStateVector(int num_qubits) : n_(num_qubits) {
  if (num_qubits < 1 || num_qubits > 34)
    throw std::invalid_argument("CudaStateVector: num_qubits must be 1..34, got " + std::to_string(num_qubits));
  int dev = 0, sms = 0;
  QSIM_CUDA(cudaGetDevice(&dev));
  QSIM_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  default_cap_ = static_cast<unsigned>(sms) * 32;  // enough blocks to fill every SM (see tools/bwprobe.cu)
  grid_cap_ = default_cap_;

  const std::size_t bytes = size() * sizeof(cplx<T>);
  cudaError_t e = cudaMalloc(&d_amps_, bytes);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();  // reported here; left set, it would fail the next state's first launch
    throw std::runtime_error("CudaStateVector: cannot allocate " + std::to_string(bytes >> 20) + " MiB for " +
                             std::to_string(n_) + " qubits: " + cudaGetErrorString(e));
  }
  e = cudaMalloc(&d_op_, kOpScratch);
  if (e != cudaSuccess) {
    (void)cudaFree(d_amps_);
    (void)cudaGetLastError();
    check(e, "cudaMalloc(op scratch)");
  }
  try {
    reset();
  } catch (...) {  // the destructor won't run
    (void)cudaFree(d_op_);
    (void)cudaFree(d_amps_);
    (void)cudaGetLastError();
    throw;
  }
}

template <class T>
CudaStateVector<T>::~CudaStateVector() {
  (void)cudaFree(d_op_);
  (void)cudaFree(d_amps_);
}

template <class T>
void CudaStateVector<T>::reset() {
  QSIM_CUDA(cudaMemset(d_amps_, 0, size() * sizeof(cplx<T>)));
  const cplx<T> one{T(1), T(0)};
  QSIM_CUDA(cudaMemcpy(d_amps_, &one, sizeof one, cudaMemcpyHostToDevice));
}

template <class T>
void CudaStateVector<T>::run(const Circuit& c) {
  if (c.num_qubits != n_)
    throw std::invalid_argument("circuit has " + std::to_string(c.num_qubits) + " qubits, state has " +
                                std::to_string(n_));
  for (std::size_t i = 0; i < c.ops.size();) {
    if (const std::size_t swaps = next_reversal(c, i); swaps > 0) {
      reverse_qubits();
      i += swaps;
      continue;
    }
    const PhaseRun chain = next_chain(c, i);
    if (chain.length > 0) {
      apply_chain(chain);
      i += chain.length;
    } else {
      apply(c.ops[i++]);
    }
  }
}

template <class T>
PhaseRun CudaStateVector<T>::next_chain(const Circuit& c, std::size_t i) const {
  if (!phase_chains_ || mt_kernel_ != MultiTargetKernel::Auto) return {};
  return find_phase_run(std::span<const Op>(c.ops).subspan(i), n_);
}

template <class T>
void CudaStateVector<T>::apply_chain(const PhaseRun& run) {
  FixedBits f{};
  f.count = 1;
  f.pos[0] = run.shared;
  f.ctrl_mask = std::uint64_t{1} << run.shared;

  PhaseChain<T> chain{};
  for (int c = 0; c < kChainTables; ++c)
    for (int v = 0; v < kChainEntries; ++v) {
      const cdouble x = run.table[static_cast<std::size_t>(c)][static_cast<std::size_t>(v)];
      chain.table[c][v] = {T(x.real()), T(x.imag())};
    }
  chain.active = run.active;

  const std::uint64_t groups = size() / 2;
  (void)cudaGetLastError();  // as in apply()
  apply_phase_chain<T><<<grid_for(groups, grid_cap_), kBlock>>>(static_cast<cplx<T>*>(d_amps_), groups, f, chain);
  QSIM_CUDA(cudaGetLastError());
}

template <class T>
std::size_t CudaStateVector<T>::next_reversal(const Circuit& c, std::size_t i) const {
  if (!reversal_ || mt_kernel_ != MultiTargetKernel::Auto) return 0;
  return find_reversal(std::span<const Op>(c.ops).subspan(i), n_);
}

template <class T>
void CudaStateVector<T>::reverse_qubits() {
  (void)cudaGetLastError();  // as in apply()
  apply_reversal<T><<<grid_for(size(), grid_cap_), kBlock>>>(static_cast<cplx<T>*>(d_amps_), size(), n_);
  QSIM_CUDA(cudaGetLastError());
}

template <class T>
void CudaStateVector<T>::synchronize() const {
  QSIM_CUDA(cudaDeviceSynchronize());
}

// Auto rule for 2..5-target ops, from the 28-qubit f32 sweeps in BENCH.md (M3.3): the shuffle kernel
// wins when the targets are packed into the lowest bits (a group is then a short contiguous run, which
// is the direct kernel's worst case and the shuffle kernel's best: {0,1,2,3} 56% -> 97%). As soon as
// targets spread upwards, a group's members are far apart, the shuffle kernel's loads scatter, and
// the direct kernel (~100% there) wins. k = 5 only gains on exactly {0..4} (64 shuffles/amplitude).
// In-circuit profiling (--profile-ops, layered circuit) moved the cut-off down from "top <= k + 1":
// fused {2,3,4,5} ran 14.2 ms direct vs 18.4 ms shuffle, while {0,1,2,3} went 23.7 -> 14.8 ms.
template <class T>
bool CudaStateVector<T>::use_shuffle(const Op& op) const {
  if (n_ - static_cast<int>(op.controls.size()) < 5) return false;  // needs >= 32 touched amplitudes
  if (mt_kernel_ == MultiTargetKernel::Direct || mt_kernel_ == MultiTargetKernel::DirectShared) return false;
  if (mt_kernel_ == MultiTargetKernel::Shuffle) return true;
  const int k = op.arity();
  const int top = *std::max_element(op.targets.begin(), op.targets.end());
  return top <= (k == 5 ? k - 1 : k);
}

template <class T>
bool CudaStateVector<T>::use_reduced(const Op& op) const {
  return mt_kernel_ == MultiTargetKernel::Auto && (is_phase(op) || is_swap(op));
}

template <class T>
double CudaStateVector<T>::touched_share(const Op& op) const {
  validate_op(op, n_);
  const double controlled = 1.0 / double(std::uint64_t{1} << op.controls.size());
  return use_reduced(op) ? controlled / 2 : controlled;
}

template <class T>
double CudaStateVector<T>::touched_share(const Circuit& c) const {
  double share = 0;
  for (std::size_t i = 0; i < c.ops.size();) {
    if (const std::size_t swaps = next_reversal(c, i); swaps > 0) {
      // An index whose bits read the same both ways stays put. Half the bits, rounded up, decide it.
      share += 1.0 - double(std::uint64_t{1} << ((n_ + 1) / 2)) / double(size());
      i += swaps;
      continue;
    }
    const PhaseRun chain = next_chain(c, i);
    share += chain.length > 0 ? 0.5 : touched_share(c.ops[i]);
    i += std::max<std::size_t>(chain.length, 1);
  }
  return share;
}

template <class T>
void CudaStateVector<T>::apply(const Op& op) {
  const int k = op.arity();
  if (k <= 0) return;
  validate_op(op, n_);

  FixedBits f{};
  std::vector<int> fixed(op.targets);
  fixed.insert(fixed.end(), op.controls.begin(), op.controls.end());
  std::sort(fixed.begin(), fixed.end());
  f.count = static_cast<int>(fixed.size());
  std::copy(fixed.begin(), fixed.end(), f.pos);
  for (int c : op.controls) f.ctrl_mask |= std::uint64_t{1} << c;

  const std::uint64_t groups = std::uint64_t{1} << (n_ - f.count);
  auto* amps = static_cast<cplx<T>*>(d_amps_);
  auto conv = [&](std::size_t i) { return cplx<T>{T(op.matrix[i].real()), T(op.matrix[i].imag())}; };

  const unsigned grid = grid_for(groups, grid_cap_);
  const bool shared = mt_kernel_ == MultiTargetKernel::DirectShared;
  (void)cudaGetLastError();  // a failed allocation (ours or Thrust's) stays set; don't blame this launch for it
  if (use_reduced(op)) {
    const std::uint64_t bit0 = std::uint64_t{1} << op.targets[0];
    if (k == 1) {
      f.ctrl_mask |= bit0;
      apply_phase<T><<<grid, kBlock>>>(amps, groups, f, conv(3));
    } else {
      apply_swap<T><<<grid, kBlock>>>(amps, groups, f, bit0, std::uint64_t{1} << op.targets[1]);
    }
  } else if (k == 1) {
    apply_1t<T><<<grid, kBlock>>>(amps, groups, f, std::uint64_t{1} << op.targets[0], conv(0), conv(1),
                                  conv(2), conv(3));
  } else if (k <= 5 && use_shuffle(op)) {
    switch (k) {
      case 2: launch_shfl<T, 2>(amps, groups, f, op, grid_cap_); break;
      case 3: launch_shfl<T, 3>(amps, groups, f, op, grid_cap_); break;
      case 4: launch_shfl<T, 4>(amps, groups, f, op, grid_cap_); break;
      default: launch_shfl<T, 5>(amps, groups, f, op, grid_cap_); break;
    }
  } else if (k <= 5) {
    switch (k) {
      case 2: launch_dense<T, 2>(amps, groups, f, op, grid, shared); break;
      case 3: launch_dense<T, 3>(amps, groups, f, op, grid, shared); break;
      case 4: launch_dense<T, 4>(amps, groups, f, op, grid, shared); break;
      default: launch_dense<T, 5>(amps, groups, f, op, grid, shared); break;
    }
  } else {
    const int dim = 1 << k;
    // Matrix (converted to T) followed by the member offsets, in one async copy.
    std::vector<unsigned char> staging(sizeof(cplx<T>) * dim * dim + sizeof(std::uint64_t) * dim);
    auto* m = reinterpret_cast<cplx<T>*>(staging.data());
    auto* offs = reinterpret_cast<std::uint64_t*>(staging.data() + sizeof(cplx<T>) * dim * dim);
    for (int i = 0; i < dim * dim; ++i) m[i] = conv(static_cast<std::size_t>(i));
    member_offsets(op, offs);
    // Pageable host memory: the copy is staged before this call returns, so `staging` may die, and
    // stream order guarantees the previous op's kernel is done with d_op_ before it's overwritten.
    QSIM_CUDA(cudaMemcpyAsync(d_op_, staging.data(), staging.size(), cudaMemcpyHostToDevice));
    auto* dm = static_cast<const cplx<T>*>(d_op_);
    auto* doffs = reinterpret_cast<const std::uint64_t*>(static_cast<unsigned char*>(d_op_) +
                                                         sizeof(cplx<T>) * dim * dim);
    apply_kt<T><<<grid_for(groups, grid_cap_), kBlock>>>(amps, groups, f, dim, dm, doffs);
  }
  QSIM_CUDA(cudaGetLastError());
}

template <class T>
std::vector<typename CudaStateVector<T>::amp_t> CudaStateVector<T>::download() const {
  std::vector<amp_t> out(size());
  QSIM_CUDA(cudaMemcpy(out.data(), d_amps_, size() * sizeof(amp_t), cudaMemcpyDeviceToHost));
  return out;
}

template <class T>
void CudaStateVector<T>::upload(std::span<const amp_t> amps) {
  if (amps.size() != size()) throw std::invalid_argument("CudaStateVector::upload: wrong number of amplitudes");
  QSIM_CUDA(cudaMemcpy(d_amps_, amps.data(), size() * sizeof(amp_t), cudaMemcpyHostToDevice));
}

template <class T>
typename CudaStateVector<T>::amp_t CudaStateVector<T>::amplitude(std::uint64_t index) const {
  if (index >= size()) throw std::invalid_argument("CudaStateVector::amplitude: index out of range");
  amp_t out;
  const auto* a = static_cast<const cplx<T>*>(d_amps_);
  QSIM_CUDA(cudaMemcpy(&out, a + index, sizeof out, cudaMemcpyDeviceToHost));
  return out;
}

template <class T>
std::string CudaStateVector<T>::device_name() {
  int dev = 0;
  QSIM_CUDA(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  QSIM_CUDA(cudaGetDeviceProperties(&prop, dev));
  return prop.name;
}

template <class T>
bool CudaStateVector<T>::is_hip() {
#ifdef QSIM_GPU_HIP
  return true;
#else
  return false;
#endif
}

template <class T>
double CudaStateVector<T>::norm_squared() const {
  const auto* a = static_cast<const cplx<T>*>(d_amps_);
  return thrust::transform_reduce(thrust::device, a, a + size(), NormSq<T>{}, 0.0, gpu::plus<double>{});
}

template <class T>
std::vector<double> CudaStateVector<T>::probabilities(int chunk_qubits) const {
  if (chunk_qubits < 0) throw std::invalid_argument("CudaStateVector::probabilities: chunk_qubits must be >= 0");
  const auto* a = static_cast<const cplx<T>*>(d_amps_);
  const std::uint64_t chunk = std::uint64_t{1} << std::min(chunk_qubits, n_);
  thrust::device_vector<double> p(chunk);
  std::vector<double> out(size());
  for (std::uint64_t base = 0; base < size(); base += chunk) {
    thrust::transform(thrust::device, a + base, a + base + chunk, p.begin(), NormSq<T>{});
    thrust::copy(p.begin(), p.end(), out.begin() + static_cast<std::ptrdiff_t>(base));
  }
  return out;
}

// Same algorithm and the same uniform draws as the CPU: cumulative distribution (a parallel scan
// here), then one binary search per shot. A state bigger than one chunk does it in two levels: a
// cumulative sum over chunks on the host picks each shot's chunk, then the scan and search run inside
// each chunk that got shots, so the scan needs 8 bytes of GPU memory per amplitude of a chunk only.
template <class T>
std::vector<std::uint64_t> CudaStateVector<T>::sample(int shots, std::uint64_t seed, int chunk_qubits) const {
  if (shots < 0) throw std::invalid_argument("CudaStateVector::sample: shots must be >= 0");
  if (chunk_qubits < 0) throw std::invalid_argument("CudaStateVector::sample: chunk_qubits must be >= 0");
  if (shots == 0) return {};

  const auto* a = static_cast<const cplx<T>*>(d_amps_);
  auto check_total = [](double total) {
    if (!std::isfinite(total)) throw std::runtime_error("CudaStateVector::sample: state norm is not finite");
    if (!(total > 0.0)) throw std::runtime_error("CudaStateVector::sample: state has zero norm");
  };
  std::mt19937_64 rng(seed);
  std::vector<double> u(static_cast<std::size_t>(shots));
  std::vector<std::uint64_t> out(static_cast<std::size_t>(shots));

  if (chunk_qubits >= n_) {
    thrust::device_vector<double> cdf(size());
    thrust::transform_inclusive_scan(thrust::device, a, a + size(), cdf.begin(), NormSq<T>{},
                                     gpu::plus<double>{});
    const double total = cdf.back();
    check_total(total);

    for (auto& x : u) x = uniform01(rng) * total;
    thrust::device_vector<double> du(u.begin(), u.end());
    thrust::device_vector<std::uint64_t> idx(static_cast<std::size_t>(shots));
    thrust::upper_bound(thrust::device, cdf.begin(), cdf.end(), du.begin(), du.end(), idx.begin());

    thrust::copy(idx.begin(), idx.end(), out.begin());
    for (auto& i : out) i = std::min(i, size() - 1);  // u can round up to total
    return out;
  }

  const std::uint64_t chunk = std::uint64_t{1} << chunk_qubits;
  std::vector<double> cum(static_cast<std::size_t>(size() >> chunk_qubits));
  double total = 0.0;
  for (std::size_t c = 0; c < cum.size(); ++c) {
    const auto* first = a + c * chunk;
    total += thrust::transform_reduce(thrust::device, first, first + chunk, NormSq<T>{}, 0.0, gpu::plus<double>{});
    cum[c] = total;
  }
  check_total(total);

  // (chunk, shot) pairs, sorted so each chunk is scanned once.
  std::vector<std::pair<std::size_t, std::size_t>> order(u.size());
  for (std::size_t s = 0; s < u.size(); ++s) {
    u[s] = uniform01(rng) * total;
    auto it = std::upper_bound(cum.begin(), cum.end(), u[s]);
    // u can round up to total: take the last chunk that added weight, not a trailing empty one.
    if (it == cum.end()) it = std::lower_bound(cum.begin(), cum.end(), total);
    order[s] = {static_cast<std::size_t>(it - cum.begin()), s};
  }
  std::sort(order.begin(), order.end());

  thrust::device_vector<double> cdf(chunk);
  for (std::size_t lo = 0, hi = 0; lo < order.size(); lo = hi) {
    const std::size_t c = order[lo].first;
    while (hi < order.size() && order[hi].first == c) ++hi;
    const auto* first = a + c * chunk;
    thrust::transform_inclusive_scan(thrust::device, first, first + chunk, cdf.begin(), NormSq<T>{},
                                     gpu::plus<double>{});
    // The scan can total slightly less than the sum above. Staying just below its last value picks the
    // last amplitude that added weight, never a zero one after it.
    const double below_end = std::nextafter(static_cast<double>(cdf.back()), 0.0);
    const double start = c ? cum[c - 1] : 0.0;
    std::vector<double> local(hi - lo);
    for (std::size_t i = lo; i < hi; ++i) local[i - lo] = std::min(u[order[i].second] - start, below_end);
    thrust::device_vector<double> du(local.begin(), local.end());
    thrust::device_vector<std::uint64_t> idx(local.size());
    thrust::upper_bound(thrust::device, cdf.begin(), cdf.end(), du.begin(), du.end(), idx.begin());
    std::vector<std::uint64_t> found(local.size());
    thrust::copy(idx.begin(), idx.end(), found.begin());
    for (std::size_t i = lo; i < hi; ++i) out[order[i].second] = c * chunk + std::min(found[i - lo], chunk - 1);
  }
  return out;
}

template <class T>
int CudaStateVector<T>::measure(int qubit, std::mt19937_64& rng) {
  if (qubit < 0 || qubit >= n_) throw std::invalid_argument("CudaStateVector::measure: qubit out of range");
  const std::uint64_t bit = std::uint64_t{1} << qubit;
  auto* a = static_cast<cplx<T>*>(d_amps_);

  const double total = norm_squared();
  const double p1 = thrust::transform_reduce(thrust::device, thrust::counting_iterator<std::uint64_t>(0),
                                             thrust::counting_iterator<std::uint64_t>(size()),
                                             NormSqIfBit<T>{a, bit}, 0.0, gpu::plus<double>{});
  const double p0 = total - p1;
  const double p0n = total > 0.0 ? p0 / total : 0.0;

  const int outcome = uniform01(rng) < p0n ? 0 : 1;
  const double p = outcome ? p1 : p0;
  if (!(p > 0.0)) throw std::runtime_error("CudaStateVector::measure: zero probability for the drawn outcome");

  (void)cudaGetLastError();  // as in apply(): only the launch below should be reported
  collapse<T><<<grid_for(size(), grid_cap_), kBlock>>>(a, size(), bit, outcome ? bit : 0,
                                                       static_cast<T>(1.0 / std::sqrt(p)));
  QSIM_CUDA(cudaGetLastError());
  return outcome;
}

template class CudaStateVector<float>;
template class CudaStateVector<double>;

}  // namespace qsim
