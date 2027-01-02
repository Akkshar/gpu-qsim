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
#include <thrust/scan.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qsim/bits.hpp"
#include "qsim/cuda_statevector.hpp"
#include "qsim/diagonal.hpp"
#include "qsim/gpu_runtime.hpp"  // CUDA, or HIP under the same names; after Thrust
#include "qsim/phase_chain.hpp"
#include "qsim/random.hpp"
#include "qsim/plan.hpp"
#include "qsim/reversal.hpp"
#include "qsim/tile.hpp"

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

// A run of diagonal gates at once (see diagonal.hpp): every amplitude a[i], i < size, is multiplied by one
// number. That is the product of one entry from each active table, looked up with the kDiagBits bits of i from
// bit c * kDiagStep upwards, and of phase[p] for each p < pairs where i has both bits of mask[p].
template <class T>
struct Diagonal {
  cplx<T> table[kDiagTables][kDiagEntries];  // 12 KB in double
  cplx<T> phase[kDiagPairs];
  std::uint64_t mask[kDiagPairs];
  std::uint32_t active;  // bit c set: table c is needed
  int pairs;
};

template <class T>
__global__ void apply_diagonal(cplx<T>* __restrict__ a, std::uint64_t size, const __grid_constant__ Diagonal<T> d) {
  GRID_STRIDE(i, size) {
    cplx<T> factor{T(1), T(0)};
#pragma unroll
    for (int c = 0; c < kDiagTables; ++c) {
      if (d.active & (1u << c)) {
        const auto entry = (i >> (c * kDiagStep)) & (kDiagEntries - 1);
        factor = cmul(factor, d.table[c][entry]);
      }
    }
    for (int p = 0; p < d.pairs; ++p) {
      if ((i & d.mask[p]) == d.mask[p]) factor = cmul(factor, d.phase[p]);
    }
    a[i] = cmul(factor, a[i]);
  }
}

// A run of gates, one tile of 1024 amplitudes at a time (see tile.hpp). Tile k, k < tiles, starts at index
// group_base(k, f). Inside a tile, e = [6 bits: row | 4 bits: column] stands for the amplitude at
// group_base(k, f) + row[e >> 4] + (e & 15), so a row is 16 neighbours. Gate g acts on the e that have all the
// bits of its tile_mask, in the tiles whose start has all the bits of its outside_mask.
constexpr int kTileSize = 1 << kTileQubits;
constexpr int kTileRows = kTileSize >> kTileLow;
template <class T>
struct Tile {
  struct Gate {
    TileGateKind kind;
    int bit;
    std::uint32_t tile_mask;
    std::uint64_t outside_mask;
    cplx<T> m[4];
  };
  std::uint64_t row[kTileRows];
  Gate gate[kTileGates];  // 6 KB in double
  int gates;
};

template <class T>
__global__ void apply_tile(cplx<T>* __restrict__ a, std::uint64_t tiles, FixedBits f,
                           const __grid_constant__ Tile<T> t) {
  __shared__ cplx<T> s[kTileSize];
  constexpr int kLowMask = (1 << kTileLow) - 1;

  for (std::uint64_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const std::uint64_t base = group_base(tile, f);

#pragma unroll
    for (int e = static_cast<int>(threadIdx.x); e < kTileSize; e += kBlock) {
      s[e] = a[base + t.row[e >> kTileLow] + (e & kLowMask)];
    }
    __syncthreads();

    for (int gi = 0; gi < t.gates; ++gi) {
      const auto& g = t.gate[gi];
      if ((base & g.outside_mask) != g.outside_mask) continue;

      if (g.kind == TileGateKind::Matrix) {
        for (int p = static_cast<int>(threadIdx.x); p < kTileSize / 2; p += kBlock) {
          const int e0 = static_cast<int>(insert_zero_bit(static_cast<std::uint64_t>(p), g.bit));
          if ((static_cast<std::uint32_t>(e0) & g.tile_mask) != g.tile_mask) continue;
          const int e1 = e0 | (1 << g.bit);
          const cplx<T> a0 = s[e0], a1 = s[e1];
          s[e0] = cfma(g.m[1], a1, cmul(g.m[0], a0));
          s[e1] = cfma(g.m[3], a1, cmul(g.m[2], a0));
        }
      } else if (g.kind == TileGateKind::Phase) {
        for (int e = static_cast<int>(threadIdx.x); e < kTileSize; e += kBlock) {
          if ((static_cast<std::uint32_t>(e) & g.tile_mask) == g.tile_mask) {
            s[e] = cmul(g.m[0], s[e]);
          }
        }
      } else {  // Flip
        for (int p = static_cast<int>(threadIdx.x); p < kTileSize / 2; p += kBlock) {
          const int e0 = static_cast<int>(insert_zero_bit(static_cast<std::uint64_t>(p), g.bit));
          if ((static_cast<std::uint32_t>(e0) & g.tile_mask) != g.tile_mask) continue;
          const int e1 = e0 | (1 << g.bit);
          const cplx<T> tmp = s[e0];
          s[e0] = s[e1];
          s[e1] = tmp;
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int e = static_cast<int>(threadIdx.x); e < kTileSize; e += kBlock) {
      a[base + t.row[e >> kTileLow] + (e & kLowMask)] = s[e];
    }
    __syncthreads();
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

// The sum of v over the block's 256 threads, for thread 0; the others get part of it. Every thread of the
// block has to call it. The barrier at the end makes it safe to call again at once.
__device__ inline double block_reduce_sum(double v) {
  __shared__ double smem[kBlock / 32];
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = (threadIdx.x < kBlock / 32) ? smem[threadIdx.x] : 0.0;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  }
  __syncthreads();
  return v;
}

// out[b] = the sum of |a[i]|^2 over the 4096 amplitudes i = b * 4096 ... b * 4096 + 4095, for b < sums.
// The launch has 256 threads per block and at most `sums` blocks.
template <class T>
__global__ void block_sums_kernel(const cplx<T>* __restrict__ a, std::uint64_t sums, double* __restrict__ out) {
  for (std::uint64_t b = blockIdx.x; b < sums; b += gridDim.x) {
    const std::uint64_t base = b * 4096;
    double sum = 0.0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const cplx<T> z = a[base + static_cast<std::uint64_t>(k) * kBlock + threadIdx.x];
      const double re = double(z.re), im = double(z.im);
      sum = fma(re, re, fma(im, im, sum));
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) out[b] = sum;
  }
}

// <psi|P|psi> for one Pauli string with at least one X or Y (masks as in pauli.hpp, n_y = its number of Y).
// Index i and its partner i ^ x_mask form a pair. There are `pairs` = 2^(n-1) of them, and pivot is the
// highest set bit of x_mask. out has one double per block of the launch, already 0; their sum is the result.
template <class T>
__global__ void pauli_kernel(const cplx<T>* __restrict__ a, std::uint64_t pairs, std::uint64_t x_mask,
                             std::uint64_t z_mask, int pivot, int n_y, double* __restrict__ out) {
  const int ym = n_y & 3;
  const bool use_im = (ym & 1) != 0;
  const double scale = (ym == 1 || ym == 2) ? -2.0 : 2.0;

  double sum = 0.0;
  GRID_STRIDE(p, pairs) {
    const std::uint64_t i = insert_zero_bit(p, pivot);
    const std::uint64_t j = i ^ x_mask;
    const cplx<T> ai = a[i], aj = a[j];
    const double v = use_im
        ? (double(ai.re) * double(aj.im) - double(ai.im) * double(aj.re))
        : (double(ai.re) * double(aj.re) + double(ai.im) * double(aj.im));
    sum += (__popcll(static_cast<unsigned long long>(j & z_mask)) & 1) ? -v : v;
  }
  sum = block_reduce_sum(sum);
  if (threadIdx.x == 0) out[blockIdx.x] = sum * scale;
}

// The same for kZStrings strings of only Z in one pass. String k flips the sign of |a[i]|^2 where i and
// mask[k] share an odd number of bits. out has kZStrings doubles per block, already 0: block b adds to
// out[b * kZStrings + k]. The host sums over the blocks, and ignores the strings it didn't ask for.
constexpr int kZStrings = 8;
struct ZMasks {
  std::uint64_t mask[kZStrings];
};
template <class T>
__global__ void z_strings_kernel(const cplx<T>* __restrict__ a, std::uint64_t size, ZMasks z,
                                 double* __restrict__ out) {
  double acc[kZStrings] = {};
  GRID_STRIDE(i, size) {
    const cplx<T> ai = a[i];
    const double p = double(ai.re) * double(ai.re) + double(ai.im) * double(ai.im);
#pragma unroll
    for (int k = 0; k < kZStrings; ++k) {
      acc[k] += (__popcll(static_cast<unsigned long long>(i & z.mask[k])) & 1) ? -p : p;
    }
  }
#pragma unroll
  for (int k = 0; k < kZStrings; ++k) {
    const double total = block_reduce_sum(acc[k]);
    if (threadIdx.x == 0) out[static_cast<std::size_t>(blockIdx.x) * kZStrings + k] = total;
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

// For sample_blocks: the running sums of |a|^2 inside some 4096-amplitude blocks, back to back in cdf.
// Entry s of cdf belongs to the amplitude s % 4096 of block ids[s / 4096].
constexpr std::uint64_t kSumSize = std::uint64_t{1} << 12;
template <class T>
struct NormSqInBlocks {
  const cplx<T>* a;
  const std::uint64_t* ids;
  __host__ __device__ double operator()(std::uint64_t s) const {
    return NormSq<T>{}(a[ids[s / kSumSize] * kSumSize + s % kSumSize]);
  }
};
struct SameSumBlock {
  __host__ __device__ bool operator()(std::uint64_t s, std::uint64_t t) const { return s / kSumSize == t / kSumSize; }
};
struct ShotInBlock {
  std::uint64_t slot;  // which block of the batch
  double u;            // what is left of the draw after the blocks before this one
};
// The amplitude (0..4095) the shot lands on: the first whose running sum exceeds u. If rounding put u at or
// past the block's last sum, the last amplitude that added weight.
struct FindInBlock {
  const double* cdf;
  __host__ __device__ std::uint64_t operator()(const ShotInBlock& s) const {
    const double* c = cdf + s.slot * kSumSize;
    const double last = c[kSumSize - 1];
    const bool past = !(s.u < last);
    std::uint64_t lo = 0, hi = kSumSize - 1;
    while (lo < hi) {
      const std::uint64_t mid = (lo + hi) / 2;
      if (past ? c[mid] >= last : c[mid] > s.u) hi = mid;
      else lo = mid + 1;
    }
    return lo;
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
  slow_doubles_ = slow_doubles();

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
  const std::span<const Op> all(c.ops);
  for (const Piece& p : plan_runs(all, n_, run_kernels()).pieces) {
    const auto ops = all.subspan(p.first, p.length);
    switch (p.kind) {
      case PieceKind::Chain: apply_chain(find_phase_run(ops, n_)); break;
      case PieceKind::Reversal: reverse_qubits(); break;
      case PieceKind::Diagonal: apply(find_diagonal_run(ops, n_)); break;
      case PieceKind::Tile: apply(find_tile_run(ops, n_)); break;
      default: apply(ops[0]);  // a single op: the plan has no dense pieces
    }
  }
}

template <class T>
RunKernels CudaStateVector<T>::run_kernels() const {
  if (mt_kernel_ != MultiTargetKernel::Auto) return {};
  return {.chains = phase_chains_, .reversal = reversal_, .diagonal = diagonal_runs_, .tiles = tiles_,
          .slow_doubles = slow_doubles_};
}

template <class T>
bool CudaStateVector<T>::slow_doubles() {
  if (sizeof(T) == sizeof(float)) return false;
#ifdef QSIM_GPU_HIP
  return false;
#else
  int dev = 0, ratio = 0;
  QSIM_CUDA(cudaGetDevice(&dev));
  QSIM_CUDA(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev));
  return ratio >= 16;
#endif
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
void CudaStateVector<T>::reverse_qubits() {
  (void)cudaGetLastError();  // as in apply()
  apply_reversal<T><<<grid_for(size(), grid_cap_), kBlock>>>(static_cast<cplx<T>*>(d_amps_), size(), n_);
  QSIM_CUDA(cudaGetLastError());
}

template <class T>
void CudaStateVector<T>::apply(const TileRun& run) {
  FixedBits f{};
  f.count = kTileQubits;
  std::copy(run.qubits.begin(), run.qubits.end(), f.pos);

  Tile<T> t{};
  for (int r = 0; r < kTileRows; ++r)
    for (int b = kTileLow; b < kTileQubits; ++b)
      if (r >> (b - kTileLow) & 1) t.row[r] |= std::uint64_t{1} << run.qubits[static_cast<std::size_t>(b)];
  for (std::size_t g = 0; g < run.gates.size(); ++g) {
    const TileGate& from = run.gates[g];
    auto& to = t.gate[g];
    to.kind = from.kind;
    to.bit = from.bit;
    to.tile_mask = from.tile_mask;
    to.outside_mask = from.outside_mask;
    for (std::size_t i = 0; i < 4; ++i) to.m[i] = {T(from.m[i].real()), T(from.m[i].imag())};
  }
  t.gates = static_cast<int>(run.gates.size());

  const std::uint64_t tiles = size() >> kTileQubits;
  (void)cudaGetLastError();  // as in apply()
  apply_tile<T><<<static_cast<unsigned>(std::min<std::uint64_t>(tiles, grid_cap_)), kBlock>>>(
      static_cast<cplx<T>*>(d_amps_), tiles, f, t);
  QSIM_CUDA(cudaGetLastError());
}

template <class T>
void CudaStateVector<T>::apply(const DiagonalRun& run) {
  Diagonal<T> d{};
  for (std::size_t c = 0; c < run.table.size(); ++c)
    for (std::size_t v = 0; v < run.table[c].size(); ++v)
      d.table[c][v] = {T(run.table[c][v].real()), T(run.table[c][v].imag())};
  for (std::size_t p = 0; p < run.pairs.size(); ++p) {
    d.mask[p] = run.pairs[p].mask;
    d.phase[p] = {T(run.pairs[p].phase.real()), T(run.pairs[p].phase.imag())};
  }
  d.active = run.active;
  d.pairs = static_cast<int>(run.pairs.size());
  (void)cudaGetLastError();  // as in apply()
  apply_diagonal<T><<<grid_for(size(), grid_cap_), kBlock>>>(static_cast<cplx<T>*>(d_amps_), size(), d);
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
  for (const Piece& p : plan_runs(c.ops, n_, run_kernels()).pieces) {
    switch (p.kind) {
      case PieceKind::Chain: share += 0.5; break;
      // An index whose bits read the same both ways stays put. Half the bits, rounded up, decide it.
      case PieceKind::Reversal: share += 1.0 - double(std::uint64_t{1} << ((n_ + 1) / 2)) / double(size()); break;
      case PieceKind::Diagonal:
      case PieceKind::Tile: share += 1.0; break;
      default: share += touched_share(c.ops[p.first]);
    }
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

template <class T>
std::vector<double> CudaStateVector<T>::block_sums() const {
  static_assert(kSumSize == std::uint64_t{1} << kSumQubits);
  if (n_ < kSumQubits)
    throw std::invalid_argument("CudaStateVector::block_sums: needs at least " + std::to_string(kSumQubits) +
                                " qubits, the state has " + std::to_string(n_));
  const std::uint64_t sums = size() >> kSumQubits;
  thrust::device_vector<double> d_out(sums);  // zeros
  (void)cudaGetLastError();  // as in apply()
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(sums, grid_cap_));
  block_sums_kernel<T><<<blocks, kBlock>>>(static_cast<const cplx<T>*>(d_amps_), sums,
                                           thrust::raw_pointer_cast(d_out.data()));
  QSIM_CUDA(cudaGetLastError());
  std::vector<double> out(sums);
  thrust::copy(d_out.begin(), d_out.end(), out.begin());
  return out;
}

// sample() with block_sums() as the first level. The draws and the order of the amplitudes are the same.
template <class T>
std::vector<std::uint64_t> CudaStateVector<T>::sample_blocks(int shots, std::uint64_t seed, int chunk_qubits) const {
  std::vector<double> cum = block_sums();
  double total = 0.0;
  for (double& x : cum) x = total += x;
  if (!std::isfinite(total)) throw std::runtime_error("CudaStateVector::sample: state norm is not finite");
  if (!(total > 0.0)) throw std::runtime_error("CudaStateVector::sample: state has zero norm");

  std::mt19937_64 rng(seed);
  std::vector<double> u(static_cast<std::size_t>(shots));
  std::vector<std::pair<std::uint64_t, std::size_t>> order(u.size());  // (block, shot), sorted by block
  for (std::size_t s = 0; s < u.size(); ++s) {
    u[s] = uniform01(rng) * total;
    auto it = std::upper_bound(cum.begin(), cum.end(), u[s]);
    if (it == cum.end()) it = std::lower_bound(cum.begin(), cum.end(), total);  // as in sample()
    order[s] = {static_cast<std::uint64_t>(it - cum.begin()), s};
  }
  std::sort(order.begin(), order.end());

  // Scan the blocks that were hit, as many at a time as fit in one chunk.
  const std::uint64_t batch = std::uint64_t{1} << std::max(0, std::min(chunk_qubits, n_) - kSumQubits);
  std::vector<std::uint64_t> out(u.size());
  thrust::device_vector<double> cdf;
  for (std::size_t lo = 0, hi = 0; lo < order.size(); lo = hi) {
    std::vector<std::uint64_t> ids;
    std::vector<ShotInBlock> found;
    for (; hi < order.size(); ++hi) {
      const auto [block, shot] = order[hi];
      if (ids.empty() || ids.back() != block) {
        if (ids.size() == batch) break;
        ids.push_back(block);
      }
      found.push_back({ids.size() - 1, u[shot] - (block ? cum[block - 1] : 0.0)});
    }
    thrust::device_vector<std::uint64_t> d_ids(ids.begin(), ids.end());
    cdf.resize(ids.size() * kSumSize);
    const thrust::counting_iterator<std::uint64_t> first(0);
    const auto last = first + static_cast<std::ptrdiff_t>(cdf.size());
    thrust::transform(thrust::device, first, last, cdf.begin(),
                      NormSqInBlocks<T>{static_cast<const cplx<T>*>(d_amps_), thrust::raw_pointer_cast(d_ids.data())});
    thrust::inclusive_scan_by_key(thrust::device, first, last, cdf.begin(), cdf.begin(), SameSumBlock{},
                                  gpu::plus<double>{});
    thrust::device_vector<ShotInBlock> d_shots(found.begin(), found.end());
    thrust::device_vector<std::uint64_t> d_found(found.size());
    thrust::transform(thrust::device, d_shots.begin(), d_shots.end(), d_found.begin(),
                      FindInBlock{thrust::raw_pointer_cast(cdf.data())});
    std::vector<std::uint64_t> local(found.size());
    thrust::copy(d_found.begin(), d_found.end(), local.begin());
    for (std::size_t i = lo; i < hi; ++i) out[order[i].second] = order[i].first * kSumSize + local[i - lo];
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
  if (block_sums_ && static_cast<std::uint64_t>(shots) <= size() >> kSumQubits)
    return sample_blocks(shots, seed, chunk_qubits);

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

template <class T>
std::vector<double> CudaStateVector<T>::expectation(std::span<const PauliString> strings) const {
  for (const PauliString& p : strings)
    if ((p.x_mask | p.z_mask) >= size())
      throw std::invalid_argument("CudaStateVector::expectation: qubit out of range");

  const auto* a = static_cast<const cplx<T>*>(d_amps_);
  std::vector<double> result(strings.size());
  // Launches one kernel and adds up its `width` doubles per block.
  auto sums = [&](std::uint64_t work, int width, auto launch) {
    const unsigned blocks = grid_for(work, grid_cap_);
    thrust::device_vector<double> d_out(std::size_t{blocks} * static_cast<std::size_t>(width));  // zeros
    (void)cudaGetLastError();  // as in apply()
    launch(blocks, thrust::raw_pointer_cast(d_out.data()));
    QSIM_CUDA(cudaGetLastError());
    std::vector<double> per_block(d_out.size()), total(static_cast<std::size_t>(width));
    thrust::copy(d_out.begin(), d_out.end(), per_block.begin());
    for (std::size_t i = 0; i < per_block.size(); ++i) total[i % total.size()] += per_block[i];
    return total;
  };

  std::vector<std::size_t> z_only;
  for (std::size_t s = 0; s < strings.size(); ++s) {
    const PauliString p = strings[s];
    if (p.x_mask == 0) {
      z_only.push_back(s);
      continue;
    }
    const int pivot = std::bit_width(p.x_mask) - 1, n_y = std::popcount(p.x_mask & p.z_mask);
    result[s] = sums(size() / 2, 1, [&](unsigned blocks, double* out) {
      pauli_kernel<T><<<blocks, kBlock>>>(a, size() / 2, p.x_mask, p.z_mask, pivot, n_y, out);
    })[0];
  }
  for (std::size_t s = 0; s < z_only.size(); s += kZStrings) {
    const std::size_t count = std::min<std::size_t>(kZStrings, z_only.size() - s);
    ZMasks z{};
    for (std::size_t k = 0; k < count; ++k) z.mask[k] = strings[z_only[s + k]].z_mask;
    const auto total = sums(size(), kZStrings, [&](unsigned blocks, double* out) {
      z_strings_kernel<T><<<blocks, kBlock>>>(a, size(), z, out);
    });
    for (std::size_t k = 0; k < count; ++k) result[z_only[s + k]] = total[k];
  }
  return result;
}

template class CudaStateVector<float>;
template class CudaStateVector<double>;

}  // namespace qsim
