#pragma once
// The GPU runtime API for .cu files: CUDA as is, or HIP (AMD GPUs) under the same names.
//
// The kernels and the host code around them are written in plain CUDA. With an NVIDIA compiler this
// header only includes the CUDA runtime. With a HIP compiler it maps the cuda* names this project uses
// to their hip* equivalents (same arguments, same meaning) and fills in the few things HIP lacks, so
// there is one source for both and no hipified copy to keep in sync. Using a new cuda* function in a
// .cu file means adding its line below; the HIP build fails to compile until then.
//
// Include it after the Thrust headers: the macros must not rewrite names inside them.
// What differs on AMD, and what has and hasn't been tested there: docs/dev-notes/HIP.md.

#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)
#define QSIM_GPU_HIP 1

#include <hip/hip_runtime.h>
#include <thrust/functional.h>

// ---- types and constants ----
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaDeviceProp hipDeviceProp_t
#define cudaEvent_t hipEvent_t
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth

// ---- functions ----
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGetDevice hipGetDevice
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaMemGetInfo hipMemGetInfo
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemset hipMemset
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaEventCreate hipEventCreate
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime

// HIP has no __grid_constant__. It only tells the compiler that a kernel parameter is never written,
// so dropping it is always correct; docs/dev-notes/HIP.md says what to check instead.
#ifndef __grid_constant__
#define __grid_constant__
#endif

#ifdef __HIP_PLATFORM_AMD__
namespace qsim {
// The kernels call __shfl_sync(0xffffffffu, v, lane, width): "all 32 lanes of the warp take part".
// MI300X waves have 64 lanes, and HIP's own __shfl_sync rejects a 32-bit mask at compile time. HIP
// also has __shfl, which takes no mask because AMD lanes always run in lockstep, so that is what
// this calls. Being in namespace qsim, it hides the global __shfl_sync for the kernels.
// A shuffle stays inside its group of `width` lanes, so 64-lane waves just hold twice as many groups.
template <class T>
__device__ inline T __shfl_sync(unsigned /*mask*/, T v, int lane, int width) {
  return __shfl(v, lane, width);
}
// The same for __shfl_down_sync, for sums over the 32 lanes of a warp.
template <class T>
__device__ inline T __shfl_down_sync(unsigned /*mask*/, T v, unsigned delta, int width = 32) {
  return __shfl_down(v, delta, width);
}
}  // namespace qsim
#endif

namespace qsim::gpu {
template <class T>
using plus = thrust::plus<T>;
}

#else  // CUDA

#include <cuda_runtime.h>

#include <cuda/std/functional>

namespace qsim::gpu {
template <class T>
using plus = cuda::std::plus<T>;  // CCCL 3 deprecates thrust::plus in favour of this one
}

#endif
