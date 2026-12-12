// RUN: %python %S/relaxed_device.py %native %s %t
#include "cuda_runtime_api.h"
#ifndef __device__
#define __device__ __attribute__((device))
#endif

inline constexpr __device__ int bytes() { return sizeof(int); }
int read_early(void *device, cudaStream_t stream) {
  enum { width = bytes() };
  void *host;
  cudaMallocHost(&host, width);
  cudaMemcpyAsync(host, device, width, 2, stream);
  return *static_cast<int *>(host); // CL1 error
}

// A runtime call can be evaluated conservatively without an exact copy size.
int read_runtime_count(void *device, cudaStream_t stream) {
  void *host;
  cudaMallocHost(&host, bytes());
  cudaMemcpyAsync(host, device, bytes(), 2, stream);
  return *static_cast<int *>(host); // CL1 warning
}
