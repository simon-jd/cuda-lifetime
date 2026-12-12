// RUN: %native %s --model %S/../../models --sarif %t.sarif --coverage %t.json --include-contract -- -std=c++17
// RUN: %verify %s %t.sarif %t.json
#include "cuda_runtime_api.h"

namespace faiss::gpu {
int getDeviceForAddress(const void *);
struct GpuMemoryReservation {
  void *data;
  void *get() { return data; }
};
} // namespace faiss::gpu
using faiss::gpu::getDeviceForAddress;
extern void modify(void *);

// The destination comes from a GPU reservation. The source can be either
// host or device memory, but a D2H copy to the reservation is impossible.
void tensor_copy(faiss::gpu::GpuMemoryReservation &reservation, const int *src, cudaStream_t stream) {
  void *dst = reservation.get();
  if (!dst)
    return;
  int dstDevice = getDeviceForAddress(dst);
  int srcDevice = getDeviceForAddress(src);
  if (srcDevice == -1)
    cudaMemcpyAsync(dst, src, 4, dstDevice == -1 ? 0 : 1, stream);
  else
    cudaMemcpyAsync(dst, src, 4, dstDevice == -1 ? 2 : 3, stream);
  modify(dst);
}

void host_branch(int *p, cudaStream_t stream) {
  int which = getDeviceForAddress(p);
  if (which >= 0)
    return;
  void *device;
  cudaMalloc(&device, 4);
  cudaMemcpyAsync(device, p, 4, 4, stream);
  *p = 2; // CL1 warning: the classifier identified a host source
}

int pinned_destination(cudaStream_t stream) {
  int *host;
  void *device;
  cudaMallocHost((void **)&host, 4);
  cudaMalloc(&device, 4);
  if (getDeviceForAddress(host) != -1 || getDeviceForAddress(device) < 0) {
    cudaMemcpyAsync(host, device, 4, 2, stream);
    return *host;
  }
  cudaMemcpyAsync(host, device, 4, 4, stream);
  return *host; // CL1 error: classification preserves the pinned allocation
}

void consistent_alias(int *p, int *alias, cudaStream_t stream) {
  if (p != alias || getDeviceForAddress(p) < 0)
    return;
  if (getDeviceForAddress(alias) == -1) {
    cudaMemcpyAsync(p, alias, 4, 2, stream);
    modify(p);
  }
}

enum cudaMemoryType { Unregistered, Host, Device, Managed };
struct cudaPointerAttributes {
  cudaMemoryType type;
  int device;
};
extern int cudaPointerGetAttributes(cudaPointerAttributes *, const void *);

int queried_destination(int *p, cudaStream_t stream) {
  cudaPointerAttributes attr{};
  if (cudaPointerGetAttributes(&attr, p) || attr.type != Host)
    return 0;
  void *device;
  cudaMalloc(&device, 4);
  cudaMemcpyAsync(p, device, 4, 4, stream);
  return *p; // CL1 error: the query identifies pinned memory
}

void queried_device(cudaStream_t stream) {
  void *p;
  cudaMallocAsync(&p, 4, stream);
  cudaPointerAttributes attr{};
  cudaPointerGetAttributes(&attr, p);
  if (attr.type != Device || attr.device < 0) {
    cudaMemcpyAsync(p, p, 4, 2, stream);
    modify(p);
  }
}

void query_failure(int *src, void *dst, cudaStream_t stream) {
  cudaPointerAttributes attr;
  if (cudaPointerGetAttributes(&attr, src) != 0) {
    cudaMemcpyAsync(dst, src, 4, 1, stream);
    *src = 7; // CL1 warning: a checked failure is still reachable
  }
}

int queried_registration(void *device, cudaStream_t stream, unsigned long bytes) {
  alignas(4096) int host[2048];
  if (bytes < 4096 || bytes > sizeof(host) || cudaHostRegister(host, bytes, 0))
    return 0;
  cudaPointerAttributes attr{};
  if (cudaPointerGetAttributes(&attr, host) || attr.type != Host)
    return 0;
  cudaMemcpyAsync(host, device, sizeof(int), 2, stream);
  int value = *host; // CL1 warning: the registration extent is symbolic
  cudaStreamSynchronize(stream);
  return value;
}
