// RUN: %native %s --sarif %t.sarif --coverage %t.json -- -std=c++17
// RUN: %verify %s %t.sarif %t.json
#include "cuda_runtime_api.h"

namespace rmm {
struct cuda_stream_view {
  cudaStream_t stream;
  cudaStream_t value() const;
  operator cudaStream_t() const;
};
} // namespace rmm

namespace raft {
struct resources {
  virtual rmm::cuda_stream_view lookup() const = 0;
};
namespace resource {
rmm::cuda_stream_view get_cuda_stream(const resources &res) { return res.lookup(); }
void set_cuda_stream(resources &, rmm::cuda_stream_view);
void sync_stream(const resources &res) { cudaStreamSynchronize(get_cuda_stream(res)); }
void sync_stream(const resources &, rmm::cuda_stream_view other) { cudaStreamSynchronize(other); }
} // namespace resource

struct device_resources : resources {
  rmm::cuda_stream_view get_stream() const { return resource::get_cuda_stream(*this); }
  void sync_stream() const { resource::sync_stream(*this); }
};
} // namespace raft

using namespace raft::resource;

int repeated(const raft::resources &res, int *dev) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, dev, 4, 2, get_cuda_stream(res));
  sync_stream(res);
  return *host;
}

int saved(const raft::device_resources &res, int *dev) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  auto view = res.get_stream();
  cudaMemcpyAsync(host, dev, 4, 2, view.value());
  const auto &alias = res;
  alias.sync_stream();
  return *host;
}

void lookup_is_not_a_wait(const raft::device_resources &res, int *dev) {
  int source = 1;
  cudaMemcpyAsync(dev, &source, 4, 1, res.get_stream());
  (void)res.get_stream();
  return; // CL2 warning
}

int other_resource(const raft::resources &res, const raft::resources &other, int *dev) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, dev, 4, 2, get_cuda_stream(res));
  sync_stream(other);
  return *host; // CL1 error
}

int explicit_stream(const raft::resources &res, rmm::cuda_stream_view other, int *dev) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, dev, 4, 2, get_cuda_stream(res));
  sync_stream(res, other);
  return *host; // CL1 error
}

int replaced(raft::resources &res, rmm::cuda_stream_view other, int *dev) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, dev, 4, 2, get_cuda_stream(res));
  set_cuda_stream(res, other);
  sync_stream(res);
  return *host; // CL1 error
}

int assigned(raft::resources &res, rmm::cuda_stream_view stream, int *dev) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  set_cuda_stream(res, stream);
  cudaMemcpyAsync(host, dev, 4, 2, stream.value());
  sync_stream(res);
  return *host;
}

void reset(raft::resources &);
int invalidated(raft::resources &res, int *dev) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, dev, 4, 2, get_cuda_stream(res));
  reset(res);
  sync_stream(res);
  return *host; // CL1 error
}
