// RUN: rm -rf %t.models && mkdir -p %t.models
// RUN: %native %S/ordering_helper.cc --summarize %t.models/ordering.json -- -std=c++17
// RUN: %python %S/expect_models.py %t.models/ordering.json "spin stream=0"
// RUN: %native %s --model %t.models --sarif %t.sarif --coverage %t.json --include-contract -- -std=c++17
// RUN: %verify %s %t.sarif %t.json --functions 5 --no-coverage-gaps
#include "event_module.h"

bool ready(cudaStream_t);
void rotate_and_wait(Module *);
void replace_and_wait(Module *);
void create_and_wait(Module *);
void spin(cudaStream_t);

int read_if_not_ready(void *device, cudaStream_t stream) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, stream);
  if (!ready(stream)) return *host; // CL1 error
  return 0;
}

int read_after_rotation(void *device, cudaStream_t stream) {
  int *host;
  Module module;
  cudaEventCreate(&module.ready.raw);
  cudaEventCreate(&module.other.raw);
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, stream);
  cudaEventRecord(module.ready.raw, stream);
  rotate_and_wait(&module);
  return *host; // CL1 error
}

int read_after_replacing_event(void *device, cudaStream_t stream) {
  int *host;
  Module module{};
  cudaEventCreate(&module.ready.raw);
  cudaEventCreate(&module.other.raw);
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, stream);
  cudaEventRecord(module.ready.raw, stream);
  replace_and_wait(&module);
  return *host; // CL1 error
}

int read_after_creating_stream(void *device, cudaStream_t stream) {
  int *host;
  Module module{};
  module.local = stream;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, stream);
  create_and_wait(&module);
  return *host; // CL1 error
}

int read_after_polling(void *device, cudaStream_t stream) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, stream);
  spin(stream);
  return *host;
}
