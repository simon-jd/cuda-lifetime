// RUN: %native %s --sarif %t.sarif --coverage %t.json --node-profile -- -std=c++17
// RUN: %verify %s %t.sarif %t.json
// RUN: %python -c "import json, sys; c = json.load(open(sys.argv[1])); assert c['nonCudaCallsNotInlined'] > 0; e = next(e for e in c['entryPoints'] if e['function'] == 'unrelated'); assert 'compute' not in dict(e['profile']['byFrame'])" %t.json
#include "cuda_runtime_api.h"

// Both a mutable argument and the return value can change. Keeping the old
// value or binding the result to zero would miss the read.
static int compute(int *n, int x) {
  *n = x & 1;
  return x / 2;
}
int unrelated(void *device, int x) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  int n = 0;
  int result = compute(&n, x);
  cudaMemcpyAsync(host, device, 4, 2, nullptr);
  if (n && result) return *host; // CL1 error
  cudaDeviceSynchronize();
  return 0;
}

// The back edge occurs before the wait. Both functions must retain the
// dependency regardless of traversal order.
static void second(cudaStream_t);
static void first(cudaStream_t s, bool recurse) {
  if (recurse) second(s);
  else cudaStreamSynchronize(s);
}
static void second(cudaStream_t s) { first(s, false); }
int cycle(void *device, cudaStream_t s) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, s);
  second(s);
  return *host;
}

struct Finish {
  cudaStream_t s;
  ~Finish() { cudaStreamSynchronize(s); }
};
static void nested(cudaStream_t s) { Finish f{s}; }
static void dispatch(int (*wait)(cudaStream_t), cudaStream_t s) { wait(s); }
int waits(void *device, cudaStream_t s, bool callback) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, s);
  if (callback) dispatch(cudaStreamSynchronize, s);
  else nested(s);
  return *host;
}

// Global access does not pass through an argument or a receiver.
static int *buffer;
static int read_buffer() { return *buffer; } // CL1 error
static int indirect_read() { return read_buffer(); }
int global_read(void *device) {
  cudaMallocHost((void **)&buffer, 4);
  cudaMemcpyAsync(buffer, device, 4, 2, nullptr);
  return indirect_read();
}

// An output argument or a field may acquire the alias before the copy.
static void set_ptr(int **out, int *value) { *out = value; }
int read_alias(void *device) {
  int *host, *alias;
  cudaMallocHost((void **)&host, 4);
  set_ptr(&alias, host);
  cudaMemcpyAsync(host, device, 4, 2, nullptr);
  return *alias; // CL1 error
}
struct Out {
  void set(int *value) { ptr = value; }
  int *ptr;
};
int read_field(void *device) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  Out out;
  out.set(host);
  cudaMemcpyAsync(host, device, 4, 2, nullptr);
  return *out.ptr; // CL1 error
}

static bool succeeded(int status) { return status == 0; }
int after_wait(void *device) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, nullptr);
  if (succeeded(cudaDeviceSynchronize())) return *host;
  return 0;
}
