#pragma once
#include "cuda_runtime_api.h"
struct Completion {
  cudaEvent_t raw;
  unsigned metadata;
  void mark(cudaStream_t stream) { cudaEventRecord(raw, stream); }
  void join(cudaStream_t stream) { cudaStreamWaitEvent(stream, raw, 0); }
};
struct Module {
  Completion ready, other;
  cudaStream_t local;
  void finish();
  void finish_other();
};
void mark_local(Module *module);
void join_local(Module &module, cudaStream_t consumer);
void mark_raw(cudaEvent_t event, cudaStream_t stream);
void wait_raw(cudaEvent_t event);
void wait_raw(cudaEvent_t event, bool skip);
struct Owner { Module *module; };
void finish_indirect(Owner *owner);
struct Bridge {
  Module *module;
  void finish();
  void join(cudaStream_t consumer);
  void mark();
};
void upload(Module *module, void *device, const void *host);
