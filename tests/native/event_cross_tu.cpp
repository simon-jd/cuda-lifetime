// RUN: rm -rf %t.models && mkdir -p %t.models
// RUN: %native %S/event_module.cc --summarize %t.models/events.json -- -std=c++17
// RUN: %python %S/expect_models.py %t.models/events.json "mark_local event=0 stream=0" "join_local event=0 stream=1" "Module::finish event=this" "Module::finish_other event=this" "finish_indirect event=0" "mark_raw event=0 stream=1" "wait_raw event=0" "upload dst=1 src=2 stream=0 size=4 kind=1"
// RUN: %native %s --model %t.models --sarif %t.sarif --coverage %t.json --include-contract -- -std=c++17
// RUN: %verify %s %t.sarif %t.json
#include "event_module.h"

void upload_after_mark(Module *module, void *device, cudaStream_t consumer) {
  if (module->local == consumer) return;
  mark_local(module);
  cudaMemsetAsync(device, 0, 16, module->local);
  join_local(*module, consumer); // CL4 warning
  cudaStreamSynchronize(module->local);
}
void upload_before_mark(Module *module, void *device, cudaStream_t consumer) {
  cudaMemsetAsync(device, 0, 16, module->local);
  mark_local(module);
  join_local(*module, consumer);
  cudaStreamSynchronize(consumer);
}
int wait_on_member(Module *module, void *device) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, module->local);
  mark_local(module);
  module->finish();
  return *host;
}
int wrong_member(Module *module, void *device) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, module->local);
  mark_local(module);
  module->finish_other();
  return *host; // CL1 error
}
int wrong_object(Module *module, Module *other, void *device) {
  if (module == other) return 0;
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, module->local);
  mark_local(module);
  other->finish();
  return *host; // CL1 error
}
int same_raw_handle(Owner *owner, void *device) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, owner->module->local);
  mark_raw(owner->module->ready.raw, owner->module->local);
  finish_indirect(owner);
  return *host;
}
int other_overload(cudaEvent_t done, cudaStream_t stream, void *device) {
  int *host;
  cudaMallocHost((void **)&host, 4);
  cudaMemcpyAsync(host, device, 4, 2, stream);
  mark_raw(done, stream);
  wait_raw(done, true);
  return *host; // CL1 error
}
