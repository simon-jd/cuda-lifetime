#include "event_module.h"

bool ready(cudaStream_t stream) { return cudaStreamQuery(stream) == 0; }
void probe(cudaStream_t stream) { cudaStreamQuery(stream); }
static void invoke(int (*query)(cudaStream_t), cudaStream_t stream) { query(stream); }
void probe_indirect(cudaStream_t stream) { invoke(cudaStreamQuery, stream); }
void bounded_poll(cudaStream_t stream, unsigned attempts) {
  while (cudaStreamQuery(stream) != 0)
    if (!attempts--) break;
}
void spin(cudaStream_t stream) {
  while (cudaStreamQuery(stream) != 0) {}
}

static void rotate(Module *module) { module->ready.raw = module->other.raw; }
void rotate_and_wait(Module *module) {
  rotate(module);
  cudaEventSynchronize(module->ready.raw);
}
static void change_stream(Module *module, cudaStream_t other) { module->local = other; }
void change_and_wait(Module *module, cudaStream_t other) {
  change_stream(module, other);
  cudaStreamSynchronize(module->local);
}

// The implicit copy assignment replaces the entire path to the event.
void replace_and_wait(Module *module) {
  module->ready = module->other;
  cudaEventSynchronize(module->ready.raw);
}
static void create_stream(cudaStream_t *out) { cudaStreamCreateWithFlags(out, 1); }
void create_and_wait(Module *module) {
  create_stream(&module->local);
  cudaStreamSynchronize(module->local);
}
void replace_in_callback(Module *module) {
  auto replace = [module] { module->ready.operator=(module->other); };
  replace();
  cudaEventSynchronize(module->ready.raw);
}

// The static callee has a body, but an override need not wait at all.
struct Fence {
  virtual void wait(cudaStream_t stream) { cudaStreamSynchronize(stream); }
  virtual void finish(Module *module) { cudaEventSynchronize(module->ready.raw); }
};
void complete(Fence &fence, cudaStream_t stream) { fence.wait(stream); }
void complete_event(Fence &fence, Module *module) { fence.finish(module); }

// Reading local at the call site would enqueue the copy on the old stream.
void download(Module *module, void *host, void *device, cudaStream_t stream) {
  module->local = stream;
  cudaMemcpyAsync(host, device, 4, 2, module->local);
}

// True means success here. A zero-success copy model would invert the branches.
bool try_download(void *host, void *device, cudaStream_t stream) {
  return cudaMemcpyAsync(host, device, 4, 2, stream) == 0;
}
