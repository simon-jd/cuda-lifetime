#include "event_module.h"
void mark_local(Module *module) { module->ready.mark(module->local); }
void join_local(Module &module, cudaStream_t consumer) { module.ready.join(consumer); }
void Module::finish() { cudaEventSynchronize(ready.raw); }
void Module::finish_other() { cudaEventSynchronize(other.raw); }
void finish_indirect(Owner *owner) { owner->module->finish(); }
void mark_raw(cudaEvent_t event, cudaStream_t stream) { cudaEventRecord(event, stream); }
void wait_raw(cudaEvent_t event) { cudaEventSynchronize(event); }

// None of these can be represented as a single guaranteed event effect.
void maybe_mark(Module *module, bool enabled) {
  if (enabled)
    mark_local(module);
}
void maybe_join(Module &module, cudaStream_t stream, bool enabled) {
  if (enabled)
    join_local(module, stream);
}
void poll(Module *module) { cudaEventQuery(module->ready.raw); }
void record_twice(Module *module) {
  mark_local(module);
  module->other.mark(module->local);
}
void replace_then_wait(Module *module, cudaEvent_t replacement) {
  module->ready.raw = replacement;
  cudaEventSynchronize(module->ready.raw);
}
void upload(Module *module, void *device, const void *host) {
  cudaMemcpyAsync(device, host, 4, 1, module->local);
}
