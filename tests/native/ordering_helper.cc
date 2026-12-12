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
