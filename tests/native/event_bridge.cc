#include "event_module.h"
// No CUDA definitions here. The project pass joins these calls to the
// event operations in event_module.cc by the callee's symbol identifier.
void Bridge::finish() { module->finish(); }
void Bridge::join(cudaStream_t consumer) { join_local(*module, consumer); }
void Bridge::mark() { mark_local(module); }
