// RUN: %python %S/project_events.py %native %s %t
#include "event_module.h"

// Only project calls here. The compile database puts this caller first.
void stale(Bridge *bridge, void *device, cudaStream_t consumer) {
  if (bridge->module->local == consumer) return;
  int host = 42;
  bridge->mark();
  upload(bridge->module, device, &host);
  bridge->join(consumer); // CL4 warning
  bridge->mark();
  bridge->finish();
  return;
}

void covered(Bridge *bridge, void *device, cudaStream_t consumer) {
  int host = 42;
  upload(bridge->module, device, &host);
  bridge->mark();
  bridge->join(consumer);
  bridge->finish();
  return;
}
