# Event summaries on development cases

These checks exercise the representation. They do not score a fixed bug.

## Three translation units

[The caller](../../../tests/native/project_events.cpp) contains no direct
CUDA calls. A [bridge](../../../tests/native/event_bridge.cc) passes a
module pointer to [the implementation](../../../tests/native/event_module.cc).
The caller appears first in the compilation database. The project pass
generated eight effects in the implementation and resolved three forwarding
calls. A record before an upload produced CL4 at the stream wait. Moving
the record after the upload left the wait silent. The caller had no coverage
gaps. A standalone wait in each helper TU had unknown incoming event history,
so the CLI reported incomplete coverage for the project.

[The member tests](../../../tests/native/event_cross_tu.cpp) also cover a
raw handle and its wrapper, a different object, a different field and an
unrelated overload. Run both tests with the native build and LLVM lit.

```sh
python3 "$LLVM_BIN/llvm-lit" -sv tests/native/project_events.cpp \
  tests/native/event_cross_tu.cpp --param native=build/cuda-lifetime-native
```

## GROMACS

The development probe used LLVM 23.1.3, CUDA 13.2 headers and the
[existing flags and generated headers](../../../corpus/real-bugs-heldout-0.6.0/commands.json)
on Linux 7.0.0-48-generic, CPUs 24–31 (efficiency cores). It examined
helper definitions on the two parent revisions, without scoring the caller.

* **Nonlocal coordinates, `c22bafa6bb`.** The native CUDA parse of
  `nbnxm/cuda/nbnxm_cuda.cu` failed on the anonymous struct typedef in
  `nbnxm/pairlist.h:128`. Disabling the typedef warning did not help.
  For this probe only, an include overlay named that struct `nbnxn_sci_t`,
  its existing typedef name. The overlay also contained an unchanged
  `gpu_types_common.h` so its quoted include resolved to the overlay.
  The original source checkout and evaluation commands stayed unchanged.
  In a three-file summary pass, `mdtypes/state_propagator_data_gpu_impl_gpu.cpp`
  (compiled as CUDA as in CMake) and `nbnxm/nbnxm.cpp` preceded the CUDA
  file. The generated host wait in the CUDA file used argument zero,
  path `xNonLocalCopyD2HDone.event_`. Resolving the forwarding call in
  `nonbonded_verlet_t::wait_nonlocal_x_copy_D2H_done` produced the receiver
  path `gpu_nbv.xNonLocalCopyD2HDone.event_`. The state propagator's copy
  and record use `xReadyOnHost_[atomLocality]`, outside the single-effect,
  named-field model. The wait alone cannot establish a wrong dependency.
* **Shift vectors, `8b0e9d74fa`.** The C++ helper TU
  `nbnxm/nbnxm_gpu_data_mgmt.cpp` parsed. The helper
  `nbnxnInsertNonlocalGpuDependency` selects a stream by index and chooses
  between a record and a wait based on locality, conditional on two-stream
  execution. It yielded no unconditional event effect. The upload itself
  is conditional and uses an indexed stream and an indirect copy helper.

All helper paths above are relative to `src/gromacs`. A project pass
needs the helpers in the compilation database. It cannot derive their
definitions from a standalone `sim_util.cpp` command. Neither example is
evidence of an end-to-end detection.
