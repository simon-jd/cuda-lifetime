# Relaxed parsing on instant-ngp

These are development checks on the former holdout. They do not score
detection or fix silence. The [evaluation protocol](PROTOCOL.md) specifies
which runs count.

The unmodified parent (`6ee7724370`) failed a strict Clang host syntax
check with 18 errors, starting at `src/testbed_nerf.cu:2722` with
`NERF_CASCADES()`. Just extending the device macro collided with the
allocation operators in Clang's `cuda_wrappers/new`. Loading `<new>` first
left two errors at line 239, where the newly host-callable function uses
CUDA's device-only float `min`. The [opt-in header](../../../translate/cuda_lifetime_relaxed_device.h)
addresses both issues. With it the parent and fix (`a96f45441f`) both
passed the host syntax check with three warnings each. Neither checkout
was patched.

Use the [case commands and pinned dependencies](../../../corpus/real-bugs-heldout-0.6.0/commands.json).
Run this syntax probe with the clones in `$CLONES` and Clang 23.1.3 on
`PATH`. Omit `--relaxed-device` for the strict compiler invocation.

```sh
cases=corpus/real-bugs-heldout-0.6.0
python3 scripts/run_real_bugs.py --tool syntax --clones "$CLONES" \
  --cases "$cases/cases.json" --commands "$cases/commands.json" \
  --only ngp-exposure-gradient-read --relaxed-device --out syntax.json
```

The parent also parsed through the public translate and analyze commands
at 1,000 nodes per root. Both the native record and the aggregate profile
carried `relaxedDevice: true`. Coverage was incomplete (exit 2).
The [lit fixture](../../../tests/native/relaxed_device.cpp) checks rejection
by default, acceptance with the flag, CL1 locations and the SARIF assumption.
A runtime size returned by a helper can remain unknown under conservative
call handling, giving a warning where a constant size yields an error.

Environment for these checks was Linux 7.0.0-48-generic, CPUs 24–31
(efficiency cores), Clang 23.1.3, CUDA 13.2 headers and GCC 13 host headers.
