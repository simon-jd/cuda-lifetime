# Where the four missed development cases spent their nodes

These are diagnostic observations on the buggy revisions. Each row describes
one exhausted entry point. The profile disables reclamation. It counts graph
nodes created, while the 225,000 limit applies to work-list steps. The counts
can therefore exceed 225,000. Frame, callee and site are overlapping views of
the same nodes.

| Case and entry point | Nodes | Largest relevant groups |
| --- | ---: | --- |
| cuVS Vamana, `serialize` | 379,151 | Sites in `resources.hpp` lines 51–53 account for 121,522. The mdspan partial sums frame accounts for 16,828. |
| cuVS all-neighbors, `TestBody` | 381,753 | `cuda_stream.hpp:65` and `dry_run_flag.hpp:65` account for 46,465 and 37,302. The site at `device_mdspan.hpp:176` accounts for 13,872. |
| RAFT MST, inner `mst_gpu` lambda | 383,305 | 236,271 under `MST_solver::solve` and 125,491 under its constructor. Resource lookups and policy construction recur across both. The separate test body also spends nodes on gtest message streams. |
| Warp, `wp_memtile_device` | 372,982 | 136,322 under `capturable_tmp_alloc`, 66,481 under `launch_memtile_kernel_by_value` and 61,727 under `wp_cuda_stream_get_current`. The `get_context_info` frame alone has 76,232. |

The first three rows use the [archived profiles](../../../results/real-bugs-heldout/nodes-0.6.0.json)
under `buggy.costliest`. The Warp archive lists the entry point as exhausted
but only keeps the eight largest profiles. To recover its row, use the
[case manifest](../../../corpus/real-bugs-heldout/cases.json) parent and
the native checker built at `c0e18ff` with LLVM 23.1.3 and CUDA 13.2.2.
The replay used host-only parsing on CPUs 24–31 (efficiency cores), Linux
7.0.0-48-generic. Set `WARP` to that checkout, `CUDA` to the toolkit root
`GCC` to the GCC installation prefix and `BASE_NATIVE` to the executable.

```sh
"$BASE_NATIVE" "$WARP/warp/native/warp.cu" --node-profile \
  --sarif warp.sarif --coverage warp.json -- -x cuda --cuda-host-only \
  --cuda-path="$CUDA" --offload-arch=sm_89 --gcc-toolchain="$GCC" -std=c++17 \
  -I"$WARP/warp/native" -DWP_ENABLE_CUDA=1 -DWP_ENABLE_MATHDX=0 \
  -DWP_ENABLE_CUDA_COMPATIBILITY=0 -DWP_BUILD_DLL
python3 -c 'import json; print(next(e for e in json.load(open("warp.json"))["entryPoints"] if e["function"] == "wp_memtile_device")["profile"])'
```

## Inlining decision

The TU pre-scan records direct caller edges and propagates the need to
inspect a body back to its callers, including cycles. CUDA APIs, loaded
models, kernel launches and unresolved dispatch retain their callers. The
scan also follows construction, destruction and default expressions. It
keeps paths with pointer assignments, non-constexpr global references,
throws, non-returning calls and modeled allocation or stream effects.

For the remaining direct calls with a scanned definition and a void or
non-boolean arithmetic result, the checker uses CSA region invalidation
and a fresh result. A pending buffer reachable from an argument or the
receiver keeps the call eligible for normal inlining. Pointer and reference
results can carry aliases. Boolean results can encode successful waits.
The existing special cases for standard library internals are unchanged.
Native coverage records the additional evaluations as
`nonCudaCallsNotInlined`, a visit count.

This approximation can lose arithmetic constraints, object contents and
aliases outside the tracked cases. Calls through function pointers and
loops in the entry point can still exhaust the budget. CSA may analyze
more main-file functions separately after inlining fewer calls. Compare
both counts in the [scan protocol](PROTOCOL.md) and check development
diagnostics before interpreting the percentage.
