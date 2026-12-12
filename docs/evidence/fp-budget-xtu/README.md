# Pointer classification, analysis budgets and cross-file events

How often does the checker report impossible paths, leave entry points
unfinished or find a previously unseen bug? The [protocol](PROTOCOL.md)
fixes the labels, budgets and counting rules. [Reproduction](RUN.md)
covers preparation, paired runs and triage. Use `OUT=$PWD/docs/evidence/fp-budget-xtu/out`
for a local run.

| Static check | Reference | Candidate at `c3563b7` |
| --- | --- | --- |
| False positives across 477 commands | Pending | Pending |
| Exhausted / analyzed entry points | Pending | Pending |
| New fixed bugs found / 6 | No reference run | Pending |
| Development hits by set | 3/13, 6/10, 2/6 in 0.6.0 | Pending |

The original six held-out cases now belong to development. The
[new six](heldout/README.md) cover CL1 and CL2 only. Compare the two
builds on the same project commands. A difference between the two
six-case scores cannot measure an improvement on the same bugs.

## Method and environment

Both builds use Clang 23.1.3, CUDA 13.2 headers, GCC 13 host headers
and CMake Release on Linux 7.0.0-48-generic. The CPU allocation for
the scan is pending. There is no GPU execution or timing score.
Alternate `c0e18ff` and the candidate by command index. Keep failures
and timeouts separate from parsed units. Count all roots, including
fallback entries. CSA can leave work for reasons other than the node cap.

The candidate relates pointer queries to allocations, preserves RAFT
primary stream identity and [limits inlining](node-profile.md). It
generates [event summaries](event-summaries.md) before each project's
analysis. Only the instant-ngp development pair uses [relaxed host
parsing](relaxed-device.md). These changes are evaluated together.

On CPUs 8–15 (performance core threads) and 24–31 (efficiency cores),
the final checker retained all 10 [seed](seed-metrics.json) and 25
[replayed](replay-metrics.json) positives. All 20 and 49 labels matched
the archived statuses across 20 and 48 translation units respectively.
Both runs had complete coverage and no integration failures.

## Coverage limits

* The summary generator skips virtual dispatch, visible handle replacement
  and boolean copy or wait wrappers. Inferring an old handle or assuming
  zero means success can reverse which read looks safe. Skipping an
  effect can hide a real cross-file copy. Indexed event paths and
  unobserved mutations are still outside the model.
* Symbolic registration ranges allow a possible host path without proving
  the entire copy pinned. The primary stream model covers
  `rmm::cuda_stream_view`, leaving newer RAFT `cuda::stream_ref` uncovered.
* The three resolved input locks were validated separately. The initial
  scan manifest records live source hashes and only checks for changes
  on resume. Include `--header-root "$HEADER_ROOT"` for the standalone
  syntax command in the new set. The evaluation driver already supplies it.
