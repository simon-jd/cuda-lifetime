# Fewer false positives, with two lost cuDF detections

On the same 477 compile commands, false positives fell from **11 to 2**
and unfinished entry points from **34.57% to 24.21%**. The checker
found **2 of 6** new bugs. Both fixes cleared the labelled sites.
The new sample differs from the original six, so the equal scores
cannot establish a change in recall. Two previously detected cuDF
bugs disappeared from the development results.

[Protocol](PROTOCOL.md) · [Reproduction](RUN.md) · [Records and failures](results/README.md)

## Project scan

| Project | Parsed pairs | False positives, base → candidate | Exhausted / analyzed, base | Exhausted / analyzed, candidate |
| --- | ---: | ---: | ---: | ---: |
| cuda-samples | 223/233 | 1 → 1 | 397/1,034 (38.39%) | 274/1,180 (23.22%) |
| faiss | 189/190 | 10 → 1 | 234/731 (32.01%) | 191/745 (25.64%) |
| RMM | 54/54 | 0 → 0 | 61/237 (25.74%) | 61/248 (24.60%) |
| **Total** | **466/477** | **11 → 2** | **692/2,002 (34.57%)** | **526/2,173 (24.21%)** |

Both sides failed on the same 11 commands, with no timeouts, so the
[full and matched totals](results/summary.json) coincide. The RMM
percentage fell only because the denominator grew. Fallback roots
fell from 144 to 139. CSA counts work left at block or loop limits too.
Coverage gap records rose from 731 to 732 and unmodeled call visits
from 75,183 to 82,622.

[Review of all 88 alerts](results/triage.csv) found 46 reports on the
base and 42 on the candidate. Eight impossible faiss copy directions
and one opaque call warning disappeared. Two false positives remained,
a wait unrelated to the later copy and a write to the other half of a
double buffer. Pageable transfer findings rose from 32 to 37. Both
builds produced three informational notes and no confirmed hazards or
unresolved reports.

## Fixed bugs

| Set | Parsed parents, candidate | Hits, archive → candidate | Hits silent on fix, archive → candidate |
| --- | ---: | ---: | ---: |
| First development set | 10/13 | 3 → 2 | 3 → 1 |
| Second development set | 9/10 | 6 → 7 | 3 → 2 |
| Former holdout | 5/6 | 2 → 3 | 2 → 2 |
| New holdout, one run | 6/6 | No archive → 2 | No archive → 2 |

The [new cases](results/heldout.json) yielded two CL2 warnings.
`jhq-topk-offset` copies from a stack argument and `logestix-conversion`
from a vector destroyed on leaving a switch arm. The other four missed.
All six fixes parsed. This small sample covers only CL1 and CL2.

The [development records](results/dev.json) give 11/29 → 12/29 line
matches, or 11/24 → 11/24 in scope. The extra out-of-scope match in
`llama-copy-stream` is an event warning whose path visits the copy.
The two new in-scope matches are `raft-mst-edge-count` and, with
[relaxed parsing](relaxed-device.md), `ngp-exposure-gradient-read`.
Both persist after the fixes. The latter went from two strict parse
failures to a CL2 path visiting the copy, missing the intended CL1 read.
The RAFT device-reference fix also lost silence. The cuVS threshold and
cuGraph BFS fixes still trigger site matches. Both GROMACS cases missed.

## Method and limits

We alternated `c0e18ff` and `c3563b7` within the scan using Clang 23.1.3,
CUDA 13.2 headers, GCC 13 and CMake Release on Linux 7.0.0-48-generic.
The runs used CPUs 8–15 (performance core threads) and 24–31 (efficiency
cores). Fixed-bug analysis overlapped part of the scan. No GPU or timing
score was involved. The candidate combines pointer classification,
RAFT stream identity, [less inlining](node-profile.md) and
[project summaries](event-summaries.md). This comparison cannot isolate
each change. Both [seed](seed-metrics.json) and [replay](replay-metrics.json)
retained every positive (10 and 25). All 69 label statuses matched the archive.

* We narrowed cross-file summaries to avoid stale handles, virtual dispatch
  and reversed boolean success conditions. The generator skips visible
  pointer replacement, including the cuDF batch helper's array reassignments.
  Both `cudf-device-view-staging` and `cudf-regex-program` lost the copy
  summary and the CL2 warning. Indexed events and opaque writes remain risks.
* A possible symbolic registration keeps a host path open without proving
  the entire copy pinned. The RAFT model covers `rmm::cuda_stream_view`
  and leaves `cuda::stream_ref` outside its scope. Less inlining can lose
  constraints and change the entry points analyzed.
* The three input locks were validated separately. The initial manifest
  records live source hashes and checks for changes on resume. Include
  `--header-root "$HEADER_ROOT"` for standalone syntax checks of the new
  cases. The evaluation driver already supplies it.
