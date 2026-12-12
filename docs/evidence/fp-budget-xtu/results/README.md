# Reading the records

[Run instructions](../RUN.md) describe how to regenerate the unabridged
logs, native coverage, SARIF, helper summaries and per-case records.
The [frozen rules](../PROTOCOL.md) define the counts.

* [units.csv](units.csv) has both sides of every command, ordered as run
  within each pair. The candidate's first pass has a separate status.
  Blank counts for failed runs carry no evidence of safety.
* [triage.csv](triage.csv) is the reviewed alert list, including duplicate
  sites. Each ID joins to [flows.json](flows.json) by build, zero-based
  command number and result ordinal. Paths are relative to the target
  root. The prefix `clang-resource` denotes Clang's resource directory.
* [summary.json](summary.json) records executable and model hashes,
  CPU affinity, project summaries, coverage and classifications. A gap
  count sums coverage records. Unmodeled calls count visits, so one
  function can contribute more than once.
* [dev.json](dev.json) and [heldout.json](heldout.json) retain every
  pair from the fixed-bug driver. [Development](dev-inputs.json) and
  [new-set](heldout-inputs.json) fingerprints cover the labels, commands,
  driver and native binary. The previous column uses the archived
  0.6.0 result for development only. Counts of functions over budget
  describe whole translation units, including unrelated entries.
* For each analyzed parent and each scored fix, the compact rows add
  the target lines and matching diagnostics from the raw `case.json`.
  Match the labelled file suffix against each primary and flow location,
  retaining the rule, level, message, primary position, first flow
  position and matched lines. Fix lines come from `fixedSiteLines`.
  A null fix outcome means the parent earned no hit. A true value means
  the fix parsed with no hit on those lines, even if there were reports
  elsewhere. No additional analysis enters the score.

## Failures and first pass

Each build failed to parse the same ten cuda-samples units and
`faiss/gpu/GpuDistance.cu`. Nine sample failures and the faiss failure
involved unresolved `min` or `max` calls. Sample 129 rejected initialization
of shared storage. These eleven units failed the summary pass too.
RMM command 447 rejected a move of a temporary in the summary pass
and issued a warning during analysis, so it counts as parsed on both
sides. No analysis command timed out.

| Project | Summarized / attempted | Loaded effects | Conflicts |
| --- | ---: | ---: | --- |
| cuda-samples | 223/233 | 3 | `main`, `runTest` |
| faiss | 189/190 | 2 | None |
| RMM | 53/54 | 6 | None |

In development, two cases lack MPI headers, one lacks nanoarrow,
and cuVS all-neighbors lacks `omp.h` on both revisions in this build.
The last pair parsed in the archive. The spark-rapids-jni operator
declaration still fails in strict mode. These are all retained as
misses. No command or header substitution was made after scoring.
