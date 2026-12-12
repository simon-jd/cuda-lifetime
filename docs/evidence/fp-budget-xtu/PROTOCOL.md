# Evaluation protocol for pointer, stream and budget changes

Freeze the labels and scoring rules before analysis. All results are static
correctness counts. Do not use elapsed time as a score.

| Workload | Scope | Score |
| --- | --- | --- |
| Synthetic regression | seed (20 TUs), holdout (48 TUs, replay only) | Existing exact rule, file and primary-line matcher. List any lost positive by ID, even if another is gained. |
| Development | real-bugs (13), real-bugs-heldout (10), real-bugs-heldout-0.6.0 (6) | Report found / all and found with fix silent on site lines per set. Compare IDs with the archived 0.6.0 results, including the former six held out. |
| [New fixed bugs](heldout/cases.json) | Six parent/fix pairs, final checker only, once | Found / 6, parsed / 6 and site-specific fix outcome. The historical 2/6 is on different cases. Do not subtract the two scores as a paired improvement. |
| Project scan | cuda-samples 13.2 (233), faiss 1.15.1 GPU (190), RMM 26.10 (54) | Triaged false positives and exhausted / analyzed top-level functions per target, with raw counts and coverage. |

## Fixed bugs

Search public commit messages for CUDA async copies, synchronization, races
and buffer lifetimes. Read the change and the parent, verify ancestry on
the project's default branch and take one host-side defect per fix. Include
reuse across calls, indirect backend copies and fixes that extend storage
or eliminate the unsafe transfer. Exclude kernel-only races, Python-only
changes, performance changes and fixes without an identifiable pending
copy and conflicting host operation. For JHQ only the stack copy counts,
for dgpp only prefill, and for the history case only the read. The two
vllm.cpp fixes concern different buffers and functions. This is a small
purposive sample of CL1 and CL2, with no CL3 or CL4 coverage.

Use scripts/run_real_bugs.py with 225,000 nodes and 900 s per TU.
A CL1–CL4 primary or flow location on a labelled parent line counts once
per case. A found fix is silent only if it parses and no such diagnostic
hits the lines mapped by the zero-context diff. Keep failures, timeouts,
unparsed TUs and cases outside the current rule scope in the tables. An
unanalyzed parent earns no hit. Give the in-scope subset separately.
Prepare and commit compile commands using syntax checks alone before the
one final run. No tuning on these six or replacement of failed cases.

### Relaxed device parsing

In the development set only, select `ngp-exposure-gradient-read` with
`--only` and use [`--relaxed-device`](../../flag-map.md#optional-relaxed-cuda-host-parsing)
on both revisions. Report the relaxed outcome separately alongside the
archived strict parse failures. A syntax check earns no hit. Use the regular
commands for all other cases, including spark-rapids-jni. Leave the
`operator+` declaration unchanged and retain any parse failure. Neither
the new six nor the 477 scan entries use relaxed parsing or retry with it.

## Scan

Use the 477 entries in results/real-projects/timings.csv as the workload
(file and project only). Keep the header profiles in docs/evaluation.md,
shipped models for each build, 225,000 nodes and 180 s per TU. Alternate
base (c0e18ff) and candidate order across matched units when comparing
builds. Use identical commands and CPU allocation within each pair,
recording any opt-in parsing fallback separately. Include every TU status
and count missing output, failures and timeouts explicitly, never as clean.
Report both full coverage and matched parsed TUs if coverage differs.

Triage each alert, retaining duplicate locations with distinct paths.
Follow results/real-projects/triage.csv: an impossible path is a false
positive, dependence on pageable staging is a portability issue, and
implicit synchronization notes are informational. Record real hazards and
unresolved alerts separately. Count every analyzed entry including fallback
roots once per TU and count its exhausted flag once. Aggregate by summing
numerators and denominators before division. A coverage loss alone is
not evidence of improvement. Compare the sets of detected development
positives and report changes in fallback count alongside budget rates.

### Project summaries in the candidate

For each scan project separately, run the candidate's first pass on that
project's compilation commands with its shipped models. Use the resulting
merged directory for its paired analysis pass. The base keeps its shipped
models. Keep the first-pass status for every input, including failures
and timeouts (180 s per invocation), and disclose conflicts and loaded
model counts. The first pass does no path exploration and contributes no
roots to the budget denominator. The comparison measures the combined
changes. Fixed-bug commands retain their specified helper sets. Do not
substitute the [development probe](event-summaries.md) or its header
overlay for the original GROMACS commands.

## Execution and accounting

[Run instructions](RUN.md) give the inputs, checkpoints and export steps.
Assign one number per compilation command in archived order, starting
at zero. Even numbers run base first and odd numbers run candidate first.
Include contract warnings and notes on both sides. Reconcile the list
of exhausted entries with the native budget records as a multiset.
Count only parsed invocations in the function totals, including parsed TUs
with zero roots. Report timeouts, failures, invalid output and missing
records separately from the measured roots. Tabulate both full and
matched parsed coverage even if totals coincide. Triage each emitted
result independently by build, command number and ordinal. Keep the
counts of unknown coverage records, unmodeled calls and skipped TUs.
