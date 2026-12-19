# Native SARIF ingestion on the CPU

Parsing and enriching archived per-run reports went from **15,904 to 48,368
runs/s**. This measurement starts at JSON text and ends at validated,
enriched Python objects and a suppression count. The Clang analysis, GPU work,
disk reads, and final report writes are outside this interval. No change to
checker coverage, node budgets, precision or whole-scan speed is claimed.

| Revision | Commit |
|---|---|
| Baseline | `049ff72e11f314a423bcee883dae5fe92ff80304` |
| Owned decode | `2a374be06f60584b900ebbca1cba5942c9db85b8` |

## Evidence

[Raw measurements](results/sarif-replay.jsonl) cover eight alternating AB/BA
pairs. Values are medians of the per-run values, with sample standard
deviations in parentheses on primary metrics. Latencies are nearest-rank.

| Measure | Baseline | Owned decode | Change |
|---|---:|---:|---:|
| Runs/s | 15,904 (3,460) | 48,368 (903) | +204.1% |
| P50 µs | 28.895 | 10.038 | −65.3% |
| P95 µs | 71.212 | 23.429 | −67.1% |
| P99 µs | 1,047.902 (256.917) | 275.658 (2.553) | −73.7% |
| P99.9 µs | 5,493.435 | 1,470.069 | −73.2% |
| Max µs | 8,522.001 | 3,868.539 | −54.6% |
| CPU µs/run | 62.888 | 20.681 | −67.1% |
| Peak Python allocations, one profile pass | 6,131,510 B | 6,124,728 B | −0.1% |

Throughput and P99 improved in all eight pairs (exact two-sided sign test
p = 0.0078 each). One baseline trial fell to 7,472 runs/s on the shared
host and is included. Even the highest baseline rate was 16,166 runs/s.
Process high-water RSS (44,284 KiB) spans the entire driver, including output
verification and both revisions, so it cannot distinguish the two arms.

## Bottleneck and trade-off

A separate pass timed top-level JSON decoding and recursive copying. The
baseline spent 21.57 ms of 32.63 ms copying nested objects (66.1%) and
8.38 ms decoding JSON (25.7%). Together they accounted for 91.8% of the
profiled wall time. The old path deep-copied every artifact and code flow
right after decoding a private JSON string. The hypothesis was that transferring
ownership of that fresh tree to the existing validator could remove the entire
copy without dropping any checks.

`decode_sarif` now owns the newly allocated tree and invokes the same
enrichment logic. Callers who supply a document to `enrich_sarif` retain
the original full copy isolation. The private helper must only take ownership
when the caller has no other references. Keeping that boundary explicit also
avoids returning partially modified state on a validation error. The new
profile spent 0 ms copying and 8.78 ms of 10.24 ms (85.7%) decoding. With
that decoder unchanged even eliminating all other work would cap the remaining
gain at about 1.17× on this pass. A separate tracemalloc replay shows little
peak memory change because both arms retain the same enriched reports.

## Reproduce

Use a full clone with Git and Python 3.12 or newer. Measured on CPU 24
(E-core) of an Intel Core i9-13900K under Ubuntu 26.04.1 LTS,
Linux 7.0.0-48-generic, CPython 3.14.4 with default interpreter and GC
settings. Pick an allowed CPU on other hosts.

```bash
python3 scripts/replay_sarif.py --cpu 24 --candidate 2a374be06f60584b900ebbca1cba5942c9db85b8 > replay.jsonl
```

The script reads the three checked-in real project reports and the first
synthetic holdout report from the baseline revision. It separates the 466
real project runs and 48 holdout runs into 514 one-run documents (1,441,295
UTF-8 bytes), preserving their run-local indices. This replays archived
reports and does not invoke the native checker. Each trial shuffles with seed
831, warms up for one full pass, measures 16 passes (8,224 runs) balanced
across both stream modes with contract output on and off, then cools down
for a final pass. All returned results, nested flows and counts including
warmup and cooldown are serialized and compared by SHA-256 outside the timer.
All 16 trials matched, with 424 measured suppressions each. Latency arrays
in the JSONL are P50/P95/P99/P99.9/max in ns.

## Regression checks

All 294 Python tests and the five CTest suites passed in the pinned build
environment (Python 3.12.3, LLVM/Clang 23.1.3, CUDA 13.2, Release). These include
the native seed, lit, prescan, model and regression suites. New cases exercise
cross-run rule indices, nested isolation after mutation, malformed JSON and
missing metadata on otherwise suppressible warnings.

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
python3 -m compileall -q tool translate eval scripts tests probes
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_DIR=/opt/llvm-build/lib/cmake/llvm -DClang_DIR=/opt/llvm-build/lib/cmake/clang
cmake --build build -j2
ctest --test-dir build --output-on-failure
```
