# Reproducing the static comparison

The [protocol](PROTOCOL.md) defines the scores. The preparation commands
below stop before path exploration of any workload. All paths in the shell
examples are variables. Run from the candidate checkout with Clang 23.1.3,
the CUDA 13.2 toolkit and GCC 13 host headers. Set `OUT` to an absolute
writable directory and `TARGETS` to the parent of the prepared `targets`
and `.deps` directories from [prepare_targets.py](../../../scripts/prepare_targets.py).
Use one toolchain for both binaries. Build the base from `c0e18ff`
with the same CMake Release configuration as the candidate. Point
`BASE_MODELS` at the base checkout's `models`, and `BASE` and `CANDIDATE`
at the two native executables.

## Prepare the projects

Use the [locked CCCL snapshot](../../compatibility-profile.md). Set
`CCCL_PROFILE` to the supplied template with just its `ccclRoot` updated
for that tree. Use fresh outputs when translating. Do not reuse a plain
translation from the target build.

```sh
E=docs/evidence/fp-budget-xtu
for p in cuda-samples faiss rmm
do
  profile="$CCCL_PROFILE"
  if test "$p" = rmm; then profile=profiles/host-headers.json; fi
  python3 -m tool.cli translate \
    --compdb "$TARGETS/targets/$p/build/compile_commands.json" \
    --out "$OUT/inputs/$p" --clang "$(command -v clang++)" \
    --cuda-path "$CUDA_HOME" --gcc-toolchain "$GCC_PREFIX" \
    --compatibility-profile "$profile" || exit 1
done
scan() {
  python3 "$E/scan.py" "$1" --root "$TARGETS" --inputs "$OUT/inputs" \
    --base "$BASE" --base-models "$BASE_MODELS" --candidate "$CANDIDATE" \
    --jobs 4 --out "$OUT/scan"
}
scan check
```

The check verifies profile locks and exact project and file order against
the archived CSV. It keeps three occurrences of
`Common/helper_multiprocess.cpp`. The [smoke test](check_scan.py) uses
only a repeated seed and an intentional compile error. Run it with
`--base "$BASE" --base-models "$BASE_MODELS" --candidate "$CANDIDATE"`.

## Prepare the fixed bugs

Use local Git clones named by repository basename under `CLONES` as in
[run_real_bugs.py](../../../scripts/run_real_bugs.py). Include the
repositories in every `cases.json` and the dependencies in each
`commands.json` under `corpus/real-bugs*` and [heldout](heldout/README.md).
Use a directory with the RMM build at `targets/rmm/build` and the
cuCollections archive unpacked at
`.deps/cuCollections-e348af6e42c5c4e3c2f8a214393bb90e811387f8` as
`HEADER_ROOT`. The archive SHA256 is
`9788ab68e7eac2d322cecce18f67da97483ba85b409d92e6473a5809e31d816e`.
Supply GoogleTest 1.17 headers for development tests. Use the default
CUDA toolkit and GCC paths of the real-bug driver.

```sh
fixed_set() {
  CPLUS_INCLUDE_PATH="$GTEST_INCLUDE" python3 "$E/fixed.py" "$1" \
    --clones "$CLONES" --native "$CANDIDATE" --header-root "$HEADER_ROOT" \
    --out "$OUT/fixed"
}
fixed_set check
```

The check resolves worktrees, verifies development dependencies against
the archived 0.6.0 records, applies the temporary header overlays and
reads the diffs. It invokes no analyzer. The archive files are
`results-0.6.0.json` in the first two development directories and
`results.json` in `results/real-bugs-heldout-0.6.0`.

## Run after freezing all inputs

```sh
scan run
fixed_set dev
fixed_set heldout
```

Keep one output directory across interruptions. Each completed project's
summary pass and each individual analysis result is a checkpoint,
including failures. Four workers take one matched pair each. An
even zero-based index starts with the base and an odd index with the
candidate. Both sides use the same single-entry compilation database,
contract diagnostics enabled, with the same CPU affinity. Each invocation
has its own process and timeout. The summary stage is serial per project.
Raw logs, coverage, model files and SARIF remain under the scan directory.

The fixed-bug driver uses three workers, one case per process, with an
exclusive start marker per case. Resuming preserves successes, failures
and unfinished attempts. An unfinished pair without a valid result has
no hit. The six new pairs have no base run. Preserve `dev.json`,
`heldout.json` and the raw `case.json` and logs for each pair. For the
former holdout, compare the relaxed instant-ngp case separately with the
archived strict failures. Count a fix as silent only for a found pair
with a parsed fix and a true `fixSilent` field.

For the synthetic regression, use the existing seed evaluator on the
final build. Replay the old 48 development fixtures with a temporary
copy of the labels marked as development data. This never modifies
the original freeze or its first result.

```sh
python3 tests/run_seed.py --native "$CANDIDATE" --out "$OUT/seed"
python3 -c 'import json,sys; d=json.load(sys.stdin); d["split"]="dev"; json.dump(d,sys.stdout)' \
  < corpus/holdout/labels.json > "$OUT/replay.json"
python3 tests/run_seed.py --native "$CANDIDATE" --labels "$OUT/replay.json" --out "$OUT/replay"
```

Compare each `metrics.json` by case ID and status against the corresponding
`results/regression/{seed,holdout}-metrics.json`. Report all lost true
positives and retain failed integration or coverage checks.

## Export and triage

```sh
export_scan() {
  python3 "$E/scan.py" export --root "$TARGETS" --out "$OUT/scan" \
    --dest "$OUT/tables" "$@"
}
export_scan
cp -n "$OUT/tables/alerts.csv" "$OUT/tables/triage.csv"
# Review every path, then fill category and reason in triage.csv.
export_scan --triage "$OUT/tables/triage.csv"
```

Use the alert ID (build, command occurrence, result ordinal) to join
`flows.json` and inspect the corresponding raw SARIF and source.
The categories are `false-positive`, `informational`, `portability`,
`hazard` and `unresolved`. The second export requires each alert exactly
once, with unchanged location, rule, level and message. Keep
`units.csv`, the completed triage, flows and `summary.json`. Each
failed or missing invocation has a status and blank count fields. The
full totals sum parsed invocations on each side. The matched totals
restrict both sides to pairs that parsed twice. Divide total exhausted
roots by total roots for each project and for the pooled set. CSA's work
remaining flag includes aborted blocks and loop limits as well as the node
limit. A TU timeout has no measured root counts.
