# Compile commands for the six fixed bugs

Labels and source revisions were frozen in `e5c19e3`. Both revisions
use the same [commands](commands.json). No source files were edited.
The syntax check with Clang 23.1.3, CUDA 13.2 and GCC 13 headers used

```sh
cases=docs/evidence/fp-budget-xtu/heldout
python3 scripts/run_real_bugs.py --tool syntax --clones "$CLONES" \
  --cases "$cases/cases.json" --commands "$cases/commands.json" --out syntax.json
```

| Case | Parent / fix exit | Syntax setup |
| --- | --- | --- |
| ldpc-shifts | 0 / 0 | The unmodified TU alone fails twice per revision on conflicting C and C++ linkage of the same external shared array. Preinclude [one prior declaration](generated/ldpc/ldpc_linkage.cuh) for host parsing. This can affect device name resolution. |
| jhq-topk-offset | 0 / 0 | CUDA 13.2's CCCL fails on deduction guides. Use the RMM build's CCCL headers as on cuCollections. |
| logestix-conversion | 0 / 0 | Compile the existing test TU with the project's pinned Catch2 and Arrow headers. Generate the two config headers from templates. One compiler warning on the fix outside the labelled file. |
| dgpp-prefill-views | 0 / 0 | C++20 with the source and toolkit include paths. |
| ple-history-read | 0 / 0 | C++20 with the project's source, public and vendored headers. |
| resident-weight-upcast | 0 / 0 | Same setup as the history case. |

These checks only establish that the frontend accepted the commands.
There are no generated checker summaries, relaxed device annotations or
case-specific transfer models in this set. A host TU may parse even if its
backend is opaque or the checker never reaches a labelled header function.
