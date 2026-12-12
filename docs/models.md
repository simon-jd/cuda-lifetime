# Wrapper model format

`--model DIR` loads every `.json` file in that directory. Keep reports and other
JSON artifacts elsewhere: an invalid model file rejects the invocation instead
of partially trusting its effects. A file contains a versioned object with a
`models` array (a bare array is also accepted by the current loader).

```json
{
  "schemaVersion": 1,
  "models": [{
    "function": "project::wait_for_stream",
    "aliases": [],
    "effect": "sync_stream",
    "args": {"stream": 0},
    "assumption": true,
    "rationale": "The wrapper calls cudaStreamSynchronize on its first argument.",
    "doc": {
      "url": "https://example.org/project/source",
      "anchor": "wrapper-definition",
      "cudaVersion": "13.2.2"
    }
  }]
}
```

This is a format example; its URL is a placeholder, not evidence for a real
wrapper. Use the actual checked implementation and document the scope in which
its summary is valid. Function and alias names must be nonempty and unique
across the whole directory. Arguments are zero-based integer positions in the
call's explicit argument list, not including a C++ receiver. Wrong argument
counts produce an unmodeled call rather than inventing an argument value.

| Effect | Required argument keys | Optional keys used by the checker |
| --- | --- | --- |
| `enqueue_copy` | `stream`, and `dst` or `src` | `size` (bytes), `kind` (CUDA memcpy kind), `count` (entries of a batched copy); absence means the direction/extent may be unknown. A side that is not an argument (a receiver's member buffer) is left out. |
| `launch` | `stream` | Other call arguments are inspected as possible device operands. |
| `malloc_host`, `malloc_device` | `ptr` (output pointer) | None. |
| `host_register` | `ptr` | `size` (bytes); an unknown span does not certify unrelated storage. |
| `host_unregister`, `free_host`, `free_device` | `ptr` | None. |
| `malloc_async` | `ptr` (output pointer), `stream` | None. |
| `free_async` | `ptr`, `stream` | None. |
| `sync_device` | None | None. |
| `sync_stream` | `stream` | None. |
| `sync_event` | `event` | None. |
| `event_elapsed` | `start`, `end` | `ms` (output duration). Only a successful status proves completion of the two event captures. |
| `event_record` | `event`, `stream` | None. |
| `stream_wait_event` | `stream`, `event` | None. |
| `stream_create` | `ptr` (output handle) | `flags`; unknown flags cannot prove a blocking stream. |
| `event_create` | `ptr` (output handle) | `flags`; known DisableTiming events cannot produce a successful elapsed-time result. |
| `destroy` | None | Legal deferred stream/event destruction; does not establish host completion. |
| `copy` | `dst`, `src` | `size`, `kind`. A synchronous copy on the default stream: with host memory on either side it completes earlier default-stream work. |
| `memset`, `memset_async` | `ptr` (and `stream` for `memset_async`) | `size`. Synchronous only for pinned host memory. |
| `capture_begin`, `capture_end` | `stream` | `ptr` (output graph) for `capture_end`. Work queued on a capturing stream is recorded, not executed. |
| `graph_launch` | `stream` | Queues work with unknown buffers. |
| `classify_pointer` | `ptr` | A signed result below zero identifies host memory. A nonnegative result identifies device memory. `constants.host` can specify the exact negative sentinel. |
| `returns_device_pointer` | None | A pointer accessor returns device storage. Annotate its result after normal evaluation, preserving known allocation and alias information. |
| `address_only` | None | The function inspects a pointer value (for example its attributes) and never dereferences it; it is not reported as an opaque access. |

Two optional fields cover wrappers whose arguments are not the operands
themselves. `constants` fixes `kind`, `size` or `stream` to an integer, for a
wrapper that always passes `cudaMemcpyDefault` (4) or a fixed size.
`elements` lists arguments that are arrays whose first element is the
operand, as for `cudaMemcpyBatchAsync`; only that entry is modeled, and a
`count` other than one is recorded as a coverage gap.

The loader requires `aliases`, `args`, and a `doc` object with nonempty `url` and
`anchor` plus `cudaVersion: "13.2.2"`. It rejects unknown effects, missing
required arguments, non-integer/negative indices, duplicate names, malformed
JSON, invalid schema versions, and non-boolean assumption flags.

A classifier inspects the address without accessing the buffer. It constrains
the result for known allocations. For an unknown pointer it explores both
kinds and records the kind on each path, so later queries and default copies
can use it. A host result alone does not prove pinning. Such a buffer gets
`memoryKind: "host"` and contract-level warnings. The faiss classifier uses
`-1` as its host sentinel. Its device result can be any nonnegative ordinal.

The built-in `cudaPointerGetAttributes` model uses the CUDA return status
convention. On success it binds `attributes->type` to the CUDA 13.2 memory
type and constrains `attributes->device` for device memory. It leaves other
fields unknown. Managed memory does not imply a unique copy direction here.
If a registration has a symbolic extent or offset, a possible overlap
keeps the registered host path open. The query does not establish that a
later copy fits inside the registered range. A checked failure gives no
new classification and a query never retires work.

The built-in RAFT model treats `raft::resource::get_cuda_stream(res)` as
a lookup of the primary stream on that resources object. It constructs a
single-field `rmm::cuda_stream_view` with the same symbolic handle on each
lookup along the path, skipping the virtual registry. A lookup does not
complete work. `raft::resource::set_cuda_stream(res, view)` replaces that
handle. The checker forgets it when it cannot decode the new view or
when CSA invalidates the resource object. Separate resources can in
practice share a stream, but the checker needs a known common handle to
credit such a wait. It assumes the standard RAFT registry and no changes
through custom factories or other threads. See
[`resource_stream.cpp`](../tests/native/resource_stream.cpp).

Every external summary is recorded as a **user assumption**, even when a file
sets an assumption flag to false. When a wrapper body is available, CSA
analyzes the body. The `returns_device_pointer` annotation also applies to
an inlined accessor because it describes the returned storage only.
Models do not certify that opaque C++ stream or pointer wrappers can be decoded;
unrecoverable values remain in coverage telemetry. The shipped faiss/RMM models
are intentionally narrow; see [the support matrix](support-matrix.md).

Adding a model changes analysis semantics. Include all model files in a frozen
evaluation manifest, review its source rationale, and evaluate it on independent
development cases before a held-out run. Do not add a synchronization effect
merely to suppress a warning.

## Generated summaries

`cuda-lifetime-native FILE --summarize OUT.json -- FLAGS` parses one
translation unit and writes models for externally visible functions defined
in the main file. Each represents a single copy or ordering effect.
The summary is composed from the AST: CUDA calls, loaded models (pass
`--model` to build on summaries of other TUs) and the bodies of other
functions in the TU, following a parameter through casts, wrapper accessors
(`stream.value()`), its address and array elements. Copies are "may"
summaries. A copy on any path counts. A body that synchronizes anything
or whose copies forward different parameters gets no copy summary.
A call that never returns (declared `noreturn`, or every path throws) is
ignored, since its effects never precede the caller's code. Functions already modeled, and names defined more than
once in the TU (overloads), are left out. Each entry carries
`"generated": true`, the definition's file and line as its `doc`, and is
recorded as a user assumption like any other model.

Inside the analyzed TU, a body CSA declines to inline (a method of a
container class in a header, or a call over an inlining limit) is summarized
the same way at the call, and the summary is applied after CSA's
conservative evaluation; `assumptions` in the coverage report lists it as
`generated summary: NAME`.

### Limits on generated effects

The generator skips virtual methods and wrappers that call them. A
visible base implementation can wait on a stream even when the override
that runs at the call site does nothing. This restriction also applies
to forwarding calls between translation units.

Copy and ordering summaries read the caller's original handles. The
generator skips both effects if it sees a pointer or aggregate assignment,
an overloaded assignment operator, or stream or event creation in the
wrapper or a visible helper. For example, after `p->local = stream`, a
copy on `p->local` uses the replacement stream. Reading the old field
could suppress a warning after a wait on the wrong stream and produce
one after a wait on the right stream. The generator does not reconstruct
the replacement. This can leave a cross-file copy invisible, even when
the write is unrelated. Mutations through opaque callees can go undetected.

### Event operands

A record (`event_record`), stream wait (`stream_wait_event`) or host wait
(`sync_event`) must occur on every path returning normally. The generator
skips an event if it sees multiple event operations or other modeled work
in the same body. As with runtime models, the effect assumes success,
with zero indicating success for a wrapper that returns a CUDA status.
The generator skips copy and ordering effects for wrappers returning
`bool`. A wrapper can return true on success, which would invert the
modeled branches. With no visible body this can hide a pending copy.

A single stream or event query cannot prove completion. For queries made
directly or through a function parameter, the generator checks the branch
taken on `cudaErrorNotReady`. Every normal return from that branch must
pass the query again. A loop with an early exit on timeout fails this
check. See [the cross-TU cases](../tests/native/ordering_cross_tu.cpp) and
[the polling callback](../tests/native/interruptible_wait.cpp).

For `module->ready.mark(module->local)` where `mark` records its `raw`
field, the relevant part of the generated model is

```json
{
  "effect": "event_record",
  "args": {"event": 0, "stream": 0},
  "members": {"event": ["ready", "raw"], "stream": ["local"]}
}
```

A root may also be a key in `receiver`. The checker reads the fields from
the caller's store, so the same handle used directly and via a wrapper can
match. Equal field names on separate objects do not establish identity.
Missing definitions, inaccessible bindings or missing handles cannot
establish a wait. Unresolved event operands appear in `unmodeledCudaCalls`.
Only named fields are supported. In particular, a runtime array subscript
is outside the path format.

### Project pass

```sh
./cuda-lifetime analyze --project-summaries --compdb build-clang \
  --model models --sarif out.sarif --coverage coverage.json
```

Use one compilation database per project and configuration. The first
pass parses each command in isolation with the supplied models. It records
definitions, generated effects and standalone forwarding calls. The driver
merges unambiguous definitions and follows simple single-call wrappers of
event operations across files by Clang symbol identifier (USR), composing
their field paths. A caller can precede its helpers in the database. The
second pass analyzes each TU using this same merged directory. A generated
model applies only to the matching declaration when its body is unavailable.
Existing hand-written models take precedence.

The per-TU timeout applies separately to each pass. `projectSummaries` in
coverage identifies the merged directory under the run's logs, the status
of each first-pass command, conflicts and the number of generated models
loaded. Summary failures and timeouts leave coverage incomplete even when
the second pass succeeds. Independently analyzing a wait helper may also
leave its incoming event history unknown. See
[the three-TU example](../tests/native/project_events.cpp) and
[the member identity cases](../tests/native/event_cross_tu.cpp).
