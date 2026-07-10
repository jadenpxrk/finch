# Finch Memory State Substrate Plan

Date: 2026-07-08

## Implementation Status - 2026-07-10

The end-to-end architecture is now implemented in the real memory path:

- MEME cases from one episode share one persistent store and are replayed once
  through before/after checkpoints.
- `StateMutationBatch` performs provenance validation, entity/alias indexing,
  claim/rule/correction writes, bounded dependency propagation, and one
  affected-slot projection update.
- state, slot, and dependency trace records carry independent valid-time and
  transaction-time boundaries and retain superseded revisions.
- `memory_entity_aliases` is a dedicated indexed, provenance-backed registry;
  ambiguous Unicode aliases fail closed and lookups are not capped by the old
  1,024-entity scan.
- rules are queryable by canonical trigger and target slots; write-time and
  read-time propagation no longer scan every rule.
- structured corrections target canonical slots, start tombstone/unsupported
  validity at correction effective time, and propagate upstream deletion into
  explicit dependent invalidation.
- answer-ready projection and public JSON/Node/Python APIs expose structured
  support state and source claim/span IDs. Reader responses must return a
  matching support contract; Finch does not inspect or rewrite answer text.
- extraction uses two `gpt-4.1-mini` passes over the same visible events: a
  primary extraction and a provenance-safe missing-record audit. Structural
  Unicode-safe deduplication merges the results without benchmark metadata.

Fixed-output multilingual A/B coverage proves that persistent replay retains an
earlier dependency rule and derives a later state while the former isolated
question path does not. Full official performance is recorded only in
`docs/finch-memory-benchmark-results.md` after the one final official run.

This is the active implementation plan for Finch Memory. The goal is a full
N71-style state-memory substrate, not another small benchmark tweak.

MEME is the external benchmark target because it exposes the failures this
architecture must solve: Cascade, Absence, Deletion, Aggregation, current state,
and unsupported-after-change. The implementation must remain product-general.
No MEME labels, question IDs, gold answers, rubrics, `entity_values`,
`evidence_session_indices`, task names, benchmark phrases, or answer values may
shape memory behavior.

## Current Best Official Baseline

- Overall `248/694 = 0.3573`
- Cascade `32/164`
- Absence `6/130`
- Deletion `32/100`
- Aggregation `6/100`
- Tracking `74/100`
- Exact Recall `98/100`
- Source: `target/bench-runs/meme-filler32k-entity-card-suppressed-artifact-20260708`
- Export: `target/bench-runs/meme-official-filler32k-entity-card-suppressed-vector-20260708`
- Judge: `target/bench-runs/meme-official-filler32k-entity-card-suppressed-vector-judge-20260708`
- Summary: `target/bench-runs/meme-official-filler32k-entity-card-suppressed-vector-judge-20260708/summary.json`

Treat `237/694` as historical. Treat `235/694` entity-card-unsuppressed as
rejected. The known regression risk in the current best is Deletion.

## Architecture Target

Finch Memory should be state-first:

```text
raw event log
-> claims and explicit rules with provenance
-> canonical entity/slot identity
-> durable current-state projection
-> dependency propagation and invalidation
-> compact state packets plus proof spans
-> reader
```

Raw spans are evidence. They are not current truth. Retrieval exists to expose
maintained state and supporting evidence, not to make the reader simulate state
updates from stale text.

## Required Features

### 1. Raw Event Log

Keep visible events immutable with event/session/source/timestamp provenance.
Never erase raw evidence when state changes. Corrections and tombstones change
current state, not history.

### 2. Canonical Entity Identity

Maintain entities with:

- canonical name;
- evidence-backed aliases;
- source claim/span IDs;
- active status;
- fail-closed ambiguity handling.

Aliases may only be created from visible evidence or explicit model extraction
over visible evidence. Do not add MEME-shaped alias lists.

### 3. Canonical Slot Identity

Claims and rules must resolve through the same canonical slot path:

```text
entity_key
slot_key
claim_kind
```

String normalization alone is not enough long-term. Add a product-general slot
registry when needed so `billing contact`, `invoice contact`, and similar
surface forms can converge only with evidence. Ambiguous slot merges must fail
closed.

### 4. Durable Current-State Projection

Current state must be queryable as first-class memory:

- current scalar slot;
- current set-valued slot;
- derived slot;
- tombstoned slot;
- unsupported slot;
- superseded historical values;
- provenance and valid time.

This projection belongs in `finch-memory` core APIs, not only in
`finch-memory-bench` runner glue.

### 5. Bi-Temporal Lifecycle

Track both:

- observed time: when Finch learned the fact;
- valid time: when the fact is or was true.

State updates should supersede prior active values for the same canonical
scalar slot. Tombstones and unsupported markers should prevent stale values from
being exposed as current while keeping raw history available.

### 6. Dependency Rules

Store explicit rules with provenance:

```text
trigger_slot
target_slot
action: derive_value | mark_unsupported
value_template or literal_value
valid window
source evidence
```

Rules must come from visible text. Do not infer hidden dependencies from world
knowledge.

### 7. Dependency Propagation

When an upstream slot changes:

- apply explicit `derive_value` rules and materialize derived current state;
- apply explicit `mark_unsupported` rules and invalidate dependent current
  state;
- propagate bounded multi-hop changes;
- stop cycles and duplicates;
- record trace/provenance.

The reader should normally see the resolved current/derived/unsupported state,
not a raw rule plus a stale fact plus a later change.

### 8. Set-Valued State

For list/aggregation memory, maintain answer-visible sets:

- add;
- remove/tombstone;
- re-add;
- current members;
- historical evidence.

Relationship and event claims must not collapse into one set unless their
semantics match.

### 9. Answer Surface

Pack compact state before proof spans:

```text
TombstoneState
UnsupportedState
DerivedState
CurrentState
SetState
EntityStateCard only when it adds non-duplicative state
StateRule
raw proof spans
historical spans
```

Entity cards are production-useful, but they must not duplicate sharper state
or displace tombstone/unsupported/current/set packets. The kept official best
uses same-subject EntityStateCard suppression.

### 10. Reader Contract

The reader prompt may state generic precedence:

- current/derived state beats stale raw history for current questions;
- tombstoned values are not current;
- unsupported state means Finch lacks a current supported value;
- raw evidence remains usable for historical questions.

Do not add deterministic answer-string validators, phrase detectors,
query-word routers, or post-reader rewrite helpers. If answers are stale, fix
the state surface and reader contract, not answer text after the fact.

## What Not To Do

- Do not add benchmark hardening as a substitute for memory behavior.
- Do not add runtime optimizations unless the user explicitly asks.
- Do not run official MEME after every small patch.
- Do not use local deterministic MEME diagnostics as performance evidence.
- Do not inspect gold/rubrics/judge traces to design fixes.
- Do not create phrase-based query intent routers.
- Do not add deterministic answer helpers or answer validators.
- Do not solve MEME with task-specific adapters.

## Implementation Order For A New Chat

Before changing files, write a one-paragraph implementation target:

```text
Mechanism:
Files likely touched:
Behavior expected to change:
Cheap product-shaped validation:
Why this is not hardening/activity theater:
```

If the mechanism is not one of canonical identity, durable state projection,
bi-temporal lifecycle, supersession/tombstone/unsupported semantics,
dependency propagation, set-valued state, state-first packing, or generic
reader contract behavior, stop. Do not do support work instead.

1. Inspect current `finch-memory` core APIs and `finch-memory-bench` runner.
2. Identify which state behavior still lives only in runner glue.
3. Move durable state projection, canonical entity/slot identity, and rule
   propagation toward core APIs.
4. Preserve the kept EntityStateCard suppression behavior.
5. Add product-shaped tests for state transitions, not MEME fixtures.
6. Run cheap artifact-only MEME shape checks before any official run.
7. Run official MEME only after artifact shape plausibly improves the current
   `248/694` baseline or addresses the known Deletion regression.

## Required Product-Shaped Tests

- scalar update supersedes stale current state;
- deletion tombstone suppresses stale current state;
- unsupported-after-change suppresses old dependent state;
- `derive_value` propagates one-hop and two-hop;
- dependency cycles terminate;
- set add/delete/re-add preserves current members and history;
- aliases merge only with evidence and fail closed on ambiguity;
- EntityStateCard does not duplicate sharper same-subject state;
- raw historical evidence remains available after current state;
- no reader/rerank/extractor request contains scorer-only fields.

## Official MEME Run Gate

Run full official MEME only when:

- product-shaped tests pass;
- request leakage checks pass;
- official export/model/protocol checks pass;
- artifact-only source comparison is sane;
- the change targets a real memory mechanism and plausibly moves the current
  `248/694` baseline.

Use:

- MEME `filler32k`, full 100 episodes;
- `text-embedding-3-small` imported embeddings;
- vector mode, `k=5`;
- `gpt-4.1-mini`;
- `official-unified-v1`;
- official MEME evaluator.
