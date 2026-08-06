# Finch Memory State Substrate Plan

Date: 2026-07-08

## Implementation Status - 2026-07-17

The end-to-end architecture is now implemented in the real memory path:

- MEME cases from one episode share one persistent store and are replayed once
  through before/after checkpoints.
- `StateMutationBatch` performs provenance validation, entity/alias indexing,
  claim/rule/correction writes, bounded dependency propagation, and one
  boundary-local affected-slot projection pass.
- state, slot, and dependency trace records carry independent valid-time and
  transaction-time boundaries and retain superseded revisions.
- `memory_entity_aliases` is a dedicated indexed, provenance-backed registry;
  ambiguous Unicode aliases fail closed and lookups are not capped by the old
  1,024-entity scan.
- rules are queryable by canonical trigger and target slots; write-time and
  read-time propagation no longer scan every rule. Explicit rules whose
  endpoints are not known yet remain durable and bind after later claims or
  evidence-backed entity aliases establish those slots.
- structured corrections target canonical slots, start tombstone/unsupported
  validity at correction effective time, and propagate upstream deletion into
  explicit dependent invalidation.
- answer-ready projection and public JSON/Node/Python APIs expose structured
  support state and source claim/span IDs. Product callers can finalize a
  structured emission against the exact packed support surface: each claim is
  checked against its canonical slot, scoped source span, and verbatim quote;
  invalid claims are rejected with audit metadata, and an empty valid result
  fails closed with a machine-readable refusal reason. This validates
  structured claims rather than classifying answer text. The official MEME
  reader remains unchanged on `official-unified-v1`;
- extraction uses one capture-first `gpt-4.1-mini` pass. Explicit dependency
  rules retain source-language endpoint mentions and provenance even when no
  claim or canonical slot ID is available. Finch core, not a second LLM pass,
  persists independent trigger/target binding status and rebinds rules after
  claim, entity-alias, or slot-alias writes;
- mutation batches project every claim start/end and correction boundary;
  historical corrections load their actual target slots instead of relying on
  the latest batch snapshot. Dependency rules fire only on trigger versions
  later than the rule boundary; merely registering a rule does not fabricate a
  change event. Derived claims use the intersection of trigger and rule
  validity intervals;
- state candidates are scored before answer limits are applied, dependency
  traces remain active while their derived claims remain active, and canonical
  slot provenance is versioned at each valid-time boundary. Preferred-slot
  state reads and generic dependency-target reads use indexed canonical slot,
  entity, or normalized subject fields;
- crash recovery journals only touched primary keys and their before-images.
  It no longer snapshots or restores an entire memory scope for each event;
- query-state matching has a Unicode substring fallback for unsegmented
  scripts. It does not use translated or language-specific query phrases.
- answer-ready reads use explicit per-slot `current`, `timeline`, or `set`
  views selected from the canonical slot catalog. Current reads no longer
  receive history merely because a slot has multiple versions; timeline reads
  request it explicitly. The canonical slot binder sees evidence-backed entity
  and slot aliases, bounded temporal state, and dependency neighbors and fails
  closed when an alias is ambiguous;
- read-time dependency closure now fails closed when an exact dependency
  trigger disappears or loses supported value. It suppresses stale derived
  descendants across bounded multi-hop chains, projects unsupported target
  state with rule provenance, and permits restoration only from later
  independent evidence for that target slot.

The remaining production scaling gap is query-time candidate indexing when a
caller does not supply preferred canonical slot IDs. That fallback is complete
but scans visible state before relevance scoring; it must not be described as
the final large-tenant retrieval architecture. N71's exact extraction,
confidence, and resolution scoring are proprietary and are not claimed here.
The product finalization API is also deliberately separate from the fixed
official MEME reader protocol, so its validated-emission behavior has no
official benchmark score yet.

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

## Current Official Baselines

Overall and lifecycle standing result:

- Overall `271/694 = 0.3905`
- Cascade `49/164`
- Absence `13/130`
- Deletion `48/100`
- Aggregation `4/100`
- Tracking `59/100`
- Exact Recall `98/100`
- Source: `target/bench-runs/meme-filler32k-no-evidence-targets-cache-only-20260717`
- Export: `target/bench-runs/meme-official-filler32k-no-evidence-targets-vector-20260717`
- Judge: `target/bench-runs/meme-official-filler32k-no-evidence-targets-vector-judge-20260717`
- Summary: `target/bench-runs/meme-official-filler32k-no-evidence-targets-vector-judge-20260717/summary.json`

Cascade-best checkpoint:

- Overall `269/694 = 0.3876`
- Cascade `51/164`
- Absence `7/130`
- Deletion `46/100`
- Source: `target/bench-runs/meme-filler32k-read-time-conditional-closure-full-20260717`
- Judge: `target/bench-runs/meme-official-filler32k-read-time-conditional-closure-vector-judge-20260717`

Explicit no-evidence targets improved the prior checkpoint by two overall, six
on Absence, and two on Deletion, while losing two each on Cascade, Aggregation,
and Tracking. Keep both references: `271/694` is the standing overall/lifecycle
result, while `269/694` remains the Cascade-best checkpoint. The historical
`265/694` stale-admission run remains rejected because Cascade regressed to
`39/164`.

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

Every explicitly selected answer-target slot must appear exactly once in the
answer-ready support contract. A canonical slot with no current record is
rendered as `no_evidence`, using its registry-backed subject and predicate,
rather than disappearing and leaving historical raw text as the only visible
signal. `no_evidence` is not interchangeable with `unsupported` or `deleted`:
the latter require lifecycle or dependency evidence. A later direct assertion
restores the same slot through normal validity ordering.

The 2026-07-17 cache-only full-source gate confirmed this behavior on all 1,188
vector/4096 contexts: the 49 previously omitted selected targets became 49
explicit no-evidence packets, with no change to current, derived, unsupported,
tombstone, set, rule, raw-evidence, or truncation counts. This is source-shape
validation only; it is not an official score.

### 10. Reader Contract

The reader prompt may state generic precedence:

- current/derived state beats stale raw history for current questions;
- tombstoned values are not current;
- unsupported state means Finch lacks a current supported value;
- raw evidence remains usable for historical questions.

Do not add deterministic answer-string validators, phrase detectors,
query-word routers, or post-reader rewrite helpers. If answers are stale, fix
the state surface and reader contract, not answer text after the fact.

The generic reader may receive a structured support contract and return a
machine-readable `answer` or `refuse` disposition with evidence fields. This is
an output contract, not permission for the runner to classify phrases, repair
answers, strip claims, or change benchmark results after generation.

## What Not To Do

- Do not add benchmark hardening as a substitute for memory behavior.
- Do not add runtime optimizations unless the user explicitly asks.
- Do not run official MEME after every small patch.
- Do not use local deterministic MEME diagnostics as performance evidence.
- Do not inspect gold/rubrics/judge traces to design fixes.
- Do not create phrase-based query intent routers.
- Do not add semantic answer-text classifiers, phrase-based validators,
  deterministic answer helpers, or post-reader rewrites. Product APIs may and
  should validate structured slot IDs, evidence IDs, scope, and verbatim
  citations; never insert that product finalizer into the fixed official MEME
  reader/export path.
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
   `271/694` overall/lifecycle result or `269/694` Cascade-best checkpoint, or
   addresses a documented lifecycle gap.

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
  `271/694` overall/lifecycle result or `269/694` Cascade-best checkpoint.

Use:

- MEME `filler32k`, full 100 episodes;
- `text-embedding-3-small` imported embeddings;
- vector mode, `k=5`;
- `gpt-4.1-mini`;
- `official-unified-v1`;
- official MEME evaluator.
