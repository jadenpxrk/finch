# Finch Memory External Research Notes

Date reviewed: 2026-07-06

Sources:

- https://n71.ai/research/
- Sho notes from `/Users/jaehyeongpark/Programming/sho/docs/external-research/n71-research-notes.md`
- Sho notes from `/Users/jaehyeongpark/Programming/sho/docs/external-research/n71-sentra-memory-research-notes.md`

Purpose: durable implementation guidance for Finch Memory. These notes are not
benchmark instructions and must not be used to add MEME-specific helpers.

## Core Lesson

N71 and Sentra both point at the same product-general answer: memory quality is
mostly a state-management problem, not a bigger-retrieval problem.

Post-2026-07-08 direction: stop treating N71 as a bag of small packing tricks.
Build the full state substrate. Runtime knobs, export guardrails, smoke tests,
and docs are support work only unless explicitly requested.

The useful direction for Finch is:

- immutable raw events;
- citable evidence spans;
- typed claims with provenance;
- resolver-owned current state;
- supersession and tombstones;
- unsupported-after-change refusal;
- explicit dependency rules from visible evidence;
- derived state only from stored evidence and explicit rules;
- set-valued membership/list state exposed to the answer surface;
- compact state packets with proof spans;
- reader refusal through maintained `UnsupportedState`, not answer-string
  validators or phrase detectors.

Do not copy vendor benchmark numbers as goals. Copy only the memory mechanisms
that would make a real user-memory system more truthful.

## N71 Takeaways

N71 frames context as infrastructure rather than search. Their public research
describes a five-layer stack:

1. raw events;
2. evidence chunks;
3. typed graph entities and relationships;
4. temporal state and lifecycle;
5. synthesis with evidence chains.

The most relevant MEME lessons:

- Cascade improves when dependent current values are resolved as state instead
  of left for the reader to infer from stale and current snippets.
- Absence requires explicit refusal when an upstream change leaves a dependent
  fact unsupported.
- Deletion requires tombstone-aware canonicalization so drifted re-mentions do
  not resurrect deleted facts.
- Aggregation fails when memberships exist only as relationships and are not
  visible to the answer surface as current set state.
- Field-name drift can destroy Cascade/Deletion if dependency rules update a
  slot the answer path no longer reads. Finch needs conservative canonical
  slots before complex dependency work.
- Entity summaries can hurt when they duplicate sharper state. The current
  best Finch run suppresses same-subject `EntityStateCard` whenever specific
  state is already packed.

## Sentra Takeaways

Sentra's public framing is also state-first:

- resolve meaning at ingestion;
- track when a fact became true and when it stopped being true;
- invalidate old facts instead of deleting history;
- make decisions, commitments, rationale, and actions first-class evidence;
- prefer write-time state maintenance over query-time guesswork.

For Finch, the practical version is not a graph rewrite. It is a small
event-sourced current-state layer on top of raw episodes and spans.

## Cheap Validation Without Paid MEME Runs

Do not replace official MEME with local deterministic performance metrics.
Cheap checks are only useful when they test product-general invariants.

Good no-paid checks:

- a non-benchmark smoke where a changed upstream fact derives a dependent
  current value from an explicit rule;
- a non-benchmark smoke where an upstream change without a rule produces
  `UnsupportedState` and a refusal-ready context;
- a non-benchmark smoke where delete/tombstone prevents stale current-state
  resurrection while preserving historical evidence;
- a non-benchmark smoke where add/remove/re-add membership produces the current
  set expected by an answer surface;
- a leakage check that extractor/rerank/reader requests contain no scoring
  fields;
- an export guard check that MEME headline output rejects hash-local
  embeddings, wrong answer model, wrong protocol, missing answers, or request
  leakage.

Bad no-paid checks:

- optimizing local MEME recall against `evidence_session_indices`;
- optimizing exact-token hits from `entity_values`, gold answers, or expected
  answers;
- using task labels to decide whether a change helped;
- treating tiny `--limit` MEME slices as performance evidence;
- adding benchmark-shaped regex, phrase, or query-expansion heuristics;
- adding deterministic answer validators or post-reader rewrite helpers.

The cheap loop is:

1. implement product-general state architecture, not standalone hardening;
2. prove the mechanism with one product-shaped smoke/test;
3. run leakage/model/export guardrails;
4. run official MEME only when the mechanism is likely worth paid scoring.

## Next Finch Direction

The current best official MEME result is `248/694 = 0.3573` from same-subject
`EntityStateCard` suppression. It improved overall, Cascade, Tracking,
Aggregation, and Exact Recall, but Deletion remains worse than the older
state-graph run.

Next product-general architecture work:

- move state behavior out of benchmark-runner glue and into `finch-memory`
  core APIs;
- implement durable canonical entity and slot identity;
- implement bi-temporal current-state projection with supersession,
  tombstones, unsupported state, and provenance;
- make explicit dependency propagation a core state-maintenance path;
- expose set-valued current state for aggregation/list questions;
- preserve the kept same-subject `EntityStateCard` suppression behavior;
- keep raw evidence in context beside state packets so Exact Recall and
  Tracking do not regress.

## Guardrail

If an idea can be described as "this fixes a MEME task" more easily than "this
fixes a real user memory failure," do not implement it.
