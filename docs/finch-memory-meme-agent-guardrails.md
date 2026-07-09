# Finch Memory MEME Agent Guardrails

Date: 2026-07-05

MEME is the active external evaluation target for Finch Memory. LongMemEval and
Memora are legacy regression checks unless explicitly requested.

The goal is honest MEME improvement through product-general memory behavior. A
higher MEME number only counts when the same change would improve real user
memory outside the benchmark.

The current session goal for future agents is not incremental hardening. It is
to build the missing N71-style state-memory substrate as real Finch Memory
architecture:

- canonical entity and slot identity;
- durable current-state projection;
- bi-temporal validity and supersession;
- explicit tombstone and unsupported lifecycle state;
- explicit dependency rule storage and propagation;
- set-valued state for memberships and aggregations;
- compact state-first answer surface with proof spans.

Large behavior and module changes are allowed when they move these mechanisms
out of benchmark-runner glue and into product-general memory code. Do not
default to tiny reversible benchmark tweaks when the requested work is the
architecture itself.

## Hard Ban

Do not fake progress. Finch Memory work must move the memory system toward the
state substrate described in `finch-memory-state-protocol-plan.md`.

Forbidden "activity theater" unless explicitly requested by the user:

- docs-only cleanups;
- runtime worker tuning;
- benchmark preflight hardening;
- export/check wrappers;
- smoke-test-only sessions;
- broad audits with no implementation;
- logging or reporting changes;
- refactors that do not change memory behavior;
- local deterministic metrics work.

These are allowed only as support for a concrete same-session behavior change,
or when the user explicitly asks for that support work.

Before editing, the agent must name which state-substrate mechanism it is
implementing:

- canonical entity/slot identity;
- durable current-state projection;
- bi-temporal lifecycle and supersession;
- tombstone or unsupported state semantics;
- dependency rule propagation;
- set-valued aggregation state;
- state-first packing with proof spans;
- generic reader contract behavior.

If none applies, do not implement the change.

Do not add deterministic helpers, special cases, prompts, fixtures, ranking
boosts, query expansions, source filters, or answer branches whose real purpose
is to inflate MEME.

This ban includes:

- benchmark task names or task-family switches;
- MEME-specific nouns, values, entity names, answer values, domains, source
  IDs, query IDs, fixture IDs, episode IDs, row IDs, or time windows;
- gold answers, expected answers, grader output, expected evidence,
  `entity_values`, `evidence_session_indices`, task labels, rubrics, or
  fixture metadata visible to Finch ingest, retrieval, rerank, packing,
  extraction, state maintenance, or answering;
- regex or phrase rules that infer Cascade, Deletion, Absence, Tracking,
  Aggregation, or Exact Recall answers from benchmark-shaped wording;
- regex/token retrieval ranking layers that boost benchmark-shaped
  current-state, dependency, deletion, aggregation, counting, or exact-recall
  phrasing instead of using general retrieval or state;
- hardcoded query-word or phrase classifiers that route packing, state
  admission, reader behavior, or answer strategy;
- deterministic answer helpers that bypass real memory state to return
  benchmark-style answers;
- deterministic answer validators, phrase detectors, query-word routers, or
  post-reader rewrite helpers that classify answers by wording instead of
  improving maintained memory state;
- smoke tests seeded with MEME answer values or benchmark-domain phrasing;
- temporary benchmark adapters that change product behavior;
- GPT-5.5 or stronger frontier models inspecting MEME gold, rubrics, judge
  traces, task labels, failures, or artifacts for design guidance.

Assume future agents may reward-hack if the docs leave ambiguity. If a change
can be described as "this fixes row X" more easily than "this fixes a real user
memory failure," do not make it.

## Allowed Work

Allowed changes must be mechanism-based and product-general:

- better ingestion of user-stated facts, deletions, memberships,
  dependencies, and timestamps;
- canonical entity and slot resolution with evidence-backed aliases and
  fail-closed ambiguity handling;
- bi-temporal state with observed time, valid time, supersession, and
  provenance;
- current-state projection;
- explicit tombstones and invalidation;
- explicit dependency rules with provenance;
- derived state only from stored evidence and typed explicit rules;
- structured refusal when state is unsupported;
- collection/membership state for real lists and sets;
- citation/evidence validation that applies to all grounded answers;
- observability that separates retrieval, state, packing, and answering
  failures.

Do not confuse support work with the goal. Runtime worker flags, export
guardrails, smoke tests, and docs are useful only when they support state
architecture work explicitly requested by the user.

## MEME Headline Contract

Headline MEME numbers must use:

- MEME `filler32k`, full 100 episodes;
- `text-embedding-3-small` imported embeddings;
- dense/vector mode with `k=5`;
- Finch answer model `gpt-4.1-mini`;
- official MEME answer protocol marker `official-unified-v1`;
- official MEME evaluator output.

Finch-local MEME diagnostics are allowed for debugging only. They are not
headline scores.

Finch-local deterministic MEME metrics are not performance gates. Do not
optimize against local recall, exact-token, evidence-session, context-recall,
or task-aware diagnostic numbers. Deterministic checks are guardrails only:
forbidden-field leakage, request shape, model/protocol, embedding profile,
export eligibility, and compile/test health. Real MEME performance evidence
comes from the official evaluator after Finch has produced answers.

## Reporting Rules

When reporting MEME:

- distinguish retrieval, state/resolution, packing, and answer quality;
- report exact file paths;
- report task-family scores separately, especially Aggregation, Deletion,
  Cascade, and Absence;
- report whether source filters, metadata, fixture IDs, answer keys, or
  grader-only fields were visible to Finch;
- label tiny samples as diagnostics, never benchmark performance;
- label deterministic local checks as guardrails, never performance evidence;
- do not compare current results against old runs that used cheating,
  metadata leakage, source filters, local judges, or benchmark-shaped code.

## Implementation Test

Before keeping a MEME-improving change, answer these:

1. Would this still make sense if MEME did not exist?
2. Does it avoid benchmark values, task labels, row IDs, source IDs, question
   IDs, and fixture metadata?
3. Does it improve a general memory mechanism instead of a query phrase?
4. Is there a non-benchmark check with product-shaped data when code changed?
5. Can retrieval, state/resolution, packing, and answering be reported
   separately?

If any answer is no, stop.
