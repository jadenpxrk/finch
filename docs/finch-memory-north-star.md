# Finch Memory North Star

This document captures the current product and architecture direction for
`finch-memory`. It is not an implementation spec. It is the north star: what we
think the system should become, what we should avoid, and what assumptions still
need better evidence.

## One-Sentence Direction

`finch-memory` should be a durable agent-memory layer built on top of Finch,
not a fork of Finch and not a separate database engine.

The end state is:

```text
raw evidence
+ typed memory
+ current-state projection
+ supersession/tombstone/unsupported semantics
+ explicit rule and derived-state materialization
+ correction/provenance semantics
+ retrieval and packing over state packets plus raw evidence
```

The sharp recommendation is:

```text
Build event-sourced current-state memory first.
Build retrieval as a way to expose maintained state and evidence.
Do not build graph-first memory.
Do not build vector-only memory.
Do not chase old retrieval benchmarks ahead of MEME state semantics.
```

Current implementation mandate:

```text
Implement the full N71-style state substrate.
Do not spend more cycles on isolated benchmark hardening or tiny packing tweaks
unless they directly support that substrate.
Major architecture changes are in scope.
```

The target substrate includes:

- canonical entity and slot identity;
- evidence-backed aliases with fail-closed ambiguity;
- durable current-state projection;
- observed-time and valid-time lifecycle state;
- supersession, tombstones, and unsupported-after-change markers;
- explicit dependency rules with bounded propagation;
- set-valued state for aggregation/list memory;
- compact state packets plus source proof spans as the answer surface.

## Why This Exists

Finch is already a Rust-native durable vector database with collections,
schemas, WAL/manifest recovery, scalar fields, vector fields, filters, vector
indexes, and Python/Node bindings.

Agent memory should not distort those engine boundaries. The engine stays
boring and durable. `finch-memory` adds an opinionated product layer for
remembering, retrieving, correcting, and packing information for AI agents.

## Non-Goals

- Do not copy SochDB code.
- Do not make Finch a SochDB clone.
- Do not start with MCP, gRPC, or server-first design.
- Do not add a separate graph database.
- Do not make graph the canonical memory substrate.
- Do not let LLM extraction overwrite canonical evidence.
- Do not hardcode benchmark phrases, task labels, IDs, time windows, entities,
  or expected-answer structure.
- Do not add deterministic MEME helpers that would not belong in a production
  user-memory system.
- Do not add answer-string validators, phrase detectors, query-word routers, or
  post-reader rewrite helpers as substitutes for maintained memory state.
- Do not use GPT-5.5 or stronger frontier models to inspect MEME gold, rubrics,
  official judge traces, task labels, or failures for design guidance.
- Do not hide architecture work behind benchmark hardening, runtime knobs, or
  smoke-test scaffolding when the requested work is state-memory behavior.

SochDB is useful as product research. Its codebase is not the implementation
template, and its AGPL license makes code copying the wrong path anyway.

## Current Repo State

There is a tracked starter crate:

```text
crates/finch-memory
```

The active slice is centered on:

- `memory_episodes`;
- `memory_spans`;
- `memory_artifacts`;
- `memory_corrections`;
- `memory_claims` for explicit extracted/manual observations and derived state;
- `memory_profiles` for explicit materialized profile views only;
- `memory_entities` and `memory_edges` for explicit derived graph records.

Claim extraction is allowed only from visible events and must keep raw
provenance. Extractors may emit claims, corrections, and explicit dependency
rules; the runner may materialize bounded derived state from those explicit
rules. Automatic profile generation and graph extraction remain deferred product
behavior. Source evidence and correction semantics come before profiles or graph
traversal.

## Core Thesis

MEME is the current benchmark that best exposes the hard failures this layer
must solve: Cascade, Absence, Deletion, and Aggregation. The main bottleneck is
not raw recall. It is maintaining current state, supersession, dependency
propagation, and unsupported-after-change semantics before retrieval.
See [`finch-memory-external-research-notes.md`](finch-memory-external-research-notes.md)
for the N71/Sentra state-memory research notes that inform this direction.
See [`finch-memory-state-protocol-plan.md`](finch-memory-state-protocol-plan.md)
for the concrete resolver-owned state protocol implementation plan.

Other workloads still stress useful bottlenecks:

- exact recall needs lexical search;
- semantic recall needs embeddings;
- scattered multi-hop recall may need relationship expansion;
- stale/corrected facts need temporal validity and deterministic freshness;
- long agent trajectories need raw evidence and context packing;
- user preference memory needs explicit profile state and user controls.

So `finch-memory` should keep raw evidence, derive useful state objects, and
query across state/evidence pools. But the product direction is MEME-first:
state maintenance beats retrieval tuning until Cascade/Absence/Deletion are no
longer near floor.

## Permanent Primitives

These should exist forever if `finch-memory` becomes serious.

### Episode

Immutable raw evidence.

Examples:

- user message
- assistant message
- tool call
- tool result
- observation
- external document fragment
- action trace

Episodes are the ground truth. They make replay, re-indexing, debugging,
provenance, and correction possible.

### Span

A retrieval-friendly window derived from one or more episodes.

Spans are not canonical truth. They are an indexable view over evidence. They
should preserve adjacency so retrieval can pull neighboring context when the
answer is spread across turns.

### Claim

A typed statement extracted from evidence.

Claims are observations, not truth. They should carry:

- subject or anchor;
- predicate/field/relation;
- value;
- source episode/span IDs;
- created time;
- valid-from time;
- optional valid-to time;
- confidence;
- correction/supersession status.

Claims should never erase their source evidence.

### Profile Item

A materialized view of stable or semi-stable state about a user, project, app,
repo, environment, or agent.

Examples:

- user prefers concise answers;
- project uses Rust 2024;
- repo root is a specific path;
- deployment target is AWS;
- a user explicitly corrected their name.

Profile items should be typed, inspectable, editable, correction-aware, and
treated as stale unless generated after the relevant correction watermark.

### Artifact

Reusable operational memory.

Examples:

- summary;
- procedure;
- gotcha;
- plan;
- project note;
- reusable debugging heuristic;
- environment-specific instruction.

Artifacts are useful to agents but are not canonical truth unless backed by
provenance.

### Correction

Explicit memory mutation.

Examples:

- forget this;
- this is outdated;
- replace old fact with new fact;
- merge duplicate entities;
- restore a deleted memory.

Corrections must be first-class because memory systems fail hardest on stale
facts and selective forgetting.

### Entity

A derived anchor.

Examples:

- user;
- repo;
- service;
- package;
- file;
- project;
- organization.

Entities are useful, but they should usually be derived from claims and
episodes. They are not the center of the architecture.

### Edge

A derived relationship.

Examples:

- mentions;
- depends_on;
- supersedes;
- resolved_by;
- caused_by;
- belongs_to;
- works_on.

Edges enable graph expansion, but they should not become a separate graph
database. Store them as ordinary Finch records and build graph helpers above
them.

## Canonical Storage Model

The likely Finch collections are:

```text
memory_episodes
memory_spans
memory_claims
memory_profiles
memory_artifacts
memory_corrections
memory_entities
memory_edges
```

The canonical store is Finch. `finch-memory` owns schemas, write APIs, retrieval
planning, context packing, and maintenance semantics.

## Indexing Model

The expected indexes are:

- vector indexes on spans, claims, artifacts, and optionally entities;
- keyword/BM25 indexes on spans, claims, profiles, artifacts, and entities;
- scalar indexes on namespace, session, actor, kind, timestamps, validity
  windows, status, confidence, and correction state;
- optional adjacency indexes over `memory_edges`.

The biggest Finch engine gap for this product is first-class keyword/BM25
retrieval. Vector-only memory will fail on exact names, IDs, file paths, package
names, error messages, dates, UI labels, and code symbols.

## Write Pipeline

The write path should be two-stage.

### Stage 1: Append Raw Evidence

This should be cheap, synchronous, and durable.

```text
turn/tool/action/observation -> episode -> WAL-backed Finch collection
```

Do not block this path on LLM extraction.

### Stage 2: Distill Derived Memory

This can run asynchronously or at controlled checkpoints.

Derived outputs:

- spans/windows;
- candidate claims;
- profile updates;
- summaries/procedures/gotchas;
- optional entities;
- optional edges.

LLM work belongs here, and it should extract/classify rather than authoritatively
mutate canonical state.

## Retrieval Pipeline

The default retrieval pipeline should be hybrid and typed.

1. Classify the query lightly:
   - exact recall;
   - semantic recall;
   - current-state recall;
   - temporal recall;
   - procedure/gotcha recall;
   - multi-hop/relational recall.
2. Generate candidates from multiple pools:
   - spans;
   - claims;
   - profiles;
   - artifacts;
   - optionally entities/edges.
3. Use multiple signals:
   - vector search;
   - BM25/keyword search;
   - scalar/time filters;
   - optional graph expansion.
4. Fuse candidates.
5. Apply deterministic freshness/correction rules.
6. Rerank and complete evidence bundles.
7. Return memory hits with provenance.

Graph expansion should run only when the query is relational, multi-hop, or has
multiple anchors that need connecting.

## Freshness Rules

Do not ask the LLM to decide current truth when the database has better signals.

Default precedence should be deterministic:

1. explicit user correction wins;
2. tombstoned memories are excluded by default;
3. latest valid claim wins for current-state queries;
4. higher-confidence/provenance-backed claim wins when time is tied;
5. old evidence remains retrievable for historical queries.

Storage preservation and retrieval freshness are different. Old evidence should
not be physically erased unless policy or user deletion requires it.

## Context Packing

Agents do not only need search results. They need the right memories packed into
a limited prompt budget.

`build_context` should produce typed context bundles:

- current profile header;
- active task/session state;
- relevant claims;
- supporting evidence spans;
- relevant artifacts/procedures/gotchas;
- provenance and timestamps when useful.

Packing should prefer a few complete, diverse evidence bundles over many thin
fragments. Dedupe aggressively. Keep temporal order when time matters.

Potential output formats:

- Markdown;
- compact text;
- JSON for programmatic callers;
- later, a denser custom format if measurements show token savings matter.

## Public API Shape

The API should be small at first but shaped for the end state.

Rust/Python conceptually:

```python
memory.remember_episode(namespace, content, metadata=None)
memory.write_turns(namespace, turns, window=10, stride=4)
memory.search(namespace, query, k=10)
memory.build_context(namespace, query, token_budget=4000)
memory.correct(memory_id, correction)
```

Eventually:

```python
memory.claim(...)
memory.profile.set(...)
memory.profile.get(...)
memory.artifacts.add(...)
memory.edges.add(...)
memory.search(..., mode="current" | "historical" | "relational")
```

## Roadmap

### Phase 1: Reframe `finch-memory`

Replace or extend the current trace-focused schema with the permanent memory
primitives:

- episodes;
- spans;
- claims;
- profiles;
- artifacts;
- corrections;
- entities;
- edges.

No LLM pipeline yet. No server. No graph traversal engine.

### Phase 2: Durable Memory API

Add basic APIs for:

- creating/opening memory collections;
- appending episodes;
- writing turns with window/stride;
- storing precomputed embeddings;
- basic vector search over spans/artifacts.

This proves Finch can act as the durable memory substrate.

### Phase 3: Context Builder

Add `build_context` over existing stored records:

- token budget;
- simple ranking;
- dedupe;
- source/provenance output;
- Markdown/plain/JSON output.

### Phase 4: Keyword/BM25 Retrieval

Add the missing lexical side.

This is not optional for serious agent memory.

Deliverables:

- keyword/BM25 index or equivalent;
- candidate generation from lexical search;
- hybrid fusion with vector results;
- explain/debug output for ranking.

### Phase 5: Freshness And Corrections

Add:

- correction records;
- tombstones;
- supersession;
- valid-from/valid-to filtering;
- deterministic current-state resolution.

This is the line between a demo memory system and a useful one.

### Phase 6: Derived Entities And Edges

Add entities and edges as optional derived indexes.

Start with one-hop expansion. Avoid full graph-engine work until benchmarked
workloads show it helps.

Current extraction policy:

- automatic entity/edge extraction is disabled;
- only explicit caller-supplied entities and edges are stored;
- graph expansion is opt-in and must be compared against the hybrid baseline
  report before becoming part of default retrieval;
- extraction may be added only when it improves multi-hop, temporal, or
  alias-heavy fixtures without worsening exact-token or stale-memory metrics.

### Phase 7: Distillation Workers

Add optional background extraction:

- spans;
- claims;
- summaries;
- artifacts;
- entities;
- edges.

This is where LLM integration belongs. Keep raw evidence as the source of truth.

### Binding API Review Gate

Current Python and Node bindings expose the memory layer through JSON methods
only. That is intentional for now: the memory schema is still changing, and
typed bindings would freeze names, optional fields, timestamp conventions, and
return shapes too early.

Do not add rich typed Python/Node memory bindings until review approves:

- exact public names for episodes, spans, artifacts, corrections, claims,
  profiles, entities, edges, context, and eval reports;
- timestamp units and nullability conventions;
- whether bindings return dictionaries/objects or dedicated classes;
- error shape parity with existing Finch bindings;
- migration story for schema changes before `finch-memory` is stable.

Until then, the JSON facade is the supported integration surface for benchmark
scripts and early experiments.

### Phase 8: Evaluation Harness

MEME is the primary evaluation target for the current architecture work. Before
calling the memory layer serious, evaluate the full MEME `filler32k` 100-episode
setting with the official MEME evaluator, `text-embedding-3-small` embeddings,
vector `k=5`, and `gpt-4.1-mini` answer protocol. Finch-local MEME diagnostics
are useful for debugging only; they are not headline numbers.

The harness must make these failure modes visible:

- exact recall;
- current-state tracking;
- cascade propagation;
- unsupported-after-change abstention;
- deletion/tombstone behavior;
- aggregation over set-valued state;
- contradiction/correction handling;
- context-packing quality;
- latency and index growth.

Legacy public benchmarks can still catch broad regressions, but they should not
drive the product direction while MEME Cascade, Absence, Deletion, and
Aggregation remain weak:

- LongMemEval;
- LoCoMo;
- MemoryAgentBench;
- RULER-style retrieval;
- newer agent-trajectory memory benchmarks;
- freshness/forgetting benchmarks such as Memora-like tasks.

Also add Finch-owned synthetic suites for production memory semantics:

- user correction;
- latest-value wins;
- explicit dependency propagation;
- unsupported-after-change invalidation;
- path/package/error exact recall;
- deleted/tombstoned memory exclusion;
- historical query access to old facts.

### Phase 9: Optional Runtime/Server Surface

Only after local APIs work:

- MCP wrapper;
- gRPC/server wrapper;
- agent runtime helpers;
- tool trace ingestion.

Server mode should wrap the local semantics, not fork them.

## Assumptions We Are Making

These are current assumptions, not proven facts.

1. Hybrid retrieval will matter more than graph traversal for most early users.
2. BM25/keyword retrieval is required for serious agent memory.
3. Raw evidence should be retained even when summaries/claims are generated.
4. Claims should be durable derived observations; profiles should be
   materialized views; entities and edges should usually be derived indexes.
5. Graph expansion helps on multi-hop and relational workloads but should not be
   default for every query.
6. Deterministic freshness rules will beat LLM-only contradiction handling.
7. Context packing is a product feature, not just a helper function.
8. Finch should stay embedded/library-first.
9. `finch-memory` should be useful without requiring network services.
10. The current `finch-memory` schema should be reshaped rather than treated as
    final.

## Questions For Further Deep Research

These are the questions worth sending back to GPT Pro or answering with source
research.

### Evidence And Benchmarks

1. Which public memory benchmarks are actually credible right now?
2. Which benchmarks test retrieval quality separately from answer generation?
3. Which benchmarks test freshness, contradiction, correction, and forgetting?
4. What do LongMemEval, LoCoMo, MemoryAgentBench, RULER-style tests, and newer
   agent-trajectory benchmarks each fail to measure?
5. Are there production case studies showing graph memory outperforming hybrid
   retrieval in real agent workloads?

### Retrieval Architecture

6. What is the best default fusion strategy for memory retrieval: RRF, weighted
   sum, learned reranker, or query-type-specific routing?
7. Should BM25 generate candidates independently, or only boost vector results?
8. When should graph expansion run automatically?
9. How large should retrieval windows be for conversation memory?
10. How should neighboring spans be added without flooding context with
    duplicates?

### Memory Model

11. What is the right moment to activate claims as durable observations, and
    what measured failures justify first-class entities?
12. What should the minimal claim schema be?
13. How should confidence be represented without becoming fake precision?
14. What is the best model for user correction and restoration?
15. How should private/sensitive memories be marked and filtered?

### Write-Time Distillation

16. When should LLM extraction run: every turn, session end, idle time, or user
    triggered?
17. What extraction failures are most damaging?
18. Should extraction produce free-form text, typed JSON claims, or both?
19. How should repeated evidence promote into profile state?
20. How should contradictory evidence close validity windows?

### Context Packing

21. What context format works best across common LLMs: Markdown, JSON, XML-ish,
    compact text, or custom dense formats?
22. How much provenance should be exposed to the model versus kept for debugging?
23. Should packed context be sorted by relevance, time, type, or dependency
    order?
24. When should summaries replace raw spans in packed context?
25. How should context packing be evaluated independently?

### Product And API

26. What memory API do application developers actually want?
27. Should `finch-memory` be Rust-first, Python-first, or both from day one?
28. Should `finch-memory` expose low-level collections or hide them behind a
    high-level memory object?
29. How much should users be able to inspect and edit memory?
30. What is the smallest product that is honest enough not to become a demo toy?

## Current Recommendation

The next Finch-native step is to update `crates/finch-memory` around a smaller
active slice than the full end-state model.

Do this first:

1. Activate schemas/types for episodes, spans, corrections, artifacts,
   manually asserted claims, explicit profile views, and explicit derived graph
   records.
2. Defer extraction/generation policy.
3. Add shared scope, status, visibility, temporal, and provenance types.
4. Keep APIs minimal.
5. Use Finch collections as the only storage layer.
6. Do not add LLM extraction yet.
7. Do not add graph traversal yet.
8. Add tests that validate schemas and deterministic active-memory filters.

The active/deferred split is:

| Primitive | First slice | Canonical? | Notes |
| --- | --- | --- | --- |
| `episodes` | active | yes | Immutable source evidence. |
| `artifacts` | active | yes | External source object or pointer. |
| `corrections` | active | yes | Required before memory can be trusted. |
| `spans` | active | derived, durable | Retrieval unit; deterministic/rebuildable. |
| `claims` | manual API active | derived, durable | Explicit observations; extraction is deferred. |
| `profiles` | explicit API active | materialized view | Stale cache over claims/corrections; automatic generation is deferred. |
| `entities` | explicit API active | derived index | Identity/alias anchors; extraction is deferred. |
| `edges` | explicit API active | derived index | Graph index, not source truth; one-hop expansion only. |

Every record needs memory-scope fields from day one:

```text
memory_space_id
tenant_id
user_id
agent_id
project_id
thread_id
visibility
policy_tags
```

Without scope, memory becomes globally sticky and unsafe. Do not make graph
expansion central until benchmark evidence shows it beats the hybrid baseline.

## Implementation Checklist

Current foundation status:

- [x] Add north-star document for `finch-memory`.
- [x] Replace trace-focused crate stub with memory primitives.
- [x] Define shared scope, status, visibility, temporal, and provenance types.
- [x] Enforce memory-scope filtering in local and persisted retrieval paths.
- [x] Activate `episodes`, `spans`, `artifacts`, `corrections`, manual `claims`, explicit `profiles`, and explicit `entities`/`edges`.
- [x] Keep extraction/generation policy deferred.
- [x] Add Finch collection schemas for active primitives.
- [x] Add entity/edge schemas without extraction behavior.
- [x] Convert active records into Finch `Doc` rows.
- [x] Add deterministic `ingest_episode`.
- [x] Add deterministic `chunk_episode` behavior via `ChunkOptions`.
- [x] Add `add_correction`.
- [x] Add active span filtering by status and validity time.
- [x] Add local vector `search_spans` over provided embeddings.
- [x] Add deterministic correction projection over local span hits.
- [x] Add budgeted `build_context` over span hits.
- [x] Add typed context packing for active profiles, active claims, artifacts, and span evidence.
- [x] Include memory kind metadata in packed context output.
- [x] Add artifact text ingestion into deterministic retrieval spans.
- [x] Add a `MemoryStore` wrapper that creates/opens active Finch collections.
- [x] Persist episode/span/artifact/correction records through `finch-db`.
- [x] Query persisted spans through Finch vector search.
- [x] Apply deterministic correction projection over persisted span query results.
- [x] Apply persisted corrections in default span retrieval paths.
- [x] Use target-aware correction admission for default span retrieval.
- [x] Support selector-based correction admission for spans and current claims.
- [x] Respect correction effective time in span retrieval admission.
- [x] Add deterministic latest-claim projection for current-state claim scans.
- [x] Add Finch-backed term index and BM25-style keyword retrieval over spans.
- [x] Add hybrid RRF fusion over vector and keyword span hits.
- [x] Add hybrid ranking debug output for vector, keyword, and fused candidates.
- [x] Add one-shot hybrid search plus typed context assembly.
- [x] Filter claims and artifacts by query in one-shot memory context assembly.
- [x] Add neighboring-span evidence completion for retrieved span hits.
- [x] Add manual claims API.
- [x] Add explicit profile materialized-view API.
- [x] Add explicit entity/edge API with one-hop graph expansion.
- [x] Add depth-limited graph expansion/ranking over explicit edges.
- [x] Add retrieval metrics for measuring hybrid baselines before deeper graph work.
- [x] Add exact-token miss and stale-memory false-positive metrics to retrieval evaluation.
- [x] Make retrieval evaluation metrics JSON-serializable for benchmark reports.
- [x] Expose retrieval evaluation through the thin JSON facade for benchmark scripts.
- [x] Add a vector/keyword/hybrid baseline report helper for measured retrieval gates.
- [x] Add a Finch-backed LongMemEval/Memora benchmark runner with JSONL reporting.
- [x] Document benchmark commands, output fields, and reporting gates.
- [x] Make Rust request/response types serde-compatible for future bindings.
- [x] Add JSON facade methods for thin Python/Node memory bindings.
- [x] Add minimal Python/Node JSON memory bindings.
- [x] Expose active memory operations through Python/Node JSON bindings without locking in typed APIs.
- [x] Document the Python/Node typed binding API review gate.
- [x] Add reviewed minimal typed Python/Node memory facades over the JSON bindings.
- [x] Add focused unit tests for schemas, row conversion, ingestion, search, and context packing.
- [x] Add evaluation fixtures for exact literals, scope isolation, freshness, tombstones, and historical queries.
- [x] Compare vector, keyword, and hybrid baselines in the evaluation fixture.

Still intentionally open:

- [x] Add entity/edge extraction policy only after a measured hybrid baseline.
- [x] Add rich typed Python/Node memory bindings after API review.

Then build retrieval in this order:

```text
vector retrieval
keyword/BM25 retrieval
hybrid fusion
freshness filtering
context packing
optional graph expansion
```

That path copies the feature shape of serious memory systems without inheriting
their code, their hype, or their architectural bloat.
