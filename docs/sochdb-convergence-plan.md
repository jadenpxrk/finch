# Finch SochDB Convergence Plan

This document captures a pragmatic plan for giving Finch the useful parts of SochDB's agent/memory/context surface without turning Finch into a different product or importing AGPL code.

## Scope

The goal is not literal "SochDB parity." The goal is:

- keep Finch embedded-first and library-first
- preserve Finch's current vector DB architecture
- add agent-facing primitives that fit Finch naturally
- reimplement ideas cleanly inside Finch

## Hard Constraint

Finch and SochDB do not share a compatible license posture for code copying.

- Finch workspace license: Apache-2.0
- SochDB workspace license: AGPL-3.0-or-later

That means Finch should treat SochDB as a product and design reference, not as a code donor.

## Current SochDB Snapshot

Checked against the vendored SochDB tree at `08239d4`, matching `origin/main`.

Since the first pass, the SochDB plan has become more concrete in four areas:

- `sochdb-fusion`: a new crate for compositional query execution across attribute filters, vector search, graph traversal, and temporal predicates.
- `KnowledgeObject`: an object-centric memory model with content-addressed IDs, embedded edges, multi-space embeddings, bitemporal metadata, and provenance.
- Agent operations: graph overlay, policy hooks, and tool routing are now described as SDK-facing features instead of only server-side wrappers.
- Context query: the changelog now describes token budgeting, deduplication, provenance, priority-ordered selection, and `SIMILAR_TO` vector predicates.

Important maturity note:

- The fusion engine is still mostly an in-process architecture: the object store is in-memory today and the comments call out future ART/HNSW backends.
- The direction is useful for Finch, but it should be adopted as a staged architecture, not as an immediate implementation target.

## What Finch Already Has

Finch already provides a strong base:

- embedded, library-first database model
- dense, sparse, and binary vector query support
- SQL-ish scalar filtering
- WAL + manifest-based crash safety
- Python and Node bindings
- ranking fusion primitives such as RRF and weighted reducers

This makes Finch a good substrate for:

- context retrieval
- agent memory persistence
- local runtime state
- later hybrid retrieval

## What Is Actually Interesting In SochDB

The most reusable SochDB ideas are not its gRPC wrappers. The interesting parts are the concepts exposed across the query and client crates:

- token-budgeted context assembly
- session and tool-call aware agent context
- tool registry and routing primitives
- hybrid retrieval concepts
- memory-oriented schemas and summaries
- object-centric memory records with explicit identity, provenance, temporal metadata, and embeddings
- candidate-mask based fusion as a future query execution model

Several SochDB server surfaces are not strong implementation targets:

- the gRPC context server is mostly placeholder formatting and simple character-count budgeting
- the MCP server simulates tool execution instead of performing real dispatch

So the right move for Finch is to build a Finch-native runtime/memory layer, not to clone those servers.

## Product Direction

Finch should become:

1. an embedded vector DB
2. an optional memory/context layer
3. an optional local agent runtime
4. optionally later, a server wrapper

It should not become "server-first" or force agent concerns into low-level index/storage crates.

## Proposed Architecture

### Keep Existing Boundaries

- `finch-core`: index algorithms and ranking primitives
- `finch-storage`: forward storage and persistence helpers
- `finch-db`: collection/query/index lifecycle
- `finch-py` / `finch-node`: bindings

### Add New Layers

Recommended new layers:

- `finch-types`: shared agent/context/runtime data types
- `finch-memory`: persistence model for sessions, traces, tool calls, summaries, and memory records
- `finch-agent`: local runtime, tool registry, routing, and budget enforcement
- `finch-context`: token-budgeted context assembly on top of Finch retrieval and memory
- optional later `finch-fusion`: candidate-mask based composition across filters, vector hits, graph edges, and temporal predicates
- optional later `finch-server` or `finch-mcp`: network wrappers around the local runtime

The key rule is that `finch-db` stays the database engine. Agent orchestration lives above it.

## Feature Mapping

### Immediate Engine Constraint

Memory/runtime records are often scalar-first:

- sessions
- traces
- tool calls
- audit events

Finch originally treated "collection" as "vector dataset," so scalar-only memory collections were a blocker. The first engine adjustment for this plan is to allow scalar-only collection schemas so `finch-memory` can model operational state directly instead of smuggling fake embedding fields into every record type.

### 1. Agent Context

Add Finch-native types for:

- session IDs
- working directory / execution scope
- context variables
- permissions
- operation budgets
- tool definitions
- tool call history
- audit records

This is the lowest-risk first step because it creates shared language for later crates without changing the storage engine.

### 2. Memory Layer

Add persistent collections for:

- sessions
- traces / events
- tool calls
- summaries
- memory items

Suggested memory record categories:

- fact
- preference
- procedure
- episode
- summary

This should be built on Finch collections, not a separate storage subsystem.

The memory item model should now be closer to SochDB's Knowledge Object direction, but simplified for Finch:

- stable record ID
- kind
- content
- optional summary
- source/provenance fields
- valid time and system time fields
- optional embedding
- optional edge references stored separately at first

### 3. Context Builder

Add a Finch-native context builder that can assemble:

- system text
- user text
- recent history
- retrieved memory
- retrieved documents
- tool schemas
- tool call history

under a configurable token budget.

The first version does not need a new query language. A Rust builder API is enough.

### 4. Policy Hooks

Add policy primitives before general tool execution becomes broad.

Deliverables:

- before/after read/write/delete hook points for memory/runtime operations
- policy action enum: allow, deny, audit, modify
- audit record integration
- optional token/rate budget enforcement per session

This should start in `finch-agent` or `finch-memory`, not inside `finch-db`.

### 5. Tool Routing

Build local tool routing after policy/audit primitives exist.

Deliverables:

- tool registry
- capability/category matching
- local handler dispatch
- basic routing strategies: priority and least-loaded first
- tool-call records written into `finch-memory`

Remote dispatch can wait.

### 6. Hybrid Retrieval

Finch already has vector retrieval and result fusion primitives. The missing retrieval piece is keyword/BM25 support plus a first-class hybrid query API.

Deliverables:

- text index for keyword retrieval
- hybrid query request type
- fusion of vector + keyword candidates
- explain/debug output for ranking decisions

### 7. Local Agent Runtime

Build an optional local runtime with:

- tool registration
- tool dispatch
- capability matching
- per-session budget tracking
- audit logging
- trace/tool-call recording into Finch memory collections

This should stay local first. Do not begin with gRPC.

### 8. Graph Overlay

Graph memory should come after the base memory/context layer.

Suggested model:

- graph nodes and edges stored as normal Finch records
- temporal edges as explicit edge rows with timestamps
- traversal/query helpers layered above storage

Avoid building a separate in-memory graph service first.

### 9. Knowledge Fusion

SochDB's newer `sochdb-fusion` direction is valuable, but it is not the next Finch milestone.

Finch should reach for fusion only after:

- memory records are durable
- context building works
- graph edges are represented
- hybrid retrieval has a keyword side

The Finch version should use its existing query/filter/index machinery and introduce candidate masks only where they remove real cross-stage materialization.

## Phased Roadmap

### Phase 0: Foundations

Deliverables:

- design doc in repo
- shared agent/context/runtime types in `finch-types`
- explicit crate boundaries for future work

Exit criteria:

- all future agent/memory work can target stable shared types

### Phase 1: Memory Persistence MVP

Deliverables:

- `finch-memory` crate
- collection schemas for sessions, traces, tool calls, memory items
- read/write API for those records

Exit criteria:

- Finch can persist agent-relevant state locally in a structured way

### Phase 2: Context Builder MVP

Deliverables:

- builder-style context assembly API
- token estimation and budget allocation
- section prioritization and truncation policies
- support for recent history + vector-retrieved memories

Exit criteria:

- application code can ask Finch for a token-bounded prompt payload

### Phase 3: Policy And Tool Routing MVP

Deliverables:

- policy action model
- audit records
- tool registry
- local dispatch and route-result records

Exit criteria:

- tools can be registered and invoked with budget/audit/policy state persisted through `finch-memory`

### Phase 4: Local Runtime MVP

Deliverables:

- `finch-agent` crate
- tool registry
- tool dispatcher
- session-bound runtime context
- audit + trace integration with `finch-memory`

Exit criteria:

- a local agent loop can use Finch as its persistent runtime substrate

### Phase 5: Hybrid Retrieval

Deliverables:

- keyword/BM25 retrieval
- hybrid query API
- fused ranking over vector + keyword hits

Exit criteria:

- Finch can power memory/document retrieval beyond pure vectors

### Phase 6: Graph Memory

Deliverables:

- node/edge schema
- graph query helpers
- temporal relationship support

Exit criteria:

- Finch can represent and traverse durable graph-shaped memory

### Phase 7: Knowledge Fusion

Deliverables:

- object-centric memory record envelope
- temporal/provenance filters
- candidate-mask composition where it fits Finch's existing execution engine

Exit criteria:

- Finch can answer compositional memory queries without repeatedly materializing and re-filtering intermediate document sets

### Phase 8: Optional Server Surfaces

Deliverables:

- optional gRPC and/or MCP wrapper
- same runtime semantics as local mode

Exit criteria:

- server mode is a wrapper around stable local capabilities, not a separate implementation

## Recommended Immediate Build Order

If the goal is "agent runtime and stuff" as quickly as possible, the best order is:

1. shared types
2. memory persistence
3. context builder
4. policy hooks and audit
5. tool routing
6. local runtime
7. hybrid retrieval improvements
8. graph overlay
9. knowledge fusion
10. server wrappers

This order produces usable agent features early without blocking on full retrieval parity.

## What Not To Do

- do not copy SochDB source into Finch
- do not start with gRPC or MCP
- do not add agent orchestration code to `finch-core`
- do not build graph memory before sessions/traces/tool calls exist
- do not require network runtime initialization for embedded Finch users

## First Implementation Slice

The first concrete coding slice should establish the shared vocabulary Finch will use everywhere else:

- session identity
- agent context
- context values
- permissions
- operation budgets
- tool metadata
- tool-call records
- audit records

That work belongs in `finch-types` and should be dependency-light.

Once that lands, the next slice is `finch-memory` with persistent collections for sessions, traces, and tool calls.
