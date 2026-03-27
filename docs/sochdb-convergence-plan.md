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

Several SochDB server surfaces are not strong implementation targets:

- the gRPC context server is mostly placeholder formatting and simple character-count budgeting
- the graph server is in-memory only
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
- optional later `finch-server` or `finch-mcp`: network wrappers around the local runtime

The key rule is that `finch-db` stays the database engine. Agent orchestration lives above it.

## Feature Mapping

## Immediate Engine Constraint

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

### 4. Hybrid Retrieval

Finch already has vector retrieval and result fusion primitives. The missing retrieval piece is keyword/BM25 support plus a first-class hybrid query API.

Deliverables:

- text index for keyword retrieval
- hybrid query request type
- fusion of vector + keyword candidates
- explain/debug output for ranking decisions

### 5. Local Agent Runtime

Build an optional local runtime with:

- tool registration
- tool dispatch
- capability matching
- per-session budget tracking
- audit logging
- trace/tool-call recording into Finch memory collections

This should stay local first. Do not begin with gRPC.

### 6. Graph Overlay

Graph memory should come after the base memory/context layer.

Suggested model:

- graph nodes and edges stored as normal Finch records
- temporal edges as explicit edge rows with timestamps
- traversal/query helpers layered above storage

Avoid building a separate in-memory graph service first.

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

### Phase 3: Local Runtime MVP

Deliverables:

- `finch-agent` crate
- tool registry
- tool dispatcher
- session-bound runtime context
- audit + trace integration with `finch-memory`

Exit criteria:

- a local agent loop can use Finch as its persistent runtime substrate

### Phase 4: Hybrid Retrieval

Deliverables:

- keyword/BM25 retrieval
- hybrid query API
- fused ranking over vector + keyword hits

Exit criteria:

- Finch can power memory/document retrieval beyond pure vectors

### Phase 5: Graph Memory

Deliverables:

- node/edge schema
- graph query helpers
- temporal relationship support

Exit criteria:

- Finch can represent and traverse durable graph-shaped memory

### Phase 6: Optional Server Surfaces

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
4. local runtime
5. hybrid retrieval improvements
6. graph overlay
7. server wrappers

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
