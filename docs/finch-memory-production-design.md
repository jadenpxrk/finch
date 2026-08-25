# Finch Memory — Production Design (decided 2026-08-25, build paused)

Decisions from the post-benchmark review with Jaehyeong.

## Shape
- **Server-hosted service.** Connectors must sync while the laptop is closed.
  No desktop app (only reason would be a native meeting notetaker — not now).
- **Web UI only** for humans: ask questions, and an inspector to browse /
  correct / delete what the system believes (trust + deletion obligations).
- **No MCP for now** — judged overhead without benefit for the single-user
  vision. Revisit only when third-party agents need to query the memory.

## API contract (three verbs)
- `memory.store(content, metadata)` — called by software, never by people.
  Accepts raw items (email, transcript, session, calendar event), queues them,
  returns immediately. The pipeline inside decides what is durable; callers
  never judge memorability. Explicit user pins are the same call, tagged
  high-trust so they are never dropped as chatter.
- `memory.ask(question)` — search → slot picker (fast path ~40% no-LLM) →
  packed state → answering model streams with sources.
- `memory.forget(target)` — hard delete, not just tombstone (personal data).

## Ingestion
- Ambient by default: connectors (Composio-class) push everything; zero user
  overhead. First sources: **email + calendar** (calendar is mostly
  structured — claims without LLM; reschedules are natural supersession),
  then meeting transcripts.
- Extraction = the routed pipeline validated on MEME: cheap model on all
  content, frontier escalation on the ~11% its own output flags as
  state-bearing.

## Evaluation in the real world (no gold answers)
Self-grading probes generated from held-out source items; staleness checks on
every calendar reschedule; refusal checks on never-ingested topics; dashboards
for grounded-answer rate, wrong-vs-refused, latency p50/p95, cost per
user-month.

## Latency posture
Store is ms; picker is the read bottleneck (2–8 s, or ~50 ms on the fast
path). Approved cheap wins if/when built: prompt-cache the catalog, cache
repeat questions, prune picker input. Distilled picker/extractor are later
fine-tune projects fed by logged traffic.

## Product feel (added after review — governs all UI briefs)
The magic moment is the first answer to something never explicitly told.
- Onboarding: one connect button, then watch memory form live in the
  Activity feed (plain-language "learned/discarded" lines, no spinners).
- After first ingest, suggest three questions it can definitely answer.
- Ask: sources appear instantly, answer streams; refusals are warm and
  honest, never error-shaped.
- Inspector reads as "what I know about you" belief cards with one-tap
  fix/forget; technical detail behind a toggle.
- Zero configuration. Settings = connections + delete-my-data, nothing else.
- Lovability metric: time from connect → first "how did it know that?"
  answer. Target < 5 minutes.
