# Finch Memory — API Contract v0 (2026-08-25)

Contract-first artifact: the frontend builds against a mock of this; the
backend implements it verbatim. Change this file first, both sides follow.

Auth: single bearer token (`Authorization: Bearer <token>`). One user, one
memory scope. All ids are opaque strings.

## POST /api/store
Accept a raw item; queue it; return immediately. Callers never judge
memorability — the pipeline does.
```ts
type StoreRequest = {
  source: "email" | "calendar" | "transcript" | "chat" | "note" | "pin";
  external_id: string;        // stable per source item; re-sends are idempotent
  occurred_at: string;        // ISO 8601 — event time, not upload time
  content: string;            // raw text (email body, transcript, ...)
  metadata?: Record<string, string>; // subject, attendees, thread_id, ...
  high_trust?: boolean;       // explicit user pin: never dropped as chatter
};
type StoreResponse = { item_id: string; status: "queued" | "duplicate" };
```

## POST /api/ask   (SSE stream)
```ts
type AskRequest = { question: string; as_of?: string /* ISO; time-travel */ };
// SSE events, in order:
// event: sources  data: { slots: SlotRef[] }        (before tokens)
// event: token    data: { text: string }            (repeated)
// event: done     data: { answer: string; disposition: "answer"|"refuse";
//                         latency_ms: { retrieval: number; picker: number };
//                         fast_path: boolean }
type SlotRef = { slot_id: string; subject: string; predicate: string };
```
`disposition: "refuse"` means the honest answer is "I don't know" — the UI
renders that state distinctly, never as an error.

## GET /api/slots?q=&limit=&cursor=
Inspector list. Returns current beliefs, newest-changed first.
```ts
type SlotSummary = {
  slot_id: string; subject: string; predicate: string;
  current_value: string | null;    // null when deleted/unsupported
  members: string[];               // set-valued slots (hobbies, ...)
  support: "supported" | "unsupported" | "deleted";
  version_count: number; last_changed_at: string;
};
type SlotsResponse = { slots: SlotSummary[]; next_cursor?: string };
```

## GET /api/slots/:id
Inspector detail: full history + provenance.
```ts
type SlotDetail = SlotSummary & {
  versions: Array<{
    value: string | null; kind: "current"|"derived"|"set"|"deleted"|"unsupported";
    valid_from: string; valid_to: string | null;
    evidence: Array<{ quote: string; source: string; occurred_at: string;
                      item_id: string }>;
  }>;
  dependencies: Array<{ direction: "affects"|"depends_on"; slot: SlotRef }>;
};
```

## DELETE /api/slots/:id  and  DELETE /api/items/:item_id
Hard delete (slot with all versions, or a source item and every claim derived
from it). Returns `{ deleted: true, removed_claims: number }`.

## GET /api/activity?limit=&cursor=
Ingestion feed for the Activity screen.
```ts
type ActivityRow = {
  item_id: string; source: string; occurred_at: string; ingested_at: string;
  status: "queued" | "processing" | "done" | "failed";
  kept_claims: number; dropped_claims: number; rules: number;
  escalated: boolean;            // routed to the strong model
  cost_usd: number | null;
};
```

## Mock server
`apps/memory-web/mock/` serves all endpoints from JSON fixtures (including a
canned SSE script for /ask). Fixtures model: a supported scalar slot, a
set-valued slot, a deleted slot, an unsupported-after-change slot, and a
refuse answer — the five states every screen must render.
