/** Shared request/response types. Mirrors docs/finch-memory-api-contract.md. */

export type StoreSource = "email" | "calendar" | "transcript" | "chat" | "note" | "pin";

export type StoreRequest = {
  source: StoreSource;
  external_id: string;
  occurred_at: string;
  content: string;
  metadata?: Record<string, string>;
  high_trust?: boolean;
};

export type StoreResponse = { item_id: string; status: "queued" | "duplicate" };

export type AskRequest = { question: string; as_of?: string };

export type SlotRef = { slot_id: string; subject: string; predicate: string };

export type AskSourcesEvent = { slots: SlotRef[] };
export type AskTokenEvent = { text: string };
export type AskDisposition = "answer" | "refuse";
export type AskDoneEvent = {
  answer: string;
  disposition: AskDisposition;
  latency_ms: { retrieval: number; picker: number };
  fast_path: boolean;
};

export type AskSseEvent =
  | { event: "sources"; data: AskSourcesEvent }
  | { event: "token"; data: AskTokenEvent }
  | { event: "done"; data: AskDoneEvent };

export type SlotSupport = "supported" | "unsupported" | "deleted";

export type SlotSummary = {
  slot_id: string;
  subject: string;
  predicate: string;
  current_value: string | null;
  members: string[];
  support: SlotSupport;
  version_count: number;
  last_changed_at: string;
};

export type SlotsResponse = { slots: SlotSummary[]; next_cursor?: string };

export type SlotVersionKind = "current" | "derived" | "set" | "deleted" | "unsupported";

export type SlotEvidence = {
  quote: string;
  source: string;
  occurred_at: string;
  item_id: string;
};

export type SlotVersion = {
  value: string | null;
  kind: SlotVersionKind;
  valid_from: string;
  valid_to: string | null;
  evidence: SlotEvidence[];
};

export type SlotDependency = { direction: "affects" | "depends_on"; slot: SlotRef };

export type SlotDetail = SlotSummary & {
  versions: SlotVersion[];
  dependencies: SlotDependency[];
};

export type DeleteResponse = { deleted: true; removed_claims: number };

export type ActivityStatus = "queued" | "processing" | "done" | "failed";

export type ActivityRow = {
  item_id: string;
  source: string;
  occurred_at: string;
  ingested_at: string;
  status: ActivityStatus;
  kept_claims: number;
  dropped_claims: number;
  rules: number;
  escalated: boolean;
  cost_usd: number | null;
};

export type ActivityResponse = { activity: ActivityRow[]; next_cursor?: string };

export type SuggestionsResponse = { suggestions: string[] };
