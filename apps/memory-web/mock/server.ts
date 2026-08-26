import { readFileSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

import type {
  ActivityResponse,
  AskDoneEvent,
  AskRequest,
  AskSourcesEvent,
  DeleteResponse,
  SlotDetail,
  SlotRef,
  SlotsResponse,
  StoreRequest,
  StoreResponse,
  SuggestionsResponse,
} from "../src/api/types.ts";

const fixturesDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures");

function loadJson<T>(name: string): T {
  return JSON.parse(readFileSync(path.join(fixturesDir, name), "utf8")) as T;
}

type AskScript = {
  id: string;
  keywords?: string[];
  disposition: AskDoneEvent["disposition"];
  answer: string;
  slots: SlotRef[];
  fast_path: boolean;
  latency_ms: AskDoneEvent["latency_ms"];
};

type AskScriptsFile = {
  scripts: AskScript[];
  fallback: AskScript;
};

const TOKEN_INTERVAL_MS = 1000 / 30;

const slotsState: SlotsResponse = loadJson("slots.json");
const slotDetails = new Map<string, SlotDetail>(
  Object.entries(loadJson<Record<string, SlotDetail>>("slot-details.json")),
);
const activityState: ActivityResponse = loadJson("activity.json");
const suggestions: SuggestionsResponse = loadJson("suggestions.json");
const askScripts: AskScriptsFile = loadJson("ask-scripts.json");
const storedExternalIds = new Set<string>();

function json(res: ServerResponse, status: number, body: unknown) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json");
  res.end(JSON.stringify(body));
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer | string) => {
      chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

function parseBody<T>(raw: string): T {
  if (!raw.trim()) {
    throw new Error("empty body");
  }
  return JSON.parse(raw) as T;
}

function tokenize(text: string): string[] {
  if (!text) return [];
  return text.match(/\S+\s*/g) ?? [text];
}

function pickScript(question: string): AskScript {
  const q = question.toLowerCase();
  for (const script of askScripts.scripts) {
    if (script.keywords?.some((keyword) => q.includes(keyword))) {
      return script;
    }
  }
  return askScripts.fallback;
}

function abortError(): Error {
  const error = new Error("aborted");
  error.name = "AbortError";
  return error;
}

function delay(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(abortError());
      return;
    }
    const timer = setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(abortError());
      },
      { once: true },
    );
  });
}

function writeSse(res: ServerResponse, event: string, data: unknown) {
  res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

async function handleAsk(req: IncomingMessage, res: ServerResponse) {
  const body = parseBody<AskRequest>(await readBody(req));
  const script = pickScript(body.question ?? "");
  const abort = new AbortController();
  req.on("close", () => abort.abort());

  res.writeHead(200, {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no",
  });

  const sources: AskSourcesEvent = { slots: script.slots };
  writeSse(res, "sources", sources);

  try {
    for (const token of tokenize(script.answer)) {
      await delay(TOKEN_INTERVAL_MS, abort.signal);
      writeSse(res, "token", { text: token });
    }
  } catch {
    res.end();
    return;
  }

  const done: AskDoneEvent = {
    answer: script.answer,
    disposition: script.disposition,
    latency_ms: script.latency_ms,
    fast_path: script.fast_path,
  };
  writeSse(res, "done", done);
  res.end();
}

function handleSlotsList(url: URL) {
  const q = (url.searchParams.get("q") ?? "").trim().toLowerCase();
  const limit = Number(url.searchParams.get("limit") ?? "50");
  const cursor = url.searchParams.get("cursor");
  let slots = slotsState.slots;
  if (q) {
    slots = slots.filter((slot) =>
      [slot.subject, slot.predicate, slot.current_value ?? "", ...slot.members]
        .join(" ")
        .toLowerCase()
        .includes(q),
    );
  }
  const start = cursor ? slots.findIndex((slot) => slot.slot_id === cursor) + 1 : 0;
  const page = slots.slice(Math.max(0, start), Math.max(0, start) + (Number.isFinite(limit) ? limit : 50));
  const last = page.at(-1);
  const next = last && slots.indexOf(last) < slots.length - 1 ? last.slot_id : undefined;
  const body: SlotsResponse = { slots: page };
  if (next) body.next_cursor = next;
  return body;
}

function handleActivity(url: URL) {
  const limit = Number(url.searchParams.get("limit") ?? "50");
  const cursor = url.searchParams.get("cursor");
  const rows = activityState.activity;
  const start = cursor ? rows.findIndex((row) => row.item_id === cursor) + 1 : 0;
  const page = rows.slice(Math.max(0, start), Math.max(0, start) + (Number.isFinite(limit) ? limit : 50));
  const last = page.at(-1);
  const next = last && rows.indexOf(last) < rows.length - 1 ? last.item_id : undefined;
  const body: ActivityResponse = { activity: page };
  if (next) body.next_cursor = next;
  return body;
}

function deleteSlot(id: string): DeleteResponse | null {
  const index = slotsState.slots.findIndex((slot) => slot.slot_id === id);
  if (index < 0) return null;
  const detail = slotDetails.get(id);
  const removed = detail?.versions.reduce((n, version) => n + version.evidence.length, 0) ?? 1;
  slotsState.slots.splice(index, 1);
  slotDetails.delete(id);
  return { deleted: true, removed_claims: removed };
}

function deleteItem(itemId: string): DeleteResponse | null {
  const activityIndex = activityState.activity.findIndex((row) => row.item_id === itemId);
  let removed = 0;
  for (const [slotId, detail] of slotDetails) {
    const remaining = detail.versions
      .map((version) => ({
        ...version,
        evidence: version.evidence.filter((ev) => ev.item_id !== itemId),
      }))
      .filter((version) => version.evidence.length > 0 || version.kind === "deleted");
    const before = detail.versions.reduce((n, version) => n + version.evidence.length, 0);
    const after = remaining.reduce((n, version) => n + version.evidence.length, 0);
    removed += before - after;
    if (remaining.length === 0) {
      slotDetails.delete(slotId);
      const slotIndex = slotsState.slots.findIndex((slot) => slot.slot_id === slotId);
      if (slotIndex >= 0) slotsState.slots.splice(slotIndex, 1);
    } else {
      slotDetails.set(slotId, { ...detail, versions: remaining });
    }
  }
  if (activityIndex >= 0) {
    activityState.activity.splice(activityIndex, 1);
  }
  if (activityIndex < 0 && removed === 0) return null;
  return { deleted: true, removed_claims: removed };
}

export async function handleMockRequest(req: IncomingMessage, res: ServerResponse) {
  const url = new URL(req.url ?? "/", "http://memory.local");
  const method = req.method ?? "GET";
  const pathname = url.pathname;

  if (method === "POST" && pathname === "/api/store") {
    const body = parseBody<StoreRequest>(await readBody(req));
    if (storedExternalIds.has(body.external_id)) {
      const response: StoreResponse = { item_id: `item_${body.external_id}`, status: "duplicate" };
      json(res, 200, response);
      return;
    }
    storedExternalIds.add(body.external_id);
    const item_id = `item_${body.external_id}`;
    activityState.activity.unshift({
      item_id,
      source: body.source,
      occurred_at: body.occurred_at,
      ingested_at: new Date().toISOString(),
      status: "queued",
      kept_claims: 0,
      dropped_claims: 0,
      rules: 0,
      escalated: false,
      cost_usd: null,
    });
    const response: StoreResponse = { item_id, status: "queued" };
    json(res, 200, response);
    return;
  }

  if (method === "POST" && pathname === "/api/ask") {
    await handleAsk(req, res);
    return;
  }

  if (method === "GET" && pathname === "/api/slots") {
    json(res, 200, handleSlotsList(url));
    return;
  }

  const slotMatch = pathname.match(/^\/api\/slots\/([^/]+)$/);
  if (slotMatch) {
    const id = decodeURIComponent(slotMatch[1]);
    if (method === "GET") {
      const detail = slotDetails.get(id);
      if (!detail) {
        json(res, 404, { error: "not_found" });
        return;
      }
      json(res, 200, detail);
      return;
    }
    if (method === "DELETE") {
      const result = deleteSlot(id);
      if (!result) {
        json(res, 404, { error: "not_found" });
        return;
      }
      json(res, 200, result);
      return;
    }
  }

  const itemMatch = pathname.match(/^\/api\/items\/([^/]+)$/);
  if (itemMatch && method === "DELETE") {
    const result = deleteItem(decodeURIComponent(itemMatch[1]));
    if (!result) {
      json(res, 404, { error: "not_found" });
      return;
    }
    json(res, 200, result);
    return;
  }

  if (method === "GET" && pathname === "/api/activity") {
    json(res, 200, handleActivity(url));
    return;
  }

  if (method === "GET" && pathname === "/api/suggestions") {
    json(res, 200, suggestions);
    return;
  }

  json(res, 404, { error: "not_found" });
}
