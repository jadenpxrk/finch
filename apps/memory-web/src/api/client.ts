import type {
  ActivityResponse,
  AskRequest,
  AskSseEvent,
  DeleteResponse,
  SlotDetail,
  SlotsResponse,
  StoreRequest,
  StoreResponse,
  SuggestionsResponse,
} from "./types";

const AUTH = `Bearer ${import.meta.env.VITE_API_TOKEN ?? "local-dev"}`;
/** Empty (the default) keeps same-origin requests, which the dev server answers with the mock. */
const API_BASE = (import.meta.env.VITE_API_BASE ?? "").replace(/\/$/, "");

async function api(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", AUTH);
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!response.ok) {
    throw new Error(`${init.method ?? "GET"} ${path} failed (${response.status})`);
  }
  return response;
}

async function apiJson<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await api(path, init);
  return (await response.json()) as T;
}

export function fetchSuggestions(): Promise<SuggestionsResponse> {
  return apiJson("/api/suggestions");
}

export function fetchSlots(query?: { q?: string; limit?: number; cursor?: string }): Promise<SlotsResponse> {
  const params = new URLSearchParams();
  if (query?.q) params.set("q", query.q);
  if (query?.limit) params.set("limit", String(query.limit));
  if (query?.cursor) params.set("cursor", query.cursor);
  const suffix = params.size ? `?${params}` : "";
  return apiJson(`/api/slots${suffix}`);
}

export function fetchSlot(id: string): Promise<SlotDetail> {
  return apiJson(`/api/slots/${encodeURIComponent(id)}`);
}

export function fetchActivity(query?: { limit?: number; cursor?: string }): Promise<ActivityResponse> {
  const params = new URLSearchParams();
  if (query?.limit) params.set("limit", String(query.limit));
  if (query?.cursor) params.set("cursor", query.cursor);
  const suffix = params.size ? `?${params}` : "";
  return apiJson(`/api/activity${suffix}`);
}

export function storeItem(body: StoreRequest): Promise<StoreResponse> {
  return apiJson("/api/store", { method: "POST", body: JSON.stringify(body) });
}

export function deleteSlot(id: string): Promise<DeleteResponse> {
  return apiJson(`/api/slots/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export function deleteItem(id: string): Promise<DeleteResponse> {
  return apiJson(`/api/items/${encodeURIComponent(id)}`, { method: "DELETE" });
}

function parseSseBlock(block: string): AskSseEvent | null {
  let event = "";
  const dataLines: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
  }
  if (!event || dataLines.length === 0) return null;
  const data: unknown = JSON.parse(dataLines.join("\n"));
  if (event === "sources" || event === "token" || event === "done") {
    return { event, data } as AskSseEvent;
  }
  return null;
}

export async function* streamAsk(
  body: AskRequest,
  signal?: AbortSignal,
): AsyncGenerator<AskSseEvent> {
  const response = await api("/api/ask", {
    method: "POST",
    body: JSON.stringify(body),
    headers: { Accept: "text/event-stream" },
    signal,
  });
  if (!response.body) {
    throw new Error("ask stream missing body");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sep = buffer.indexOf("\n\n");
    while (sep !== -1) {
      const raw = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      const parsed = parseSseBlock(raw.replace(/\r/g, ""));
      if (parsed) yield parsed;
      sep = buffer.indexOf("\n\n");
    }
  }
}
