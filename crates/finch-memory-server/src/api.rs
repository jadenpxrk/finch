//! HTTP surface: `docs/finch-memory-api-contract.md` plus the entity and ontology endpoints.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::Router;
use finch_memory::{
    ClaimRecord, DirectoryEntityInput, MemoryStore, Ontology, SpanRecord, StateRecord,
    StateRecordKind,
};
use finch_memory_bench::pipeline::{self, RawItem};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tenant::{item_id_for, ItemRecord, Tenant, Tenants};
use crate::time::{ms_to_iso, parse_iso_ms};

pub struct ApiError(StatusCode, String);

impl ApiError {
    fn bad(message: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, message.into())
    }
    fn not_found() -> Self {
        Self(StatusCode::NOT_FOUND, "not_found".to_string())
    }
    fn internal(message: impl std::fmt::Display) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, message.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, json_body(&json!({ "error": self.1 }))).into_response()
    }
}

type ApiResult = Result<Response, ApiError>;

fn json_body(value: &Value) -> Response {
    (
        [(header::CONTENT_TYPE, "application/json")],
        serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string()),
    )
        .into_response()
}

fn ok(value: Value) -> ApiResult {
    Ok(json_body(&value))
}

fn parse_json<T: for<'de> Deserialize<'de>>(body: &Bytes) -> Result<T, ApiError> {
    serde_json::from_slice(body).map_err(|err| ApiError::bad(format!("invalid body: {err}")))
}

/// Query decoding; axum's `query` feature is off (it pulls `serde_path_to_error`).
fn query_params(uri: &Uri) -> BTreeMap<String, String> {
    form_urlencoded::parse(uri.query().unwrap_or("").as_bytes())
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect()
}

/// Opening a tenant replays its queue journal and its store's mutation journal, so it runs on a
/// blocking thread rather than on the runtime.
async fn tenant_of(state: &Arc<Tenants>, headers: &HeaderMap) -> Result<Arc<Tenant>, ApiError> {
    let name = headers
        .get("x-finch-tenant")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or("default")
        .to_string();
    let state = state.clone();
    blocking(move || {
        state
            .get(&name)
            .map_err(|err| ApiError::bad(err.to_string()))
    })
    .await
}

async fn blocking<T, F>(work: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ApiError> + Send + 'static,
{
    tokio::task::spawn_blocking(work)
        .await
        .map_err(ApiError::internal)?
}

pub fn router(state: Arc<Tenants>) -> Router {
    let api = Router::new()
        .route("/api/store", post(store_item))
        .route("/api/ask", post(ask))
        .route("/api/slots", get(list_slots))
        .route("/api/slots/{id}", get(slot_detail).delete(forget_slot))
        .route("/api/items/{id}", delete(forget_item))
        .route("/api/activity", get(activity))
        .route("/api/suggestions", get(suggestions))
        .route("/api/entities/candidates", get(entity_candidates))
        .route("/api/entities/seed", post(seed_entities))
        .route("/api/entities/{id}/confirm", post(confirm_entity))
        .route("/api/entities/{from}/merge/{into}", post(merge_entities))
        .route("/api/ontology", get(read_ontology).put(write_ontology))
        .route_layer(axum::middleware::from_fn_with_state(
            state.clone(),
            authorize,
        ));
    Router::new()
        .route("/healthz", get(healthz))
        .merge(api)
        .layer(axum::middleware::from_fn(log_request))
        .layer(axum::middleware::from_fn_with_state(state.clone(), cors))
        .with_state(state)
}

/// The web app's dev server is a different origin, so every request it makes is preflighted.
async fn cors(
    State(state): State<Arc<Tenants>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let preflight = request.method() == axum::http::Method::OPTIONS;
    let mut response = if preflight {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(request).await
    };
    let headers = response.headers_mut();
    if let Ok(origin) = state.config.cors_origin.parse() {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
    }
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        header::HeaderValue::from_static("authorization, content-type, x-finch-tenant"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        header::HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"),
    );
    response
}

async fn log_request(request: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let tenant = request
        .headers()
        .get("x-finch-tenant")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("default")
        .to_string();
    let started = std::time::Instant::now();
    let response = next.run(request).await;
    tracing::info!(
        %method,
        path,
        tenant,
        status = response.status().as_u16(),
        latency_ms = started.elapsed().as_millis(),
        "request"
    );
    response
}

async fn authorize(
    State(state): State<Arc<Tenants>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let presented = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .unwrap_or("");
    if presented != state.config.token {
        return ApiError(StatusCode::UNAUTHORIZED, "unauthorized".to_string()).into_response();
    }
    next.run(request).await
}

async fn healthz(State(state): State<Arc<Tenants>>) -> ApiResult {
    let tenants = state
        .opened()
        .into_iter()
        .map(|tenant| json!({ "tenant": tenant.name, "queue_depth": tenant.queue_depth() }))
        .collect::<Vec<_>>();
    ok(json!({ "status": "ok", "workers": crate::workers_alive(), "tenants": tenants }))
}

#[derive(Debug, Deserialize)]
struct StoreRequest {
    source: String,
    external_id: String,
    occurred_at: String,
    content: String,
    #[serde(default)]
    metadata: BTreeMap<String, String>,
    #[serde(default)]
    high_trust: bool,
}

async fn store_item(
    State(state): State<Arc<Tenants>>,
    headers: HeaderMap,
    body: Bytes,
) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    let request: StoreRequest = parse_json(&body)?;
    if request.external_id.trim().is_empty() {
        return Err(ApiError::bad("external_id is required"));
    }
    if request.content.trim().is_empty() {
        return Err(ApiError::bad("content is required"));
    }
    let occurred_at_ms = parse_iso_ms(&request.occurred_at)
        .ok_or_else(|| ApiError::bad("occurred_at must be ISO 8601"))?;
    let item = RawItem {
        item_id: item_id_for(&request.source, &request.external_id),
        source: request.source,
        external_id: request.external_id,
        occurred_at_ms,
        content: request.content,
        metadata: request.metadata,
        high_trust: request.high_trust,
    };
    let (item_id, status) = tenant
        .enqueue(item, crate::now_ms())
        .map_err(ApiError::internal)?;
    ok(json!({ "item_id": item_id, "status": status }))
}

#[derive(Debug, Deserialize)]
struct AskRequest {
    question: String,
    #[serde(default)]
    as_of: Option<String>,
}

async fn ask(State(state): State<Arc<Tenants>>, headers: HeaderMap, body: Bytes) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    let request: AskRequest = parse_json(&body)?;
    if request.question.trim().is_empty() {
        return Err(ApiError::bad("question is required"));
    }
    let as_of_ms = match request.as_of.as_deref() {
        Some(value) => {
            Some(parse_iso_ms(value).ok_or_else(|| ApiError::bad("as_of must be ISO 8601"))?)
        }
        None => None,
    };
    let commands = state.config.commands.clone();
    let result = blocking(move || {
        pipeline::ask(
            &tenant.store,
            &pipeline::scope(),
            &request.question,
            as_of_ms,
            &commands,
            &tenant.options,
            &tenant.embeddings,
        )
        .map_err(|err| ApiError::internal(err))
    })
    .await?;

    let mut stream = String::new();
    let sources = json!({ "slots": result.slots });
    stream.push_str(&format!("event: sources\ndata: {sources}\n\n"));
    let token = json!({ "text": result.answer });
    stream.push_str(&format!("event: token\ndata: {token}\n\n"));
    let done = json!({
        "answer": result.answer,
        "disposition": result.disposition,
        "latency_ms": { "retrieval": result.latency_ms.retrieval, "picker": result.latency_ms.picker },
        "fast_path": result.fast_path,
    });
    stream.push_str(&format!("event: done\ndata: {done}\n\n"));
    Ok((
        [
            (header::CONTENT_TYPE, "text/event-stream; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache, no-transform"),
        ],
        Body::from(stream),
    )
        .into_response())
}

// ---------------------------------------------------------------------------------------------
// Inspector

struct SlotView {
    slot_id: String,
    subject: String,
    predicate: String,
    current_value: Option<String>,
    members: Vec<String>,
    support: &'static str,
    versions: Vec<Value>,
    version_count: usize,
    last_changed_ms: i64,
}

fn version_kind(kind: StateRecordKind) -> Option<&'static str> {
    match kind {
        StateRecordKind::Current => Some("current"),
        StateRecordKind::Derived => Some("derived"),
        StateRecordKind::Set => Some("set"),
        StateRecordKind::Tombstone => Some("deleted"),
        StateRecordKind::Unsupported => Some("unsupported"),
        StateRecordKind::Rule => None,
    }
}

struct Evidence {
    spans: HashMap<String, SpanRecord>,
    item_by_episode: HashMap<String, ItemRecord>,
}

impl Evidence {
    fn build(store: &MemoryStore, tenant: &Tenant) -> Result<Self, ApiError> {
        let spans = store
            .scan_spans(&pipeline::scope(), usize::MAX, None)
            .map_err(ApiError::internal)?
            .into_iter()
            .map(|span| (span.id.clone(), span))
            .collect();
        let mut item_by_episode = HashMap::new();
        for record in tenant.activity() {
            for episode_id in pipeline::episode_ids_for_item(&record.item) {
                item_by_episode.insert(episode_id, record.clone());
            }
        }
        Ok(Self {
            spans,
            item_by_episode,
        })
    }

    fn quotes(&self, span_ids: &[String]) -> Vec<Value> {
        let mut out = Vec::new();
        for span_id in span_ids {
            let Some(span) = self.spans.get(span_id) else {
                continue;
            };
            let item = self.item_by_episode.get(&span.source_id);
            out.push(json!({
                "quote": span.text,
                "source": item.map_or("unknown", |item| item.item.source.as_str()),
                "occurred_at": ms_to_iso(
                    item.map_or_else(
                        || span.valid_from_ms.unwrap_or(span.created_at_ms),
                        |item| item.item.occurred_at_ms,
                    ),
                ),
                "item_id": item.map_or("", |item| item.item.item_id.as_str()),
            }));
        }
        out
    }
}

fn slot_views(store: &MemoryStore, tenant: &Tenant) -> Result<Vec<SlotView>, ApiError> {
    let scope = pipeline::scope();
    let evidence = Evidence::build(store, tenant)?;
    let slots = store
        .scan_slots(&scope, usize::MAX, None)
        .map_err(ApiError::internal)?;
    let states = store
        .scan_state_records(&scope, usize::MAX, None)
        .map_err(ApiError::internal)?;
    let claims = store
        .scan_claims(&scope, usize::MAX, None)
        .map_err(ApiError::internal)?;

    let mut states_by_slot: BTreeMap<String, Vec<StateRecord>> = BTreeMap::new();
    for state in states {
        if let Some(slot_id) = state.slot_id.clone() {
            states_by_slot.entry(slot_id).or_default().push(state);
        }
    }
    let mut claims_by_slot: BTreeMap<String, Vec<ClaimRecord>> = BTreeMap::new();
    for claim in claims {
        if let Some(slot_id) = claim.slot_id.clone() {
            claims_by_slot.entry(slot_id).or_default().push(claim);
        }
    }

    let mut views = Vec::new();
    for slot in slots {
        let mut slot_states = states_by_slot.remove(&slot.id).unwrap_or_default();
        let mut slot_claims = claims_by_slot.remove(&slot.id).unwrap_or_default();
        if slot.slot_key != slot.id {
            slot_states.extend(states_by_slot.remove(&slot.slot_key).unwrap_or_default());
            slot_claims.extend(claims_by_slot.remove(&slot.slot_key).unwrap_or_default());
        }
        let covered = slot_states
            .iter()
            .flat_map(|state| state.claim_ids.iter().cloned())
            .collect::<BTreeSet<_>>();

        let mut versions = Vec::new();
        let mut last_changed_ms = slot.observed_at_ms;
        let mut current_value = None;
        let mut members = Vec::new();
        let mut support = "supported";
        for state in slot_states.iter() {
            let Some(kind) = version_kind(state.state_kind) else {
                continue;
            };
            match state.state_kind {
                StateRecordKind::Tombstone => support = "deleted",
                StateRecordKind::Unsupported if support == "supported" => support = "unsupported",
                StateRecordKind::Set => members.extend(state.members.iter().cloned()),
                StateRecordKind::Current | StateRecordKind::Derived => {
                    if current_value.is_none() {
                        current_value = state.object_value.clone();
                    }
                }
                _ => {}
            }
            let changed = state.valid_from_ms.unwrap_or(state.observed_at_ms);
            last_changed_ms = last_changed_ms.max(changed);
            versions.push(json!({
                "value": state.object_value,
                "kind": kind,
                "valid_from": ms_to_iso(changed),
                "valid_to": state.valid_to_ms.map(ms_to_iso),
                "evidence": evidence.quotes(&state.source_span_ids),
            }));
        }
        for claim in &slot_claims {
            if covered.contains(&claim.id) {
                continue;
            }
            let changed = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
            versions.push(json!({
                "value": claim.object_value,
                "kind": "current",
                "valid_from": ms_to_iso(changed),
                "valid_to": claim.valid_to_ms.map(ms_to_iso),
                "evidence": evidence.quotes(&claim.source_span_ids),
            }));
        }
        versions.sort_by(|a, b| b["valid_from"].as_str().cmp(&a["valid_from"].as_str()));
        if support != "supported" {
            current_value = None;
        }
        members.sort();
        members.dedup();
        views.push(SlotView {
            slot_id: slot.id.clone(),
            subject: slot
                .subject
                .clone()
                .unwrap_or_else(|| slot.subject_key.clone()),
            predicate: slot
                .predicate
                .clone()
                .unwrap_or_else(|| slot.predicate_key.clone()),
            current_value,
            members,
            support,
            version_count: versions.len(),
            versions,
            last_changed_ms,
        });
    }
    views.sort_by(|a, b| {
        b.last_changed_ms
            .cmp(&a.last_changed_ms)
            .then_with(|| a.slot_id.cmp(&b.slot_id))
    });
    Ok(views)
}

fn slot_summary(view: &SlotView) -> Value {
    json!({
        "slot_id": view.slot_id,
        "subject": view.subject,
        "predicate": view.predicate,
        "current_value": view.current_value,
        "members": view.members,
        "support": view.support,
        "version_count": view.version_count,
        "last_changed_at": ms_to_iso(view.last_changed_ms),
    })
}

async fn list_slots(State(state): State<Arc<Tenants>>, headers: HeaderMap, uri: Uri) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    let params = query_params(&uri);
    let query = params.get("q").cloned().unwrap_or_default().to_lowercase();
    let limit = params
        .get("limit")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(50)
        .clamp(1, 500);
    let cursor = params.get("cursor").cloned();
    blocking(move || {
        let views = slot_views(&tenant.store, &tenant)?;
        let matching = views
            .iter()
            .filter(|view| {
                query.is_empty()
                    || [
                        view.subject.as_str(),
                        view.predicate.as_str(),
                        view.current_value.as_deref().unwrap_or(""),
                    ]
                    .iter()
                    .map(|field| field.to_lowercase())
                    .any(|field| field.contains(&query))
                    || view
                        .members
                        .iter()
                        .any(|member| member.to_lowercase().contains(&query))
            })
            .collect::<Vec<_>>();
        let start = match cursor {
            Some(cursor) => matching
                .iter()
                .position(|view| view.slot_id == cursor)
                .map_or(0, |index| index + 1),
            None => 0,
        };
        let page = matching
            .iter()
            .skip(start)
            .take(limit)
            .map(|view| slot_summary(view))
            .collect::<Vec<_>>();
        let mut body = json!({ "slots": page });
        if start + page.len() < matching.len() {
            if let Some(last) = matching.get(start + page.len() - 1) {
                body["next_cursor"] = json!(last.slot_id);
            }
        }
        Ok(json_body(&body))
    })
    .await
}

async fn slot_detail(
    State(state): State<Arc<Tenants>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    blocking(move || {
        let views = slot_views(&tenant.store, &tenant)?;
        let view = views
            .iter()
            .find(|view| view.slot_id == id)
            .ok_or_else(ApiError::not_found)?;
        let by_id = views
            .iter()
            .map(|view| (view.slot_id.as_str(), view))
            .collect::<BTreeMap<_, _>>();
        let mut dependencies = Vec::new();
        for rule in tenant
            .store
            .scan_rules(&pipeline::scope(), usize::MAX, None)
            .map_err(ApiError::internal)?
        {
            let (Some(trigger), Some(target)) = (
                rule.trigger_slot_id.as_deref(),
                rule.target_slot_id.as_deref(),
            ) else {
                continue;
            };
            let other = if trigger == id {
                ("affects", target)
            } else if target == id {
                ("depends_on", trigger)
            } else {
                continue;
            };
            let Some(slot) = by_id.get(other.1) else {
                continue;
            };
            dependencies.push(json!({
                "direction": other.0,
                "slot": {
                    "slot_id": slot.slot_id,
                    "subject": slot.subject,
                    "predicate": slot.predicate,
                },
            }));
        }
        let mut body = slot_summary(view);
        body["versions"] = json!(view.versions);
        body["dependencies"] = json!(dependencies);
        Ok(json_body(&body))
    })
    .await
}

/// Deletes claims and spans. The store serializes the delete against in-flight ingests and
/// journals the before-images, so a crash mid-forget is recoverable on reopen.
fn hard_delete(
    store: &MemoryStore,
    doomed_claims: Vec<ClaimRecord>,
    doomed_span_ids: BTreeSet<String>,
    doomed_slot_ids: BTreeSet<String>,
) -> Result<usize, ApiError> {
    let doomed_claim_ids = doomed_claims
        .into_iter()
        .map(|claim| claim.id)
        .collect::<BTreeSet<_>>();
    store
        .forget_claims(
            &pipeline::scope(),
            &doomed_claim_ids,
            &doomed_span_ids,
            &doomed_slot_ids,
        )
        .map_err(ApiError::internal)
}

async fn forget_slot(
    State(state): State<Arc<Tenants>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    blocking(move || {
        let scope = pipeline::scope();
        let slots = tenant
            .store
            .scan_slots(&scope, usize::MAX, None)
            .map_err(ApiError::internal)?;
        let slot = slots
            .iter()
            .find(|slot| slot.id == id)
            .ok_or_else(ApiError::not_found)?;
        // A slot family is addressed by its record id and by its canonical key; claims and rules
        // may carry either, so both identify the same slot here.
        let slot_ids = BTreeSet::from([slot.id.clone(), slot.slot_key.clone()]);
        let doomed = tenant
            .store
            .scan_claims(&scope, usize::MAX, None)
            .map_err(ApiError::internal)?
            .into_iter()
            .filter(|claim| {
                claim
                    .slot_id
                    .as_ref()
                    .is_some_and(|slot_id| slot_ids.contains(slot_id))
            })
            .collect::<Vec<_>>();
        let removed = hard_delete(&tenant.store, doomed, BTreeSet::new(), slot_ids)?;
        Ok(json_body(
            &json!({ "deleted": true, "removed_claims": removed }),
        ))
    })
    .await
}

async fn forget_item(
    State(state): State<Arc<Tenants>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    blocking(move || {
        let Some(record) = tenant.record(&id) else {
            return Err(ApiError::not_found());
        };
        let scope = pipeline::scope();
        let episode_ids = pipeline::episode_ids_for_item(&record.item)
            .into_iter()
            .collect::<BTreeSet<_>>();
        let span_ids = tenant
            .store
            .scan_spans(&scope, usize::MAX, None)
            .map_err(ApiError::internal)?
            .into_iter()
            .filter(|span| episode_ids.contains(&span.source_id))
            .map(|span| span.id)
            .collect::<BTreeSet<_>>();
        // Only claims whose every citation came from this item are derived from it alone.
        let doomed = tenant
            .store
            .scan_claims(&scope, usize::MAX, None)
            .map_err(ApiError::internal)?
            .into_iter()
            .filter(|claim| {
                !claim.source_span_ids.is_empty()
                    && claim
                        .source_span_ids
                        .iter()
                        .all(|span_id| span_ids.contains(span_id))
            })
            .collect::<Vec<_>>();
        let removed = hard_delete(&tenant.store, doomed, span_ids, BTreeSet::new())?;
        tenant
            .store
            .episodes
            .delete(episode_ids.into_iter().collect())
            .map_err(ApiError::internal)?;
        tenant.forget_item(&id).map_err(ApiError::internal)?;
        Ok(json_body(
            &json!({ "deleted": true, "removed_claims": removed }),
        ))
    })
    .await
}

fn activity_row(record: &ItemRecord) -> Value {
    json!({
        "item_id": record.item.item_id,
        "source": record.item.source,
        "occurred_at": ms_to_iso(record.item.occurred_at_ms),
        "ingested_at": ms_to_iso(record.ingested_at_ms),
        "status": record.status,
        "kept_claims": record.kept_claims,
        "dropped_claims": record.dropped_claims,
        "rules": record.rules,
        "escalated": record.escalated,
        "cost_usd": record.cost_usd,
    })
}

async fn activity(State(state): State<Arc<Tenants>>, headers: HeaderMap, uri: Uri) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    let params = query_params(&uri);
    let limit = params
        .get("limit")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(50)
        .clamp(1, 500);
    let rows = tenant.activity();
    let start = match params.get("cursor") {
        Some(cursor) => rows
            .iter()
            .position(|row| &row.item.item_id == cursor)
            .map_or(0, |index| index + 1),
        None => 0,
    };
    let page = rows
        .iter()
        .skip(start)
        .take(limit)
        .map(activity_row)
        .collect::<Vec<_>>();
    let mut body = json!({ "activity": page });
    if start + page.len() < rows.len() {
        if let Some(last) = rows.get(start + page.len() - 1) {
            body["next_cursor"] = json!(last.item.item_id);
        }
    }
    ok(body)
}

async fn suggestions(State(state): State<Arc<Tenants>>, headers: HeaderMap) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    blocking(move || {
        let views = slot_views(&tenant.store, &tenant)?;
        let suggestions = views
            .iter()
            .take(3)
            .map(|view| format!("What is {}'s {}?", view.subject, view.predicate))
            .collect::<Vec<_>>();
        Ok(json_body(&json!({ "suggestions": suggestions })))
    })
    .await
}

// ---------------------------------------------------------------------------------------------
// Entity registry and ontology

async fn entity_candidates(State(state): State<Arc<Tenants>>, headers: HeaderMap) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    blocking(move || {
        let candidates = tenant
            .store
            .scan_candidates(&pipeline::scope(), usize::MAX)
            .map_err(ApiError::internal)?;
        Ok(json_body(&json!({ "candidates": candidates })))
    })
    .await
}

async fn confirm_entity(
    State(state): State<Arc<Tenants>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    blocking(move || {
        let entity = tenant
            .store
            .confirm_entity(&pipeline::scope(), &id)
            .map_err(|err| ApiError::bad(err.to_string()))?;
        Ok(json_body(&json!({ "entity": entity })))
    })
    .await
}

async fn merge_entities(
    State(state): State<Arc<Tenants>>,
    headers: HeaderMap,
    Path((from, into)): Path<(String, String)>,
) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    blocking(move || {
        let report = tenant
            .store
            .merge_entities(&pipeline::scope(), &from, &into, crate::now_ms())
            .map_err(|err| ApiError::bad(err.to_string()))?;
        Ok(json_body(&json!({ "merge": report })))
    })
    .await
}

#[derive(Debug, Deserialize)]
struct SeedRequest {
    entities: Vec<DirectoryEntityInput>,
}

async fn seed_entities(
    State(state): State<Arc<Tenants>>,
    headers: HeaderMap,
    body: Bytes,
) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    let request: SeedRequest = parse_json(&body)?;
    blocking(move || {
        let report = tenant
            .store
            .seed_entities(&pipeline::scope(), request.entities)
            .map_err(|err| ApiError::bad(err.to_string()))?;
        Ok(json_body(&json!({ "seed": report })))
    })
    .await
}

async fn read_ontology(State(state): State<Arc<Tenants>>, headers: HeaderMap) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    blocking(move || {
        let ontology = tenant
            .store
            .ontology(&pipeline::scope())
            .map_err(ApiError::internal)?
            .unwrap_or_default();
        Ok(json_body(&json!({ "ontology": ontology })))
    })
    .await
}

async fn write_ontology(
    State(state): State<Arc<Tenants>>,
    headers: HeaderMap,
    body: Bytes,
) -> ApiResult {
    let tenant = tenant_of(&state, &headers).await?;
    let ontology: Ontology = parse_json(&body)?;
    blocking(move || {
        let merged = tenant
            .store
            .extend_ontology(
                &pipeline::scope(),
                ontology.entity_types,
                ontology.structural_rules,
            )
            .map_err(|err| ApiError::bad(err.to_string()))?;
        Ok(json_body(&json!({ "ontology": merged })))
    })
    .await
}
