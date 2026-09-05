//! End-to-end service tests. Every model call goes to a fake script under `tests/fakes/`; no
//! network, no API keys.

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use finch_memory_bench::pipeline::{PipelineCommands, PipelineOptions};
use finch_memory_server::tenant::{ServerConfig, Tenants};
use finch_memory_server::{api, worker};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const TOKEN: &str = "test-token";
const EMBEDDING_DIM: usize = 64;

fn fake(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fakes")
        .join(name);
    format!("python3 {}", path.display())
}

fn commands() -> PipelineCommands {
    PipelineCommands {
        extractor_command: Some(fake("extractor.py")),
        state_selector_command: Some(fake("selector.py")),
        triage_command: Some(fake("triage.py")),
        reader_command: Some(fake("reader.py")),
        embedding_command: Some(format!("{} {EMBEDDING_DIM}", fake("embeddings.py"))),
    }
}

fn config(root: PathBuf) -> ServerConfig {
    ServerConfig {
        root: root.clone(),
        token: TOKEN.to_string(),
        commands: commands(),
        options: PipelineOptions {
            work_dir: root,
            embedding_dim: EMBEDDING_DIM,
            budget_tokens: 4096,
            k: 5,
            scan_limit: 1024,
        },
        core_ontology: true,
        cors_origin: "http://localhost:5173".to_string(),
    }
}

struct Harness {
    tenants: Option<Arc<Tenants>>,
    _dir: TempDir,
}

/// A directory removed on drop; the workspace has no tempfile dependency.
struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "finch-memory-server-{label}-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Harness {
    fn new(label: &str) -> Self {
        let dir = TempDir::new(label);
        let tenants = Tenants::new(config(dir.0.clone())).unwrap();
        // Creating the tenant store is the slow part; the write-path latency budget is about the
        // request, not about first-touch collection creation.
        tenants.get("default").unwrap();
        Self {
            tenants: Some(tenants),
            _dir: dir,
        }
    }

    fn tenants(&self) -> Arc<Tenants> {
        self.tenants.clone().unwrap()
    }

    fn reopen(&mut self) {
        self.tenants = None;
        self.tenants = Some(Tenants::new(config(self._dir.0.clone())).unwrap());
    }

    async fn call(&self, method: &str, path: &str, body: Option<Value>) -> (StatusCode, String) {
        let mut request = Request::builder()
            .method(method)
            .uri(path)
            .header("authorization", format!("Bearer {TOKEN}"));
        let request = match &body {
            Some(_) => request
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(body.as_ref().unwrap()).unwrap(),
                ))
                .unwrap(),
            None => {
                request = request.header("x-finch-tenant", "default");
                request.body(Body::empty()).unwrap()
            }
        };
        let response = api::router(self.tenants()).oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    async fn json(&self, method: &str, path: &str, body: Option<Value>) -> Value {
        let (status, text) = self.call(method, path, body).await;
        assert!(status.is_success(), "{method} {path} -> {status}: {text}");
        serde_json::from_str(&text).unwrap_or_else(|err| panic!("{path}: {err}: {text}"))
    }

    fn drain(&self) {
        while worker::drain_once(&self.tenants()) {}
    }
}

fn store(source: &str, external_id: &str, occurred_at: &str, content: &str) -> Value {
    json!({
        "source": source,
        "external_id": external_id,
        "occurred_at": occurred_at,
        "content": content,
    })
}

fn ask_events(body: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    for block in body.split("\n\n") {
        let mut event = String::new();
        let mut data = String::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("event: ") {
                event = rest.to_string();
            } else if let Some(rest) = line.strip_prefix("data: ") {
                data = rest.to_string();
            }
        }
        if !event.is_empty() {
            out.push((event, serde_json::from_str(&data).unwrap()));
        }
    }
    out
}

#[tokio::test]
async fn ingests_items_and_exposes_them_in_the_inspector() {
    let harness = Harness::new("ingest");
    let items = [
        (
            "email",
            "e1",
            "2026-01-01T09:00:00Z",
            "FACT Acme | vendor | price | $100",
        ),
        (
            "email",
            "e2",
            "2026-01-02T09:00:00Z",
            "FACT Q1 | quote | vendor | Acme",
        ),
        (
            "email",
            "e3",
            "2026-01-03T09:00:00Z",
            "FACT Q1 | quote | amount | $100",
        ),
        (
            "note",
            "n1",
            "2026-01-04T09:00:00Z",
            "FACT Dana | person | team | platform",
        ),
        (
            "note",
            "n2",
            "2026-01-05T09:00:00Z",
            "FACT Dana | person | role | staff engineer",
        ),
        ("chat", "c1", "2026-01-06T09:00:00Z", "CHATTER lunch plans"),
    ];
    for (source, external_id, occurred_at, content) in items {
        let started = std::time::Instant::now();
        let body = harness
            .json(
                "POST",
                "/api/store",
                Some(store(source, external_id, occurred_at, content)),
            )
            .await;
        assert_eq!(body["status"], "queued");
        assert!(
            started.elapsed().as_millis() < 50,
            "POST /api/store took {:?}",
            started.elapsed()
        );
    }
    // A re-send of the same (source, external_id) is idempotent and never enqueues.
    let duplicate = harness
        .json(
            "POST",
            "/api/store",
            Some(store(
                "email",
                "e1",
                "2026-01-01T09:00:00Z",
                "FACT Acme | vendor | price | $100",
            )),
        )
        .await;
    assert_eq!(duplicate["status"], "duplicate");

    harness.drain();

    let activity = harness.json("GET", "/api/activity", None).await;
    let rows = activity["activity"].as_array().unwrap();
    assert_eq!(rows.len(), 6);
    assert!(rows.iter().all(|row| row["status"] == "done"), "{rows:#?}");
    let dropped = rows
        .iter()
        .filter(|row| row["dropped_claims"].as_u64() == Some(1) && row["kept_claims"] == 0)
        .count();
    assert_eq!(dropped, 1, "triage should drop exactly the chatter item");
    assert!(rows
        .iter()
        .any(|row| row["kept_claims"].as_u64().unwrap_or(0) > 0));
    assert!(rows.iter().any(|row| row["cost_usd"].as_f64().is_some()));

    let slots = harness.json("GET", "/api/slots", None).await;
    let listed = slots["slots"].as_array().unwrap();
    assert!(!listed.is_empty(), "expected slots, got {slots:#?}");

    let filtered = harness.json("GET", "/api/slots?q=dana", None).await;
    assert!(!filtered["slots"].as_array().unwrap().is_empty());

    let slot_id = listed
        .iter()
        .find(|slot| {
            slot["subject"]
                .as_str()
                .unwrap_or("")
                .to_lowercase()
                .contains("dana")
        })
        .map(|slot| slot["slot_id"].as_str().unwrap().to_string())
        .expect("a Dana slot");
    let detail = harness
        .json("GET", &format!("/api/slots/{slot_id}"), None)
        .await;
    let versions = detail["versions"].as_array().unwrap();
    assert!(!versions.is_empty());
    assert!(
        versions
            .iter()
            .any(|version| !version["evidence"].as_array().unwrap().is_empty()),
        "no evidence quotes in {versions:#?}"
    );

    let suggestions = harness.json("GET", "/api/suggestions", None).await;
    assert_eq!(suggestions["suggestions"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn dependent_quote_refuses_after_the_price_changes() {
    let harness = Harness::new("ask");
    for (external_id, occurred_at, content) in [
        (
            "p1",
            "2026-02-01T09:00:00Z",
            "FACT Acme | vendor | price | $100",
        ),
        (
            "q1",
            "2026-02-02T09:00:00Z",
            "FACT Q1 | quote | vendor | Acme",
        ),
        (
            "q2",
            "2026-02-03T09:00:00Z",
            "FACT Q1 | quote | amount | $100",
        ),
        (
            "p2",
            "2026-02-10T09:00:00Z",
            "FACT Acme | vendor | price | $150",
        ),
    ] {
        harness
            .json(
                "POST",
                "/api/store",
                Some(store("email", external_id, occurred_at, content)),
            )
            .await;
    }
    harness.drain();

    let (status, body) = harness
        .call(
            "POST",
            "/api/ask",
            Some(json!({ "question": "What is the Q1 amount?" })),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let events = ask_events(&body);
    assert_eq!(events[0].0, "sources");
    assert_eq!(events[1].0, "token");
    assert_eq!(events[2].0, "done");
    assert_eq!(events[2].1["disposition"], "refuse");
    assert!(events[2].1["latency_ms"]["retrieval"].is_number());
    let sources = events[0].1["slots"].as_array().unwrap();
    assert!(
        sources
            .iter()
            .any(|slot| slot["subject"] == "Q1" && slot["predicate"] == "amount"),
        "unsupported slot missing from sources: {sources:#?}"
    );

    let (_, before) = harness
        .call(
            "POST",
            "/api/ask",
            Some(json!({ "question": "What is the Q1 amount?", "as_of": "2026-02-05T00:00:00Z" })),
        )
        .await;
    let done = &ask_events(&before)[2].1;
    assert_eq!(done["disposition"], "answer", "{done:#?}");
    assert!(
        done["answer"].as_str().unwrap().contains("$100"),
        "{done:#?}"
    );

    // Forgetting the vendor's price leaves the quote unsupported for good.
    let slots = harness.json("GET", "/api/slots?q=price", None).await;
    let price = slots["slots"].as_array().unwrap()[0]["slot_id"]
        .as_str()
        .unwrap()
        .to_string();
    harness
        .json("DELETE", &format!("/api/slots/{price}"), None)
        .await;
    let (_, after) = harness
        .call(
            "POST",
            "/api/ask",
            Some(json!({ "question": "What is the Q1 amount?" })),
        )
        .await;
    let done = &ask_events(&after)[2].1;
    assert_eq!(done["disposition"], "refuse", "{done:#?}");
}

#[tokio::test]
async fn candidate_entities_confirm_and_merge() {
    let harness = Harness::new("entities");
    harness
        .json(
            "POST",
            "/api/store",
            Some(store(
                "note",
                "p1",
                "2026-03-01T09:00:00Z",
                "FACT Dana Scully | person | team | platform",
            )),
        )
        .await;
    harness.drain();

    let candidates = harness.json("GET", "/api/entities/candidates", None).await;
    let candidate = candidates["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entity| entity["canonical_name"] == "Dana Scully")
        .cloned()
        .unwrap_or_else(|| panic!("no Dana candidate in {candidates:#?}"));
    let id = candidate["id"].as_str().unwrap().to_string();

    let confirmed = harness
        .json("POST", &format!("/api/entities/{id}/confirm"), None)
        .await;
    assert_eq!(confirmed["entity"]["confirmed"], true);

    harness
        .json(
            "POST",
            "/api/store",
            Some(store(
                "note",
                "p2",
                "2026-03-02T09:00:00Z",
                "FACT Dana S | person | role | staff engineer",
            )),
        )
        .await;
    harness.drain();
    let candidates = harness.json("GET", "/api/entities/candidates", None).await;
    let other = candidates["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entity| entity["canonical_name"] == "Dana S")
        .cloned()
        .unwrap_or_else(|| panic!("no alias candidate in {candidates:#?}"));
    let other_id = other["id"].as_str().unwrap().to_string();

    let merged = harness
        .json(
            "POST",
            &format!("/api/entities/{other_id}/merge/{id}"),
            None,
        )
        .await;
    assert_eq!(merged["merge"]["into"], id);
    let slots = harness.json("GET", "/api/slots", None).await;
    assert!(!slots["slots"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn forgets_slots_and_items() {
    let harness = Harness::new("forget");
    harness
        .json(
            "POST",
            "/api/store",
            Some(store(
                "note",
                "f1",
                "2026-04-01T09:00:00Z",
                "FACT Dana | person | team | platform",
            )),
        )
        .await;
    harness
        .json(
            "POST",
            "/api/store",
            Some(store(
                "note",
                "f2",
                "2026-04-02T09:00:00Z",
                "FACT Reed | person | team | infra",
            )),
        )
        .await;
    harness.drain();

    let slots = harness.json("GET", "/api/slots", None).await;
    let dana = slots["slots"]
        .as_array()
        .unwrap()
        .iter()
        .find(|slot| {
            slot["subject"]
                .as_str()
                .unwrap_or("")
                .to_lowercase()
                .contains("dana")
        })
        .unwrap()["slot_id"]
        .as_str()
        .unwrap()
        .to_string();
    let deleted = harness
        .json("DELETE", &format!("/api/slots/{dana}"), None)
        .await;
    assert_eq!(deleted["deleted"], true);
    assert!(deleted["removed_claims"].as_u64().unwrap() >= 1);
    let slots = harness.json("GET", "/api/slots", None).await;
    assert!(
        !slots["slots"]
            .as_array()
            .unwrap()
            .iter()
            .any(|slot| slot["slot_id"] == dana.as_str()),
        "deleted {dana}, still have {slots:#?}"
    );

    let activity = harness.json("GET", "/api/activity", None).await;
    let reed_item = activity["activity"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["source"] == "note" && row["kept_claims"].as_u64().unwrap_or(0) > 0)
        .unwrap()["item_id"]
        .as_str()
        .unwrap()
        .to_string();
    let removed = harness
        .json("DELETE", &format!("/api/items/{reed_item}"), None)
        .await;
    assert_eq!(removed["deleted"], true);
    let activity = harness.json("GET", "/api/activity", None).await;
    assert!(!activity["activity"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["item_id"] == reed_item.as_str()));
}

#[tokio::test]
async fn queued_items_survive_a_restart() {
    let mut harness = Harness::new("restart");
    harness
        .json(
            "POST",
            "/api/store",
            Some(store(
                "note",
                "r1",
                "2026-05-01T09:00:00Z",
                "FACT Dana | person | team | platform",
            )),
        )
        .await;
    let activity = harness.json("GET", "/api/activity", None).await;
    assert_eq!(activity["activity"][0]["status"], "queued");

    harness.reopen();
    let activity = harness.json("GET", "/api/activity", None).await;
    assert_eq!(activity["activity"][0]["status"], "queued");
    harness.drain();
    let activity = harness.json("GET", "/api/activity", None).await;
    assert_eq!(activity["activity"][0]["status"], "done");
}

#[tokio::test]
async fn rejects_requests_without_the_bearer_token() {
    let harness = Harness::new("auth");
    let response = api::router(harness.tenants())
        .oneshot(
            Request::builder()
                .uri("/api/slots")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let health = api::router(harness.tenants())
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
}

#[test]
fn a_second_process_cannot_take_the_root_lock() {
    let dir = TempDir::new("lock");
    let first = finch_memory_server::guards::RootLock::acquire(&dir.0).unwrap();
    let message = format!(
        "{:#}",
        finch_memory_server::guards::RootLock::acquire(&dir.0).unwrap_err()
    );
    assert!(message.contains("pid"), "{message}");
    drop(first);
}

#[tokio::test]
async fn a_forgotten_item_stays_forgotten_across_a_restart() {
    let mut harness = Harness::new("forget-restart");
    harness
        .json(
            "POST",
            "/api/store",
            Some(store(
                "note",
                "g1",
                "2026-06-01T09:00:00Z",
                "FACT Vik | person | team | infra",
            )),
        )
        .await;
    harness.drain();
    let item_id = harness.json("GET", "/api/activity", None).await["activity"][0]["item_id"]
        .as_str()
        .unwrap()
        .to_string();

    harness
        .json("DELETE", &format!("/api/items/{item_id}"), None)
        .await;
    let (status, _) = harness
        .call("DELETE", &format!("/api/items/{item_id}"), None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "a forgotten item is gone");

    // The store must reopen cleanly after the forget: no journal left behind, nothing resurrected.
    harness.reopen();
    let activity = harness.json("GET", "/api/activity", None).await;
    assert!(
        activity["activity"].as_array().unwrap().is_empty(),
        "{activity:#?}"
    );
    let (status, _) = harness
        .call("DELETE", &format!("/api/items/{item_id}"), None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // The same (source, external_id) is accepted again rather than reported as a duplicate.
    let restored = harness
        .json(
            "POST",
            "/api/store",
            Some(store(
                "note",
                "g1",
                "2026-06-02T09:00:00Z",
                "FACT Vik | person | team | infra",
            )),
        )
        .await;
    assert_eq!(restored["status"], "queued");
    harness.drain();
    let activity = harness.json("GET", "/api/activity", None).await;
    assert!(activity["activity"][0]["status"] == "done", "{activity:#?}");
}

#[tokio::test]
async fn forgetting_a_slot_survives_a_restart() {
    let mut harness = Harness::new("forget-slot-restart");
    harness
        .json(
            "POST",
            "/api/store",
            Some(store(
                "note",
                "h1",
                "2026-07-01T09:00:00Z",
                "FACT Wren | person | team | infra",
            )),
        )
        .await;
    harness.drain();
    let slots = harness.json("GET", "/api/slots", None).await;
    let slot_id = slots["slots"].as_array().unwrap()[0]["slot_id"]
        .as_str()
        .unwrap()
        .to_string();
    harness
        .json("DELETE", &format!("/api/slots/{slot_id}"), None)
        .await;

    harness.reopen();
    let slots = harness.json("GET", "/api/slots", None).await;
    assert!(
        !slots["slots"]
            .as_array()
            .unwrap()
            .iter()
            .any(|slot| slot["slot_id"] == slot_id.as_str()),
        "the forgotten slot came back on reopen: {slots:#?}"
    );
}

#[test]
fn the_fake_embedding_command_honours_the_requested_dimension() {
    let output = std::process::Command::new("sh")
        .arg("-c")
        .arg(format!(
            r#"echo '{{"texts":["hola"],"dim":7}}' | {}"#,
            fake("embeddings.py")
        ))
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let response: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["vectors"][0].as_array().unwrap().len(), 7);
}

#[tokio::test]
async fn preflight_requests_are_answered_with_cors_headers() {
    let harness = Harness::new("cors");
    let response = api::router(harness.tenants())
        .oneshot(
            Request::builder()
                .method("OPTIONS")
                .uri("/api/store")
                .header("origin", "http://localhost:5173")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        response
            .headers()
            .get("access-control-allow-origin")
            .unwrap(),
        "http://localhost:5173"
    );
    assert!(response
        .headers()
        .get("access-control-allow-headers")
        .unwrap()
        .to_str()
        .unwrap()
        .contains("x-finch-tenant"));
}
