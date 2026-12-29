//! Load test for a store sized like production: spans go round-robin to users, each user its own
//! scope, with real text-embedding-3-large vectors. The test then times user-scoped vector and
//! keyword queries and measures vector recall@10 against an exact scan of the same user's rows.
//! It prints one JSON line. The store lives in the Postgres server that FINCH_MEMORY_POSTGRES_URL
//! names.
//!
//! (a) HNSW layout: create without an index, load, then build the index once.
//!   cargo run --release --example pg_scale -- --layout hnsw --dim 3072
//!   cargo run --release --example pg_scale -- --layout hnsw --dim 1024
//!   cargo run --release --example pg_scale -- --layout hnsw --dim 256
//! (b) No vector index: a user query scans that user's rows exactly through the scope btree.
//!   cargo run --release --example pg_scale -- --layout exact --dim 3072
//!   cargo run --release --example pg_scale -- --layout exact --dim 1024
//!   cargo run --release --example pg_scale -- --layout exact --dim 256
//!
//! Other options and their defaults: --spans 10000000 --users 10000 --writers 8 --queries 1000.
//! --tls-roots FILE adds a PEM bundle of trusted certificate authorities, as Amazon RDS needs;
//! the URL's sslmode (for example ?sslmode=require) turns TLS on.
//! --clients N --duration S adds a load phase: N threads query random users for S seconds (60)
//! and the summary reports queries per second and latency under that load.
//! --fresh drops the store first. Without it, a rerun with the same options continues the load
//! where it stopped. Each layout, dimension, and user count has its own store.
//! A dimension below 3072 keeps the first values of each vector and L2-normalizes them, as
//! OpenAI text-embedding-3 shortening does. Queries use the same transform.
//! A Docker Postgres needs --shm-size=1g or larger for parallel HNSW index builds.

use finch_memory::{
    ingest_episode, ActorKind, ChunkOptions, EpisodeInput, MemoryScope, MemoryStore, PostgresStore,
    SourceKind, Visibility,
};
use finch_types::{HnswIndexParams, MetricType};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const FULL_DIM: usize = 3072;
const EMBEDDINGS: &str = "target/keep/bench-caches/openai-embeddings-large3072.f32";
const VOCABULARY: u64 = 20_000;
const SPACE: &str = "load";
const BATCH: usize = 500;
/// Largest noise value per component, as a fraction of a unit vector's mean component size.
const NOISE: f32 = 0.1;
const SETTINGS: [&str; 4] = [
    "shared_buffers",
    "work_mem",
    "maintenance_work_mem",
    "max_parallel_maintenance_workers",
];

struct Options {
    spans: usize,
    users: usize,
    dim: usize,
    hnsw: bool,
    writers: usize,
    queries: usize,
    fresh: bool,
    clients: usize,
    duration_seconds: u64,
    tls_roots: Option<std::path::PathBuf>,
}

fn main() -> Res<()> {
    let o = options()?;
    let url = std::env::var("FINCH_MEMORY_POSTGRES_URL")?;
    let name = format!(
        "s_scale_{}_{}_u{}",
        if o.hnsw { "hnsw" } else { "exact" },
        o.dim,
        o.users
    );
    let location = PostgresStore {
        tls_root_certificates: o.tls_roots.clone(),
        ..PostgresStore::new(&url, &name)
    };
    if o.fresh {
        finch_memory::drop_store(&location)?;
    }
    let mut client = postgres::Client::connect(&url, tls(o.tls_roots.as_deref())?)?;
    let exists = client
        .query_opt(
            "SELECT 1 FROM information_schema.schemata WHERE schema_name = $1",
            &[&name],
        )?
        .is_some();

    let store = if exists {
        MemoryStore::open(&location)?
    } else {
        MemoryStore::create(&location, o.dim, false)?
    };
    client.batch_execute(&format!("SET search_path TO \"{name}\", public"))?;

    let done = resume_counts(&mut client, o.users)?;
    let loaded = AtomicUsize::new(0);
    let started = Instant::now();
    std::thread::scope(|scope| -> Res<()> {
        let handles = (0..o.writers)
            .map(|writer| {
                let (o, location, done, loaded) = (&o, &location, &done, &loaded);
                scope.spawn(move || load_users(o, location, writer, done, loaded))
            })
            .collect::<Vec<_>>();
        for handle in handles {
            handle.join().map_err(|_| "writer thread panicked")??;
        }
        Ok(())
    })?;
    let load_seconds = started.elapsed().as_secs_f64();
    let loaded = loaded.into_inner();

    let mut index_build_seconds = None;
    if o.hnsw {
        let started = Instant::now();

        let mut params = HnswIndexParams::new(MetricType::Cosine).with_m(16);
        params.ef_construction = 64;
        store.ensure_span_hnsw_index(params, None)?;
        index_build_seconds = Some(started.elapsed().as_secs_f64());
    }

    let mut vectors = Vectors::open()?;
    let mut vector_ms = Vec::new();
    let mut keyword_ms = Vec::new();
    let mut recall = Vec::new();
    for q in 0..o.queries {
        let user = (mix(q as u64 ^ 0x5eed) % o.users as u64) as usize;
        let scope = user_scope(user);
        let query = vectors.vector(o.spans + q, o.dim)?;
        let started = Instant::now();
        let hits = store
            .query_spans(&scope, query.clone(), 10, None, None)?
            .hits;
        vector_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        let truth = exact_top10(&mut client, user, &query)?;
        let found = hits
            .iter()
            .filter(|hit| truth.contains(&hit.span.id))
            .count();
        recall.push(found as f64 / truth.len().max(1) as f64);
        let text = (0..3)
            .map(|w| word(mix(q as u64 * 7 + w)))
            .collect::<Vec<_>>()
            .join(" ");
        let started = Instant::now();
        store.keyword_search_spans(&scope, &text, 10, 1000, None)?;
        keyword_ms.push(started.elapsed().as_secs_f64() * 1000.0);
    }

    let concurrent = (o.clients > 0)
        .then(|| concurrent_queries(&o, &location))
        .transpose()?;

    let sizes = client.query_one(
        "SELECT pg_table_size('memory_spans'), pg_indexes_size('memory_spans'), \
         coalesce(pg_relation_size(to_regclass('memory_spans_embedding_hnsw')), 0)",
        &[],
    )?;
    let mut settings = serde_json::Map::new();
    for setting in SETTINGS {
        let row = client.query_one(&format!("SHOW {setting}"), &[])?;
        settings.insert(setting.to_string(), row.get::<_, String>(0).into());
    }
    let summary = serde_json::json!({
        "store": name,
        "layout": if o.hnsw { "hnsw" } else { "exact" },
        "dim": o.dim,
        "spans": o.spans,
        "users": o.users,
        "writers": o.writers,
        "queries": o.queries,
        "spans_loaded_this_run": loaded,
        "load_seconds": load_seconds,
        "load_spans_per_second": (loaded > 0).then(|| loaded as f64 / load_seconds),
        "index_build_seconds": index_build_seconds,
        "vector_ms_p50": percentile(&mut vector_ms, 0.5),
        "vector_ms_p95": percentile(&mut vector_ms, 0.95),
        "vector_ms_p99": percentile(&mut vector_ms, 0.99),
        "keyword_ms_p50": percentile(&mut keyword_ms, 0.5),
        "keyword_ms_p95": percentile(&mut keyword_ms, 0.95),
        "keyword_ms_p99": percentile(&mut keyword_ms, 0.99),
        "recall_at_10": recall.iter().sum::<f64>() / recall.len().max(1) as f64,
        "spans_table_bytes": sizes.get::<_, i64>(0),
        "spans_index_bytes": sizes.get::<_, i64>(1),
        "hnsw_index_bytes": sizes.get::<_, i64>(2),
        "settings": settings,
        "concurrent": concurrent,
    });
    println!("{summary}");
    Ok(())
}

/// `o.clients` threads, each with its own store, query random users for `o.duration_seconds`,
/// alternating vector and keyword searches. Returns throughput and latency under that load.
fn concurrent_queries(o: &Options, location: &PostgresStore) -> Res<serde_json::Value> {
    let deadline = Instant::now() + std::time::Duration::from_secs(o.duration_seconds);
    let started = Instant::now();
    let per_client = std::thread::scope(|scope| -> Res<Vec<(Vec<f64>, Vec<f64>)>> {
        let handles = (0..o.clients)
            .map(|client| {
                scope.spawn(move || -> Res<(Vec<f64>, Vec<f64>)> {
                    let store = MemoryStore::open(location)?;
                    let mut vectors = Vectors::open()?;
                    let (mut vector_ms, mut keyword_ms) = (Vec::new(), Vec::new());
                    let mut q = 0u64;
                    while Instant::now() < deadline {
                        let seed = (client as u64) << 32 | q;
                        let scope = user_scope((mix(seed ^ 0xc0ffee) % o.users as u64) as usize);
                        let started = Instant::now();
                        if q.is_multiple_of(2) {
                            let index = o.spans + (mix(seed) % 1_000_000) as usize;
                            let query = vectors.vector(index, o.dim)?;
                            store.query_spans(&scope, query, 10, None, None)?;
                            vector_ms.push(started.elapsed().as_secs_f64() * 1000.0);
                        } else {
                            let text = (0..3)
                                .map(|w| word(mix(seed * 7 + w)))
                                .collect::<Vec<_>>()
                                .join(" ");
                            store.keyword_search_spans(&scope, &text, 10, 1000, None)?;
                            keyword_ms.push(started.elapsed().as_secs_f64() * 1000.0);
                        }
                        q += 1;
                    }
                    Ok((vector_ms, keyword_ms))
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().map_err(|_| "query client panicked")?)
            .collect()
    })?;
    let seconds = started.elapsed().as_secs_f64();
    let (mut vector_ms, mut keyword_ms): (Vec<f64>, Vec<f64>) =
        per_client
            .into_iter()
            .fold((Vec::new(), Vec::new()), |(mut v, mut k), (cv, ck)| {
                v.extend(cv);
                k.extend(ck);
                (v, k)
            });
    Ok(serde_json::json!({
        "clients": o.clients,
        "seconds": seconds,
        "queries_per_second": (vector_ms.len() + keyword_ms.len()) as f64 / seconds,
        "vector_ms_p50": percentile(&mut vector_ms, 0.5),
        "vector_ms_p95": percentile(&mut vector_ms, 0.95),
        "vector_ms_p99": percentile(&mut vector_ms, 0.99),
        "keyword_ms_p50": percentile(&mut keyword_ms, 0.5),
        "keyword_ms_p95": percentile(&mut keyword_ms, 0.95),
        "keyword_ms_p99": percentile(&mut keyword_ms, 0.99),
    }))
}

/// TLS for the harness's own connection, verified like the store's: web roots plus `extra`.
fn tls(extra: Option<&std::path::Path>) -> Res<tokio_postgres_rustls::MakeRustlsConnect> {
    use rustls_pki_types::pem::PemObject;
    let mut roots =
        rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    if let Some(path) = extra {
        for certificate in rustls_pki_types::CertificateDer::pem_file_iter(path)? {
            roots.add(certificate?)?;
        }
    }
    let config = rustls::ClientConfig::builder_with_provider(std::sync::Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()?
    .with_root_certificates(roots)
    .with_no_client_auth();
    Ok(tokio_postgres_rustls::MakeRustlsConnect::new(config))
}

fn options() -> Res<Options> {
    let mut o = Options {
        spans: 10_000_000,
        users: 10_000,
        dim: FULL_DIM,
        hnsw: true,
        writers: 8,
        queries: 1000,
        fresh: false,
        clients: 0,
        duration_seconds: 60,
        tls_roots: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--fresh" {
            o.fresh = true;
            continue;
        }
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--spans" => o.spans = value.parse()?,
            "--users" => o.users = value.parse()?,
            "--dim" => o.dim = value.parse()?,
            "--writers" => o.writers = value.parse()?,
            "--queries" => o.queries = value.parse()?,
            "--clients" => o.clients = value.parse()?,
            "--duration" => o.duration_seconds = value.parse()?,
            "--tls-roots" => o.tls_roots = Some(value.into()),
            "--layout" => {
                o.hnsw = match value.as_str() {
                    "hnsw" => true,
                    "exact" => false,
                    _ => return Err(format!("--layout is hnsw or exact, not {value}").into()),
                }
            }
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    if ![256, 1024, 1536, FULL_DIM].contains(&o.dim) {
        return Err(format!("--dim is 256, 1024, 1536, or {FULL_DIM}").into());
    }
    if o.users == 0 || o.writers == 0 {
        return Err("--users and --writers must be above 0".into());
    }
    Ok(o)
}

/// Spans each user already holds. A load that stopped between the episode and span inserts of
/// one batch leaves episodes without spans; this removes them so the rerun can insert them again.
fn resume_counts(client: &mut postgres::Client, users: usize) -> Res<BTreeMap<usize, usize>> {
    let episodes = user_counts(client, "memory_episodes")?;
    let spans = user_counts(client, "memory_spans")?;
    for (&user, &episode_count) in &episodes {
        let span_count = spans.get(&user).copied().unwrap_or(0);
        if episode_count > span_count {
            let pks = (span_count..episode_count)
                .map(|j| format!("ep{}", j * users + user))
                .collect::<Vec<_>>();
            client.execute("DELETE FROM memory_episodes WHERE pk = ANY($1)", &[&pks])?;
        }
    }
    Ok(spans)
}

fn user_counts(client: &mut postgres::Client, table: &str) -> Res<BTreeMap<usize, usize>> {
    let rows = client.query(
        &format!("SELECT user_id, count(*) FROM {table} WHERE space_id = $1 GROUP BY user_id"),
        &[&SPACE],
    )?;
    rows.iter()
        .map(|row| {
            let user = row.get::<_, String>(0);
            let index = user
                .strip_prefix('u')
                .ok_or(format!("unexpected user_id {user}"))?
                .parse()?;
            Ok((index, row.get::<_, i64>(1) as usize))
        })
        .collect()
}

/// Writes the missing spans of every user `u` with `u % writers == writer`, in span order.
fn load_users(
    o: &Options,
    location: &PostgresStore,
    writer: usize,
    done: &BTreeMap<usize, usize>,
    loaded: &AtomicUsize,
) -> Res<()> {
    let store = MemoryStore::open(location)?;
    let mut vectors = Vectors::open()?;
    let mut batch = Vec::with_capacity(BATCH);
    for user in (writer..o.users).step_by(o.writers) {
        let total = o.spans / o.users + usize::from(user < o.spans % o.users);
        for j in done.get(&user).copied().unwrap_or(0)..total {
            let i = j * o.users + user;
            let episode = ingest_episode(episode_input(&user_scope(user), i), 0, &chunking());
            batch.push((episode, vec![vectors.vector(i, o.dim)?]));
            if batch.len() == BATCH {
                flush(&store, &mut batch, loaded)?;
            }
        }
    }
    flush(&store, &mut batch, loaded)
}

fn flush(
    store: &MemoryStore,
    batch: &mut Vec<(finch_memory::IngestedEpisode, Vec<Vec<f32>>)>,
    loaded: &AtomicUsize,
) -> Res<()> {
    if batch.is_empty() {
        return Ok(());
    }
    store.append_ingested_episodes_with_embeddings(batch)?;
    let before = loaded.fetch_add(batch.len(), Ordering::Relaxed);
    if (before + batch.len()) / 100_000 > before / 100_000 {
        eprintln!("loaded {} spans", before + batch.len());
    }
    batch.clear();
    Ok(())
}

fn user_scope(user: usize) -> MemoryScope {
    MemoryScope {
        user_id: Some(format!("u{user}")),
        ..MemoryScope::new(SPACE)
    }
}

fn chunking() -> ChunkOptions {
    ChunkOptions {
        max_chars: 4_000,
        overlap_chars: 0,
        chunker_version: "load".to_string(),
    }
}

fn episode_input(scope: &MemoryScope, i: usize) -> EpisodeInput {
    EpisodeInput {
        id: Some(format!("ep{i}")),
        scope: scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        source_kind: SourceKind::UserMessage,
        actor: ActorKind::User,
        sequence_no: i as i64,
        event_time_ms: Some(1_700_000_000_000 + i as i64 * 1_000),
        valid_from_ms: None,
        valid_to_ms: None,
        raw_text: (0..60)
            .map(|w| word(mix(i as u64 * 61 + w)))
            .collect::<Vec<_>>()
            .join(" "),
        blob_ref: None,
        mime_type: None,
        causal_parent_ids: Vec::new(),
        metadata_json: None,
    }
}

/// A word whose frequency falls off like natural text: rank r appears about 1/r as often.
fn word(seed: u64) -> String {
    let uniform = (seed % 1_000_000) as f64 / 1_000_000.0;
    let rank = (VOCABULARY as f64).powf(uniform) as u64;
    format!("w{rank}")
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x
}

struct Vectors {
    file: File,
    count: usize,
}

impl Vectors {
    fn open() -> Res<Self> {
        let file = File::open(EMBEDDINGS)?;
        let count = (file.metadata()?.len() / (FULL_DIM * 4) as u64) as usize;
        if count == 0 {
            return Err(format!("{EMBEDDINGS} holds no vectors").into());
        }
        Ok(Self { file, count })
    }

    /// Vector `index` of an endless sequence: the file's vectors in order, then the same vectors
    /// again with noise seeded by `index`, so no two indexes share a vector.
    fn vector(&mut self, index: usize, dim: usize) -> Res<Vec<f32>> {
        let mut bytes = vec![0u8; FULL_DIM * 4];
        self.file.seek(SeekFrom::Start(
            ((index % self.count) * FULL_DIM * 4) as u64,
        ))?;
        self.file.read_exact(&mut bytes)?;
        let mut vector = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect::<Vec<_>>();
        if index >= self.count {
            let amplitude = NOISE / (FULL_DIM as f32).sqrt();
            for (k, value) in vector.iter_mut().enumerate() {
                let seed = mix((index * FULL_DIM + k) as u64 ^ 0x9e37_79b9_7f4a_7c15);
                let uniform = (seed >> 11) as f32 / (1u64 << 53) as f32;
                *value += amplitude * (2.0 * uniform - 1.0);
            }
            normalize(&mut vector);
        }
        vector.truncate(dim);
        normalize(&mut vector);
        Ok(vector)
    }
}

fn normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        vector.iter_mut().for_each(|x| *x /= norm);
    }
}

/// The exact 10 nearest spans of one user; the HNSW index covers the halfvec form only, so this
/// scans that user's rows through the scope btree.
fn exact_top10(client: &mut postgres::Client, user: usize, query: &[f32]) -> Res<Vec<String>> {
    let rows = client.query(
        "SELECT pk FROM memory_spans WHERE space_id = $1 AND user_id = $2 \
         ORDER BY embedding <=> $3 LIMIT 10",
        &[
            &SPACE,
            &format!("u{user}"),
            &pgvector::Vector::from(query.to_vec()),
        ],
    )?;
    Ok(rows.iter().map(|row| row.get(0)).collect())
}

fn percentile(values: &mut [f64], p: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values
        .get(((values.len() as f64 - 1.0) * p).round() as usize)
        .copied()
        .unwrap_or(0.0)
}
