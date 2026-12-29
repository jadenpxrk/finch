//! Load test for one user's state: write claims in batches through the state mutation path, each
//! batch sharing one valid time as one conversation session does, and
//! time a batch write and the two per-question state reads as the claim count grows.
//!
//! cargo run --release --example pg_state_scale -- _ <claims>
//! The store lives in the Postgres server that FINCH_MEMORY_POSTGRES_URL names.
//! PG_STATE_REUSE=1 only times the reads on the Postgres store the last run wrote.

use finch_memory::{
    create_manual_claim, ingest_episode, ActorKind, AnswerReadyStateRequest, BiTemporalQuery,
    ChunkOptions, ClaimKind, ClaimPolarity, EpisodeInput, ManualClaimInput, MemoryScope,
    MemoryStore, SourceKind, StateMutationBatch, Visibility,
};
use std::time::Instant;

const DIM: usize = 64;
const BATCH: usize = 200;

const UPDATES_PER_SLOT: usize = 3;
const QUERIES: usize = 10;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let claims: usize = args.get(2).map_or(Ok(10_000), |v| v.parse())?;
    let scope = MemoryScope::new("state");
    if std::env::var("PG_STATE_REUSE").is_ok_and(|v| v == "1") {
        let store = MemoryStore::open(&finch_memory::PostgresStore::new(
            std::env::var("FINCH_MEMORY_POSTGRES_URL")?,
            "s_state",
        ))?;
        let (rank_ms, project_ms) = time_reads(&store, &scope, claims)?;
        println!(
            "{}",
            serde_json::json!({"claims": claims, "slot_rankings_ms": rank_ms, "answer_projection_ms": project_ms})
        );
        return Ok(());
    }
    let url = std::env::var("FINCH_MEMORY_POSTGRES_URL")?;
    let location = finch_memory::PostgresStore::new(&url, "s_state");
    finch_memory::drop_store(&location)?;
    let store = MemoryStore::create(&location, DIM, false)?;
    let slots = (claims / UPDATES_PER_SLOT).max(1);
    let checkpoints = [1_000, 2_000, 5_000, 10_000, 20_000, 40_000];
    let mut written = 0;
    while written < claims {
        let first = written;
        let episode = ingest_episode(episode_input(&scope, first), 0, &chunking());
        let span_id = episode.spans[0].id.clone();
        let episode_id = episode.episode.id.clone();
        store.append_ingested_episodes_with_embeddings(&[(episode, vec![embedding(first)])])?;
        let batch = (first..(first + BATCH).min(claims))
            .map(|i| claim(&scope, i, i % slots, time_ms(first), &span_id, &episode_id))
            .collect::<Vec<_>>();
        written += batch.len();
        let started = Instant::now();
        store.apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: time_ms(written),
            propagation_seed: format!("batch{first}"),
            max_rule_hops: 3,
            claims: batch,
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })?;
        let write_ms = started.elapsed().as_secs_f64() * 1000.0;
        if checkpoints.contains(&written) || written == claims {
            let (rank_ms, project_ms) = time_reads(&store, &scope, written)?;
            println!(
                "{}",
                serde_json::json!({
                    "claims": written,
                    "batch_write_ms": write_ms,
                    "slot_rankings_ms": rank_ms,
                    "answer_projection_ms": project_ms,
                })
            );
        }
    }
    Ok(())
}

/// Mean milliseconds of the slot-ranking read and the answer-ready projection per question.
fn time_reads(
    store: &MemoryStore,
    scope: &MemoryScope,
    written: usize,
) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let at = Some(time_ms(written));
    let (mut rank_ms, mut project_ms) = (0.0, 0.0);
    for q in 0..QUERIES {
        let question = format!("what is my attr{q}?");
        let started = Instant::now();
        store.query_current_state_slot_rankings(scope, embedding(q), &question, 40, at)?;
        rank_ms += started.elapsed().as_secs_f64() * 1000.0;
        let hits = store.query_spans(scope, embedding(q), 5, at, None)?.hits;
        let started = Instant::now();
        store.project_answer_ready_state(
            scope,
            &AnswerReadyStateRequest {
                projection_seed: "load",
                query_text: &question,
                evidence_hits: &hits,
                selections: &[],
                target_selections: None,
                claim_limit: 256,
                entity_limit: 256,
                temporal: BiTemporalQuery {
                    valid_at_ms: at,
                    transaction_at_ms: None,
                },
            },
        )?;
        project_ms += started.elapsed().as_secs_f64() * 1000.0;
    }
    Ok((rank_ms / QUERIES as f64, project_ms / QUERIES as f64))
}

fn claim(
    scope: &MemoryScope,
    i: usize,
    slot: usize,
    at_ms: i64,
    span_id: &str,
    episode_id: &str,
) -> finch_memory::ClaimRecord {
    create_manual_claim(ManualClaimInput {
        id: Some(format!("claim{i}")),
        scope: scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        claim_text: format!("my attr{slot} is value{i}"),
        subject: Some("user".to_string()),
        predicate: Some(format!("attr{slot}")),
        object_value: Some(format!("value{i}")),
        claim_kind: ClaimKind::Fact,
        cardinality: None,
        polarity: ClaimPolarity::Affirmative,
        source_span_ids: vec![span_id.to_string()],
        source_episode_ids: vec![episode_id.to_string()],
        asserted_by: "user".to_string(),
        confidence: Some(0.9),
        observed_at_ms: at_ms,
        valid_from_ms: Some(at_ms),
        valid_to_ms: None,
    })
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
        event_time_ms: Some(time_ms(i)),
        valid_from_ms: None,
        valid_to_ms: None,
        raw_text: format!("facts batch {i}"),
        blob_ref: None,
        mime_type: None,
        causal_parent_ids: Vec::new(),
        metadata_json: None,
    }
}

fn chunking() -> ChunkOptions {
    ChunkOptions {
        max_chars: 4_000,
        overlap_chars: 0,
        chunker_version: "load".to_string(),
    }
}

fn time_ms(i: usize) -> i64 {
    1_700_000_000_000 + i as i64 * 1_000
}

fn embedding(seed: usize) -> Vec<f32> {
    (0..DIM)
        .map(|d| (((seed * 31 + d * 17) % 97) as f32 / 97.0) - 0.5)
        .collect()
}
