use finch_memory::{
    build_context, ingest_episode, ActorKind, ChunkOptions, ContextOptions, EpisodeInput,
    MemoryScope, SourceKind, SpanSearchHit, Visibility,
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

const META_KEYS: &[&str] = &[
    "key",
    "pr_number",
    "meeting_id",
    "thread_id",
    "channel",
    "space",
    "project",
    "team",
    "owner_team",
    "customer_company",
    "related_account",
    "call_type",
    "issue_type",
    "status",
    "priority",
    "severity",
    "state",
    "author",
    "creator",
    "reporter",
    "assignee",
    "redwood_owner",
    "mailbox_owner",
    "created_at",
    "recorded_at",
    "first_email_at",
    "last_email_at",
    "updated_at",
    "last_updated",
    "merged_at",
    "due_date",
    "first_message_ts",
    "last_message_ts",
    "original_location",
    "labels",
    "linked_jira",
    "linked_linear",
    "linked_issues",
    "participants",
    "participants_internal",
    "participants_external",
    "redwood_attendees",
    "customer_attendees",
];

fn enterpriserag_value_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(items) => items
            .iter()
            .map(enterpriserag_value_text)
            .collect::<Vec<_>>()
            .join("\n"),
        other => other.to_string(),
    }
}

fn format_unix_ts_date(raw: &str) -> Option<String> {
    let secs = raw.split('.').next()?.parse::<i64>().ok()?;
    if !(1_500_000_000..=2_100_000_000).contains(&secs) {
        return None;
    }
    let days = secs.div_euclid(86_400);

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + i64::from(m <= 2);
    Some(format!("{y:04}-{m:02}-{d:02}"))
}

fn format_meta_value(key: &str, value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            if key.ends_with("_ts") {
                if let Some(date) = format_unix_ts_date(trimmed) {
                    return Some(date);
                }
            }
            Some(trimmed.chars().take(120).collect())
        }
        Value::Array(items) => {
            let vals: Vec<String> = items
                .iter()
                .take(8)
                .filter_map(|item| match item {
                    Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                    Value::Number(_) | Value::Bool(_) => Some(item.to_string()),
                    _ => None,
                })
                .collect();
            if vals.is_empty() {
                None
            } else {
                let mut joined = vals.join(", ");
                if items.len() > 8 {
                    joined.push_str(", ...");
                }
                Some(joined.chars().take(160).collect())
            }
        }
        Value::Number(_) | Value::Bool(_) => {
            let s = value.to_string();
            if key.ends_with("_ts") {
                if let Some(date) = format_unix_ts_date(&s) {
                    return Some(date);
                }
            }
            Some(s)
        }
        Value::Object(_) => None,
    }
}

fn load_doc_text(sources_dir: &Path, rel_path: &str, with_metadata: bool) -> Option<String> {
    let path = sources_dir.join(rel_path);
    if !path.is_file() {
        return None;
    }
    if path.extension().and_then(|v| v.to_str()) == Some("txt") {
        let text = fs::read_to_string(&path).ok()?;
        if with_metadata {
            return Some(format!("[metadata: path={rel_path}]\n{text}"));
        }
        return Some(text);
    }
    let raw = fs::read_to_string(&path).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    let title_field = value.get("title_field_name")?.as_str()?;
    let title = enterpriserag_value_text(value.get(title_field)?);
    let content_fields = value.get("content_field_names")?.as_array()?;
    if content_fields.is_empty() {
        return None;
    }
    let content_field_set: HashSet<&str> =
        content_fields.iter().filter_map(Value::as_str).collect();
    let mut content = Vec::new();
    for field in content_fields {
        let field = field.as_str()?;
        let field_value = value.get(field)?;
        if content_fields.len() == 1 {
            content.push(enterpriserag_value_text(field_value));
        } else {
            content.push(format!(
                "{field}:\n{}",
                enterpriserag_value_text(field_value)
            ));
        }
    }
    let body = format!("{title}\n\n{}", content.join("\n\n"));
    if !with_metadata {
        return Some(body);
    }
    let mut meta_parts = vec![format!("path={rel_path}")];
    for &key in META_KEYS {
        if content_field_set.contains(key) {
            continue;
        }
        if let Some(val) = value.get(key).and_then(|v| format_meta_value(key, v)) {
            meta_parts.push(format!("{key}={val}"));
        }
    }
    Some(format!("[metadata: {}]\n{body}", meta_parts.join(" | ")))
}

fn parse_prior_hits(body: &str) -> Vec<(String, String, usize, f32)> {
    let mut out = Vec::new();
    let mut cur_span: Option<String> = None;
    let mut cur_source: Option<String> = None;
    let mut cur_idx: Option<usize> = None;
    let mut cur_score: Option<f32> = None;
    let flush = |out: &mut Vec<(String, String, usize, f32)>,
                 span: &mut Option<String>,
                 source: &mut Option<String>,
                 idx: &mut Option<usize>,
                 score: &mut Option<f32>| {
        if let (Some(sp), Some(src)) = (span.take(), source.take()) {
            out.push((
                sp,
                src,
                idx.take().unwrap_or(0),
                score.take().unwrap_or(0.0),
            ));
        } else {
            *span = None;
            *source = None;
            *idx = None;
            *score = None;
        }
    };
    for line in body.lines() {
        if let Some(rest) = line.strip_prefix("### Memory ") {
            flush(
                &mut out,
                &mut cur_span,
                &mut cur_source,
                &mut cur_idx,
                &mut cur_score,
            );
            cur_span = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("source_id: ") {
            cur_source = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("span_index: ") {
            cur_idx = rest.trim().parse::<usize>().ok();
        } else if let Some(rest) = line.strip_prefix("score: ") {
            cur_score = rest.trim().parse::<f32>().ok();
        }
    }
    flush(
        &mut out,
        &mut cur_span,
        &mut cur_source,
        &mut cur_idx,
        &mut cur_score,
    );
    out
}

fn order_source_spans(
    spans: Vec<finch_memory::SpanRecord>,
    prior_span_id: &str,
    prior_span_index: usize,
    score: f32,
) -> Vec<SpanSearchHit> {
    if spans.is_empty() {
        return Vec::new();
    }
    let prior_idx = spans
        .iter()
        .position(|s| s.id == prior_span_id)
        .or_else(|| Some(prior_span_index.min(spans.len() - 1)));
    let mut order = Vec::with_capacity(spans.len());
    let mut seen = HashSet::new();

    if seen.insert(0) {
        order.push(0);
    }
    if let Some(idx) = prior_idx {
        if seen.insert(idx) {
            order.push(idx);
        }
        if idx > 0 && seen.insert(idx - 1) {
            order.push(idx - 1);
        }
        if idx + 1 < spans.len() && seen.insert(idx + 1) {
            order.push(idx + 1);
        }
    }
    for idx in 0..spans.len() {
        if seen.insert(idx) {
            order.push(idx);
        }
    }
    let mut by_idx: Vec<Option<finch_memory::SpanRecord>> = spans.into_iter().map(Some).collect();
    order
        .into_iter()
        .filter_map(|idx| by_idx[idx].take())
        .map(|span| SpanSearchHit { span, score })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: hydrate_erag_run <src_run_dir> <dst_run_dir> <bench_dir> <budget_tokens> [--with-metadata] [--rerank <file> <min_score> <min_keep> <max_keep>]");
        std::process::exit(2);
    }
    let src_dir = PathBuf::from(&args[1]);
    let dst_dir = PathBuf::from(&args[2]);
    let bench_dir = PathBuf::from(&args[3]);
    let budget: usize = args[4].parse().expect("valid budget_tokens");

    let mut with_metadata = false;
    let mut rerank_path: Option<PathBuf> = None;
    let mut min_score: f64 = 0.0;
    let mut min_keep: usize = 20;
    let mut max_keep: usize = 20;

    let mut i = 5;
    while i < args.len() {
        match args[i].as_str() {
            "--with-metadata" => {
                with_metadata = true;
                i += 1;
            }
            "--rerank" => {
                rerank_path = Some(PathBuf::from(&args[i + 1]));
                min_score = args[i + 2].parse().expect("min_score");
                min_keep = args[i + 3].parse().expect("min_keep");
                max_keep = args[i + 4].parse().expect("max_keep");
                i += 5;
            }
            other => panic!("unknown arg: {other}"),
        }
    }

    let mut rerank_scores: HashMap<String, HashMap<String, f64>> = HashMap::new();
    if let Some(path) = &rerank_path {
        let f = File::open(path).expect("open rerank file");
        for line in BufReader::new(f).lines() {
            let line = line.expect("read rerank line");
            if line.trim().is_empty() {
                continue;
            }
            let row: Value = serde_json::from_str(&line).expect("parse rerank row");
            let cid = row["case_id"].as_str().expect("case_id").to_string();
            let mut map = HashMap::new();
            if let Some(obj) = row["scores"].as_object() {
                for (k, v) in obj {
                    if let Some(s) = v.as_f64() {
                        map.insert(k.clone(), s);
                    }
                }
            }
            rerank_scores.insert(cid, map);
        }
    }

    let sources_dir = bench_dir.join("generated_data").join("sources");
    let uuid_index_raw =
        fs::read_to_string(bench_dir.join("generated_data").join("uuid_index.json"))
            .expect("read uuid_index.json");
    let uuid_index: HashMap<String, String> =
        serde_json::from_str(&uuid_index_raw).expect("parse uuid_index.json");

    for sub in [
        "stages",
        "retrieval",
        "packing",
        "ingest",
        "answers",
        "judgments",
        "scores",
        "reports",
        "failures",
        "caches/llm",
        "official",
    ] {
        fs::create_dir_all(dst_dir.join(sub)).expect("mkdir");
    }
    for file in ["config.json", "manifest.json", "dataset_manifest.json"] {
        let src = src_dir.join(file);
        if src.exists() {
            fs::copy(&src, dst_dir.join(file)).expect("copy metadata");
        }
    }
    for stage in ["prepare.json", "retrieve.json"] {
        let src = src_dir.join("stages").join(stage);
        if src.exists() {
            fs::copy(&src, dst_dir.join("stages").join(stage)).expect("copy stage");
        }
    }
    let src_rows = src_dir.join("retrieval").join("retrieval_rows.jsonl");
    if src_rows.exists() {
        fs::copy(
            &src_rows,
            dst_dir.join("retrieval").join("retrieval_rows.jsonl"),
        )
        .expect("copy retrieval_rows");
    }

    let chunk_options = ChunkOptions::default();
    let mut doc_span_cache: HashMap<String, Vec<finch_memory::SpanRecord>> = HashMap::new();
    let src_packed = File::open(src_dir.join("packing").join("packed_contexts.jsonl"))
        .expect("open packed_contexts.jsonl");
    let dst_packed = File::create(dst_dir.join("packing").join("packed_contexts.jsonl"))
        .expect("create dst packed_contexts.jsonl");
    let mut writer = BufWriter::new(dst_packed);

    let mut total_rows = 0usize;
    let mut total_tokens = 0usize;
    let mut total_included = 0usize;
    let mut total_kept_docs = 0usize;

    for line in BufReader::new(src_packed).lines() {
        let line = line.expect("read line");
        if line.trim().is_empty() {
            continue;
        }
        let mut row: Value = serde_json::from_str(&line).expect("parse row");
        let case_id = row["case_id"].as_str().unwrap_or("").to_string();
        let body = row["context"]["body"].as_str().unwrap_or("");
        let mut prior_hits = parse_prior_hits(body);

        let mut seen = HashSet::new();
        prior_hits.retain(|(_, src, _, _)| seen.insert(src.clone()));

        let ordered_hits: Vec<(String, String, usize, f32)> =
            if let Some(score_map) = rerank_scores.get(&case_id) {
                let mut indexed: Vec<_> = prior_hits
                    .into_iter()
                    .enumerate()
                    .map(|(orig_rank, hit)| {
                        let rscore = score_map.get(&hit.1).copied().unwrap_or(0.0);
                        (orig_rank, rscore, hit)
                    })
                    .collect();
                indexed.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                let mut kept = Vec::new();
                for (_, rscore, hit) in indexed {
                    if kept.len() >= max_keep {
                        break;
                    }
                    if rscore >= min_score || kept.len() < min_keep {
                        kept.push(hit);
                    }
                }
                kept
            } else {
                prior_hits
            };
        total_kept_docs += ordered_hits.len();

        let mut hydrated_hits = Vec::new();
        for (prior_span_id, source_id, prior_span_idx, score) in ordered_hits {
            let spans = doc_span_cache
                .entry(source_id.clone())
                .or_insert_with(|| {
                    let Some(rel_path) = uuid_index.get(&source_id) else {
                        return Vec::new();
                    };
                    let Some(text) = load_doc_text(&sources_dir, rel_path, with_metadata) else {
                        return Vec::new();
                    };
                    ingest_episode(
                        EpisodeInput {
                            id: Some(source_id.clone()),
                            scope: MemoryScope::new("memory"),
                            visibility: Visibility::Shared,
                            policy_tags: Vec::new(),
                            source_kind: SourceKind::Import,
                            actor: ActorKind::External,
                            sequence_no: 0,
                            event_time_ms: None,
                            valid_from_ms: None,
                            valid_to_ms: None,
                            raw_text: text,
                            blob_ref: Some(rel_path.clone()),
                            mime_type: Some("text/plain".to_string()),
                            causal_parent_ids: Vec::new(),
                            metadata_json: None,
                        },
                        0,
                        &chunk_options,
                    )
                    .spans
                })
                .clone();
            hydrated_hits.extend(order_source_spans(
                spans,
                &prior_span_id,
                prior_span_idx,
                score,
            ));
        }

        let packed = build_context(
            &hydrated_hits,
            ContextOptions {
                token_budget: budget,
                include_provenance: true,
            },
        );
        total_rows += 1;
        total_tokens += packed.estimated_tokens;
        total_included += packed.included.len();

        row["budget_tokens"] = json!(budget);
        row["support"] = serde_json::to_value(&packed.support).expect("serialize support");
        row["context"] = serde_json::to_value(&packed).expect("serialize context");
        serde_json::to_writer(&mut writer, &row).expect("write row");
        writer.write_all(b"\n").expect("newline");
    }
    writer.flush().expect("flush");
    println!(
        "Hydrated {total_rows} rows (budget={budget}, meta={with_metadata}): avg_kept_docs={:.1}, avg_tokens={}, avg_spans={:.1}",
        total_kept_docs as f64 / total_rows.max(1) as f64,
        total_tokens / total_rows.max(1),
        total_included as f64 / total_rows.max(1) as f64,
    );
}
