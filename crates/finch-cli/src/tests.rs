use super::*;
use crate::commands::*;
use crate::context::*;
use crate::dates::*;
use crate::ingest::*;
use crate::links::*;
use finch_memory::{
    ingest_episode, lexical_terms, ActorKind, ChunkOptions, EpisodeInput, IndexedSource,
    SourceKind, SourceLexicalIndex, SourceLexicalIndexBuilder, SpanSearchHit, Visibility,
};
use finch_types::Status;
use std::collections::BTreeSet;
use std::path::Path;

#[test]
fn best_first_keeps_the_highest_scores_and_breaks_ties_by_order() {
    assert_eq!(best_first(&[0.2, 0.9, 0.5, 0.9], 3), vec![1, 3, 2]);
    assert_eq!(best_first(&[0.1], 5), vec![0]);
}

#[test]
fn dates_round_trip_and_reject_bad_values() {
    for date in ["1970-01-01", "2000-02-29", "2026-10-27"] {
        assert_eq!(format_date(parse_date(date).unwrap()), date);
    }
    assert_eq!(parse_date("2026-13-01"), None);
    assert_eq!(
        first_date("notes from 2025-03-04 and 2024-01-01"),
        parse_date("2025-03-04")
    );
    let morning = parse_date("2026-05-01T10:00").unwrap();
    let afternoon = parse_date("2026-05-01T14:30:15Z").unwrap();
    assert!(morning < afternoon);
    assert_eq!(format_date(morning), "2026-05-01 10:00:00");
    assert_eq!(format_date(afternoon), "2026-05-01 14:30:15");
    assert_eq!(format_date(parse_date("2026-05-01").unwrap()), "2026-05-01");
    assert!(afternoon <= parse_date_bound("2026-05-01", true).unwrap());
    let plus_two = parse_date("2026-05-01T10:00+02:00").unwrap();
    let nine_utc = parse_date("2026-05-01T09:00Z").unwrap();
    assert!(plus_two < nine_utc);
    let late_minus_two = parse_date("2026-05-01T23:30-02:00").unwrap();
    assert!(late_minus_two > parse_date_bound("2026-05-01", true).unwrap());
    assert_eq!(
        first_date("logged 2026-05-01T10:00+02:00 in EU"),
        Some(plus_two)
    );
    let early_ms = parse_date("2026-05-01T10:00:00.100Z").unwrap();
    let half_sec = parse_date("2026-05-01T10:00:00.5Z").unwrap();
    let late_ms = parse_date("2026-05-01T10:00:00.900Z").unwrap();
    assert!(early_ms < half_sec && half_sec < late_ms);
    assert_eq!(half_sec - early_ms, 400);
    assert_eq!(late_ms - early_ms, 800);
    assert_eq!(parse_date("2026-05-01T10:00junk"), None);
    assert_eq!(parse_date("2026-05-01junk"), None);
    assert_eq!(parse_date("2026-05-01T-1:00"), None);
    assert_eq!(parse_date("2026-05-01T10:-5"), None);
    assert_eq!(parse_date("2026-05-01T10:00+24:00"), None);
    assert_eq!(parse_date("2026-05-01T10:00+1€"), None);
    assert_eq!(parse_date("2026-02-29"), None);
    assert_eq!(parse_date("2026-04-31"), None);
    assert!(parse_date("2024-02-29").is_some());
}

#[test]
fn document_reads_header_fields_then_falls_back_to_the_file() {
    let doc = Document::read(
        Path::new("jira/ops/ticket.txt"),
        "id: T-1\ntitle: Disk full on db-3\ncreated: 2026-05-01T10:00\n\nbody".to_string(),
    );
    assert_eq!(
        (doc.id.as_str(), doc.title.as_str(), doc.directory.as_str()),
        ("T-1", "Disk full on db-3", "jira/ops")
    );
    assert_eq!(doc.date_ms, parse_date("2026-05-01T10:00"));
    assert_eq!(doc.text, "body");

    let doc = Document::read(
        Path::new("slack/eng/2026-02-03-standup.txt"),
        "eng\nAda: the rollout of version 4 starts Monday".to_string(),
    );
    assert_eq!(doc.id, "slack/eng/2026-02-03-standup");
    assert_eq!(
        split_header("Ada: hi\nBo: ok"),
        (Vec::new(), "Ada: hi\nBo: ok")
    );
    let (fields, body) = split_header("id: x\npath: a/b\n\nfirst line\n");
    assert_eq!((fields.len(), body), (2, "first line\n"));
    let chat = "Ada: we ship Friday\nBo: ok\n\nAda: done\n";
    assert_eq!(split_header(chat), (Vec::new(), chat));
    assert_eq!(doc.title, "eng — 2026 02 03 standup");
    assert_eq!(doc.date_ms, parse_date("2026-02-03"));
}

#[test]
fn files_with_one_name_get_separate_ids_and_a_repeated_id_header_is_an_error() {
    let mut ids = BTreeSet::new();
    let mut read = |path: &str, text: &str| {
        let mut document = Document::read(Path::new(path), text.to_string());
        keep_id_unique(&mut ids, &mut document, Path::new(path)).map(|()| document.id)
    };
    assert_eq!(read("a/report.md", "notes").unwrap(), "a/report");
    assert_eq!(read("a/report.txt", "notes").unwrap(), "a/report.txt");
    assert_eq!(read("jira/one.txt", "id: T-1\n\nbody").unwrap(), "T-1");
    let repeated = read("jira/two.txt", "id: T-1\n\nbody").unwrap_err();
    assert!(
        repeated.message().contains("T-1") && repeated.message().contains("jira/two.txt"),
        "{}",
        repeated.message()
    );
    assert_eq!(read("T-1.txt", "notes").unwrap(), "T-1.txt");
}

#[test]
fn a_bare_double_dash_ends_the_flags() {
    let args = ["--limit", "5", "--", "--force", "push"].map(String::from);
    let options = Options::parse(&args).unwrap();
    assert_eq!(options.flag("limit"), Some("5"));
    assert_eq!(options.text(), "--force push");
}

#[test]
fn matching_paragraphs_keep_short_paragraphs_whole_and_trim_long_ones() {
    let long = (0..20).map(|n| format!("row {n}")).collect::<Vec<_>>();
    let mut lines = vec!["alpha one", "beta two", ""];
    lines.extend(long.iter().map(String::as_str));
    lines[10] = "row KESTREL";
    let output = matching_paragraphs(&lines, "kestrel").unwrap();
    assert!(!output.contains("alpha"));
    assert!(
        output.contains("row KESTREL") && output.contains("row 5") && !output.contains("row 0")
    );
    assert!(matching_paragraphs(&lines, "beta")
        .unwrap()
        .contains("alpha one"));
}

#[test]
fn sort_by_date_orders_newest_or_oldest_with_deterministic_ties() {
    let date_of = |id: &str| match id {
        "t1" | "t2" => parse_date("2025-01-01"),
        "new" => parse_date("2026-03-01"),
        _ => None,
    };
    let mut newest = ["t1", "none", "t2", "new"].map(String::from).to_vec();
    sort_by_date(&mut newest, date_of, false);
    assert_eq!(newest, ["new", "t2", "t1", "none"]);

    let mut oldest = ["new", "t2", "none", "t1"].map(String::from).to_vec();
    sort_by_date(&mut oldest, date_of, true);
    assert_eq!(oldest, ["t1", "t2", "new", "none"]);

    assert!(apply_sort_flag(&mut oldest, Some("bogus"), date_of).is_err());
}

#[test]
fn grep_lexical_terms_strips_regex_escape_tokens() {
    assert_eq!(grep_lexical_terms(r"\bPROJ-104\b"), ["proj", "104"]);
    assert_eq!(
        grep_lexical_terms(r"cache\.entries\s+\d+"),
        ["cache", "entries"]
    );
    assert_eq!(
        grep_lexical_terms(r"(?i)[Rr]etry[^\n]{0,120}(policy|limit)"),
        ["retry", "policy", "limit"]
    );
}

#[test]
fn document_prefers_updated_date_and_preserves_extra_metadata() {
    let doc = Document::read(
        Path::new("docs/conventions.md"),
        "id: doc_1\ntitle: Event conventions\ncreated_at: 2025-02-05\nlast_updated: 2025-03-01\nstatus: published\nrelated_pages: adr-1\n\nbody text"
            .to_string(),
    );
    assert_eq!(doc.date_ms, parse_date("2025-03-01"));
    assert!(doc.metadata.contains("created_at: 2025-02-05"));
    assert!(doc.metadata.contains("last_updated: 2025-03-01"));
    assert!(doc.metadata.contains("related_pages: adr-1"));
    assert!(!doc.metadata.contains("title:"));
}

#[test]
fn fuse_source_rankings_combines_dense_and_lexical_deterministically() {
    let dense = ["a", "b", "c"].map(String::from);
    let lexical = ["b", "d", "a"].map(String::from);
    let fused = fuse_source_rankings(&[&dense, &lexical], 3);
    assert_eq!(fused, ["b", "a", "d"]);
}

#[test]
fn matching_paragraphs_supports_regex_and_falls_back_to_literal() {
    let lines = ["cost is $25 per seat", "", "enabled automatic failover", ""];
    assert!(matching_paragraphs(&lines, "fallback|failover")
        .unwrap()
        .contains("automatic failover"));
    assert!(matching_paragraphs(&lines, "$25")
        .unwrap()
        .contains("$25 per seat"));
    assert!(matching_paragraphs(&lines, "[unclosed")
        .unwrap()
        .contains("no paragraph contains"));
}

#[test]
fn interleave_unique_many_preserves_all_rankings_without_duplicates() {
    let a = ["x", "y", "z"].map(String::from);
    let b = ["y", "w", "v"].map(String::from);
    let c = ["q", "x", "r"].map(String::from);
    assert_eq!(
        interleave_unique_many(&[&a, &b, &c], 5),
        ["x", "y", "q", "w", "z"]
    );
}

#[test]
fn extract_cross_references_finds_code_refs_and_unicode_slugs() {
    let meta = "created_at: 2024-08-19\nlinked_issue: ENG-205\nrelated_pages: wiki://eng/diseño-protocolo-streaming-v1";
    let body = "See PR-1024, PR #2048, CASE #402, and doc_abc123def4567890 for context.";
    let refs = extract_cross_references(meta, body);
    assert!(refs.contains(&"ENG-205".to_string()));
    assert!(refs.contains(&"PR-1024".to_string()));
    assert!(refs.contains(&"PR-2048".to_string()));
    assert!(refs.contains(&"CASE-402".to_string()));
    assert!(refs.contains(&"diseño-protocolo-streaming-v1".to_string()));
    assert!(!refs.iter().any(|r| r.starts_with("doc_")));
    assert!(!refs.contains(&"2024-08-19".to_string()));
}

#[test]
fn mean_unit_vector_averages_and_normalizes() {
    let avg = mean_unit_vector(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
    assert!((avg[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
    assert!((avg[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
    assert!(mean_unit_vector(&[]).is_none());
}

#[test]
fn grep_count_header_marks_exhaustive_only_on_complete_full_scan() {
    let full = grep_count_header(13, 180, "documents in folder", 180, true, 0);
    assert!(full.contains("exhaustive across all 180 documents in scope"));
    let incomplete = grep_count_header(13, 178, "documents in folder", 180, true, 2);
    assert!(!incomplete.contains("exhaustive"));
    assert!(incomplete.contains("2 candidate documents failed to load"));
    let prefiltered = grep_count_header(13, 180, "best keyword matches", 15_000, false, 0);
    assert!(!prefiltered.contains("exhaustive across"));
    assert!(prefiltered.contains("keyword-prefiltered, not a full regex scan"));
    let capped = grep_count_header(
        420,
        GREP_CANDIDATES,
        "best keyword matches",
        15_000,
        false,
        0,
    );
    assert!(capped.contains("keyword-prefiltered cap reached"));
    let lex_note = sort_cap_note(Some("oldest"), FILTERED_CANDIDATES, true, false, false).unwrap();
    assert!(lex_note.contains("keyword cap reached"));
    let rrf_note = sort_cap_note(Some("oldest"), FILTERED_CANDIDATES, false, false, true).unwrap();
    assert!(rrf_note.contains("hybrid fusion cap reached"));
    let dense_note = sort_cap_note(Some("oldest"), 10, false, true, false).unwrap();
    assert!(dense_note.contains("vector retrieval cap reached"));
    assert!(sort_cap_note(Some("oldest"), FILTERED_CANDIDATES, false, false, false).is_none());
    assert!(sort_cap_note(None, FILTERED_CANDIDATES, true, true, true).is_none());
    let mut natural = ["turn_10", "turn_2", "turn_1"].map(String::from);
    sort_by_date(&mut natural, |_| Some(1_000), true);
    assert_eq!(natural, ["turn_1", "turn_2", "turn_10"]);
    let long_a = "a".repeat(200);
    let long_b = "b".repeat(200);
    let rendered = format_context_sections(
        &[
            ("doc_1".to_string(), vec![long_a.as_str()]),
            ("doc_2".to_string(), vec![long_b.as_str()]),
        ],
        120,
    );
    assert!(rendered.contains("## doc_1") && rendered.contains("## doc_2"));
}

#[test]
fn rerank_body_preserves_all_passages_and_interleaves_expansion_dense_hits() {
    let p1 = format!("{} FIRST_NEEDLE {}", "a ".repeat(450), "tail ".repeat(40));
    let p2 = format!("{} SECOND_NEEDLE {}", "b ".repeat(450), "tail ".repeat(40));
    let p3 = format!("{} THIRD_NEEDLE {}", "c ".repeat(450), "tail ".repeat(40));
    let q_terms = lexical_terms("first_needle second_needle third_needle");
    let rerank_body =
        format_rerank_body(&[&p1, &p2, &p3], &q_terms, None, RERANK_DOC_CHARS, None).0;
    assert!(rerank_body.chars().count() <= RERANK_DOC_CHARS);
    assert!(rerank_body.contains("FIRST_NEEDLE"), "got: {rerank_body}");
    assert!(rerank_body.contains("SECOND_NEEDLE"), "got: {rerank_body}");
    assert!(rerank_body.contains("THIRD_NEEDLE"), "got: {rerank_body}");
    let dummy_hit = |id: &str| {
        let mut span = ingest_episode(
            EpisodeInput {
                id: Some(id.to_string()),
                scope: MemoryScope::new("test"),
                visibility: Visibility::Shared,
                policy_tags: Vec::new(),
                source_kind: SourceKind::Import,
                actor: ActorKind::External,
                sequence_no: 1,
                event_time_ms: None,
                valid_from_ms: None,
                valid_to_ms: None,
                raw_text: id.to_string(),
                blob_ref: None,
                mime_type: None,
                causal_parent_ids: Vec::new(),
                metadata_json: None,
            },
            1,
            &ChunkOptions::default(),
        )
        .spans
        .pop()
        .unwrap();
        span.id = id.to_string();
        SpanSearchHit { span, score: 0.1 }
    };
    let merged = interleave_dense_hits(vec![
        vec![dummy_hit("p0"), dummy_hit("p1"), dummy_hit("shared")],
        vec![dummy_hit("e0"), dummy_hit("shared")],
    ]);
    let merged_ids = merged
        .iter()
        .map(|h| h.span.id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(merged_ids, ["p0", "e0", "p1", "shared"]);
}

#[test]
fn backlinks_and_shared_metadata_link_docs_across_sources_deterministically() {
    let dir = std::env::temp_dir().join(format!("finch_cli_backlinks_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    builder
        .add_source(IndexedSource {
            source_id: "spec-eng-205",
            title: "ENG-205 Streaming Protocol Rollout",
            metadata:
                "project: Aurora Core\nstatus: active\nestado: activo\nupdated_at: 2026-03-01",
            directory: "confluence",
            body: "Initial protocol specification.",
            date_ms: Some(1_000),
            summary: "",
            span_ids: vec!["s1".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "slack-eng-update",
            title: "Rollout update",
            metadata: "status: active\nestado: activo",
            directory: "slack",
            body: "We shipped the fix for ENG-205 in canary.",
            date_ms: Some(3_000),
            summary: "",
            span_ids: vec!["s2".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "spec-followup",
            title: "Followup",
            metadata: "status: active\nestado: activo",
            directory: "confluence",
            body: "Notes on ENG-205.",
            date_ms: Some(2_000),
            summary: "",
            span_ids: vec!["s3".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "gmail-aurora-budget",
            title: "Q2 Budget",
            metadata: "project: Aurora Core\nstatus: active\nestado: activo",
            directory: "gmail",
            body: "Budget approval for next quarter.",
            date_ms: Some(4_000),
            summary: "",
            span_ids: vec!["s4".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "jira-unrelated",
            title: "Office snacks",
            metadata: "status: active\nestado: activo",
            directory: "jira",
            body: "Restock espresso beans.",
            date_ms: Some(5_000),
            summary: "",
            span_ids: vec!["s5".to_string()],
        })
        .unwrap();
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();

    let all =
        resolve_backlinks_and_shared(&index, "spec-eng-205", 10, &BTreeSet::new(), false).unwrap();
    let ids = all.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>();
    assert_eq!(
        ids,
        ["slack-eng-update", "spec-followup", "gmail-aurora-budget"]
    );
    assert!(all[0].1.contains("ENG-205"));
    assert!(all[2].1.contains("project: Aurora Core"));

    let strict =
        resolve_backlinks_and_shared(&index, "spec-eng-205", 10, &BTreeSet::new(), true).unwrap();
    let strict_ids = strict.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>();
    assert_eq!(strict_ids, ["slack-eng-update", "spec-followup"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn best_line_ignores_corpus_stopwords_and_prefers_denser_rare_term_matches() {
    let dir = std::env::temp_dir().join(format!("finch_cli_best_line_idf_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    for i in 0..4 {
        builder
            .add_source(IndexedSource {
                source_id: &format!("bg_{i}"),
                title: "bg",
                metadata: "",
                directory: "docs",
                body: "what is the for your plan que es para con",
                date_ms: None,
                summary: "",
                span_ids: vec![format!("s_{i}")],
            })
            .unwrap();
    }
    let doc = "\
Opening boilerplate line with nothing relevant.
This is the answer for what you can do with all of your plans and ideas.
Target stop: Coral Street diner on day 3.
Longer verbose note about Coral Street diner on day 3 with lots of extra filler words that add no value.";
    builder
        .add_source(IndexedSource {
            source_id: "target",
            title: "t",
            metadata: "",
            directory: "docs",
            body: doc,
            date_ms: None,
            summary: "",
            span_ids: vec!["s_t".to_string()],
        })
        .unwrap();
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();
    let terms = lexical_terms("What is the Coral Street plan for your trip?");
    assert_eq!(
        best_line(doc, &terms, Some(&index)),
        "Target stop: Coral Street diner on day 3."
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rerank_window_anchors_on_rare_term_and_fuse_rerank_order_blends_ranks() {
    let text = format!(
        "Our policy overview covers general rules. {} Specific requirement ENG205 uses 300ms timeout. {}",
        "filler text ".repeat(55),
        "tail ".repeat(40)
    );
    let q_terms = lexical_terms("policy ENG205 timeout");
    let terms = excerpt_query_terms(&q_terms, None);
    let rare = BTreeSet::from(["eng205".to_string()]);
    let win = window_around_match(&text, &terms, Some(&rare), 160);
    assert!(win.contains("ENG205 uses 300ms"), "got: {win}");

    let mut scores = vec![0.0_f32; 100];
    for (i, s) in scores.iter_mut().enumerate() {
        *s = 0.01 * (100 - i) as f32 / 100.0;
    }
    scores[90] = 0.95;
    scores[0] = 0.20;
    for idx in [10, 20, 30, 40, 50, 60, 70, 80] {
        scores[idx] = 0.50;
    }
    let fused = fuse_rerank_order(&scores, 10);
    assert_eq!(fused[0], 90);
    let pos_90 = fused.iter().position(|&i| i == 90).unwrap();
    let pos_0 = fused.iter().position(|&i| i == 0).unwrap();
    assert!(pos_90 < pos_0, "got: {fused:?}");

    let flat = fuse_rerank_order(&[0.5, 0.5, 0.5, 0.5], 4);
    assert_eq!(flat, vec![0, 1, 2, 3]);

    let docs = (0..120).map(|i| format!("doc_{i:03}")).collect::<Vec<_>>();
    let batch_sizes = std::sync::Mutex::new(Vec::new());
    let batched = rerank_strided_batches(&docs, None, 60, |batch| {
        batch_sizes.lock().unwrap().push(batch.len());
        Ok(batch
            .iter()
            .map(|d| d.strip_prefix("doc_").unwrap().parse::<f32>().unwrap())
            .collect())
    })
    .unwrap()
    .scores;
    let sizes = batch_sizes.lock().unwrap().clone();
    assert!(
        sizes.len() >= 2 && sizes.iter().all(|&s| s <= 60),
        "{sizes:?}"
    );
    assert_eq!(batched.len(), 120);
    assert_eq!(batched[0], 0.0);
    assert_eq!(batched[1], 1.0);
    assert_eq!(batched[119], 119.0);
}

#[test]
fn mmr_diversifies_near_duplicates_and_first_date_parses_numeric_formats() {
    let doc_a = "USER: Deployed aurora gateway cluster east with canary rollback threshold 250ms.";
    let doc_a_dup =
        "USER: Deployed aurora gateway cluster east with canary rollback threshold 250ms today.";
    let doc_b =
        "USER: Updated billing invoice schedule for Redwood Private on-prem backup signing.";
    let fps = [doc_a, doc_a_dup, doc_b]
        .map(|doc| evidence_fingerprint(doc, None))
        .to_vec();
    assert_eq!(mmr_select_indices(&[0, 1, 2], &fps, 2), vec![0, 2]);
    assert_eq!(mmr_select_indices(&[0, 1, 2], &fps, 3), vec![0, 2, 1]);

    assert_eq!(
        first_date("Meeting held on 2025/01/15 with ops team."),
        parse_date("2025-01-15")
    );
    assert_eq!(
        first_date("Audit completed 2025.03.31."),
        parse_date("2025-03-31")
    );
    assert_eq!(first_date("v1-2025.3.1"), None);
}

#[test]
fn rerank_strided_batches_handles_empty_calibrates_drift_and_isolates_flat_batch() {
    let empty = rerank_strided_batches(&[], None, 60, |_| {
        Err(Status::invalid_argument("empty documents"))
    });
    assert_eq!(empty.unwrap().scores, Vec::<f32>::new());

    let docs = (0..120).map(|i| format!("doc_{i:03}")).collect::<Vec<_>>();
    let drift = rerank_strided_batches(&docs, None, 60, |batch| {
        let has_doc_1 = batch.iter().any(|d| d == "doc_001");
        let bias = if has_doc_1 { 0.40_f32 } else { 0.0 };
        Ok(batch
            .iter()
            .map(|d| {
                let idx = d.strip_prefix("doc_").unwrap().parse::<usize>().unwrap();
                let base = match idx {
                    2 => 0.70,
                    3 => 0.50,
                    _ => (120 - idx) as f32 * 0.002,
                };
                base + bias
            })
            .collect())
    })
    .unwrap()
    .scores;
    assert!(
        drift[2] > drift[3],
        "drift[2]={} should beat drift[3]={}",
        drift[2],
        drift[3]
    );

    let partial_flat = rerank_strided_batches(&docs, None, 60, |batch| {
        let has_doc_1 = batch.iter().any(|d| d == "doc_001");
        if !has_doc_1 {
            return Ok(vec![0.0_f32; batch.len()]);
        }
        Ok(batch
            .iter()
            .map(|d| if d == "doc_001" { -0.3_f32 } else { -8.5_f32 })
            .collect())
    })
    .unwrap()
    .scores;
    assert!(
        partial_flat[1] > partial_flat[2],
        "real negative logit {} must beat failed flat batch {}",
        partial_flat[1],
        partial_flat[2]
    );
}

#[test]
fn evidence_fingerprint_keeps_yaml_preface_and_assistant_updates() {
    let yaml = "service: aurora_gateway\ncluster: east_primary\nuser: postgres\nport: 5432\n";
    let fp = evidence_fingerprint(yaml, None);
    assert!(
        fp.contains("aurora_gateway") || fp.contains("aurora"),
        "{fp:?}"
    );

    let jan = "USER: What is our current failover SLA and primary owner?\nASSISTANT: 300ms latency budget owned by Alice Martinez in Boston.";
    let jun = "USER: What is our current failover SLA and primary owner?\nASSISTANT: 50ms latency budget owned by Robert Chen in Seattle.";
    let sim = jaccard_similarity(
        &evidence_fingerprint(jan, None),
        &evidence_fingerprint(jun, None),
    );
    assert!(sim < 0.55, "assistant update collapsed with sim={sim}");
}

#[test]
fn resolve_references_finds_ticket_beyond_200_alphabetical_docs() {
    let dir =
        std::env::temp_dir().join(format!("finch_cli_ticket_200_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    for i in 0..210 {
        let id = format!("aaa_doc_{i:03}");
        builder
            .add_source(IndexedSource {
                source_id: &id,
                title: "General notes",
                metadata: "",
                directory: "docs",
                body: "The eng team tracked 100 metrics across services.",
                date_ms: Some(1_000),
                summary: "",
                span_ids: vec![format!("s_{i}")],
            })
            .unwrap();
    }
    builder
        .add_source(IndexedSource {
            source_id: "zzz_jira/ENG-100",
            title: "ENG-100 Auth Token Rotation",
            metadata: "ticket: ENG-100",
            directory: "jira",
            body: "Auth token rotation ticket ENG-100 details.",
            date_ms: Some(2_000),
            summary: "",
            span_ids: vec!["s_ticket".to_string()],
        })
        .unwrap();
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();
    let linked = resolve_references(
        &index,
        "zzz_note",
        "",
        "Follow up on ENG-100 before launch.",
        5,
        true,
    )
    .unwrap();
    assert_eq!(
        linked,
        vec![("zzz_jira/ENG-100".to_string(), "ENG-100".to_string())]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn add_and_search_without_embed_command_runs_fully_locally() {
    let base = std::env::temp_dir().join(format!(
        "finch_cli_local_lexical_add_{}",
        std::process::id()
    ));
    let docs_dir = base.join("docs");
    let index_dir = base.join("index");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(docs_dir.join("granola")).unwrap();
    std::fs::write(
        docs_dir.join("granola/standup.md"),
        "title: Weekly Standup\ndate: 2025-07-16\n\nShip local lexical mode without embeddings.\n",
    )
    .unwrap();
    std::fs::write(
        docs_dir.join("granola/retro.md"),
        "title: Sprint Retro\ndate: 2025-07-17\n\nPostmortem action items for canary rollout.\n",
    )
    .unwrap();
    let docs_arg = docs_dir.display().to_string();
    let add_opts = parse_opts(&[&docs_arg]);
    if let Ok(url) = std::env::var("FINCH_MEMORY_TEST_POSTGRES_URL") {
        let store_cfg = PostgresStore::new(&url, "t_cli_local_lexical_add");
        let _ = finch_memory::drop_store(&store_cfg);
        let settings = Settings {
            store: store_cfg.clone(),
            index_dir: index_dir.clone(),
            scope: MemoryScope::new("local"),
            embed_command: None,
            rerank_command: None,
            expand_command: None,
            extract_command: None,
            consolidate_command: None,
        };
        let added = add(&settings, &add_opts).unwrap();
        assert!(added.contains("added 2 documents"), "{added}");
        let memory = Memory::open(settings).unwrap();
        let found = find(&memory, &parse_opts(&["lexical", "mode"])).unwrap();
        assert!(found.contains("granola/standup"), "{found}");
        let ctx = context(
            &memory,
            &parse_opts(&["--alt", "canary rollout", "local lexical mode"]),
        )
        .unwrap();
        assert!(
            ctx.contains("Ship local lexical mode without embeddings")
                && ctx.contains("Postmortem action items for canary rollout"),
            "{ctx}"
        );
        let shown = show(&memory, &parse_opts(&["granola/standup", "granola/retro"])).unwrap();
        assert!(
            shown.contains("Weekly Standup") && shown.contains("Sprint Retro"),
            "{shown}"
        );
        let sim = similar(&memory, &parse_opts(&["granola/standup"])).unwrap();
        assert!(!sim.contains("error:"), "{sim}");
        let _ = finch_memory::drop_store(&store_cfg);
    } else {
        let settings = Settings {
            store: PostgresStore::new("postgres://finch@127.0.0.1:1/finch", "t_cli_no_embed"),
            index_dir,
            scope: MemoryScope::new("local"),
            embed_command: None,
            rerank_command: None,
            expand_command: None,
            extract_command: None,
            consolidate_command: None,
        };
        let err = add(&settings, &add_opts).unwrap_err();
        assert!(
            !err.message().contains("FINCH_EMBED_COMMAND"),
            "add should not require FINCH_EMBED_COMMAND: {err}"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn exclude_flag_omits_documents_from_find_and_context() {
    let Ok(url) = std::env::var("FINCH_MEMORY_TEST_POSTGRES_URL") else {
        return;
    };
    let base = std::env::temp_dir().join(format!("finch_cli_exclude_{}", std::process::id()));
    let docs_dir = base.join("docs");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(docs_dir.join("notes")).unwrap();
    std::fs::write(
        docs_dir.join("notes/a.md"),
        "title: Canary A\ndate: 2025-07-16\n\nCanary rollout threshold alpha.\n",
    )
    .unwrap();
    std::fs::write(
        docs_dir.join("notes/b.md"),
        "title: Canary B\ndate: 2025-07-17\n\nCanary rollout threshold beta.\n",
    )
    .unwrap();
    let store_cfg = PostgresStore::new(&url, "t_cli_exclude_flag");
    let _ = finch_memory::drop_store(&store_cfg);
    let settings = Settings {
        store: store_cfg.clone(),
        index_dir: base.join("index"),
        scope: MemoryScope::new("local"),
        embed_command: None,
        rerank_command: None,
        expand_command: None,
        extract_command: None,
        consolidate_command: None,
    };
    let docs_arg = docs_dir.display().to_string();
    add(&settings, &parse_opts(&[&docs_arg])).unwrap();
    let memory = Memory::open(settings).unwrap();
    let found = find(
        &memory,
        &parse_opts(&["--exclude", "notes/a", "canary", "rollout"]),
    )
    .unwrap();
    assert!(
        !found.contains("notes/a") && found.contains("notes/b"),
        "{found}"
    );
    let ctx = context(
        &memory,
        &parse_opts(&["--exclude", "notes/a", "canary rollout"]),
    )
    .unwrap();
    assert!(
        !ctx.contains("notes/a") && ctx.contains("Canary rollout threshold beta"),
        "{ctx}"
    );
    let _ = finch_memory::drop_store(&store_cfg);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn add_sync_rejects_index_only_combination() {
    let base = std::env::temp_dir().join(format!(
        "finch_cli_sync_reject_combo_{}",
        std::process::id()
    ));
    let docs_dir = base.join("docs");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&docs_dir).unwrap();
    let settings = Settings {
        store: PostgresStore::new("postgres://finch@127.0.0.1:1/finch", "t_cli_sync_combo"),
        index_dir: base.join("index"),
        scope: MemoryScope::new("sync"),
        embed_command: None,
        rerank_command: None,
        expand_command: None,
        extract_command: None,
        consolidate_command: None,
    };
    let docs_arg = docs_dir.display().to_string();
    let opts = parse_opts(&[&docs_arg, "--sync", "--index-only"]);
    let err = add(&settings, &opts).unwrap_err();
    assert_eq!(err.code(), finch_types::StatusCode::InvalidArgument);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn add_sync_noop_and_metadata_only_skip_postgres_writes() {
    let Some((base, docs_dir, settings)) = pg_test_workspace("t_cli_sync_noop", "sync") else {
        return;
    };
    std::fs::write(
        docs_dir.join("alpha.md"),
        "title: Alpha\ndate: 2026-05-01\nstatus: draft\n\nAlpha stable body.\n",
    )
    .unwrap();
    std::fs::write(
        docs_dir.join("beta.md"),
        "title: Beta\ndate: 2026-05-02\n\nBeta stable body.\n",
    )
    .unwrap();
    let docs_arg = docs_dir.display().to_string();
    let sync_opts = parse_opts(&[&docs_arg, "--sync"]);
    let initial = add(&settings, &sync_opts).unwrap();
    assert!(initial.contains("added 2 documents"), "{initial}");

    #[cfg(unix)]
    let manifest_ino = {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(settings.index_dir.join("manifest.json"))
            .unwrap()
            .ino()
    };
    let offline_settings = Settings {
        store: PostgresStore::new("postgres://finch@127.0.0.1:1/finch", "t_cli_sync_noop"),
        index_dir: settings.index_dir.clone(),
        scope: MemoryScope::new("sync"),
        embed_command: Some("exit 1".to_string()),
        rerank_command: None,
        expand_command: None,
        extract_command: None,
        consolidate_command: None,
    };
    let noop = add(&offline_settings, &sync_opts).unwrap();
    assert!(
        noop.contains("0 added/updated, 2 unchanged, 0 deleted"),
        "{noop}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let after_ino = std::fs::metadata(settings.index_dir.join("manifest.json"))
            .unwrap()
            .ino();
        assert_eq!(manifest_ino, after_ino);
    }

    std::fs::write(
        docs_dir.join("alpha.md"),
        "title: Alpha\ndate: 2026-05-01\nstatus: published\n\nAlpha stable body.\n",
    )
    .unwrap();
    let meta_only = add(&offline_settings, &sync_opts).unwrap();
    assert!(
        meta_only.contains("1 added/updated, 1 unchanged, 0 deleted"),
        "{meta_only}"
    );
    let reopened = SourceLexicalIndex::open(&settings.index_dir).unwrap();
    assert!(reopened
        .source_info("alpha")
        .unwrap()
        .metadata
        .contains("status: published"));
    let _ = finch_memory::drop_store(&settings.store);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn add_sync_updates_adds_deletes_and_renames_incrementally() {
    let Some((base, docs_dir, mut settings)) = pg_test_workspace("t_cli_sync_mutate", "sync")
    else {
        return;
    };
    let embed_log = base.join("embed.log");
    for (name, body) in [
        ("keep.md", "title: Keep\n\nKeep original body.\n"),
        ("edit.md", "title: Edit\n\nEdit v1 body.\n"),
        ("drop.md", "title: Drop\n\nDrop body.\n"),
        ("old_name.md", "title: Rename\n\nMoved body.\n"),
    ] {
        std::fs::write(docs_dir.join(name), body).unwrap();
    }
    settings.embed_command = Some(format!(
        "python3 -c 'import json,sys; t=json.load(sys.stdin); open(sys.argv[1],\"a\").write(\"\\n\".join(t)+\"\\n\"); print(json.dumps([[1.0,0.0] for _ in t]))' {}",
        embed_log.display()
    ));
    let docs_arg = docs_dir.display().to_string();
    let sync_opts = parse_opts(&[&docs_arg, "--sync"]);
    add(&settings, &sync_opts).unwrap();
    std::fs::write(&embed_log, "").unwrap();

    std::fs::write(docs_dir.join("edit.md"), "title: Edit\n\nEdit v2 body.\n").unwrap();
    std::fs::write(
        docs_dir.join("added.md"),
        "title: Added\n\nBrand new body.\n",
    )
    .unwrap();
    std::fs::remove_file(docs_dir.join("drop.md")).unwrap();
    std::fs::rename(docs_dir.join("old_name.md"), docs_dir.join("new_name.md")).unwrap();

    let synced = add(&settings, &sync_opts).unwrap();
    assert!(
        synced.contains("3 added/updated, 1 unchanged, 2 deleted"),
        "{synced}"
    );
    let logged = std::fs::read_to_string(&embed_log).unwrap();
    assert!(!logged.contains("Keep original body"), "{logged}");
    assert!(logged.contains("Edit v2 body"), "{logged}");
    assert!(logged.contains("Brand new body"), "{logged}");
    assert!(logged.contains("Moved body"), "{logged}");

    let indexed_ids: BTreeSet<String> = SourceLexicalIndex::open(&settings.index_dir)
        .unwrap()
        .source_ids()
        .map(str::to_string)
        .collect();
    let expected: BTreeSet<String> = ["added", "edit", "keep", "new_name"]
        .map(String::from)
        .into_iter()
        .collect();
    assert_eq!(indexed_ids, expected);
    let store = MemoryStore::open(&settings.store).unwrap();
    let pg_spans = store.scan_spans(&settings.scope, 100, None).unwrap();
    let pg_ids: BTreeSet<String> = pg_spans.iter().map(|s| s.source_id.clone()).collect();
    assert_eq!(pg_ids, expected);
    assert!(pg_spans.iter().any(|s| s.text.contains("Edit v2 body")));
    assert!(!pg_spans.iter().any(|s| s.text.contains("Edit v1 body")));
    let _ = finch_memory::drop_store(&settings.store);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn add_sync_delete_only_erases_from_postgres() {
    let Some((base, docs_dir, settings)) = pg_test_workspace("t_cli_sync_delonly", "sync") else {
        return;
    };
    std::fs::write(docs_dir.join("keep.md"), "title: Keep\n\nKeep body.\n").unwrap();
    std::fs::write(docs_dir.join("gone.md"), "title: Gone\n\nGone body.\n").unwrap();
    let docs_arg = docs_dir.display().to_string();
    let sync_opts = parse_opts(&[&docs_arg, "--sync"]);
    add(&settings, &sync_opts).unwrap();
    std::fs::remove_file(docs_dir.join("gone.md")).unwrap();
    let res = add(&settings, &sync_opts).unwrap();
    assert!(
        res.contains("0 added/updated, 1 unchanged, 1 deleted"),
        "{res}"
    );
    let store = MemoryStore::open(&settings.store).unwrap();
    let pg_ids: BTreeSet<String> = store
        .scan_spans(&settings.scope, 100, None)
        .unwrap()
        .into_iter()
        .map(|s| s.source_id)
        .collect();
    assert_eq!(pg_ids, BTreeSet::from(["keep".to_string()]));
    let index = SourceLexicalIndex::open(&settings.index_dir).unwrap();
    assert_eq!(index.source_ids().collect::<Vec<_>>(), vec!["keep"]);
    let _ = finch_memory::drop_store(&settings.store);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn diversify_candidate_pool_defers_near_duplicate_titles_and_backfills_small_corpora() {
    let dir = std::env::temp_dir().join(format!(
        "finch_cli_diversify_pool_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    let sources = [
        (
            "dup_ts_1",
            "eng-sre - 1774004321 latency spike mitigation thread",
        ),
        (
            "dup_ts_2",
            "eng-sre - 1774009999 latency spike mitigation thread",
        ),
        (
            "dup_ts_3",
            "eng-sre - 1774015555 latency spike mitigation thread",
        ),
        ("dup_short_1", "Daily Notes"),
        ("dup_short_2", "Daily Notes"),
        ("distinct_pr_101", "PR 101"),
        ("distinct_pr_102", "PR 102"),
        (
            "distinct_policy",
            "Contractor Access Expiration Policy Guide",
        ),
    ];
    for (id, title) in sources {
        builder
            .add_source(IndexedSource {
                source_id: id,
                title,
                metadata: "",
                directory: "docs",
                body: "body",
                date_ms: None,
                summary: "",
                span_ids: vec![format!("span_{id}")],
            })
            .unwrap();
    }
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();
    let ranked: Vec<String> = sources.iter().map(|(id, _)| (*id).to_string()).collect();

    let top5 = diversify_candidate_pool(&index, &ranked, 5);
    assert_eq!(
        top5,
        vec![
            "dup_ts_1",
            "dup_short_1",
            "distinct_pr_101",
            "distinct_pr_102",
            "distinct_policy",
        ]
    );

    let all8 = diversify_candidate_pool(&index, &ranked, 8);
    assert_eq!(
        all8,
        vec![
            "dup_ts_1",
            "dup_short_1",
            "distinct_pr_101",
            "distinct_pr_102",
            "distinct_policy",
            "dup_ts_2",
            "dup_ts_3",
            "dup_short_2",
        ]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

type ShortTitleFixture = (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    Option<i64>,
);

const SHORT_TITLE_DIVERSIFY_FIXTURES: &[ShortTitleFixture] = &[
    (
        "chan_sum_1",
        "eng-runtime",
        "slack",
        "",
        "p99 spike on hosted generate from long-context burst and kv eviction",
        None,
    ),
    (
        "chan_sum_2",
        "eng-runtime",
        "slack",
        "",
        "paged attention block reuse allocator watermark prevents kernel fallback",
        None,
    ),
    (
        "chan_meta_1",
        "eng-infra",
        "slack",
        "channel: eng-infra\nparticipants: maria, hugo, alex, ops-bot",
        "",
        None,
    ),
    (
        "chan_meta_2",
        "eng-infra",
        "slack",
        "channel: eng-infra\nparticipants: akshay, ellen, paul, infra-ci",
        "",
        None,
    ),
    (
        "chan_dated_1",
        "eng-runtime",
        "slack",
        "participants: sam, maya, priya, alex, jordan, deploy-bot",
        "",
        Some(1_732_123_456_000),
    ),
    (
        "chan_dated_2",
        "eng-runtime",
        "slack/partnerships",
        "participants: sam, maya, priya, alex, jordan, deploy-bot",
        "",
        Some(1_749_876_543_000),
    ),
    (
        "dup_note_1",
        "Daily Notes",
        "docs",
        "",
        "weekly standup agenda and release blocker triage checklist",
        None,
    ),
    (
        "dup_note_2",
        "Daily Notes",
        "docs",
        "",
        "weekly standup agenda and release blocker triage checklist",
        None,
    ),
    (
        "other_doc",
        "Quarterly Capacity Forecast Plan",
        "docs",
        "",
        "gpu fleet sizing and regional reserve plan",
        None,
    ),
];

#[test]
fn diversify_candidate_pool_keeps_distinct_threads_sharing_short_container_title() {
    let dir = std::env::temp_dir().join(format!("finch_cli_div_short_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    for &(id, title, directory, metadata, summary, date_ms) in SHORT_TITLE_DIVERSIFY_FIXTURES {
        builder
            .add_source(IndexedSource {
                source_id: id,
                title,
                metadata,
                directory,
                body: "body",
                date_ms,
                summary,
                span_ids: vec![format!("span_{id}")],
            })
            .unwrap();
    }
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();
    let ranked: Vec<String> = SHORT_TITLE_DIVERSIFY_FIXTURES
        .iter()
        .map(|(id, ..)| (*id).to_string())
        .collect();
    let expected = [
        "chan_sum_1",
        "chan_sum_2",
        "chan_meta_1",
        "chan_meta_2",
        "chan_dated_1",
        "chan_dated_2",
        "dup_note_1",
        "other_doc",
    ];
    assert_eq!(diversify_candidate_pool(&index, &ranked, 8), expected);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn context_surfaces_distinct_document_behind_near_duplicate_pool_crowd() {
    let Some((base, docs_dir, settings)) = pg_test_workspace("t_cli_context_diversify", "div")
    else {
        return;
    };
    for i in 1..=4 {
        std::fs::write(
            docs_dir.join(format!("dup_{i}.md")),
            format!(
                "title: sales - 177400000{i} gateway latency incident escalation\n\n\
                 Gateway latency incident escalation gateway latency incident escalation batcher config.\n"
            ),
        )
        .unwrap();
    }
    std::fs::write(
        docs_dir.join("distinct.md"),
        "title: Dedicated Pool Eviction Root Cause\n\n\
         Gateway latency incident was caused by allocator fragmentation.\n",
    )
    .unwrap();
    let docs_arg = docs_dir.display().to_string();
    add(&settings, &parse_opts(&[&docs_arg])).unwrap();
    let memory = Memory::open(settings).unwrap();
    let out = context(
        &memory,
        &parse_opts(&["gateway latency incident", "--sources", "2"]),
    )
    .unwrap();
    assert!(out.contains("distinct"), "{out}");
    assert!(out.contains("allocator fragmentation"), "{out}");
    let _ = finch_memory::drop_store(&memory.settings.store);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn context_includes_compact_metadata_in_section_headers() {
    let Some((base, docs_dir, settings)) = pg_test_workspace("t_cli_ctx_meta", "meta") else {
        return;
    };
    std::fs::write(
        docs_dir.join("adr.md"),
        "title: ADR-101 Cache Policy\nstatus: accepted\nowner: platform\n\n\
         In-memory cache TTL is bounded to 60 seconds.\n",
    )
    .unwrap();
    std::fs::write(
        docs_dir.join("plain.md"),
        "Plain note without headers mentions cache TTL fallback.\n",
    )
    .unwrap();
    let docs_arg = docs_dir.display().to_string();
    add(&settings, &parse_opts(&[&docs_arg])).unwrap();
    let memory = Memory::open(settings).unwrap();
    let out = context(&memory, &parse_opts(&["cache TTL"])).unwrap();
    assert!(out.contains("owner: platform | status: accepted"), "{out}");
    assert!(
        out.contains(
            "Plain note without headers mentions cache TTL fallback.\nPlain note without headers"
        ),
        "{out}"
    );
    let _ = finch_memory::drop_store(&memory.settings.store);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn grep_count_reports_doc_line_and_full_folder_counts_without_snippets() {
    let Some((base, docs_dir, settings)) = pg_test_workspace("t_cli_grep_count", "gcount") else {
        return;
    };
    for i in 1..=12 {
        let dir = docs_dir.join(format!("folder_{i:02}"));
        std::fs::create_dir_all(&dir).unwrap();
        let body = if i == 1 {
            "automatic fallback triggered\nsecond automatic fallback line\n"
        } else {
            "automatic fallback triggered\n"
        };
        std::fs::write(dir.join("doc.md"), body).unwrap();
    }
    let docs_arg = docs_dir.display().to_string();
    add(&settings, &parse_opts(&[&docs_arg])).unwrap();
    let memory = Memory::open(settings).unwrap();
    let out = grep(&memory, &parse_opts(&["automatic fallback", "--count"])).unwrap();
    assert!(out.contains("12 documents match"), "{out}");
    assert!(out.contains("Total matching lines: 13"), "{out}");
    assert!(out.contains("folder_01 (1)"), "{out}");
    assert!(out.contains("folder_12 (1)"), "{out}");
    assert!(!out.contains("automatic fallback triggered"), "{out}");
    let _ = finch_memory::drop_store(&memory.settings.store);
    let _ = std::fs::remove_dir_all(&base);
}

fn parse_opts(args: &[&str]) -> Options {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    Options::parse(&owned).unwrap()
}

fn pg_test_workspace(name: &str, scope: &str) -> Option<(PathBuf, PathBuf, Settings)> {
    let url = std::env::var("FINCH_MEMORY_TEST_POSTGRES_URL").ok()?;
    let base = std::env::temp_dir().join(format!("finch_cli_{name}_{}", std::process::id()));
    let docs = base.join("docs");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&docs).unwrap();
    let store = PostgresStore::new(&url, name);
    let _ = finch_memory::drop_store(&store);
    Some((
        base.clone(),
        docs,
        Settings {
            store,
            index_dir: base.join("index"),
            scope: MemoryScope::new(scope),
            embed_command: None,
            rerank_command: None,
            expand_command: None,
            extract_command: None,
            consolidate_command: None,
        },
    ))
}

fn facts_test_settings(name: &str) -> Option<Settings> {
    let url = std::env::var("FINCH_MEMORY_TEST_POSTGRES_URL").ok()?;
    let store = PostgresStore::new(&url, name);
    let _ = finch_memory::drop_store(&store);
    Some(Settings {
        store,
        index_dir: std::env::temp_dir().join(format!("finch_cli_{name}_idx")),
        scope: MemoryScope::new("facts"),
        embed_command: None,
        rerank_command: None,
        expand_command: None,
        extract_command: None,
        consolidate_command: None,
    })
}

#[test]
fn remember_resolve_and_facts_track_history_and_corrections() {
    let Some(settings) = facts_test_settings("t_cli_facts_history") else {
        return;
    };
    assert_eq!(
        facts::facts(&settings, &parse_opts(&[])).unwrap(),
        "0 facts\n"
    );

    let r1 = facts::remember(
        &settings,
        &parse_opts(&[
            "--subject",
            "contractor access",
            "--predicate",
            "default expiry",
            "--date",
            "2026-01-10",
            "--source",
            "doc_old",
            "90 days",
        ]),
    )
    .unwrap();
    assert!(
        r1.contains("contractor access / default expiry = 90 days"),
        "{r1}"
    );

    facts::remember(
        &settings,
        &parse_opts(&[
            "--subject",
            "contractor access",
            "--predicate",
            "default expiry",
            "--date",
            "2026-03-01",
            "--source",
            "doc_new",
            "30 days",
        ]),
    )
    .unwrap();

    let with_hist = facts::facts(&settings, &parse_opts(&["expiry", "--history"])).unwrap();
    assert!(
        with_hist.contains("contractor access / default expiry = 30 days"),
        "{with_hist}"
    );
    assert!(with_hist.contains("90 days"), "{with_hist}");
    assert!(with_hist.contains("source:doc_new"), "{with_hist}");

    let rep = facts::resolve(
        &settings,
        &parse_opts(&[
            "--subject",
            "contractor access",
            "--predicate",
            "default expiry",
            "--replace",
            "14 days",
            "--date",
            "2026-04-01",
        ]),
    )
    .unwrap();
    assert!(
        rep.contains("replaced contractor access / default expiry -> 14 days"),
        "{rep}"
    );

    let after_rep =
        facts::facts(&settings, &parse_opts(&["--subject", "contractor access"])).unwrap();
    assert!(after_rep.contains("= 14 days"), "{after_rep}");

    let _ = finch_memory::drop_store(&settings.store);
}

#[test]
fn remember_multi_and_resolve_retract_stale_and_validation() {
    let Some(settings) = facts_test_settings("t_cli_facts_sets_retract") else {
        return;
    };

    for member in ["peanuts", "shellfish"] {
        facts::remember(
            &settings,
            &parse_opts(&[
                "--subject",
                "alice",
                "--predicate",
                "allergy",
                "--multi",
                member,
            ]),
        )
        .unwrap();
    }
    let alice = facts::facts(&settings, &parse_opts(&["--subject", "alice"])).unwrap();
    assert!(alice.contains("peanuts"), "{alice}");
    assert!(alice.contains("shellfish"), "{alice}");

    facts::remember(
        &settings,
        &parse_opts(&[
            "--subject",
            "billing",
            "--predicate",
            "owner",
            "--date",
            "2026-01-01",
            "Alice",
        ]),
    )
    .unwrap();
    facts::resolve(
        &settings,
        &parse_opts(&[
            "--subject",
            "billing",
            "--predicate",
            "owner",
            "--stale",
            "--date",
            "2026-02-01",
        ]),
    )
    .unwrap();
    let stale = facts::facts(&settings, &parse_opts(&["--subject", "billing"])).unwrap();
    assert!(stale.contains("[stale]"), "{stale}");

    facts::resolve(
        &settings,
        &parse_opts(&[
            "--subject",
            "billing",
            "--predicate",
            "owner",
            "--retract",
            "--date",
            "2026-03-01",
        ]),
    )
    .unwrap();
    let retracted = facts::facts(&settings, &parse_opts(&["--subject", "billing"])).unwrap();
    assert!(retracted.contains("[deleted]"), "{retracted}");

    assert!(facts::resolve(
        &settings,
        &parse_opts(&[
            "--subject",
            "billing",
            "--predicate",
            "owner",
            "--retract",
            "--stale",
        ]),
    )
    .is_err());

    let _ = finch_memory::drop_store(&settings.store);
}

#[test]
fn facts_forget_hides_history_limit_zero_and_resolve_edge_cases() {
    let Some(settings) = facts_test_settings("t_cli_facts_edges") else {
        return;
    };
    let rem = |a: &[&str]| facts::remember(&settings, &parse_opts(a));
    let res = |a: &[&str]| facts::resolve(&settings, &parse_opts(a));
    let q = |a: &[&str]| facts::facts(&settings, &parse_opts(a));

    assert!(rem(&["", "", ""]).is_err());
    assert!(rem(&["---", "key", "val"]).is_err());
    rem(&["--subject", "alice", "--predicate", "secret", "s3cr3t"]).unwrap();
    rem(&[
        "--subject",
        "billing",
        "--predicate",
        "owner",
        "--date",
        "2026-06-10",
        "Alice",
    ])
    .unwrap();

    assert_eq!(q(&["secret", "--limit", "0"]).unwrap(), "0 facts\n");
    assert!(res(&[
        "--subject",
        "billing",
        "--predicate",
        "owner",
        "--replace",
        "Bob",
        "--date",
        "2026-06-01",
    ])
    .is_err());
    assert!(res(&[
        "--subject",
        "billing",
        "--predicate",
        "owner",
        "--replace",
        "14",
        "days",
    ])
    .is_err());

    res(&["--subject", "alice", "--predicate", "secret", "--forget"]).unwrap();
    res(&[
        "--subject",
        "billing",
        "--predicate",
        "owner",
        "--replace",
        "Bob",
        "--date",
        "2026-06-10",
    ])
    .unwrap();

    let forgotten = q(&["--subject", "alice", "--history"]).unwrap();
    assert!(!forgotten.contains("s3cr3t"), "{forgotten}");
    assert!(forgotten.contains("[deleted]"), "{forgotten}");
    assert!(q(&["--subject", "billing"]).unwrap().contains("= Bob"));

    let with_embed = Settings {
        embed_command: Some("false".to_string()),
        ..settings
    };
    let local_q = facts::facts(&with_embed, &parse_opts(&["billing"])).unwrap();
    assert!(local_q.contains("= Bob"), "{local_q}");

    let _ = finch_memory::drop_store(&with_embed.store);
}

#[test]
fn add_extract_validates_flags() {
    let dir = std::env::temp_dir().join(format!("finch_cli_extract_val_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.md"), "hello").unwrap();
    let settings = Settings {
        store: PostgresStore::new("postgres://127.0.0.1:1/unused", "t_unused"),
        index_dir: dir.join("idx"),
        scope: MemoryScope::new("extract_val"),
        embed_command: None,
        rerank_command: None,
        expand_command: None,
        extract_command: Some("true".to_string()),
        consolidate_command: None,
    };
    let dir_arg = dir.to_string_lossy().to_string();
    let assert_invalid = |args: &[&str], expected: &str| {
        let err = add(&settings, &parse_opts(args)).unwrap_err();
        assert!(
            err.message.contains(expected),
            "expected {expected:?} in {:?}",
            err.message
        );
    };
    assert_invalid(
        &["--index-only", "--extract", &dir_arg],
        "--extract cannot be combined with --index-only",
    );
    assert_invalid(
        &[
            "--index-only",
            "--extract-model",
            "claude-haiku-5-5",
            &dir_arg,
        ],
        "--extract cannot be combined with --index-only",
    );
    assert_invalid(&["--extract-source", "", &dir_arg], "--extract-source");
    assert_invalid(&["--extract-source", "/", &dir_arg], "--extract-source");
    assert_invalid(&["--extract-model", "", &dir_arg], "--extract-model");
    assert_invalid(&["--extract-model", "   ", &dir_arg], "--extract-model");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn builtin_extractor_model_precedence_schema_and_turn_parsing() {
    assert_eq!(
        extract::resolve_extract_model(Some("claude-haiku-5-5"), Some("m2")),
        "claude-haiku-5-5"
    );
    assert_eq!(
        extract::resolve_extract_model(Some("  "), Some("gpt-4.1-mini")),
        "gpt-4.1-mini"
    );
    assert_eq!(
        extract::resolve_extract_model(None, None),
        ask::DEFAULT_MODEL
    );
    let cmd_settings = Settings {
        store: PostgresStore::new("postgres://127.0.0.1:1/unused", "t_unused"),
        index_dir: PathBuf::from("unused"),
        scope: MemoryScope::new("extract_prec"),
        embed_command: None,
        rerank_command: None,
        expand_command: None,
        extract_command: Some("echo {}".to_string()),
        consolidate_command: None,
    };
    assert!(matches!(
        extract::resolve_extractor(&cmd_settings, &parse_opts(&["--extract"])).unwrap(),
        extract::Extractor::Command(ref c) if c == "echo {}"
    ));
    assert!(
        extract::resolve_extractor(&cmd_settings, &parse_opts(&["--extract-model", "  "])).is_err()
    );

    let tools = extract::extract_tool_def();
    assert_eq!(tools[0]["name"], "record_extractions");

    let mk_turn = |uses, refusal| ask::providers::TurnResponse {
        usage: serde_json::json!({}),
        refusal,
        assistant_payload: serde_json::json!([]),
        uses,
    };
    let turn = mk_turn(
        vec![
            serde_json::json!({
                "id": "call_1",
                "name": "record_extractions",
                "input": {
                    "claims": [{"subject": "billing", "predicate": "owner", "value": "Alice", "multi": null, "span_ids": null}],
                    "corrections": []
                }
            }),
            serde_json::json!({
                "id": "call_2",
                "name": "record_extractions",
                "input": {
                    "claims": [],
                    "corrections": [{"subject": "sla", "predicate": "tier", "operation": "retract", "span_ids": null}]
                }
            }),
        ],
        false,
    );
    let parsed = extract::parse_extract_turn(&turn, "doc/1")
        .unwrap()
        .unwrap();
    assert_eq!(parsed.claims.len(), 1);
    assert_eq!(parsed.claims[0].value, "Alice");
    assert_eq!(parsed.corrections.len(), 1);
    assert_eq!(parsed.corrections[0].operation, "retract");

    let empty_obj = mk_turn(
        vec![serde_json::json!({"id": "c", "name": "record_extractions", "input": {}})],
        false,
    );
    assert!(extract::parse_extract_turn(&empty_obj, "doc/1").is_err());
    assert!(
        extract::parse_extract_turn(&mk_turn(Vec::new(), false), "doc/1")
            .unwrap()
            .is_none()
    );
    assert!(extract::parse_extract_turn(&mk_turn(Vec::new(), true), "doc/1").is_err());
}

fn write_test_extractor(script_path: &Path, log_path: &Path) {
    let script = format!(
        r#"import json, sys
data = json.load(sys.stdin)
sid = data["source_id"]
with open({:?}, "a") as f:
    f.write(sid + "\n")
if sid == "decisions/old":
    print(json.dumps({{"claims": [{{"subject": "contractor access", "predicate": "default expiry", "value": "90 days"}}]}}))
elif sid == "decisions/new":
    assert any(s["subject"] == "contractor access" for s in data["existing_slots"]), data["existing_slots"]
    print(json.dumps({{"corrections": [{{"subject": "contractor access", "predicate": "default expiry", "operation": "replace", "new_value": "30 days"}}]}}))
else:
    print(json.dumps({{"claims": []}}))
"#,
        log_path.to_string_lossy()
    );
    std::fs::write(script_path, script).unwrap();
}

#[test]
fn add_extract_backfills_skips_unchanged_and_cascades_deletes() {
    let Some(mut settings) = facts_test_settings("t_cli_extract_e2e") else {
        return;
    };
    let root = std::env::temp_dir().join(format!("finch_cli_extract_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let corpus = root.join("corpus");
    std::fs::create_dir_all(corpus.join("decisions")).unwrap();
    std::fs::create_dir_all(corpus.join("notes")).unwrap();
    for (rel, body) in [
        (
            "decisions/old.md",
            "date: 2026-01-10\n\nExpiry is 90 days.\n",
        ),
        (
            "decisions/new.md",
            "date: 2026-03-01\n\nExpiry updated to 30 days.\n",
        ),
        ("notes/ignore.md", "date: 2026-02-01\n\nUnrelated note.\n"),
    ] {
        std::fs::write(corpus.join(rel), body).unwrap();
    }
    let (log_path, script_path) = (root.join("extract.log"), root.join("extract.py"));
    write_test_extractor(&script_path, &log_path);
    settings.index_dir = root.join("index");
    let cdir = corpus.to_string_lossy().to_string();
    let run = |s: &Settings, args: &[&str]| add(s, &parse_opts(args));
    let sync_args = ["--sync", "--extract-source", "decisions", &cdir];

    run(&settings, &[&cdir]).unwrap();
    assert_eq!(
        facts::facts(&settings, &parse_opts(&[])).unwrap(),
        "0 facts\n"
    );

    let failing = Settings {
        extract_command: Some("exit 1".to_string()),
        ..settings
    };
    assert!(run(&failing, &sync_args).is_err());

    let ext = Settings {
        extract_command: Some(format!("python3 {}", script_path.display())),
        ..failing
    };
    let out = run(&ext, &sync_args).unwrap();
    assert!(
        out.contains("extracted 2 documents (1 claims, 1 corrections)"),
        "{out}"
    );
    assert_eq!(
        std::fs::read_to_string(&log_path).unwrap(),
        "decisions/old\ndecisions/new\n"
    );

    let q = |a: &[&str]| facts::facts(&ext, &parse_opts(a)).unwrap();
    let shown = q(&["--subject", "contractor access", "--history"]);
    assert!(
        shown.contains("= 30 days") && shown.contains("90 days"),
        "{shown}"
    );

    let noop = run(&ext, &sync_args).unwrap();
    assert!(noop.contains("extracted 0 documents"), "{noop}");
    assert_eq!(
        std::fs::read_to_string(&log_path).unwrap(),
        "decisions/old\ndecisions/new\n"
    );

    facts::remember(
        &ext,
        &parse_opts(&["--subject", "manual", "--predicate", "keep", "yes"]),
    )
    .unwrap();
    std::fs::remove_file(corpus.join("decisions/new.md")).unwrap();
    run(&ext, &["--sync", &cdir]).unwrap();
    assert!(q(&["--subject", "contractor access"]).contains("= 90 days"));
    assert!(q(&["--subject", "manual"]).contains("= yes"));

    let _ = finch_memory::drop_store(&ext.store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn add_extract_dedups_claims_completes_jobs_and_clears_emptied_docs() {
    let Some(mut settings) = facts_test_settings("t_cli_extract_dedup") else {
        return;
    };
    let root = std::env::temp_dir().join(format!("finch_cli_extract_dedup_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let corpus = root.join("corpus");
    std::fs::create_dir_all(corpus.join("decisions")).unwrap();
    std::fs::write(
        corpus.join("decisions/dup.md"),
        "date: 2026-04-01\n\nDuplicate and missing target test.\n",
    )
    .unwrap();
    let script = root.join("dup.py");
    std::fs::write(
        &script,
        r#"import json, sys
json.load(sys.stdin)
print(json.dumps({
    "claims": [
        {"subject": "dup", "predicate": "val", "value": "same"},
        {"subject": "dup", "predicate": "val", "value": "same"}
    ],
    "corrections": [
        {"subject": "fresh", "predicate": "owner", "operation": "replace", "new_value": "Alice"},
        {"subject": "ghost", "predicate": "owner", "operation": "retract"}
    ]
}))
"#,
    )
    .unwrap();
    settings.index_dir = root.join("index");
    let cdir = corpus.to_string_lossy().to_string();
    let ext = Settings {
        extract_command: Some(format!("python3 {}", script.display())),
        ..settings
    };
    let out = add(&ext, &parse_opts(&["--extract", &cdir])).unwrap();
    assert!(
        out.contains("extracted 1 documents (2 claims, 0 corrections)"),
        "{out}"
    );
    assert!(facts::facts(&ext, &parse_opts(&["--subject", "fresh"]))
        .unwrap()
        .contains("= Alice"));
    let store = MemoryStore::open(&ext.store).unwrap();
    assert_eq!(store.extraction_backlog(&ext.scope).unwrap().jobs, 0);

    std::fs::write(corpus.join("decisions/dup.md"), "").unwrap();
    std::fs::write(
        corpus.join("decisions/keep.md"),
        "date: 2026-04-02\n\nKeep.\n",
    )
    .unwrap();
    add(&ext, &parse_opts(&[&cdir])).unwrap();
    assert_eq!(
        facts::facts(&ext, &parse_opts(&["--subject", "fresh"])).unwrap(),
        "0 facts\n"
    );

    let _ = finch_memory::drop_store(&ext.store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn promoted_replace_preserves_date_and_shared_visibility() {
    let Some(mut settings) = facts_test_settings("t_cli_extract_promo_date") else {
        return;
    };
    let root = std::env::temp_dir().join(format!("finch_cli_promo_date_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let corpus = root.join("corpus");
    std::fs::create_dir_all(corpus.join("decisions")).unwrap();
    std::fs::write(
        corpus.join("decisions/promo.md"),
        "date: 2026-05-01\n\nPromoted replace date test.\n",
    )
    .unwrap();
    let script = root.join("promo.py");
    std::fs::write(
        &script,
        r#"import json, sys
json.load(sys.stdin)
print(json.dumps({
    "claims": [],
    "corrections": [
        {"subject": "billing", "predicate": "vendor", "operation": "replace", "new_value": "Stripe", "date": "2026-04-10"},
        {"subject": "billing", "predicate": "tier", "operation": "replace", "new_value": "Enterprise"}
    ]
}))
"#,
    )
    .unwrap();
    settings.index_dir = root.join("index");
    let ext = Settings {
        extract_command: Some(format!("python3 {}", script.display())),
        ..settings
    };
    add(&ext, &parse_opts(&["--extract", &corpus.to_string_lossy()])).unwrap();
    facts::remember(
        &ext,
        &parse_opts(&["--subject", "manual", "--predicate", "owner", "Ada"]),
    )
    .unwrap();

    let vendor = facts::facts(
        &ext,
        &parse_opts(&["--subject", "billing", "--predicate", "vendor"]),
    )
    .unwrap();
    let tier = facts::facts(
        &ext,
        &parse_opts(&["--subject", "billing", "--predicate", "tier"]),
    )
    .unwrap();
    assert!(
        vendor.contains("= Stripe") && vendor.contains("2026-04-10"),
        "{vendor}"
    );
    assert!(
        tier.contains("= Enterprise") && tier.contains("2026-05-01"),
        "{tier}"
    );

    let store = MemoryStore::open(&ext.store).unwrap();
    let claims = store.scan_claims(&ext.scope, usize::MAX, None).unwrap();
    assert_eq!(claims.len(), 3);
    assert!(claims
        .iter()
        .all(|c| c.visibility == finch_memory::Visibility::Shared));

    let _ = finch_memory::drop_store(&ext.store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn persist_extracted_episode_restores_spans_when_append_fails() {
    let Some(settings) = facts_test_settings("t_cli_extract_append_fail") else {
        return;
    };
    let make_ep = |scope: MemoryScope, seq: i64, text: &str| {
        finch_memory::ingest_episode(
            finch_memory::EpisodeInput {
                id: Some("conflict_doc".to_string()),
                scope,
                visibility: finch_memory::Visibility::Shared,
                policy_tags: Vec::new(),
                source_kind: finch_memory::SourceKind::Import,
                actor: finch_memory::ActorKind::External,
                sequence_no: seq,
                event_time_ms: None,
                valid_from_ms: None,
                valid_to_ms: None,
                raw_text: text.to_string(),
                blob_ref: None,
                mime_type: None,
                causal_parent_ids: Vec::new(),
                metadata_json: None,
            },
            seq * 10,
            &finch_memory::ChunkOptions::default(),
        )
    };
    let open = MemoryStore::create(&settings.store, 1, false).unwrap();
    let blocker = make_ep(MemoryScope::new("other_space"), 1, "blocker");
    open.append_ingested_episodes_with_embeddings(&[(blocker, vec![Vec::new()])])
        .unwrap();

    let mut ingested = make_ep(settings.scope.clone(), 2, "fallback span text to preserve");
    ingested.spans[0].id = "fallback_span_unique".to_string();
    open.append_vector_spans(&[(ingested.spans[0].clone(), Vec::new())])
        .unwrap();

    let candidate = extract::ExtractCandidate {
        document: ingest::Document::read(
            std::path::Path::new("conflict_doc.md"),
            "fallback span text to preserve".to_string(),
        ),
        ingested,
        restore_spans_on_error: true,
        preserve_existing_spans: false,
    };
    let mut store_opt = Some(open);
    let err = extract::persist_extracted_episode(
        &settings,
        &mut store_opt,
        candidate,
        Vec::new(),
        Vec::new(),
        None,
        20,
    );
    assert!(err.is_err());

    let spans = store_opt
        .as_ref()
        .unwrap()
        .scan_spans(&settings.scope, 10, None)
        .unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].id, "fallback_span_unique");
    let _ = finch_memory::drop_store(&settings.store);
}

#[test]
fn extract_slot_cache_propagates_updates_across_docs_and_facts_batches_provenance() {
    let Some(mut settings) = facts_test_settings("t_cli_extract_cache") else {
        return;
    };
    let root = std::env::temp_dir().join(format!("finch_cli_extract_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let corpus = root.join("corpus");
    std::fs::create_dir_all(corpus.join("docs")).unwrap();
    for (name, body) in [
        ("d1.md", "date: 2026-01-01\n\nkestrel owner is Ada.\n"),
        (
            "d2.md",
            "date: 2026-02-01\n\nkestrel owner changed to Bea.\n",
        ),
        (
            "d3.md",
            "date: 2026-03-01\n\nkestrel owner and region update.\n",
        ),
    ] {
        std::fs::write(corpus.join("docs").join(name), body).unwrap();
    }
    let seen_path = root.join("seen.jsonl");
    let script = root.join("cache_ext.py");
    std::fs::write(
        &script,
        format!(
            r#"import json, sys
p = json.load(sys.stdin)
with open({seen:?}, "a") as f:
    f.write(json.dumps({{"id": p["source_id"], "slots": p["existing_slots"]}}) + "\n")
sid = p["source_id"]
if sid == "docs/d1":
    out = {{"claims": [{{"subject": "kestrel", "predicate": "owner", "value": "Ada"}}, {{"subject": "kestrel", "predicate": "tier", "value": "gold"}}], "corrections": []}}
elif sid == "docs/d2":
    out = {{"claims": [], "corrections": [{{"subject": "kestrel", "predicate": "owner", "operation": "replace", "new_value": "Bea"}}]}}
else:
    out = {{"claims": [{{"subject": "kestrel", "predicate": "region", "value": "us-west"}}], "corrections": []}}
print(json.dumps(out))
"#,
            seen = seen_path.to_string_lossy()
        ),
    )
    .unwrap();
    settings.index_dir = root.join("index");
    let ext = Settings {
        extract_command: Some(format!("python3 {}", script.display())),
        ..settings
    };
    add(&ext, &parse_opts(&["--extract", &corpus.to_string_lossy()])).unwrap();

    let seen: Vec<serde_json::Value> = std::fs::read_to_string(&seen_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0]["slots"].as_array().unwrap().len(), 0);
    let owner_current = |row: &serde_json::Value| {
        row["slots"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["predicate"] == "owner")
            .and_then(|s| s["current"].as_str())
            .unwrap()
            .to_string()
    };
    assert!(owner_current(&seen[1]).contains("Ada"));
    assert!(owner_current(&seen[2]).contains("Bea"));

    let out = facts::facts(&ext, &parse_opts(&["--subject", "kestrel"])).unwrap();
    assert!(out.contains("owner = Bea"), "{out}");
    assert!(
        out.contains("tier = gold") && out.contains("[docs/d1]"),
        "{out}"
    );
    assert!(
        out.contains("region = us-west") && out.contains("[docs/d3]"),
        "{out}"
    );

    let _ = finch_memory::drop_store(&ext.store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn multi_span_rerank_views_surface_truncated_clauses() {
    let q_terms = lexical_terms("retention exception");
    let short_views = build_rerank_views(
        "doc_short",
        "",
        &["Short retention policy.", "Exception applies to audits."],
        &q_terms,
        None,
        RERANK_DOC_CHARS,
        None,
    );
    assert_eq!(short_views.len(), 1);

    let p0 = format!("General retention preamble. {}", "filler ".repeat(170));
    let p1 = format!(
        "Section two retention notes. {} DECISIVE_EXCEPTION_CLAUSE {}",
        "context ".repeat(110),
        "tail ".repeat(40)
    );
    let p2 = format!("Section three retention appendix. {}", "notes ".repeat(170));
    let views = build_rerank_views(
        "policy_long",
        "owner: legal",
        &[&p0, &p1, &p2],
        &q_terms,
        None,
        RERANK_DOC_CHARS,
        None,
    );
    assert_eq!(views.len(), 3);
    assert!(
        !views[0].contains("DECISIVE_EXCEPTION_CLAUSE"),
        "{}",
        views[0]
    );
    assert!(
        views[1..]
            .iter()
            .any(|v| v.contains("DECISIVE_EXCEPTION_CLAUSE")),
        "{views:?}"
    );
    for v in &views {
        assert!(v.starts_with("policy_long\nowner: legal\n"), "{v}");
    }

    let asymmetric = build_rerank_views(
        "asym",
        "",
        &[&"a".repeat(1200), &"b".repeat(250)],
        &q_terms,
        None,
        RERANK_DOC_CHARS,
        None,
    );
    assert_eq!(asymmetric.len(), 2);

    let rollover = build_rerank_views(
        "roll",
        "",
        &[&"a".repeat(200), &"b".repeat(600), &"c".repeat(1100)],
        &q_terms,
        None,
        RERANK_DOC_CHARS,
        None,
    );
    assert_eq!(rollover.len(), 2);
    assert!(rollover[1].contains(&"c".repeat(200)));
}

#[test]
fn aggregate_max_doc_scores_handles_negative_logits_nan_and_flat_fallback() {
    let agg = aggregate_max_doc_scores(
        &[0.2, 0.91, 0.4, f32::NAN, 0.55],
        &[false; 5],
        &[0, 0, 1, 2, 2],
        3,
    );
    assert!((agg[0] - 0.91).abs() < 1e-6);
    assert!((agg[1] - 0.4).abs() < 1e-6);
    assert!((agg[2] - 0.55).abs() < 1e-6);

    let neg_and_nan = aggregate_max_doc_scores(&[-0.3, -1.5, f32::NAN], &[false; 3], &[0, 0, 1], 2);
    assert!(neg_and_nan[0] > neg_and_nan[1]);
    assert_eq!(best_first(&neg_and_nan, 2), vec![0, 1]);

    let flat_isolated = aggregate_max_doc_scores(
        &[0.01, 0.40, 0.35, 0.40],
        &[false, true, false, true],
        &[0, 0, 1, 2],
        3,
    );
    assert!((flat_isolated[0] - 0.01).abs() < 1e-6);
    assert!((flat_isolated[1] - 0.35).abs() < 1e-6);
    assert!((flat_isolated[2] - 0.40).abs() < 1e-6);

    let all_nan = aggregate_max_doc_scores(&[f32::NAN, f32::INFINITY], &[false; 2], &[0, 1], 2);
    assert_eq!(all_nan, vec![0.0, 0.0]);
}

#[test]
fn context_multi_span_rerank_promotes_long_doc_with_late_clause() {
    let Some(mut settings) = facts_test_settings("t_cli_multispan_rerank") else {
        return;
    };
    let root = std::env::temp_dir().join(format!("finch_cli_multispan_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let corpus = root.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    let long_policy = format!(
        "title: Long Retention Policy\n\nGeneral retention overview. {}\n\nSection 2 retention details. {} DECISIVE_EXCEPTION_CLAUSE {}\n\nSection 3 retention appendix. {}\n",
        "preamble ".repeat(150),
        "boilerplate ".repeat(90),
        "closing ".repeat(30),
        "appendix ".repeat(150),
    );
    let distractor =
        "title: Short Retention Summary\n\nRetention exception summary for routine reviews.\n";
    std::fs::write(corpus.join("policy_long.md"), long_policy).unwrap();
    std::fs::write(corpus.join("distractor.md"), distractor).unwrap();
    let reranker = root.join("rerank.py");
    std::fs::write(
        &reranker,
        r#"import json, sys
data = json.load(sys.stdin)
scores = [1.0 if "DECISIVE_EXCEPTION_CLAUSE" in d else 0.5 if "Short Retention Summary" in d else 0.1 for d in data["documents"]]
print(json.dumps(scores))
"#,
    )
    .unwrap();
    settings.index_dir = root.join("index");
    let cdir = corpus.to_string_lossy().to_string();
    add(&settings, &parse_opts(&[&cdir])).unwrap();
    let rerank_settings = Settings {
        rerank_command: Some(format!("python3 {}", reranker.display())),
        ..settings
    };
    let memory = Memory::open(rerank_settings).unwrap();
    let out = context(
        &memory,
        &parse_opts(&["retention exception", "--sources", "2"]),
    )
    .unwrap();
    let first_heading = out.lines().find(|l| l.starts_with("## ")).unwrap_or("");
    assert!(first_heading.contains("policy_long"), "got:\n{out}");
    let _ = finch_memory::drop_store(&memory.settings.store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn list_timeline_orders_chronologically_with_extracted_and_header_summaries() {
    let Some(mut settings) = facts_test_settings("t_cli_timeline") else {
        return;
    };
    let root = std::env::temp_dir().join(format!("finch_cli_timeline_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let corpus = root.join("corpus");
    std::fs::create_dir_all(corpus.join("sessions")).unwrap();
    std::fs::write(
        corpus.join("sessions/s2.md"),
        "title: Launch Review\ndate: 2026-04-10\nsummary: Cutover approved for billing v2\n\nDetailed notes.\n",
    )
    .unwrap();
    std::fs::write(
        corpus.join("sessions/s1.md"),
        "title: Kickoff\ndate: 2026-03-01\n\n# Goals\nSelected Stripe for payments.\n2026-03-15 prototype deadline agreed.\n",
    )
    .unwrap();
    settings.index_dir = root.join("index");
    let cdir = corpus.to_string_lossy().to_string();
    add(&settings, &parse_opts(&[&cdir])).unwrap();
    let memory = Memory::open(settings).unwrap();

    let timeline = list(&memory, &parse_opts(&["--timeline"])).unwrap();
    let s1_pos = timeline.find("sessions/s1").expect("s1 in timeline");
    let s2_pos = timeline.find("sessions/s2").expect("s2 in timeline");
    assert!(s1_pos < s2_pos, "expected oldest first:\n{timeline}");
    assert!(
        timeline.contains("Selected Stripe for payments.")
            && timeline.contains("2026-03-15 prototype deadline agreed."),
        "expected extracted summary and dated milestone:\n{timeline}"
    );
    assert!(
        timeline.contains("Cutover approved for billing v2"),
        "expected header summary:\n{timeline}"
    );

    let newest_first = list(&memory, &parse_opts(&["--timeline", "--sort", "date"])).unwrap();
    assert!(
        newest_first.find("sessions/s2").unwrap() < newest_first.find("sessions/s1").unwrap(),
        "expected newest first:\n{newest_first}"
    );
    assert!(list(&memory, &parse_opts(&["--timeline", "--snippets"])).is_err());

    let _ = finch_memory::drop_store(&memory.settings.store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn document_summary_skips_metadata_boilerplate_dedups_bullet_titles_and_parses_summary_only_header()
{
    let drive_doc = Document::read(
        Path::new("repo/discovery/brief.md"),
        "# Brief\nSource: Simplistic Drive (`discovery/brief.pdf`)\nOwner: Alice\nActual project overview for Q2 rollout.\n2026-04-05 beta milestone locked.\n"
            .to_string(),
    );
    assert!(
        !drive_doc.summary.contains("Source: Simplistic Drive")
            && drive_doc
                .summary
                .contains("Actual project overview for Q2 rollout.")
            && drive_doc
                .summary
                .contains("2026-04-05 beta milestone locked."),
        "got: {}",
        drive_doc.summary
    );

    let bullet_doc = Document::read(
        Path::new("workspace/decisions.md"),
        "- Thu Dec 10, 11:30 PM: Jaden approved rollout\n- 2026-12-11: Google sign-in set as default\n"
            .to_string(),
    );
    assert!(
        !bullet_doc.summary.contains("Thu Dec 10")
            && bullet_doc
                .summary
                .contains("2026-12-11: Google sign-in set as default"),
        "got: {}",
        bullet_doc.summary
    );

    let summary_only = Document::read(
        Path::new("notes/a.md"),
        "summary: Cutover approved for v2\n\nBody text with Café 日本語 details.\n".to_string(),
    );
    assert_eq!(summary_only.summary, "Cutover approved for v2");
    assert_eq!(
        summary_only.text.trim(),
        "Body text with Café 日本語 details."
    );
}

#[test]
fn facts_aggregates_by_predicate_value_active_date_and_truncation() {
    let Some(settings) = facts_test_settings("t_cli_facts_agg") else {
        return;
    };
    for (subject, date, value) in [
        ("billing", "2026-01-10", "Postgres"),
        ("billing", "2026-03-20", "MySQL"),
        ("analytics", "2026-03-05", "Postgres"),
        ("search", "2026-02-01", "SQLite"),
        ("legacy", "2025-11-01", "MySQL"),
    ] {
        let args = [
            "--subject",
            subject,
            "--predicate",
            "database",
            "--date",
            date,
            value,
        ];
        facts::remember(&settings, &parse_opts(&args)).unwrap();
    }
    facts::resolve(
        &settings,
        &parse_opts(&[
            "--subject",
            "legacy",
            "--predicate",
            "database",
            "--retract",
        ]),
    )
    .unwrap();
    let run_facts = |args: &[&str]| facts::facts(&settings, &parse_opts(args)).unwrap();

    let at_feb_history = run_facts(&["--subject", "billing", "--at", "2026-02-01", "--history"]);
    assert!(
        at_feb_history.contains("billing / database = Postgres")
            && !at_feb_history.contains("MySQL"),
        "expected --at with --history to omit future version:\n{at_feb_history}"
    );

    let all_active_pg = run_facts(&["--predicate", "database", "--value", "postgres", "--active"]);
    assert!(all_active_pg.starts_with("1 facts\n") && all_active_pg.contains("analytics"));
    assert!(!all_active_pg.contains("legacy") && !all_active_pg.contains("search"));

    let ordered = run_facts(&["--predicate", "database", "--active", "--sort", "oldest"]);
    assert!(ordered.find("search").unwrap() < ordered.find("analytics").unwrap());
    assert!(ordered.find("analytics").unwrap() < ordered.find("billing").unwrap());

    let truncated = run_facts(&["--predicate", "database", "--active", "--limit", "2"]);
    assert!(truncated.starts_with("2 of 3 facts (pass --limit 3 to see all)\n"));

    let after_feb = run_facts(&[
        "--predicate",
        "database",
        "--active",
        "--after",
        "2026-02-01",
        "--before",
        "2026-02-28",
    ]);
    assert!(after_feb.starts_with("1 facts\n") && after_feb.contains("search / database = SQLite"));

    let store = finch_memory::MemoryStore::open(&settings.store).unwrap();
    let resolved = store
        .query_resolved_slots(
            &settings.scope,
            &finch_memory::ResolvedSlotQuery {
                predicate: Some("database"),
                only_supported: true,
                exact_scope: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(resolved.len(), 3);
    let _ = finch_memory::drop_store(&settings.store);
}

#[test]
fn list_timeline_succeeds_without_postgres_connection() {
    let root = std::env::temp_dir().join(format!("finch_cli_offline_list_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let index_dir = root.join("index");
    let mut builder = SourceLexicalIndexBuilder::new();
    builder
        .add_source(IndexedSource {
            source_id: "sessions/s2",
            title: "Launch",
            metadata: "",
            directory: "sessions",
            body: "Cutover complete",
            date_ms: Some(1_775_779_200_000),
            summary: "Cutover approved for billing v2",
            span_ids: vec!["s2_0".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "sessions/s1",
            title: "Kickoff",
            metadata: "",
            directory: "sessions",
            body: "Initial plan",
            date_ms: Some(1_772_323_200_000),
            summary: "Selected Stripe for payments",
            span_ids: vec!["s1_0".to_string()],
        })
        .unwrap();
    builder.write(&index_dir).unwrap();

    let settings = Settings {
        store: finch_memory::PostgresStore::new("", "unreachable_schema"),
        index_dir,
        scope: finch_memory::MemoryScope::new("memory"),
        embed_command: None,
        rerank_command: None,
        expand_command: None,
        extract_command: None,
        consolidate_command: None,
    };
    let memory = Memory::open(settings).unwrap();
    let out = list(&memory, &parse_opts(&["--timeline", "--limit", "1"])).unwrap();
    assert!(
        out.starts_with("2 documents\n") && out.contains("sessions/s1"),
        "got:\n{out}"
    );
    assert!(
        out.contains("Selected Stripe for payments") && out.contains("... 1 more: add --offset 1")
    );
    assert!(!out.contains("sessions/s2"));
    let err = memory.store().err().unwrap();
    assert!(err.message().contains("set FINCH_POSTGRES_URL"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn embed_command_receives_document_and_query_embed_kind() {
    let Some(mut settings) = facts_test_settings("t_cli_embed_kind") else {
        return;
    };
    let root = std::env::temp_dir().join(format!("finch_cli_embed_kind_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let corpus = root.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(
        corpus.join("doc.md"),
        "title: Billing\n\nPayments use Stripe.\n",
    )
    .unwrap();
    let log_file = root.join("kinds.log");
    let embedder = root.join("embed.py");
    std::fs::write(
        &embedder,
        format!(
            concat!(
                "import json, os, sys\n",
                "texts = json.load(sys.stdin)\n",
                "with open({:?}, 'a') as f:\n",
                "    f.write(os.environ.get('FINCH_EMBED_KIND', '') + '\\n')\n",
                "print(json.dumps([[1.0, 0.0, 0.0, 0.0] for _ in texts]))\n",
            ),
            log_file.to_string_lossy()
        ),
    )
    .unwrap();
    settings.index_dir = root.join("index");
    settings.embed_command = Some(format!("python3 {}", embedder.display()));
    let cdir = corpus.to_string_lossy().to_string();
    add(&settings, &parse_opts(&[&cdir])).unwrap();
    facts::remember(
        &settings,
        &parse_opts(&["--subject", "billing", "--predicate", "provider", "Stripe"]),
    )
    .unwrap();
    let memory = Memory::open(settings).unwrap();
    find(&memory, &parse_opts(&["Stripe", "--semantic"])).unwrap();
    facts::facts(&memory.settings, &parse_opts(&["Stripe"])).unwrap();

    let recorded: Vec<String> = std::fs::read_to_string(&log_file)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(recorded, vec!["document", "document", "query", "query"]);
    let _ = finch_memory::drop_store(&memory.settings.store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn resolve_references_returns_empty_when_limit_is_zero() {
    let dir = std::env::temp_dir().join(format!("finch_cli_links_zero_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut builder = finch_memory::SourceLexicalIndexBuilder::new();
    builder
        .add_source(finch_memory::IndexedSource {
            source_id: "tickets/eng-101",
            title: "ENG-101 billing outage",
            metadata: "",
            directory: "tickets",
            body: "Details for ENG-101",
            date_ms: None,
            summary: "",
            span_ids: Vec::new(),
        })
        .unwrap();
    builder.write(&dir).unwrap();
    let index = finch_memory::SourceLexicalIndex::open(&dir).unwrap();
    let none = links::resolve_references(&index, "notes/a", "", "See ENG-101.", 0, false).unwrap();
    let some = links::resolve_references(&index, "notes/a", "", "See ENG-101.", 1, false).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(none.is_empty());
    assert_eq!(some.len(), 1);
}

#[test]
fn document_summary_preserves_dialogue_turns_across_languages_and_skips_date_metadata() {
    let english = Document::read(
        Path::new("sessions/s1.md"),
        "title: Session 1\ndate: 2026-03-01\n\nUSER: Moved checkout billing to Stripe on 2026-02-20.\nASSISTANT: Noted, Stripe replaced Braintree.\nUpdated: 2026-03-02\nUSER: Scheduled v2 cutover for 2026-04-15.\n"
            .to_string(),
    );
    assert!(
        english
            .summary
            .contains("USER: Moved checkout billing to Stripe on 2026-02-20.")
            && english
                .summary
                .contains("USER: Scheduled v2 cutover for 2026-04-15.")
            && !english.summary.contains("Updated: 2026-03-02"),
        "english got: {:?}",
        english.summary
    );

    let spanish = Document::read(
        Path::new("sesiones/s1.md"),
        "title: Sesión 1\ndate: 2026-03-01\n\nUsuario: Migramos la facturación a Stripe el 2026-02-20.\nAsistente: Entendido, Stripe reemplaza a Braintree.\nActualizado: 2026-03-02\nUsuario: El corte v2 quedó para el 2026-04-15.\n"
            .to_string(),
    );
    assert!(
        spanish
            .summary
            .contains("Usuario: Migramos la facturación a Stripe el 2026-02-20.")
            && spanish
                .summary
                .contains("Usuario: El corte v2 quedó para el 2026-04-15.")
            && !spanish.summary.contains("Actualizado: 2026-03-02"),
        "spanish got: {:?}",
        spanish.summary
    );

    let korean = Document::read(
        Path::new("sessions/ko.md"),
        "title: 세션 1\ndate: 2026-03-01\n\n사용자: 결제 시스템을 2026-02-20에 Stripe로 이전했습니다.\n어시스턴트: 확인했습니다.\n사용자: v2 출시 일정은 2026-04-15입니다.\n"
            .to_string(),
    );
    assert!(
        korean
            .summary
            .contains("사용자: 결제 시스템을 2026-02-20에 Stripe로 이전했습니다.")
            && korean
                .summary
                .contains("사용자: v2 출시 일정은 2026-04-15입니다."),
        "korean got: {:?}",
        korean.summary
    );

    let bare_dates = Document::read(
        Path::new("notes/dates.md"),
        "title: Empty\ndate: 2026-03-01\n\nUpdated: 2026-03-02\nFecha: 2026/03/03\n날짜: 2026.03.04\n"
            .to_string(),
    );
    assert!(
        bare_dates.summary.is_empty(),
        "bare dates got: {:?}",
        bare_dates.summary
    );
}

#[test]
fn extract_preserves_multi_slot_cardinality_in_slot_cache_and_omitted_multi_claims() {
    let Some(mut settings) = facts_test_settings("t_cli_extract_multi") else {
        return;
    };
    let root = std::env::temp_dir().join(format!("finch_cli_extract_multi_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let docs = root.join("corpus/docs");
    std::fs::create_dir_all(&docs).unwrap();
    let write_doc = |name: &str, date: &str, member: &str| {
        let body = format!("date: {date}\n\nequipo miembros incluye {member}.\n");
        std::fs::write(docs.join(name), body).unwrap();
    };
    write_doc("d1.md", "2026-01-01", "Ana");
    write_doc("d2.md", "2026-02-01", "Lucía");
    let seen_path = root.join("seen.jsonl");
    let script = root.join("multi_ext.py");
    std::fs::write(
        &script,
        format!(
            r#"import json, sys
p = json.load(sys.stdin)
open({seen:?}, "a").write(json.dumps(p["existing_slots"]) + "\n")
claims = {{
    "docs/d1": [{{"subject": "equipo", "predicate": "miembros", "value": "Ana", "multi": True}}],
    "docs/d2": [{{"subject": "equipo", "predicate": "miembros", "value": "Lucía"}}],
    "docs/d3": [{{"subject": "equipo", "predicate": "miembros", "value": "Sofía", "multi": True}}],
}}[p["source_id"]]
print(json.dumps({{"claims": claims, "corrections": []}}))
"#,
            seen = seen_path.to_string_lossy()
        ),
    )
    .unwrap();
    settings.index_dir = root.join("index");
    let ext = Settings {
        extract_command: Some(format!("python3 {}", script.display())),
        ..settings
    };
    let cdir = root.join("corpus").to_string_lossy().to_string();
    add(&ext, &parse_opts(&["--extract", &cdir])).unwrap();
    write_doc("d3.md", "2026-03-01", "Sofía");
    add(&ext, &parse_opts(&["--sync", "--extract", &cdir])).unwrap();

    let seen: Vec<Vec<serde_json::Value>> = std::fs::read_to_string(&seen_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(seen.len(), 3);
    for idx in [1, 2] {
        let slot = seen[idx]
            .iter()
            .find(|s| s["predicate"] == "miembros")
            .expect("miembros slot present");
        assert_eq!(
            slot["multi"],
            serde_json::json!(true),
            "seen[{idx}]: {slot}"
        );
    }
    let out = facts::facts(&ext, &parse_opts(&["--subject", "equipo"])).unwrap();
    assert!(
        out.contains("Ana") && out.contains("Lucía") && out.contains("Sofía"),
        "facts output:\n{out}"
    );
    let _ = finch_memory::drop_store(&ext.store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn grouped_timeline_and_compact_metadata_prioritize_short_scalars() {
    let base = std::env::temp_dir().join(format!("finch_cli_group_tl_{}", std::process::id()));
    let index_dir = base.join("index");
    let _ = std::fs::remove_dir_all(&base);
    let mut builder = SourceLexicalIndexBuilder::new();
    let long_participants = format!(
        "participants: {}\nstatus: draft\nversion: v2",
        (0..20)
            .map(|i| format!("member_{i}@example.com"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for (id, date, summary, meta) in [
        (
            "t1",
            "2026-01-01",
            "Kickoff architecture discussion",
            long_participants.as_str(),
        ),
        ("t2", "2026-01-01", "Chose Postgres storage", ""),
        ("t3", "2026-01-01", "Finalized initial schema", ""),
        ("t4", "2026-01-15", "Benchmark throughput review", ""),
        ("t5", "2026-02-02", "Production rollout checklist", ""),
    ] {
        builder
            .add_source(finch_memory::IndexedSource {
                source_id: id,
                title: summary,
                metadata: meta,
                directory: "logs",
                body: summary,
                date_ms: dates::parse_date(date),
                summary,
                span_ids: vec![format!("sp_{id}")],
            })
            .unwrap();
    }
    builder.write(&index_dir).unwrap();
    let settings = Settings {
        store: PostgresStore::new("", "unused"),
        index_dir,
        scope: MemoryScope::new("memory"),
        embed_command: None,
        rerank_command: None,
        expand_command: None,
        extract_command: None,
        consolidate_command: None,
    };
    let memory = Memory::open(settings).unwrap();
    let by_day = list(&memory, &parse_opts(&["--timeline", "--group", "day"])).unwrap();
    assert!(
        by_day.starts_with("5 documents across 3 days\n"),
        "{by_day}"
    );
    assert!(by_day.contains("2026-01-01  (3 docs: t1..t3)"), "{by_day}");
    assert!(
        by_day.contains("[t1] Kickoff architecture discussion"),
        "{by_day}"
    );
    assert!(by_day.contains("[t3] Finalized initial schema"), "{by_day}");
    assert!(by_day.contains("2026-02-02  (1 docs: t5)"), "{by_day}");

    let by_month = list(&memory, &parse_opts(&["--timeline", "--group", "month"])).unwrap();
    assert!(
        by_month.starts_with("5 documents across 2 months\n"),
        "{by_month}"
    );
    assert!(by_month.contains("2026-01  (4 docs: t1..t4)"), "{by_month}");
    assert!(by_month.contains("2026-02  (1 docs: t5)"), "{by_month}");

    let by_week = list(&memory, &parse_opts(&["--timeline", "--group", "week"])).unwrap();
    assert!(by_week.contains("2026-W01"), "{by_week}");

    assert!(list(&memory, &parse_opts(&["--group", "day"])).is_err());
    assert!(list(&memory, &parse_opts(&["--timeline", "--group", "year"])).is_err());

    let compact = context::compact_metadata(&memory, "t1", 120);
    assert!(compact.contains("status: draft"), "{compact}");
    assert!(compact.contains("version: v2"), "{compact}");
    let _ = std::fs::remove_dir_all(&base);
}

fn write_consolidate_and_extract_scripts(root: &Path) -> (PathBuf, PathBuf) {
    let cons_script = root.join("cons.py");
    std::fs::write(
        &cons_script,
        r#"import json, sys
req = json.load(sys.stdin)
docs = req["documents"]
print(json.dumps({
    "title": f"Summary {req['bucket']}",
    "summary": f"Rollup of {len(docs)} docs in {req['bucket']}",
    "topics": [{"topic": d["title"] or d["id"], "first_doc_id": d["id"]} for d in docs],
    "facts": [{"fact": d["text"].strip(), "doc_ids": [d["id"]]} for d in docs],
}))
"#,
    )
    .unwrap();
    let ext_script = root.join("ext.py");
    std::fs::write(
        &ext_script,
        r#"import json, sys
req = json.load(sys.stdin)
text = req["text"]
claims, corrs = [], []
if "45 seconds" in text:
    claims.append({"subject": "cache", "predicate": "timeout", "value": "45 seconds"})
if "90 seconds" in text:
    if any(s["predicate"] == "timeout" for s in req.get("existing_slots", [])):
        corrs.append({"subject": "cache", "predicate": "timeout", "operation": "replace", "new_value": "90 seconds"})
    else:
        claims.append({"subject": "cache", "predicate": "timeout", "value": "90 seconds"})
print(json.dumps({"claims": claims, "corrections": corrs}))
"#,
    )
    .unwrap();
    (cons_script, ext_script)
}

#[test]
fn consolidate_and_standalone_extract_surface_facts_in_context() {
    let Some((root, docs, mut settings)) = pg_test_workspace("t_cli_consolidate_ext", "cons")
    else {
        return;
    };
    for (name, body) in [
        ("d1.txt", "id: p1_t1\ndate: 2026-03-01\nstatus: published\n\nPrimary cache timeout is 45 seconds.\n"),
        ("d2.txt", "id: p1_t2\ndate: 2026-03-01\n\nQueue worker limit is 12 workers.\n"),
        ("d3.txt", "id: p2_t1\ndate: 2026-03-05\nstatus: published\n\nUpdated cache timeout to 90 seconds.\n"),
    ] {
        std::fs::write(docs.join(name), body).unwrap();
    }
    let (cons_script, ext_script) = write_consolidate_and_extract_scripts(&root);
    settings.consolidate_command = Some(format!("python3 {}", cons_script.display()));
    settings.extract_command = Some(format!("python3 {}", ext_script.display()));
    add(&settings, &parse_opts(&[&docs.to_string_lossy()])).unwrap();

    let first = consolidate::consolidate(
        &settings,
        &parse_opts(&["--group", "day", "--workers", "2", "--extract"]),
    )
    .unwrap();
    assert!(
        first.contains("consolidated 2 rollups from 3 documents (0 unchanged)"),
        "{first}"
    );
    let second = consolidate::consolidate(
        &settings,
        &parse_opts(&["--group", "day", "--workers", "2"]),
    )
    .unwrap();
    assert!(
        second.contains("consolidated 0 rollups from 3 documents (2 unchanged)"),
        "{second}"
    );

    let memory = Memory::open(Settings {
        store: settings.store.clone(),
        index_dir: settings.index_dir.clone(),
        scope: settings.scope.clone(),
        embed_command: None,
        rerank_command: None,
        expand_command: None,
        extract_command: settings.extract_command.clone(),
        consolidate_command: settings.consolidate_command.clone(),
    })
    .unwrap();
    let rollups = list(&memory, &parse_opts(&["rollups", "--timeline"])).unwrap();
    assert!(
        rollups.contains("2 documents") && rollups.contains("Rollup of 2 docs in 2026-03-01"),
        "{rollups}"
    );
    let ctx = context(&memory, &parse_opts(&["cache timeout"])).unwrap();
    assert!(
        ctx.contains("## Resolved facts (finch-memory)") && ctx.contains("90 seconds"),
        "{ctx}"
    );

    let ext_out = consolidate::extract_store(&settings, &parse_opts(&["--workers", "2"])).unwrap();
    assert!(ext_out.contains("extracted 3 documents"), "{ext_out}");
    let ext_skip = consolidate::extract_store(&settings, &parse_opts(&["--workers", "2"])).unwrap();
    assert!(
        ext_skip.contains("extracted 0 documents (0 claims, 0 corrections; 3 already extracted)"),
        "{ext_skip}"
    );

    let _ = finch_memory::drop_store(&settings.store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn rollup_and_extract_parsers_accept_stringified_json_arrays_with_escaped_dollars() {
    let stringified_topics =
        r#"[{"topic": "Reward (\$6 hot chocolate)", "first_doc_id": "p05_b06_t078"}]"#;
    let turn = ask::providers::TurnResponse {
        usage: serde_json::json!({}),
        refusal: false,
        assistant_payload: serde_json::json!({}),
        uses: vec![serde_json::json!({
            "id": "call_1",
            "name": "record_rollup",
            "input": {
                "title": "Feedback day",
                "summary": "Reviewed feedback",
                "topics": stringified_topics,
                "facts": "[{\"fact\": \"Cost \\$6\", \"doc_ids\": \"[\\\"p05_b06_t078\\\"]\"}]"
            }
        })],
    };
    let parsed = consolidate::parse_rollup_turn(&turn, "rollup_test")
        .unwrap()
        .unwrap();
    assert_eq!(parsed.topics.len(), 1);
    assert_eq!(parsed.topics[0].topic, "Reward ($6 hot chocolate)");
    assert_eq!(parsed.facts.len(), 1);
    assert_eq!(parsed.facts[0].doc_ids, vec!["p05_b06_t078"]);
}

fn synthetic_slot_mutation(
    scope: &finch_memory::MemoryScope,
    idx: i64,
    doc_id: &str,
    subject: &str,
) -> finch_memory::StateMutationResult {
    let slot_id = format!("slot_{idx:03}");
    let mut claim = finch_memory::create_manual_claim(finch_memory::ManualClaimInput {
        id: Some(format!("clm_{idx:03}")),
        scope: scope.clone(),
        visibility: finch_memory::Visibility::Shared,
        policy_tags: Vec::new(),
        claim_text: format!("{subject} / threshold: {idx}ms"),
        subject: Some(subject.to_string()),
        predicate: Some("threshold".to_string()),
        object_value: Some(format!("{idx}ms")),
        claim_kind: finch_memory::ClaimKind::Fact,
        cardinality: Some(finch_memory::SlotCardinality::Single),
        polarity: finch_memory::ClaimPolarity::Affirmative,
        source_span_ids: Vec::new(),
        source_episode_ids: vec![doc_id.to_string()],
        asserted_by: "test".to_string(),
        confidence: Some(1.0),
        observed_at_ms: 1_000 + idx,
        valid_from_ms: Some(1_000 + idx),
        valid_to_ms: None,
    });
    claim.slot_id = Some(slot_id.clone());
    let state = finch_memory::StateRecord {
        id: format!("st_{idx:03}"),
        state_key: slot_id.clone(),
        scope: scope.clone(),
        status: finch_memory::MemoryStatus::Active,
        visibility: finch_memory::Visibility::Shared,
        policy_tags: Vec::new(),
        state_kind: finch_memory::StateRecordKind::Current,
        claim_kind: finch_memory::ClaimKind::Fact,
        cardinality: Some(finch_memory::SlotCardinality::Single),
        subject: Some(subject.to_string()),
        predicate: Some("threshold".to_string()),
        object_value: Some(format!("{idx}ms")),
        subject_entity_id: None,
        slot_id: Some(slot_id),
        slot_facet: None,
        state_text: format!("{idx}ms"),
        members: Vec::new(),
        claim_ids: vec![claim.id.clone()],
        correction_ids: Vec::new(),
        rule_ids: Vec::new(),
        source_span_ids: Vec::new(),
        source_episode_ids: vec![doc_id.to_string()],
        source_sequence_no: None,
        observed_at_ms: 1_000 + idx,
        valid_from_ms: Some(1_000 + idx),
        valid_to_ms: None,
        projected_at_ms: 1_000 + idx,
        recorded_at_ms: 1_000 + idx,
        superseded_at_ms: None,
    };
    finch_memory::StateMutationResult {
        claims: vec![claim],
        entities: Vec::new(),
        rules: Vec::new(),
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
        derived_claims: Vec::new(),
        rule_applications: Vec::new(),
        state_records: vec![state],
    }
}

#[test]
fn extract_slot_cache_inverted_index_selects_and_removes_slots_above_cap() {
    let scope = finch_memory::MemoryScope::new("memory");
    let mut cache = extract_cache::ExtractSlotCache::default();
    for idx in 0..65 {
        let doc_id = format!("doc_{idx:03}");
        let subject = if idx == 42 {
            "canary_gateway".to_string()
        } else {
            format!("service_{idx:03}")
        };
        let result = synthetic_slot_mutation(&scope, idx, &doc_id, &subject);
        cache.apply_doc_result(&scope, &doc_id, Some(&result));
    }
    let hits = cache.relevant_slots("Updated canary_gateway latency policy", "doc_new");
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0]["subject"], "canary_gateway");
    let key = (
        finch_memory::canonical_slot_part("canary_gateway"),
        finch_memory::canonical_slot_part("threshold"),
    );
    assert_eq!(
        cache.earliest_for_key_excluding(&key, "doc_new"),
        Some(1_042)
    );
    assert_eq!(cache.earliest_for_key_excluding(&key, "doc_042"), None);
    cache.apply_doc_result(&scope, "doc_042", None);
    assert!(cache
        .relevant_slots("Updated canary_gateway latency policy", "doc_new")
        .is_empty());
}

#[test]
fn parse_rerank_scores_supports_array_scores_and_results_shapes() {
    assert_eq!(
        parse_rerank_scores(&serde_json::json!([0.2, 0.9]), 2).unwrap(),
        vec![0.2f32, 0.9f32]
    );
    assert_eq!(
        parse_rerank_scores(&serde_json::json!({"scores": [1.5, -0.5]}), 2).unwrap(),
        vec![1.5f32, -0.5f32]
    );
    assert_eq!(
        parse_rerank_scores(
            &serde_json::json!({
                "results": [
                    {"index": 1, "relevance_score": 0.8},
                    {"index": 0, "score": 0.1}
                ]
            }),
            2
        )
        .unwrap(),
        vec![0.1f32, 0.8f32]
    );
    assert!(parse_rerank_scores(&serde_json::json!([0.2]), 2).is_err());
    assert!(parse_rerank_scores(
        &serde_json::json!({"results": [{"index": 0, "score": 0.5}]}),
        2
    )
    .is_err());
}

#[test]
fn span_embed_text_prepends_context_header_with_short_scalar_metadata_first() {
    let doc = ingest::Document {
        id: "d1".to_string(),
        id_from_header: true,
        title: "Canary Rollout Policy".to_string(),
        metadata: "related_pages: a_very_long_list_of_related_pages_that_exceeds_sixty_characters_easily\nstatus: published".to_string(),
        summary: String::new(),
        directory: "confluence/sre".to_string(),
        date_ms: dates::parse_date("2026-03-02"),
        text: "Halt threshold is 25%.".to_string(),
    };
    let embedded = ingest::span_embed_text(&doc, "Halt threshold is 25%.");
    assert!(
        embedded.starts_with(
            "[confluence/sre | 2026-03-02 | Canary Rollout Policy | status: published"
        ),
        "{embedded}"
    );
    assert!(embedded.ends_with("\nHalt threshold is 25%."), "{embedded}");

    let bare = ingest::Document {
        id: "d2".to_string(),
        id_from_header: false,
        title: String::new(),
        metadata: String::new(),
        summary: String::new(),
        directory: String::new(),
        date_ms: None,
        text: "Raw body.".to_string(),
    };
    assert_eq!(ingest::span_embed_text(&bare, "Raw body."), "Raw body.");
}

#[test]
fn options_preserves_repeated_flag_values_and_last_single_value() {
    let opts = parse_opts(&[
        "--alt",
        "first rewrite",
        "--alt",
        "second rewrite",
        "--exclude",
        "doc_a",
        "--exclude",
        "doc_b",
        "--limit",
        "5",
        "--limit",
        "10",
        "primary query",
    ]);
    assert_eq!(
        opts.flag_values("alt"),
        &["first rewrite".to_string(), "second rewrite".to_string()]
    );
    assert_eq!(
        opts.excluded_ids(),
        BTreeSet::from(["doc_a".to_string(), "doc_b".to_string()])
    );
    assert_eq!(opts.flag("alt"), Some("second rewrite"));
    assert_eq!(opts.flag("limit"), Some("10"));
    assert_eq!(opts.text(), "primary query");
}
