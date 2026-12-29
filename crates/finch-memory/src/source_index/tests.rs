use super::*;

fn build_index(dir: &Path) -> SourceLexicalIndex {
    let mut builder = SourceLexicalIndexBuilder::new();
    builder
        .add_source(IndexedSource {
            source_id: "doc_alpha",
            title: "",
            metadata: "",
            directory: "projects/kestrel",
            body:
                "Kestrel deployment runbook. The kestrel rollout freezes traffic during failover.",
            date_ms: None,
            summary: "",
            span_ids: vec!["span_a0".to_string(), "span_a1".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "doc_beta",
            title: "",
            metadata: "",
            directory: "departments/finance",
            body:
                "Quarterly finance summary. Revenue grew while the deployment budget stayed flat.",
            date_ms: None,
            summary: "",
            span_ids: vec!["span_b0".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "doc_gamma",
            title: "",
            metadata: "",
            directory: "teams/people",
            body: "Weekly team notes. The team discussed hiring, onboarding, and the offsite.",
            date_ms: None,
            summary: "",
            span_ids: vec!["span_c0".to_string()],
        })
        .unwrap();
    builder.write(dir).unwrap();
    SourceLexicalIndex::open(dir).unwrap()
}

#[test]
fn write_replaces_an_index_and_refuses_a_directory_of_other_files() {
    let dir = std::env::temp_dir().join(format!(
        "finch-source-index-replaceable-{}",
        std::process::id()
    ));
    let other = dir.join("notes");
    fs::create_dir_all(&other).unwrap();
    fs::write(other.join("important.txt"), "keep me").unwrap();
    let build = |target: &Path| {
        let mut builder = SourceLexicalIndexBuilder::new();
        builder
            .add_source(IndexedSource {
                source_id: "doc",
                title: "",
                metadata: "",
                directory: "",
                body: "kestrel",
                date_ms: None,
                summary: "",
                span_ids: Vec::new(),
            })
            .unwrap();
        builder.write(target)
    };
    let refused = build(&other);
    let index = dir.join("index");
    let first = build(&index);
    let second = build(&index);
    let kept = fs::read_to_string(other.join("important.txt"));
    fs::remove_dir_all(&dir).unwrap();

    assert!(refused.is_err_and(|status| status.message().contains("not a keyword index")));
    assert_eq!(kept.unwrap(), "keep me");
    assert!(first.is_ok() && second.is_ok());
}

#[test]
fn search_ranks_exact_term_matches_first() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let index = build_index(&dir);
    assert_eq!(index.source_count(), 3);

    let hits = index
        .search("kestrel failover", 10, 1.0, SourceFilter::default())
        .unwrap();
    assert_eq!(hits[0].source_id, "doc_alpha");

    let hits = index
        .search("finance revenue budget", 10, 1.0, SourceFilter::default())
        .unwrap();
    assert_eq!(hits[0].source_id, "doc_beta");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn title_and_body_terms_have_equal_weight() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-title-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    builder
        .add_source(IndexedSource {
            source_id: "title_match",
            title: "Kestrel",
            metadata: "",
            directory: "",
            body: "Operations brief",
            date_ms: None,
            summary: "",
            span_ids: vec!["title_span".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "body_match",
            title: "",
            metadata: "",
            directory: "",
            body: "Kestrel operations brief",
            date_ms: None,
            summary: "",
            span_ids: vec!["body_span".to_string()],
        })
        .unwrap();
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();

    let hits = index
        .search("kestrel", 10, 1.0, SourceFilter::default())
        .unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].score, hits[1].score);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn registry_returns_ordered_span_ids() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-reg-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let index = build_index(&dir);
    assert_eq!(
        index.span_ids_for_source("doc_alpha").unwrap(),
        &["span_a0".to_string(), "span_a1".to_string()]
    );
    assert!(index.span_ids_for_source("doc_missing").is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn directory_metadata_round_trips_and_lists_sources_in_insertion_order() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-dir-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    for (source_id, directory) in [
        ("design_brief", "projects/orbit"),
        ("release_notes", "projects/orbit"),
        ("team_guide", "teams/people"),
    ] {
        builder
            .add_source(IndexedSource {
                source_id,
                title: "",
                metadata: "",
                directory,
                body: "product knowledge",
                date_ms: None,
                summary: "",
                span_ids: vec![format!("{source_id}_span")],
            })
            .unwrap();
    }
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();

    assert_eq!(index.directory_of("design_brief"), Some("projects/orbit"));
    assert_eq!(index.directory_of("missing"), None);
    assert_eq!(
        index.sources_in_directory("projects/orbit"),
        vec!["design_brief", "release_notes"]
    );
    assert!(index.sources_in_directory("projects/missing").is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn high_document_frequency_terms_are_skipped() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-df-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let index = build_index(&dir);
    let hits = index
        .search("the", 10, 0.5, SourceFilter::default())
        .unwrap();
    assert!(hits.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn distinct_terms_keep_separate_posting_lists() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-terms-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    builder
        .add_source(IndexedSource {
            source_id: "doc_x",
            title: "",
            metadata: "",
            directory: "",
            body: "kestrel kestrel",
            date_ms: None,
            summary: "",
            span_ids: Vec::new(),
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "doc_y",
            title: "",
            metadata: "",
            directory: "",
            body: "osprey",
            date_ms: None,
            summary: "",
            span_ids: Vec::new(),
        })
        .unwrap();
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();

    let terms = index.load_terms().unwrap();
    assert_eq!(terms.len(), 2);
    for (term, ordinal, tf, source_id) in [("kestrel", 0, 2, "doc_x"), ("osprey", 1, 1, "doc_y")] {
        let postings = index.read_postings(&terms[term]).unwrap();
        assert_eq!(postings, vec![(ordinal, tf)]);
        let hits = index
            .search(term, 10, 1.0, SourceFilter::default())
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source_id, source_id);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn metadata_round_trips_and_is_searchable() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-meta-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    builder
        .add_source(IndexedSource {
            source_id: "doc_meta",
            title: "Policy",
            metadata: "author: Kira\nstatus: published\nrelated_pages: adr-stream-shape",
            directory: "docs/policies",
            body: "Standard overview",
            date_ms: None,
            summary: "Standard overview; 2025-05-01 policy published",
            span_ids: vec!["span_m0".to_string()],
        })
        .unwrap();
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();

    let info = index.source_info("doc_meta").unwrap();
    assert!(info.metadata.contains("related_pages: adr-stream-shape"));
    assert_eq!(
        info.summary,
        "Standard overview; 2025-05-01 policy published"
    );
    let hits = index
        .search("adr-stream-shape", 5, 1.0, SourceFilter::default())
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].source_id, "doc_meta");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn filter_restricts_search_and_lists_directories() {
    let dir =
        std::env::temp_dir().join(format!("finch-source-index-filter-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let index = build_index(&dir);
    let dirs = index.list_directories(Some("projects"));
    assert_eq!(dirs.get("projects/kestrel"), Some(&1));
    assert_eq!(dirs.len(), 1);
    let filter = SourceFilter {
        directory_prefix: Some("departments"),
        after_ms: None,
        before_ms: None,
    };
    let hits = index.search("deployment", 10, 1.0, filter).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].source_id, "doc_beta");
    assert_eq!(index.sources_matching(filter), vec![("doc_beta", None)]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn substring_prefilter_and_all_term_count_match_partial_and_intersected_terms() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-sub-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    builder
        .add_source(IndexedSource {
            source_id: "doc_1",
            title: "Rollout",
            metadata: "",
            directory: "ops",
            body: "Deployment TX12345 finished for gateway",
            date_ms: Some(1_000),
            summary: "",
            span_ids: vec!["s1".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "doc_2",
            title: "Archive",
            metadata: "",
            directory: "ops",
            body: "Redeployed gateway without ticket",
            date_ms: Some(2_000),
            summary: "",
            span_ids: vec!["s2".to_string()],
        })
        .unwrap();
    builder
        .add_source(IndexedSource {
            source_id: "doc_3",
            title: "Notes",
            metadata: "",
            directory: "notes",
            body: "Only gateway mentioned here",
            date_ms: Some(3_000),
            summary: "",
            span_ids: vec!["s3".to_string()],
        })
        .unwrap();
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();

    let sub_deploy = index
        .sources_matching_term_substrings(&["deploy".to_string()], 10, SourceFilter::default())
        .unwrap();
    assert_eq!(sub_deploy, vec!["doc_1", "doc_2"]);
    let sub_ticket = index
        .sources_matching_term_substrings(&["1234".to_string()], 10, SourceFilter::default())
        .unwrap();
    assert_eq!(sub_ticket, vec!["doc_1"]);

    assert_eq!(
        index
            .count_matching_all_terms(
                &["gateway".to_string(), "deployment".to_string()],
                SourceFilter::default(),
            )
            .unwrap(),
        1
    );
    let ops_filter = SourceFilter {
        directory_prefix: Some("ops"),
        after_ms: None,
        before_ms: None,
    };
    assert_eq!(
        index
            .count_matching_all_terms(&["gateway".to_string()], ops_filter)
            .unwrap(),
        2
    );
    assert_eq!(
        index
            .sources_matching_all_terms(&["gateway".to_string()], 1, ops_filter)
            .unwrap(),
        (2, vec!["doc_1".to_string()])
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sidecar_hydrates_details_lazily_and_answers_metadata_queries_in_memory() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-lazy-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    for (id, folder, title, date_ms, span) in [
        ("doc_alpha", "ops/runbooks", "Alpha", Some(1_000), "s_a"),
        ("doc_beta", "ops/runbooks", "Beta", Some(2_000), "s_b"),
        ("doc_gamma", "notes/weekly", "Gamma", None, "s_c"),
    ] {
        builder
            .add_source(IndexedSource {
                source_id: id,
                title,
                metadata: "owner: ops",
                directory: folder,
                body: "gateway failover checklist",
                date_ms,
                summary: "short summary",
                span_ids: vec![span.to_string()],
            })
            .unwrap();
    }
    builder.write(&dir).unwrap();
    assert!(dir.join(SOURCES_INDEX_FILE).exists());

    let index = SourceLexicalIndex::open(&dir).unwrap();
    assert!(index.details.iter().all(|slot| slot.get().is_none()));
    assert!(index.contains_source("doc_beta"));
    assert!(!index.contains_source("doc_missing"));
    assert_eq!(index.source_date_ms("doc_alpha"), Some(1_000));
    assert_eq!(index.source_date_ms("doc_gamma"), None);
    assert_eq!(index.directory_of("doc_gamma"), Some("notes/weekly"));
    let ops_after = SourceFilter {
        directory_prefix: Some("ops"),
        after_ms: Some(1_500),
        before_ms: None,
    };
    assert!(index.source_matches("doc_beta", ops_after));
    assert!(!index.source_matches("doc_alpha", ops_after));
    assert_eq!(
        index.sources_matching(ops_after),
        vec![("doc_beta", Some(2_000))]
    );
    assert_eq!(
        index.list_directories(Some("ops")).get("ops/runbooks"),
        Some(&2)
    );
    assert_eq!(
        index.search("failover", 5, 1.0, ops_after).unwrap().len(),
        1
    );
    assert!(index.details.iter().all(|slot| slot.get().is_none()));

    let beta = index.source_info("doc_beta").unwrap();
    assert_eq!(beta.title, "Beta");
    assert_eq!(beta.metadata, "owner: ops");
    assert_eq!(beta.summary, "short summary");
    assert_eq!(beta.date_ms, Some(2_000));
    assert!(index.details[0].get().is_none());
    assert!(index.details[1].get().is_some());
    assert!(index.details[2].get().is_none());

    assert_eq!(
        index.span_ids_for_source("doc_gamma").unwrap(),
        &["s_c".to_string()]
    );
    assert!(index.details[0].get().is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn legacy_v5_index_without_sidecar_opens_and_materializes_sidecar() {
    let dir =
        std::env::temp_dir().join(format!("finch-source-index-legacy-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = build_index(&dir);
    let sidecar_path = dir.join(SOURCES_INDEX_FILE);
    fs::remove_file(&sidecar_path).unwrap();
    assert!(!sidecar_path.exists());

    let legacy = SourceLexicalIndex::open(&dir).unwrap();
    assert_eq!(legacy.source_count(), 3);
    assert_eq!(legacy.directory_of("doc_alpha"), Some("projects/kestrel"));
    assert_eq!(
        legacy.span_ids_for_source("doc_alpha").unwrap(),
        &["span_a0".to_string(), "span_a1".to_string()]
    );
    assert!(sidecar_path.exists());

    let reopened = SourceLexicalIndex::open(&dir).unwrap();
    assert!(reopened.details.iter().all(|slot| slot.get().is_none()));
    assert_eq!(
        reopened.span_ids_for_source("doc_alpha").unwrap(),
        &["span_a0".to_string(), "span_a1".to_string()]
    );
    assert_eq!(
        reopened.source_info("doc_beta").unwrap().directory,
        "departments/finance"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn corrupt_sidecar_is_rejected() {
    let dir =
        std::env::temp_dir().join(format!("finch-source-index-corrupt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = build_index(&dir);
    let sidecar_path = dir.join(SOURCES_INDEX_FILE);
    let valid = fs::read(&sidecar_path).unwrap();

    fs::write(&sidecar_path, &valid[..10]).unwrap();
    assert!(SourceLexicalIndex::open(&dir).is_err());

    let mut bad_magic = valid.clone();
    bad_magic[0..4].copy_from_slice(b"XXXX");
    fs::write(&sidecar_path, &bad_magic).unwrap();
    assert!(SourceLexicalIndex::open(&dir).is_err());

    let mut bad_count = valid;
    bad_count[4..8].copy_from_slice(&99u32.to_le_bytes());
    fs::write(&sidecar_path, &bad_count).unwrap();
    assert!(SourceLexicalIndex::open(&dir).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stale_sidecar_refreshes_on_fsi1_magic_and_same_length_rewrite() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-stale-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut builder = SourceLexicalIndexBuilder::new();
    builder
        .add_source(IndexedSource {
            source_id: "doc_alpha",
            title: "Alpha",
            metadata: "",
            directory: "projects/kestrel",
            body: "failover",
            date_ms: Some(1_000),
            summary: "",
            span_ids: vec!["s0".to_string()],
        })
        .unwrap();
    builder.write(&dir).unwrap();

    let sidecar_path = dir.join(SOURCES_INDEX_FILE);
    let sources_path = dir.join(SOURCES_FILE);
    let initial_sidecar = fs::read(&sidecar_path).unwrap();
    assert_eq!(&initial_sidecar[0..4], sidecar::SIDECAR_MAGIC);

    let mut legacy_sidecar = initial_sidecar.clone();
    legacy_sidecar[0..4].copy_from_slice(b"FSI1");
    fs::write(&sidecar_path, &legacy_sidecar).unwrap();
    let upgraded = SourceLexicalIndex::open(&dir).unwrap();
    assert_eq!(upgraded.directory_of("doc_alpha"), Some("projects/kestrel"));
    assert_eq!(
        &fs::read(&sidecar_path).unwrap()[0..4],
        sidecar::SIDECAR_MAGIC
    );

    let original_jsonl = fs::read_to_string(&sources_path).unwrap();
    let rewritten_jsonl = original_jsonl
        .replace("projects/kestrel", "projects/falcon1")
        .replace("\"date_ms\":1000", "\"date_ms\":9999");
    assert_eq!(rewritten_jsonl.len(), original_jsonl.len());
    assert_ne!(rewritten_jsonl, original_jsonl);
    fs::write(&sources_path, &rewritten_jsonl).unwrap();

    let refreshed = SourceLexicalIndex::open(&dir).unwrap();
    assert_eq!(
        refreshed.directory_of("doc_alpha"),
        Some("projects/falcon1")
    );
    assert_eq!(refreshed.source_date_ms("doc_alpha"), Some(9_999));
    let refreshed_sidecar = fs::read(&sidecar_path).unwrap();
    assert_ne!(refreshed_sidecar, initial_sidecar);
    assert_eq!(&refreshed_sidecar[0..4], sidecar::SIDECAR_MAGIC);

    let reopened = SourceLexicalIndex::open(&dir).unwrap();
    assert!(reopened.details.iter().all(|slot| slot.get().is_none()));
    assert_eq!(reopened.directory_of("doc_alpha"), Some("projects/falcon1"));
    assert_eq!(reopened.source_date_ms("doc_alpha"), Some(9_999));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn from_existing_replaces_and_preserves_sources_and_postings() {
    let dir = std::env::temp_dir().join(format!("finch-source-index-inc-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let add = |b: &mut SourceLexicalIndexBuilder, id, dir_n, body, ms, sum, sp| {
        b.add_source(IndexedSource {
            source_id: id,
            title: sum,
            metadata: "rollup: true",
            directory: dir_n,
            body,
            date_ms: Some(ms),
            summary: sum,
            span_ids: vec![String::from(sp)],
        })
        .unwrap();
    };
    let mut b1 = SourceLexicalIndexBuilder::new();
    add(
        &mut b1,
        "doc_keep",
        "notes",
        "quantum telemetry",
        1_000,
        "kept",
        "sk0",
    );
    add(
        &mut b1,
        "doc_replace",
        "rollups",
        "obsolete phrase",
        2_000,
        "old",
        "sr0",
    );
    b1.write(&dir).unwrap();

    let existing = SourceLexicalIndex::open(&dir).unwrap();
    let replace = std::collections::BTreeSet::from(["doc_replace".to_string()]);
    let mut b2 = SourceLexicalIndexBuilder::from_existing(&existing, &replace).unwrap();
    drop(existing);
    add(
        &mut b2,
        "doc_replace",
        "rollups",
        "refreshed digest",
        2_000,
        "new",
        "sr1",
    );
    add(
        &mut b2,
        "doc_added",
        "rollups",
        "second overview",
        3_000,
        "day2",
        "sa0",
    );
    b2.write(&dir).unwrap();

    let updated = SourceLexicalIndex::open(&dir).unwrap();
    assert_eq!(updated.source_count(), 3);
    assert_eq!(updated.source_info("doc_keep").unwrap().summary, "kept");
    assert_eq!(updated.source_info("doc_replace").unwrap().summary, "new");
    assert_eq!(
        updated.span_ids_for_source("doc_replace"),
        Some(["sr1".to_string()].as_slice())
    );
    let top = |q| {
        updated
            .search(q, 5, 1.0, SourceFilter::default())
            .unwrap()
            .into_iter()
            .map(|h| h.source_id)
            .collect::<Vec<_>>()
    };
    assert!(top("obsolete").is_empty());
    assert_eq!(top("quantum"), vec!["doc_keep"]);
    assert_eq!(top("refreshed"), vec!["doc_replace"]);
    assert_eq!(top("second"), vec!["doc_added"]);
    let _ = fs::remove_dir_all(&dir);
}
