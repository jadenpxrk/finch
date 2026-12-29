use finch_memory::{
    add_correction, build_answer_ready_state_context, build_context, create_manual_claim,
    ingest_episode, stable_hash_hex, ActorKind, AnswerReadyStateProjection, AnswerSlotSupport,
    AnswerSupportContract, AnswerSupportState, ArtifactKind, ArtifactRecord, ChunkOptions,
    ClaimKind, ClaimPolarity, ClaimRecord, ContextOptions, CorrectionAuthority, CorrectionInput,
    CorrectionOperation, EntityRecord, EpisodeInput, ManualClaimInput, MemoryScope, MemoryStatus,
    ProfileRecord, SetStateRecord, SlotHistoryRecord, SlotHistoryVersion, SourceKind, SourceType,
    SpanRecord, SpanSearchHit, StateReadView, StateRecordKind, Visibility,
};
use std::fs;
use std::path::{Path, PathBuf};

const BENCHMARK_IDENTIFIERS: &[&str] = &[
    "meme",
    "enterpriserag",
    "longmemeval",
    "locomo",
    "gold_answer",
    "gold_label",
    "question_id",
];

const MAX_PRODUCT_FILE_LINES: usize = 1_000;

const OVERSIZED_PRODUCT_FILE_CAPS: &[(&str, usize)] = &[
    ("crates/finch-memory/src/json_api.rs", 1_401),
    ("crates/finch-memory/src/postgres/table.rs", 1_019),
    ("crates/finch-memory/src/store.rs", 1_200),
    ("crates/finch-memory/src/store/erasure.rs", 1_786),
    ("crates/finch-memory/src/store/rules/propagation.rs", 1_037),
    ("crates/finch-memory/src/store/search.rs", 1_735),
    ("crates/finch-memory/src/store/state_records.rs", 1_761),
    ("crates/finch-memory/src/types.rs", 1_803),
];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("finch-memory lives two directories under workspace root")
        .to_path_buf()
}

fn collect_product_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).expect("read source directory");
    for entry in entries {
        let path = entry.expect("read directory entry").path();
        if path.is_dir() {
            if path.file_name().is_some_and(|name| name == "tests") {
                continue;
            }
            collect_product_rs_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs")
            && path.file_name().is_none_or(|name| name != "tests.rs")
        {
            out.push(path);
        }
    }
}

fn product_code_before_tests(content: &str) -> &str {
    let lines: Vec<&str> = content.split_inclusive('\n').collect();
    let mut offset = 0;
    for (idx, line) in lines.iter().enumerate() {
        if line.trim_end() == "#[cfg(test)]" {
            let mut next = idx + 1;
            let mut in_attr = false;
            while let Some(following) = lines.get(next) {
                let trimmed = following.trim();
                if in_attr {
                    if trimmed.ends_with(']') {
                        in_attr = false;
                    }
                    next += 1;
                    continue;
                }
                if trimmed.is_empty() || trimmed.starts_with("//") {
                    next += 1;
                    continue;
                }
                if trimmed.starts_with("#[") {
                    if !trimmed.ends_with(']') {
                        in_attr = true;
                    }
                    next += 1;
                    continue;
                }
                if trimmed.starts_with("mod ") && trimmed.ends_with('{') {
                    return &content[..offset];
                }
                break;
            }
        }
        offset += line.len();
    }
    content
}

#[test]
fn no_benchmark_identifiers_in_product_code() {
    let root = workspace_root();
    let mut files = Vec::new();
    for rel in ["crates", "finch-py/src", "finch-node/src"] {
        collect_product_rs_files(&root.join(rel), &mut files);
    }
    files.sort();
    assert!(!files.is_empty(), "expected product Rust source files");

    let mut violations = Vec::new();
    for path in files {
        let content = fs::read_to_string(&path).expect("read Rust source file");
        let product = product_code_before_tests(&content);
        for (line_no, line) in product.lines().enumerate() {
            let lower = line.to_ascii_lowercase();
            for term in BENCHMARK_IDENTIFIERS {
                if lower.contains(term) {
                    let rel = path.strip_prefix(&root).unwrap_or(&path);
                    violations.push(format!(
                        "{}:{}: matched `{term}`",
                        rel.display(),
                        line_no + 1
                    ));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "benchmark identifiers found in product code:\n{}",
        violations.join("\n")
    );
}

#[test]
fn product_code_scan_only_stops_at_inline_test_module() {
    let sample = "\
#[cfg(test)]
fn helper() {}

fn real_product_code() {
    let _ = \"gold_answer\";
}

#[cfg(test)]
#[allow(clippy::too_many_lines, reason = \"fixture\")]
mod tests {
    const IGNORED: &str = \"locomo\";
}
";
    let product = product_code_before_tests(sample);
    assert!(product.contains("gold_answer"));
    assert!(!product.contains("locomo"));
}

fn sample_hit(id: &str, score: f32, text: &str, valid_from_ms: i64) -> SpanSearchHit {
    SpanSearchHit {
        score,
        span: SpanRecord {
            id: id.to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            source_type: SourceType::Episode,
            source_id: "ep_1".to_string(),
            byte_start: 0,
            byte_end: text.len() as i64,
            char_start: 0,
            char_end: text.chars().count() as i64,
            token_start: None,
            token_end: None,
            span_index: 0,
            text: text.to_string(),
            text_hash: stable_hash_hex(&[text]),
            chunker_version: "v1".to_string(),
            embedding_model: None,
            embedding_version: None,
            lexical_text: text.to_string(),
            created_at_ms: valid_from_ms,
            valid_from_ms: Some(valid_from_ms),
            valid_to_ms: None,
            provenance: Vec::new(),
        },
    }
}

fn sample_claim(scope: MemoryScope) -> ClaimRecord {
    ClaimRecord {
        id: "claim_city".to_string(),
        scope,
        status: MemoryStatus::Active,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        claim_text: "User lives in Denver.".to_string(),
        subject: Some("user".to_string()),
        predicate: Some("lives in".to_string()),
        object_value: Some("Denver".to_string()),
        subject_entity_id: Some("ent_user".to_string()),
        slot_id: Some("slot_user_city".to_string()),
        slot_facet: None,
        claim_kind: ClaimKind::Fact,
        cardinality: None,
        polarity: ClaimPolarity::Affirmative,
        source_span_ids: vec!["span_denver".to_string()],
        source_episode_ids: vec!["ep_1".to_string()],
        source_sequence_no: Some(2),
        asserted_by: "user".to_string(),
        extractor_version: None,
        confidence: Some(1.0),
        observed_at_ms: 20,
        valid_from_ms: Some(20),
        valid_to_ms: None,
        correction_ids: Vec::new(),
    }
}

fn sample_set_state(scope: MemoryScope) -> SetStateRecord {
    SetStateRecord {
        id: "set_allergy".to_string(),
        scope,
        status: MemoryStatus::Active,
        claim_kind: ClaimKind::Fact,
        subject: Some("user".to_string()),
        predicate: Some("allergy".to_string()),
        subject_entity_id: Some("ent_user".to_string()),
        slot_id: Some("slot_user_allergy".to_string()),
        members: vec!["peanuts".to_string(), "shellfish".to_string()],
        claim_ids: vec!["claim_a1".to_string(), "claim_a2".to_string()],
        source_span_ids: vec!["span_allergy".to_string()],
        source_episode_ids: vec!["ep_1".to_string()],
        observed_at_ms: 25,
        valid_from_ms: Some(25),
        valid_to_ms: None,
    }
}

fn sample_history() -> SlotHistoryRecord {
    SlotHistoryRecord {
        id: "hist_city".to_string(),
        slot_id: "slot_user_city".to_string(),
        subject_entity_id: Some("ent_user".to_string()),
        subject: Some("user".to_string()),
        predicate: Some("lives in".to_string()),
        versions: vec![SlotHistoryVersion {
            state_id: "state_boston".to_string(),
            state_kind: StateRecordKind::Current,
            object_value: Some("Boston".to_string()),
            members: Vec::new(),
            claim_ids: vec!["claim_boston".to_string()],
            correction_ids: Vec::new(),
            rule_ids: Vec::new(),
            source_span_ids: vec!["span_boston".to_string()],
            source_episode_ids: vec!["ep_1".to_string()],
            observed_at_ms: 10,
            valid_from_ms: Some(10),
            valid_to_ms: Some(20),
        }],
    }
}

fn sample_entity(scope: MemoryScope) -> EntityRecord {
    EntityRecord {
        id: "ent_user".to_string(),
        scope,
        status: MemoryStatus::Active,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "person".to_string(),
        canonical_name: "User".to_string(),
        aliases: vec!["self".to_string()],
        source_claim_ids: vec!["claim_city".to_string()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    }
}

fn sample_projection() -> AnswerReadyStateProjection {
    let scope = MemoryScope::new("default");
    AnswerReadyStateProjection {
        claims: vec![sample_claim(scope.clone())],
        set_states: vec![sample_set_state(scope.clone())],
        slot_histories: vec![sample_history()],
        rules: Vec::new(),
        rule_outcomes: Vec::new(),
        corrections: Vec::new(),
        entities: vec![sample_entity(scope)],
        proof_span_ids: vec!["span_denver".to_string(), "span_allergy".to_string()],
        support: AnswerSupportContract {
            state: AnswerSupportState::Supported,
            source_claim_ids: vec!["claim_city".to_string()],
            source_span_ids: vec!["span_denver".to_string()],
            slots: vec![AnswerSlotSupport {
                slot_id: "slot_user_city".to_string(),
                subject: Some("user".to_string()),
                predicate: Some("lives in".to_string()),
                view: StateReadView::Current,
                state: AnswerSupportState::Supported,
                source_claim_ids: vec!["claim_city".to_string()],
                source_span_ids: vec!["span_denver".to_string()],
            }],
        },
    }
}

fn sample_profile_and_artifact() -> (ProfileRecord, ArtifactRecord) {
    let scope = MemoryScope::new("default");
    let profile = ProfileRecord {
        id: "profile_1".to_string(),
        scope: scope.clone(),
        status: MemoryStatus::Active,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        subject_id: Some("ent_user".to_string()),
        profile_key: "style".to_string(),
        profile_text: "Prefer short answers.".to_string(),
        value_json: None,
        evidence_claim_ids: vec!["claim_city".to_string()],
        source_span_ids: vec!["span_denver".to_string()],
        generated_at_ms: 20,
        generator_version: "v1".to_string(),
        valid_from_ms: Some(20),
        valid_to_ms: None,
        correction_watermark: 0,
    };
    let artifact = ArtifactRecord {
        id: "artifact_1".to_string(),
        scope,
        status: MemoryStatus::Active,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        artifact_kind: ArtifactKind::File,
        title: "notes.txt".to_string(),
        uri: Some("file:///notes.txt".to_string()),
        blob_ref: None,
        mime_type: Some("text/plain".to_string()),
        content_hash: stable_hash_hex(&["notes.txt"]),
        source_created_at_ms: None,
        source_modified_at_ms: None,
        created_at_ms: 15,
        ingested_at_ms: 15,
        valid_from_ms: Some(15),
        valid_to_ms: None,
        extracted_text_ref: Some("span_denver".to_string()),
        metadata_json: None,
    };
    (profile, artifact)
}

#[test]
fn context_packing_is_deterministic_across_repeated_calls() {
    let (profile, artifact) = sample_profile_and_artifact();
    let projection = sample_projection();
    let hits = vec![
        sample_hit("span_denver", 0.95, "I moved to Denver in May.", 20),
        sample_hit(
            "span_allergy",
            0.85,
            "Allergies: peanuts and shellfish.",
            25,
        ),
        sample_hit("span_boston", 0.70, "I used to live in Boston.", 10),
    ];
    let options = ContextOptions {
        token_budget: 2_048,
        include_provenance: true,
    };

    let baseline = build_answer_ready_state_context(
        std::slice::from_ref(&profile),
        &projection,
        std::slice::from_ref(&artifact),
        &hits,
        options.clone(),
    );
    assert!(!baseline.body.is_empty());
    for _ in 0..20 {
        let repeated = build_answer_ready_state_context(
            std::slice::from_ref(&profile),
            &projection,
            std::slice::from_ref(&artifact),
            &hits,
            options.clone(),
        );
        assert_eq!(repeated, baseline);
        assert_eq!(repeated.body.as_bytes(), baseline.body.as_bytes());
    }

    let raw_baseline = build_context(&hits, options.clone());
    for _ in 0..20 {
        let repeated = build_context(&hits, options.clone());
        assert_eq!(repeated, raw_baseline);
        assert_eq!(repeated.body.as_bytes(), raw_baseline.body.as_bytes());
    }
}

fn sample_episode_input(scope: MemoryScope) -> EpisodeInput {
    EpisodeInput {
        id: None,
        scope,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        source_kind: SourceKind::UserMessage,
        actor: ActorKind::User,
        sequence_no: 1,
        event_time_ms: Some(100),
        valid_from_ms: Some(100),
        valid_to_ms: None,
        raw_text: "The release lead is Ada.".to_string(),
        blob_ref: None,
        mime_type: None,
        causal_parent_ids: Vec::new(),
        metadata_json: None,
    }
}

fn sample_claim_input(scope: MemoryScope) -> ManualClaimInput {
    ManualClaimInput {
        id: None,
        scope,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        claim_text: "Release lead is Ada.".to_string(),
        subject: Some("release".to_string()),
        predicate: Some("lead".to_string()),
        object_value: Some("Ada".to_string()),
        claim_kind: ClaimKind::Fact,
        cardinality: None,
        polarity: ClaimPolarity::Affirmative,
        source_span_ids: Vec::new(),
        source_episode_ids: Vec::new(),
        asserted_by: "user".to_string(),
        confidence: Some(1.0),
        observed_at_ms: 100,
        valid_from_ms: Some(100),
        valid_to_ms: None,
    }
}

fn sample_correction_input(scope: MemoryScope) -> CorrectionInput {
    CorrectionInput {
        id: None,
        scope,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        operation: CorrectionOperation::Retract,
        target_type: "claim".to_string(),
        target_ids: vec!["claim_1".to_string()],
        target_selector: None,
        new_value: None,
        reason: None,
        actor: ActorKind::User,
        authority: CorrectionAuthority::User,
        effective_at_ms: Some(200),
        applies_valid_from_ms: None,
        applies_valid_to_ms: None,
        cascade_policy: None,
        metadata_json: None,
    }
}

#[test]
fn generated_record_ids_are_deterministic_and_scope_isolated() {
    let mut scope_a = MemoryScope::new("space");
    scope_a.tenant_id = Some("tenant_a".to_string());
    let mut scope_b = MemoryScope::new("space");
    scope_b.tenant_id = Some("tenant_b".to_string());

    let ep_a1 = ingest_episode(
        sample_episode_input(scope_a.clone()),
        100,
        &ChunkOptions::default(),
    );
    let ep_a2 = ingest_episode(
        sample_episode_input(scope_a.clone()),
        100,
        &ChunkOptions::default(),
    );
    let ep_b = ingest_episode(
        sample_episode_input(scope_b.clone()),
        100,
        &ChunkOptions::default(),
    );
    assert_eq!(ep_a1.episode.id, ep_a2.episode.id);
    assert_eq!(ep_a1.spans[0].id, ep_a2.spans[0].id);
    assert_ne!(ep_a1.episode.id, ep_b.episode.id);

    assert_eq!(
        create_manual_claim(sample_claim_input(scope_a.clone())).id,
        create_manual_claim(sample_claim_input(scope_a.clone())).id
    );
    assert_ne!(
        create_manual_claim(sample_claim_input(scope_a.clone())).id,
        create_manual_claim(sample_claim_input(scope_b.clone())).id
    );

    assert_eq!(
        add_correction(sample_correction_input(scope_a.clone()), 200).id,
        add_correction(sample_correction_input(scope_a.clone()), 200).id
    );
    assert_ne!(
        add_correction(sample_correction_input(scope_a), 200).id,
        add_correction(sample_correction_input(scope_b), 200).id
    );
}

fn collect_all_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_all_rs_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn agents_md_budget_and_test_quality_hold() {
    let root = workspace_root();
    let agents_size = fs::metadata(root.join("AGENTS.md"))
        .expect("AGENTS.md must exist")
        .len();
    assert!(
        agents_size <= 1200,
        "AGENTS.md grew to {agents_size} bytes (budget 1200); move rules into clippy or invariants.rs"
    );

    let tautologies = [
        concat!("assert!", "(true)"),
        concat!("assert_eq!", "(true, true)"),
        concat!("assert_eq!", "(false, false)"),
    ];
    let bare_ignore = concat!("#[", "ignore]");

    let mut files = Vec::new();
    collect_all_rs_files(&root.join("crates"), &mut files);
    let mut offenders = Vec::new();
    for path in files {
        if path.file_name().and_then(|n| n.to_str()) == Some("invariants.rs") {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .display()
            .to_string();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if tautologies.iter().any(|pat| trimmed.contains(pat)) {
                offenders.push(format!("{rel}:{}: tautological assertion", idx + 1));
            }
            if trimmed == bare_ignore {
                offenders.push(format!(
                    "{rel}:{}: unreasoned #[ignore]; require #[ignore = \"reason\"]",
                    idx + 1
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "test-quality guardrail violations:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn product_file_line_counts_hold_ratchet() {
    let root = workspace_root();
    let mut files = Vec::new();
    collect_product_rs_files(&root.join("crates"), &mut files);
    files.sort();
    assert!(!files.is_empty(), "expected product Rust source files");

    let mut line_counts = std::collections::BTreeMap::new();
    let mut violations = Vec::new();
    for path in files {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let lines = fs::read_to_string(&path)
            .expect("read Rust source file")
            .lines()
            .count();
        let cap = OVERSIZED_PRODUCT_FILE_CAPS
            .iter()
            .find(|(entry, _)| *entry == rel)
            .map_or(MAX_PRODUCT_FILE_LINES, |(_, cap)| *cap);
        if lines > cap {
            violations.push(format!(
                "{rel}: {lines} lines exceeds cap {cap} (split into submodules)"
            ));
        }
        line_counts.insert(rel, lines);
    }
    for &(rel, _) in OVERSIZED_PRODUCT_FILE_CAPS {
        match line_counts.get(rel) {
            None => violations.push(format!(
                "{rel}: missing from workspace; remove stale entry from OVERSIZED_PRODUCT_FILE_CAPS"
            )),
            Some(&lines) if lines <= MAX_PRODUCT_FILE_LINES => violations.push(format!(
                "{rel}: now {lines} lines (<= {MAX_PRODUCT_FILE_LINES}); remove from OVERSIZED_PRODUCT_FILE_CAPS"
            )),
            Some(_) => {}
        }
    }
    assert!(
        violations.is_empty(),
        "product file line-count ratchet violations:\n{}",
        violations.join("\n")
    );
}
