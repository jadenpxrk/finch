use super::providers::*;
use super::synthesis::*;
use super::*;
use finch_memory::{lexical_terms, SourceLexicalIndex};
use std::collections::BTreeMap;

#[test]
fn tool_args_put_flags_before_double_dash_and_positionals() {
    let input =
        json!({"limit": 5, "exact": true, "query": "retry limit", "source": "docs", "sort": null});
    assert_eq!(
        tool_args("find", &input).unwrap(),
        [
            "--exact",
            "--limit",
            "5",
            "--source",
            "docs",
            "--",
            "retry limit"
        ]
    );
    let input = json!({"text": "PROJ-104", "id": "doc_1"});
    assert_eq!(
        tool_args("check", &input).unwrap(),
        ["--", "doc_1", "PROJ-104"]
    );
    assert_eq!(
        tool_args("links", &json!({"id": "doc_1"})).unwrap(),
        ["--", "doc_1"]
    );
    assert_eq!(
        tool_args("list", &json!({"sort": "oldest", "snippets": true})).unwrap(),
        ["--snippets", "--sort", "oldest"]
    );
    let grep_args = tool_args("grep", &json!({"regex": "--snippets"})).unwrap();
    let parsed = Options::parse(&grep_args).unwrap();
    assert_eq!(parsed.text(), "--snippets");
    assert!(parsed.flag("snippets").is_none());
    let grep_count_args = tool_args("grep", &json!({"regex": "fallback", "count": true})).unwrap();
    let parsed_count = Options::parse(&grep_count_args).unwrap();
    assert_eq!(parsed_count.text(), "fallback");
    assert!(parsed_count.flag("count").is_some());
    let facts_args = tool_args(
        "facts",
        &json!({"query": "expiry", "subject": "contractor", "history": true}),
    )
    .unwrap();
    let parsed_facts = Options::parse(&facts_args).unwrap();
    assert_eq!(parsed_facts.text(), "expiry");
    assert_eq!(parsed_facts.flag("subject"), Some("contractor"));
    assert!(parsed_facts.flag("history").is_some());
    assert!(tool_args("rm", &json!({})).is_err());
}

#[test]
fn alt_system_prompt_replaces_literal_first_rule_without_contradiction() {
    let pass1 = system_prompt(false);
    let pass2 = system_prompt(true);
    assert!(pass1.contains("exact question first"));
    assert!(!pass2.contains("exact question first"));
    assert!(pass2.contains("independent second-pass search"));
    let full_req = build_request(
        Provider::Anthropic,
        "claude-haiku-5-5",
        "q",
        "medium",
        &pass2,
        &tools(),
        false,
    );
    let serialized = full_req.to_string();
    assert!(!serialized.contains("exact question"));
}

#[test]
fn hydrated_docs_cap_and_missing_bodies_track_only_present_ids() {
    let docs = [
        ("doc_a", "doc_a | A".to_string(), "", Some("first body"), 0),
        ("doc_missing", "doc_missing | M".to_string(), "", None, 1),
        ("doc_b", "doc_b | B".to_string(), "", Some("second body"), 2),
    ];
    let (out, hydrated) = hydrate_and_collapse_docs(&docs, (&[], &[]), 32, 100, None);
    assert!(hydrated.contains("doc_a"));
    assert!(!hydrated.contains("doc_missing"));
    assert!(!hydrated.contains("doc_b"));
    assert!(!out.contains("doc_missing"));
    assert!(out.chars().count() <= 32);
    assert!(
        invalid_answer_ids(&json!({"answer": "ok", "document_ids": ["doc_a"]}), |id| {
            hydrated.contains(id)
        })
        .is_none()
    );
    assert!(invalid_answer_ids(
        &json!({"answer": "ok", "document_ids": ["doc_missing"]}),
        |id| hydrated.contains(id)
    )
    .is_some());
    assert!(
        invalid_answer_ids(&json!({"answer": "ok", "document_ids": ["doc_b"]}), |id| {
            hydrated.contains(id)
        })
        .is_some()
    );

    let utf8_body = "é".repeat(25);
    let utf8_docs = [("doc_u", "u".to_string(), "", Some(utf8_body.as_str()), 0)];
    let (utf8_out, utf8_hydrated) =
        hydrate_and_collapse_docs(&utf8_docs, (&[], &[]), 35, 100, None);
    assert!(utf8_hydrated.contains("doc_u"));
    assert_eq!(utf8_out.chars().count(), 32);
    assert!(utf8_out.len() > 35);

    let long_doc = format!(
        "Intro paragraph about project setup.\n\n{}\n\nFinal decision: deadline moved to March 27.",
        "Filler paragraph with unrelated chatter.\n\n".repeat(40)
    );
    let excerpt = select_relevant_excerpts(
        &long_doc,
        &["deadline".to_string(), "march".to_string()],
        &[],
        220,
        None,
    );
    assert!(excerpt.contains("Intro paragraph"));
    assert!(excerpt.contains("deadline moved to March 27"));
    assert!(excerpt.contains("[...]"));
    assert!(excerpt.chars().count() <= 220);
}

#[test]
fn skipped_answer_items_targets_only_selected_index_with_null_ids() {
    let uses = [
        json!({"id": null, "name": "find", "input": {"query": "q"}}),
        json!({"id": null, "name": "answer", "input": {"answer": "a", "document_ids": []}}),
    ];
    let items = skipped_answer_items(&uses, 1, "verify first");
    assert!(items[0].content.starts_with("skipped:"));
    assert_eq!(items[1].content, "verify first");
    let hydrated = BTreeSet::from(["doc_a".to_string()]);
    let (empty_items, trailing) = synthesis_retry_feedback(&[], &hydrated);
    assert!(empty_items.is_empty());
    assert!(trailing.unwrap().contains("Call the answer tool"));
    let bad_uses = [json!({
        "id": "call_1",
        "name": "answer",
        "input": {"answer": "ok", "document_ids": ["doc_bad"]}
    })];
    let (retry_items, retry_trailing) = synthesis_retry_feedback(&bad_uses, &hydrated);
    assert!(retry_trailing.is_none());
    assert_eq!(retry_items.len(), 1);
    assert!(retry_items[0].is_error && retry_items[0].content.contains("doc_bad"));
}

#[test]
fn invalid_answer_ids_rejects_unknown_citations_and_empty_answers() {
    let valid = |id: &str| id == "doc_a" || id == "doc_b";
    assert_eq!(
        invalid_answer_ids(
            &json!({"answer": "verified", "document_ids": ["doc_a", "doc_b"]}),
            valid
        ),
        None
    );
    let err = invalid_answer_ids(
        &json!({"answer": "verified", "document_ids": ["doc_a", "doc_typo"]}),
        valid,
    )
    .expect("unknown id should be rejected");
    assert!(err.contains("doc_typo"));
    assert!(invalid_answer_ids(&json!({"answer": "ok", "document_ids": "doc_a"}), valid).is_some());
    assert!(invalid_answer_ids(&json!({"document_ids": []}), valid).is_some());
    assert!(invalid_answer_ids(&json!({"answer": "   ", "document_ids": []}), valid).is_some());
}

#[test]
fn answer_followup_nudge_flags_unread_multidoc_and_single_pass_not_found() {
    let one_ctx = vec![json!({"tool": "context", "input": {"question": "q"}})];
    assert!(answer_followup_nudge(
        &json!({"answer": "No se encontró información.", "document_ids": []}),
        &one_ctx
    )
    .is_some());
    assert!(answer_followup_nudge(
        &json!({"answer": "Cannot confirm further details beyond doc_a.", "document_ids": ["doc_a"]}),
        &one_ctx
    )
    .is_none());
    let two_ctx = vec![
        json!({"tool": "context", "input": {"question": "q"}}),
        json!({"tool": "context", "input": {"question": "q2"}}),
    ];
    assert!(answer_followup_nudge(
        &json!({"answer": "Could not find this.", "document_ids": []}),
        &two_ctx
    )
    .is_none());
    let trace_one_show = vec![
        json!({"tool": "context", "input": {"question": "q"}}),
        json!({"tool": "show", "input": {"id": "doc_a"}}),
    ];
    assert!(answer_followup_nudge(
        &json!({"answer": "Short single-doc answer.", "document_ids": ["doc_a"]}),
        &trace_one_show
    )
    .is_none());
    assert!(answer_followup_nudge(
        &json!({"answer": "Brief.", "document_ids": ["doc_a", "doc_b"]}),
        &trace_one_show
    )
    .expect("unread second cited doc should trigger nudge")
    .contains("doc_b"));
    let trace_errored_show = vec![
        json!({"tool": "show", "input": {"id": "doc_a"}, "is_error": false}),
        json!({"tool": "show", "input": {"id": "doc_b"}, "is_error": true}),
    ];
    assert!(answer_followup_nudge(
        &json!({"answer": "Brief.", "document_ids": ["doc_a", "doc_b"]}),
        &trace_errored_show
    )
    .expect("failed show must not count as read")
    .contains("doc_b"));
    let trace_both_ok = vec![
        json!({"tool": "show", "input": {"id": "doc_a"}, "is_error": false}),
        json!({"tool": "show", "input": {"id": "doc_b"}, "is_error": false}),
    ];
    assert!(answer_followup_nudge(
        &json!({"answer": "Brief.", "document_ids": ["doc_a", "doc_b"]}),
        &trace_both_ok
    )
    .is_none());
    let trace_facts = vec![json!({"tool": "facts", "input": {}, "has_facts": true})];
    assert!(answer_followup_nudge(
        &json!({"answer": "Owner is Bob.", "document_ids": []}),
        &trace_facts
    )
    .is_none());
}

#[test]
fn synth_model_prefers_explicit_flag_then_env_then_fallback() {
    assert_eq!(
        resolve_synth_model(None, None, "claude-haiku-5-5"),
        "claude-haiku-5-5"
    );
    assert_eq!(
        resolve_synth_model(None, Some("claude-sonnet-5-5"), "claude-haiku-5-5"),
        "claude-sonnet-5-5"
    );
    assert_eq!(
        resolve_synth_model(
            Some("claude-opus-5-5"),
            Some("claude-sonnet-5-5"),
            "claude-haiku-5-5"
        ),
        "claude-opus-5-5"
    );
}

#[test]
fn select_relevant_excerpts_uses_whole_words_unicode_and_windows_oversized_chunks() {
    let noise = "this thinking banana rain inside basin is a trivial chatter block. ".repeat(4);
    let target = "Final decision: Café Zürich budget is 42,000 CHF.";
    let doc = format!("Opening header.\n\n{noise}\n\n{noise}\n\n{target}");
    let q_terms = lexical_terms("What is the café budget in a decision?");
    let excerpt = select_relevant_excerpts(&doc, &q_terms, &[], 180, None);
    assert!(excerpt.contains("Café Zürich"), "got: {excerpt}");
    assert!(excerpt.contains("42,000 CHF"), "got: {excerpt}");

    let paraphrased = format!(
        "Opening header.\n\n{}\n\nSettled on Redis cluster with 300ms failover.",
        "Routine status update.\n\n".repeat(12)
    );
    let p_q = lexical_terms("What caching architecture was chosen?");
    let p_a = lexical_terms("Redis cluster with 300ms failover");
    let p_excerpt = select_relevant_excerpts(&paraphrased, &p_q, &p_a, 180, None);
    assert!(p_excerpt.contains("Redis cluster"), "got: {p_excerpt}");

    let oversized = format!(
        "{} target_needle=9981 {}",
        "filler ".repeat(120),
        "tail ".repeat(120)
    );
    let big_doc = format!("Opening summary.\n\nMiddle chatter.\n\n{oversized}");
    let big_terms = lexical_terms("target_needle");
    let big_excerpt = select_relevant_excerpts(&big_doc, &big_terms, &[], 240, None);
    assert!(
        big_excerpt.contains("target_needle=9981"),
        "got: {big_excerpt}"
    );

    assert!(rare_terms_undercovered(
        &["kestrel", "failover", "redis"],
        &[],
        "Unrelated memo about billing policy."
    ));
    assert!(rare_terms_undercovered(
        &["kestrel", "failover", "redis"],
        &["eng205"],
        "Kestrel failover uses a Redis sentinel."
    ));
    assert!(!rare_terms_undercovered(
        &["kestrel", "failover", "redis"],
        &["kestrel"],
        "Kestrel failover uses a Redis sentinel."
    ));
    assert!(!rare_terms_undercovered(&[], &[], "Any body"));
}

#[test]
fn select_relevant_excerpts_preserves_dense_matching_turns_across_languages() {
    let open = format!(
        "Usuario: {} Detalle final: reunión en Coral Street.",
        "Planificamos la ruta con cuidado. ".repeat(6)
    );
    let verbose = format!(
        "Asistente: Consejos generales de ruta. {}",
        "Siempre revisa el tráfico de ruta y las paradas en ruta. ".repeat(14)
    );
    let dense = "Asistente: Reserva confirmada en Coral Street para 10 paradas.";
    let doc = format!("{open}\n\n{verbose}\n\n{dense}");
    let q_terms = lexical_terms("ruta paradas Coral Street reserva");
    let excerpt = select_relevant_excerpts(&doc, &q_terms, &[], 540, None);
    assert!(
        excerpt.contains("Detalle final: reunión en Coral Street."),
        "opening match clipped: {excerpt}"
    );
    assert!(
        excerpt.contains("Reserva confirmada en Coral Street para 10 paradas"),
        "dense turn lost to verbose boilerplate: {excerpt}"
    );

    let unrelated_open = format!("사용자: {}", "일반적인 날씨 인사와 잡담입니다. ".repeat(14));
    let target_turn = "어시스턴트: 핵심 결정: cluster-east TLS 인증서를 30일마다 교체합니다.";
    let doc2 = format!("{unrelated_open}\n\n어시스턴트: 네, 알겠습니다.\n\n{target_turn}");
    let q2 = lexical_terms("TLS 인증서를 cluster-east 교체합니다");
    let excerpt2 = select_relevant_excerpts(&doc2, &q2, &[], 360, None);
    assert!(
        excerpt2.contains("cluster-east TLS 인증서를 30일마다 교체합니다"),
        "unrelated opening starved interior turn: {excerpt2}"
    );
}

#[test]
fn citation_pruning_inspected_extraction_and_duplicate_collapsing_work_deterministically() {
    assert!(extract_inspected_ids("context", &json!({}), false).is_empty());
    assert_eq!(
        extract_inspected_ids("show", &json!({"id": "doc_9"}), false),
        vec!["doc_9".to_string()]
    );
    assert!(extract_inspected_ids("show", &json!({"id": "doc_9"}), true).is_empty());

    let mut ids = Vec::new();
    let mut texts = BTreeMap::new();
    let mut inspected = BTreeSet::new();
    for i in 0..25 {
        let id = format!("doc_{i:02}");
        if i < 5 {
            inspected.insert(id.clone());
            texts.insert(id.clone(), "aurora failover threshold 300ms".to_string());
        } else if i == 24 {
            texts.insert(id.clone(), "unique_novel_token redis sentinel".to_string());
        } else {
            texts.insert(id.clone(), "generic status chatter".to_string());
        }
        ids.push(id);
    }
    let q = lexical_terms("aurora failover unique_novel_token");
    let pruned = prune_cited_ids(&ids, &inspected, &BTreeSet::new(), &texts, &q, &[], None);
    assert!(pruned.len() <= 21);
    assert!(pruned.contains(&"doc_00".to_string()));
    assert!(pruned.contains(&"doc_24".to_string()));

    let mut rel_ids = Vec::new();
    let mut rel_texts = BTreeMap::new();
    for i in 0..30 {
        let id = format!("rel_{i:02}");
        rel_texts.insert(
            id.clone(),
            format!("aurora failover benchmark iteration {i}"),
        );
        rel_ids.push(id);
    }
    let kept_relevant = prune_cited_ids(
        &rel_ids,
        &BTreeSet::new(),
        &BTreeSet::new(),
        &rel_texts,
        &q,
        &[],
        None,
    );
    assert_eq!(kept_relevant.len(), 30);

    let base = "Line one common.\nLine two common.\nLine three common.\nLine four common.";
    let dup = "Line one common.\nLine two common.\nLine three common.\nLine four common.\nExtra novel note: approved by Elena.";
    let (rendered, _) = hydrate_and_collapse_docs(
        &[
            (
                "d1",
                "d1  2025-01-01  ops | Base".to_string(),
                "",
                Some(base),
                0,
            ),
            (
                "d2",
                "d2  2025-01-02  ops | Dup".to_string(),
                "",
                Some(dup),
                1,
            ),
        ],
        (&[], &[]),
        20_000,
        10_000,
        None,
    );
    assert!(rendered.contains("## d2  2025-01-02"));
    assert!(rendered.contains("Repeated lines from d1 omitted"));
    assert!(rendered.contains("approved by Elena"));
}

#[test]
fn wants_vertex_and_auth_resolution_protect_pinned_routing() {
    assert!(!wants_vertex(None, None, None));
    assert!(wants_vertex(Some("1"), None, None));
    assert!(wants_vertex(None, Some("my-proj"), None));
    assert!(wants_vertex(None, None, Some("us-central1")));
    assert!(
        resolve_gemini_auth(None, Some("my-proj"), None, Some("k".into()), || Ok(None)).is_err()
    );
    assert!(
        resolve_gemini_auth(None, None, Some("us-central1"), Some("k".into()), || Ok(
            None
        ))
        .is_err()
    );
    assert!(matches!(
        resolve_gemini_auth(Some("1"), None, Some("global"), Some("k".into()), || {
            Ok(None)
        })
        .unwrap(),
        ProviderAuth::GeminiApiKey { vertex: true, .. }
    ));
    assert!(matches!(
        resolve_gemini_auth(None, None, None, Some("k".into()), || Err(
            Status::invalid_argument("unsupported service_account")
        ))
        .unwrap(),
        ProviderAuth::GeminiApiKey { vertex: false, .. }
    ));
}

#[test]
fn gemini_helpers_convert_tools_calls_and_usage() {
    assert_eq!(provider_for("gemini-4-hydrogen"), Provider::Gemini);
    assert_eq!(provider_for("claude-haiku-5-5"), Provider::Anthropic);
    let decls = anthropic_tools_to_gemini(&tools());
    let first = &decls.as_array().expect("declarations")[0];
    assert_eq!(first["name"], "context");
    assert_eq!(first["parameters"]["type"], "OBJECT");
    assert!(first["parameters"].get("additionalProperties").is_none());
    let content = json!({
        "role": "model",
        "parts": [
            {"thoughtSignature": "sig123", "functionCall": {"id": "call_abc", "name": "find", "args": {"query": "ttl"}}}
        ]
    });
    let uses = gemini_tool_uses(&content);
    assert_eq!(uses.len(), 1);
    assert_eq!(uses[0]["id"], "call_abc");
    assert_eq!(uses[0]["name"], "find");
    assert_eq!(uses[0]["input"]["query"], "ttl");
    let usage = gemini_usage(&json!({
        "promptTokenCount": 1000,
        "cachedContentTokenCount": 400,
        "candidatesTokenCount": 120,
        "thoughtsTokenCount": 80
    }));
    assert_eq!(usage["input_tokens"], 600);
    assert_eq!(usage["cache_read_input_tokens"], 400);
    assert_eq!(usage["output_tokens"], 200);
}

#[test]
fn gemini_tool_turn_preserves_call_id_and_folds_trailing_text() {
    let mut req = json!({"contents": []});
    let items = vec![
        ToolResultItem {
            id: json!("call_123"),
            name: "find".to_string(),
            content: "hit 1".to_string(),
            is_error: false,
        },
        ToolResultItem {
            id: Value::Null,
            name: "find".to_string(),
            content: "hit 2".to_string(),
            is_error: false,
        },
    ];
    push_tool_turn(Provider::Gemini, &mut req, &items, Some("step limit")).expect("push");
    let parts = req["contents"][0]["parts"].as_array().expect("parts");
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["functionResponse"]["id"], "call_123");
    assert!(parts[1]["functionResponse"].get("id").is_none());
    assert!(parts[1].get("text").is_none());
    let content = parts[1]["functionResponse"]["response"]["content"]
        .as_str()
        .expect("content");
    assert!(content.contains("hit 2") && content.contains("step limit"));

    let mut text_only = json!({"contents": []});
    push_tool_turn(Provider::Gemini, &mut text_only, &[], Some("call answer")).expect("push");
    assert_eq!(text_only["contents"][0]["parts"][0]["text"], "call answer");
}

#[test]
fn parse_vertex_adc_reads_project_and_oauth_fields() {
    let raw = r#"{"type":"authorized_user","client_id":"cid","client_secret":"csec","refresh_token":"rtok","quota_project_id":"proj-1"}"#;
    let auth = parse_vertex_adc(raw, None, None).expect("adc parse");
    match auth {
        ProviderAuth::VertexAdc {
            project,
            location,
            client_id,
            client_secret,
            refresh_token,
        } => {
            assert_eq!(project, "proj-1");
            assert_eq!(location, "global");
            assert_eq!(client_id, "cid");
            assert_eq!(client_secret, "csec");
            assert_eq!(refresh_token, "rtok");
        }
        _ => panic!("expected VertexAdc"),
    }
    let sa = r#"{"type":"service_account","project_id":"proj-1"}"#;
    let err = parse_vertex_adc(sa, None, None).err().expect("sa rejected");
    assert!(err.message().contains("service_account"));
}

#[test]
fn vertex_generate_url_uses_regional_host_and_rejects_bad_locations() {
    assert_eq!(
        vertex_generate_url("p1", "global", "gemini-4-hydrogen").unwrap(),
        "https://aiplatform.googleapis.com/v1/projects/p1/locations/global/publishers/google/models/gemini-4-hydrogen:generateContent"
    );
    assert_eq!(
        vertex_generate_url("p1", "us-central1", "gemini-4-hydrogen").unwrap(),
        "https://us-central1-aiplatform.googleapis.com/v1/projects/p1/locations/us-central1/publishers/google/models/gemini-4-hydrogen:generateContent"
    );
    assert!(vertex_generate_url("p1", "evil.com#", "gemini-4-hydrogen").is_err());
    assert!(vertex_generate_url("p1", "us-central1.evil.com", "gemini-4-hydrogen").is_err());
    assert!(vertex_generate_url("p1/evil", "global", "gemini-4-hydrogen").is_err());
}

#[test]
fn validate_effort_and_empty_gemini_turn_reject_invalid_inputs() {
    for model in [
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
    ] {
        assert!(validate_effort(Provider::Anthropic, model, "xhigh", true).is_ok());
    }
    let anth_req = build_request(
        Provider::Anthropic,
        "claude-haiku-5-5",
        "q",
        "high",
        "sys",
        &json!([]),
        false,
    );
    assert_eq!(anth_req["output_config"]["effort"], "high");
    assert!(validate_effort(Provider::Anthropic, "claude-3-5-sonnet", "xhigh", true).is_err());
    assert!(validate_effort(Provider::Anthropic, "claude-opus-4-5", "max", true).is_err());
    assert!(validate_effort(Provider::Anthropic, "claude-opus-4-5", "high", true).is_ok());
    assert!(validate_effort(Provider::Gemini, "gemini-4-hydrogen", "xhigh", true).is_ok());
    assert!(validate_effort(Provider::Gemini, "gemini-4-neon", "xhigh", true).is_ok());
    assert!(validate_effort(Provider::Gemini, "gemini-3.1-pro-preview", "xhigh", true).is_err());
    assert!(validate_effort(Provider::Gemini, "gemini-4-carbon", "xhigh", true).is_err());
    assert!(validate_effort(Provider::Gemini, "gemini-3-flash", "xhigh", true).is_err());
    assert_eq!(gemini_thinking_level("gemini-4-hydrogen", "max"), "XHIGH");
    assert_eq!(gemini_thinking_level("gemini-4-neon", "max"), "XHIGH");
    assert_eq!(
        gemini_thinking_level("gemini-3.1-pro-preview", "max"),
        "HIGH"
    );
    assert_eq!(gemini_thinking_level("gemini-4-carbon", "max"), "HIGH");
    let legacy = build_request(
        Provider::Gemini,
        "gemini-2.5-pro",
        "q",
        "medium",
        "sys",
        &json!([]),
        false,
    );
    assert!(legacy["generationConfig"].get("thinkingConfig").is_none());
    let modern = build_request(
        Provider::Gemini,
        "gemini-4-neon",
        "q",
        "max",
        "sys",
        &json!([]),
        false,
    );
    assert_eq!(
        modern["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "XHIGH"
    );
    assert!(validate_effort(Provider::Gemini, "gemini-4-hydrogen", "med", true).is_err());
    assert!(validate_effort(Provider::Anthropic, "claude-opus-5-5", "bogus", true).is_err());
    let empty = json!({"candidates": [{"finishReason": "MAX_TOKENS", "content": {"role": "model", "parts": []}}]});
    assert!(parse_gemini_turn(&empty).is_err());
    let safety = json!({"candidates": [{"finishReason": "SAFETY"}]});
    assert!(parse_gemini_turn(&safety).expect("refusal ok").refusal);
}

#[test]
fn anthropic_effort_omits_and_rejects_unsupported_models() {
    for model in [
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-5-20250929",
        "claude-3-5-sonnet-20241022",
    ] {
        assert!(validate_effort(Provider::Anthropic, model, "medium", false).is_ok());
        assert!(validate_effort(Provider::Anthropic, model, "medium", true).is_err());
        assert!(validate_effort(Provider::Anthropic, model, "max", true).is_err());
        let req = build_request(
            Provider::Anthropic,
            model,
            "q",
            "medium",
            "sys",
            &json!([]),
            false,
        );
        assert!(req.get("output_config").is_none());
    }
}

#[test]
fn near_duplicate_hydration_keeps_headings_metadata_and_short_edits() {
    let old_body = "Service aurora gateway cluster east canary rollback policy:\nRetention window: 30 days\nProtocol version: v1\nFailover enabled: yes";
    let new_body = "Service aurora gateway cluster east canary rollback policy:\nRetention window: 90 days\nProtocol version: v2\nFailover enabled: no";
    let (out, _) = hydrate_and_collapse_docs(
        &[
            (
                "doc_1",
                "doc_1  2025-01-10  ops  | Policy".to_string(),
                "status: active",
                Some(old_body),
                0,
            ),
            (
                "doc_2",
                "doc_2  2025-04-01  ops  | Policy".to_string(),
                "status: superseded",
                Some(new_body),
                1,
            ),
        ],
        (&[], &[]),
        40_000,
        12_000,
        None,
    );
    assert!(
        out.contains("## doc_2  2025-04-01"),
        "missing heading: {out}"
    );
    assert!(out.contains("status: superseded"), "missing meta: {out}");
    assert!(out.contains("90 days"), "missing short edit 90: {out}");
    assert!(out.contains("v2"), "missing short edit v2: {out}");
    assert!(out.contains("Failover enabled: no"), "missing no: {out}");
}

#[test]
fn candidate_answer_terms_filters_corpus_stopwords_and_includes_pass2_terms() {
    let dir = std::env::temp_dir().join(format!("finch_cli_cand_stop_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut builder = finch_memory::SourceLexicalIndexBuilder::new();
    for i in 0..4 {
        builder
            .add_source(finch_memory::IndexedSource {
                source_id: &format!("d{i}"),
                title: "t",
                metadata: "",
                directory: "docs",
                body: "the and para con",
                date_ms: None,
                summary: "",
                span_ids: vec![format!("s{i}")],
            })
            .unwrap();
    }
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();
    let mut long_a = String::from("the and para con ");
    for idx in 0..70 {
        long_a.push_str(&format!("alpha{idx:02} "));
    }
    let cand_a = json!({"answer": long_a});
    let cand_b = json!({"answer": "Verified sentinelquorum failoverepoch protocol."});
    let terms = candidate_answer_terms(&cand_a, Some(&cand_b), Some(&index));
    assert!(terms.contains(&"sentinelquorum".to_string()), "{terms:?}");
    assert!(terms.contains(&"failoverepoch".to_string()), "{terms:?}");
    assert!(!terms.contains(&"the".to_string()), "{terms:?}");
    assert!(!terms.contains(&"para".to_string()), "{terms:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn split_excerpt_chunks_splits_labeled_turns_in_any_language() {
    let en = split_excerpt_chunks(
        "USER: open\n\nUSER: hi\nASSISTANT: reply\n\nASSISTANT: end",
        12_000,
    );
    assert!(en.contains(&"ASSISTANT: reply"), "en={en:?}");
    let es = split_excerpt_chunks(
        "Usuario: inicio\n\nUsuario: hola\nAsistente: respuesta\n\nAsistente: fin",
        12_000,
    );
    assert!(es.contains(&"Asistente: respuesta"), "es={es:?}");
    let ko = split_excerpt_chunks(
        "사용자: 시작\n\n사용자: 질문\n어시스턴트: 답변\n\n어시스턴트: 끝",
        12_000,
    );
    assert!(ko.contains(&"어시스턴트: 답변"), "ko={ko:?}");
}

#[test]
fn priority_orders_cited_docs_above_uncited_auto_linked_backlinks() {
    let dir = std::env::temp_dir().join(format!(
        "finch_cli_priority_tier_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mut builder = finch_memory::SourceLexicalIndexBuilder::new();
    for (id, date_ms) in [("doc_cited", 1_000), ("doc_backlink", 5_000)] {
        builder
            .add_source(finch_memory::IndexedSource {
                source_id: id,
                title: id,
                metadata: "",
                directory: "docs",
                body: "body",
                date_ms: Some(date_ms),
                summary: "",
                span_ids: vec![format!("s_{id}")],
            })
            .unwrap();
    }
    builder.write(&dir).unwrap();
    let index = SourceLexicalIndex::open(&dir).unwrap();
    let all_cited = BTreeSet::from(["doc_cited".to_string()]);
    let id_list = vec!["doc_backlink".to_string(), "doc_cited".to_string()];
    let auto_linked = BTreeMap::from([("doc_backlink".to_string(), "ENG-1".to_string())]);
    let ctx = SynthesisContext {
        all_cited_ids: &all_cited,
        id_list: &id_list,
        texts: &BTreeMap::new(),
        inspected_ids: &BTreeSet::new(),
        shared_ids: &BTreeSet::new(),
        auto_linked: &auto_linked,
        incomplete_sources: 0,
    };
    let order = priority_ordered_doc_indices(&index, &ctx);
    assert_eq!(order, vec![1, 0]);
    let texts = BTreeMap::from([("doc_cited".to_string(), "Primary body.".to_string())]);
    let all_cited_with_pruned = BTreeSet::from(["doc_cited".to_string(), "doc_pruned".to_string()]);
    let prompt_ctx = SynthesisContext {
        all_cited_ids: &all_cited_with_pruned,
        id_list: &["doc_cited".to_string()],
        texts: &texts,
        inspected_ids: &BTreeSet::new(),
        shared_ids: &BTreeSet::new(),
        auto_linked: &BTreeMap::new(),
        incomplete_sources: 0,
    };
    let cand_a = json!({"answer": "Answer", "document_ids": ["doc_cited", "doc_pruned"]});
    let (prompt, hydrated) =
        format_synthesis_prompt(&index, "question", &cand_a, None, &prompt_ctx);
    assert_eq!(hydrated, BTreeSet::from(["doc_cited".to_string()]));
    assert!(prompt.contains("Omitted (not hydrated"), "{prompt}");
    assert!(prompt.contains("doc_pruned"), "{prompt}");
    assert!(prompt.contains("(1 of 2 cited, chronological)"), "{prompt}");
    assert!(!prompt.contains("[Cited by both passes]"), "{prompt}");

    let shared_ctx = SynthesisContext {
        shared_ids: &BTreeSet::from(["doc_cited".to_string()]),
        ..prompt_ctx
    };
    let cand_b = json!({"answer": "Answer B", "document_ids": ["doc_cited"]});
    let (two_pass_prompt, _) =
        format_synthesis_prompt(&index, "question", &cand_a, Some(&cand_b), &shared_ctx);
    assert!(
        two_pass_prompt.contains("[Cited by both passes]"),
        "{two_pass_prompt}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn openai_compat_provider_builds_requests_parses_tools_and_preserves_reasoning() {
    assert_eq!(
        provider_for("accounts/fireworks/models/deepseek-v4p1-flash-1214"),
        Provider::OpenAiCompat
    );
    assert_eq!(provider_for("gpt-4.1-mini"), Provider::OpenAiCompat);
    assert_eq!(provider_for("claude-opus-5-5"), Provider::Anthropic);
    assert_eq!(provider_for("gemini-4-hydrogen"), Provider::Gemini);

    let mut req = build_request(
        Provider::OpenAiCompat,
        "accounts/fireworks/models/deepseek-v4p1-flash-1214",
        "what is the limit?",
        "high",
        "sys prompt",
        &tools(),
        true,
    );
    assert_eq!(
        req["model"],
        "accounts/fireworks/models/deepseek-v4p1-flash-1214"
    );
    assert_eq!(req["messages"][0]["role"], "system");
    assert_eq!(req["messages"][1]["role"], "user");
    assert_eq!(req["tools"][0]["type"], "function");
    assert_eq!(req["tools"][0]["function"]["name"], "context");

    let turn = parse_openai_turn(&json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "reasoning_content": "Need to search context first.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "context",
                        "arguments": "{\"question\":\"upload limit\"}"
                    }
                }]
            }
        }],
        "usage": {
            "prompt_tokens": 300,
            "completion_tokens": 55,
            "prompt_tokens_details": {"cached_tokens": 100}
        }
    }))
    .unwrap();
    assert!(!turn.refusal);
    assert_eq!(turn.uses.len(), 1);
    assert_eq!(turn.uses[0]["id"], "call_1");
    assert_eq!(turn.uses[0]["name"], "context");
    assert_eq!(turn.uses[0]["input"]["question"], "upload limit");
    assert_eq!(turn.usage["input_tokens"], 200);
    assert_eq!(turn.usage["cache_read_input_tokens"], 100);
    assert_eq!(turn.usage["output_tokens"], 55);

    push_assistant_turn(Provider::OpenAiCompat, &mut req, turn.assistant_payload).unwrap();
    assert_eq!(
        req["messages"][2]["reasoning_content"],
        "Need to search context first."
    );
    let items = vec![ToolResultItem {
        id: json!("call_1"),
        name: "context".to_string(),
        content: "10 MiB limit".to_string(),
        is_error: false,
    }];
    push_tool_turn(
        Provider::OpenAiCompat,
        &mut req,
        &items,
        Some("call answer now"),
    )
    .unwrap();
    assert_eq!(req["messages"][3]["role"], "tool");
    assert_eq!(req["messages"][3]["tool_call_id"], "call_1");
    assert_eq!(req["messages"][4]["role"], "user");
    assert_eq!(req["messages"][4]["content"], "call answer now");
}

#[test]
fn ask_model_ignores_empty_flag_and_falls_back() {
    let args = vec!["--model".to_string(), String::new(), "question".to_string()];
    let opts = crate::Options::parse(&args).unwrap();
    let model = providers::ask_model(&opts);
    assert!(!model.is_empty());
}

#[test]
fn tool_args_and_nudge_support_context_alt_and_batched_show_ids() {
    let ctx_args = tool_args(
        "context",
        &json!({
            "question": "canary halt",
            "alt": ["rollout abort threshold", "deploy freeze"],
            "exclude": ["decoy_1", "decoy_2"],
            "sources": 10
        }),
    )
    .unwrap();
    let ctx_opts = crate::Options::parse(&ctx_args).unwrap();
    assert_eq!(ctx_opts.text(), "canary halt");
    assert_eq!(
        ctx_opts.flag_values("alt"),
        &[
            "rollout abort threshold".to_string(),
            "deploy freeze".to_string()
        ]
    );
    assert_eq!(
        ctx_opts.excluded_ids(),
        BTreeSet::from(["decoy_1".to_string(), "decoy_2".to_string()])
    );
    assert_eq!(ctx_opts.flag("sources"), Some("10"));

    let find_args = tool_args(
        "find",
        &json!({"query": "canary halt", "exclude": ["decoy_1"]}),
    )
    .unwrap();
    let find_opts = crate::Options::parse(&find_args).unwrap();
    assert_eq!(
        find_opts.excluded_ids(),
        BTreeSet::from(["decoy_1".to_string()])
    );

    let show_input = json!({"ids": ["d1", "d2"], "grep": "threshold"});
    let show_args = tool_args("show", &show_input).unwrap();
    let show_opts = crate::Options::parse(&show_args).unwrap();
    assert_eq!(show_opts.words, vec!["d1", "d2"]);
    assert_eq!(show_opts.flag("grep"), Some("threshold"));
    assert_eq!(
        extract_inspected_ids("show", &show_input, false),
        vec!["d1".to_string(), "d2".to_string()]
    );

    let trace = vec![json!({
        "tool": "show",
        "input": show_input,
        "is_error": false
    })];
    let answer = json!({"answer": "ok", "document_ids": ["d1", "d2"]});
    assert!(answer_followup_nudge(&answer, &trace).is_none());
}
