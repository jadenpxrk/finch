use super::providers::{
    build_request, call_turn, provider_for, push_assistant_turn, push_tool_turn, ApiTarget,
    Provider,
};
use super::{
    add_usage, invalid_answer_ids, PassResult, ToolResultItem, SYNTH_DOC_CHARS,
    SYNTH_MAX_TOTAL_CHARS, SYNTH_SYSTEM, VERIFY_MIN_TOOLS,
};
use crate::links::resolve_references;
use crate::{
    clip, excerpt_query_terms, resolve_backlinks_and_shared, sort_by_date, source_heading,
    window_around_match, Memory,
};
use finch_memory::{lexical_terms, SourceLexicalIndex, SourceTexts};
use finch_types::{Status, ZResult};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Default)]
pub(super) struct SynthMeta {
    pub(super) cited_docs: usize,
    pub(super) hydrated_docs: usize,
    pub(super) omitted_docs: usize,
    pub(super) incomplete_docs: usize,
}

pub(super) fn verification_handoff_prompt(
    memory: &Memory,
    question: &str,
    pass1: &PassResult,
) -> Option<String> {
    let cited_set = cited_id_set(&pass1.answer);
    let cited = cited_set.iter().cloned().collect::<Vec<_>>();
    let source_count = memory.index.source_count().max(1);
    let q_terms = lexical_terms(question);
    let rare_terms = excerpt_query_terms(&q_terms, Some(&memory.index))
        .into_iter()
        .filter(|term| {
            let df = memory.index.document_frequency(term);
            term.chars().count() >= 3 && df > 0 && df.saturating_mul(4) <= source_count
        })
        .collect::<Vec<_>>();
    let critical_terms = rare_terms
        .iter()
        .copied()
        .filter(|term| memory.index.document_frequency(term).saturating_mul(20) <= source_count)
        .collect::<Vec<_>>();
    let force_pass2 = pass1.tool_calls >= VERIFY_MIN_TOOLS || cited.is_empty();
    let (needs_pass2, missing_terms) = if rare_terms.is_empty() || cited.is_empty() {
        (
            force_pass2,
            rare_terms.into_iter().map(str::to_string).collect(),
        )
    } else if let Ok(hydrated) = memory.source_texts(&cited) {
        let mut combined = String::new();
        for id in &cited {
            combined.push_str(&memory.heading(id));
            combined.push(' ');
            if let Some(info) = memory.index.source_info(id) {
                combined.push_str(info.metadata);
                combined.push(' ');
            }
            if let Some(text) = hydrated.texts.get(id) {
                combined.push_str(text);
                combined.push(' ');
            }
        }
        let present = lexical_terms(&combined)
            .into_iter()
            .collect::<BTreeSet<_>>();
        let undercovered = rare_terms_undercovered(&rare_terms, &critical_terms, &combined);
        let missing: Vec<String> = rare_terms
            .into_iter()
            .filter(|term| !present.contains(*term))
            .map(str::to_string)
            .collect();
        (force_pass2 || undercovered, missing)
    } else {
        (true, rare_terms.into_iter().map(str::to_string).collect())
    };
    if !needs_pass2 {
        return None;
    }
    let inspected = pass1
        .inspected_ids
        .union(&cited_set)
        .take(30)
        .cloned()
        .collect::<Vec<_>>();
    if inspected.is_empty() && missing_terms.is_empty() {
        return Some(question.to_string());
    }
    let mut prompt = format!(
        "{question}\n\nVerification search notes (explore unvisited sources and backlinks):"
    );
    if !inspected.is_empty() {
        prompt.push_str(&format!(
            "\n- Already inspected IDs: {}",
            inspected.join(", ")
        ));
    }
    if !missing_terms.is_empty() {
        prompt.push_str(&format!(
            "\n- Uncovered rare terms to investigate: {}",
            missing_terms.join(", ")
        ));
    }
    Some(prompt)
}

fn collect_auto_links(
    memory: &Memory,
    shared_ids: &BTreeSet<String>,
    id_list: &mut Vec<String>,
    hydrated: &mut SourceTexts,
) -> ZResult<BTreeMap<String, String>> {
    let mut auto_linked = BTreeMap::<String, String>::new();
    let initial_len = id_list.len();
    let mut exclude = id_list.iter().cloned().collect::<BTreeSet<_>>();
    let mut added = Vec::new();
    let seeds = id_list
        .iter()
        .filter(|id| shared_ids.contains(*id))
        .chain(id_list.iter().filter(|id| !shared_ids.contains(*id)))
        .take(6)
        .cloned()
        .collect::<Vec<_>>();
    for id in seeds {
        if added.len() >= 3 {
            break;
        }
        let Some(body) = hydrated.texts.get(&id) else {
            continue;
        };
        let meta = memory
            .index
            .source_info(&id)
            .map_or("", |info| info.metadata);
        if let Ok(refs) = resolve_references(&memory.index, &id, meta, body, 2, true) {
            for (linked_id, via) in refs {
                if added.len() >= 3 {
                    break;
                }
                if exclude.insert(linked_id.clone()) {
                    auto_linked.insert(linked_id.clone(), via);
                    added.push(linked_id);
                }
            }
        }
    }
    if initial_len <= 8 {
        let mut backlinks = 0usize;
        for id in id_list.clone() {
            if backlinks >= 2 {
                break;
            }
            if let Ok(extra) = resolve_backlinks_and_shared(&memory.index, &id, 2, &exclude, true) {
                for (linked_id, via) in extra {
                    if backlinks >= 2 {
                        break;
                    }
                    if exclude.insert(linked_id.clone()) {
                        auto_linked.insert(linked_id.clone(), via);
                        added.push(linked_id);
                        backlinks += 1;
                    }
                }
            }
        }
    }
    if !added.is_empty() {
        let linked_texts = memory.source_texts(&added)?;
        hydrated.texts.extend(linked_texts.texts);
        hydrated.incomplete_sources += linked_texts.incomplete_sources;
        id_list.extend(added);
    }
    Ok(auto_linked)
}

pub(super) struct SynthesisContext<'a> {
    pub(super) all_cited_ids: &'a BTreeSet<String>,
    pub(super) id_list: &'a [String],
    pub(super) texts: &'a BTreeMap<String, String>,
    pub(super) inspected_ids: &'a BTreeSet<String>,
    pub(super) shared_ids: &'a BTreeSet<String>,
    pub(super) auto_linked: &'a BTreeMap<String, String>,
    pub(super) incomplete_sources: usize,
}

pub(super) fn synthesize_answers(
    memory: &Memory,
    target: &ApiTarget<'_>,
    question: &str,
    candidates: (&Value, Option<&Value>),
    inspected_ids: &BTreeSet<String>,
    facts_notes: &[String],
    usage: &mut Value,
) -> ZResult<(Value, SynthMeta)> {
    let (cand_a, cand_b) = candidates;
    let ids_a = cited_id_set(cand_a);
    let ids_b = cand_b.map(cited_id_set).unwrap_or_default();
    let shared_ids = ids_a.intersection(&ids_b).cloned().collect::<BTreeSet<_>>();
    let all_cited_ids = ids_a.union(&ids_b).cloned().collect::<BTreeSet<_>>();
    let mut id_list = all_cited_ids.iter().cloned().collect::<Vec<_>>();
    let mut hydrated = if id_list.is_empty() {
        SourceTexts::default()
    } else {
        memory.source_texts(&id_list)?
    };
    let auto_linked = collect_auto_links(memory, &shared_ids, &mut id_list, &mut hydrated)?;
    let SourceTexts {
        texts,
        incomplete_sources,
    } = hydrated;
    let query_terms = lexical_terms(question);
    let answer_terms = candidate_answer_terms(cand_a, cand_b, Some(&memory.index));
    let mut ordered_ids = prune_cited_ids(
        &id_list,
        inspected_ids,
        &shared_ids,
        &texts,
        &query_terms,
        &answer_terms,
        Some(&memory.index),
    );
    sort_by_date(&mut ordered_ids, |id| memory.index.source_date_ms(id), true);
    let ctx = SynthesisContext {
        all_cited_ids: &all_cited_ids,
        id_list: &ordered_ids,
        texts: &texts,
        inspected_ids,
        shared_ids: &shared_ids,
        auto_linked: &auto_linked,
        incomplete_sources: incomplete_sources.min(ordered_ids.len()),
    };
    let (prompt, hydrated_ids) =
        format_synthesis_prompt(&memory.index, question, cand_a, cand_b, &ctx);
    let hydrated_cited = all_cited_ids
        .iter()
        .filter(|id| hydrated_ids.contains(id.as_str()))
        .count();
    let meta = SynthMeta {
        cited_docs: all_cited_ids.len(),
        hydrated_docs: hydrated_ids.len(),
        omitted_docs: all_cited_ids.len().saturating_sub(hydrated_cited),
        incomplete_docs: ctx.incomplete_sources,
    };
    let user_msg = format!(
        "{prompt}{}\n\nCall the answer tool now with your final verified answer and ONLY its supporting document IDs.",
        format_facts_section(facts_notes)
    );
    let answer_tool = synthesis_answer_tool();
    let provider = provider_for(target.model);
    let mut request = build_request(
        provider,
        target.model,
        &user_msg,
        target.effort,
        SYNTH_SYSTEM,
        &answer_tool,
        false,
    );
    let answer = run_synthesis_loop(provider, target, &mut request, &hydrated_ids, usage)?;
    Ok((answer, meta))
}

fn format_facts_section(facts_notes: &[String]) -> String {
    if facts_notes.is_empty() {
        return String::new();
    }
    format!(
        "\n\n## Structured facts (from finch-memory)\nUser-recorded facts and corrections below are valid evidence; do not invent document IDs for facts without a backing document.\n{}",
        clip(&facts_notes.join("\n"), 16_000)
    )
}

fn synthesis_answer_tool() -> Value {
    json!([{
        "name": "answer",
        "description": "Gives the final verified answer and ONLY its supporting document IDs.",
        "input_schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "description": "The complete verified answer."},
                "document_ids": {"type": "array", "items": {"type": "string"}, "description": "IDs of the supporting documents."}
            },
            "required": ["answer", "document_ids"],
            "additionalProperties": false
        }
    }])
}

pub(super) fn cited_id_set(cand: &Value) -> BTreeSet<String> {
    cand["document_ids"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

pub(super) fn prune_cited_ids(
    id_list: &[String],
    inspected_ids: &BTreeSet<String>,
    shared_ids: &BTreeSet<String>,
    texts: &BTreeMap<String, String>,
    query_terms: &[String],
    answer_terms: &[String],
    index: Option<&SourceLexicalIndex>,
) -> Vec<String> {
    if id_list.len() <= 20 {
        return id_list.to_vec();
    }
    let target_terms = excerpt_query_terms(query_terms, index)
        .into_iter()
        .chain(excerpt_query_terms(answer_terms, index))
        .collect::<BTreeSet<_>>();
    let mut kept = Vec::new();
    let mut covered = BTreeSet::<String>::new();
    let mut uninspected = Vec::new();
    for id in id_list {
        if inspected_ids.contains(id) || shared_ids.contains(id) {
            kept.push(id.clone());
            if let Some(body) = texts.get(id) {
                for tok in lexical_terms(body) {
                    if target_terms.contains(tok.as_str()) {
                        covered.insert(tok);
                    }
                }
            }
        } else {
            uninspected.push(id.clone());
        }
    }
    let mut scored = uninspected
        .into_iter()
        .map(|id| {
            let doc_terms = texts
                .get(&id)
                .map(|body| {
                    lexical_terms(body)
                        .into_iter()
                        .filter(|t| target_terms.contains(t.as_str()))
                        .collect::<BTreeSet<_>>()
                })
                .unwrap_or_default();
            let novel = doc_terms.iter().filter(|t| !covered.contains(*t)).count();
            (novel, doc_terms.len(), id, doc_terms)
        })
        .collect::<Vec<_>>();
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for (_, _, id, doc_terms) in scored {
        let novel_now = doc_terms.iter().filter(|t| !covered.contains(*t)).count();
        if kept.len() >= 20 && novel_now == 0 && (doc_terms.is_empty() || kept.len() >= 120) {
            continue;
        }
        covered.extend(doc_terms);
        kept.push(id);
    }
    kept
}

fn run_synthesis_loop(
    provider: Provider,
    target: &ApiTarget<'_>,
    request: &mut Value,
    hydrated_ids: &BTreeSet<String>,
    usage: &mut Value,
) -> ZResult<Value> {
    let mut last_reason = "synthesis returned no valid answer".to_string();
    for attempt in 0..2 {
        let turn = call_turn(provider, target.model, target.auth, request)?;
        add_usage(usage, &turn.usage);
        if turn.refusal {
            return Err(Status::internal("synthesis declined the question"));
        }
        if let Some(answer) = turn.uses.iter().find(|block| {
            block["name"] == "answer"
                && invalid_answer_ids(&block["input"], |id| hydrated_ids.contains(id)).is_none()
        }) {
            return Ok(answer["input"].clone());
        }
        let (items, trailing) = synthesis_retry_feedback(&turn.uses, hydrated_ids);
        last_reason = items
            .first()
            .map(|item| item.content.clone())
            .or_else(|| trailing.map(str::to_string))
            .unwrap_or(last_reason);
        if attempt == 1 {
            break;
        }
        push_assistant_turn(provider, request, turn.assistant_payload)?;
        push_tool_turn(provider, request, &items, trailing)?;
    }
    Err(Status::internal(last_reason))
}

pub(super) fn synthesis_retry_feedback(
    uses: &[Value],
    hydrated_ids: &BTreeSet<String>,
) -> (Vec<ToolResultItem>, Option<&'static str>) {
    if uses.is_empty() {
        return (
            Vec::new(),
            Some(
                "Call the answer tool now with your final verified answer and ONLY document_ids \
                 from the hydrated documents above.",
            ),
        );
    }
    let items = uses
        .iter()
        .map(|block| {
            let name = block["name"].as_str().unwrap_or("unknown");
            let content = if name == "answer" {
                invalid_answer_ids(&block["input"], |id| hydrated_ids.contains(id))
                    .unwrap_or_else(|| "error: call answer with valid hydrated document_ids".into())
            } else {
                format!("error: tool '{name}' is unavailable during synthesis; call answer now")
            };
            ToolResultItem {
                id: block["id"].clone(),
                name: name.to_string(),
                content,
                is_error: true,
            }
        })
        .collect();
    (items, None)
}

pub(super) fn priority_ordered_doc_indices(
    index: &SourceLexicalIndex,
    ctx: &SynthesisContext<'_>,
) -> Vec<usize> {
    let mut order = (0..ctx.id_list.len()).collect::<Vec<_>>();
    order.sort_by_key(|&idx| {
        let id = &ctx.id_list[idx];
        let tier = if ctx.shared_ids.contains(id) {
            0u8
        } else if ctx.inspected_ids.contains(id) {
            1u8
        } else if !ctx.auto_linked.contains_key(id) {
            2u8
        } else {
            3u8
        };
        let date_ms = index
            .source_info(id)
            .and_then(|i| i.date_ms)
            .unwrap_or(i64::MIN);
        (tier, std::cmp::Reverse(date_ms), idx)
    });
    order
}

fn format_candidates_section(cand_a: &Value, cand_b: Option<&Value>) -> String {
    let fmt_ids = |cand: &Value| {
        cand["document_ids"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default()
    };
    match cand_b {
        Some(cand_b) => format!(
            "Candidate A (cited: {}):\n{}\n\nCandidate B (cited: {}):\n{}",
            fmt_ids(cand_a),
            cand_a["answer"].as_str().unwrap_or(""),
            fmt_ids(cand_b),
            cand_b["answer"].as_str().unwrap_or(""),
        ),
        None => format!(
            "Candidate Answer (cited: {}):\n{}",
            fmt_ids(cand_a),
            cand_a["answer"].as_str().unwrap_or(""),
        ),
    }
}

pub(super) fn format_synthesis_prompt(
    index: &SourceLexicalIndex,
    question: &str,
    cand_a: &Value,
    cand_b: Option<&Value>,
    ctx: &SynthesisContext<'_>,
) -> (String, BTreeSet<String>) {
    let prioritized_docs = priority_ordered_doc_indices(index, ctx)
        .into_iter()
        .map(|idx| {
            let id = &ctx.id_list[idx];
            let mut heading = source_heading(index, id);
            if cand_b.is_some() && ctx.shared_ids.contains(id) {
                heading.push_str("  [Cited by both passes]");
            }
            if let Some(via) = ctx.auto_linked.get(id) {
                heading.push_str(&format!("  [Linked reference via {via}]"));
            }
            let meta = index
                .source_info(id)
                .map(|info| info.metadata)
                .unwrap_or("");
            let body = ctx.texts.get(id).map(String::as_str);
            (id.as_str(), heading, meta, body, idx)
        })
        .collect::<Vec<_>>();
    let query_terms = lexical_terms(question);
    let answer_terms = candidate_answer_terms(cand_a, cand_b, Some(index));
    let (hydrated_body, hydrated_ids) = hydrate_and_collapse_docs(
        &prioritized_docs,
        (&query_terms, &answer_terms),
        SYNTH_MAX_TOTAL_CHARS,
        SYNTH_DOC_CHARS,
        Some(index),
    );
    let omitted = ctx
        .all_cited_ids
        .iter()
        .filter(|id| !hydrated_ids.contains(id.as_str()))
        .map(String::as_str)
        .collect::<Vec<_>>();
    let mut notes = String::new();
    if !omitted.is_empty() {
        notes.push_str(&format!(
            "Omitted (not hydrated; do NOT cite or rely on facts solely from these): {}\n",
            omitted.join(", ")
        ));
    }
    if ctx.incomplete_sources > 0 {
        notes.push_str(&format!(
            "Note: {} cited document(s) had incomplete span coverage in the store.\n",
            ctx.incomplete_sources
        ));
    }
    let hydrated_cited = ctx
        .all_cited_ids
        .iter()
        .filter(|id| hydrated_ids.contains(id.as_str()))
        .count();
    let candidates_section = format_candidates_section(cand_a, cand_b);
    let out = format!(
        "Question:\n{question}\n\n{candidates_section}\n\nHydrated cited documents ({hydrated_cited} of {} cited, chronological):\n{notes}{hydrated_body}",
        ctx.all_cited_ids.len()
    );
    (out, hydrated_ids)
}

pub(super) fn hydrate_and_collapse_docs(
    prioritized_docs: &[(&str, String, &str, Option<&str>, usize)],
    terms: (&[String], &[String]),
    max_total_chars: usize,
    max_doc_chars: usize,
    index: Option<&SourceLexicalIndex>,
) -> (String, BTreeSet<String>) {
    let mut hydrated = BTreeSet::new();
    let mut remaining_available = prioritized_docs
        .iter()
        .filter(|(_, _, _, body, _)| body.is_some())
        .count();
    if remaining_available == 0 {
        return (String::new(), hydrated);
    }
    let mut used_chars = 0usize;
    let trunc_tag = "\n[truncated]";
    let trunc_chars = trunc_tag.chars().count();
    let mut rendered = Vec::<(usize, String)>::new();
    let mut kept_lines = Vec::<(String, BTreeSet<String>)>::new();
    for (id, heading, meta, body, chrono_idx) in prioritized_docs {
        let Some(body) = body else {
            continue;
        };
        let remaining = max_total_chars.saturating_sub(used_chars);
        let per_doc =
            (remaining / remaining_available).clamp(600.min(max_doc_chars), max_doc_chars);
        remaining_available -= 1;
        let prefix = if meta.is_empty() {
            format!("\n## {heading}\n")
        } else {
            format!("\n## {heading}\n{meta}\n\n")
        };
        let prefix_chars = prefix.chars().count();
        if prefix_chars + 1 >= remaining {
            break;
        }
        let max_body_fit = remaining - prefix_chars - 1;
        let body_chars = body.chars().count();
        let (excerpt, truncated) = if body_chars <= per_doc && body_chars <= max_body_fit {
            ((*body).to_string(), false)
        } else {
            if max_body_fit <= trunc_chars {
                break;
            }
            let take_chars = per_doc.min(max_body_fit - trunc_chars);
            (
                select_relevant_excerpts(body, terms.0, terms.1, take_chars, index),
                true,
            )
        };
        let section = deduplicated_doc_section(id, &prefix, &excerpt, truncated, &mut kept_lines);
        if section.chars().count() > remaining {
            break;
        }
        used_chars += section.chars().count();
        rendered.push((*chrono_idx, section));
        hydrated.insert((*id).to_string());
    }
    rendered.sort_by_key(|(chrono_idx, _)| *chrono_idx);
    let body = rendered.into_iter().map(|(_, s)| s).collect::<String>();
    (body, hydrated)
}

fn normalized_doc_lines(text: &str) -> Vec<&str> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && *line != "[...]" && *line != "[truncated]")
        .collect()
}

fn deduplicated_doc_section(
    id: &str,
    prefix: &str,
    excerpt: &str,
    truncated: bool,
    kept_lines: &mut Vec<(String, BTreeSet<String>)>,
) -> String {
    let lines = normalized_doc_lines(excerpt);
    let dup = (lines.len() >= 4)
        .then(|| {
            kept_lines
                .iter()
                .find(|(_, canon)| {
                    let matched = lines.iter().filter(|l| canon.contains(**l)).count();
                    matched.saturating_mul(5) >= lines.len().saturating_mul(4)
                })
                .map(|(cid, canon)| (cid.as_str(), canon))
        })
        .flatten();
    if let Some((canon_id, canon_lines)) = dup {
        let diff = lines
            .iter()
            .copied()
            .filter(|line| !canon_lines.contains(*line))
            .collect::<Vec<_>>()
            .join("\n");
        let suffix = if truncated { "\n[truncated]" } else { "" };
        if diff.is_empty() {
            format!("{prefix}[Identical body to {canon_id}]{suffix}\n")
        } else {
            format!(
                "{prefix}[Repeated lines from {canon_id} omitted; differing lines below]\n{diff}{suffix}\n"
            )
        }
    } else {
        let line_set = lines.into_iter().map(str::to_string).collect();
        kept_lines.push((id.to_string(), line_set));
        if truncated {
            format!("{prefix}{excerpt}\n[truncated]\n")
        } else {
            format!("{prefix}{excerpt}\n")
        }
    }
}

pub(super) fn candidate_answer_terms(
    cand_a: &Value,
    cand_b: Option<&Value>,
    index: Option<&SourceLexicalIndex>,
) -> Vec<String> {
    let filtered = |cand: &Value| {
        let raw = lexical_terms(cand["answer"].as_str().unwrap_or(""));
        let keep = excerpt_query_terms(&raw, index);
        let mut seen = BTreeSet::new();
        let mut ordered = Vec::new();
        for term in &raw {
            if keep.contains(term.as_str()) && seen.insert(term.clone()) {
                ordered.push(term.clone());
            }
        }
        ordered
    };
    let terms_a = filtered(cand_a);
    let terms_b = cand_b.map(filtered).unwrap_or_default();
    crate::links::interleave_unique_many(&[&terms_a, &terms_b], 64)
}

pub(super) fn rare_terms_undercovered(
    rare_terms: &[&str],
    critical_terms: &[&str],
    cited_corpus: &str,
) -> bool {
    if rare_terms.is_empty() && critical_terms.is_empty() {
        return false;
    }
    let present = lexical_terms(cited_corpus)
        .into_iter()
        .collect::<BTreeSet<_>>();
    if critical_terms.iter().any(|term| !present.contains(*term)) {
        return true;
    }
    let covered = rare_terms
        .iter()
        .filter(|term| present.contains(**term))
        .count();
    covered.saturating_mul(2) < rare_terms.len()
}

fn has_turn_label(line: &str) -> bool {
    let Some((label, rest)) = line.trim_start().split_once(':') else {
        return false;
    };
    let label = label.trim();
    let mut chars = label.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    !rest.trim().is_empty()
        && first.is_alphabetic()
        && label.chars().count() <= 24
        && chars.all(|c| c.is_alphanumeric() || matches!(c, '_' | '-'))
}

pub(super) fn split_excerpt_chunks(body: &str, max_chunk: usize) -> Vec<&str> {
    let mut chunks = Vec::new();
    for para in body.split("\n\n").map(str::trim).filter(|c| !c.is_empty()) {
        let has_inner_turn = para.lines().next().is_some_and(has_turn_label)
            && para.lines().skip(1).any(has_turn_label);
        if (para.chars().count() > max_chunk && para.contains('\n')) || has_inner_turn {
            chunks.extend(para.lines().map(str::trim).filter(|l| !l.is_empty()));
        } else {
            chunks.push(para);
        }
    }
    if chunks.len() < 3 {
        return body
            .lines()
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .collect();
    }
    chunks
}

fn score_excerpt_chunk(chunk: &str, q_set: &BTreeSet<&str>, a_set: &BTreeSet<&str>) -> usize {
    let mut q_counts = BTreeMap::<String, usize>::new();
    let mut a_counts = BTreeMap::<String, usize>::new();
    for token in lexical_terms(chunk) {
        if q_set.contains(token.as_str()) {
            *q_counts.entry(token).or_insert(0) += 1;
        } else if a_set.contains(token.as_str()) {
            *a_counts.entry(token).or_insert(0) += 1;
        }
    }
    let base = q_counts.len() * 6
        + q_counts.values().map(|&n| n.min(3)).sum::<usize>()
        + a_counts.len() * 3
        + a_counts.values().map(|&n| n.min(2)).sum::<usize>();
    if base == 0 {
        return 0;
    }
    let density = (base * 200) / chunk.chars().count().max(200);
    base + density
}

pub(super) fn select_relevant_excerpts(
    body: &str,
    query_terms: &[String],
    answer_terms: &[String],
    take_chars: usize,
    index: Option<&SourceLexicalIndex>,
) -> String {
    if (query_terms.is_empty() && answer_terms.is_empty()) || take_chars < 64 {
        return clip(body, take_chars).to_string();
    }
    let q_set = excerpt_query_terms(query_terms, index);
    let a_set = excerpt_query_terms(answer_terms, index);
    let all_terms = q_set.union(&a_set).copied().collect::<BTreeSet<_>>();
    let chunks = split_excerpt_chunks(body, (take_chars / 2).max(200));
    if chunks.len() <= 1 {
        return window_around_match(body, &all_terms, None, take_chars).to_string();
    }
    let mut scored = chunks
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(idx, chunk)| {
            let score = score_excerpt_chunk(chunk, &q_set, &a_set);
            (score > 0).then_some((score, idx))
        })
        .collect::<Vec<_>>();
    if scored.is_empty() {
        return clip(body, take_chars).to_string();
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let head_matches = score_excerpt_chunk(chunks[0], &q_set, &a_set) > 0;
    let head_budget = if head_matches {
        (take_chars / 2).max(40)
    } else {
        (take_chars / 5).clamp(40, 450)
    };
    let head = if head_matches && chunks[0].chars().count() > head_budget {
        window_around_match(chunks[0], &all_terms, None, head_budget)
    } else {
        clip(chunks[0], head_budget)
    };
    let mut chosen = BTreeMap::from([(0usize, head)]);
    let mut used = head.chars().count();
    let gap_cost = "\n[...]\n".chars().count();
    for (_, idx) in scored {
        if chosen.contains_key(&idx) {
            continue;
        }
        let avail = take_chars.saturating_sub(used + gap_cost);
        if avail < 64 {
            break;
        }
        let len = chunks[idx].chars().count();
        let piece = if len <= avail {
            chunks[idx]
        } else {
            window_around_match(chunks[idx], &all_terms, None, avail)
        };
        if piece.is_empty() {
            continue;
        }
        used += gap_cost + piece.chars().count();
        chosen.insert(idx, piece);
    }
    let mut out = String::new();
    let mut prev: Option<usize> = None;
    for (idx, piece) in chosen {
        if let Some(p) = prev {
            out.push_str(if idx == p + 1 { "\n\n" } else { "\n[...]\n" });
        }
        out.push_str(piece);
        prev = Some(idx);
    }
    clip(&out, take_chars).to_string()
}
