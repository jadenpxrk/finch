mod diversity;
mod rerank;

use crate::commands::{apply_sort_flag, clip, unique_source_ids};
use crate::dates::{first_date, format_date, parse_date_parts, DATE, DATE_FIELDS};
use crate::links::interleave_unique_many;
use crate::{
    EmbedKind, Memory, Options, CONTEXT_CHARS, CONTEXT_POOL, CONTEXT_SOURCES,
    CONTEXT_SPANS_PER_SOURCE, RERANK_BATCH_SIZE, RERANK_DOC_CHARS,
};
use finch_memory::{
    date_day_words_in_text, lexical_terms, SourceFilter, SourceLexicalIndex, SourceSpanSelection,
    SpanSearchHit,
};
use finch_types::{Status, ZResult};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
pub(crate) use diversity::jaccard_similarity;
pub(crate) use diversity::{diversify_candidate_pool, evidence_fingerprint, mmr_select_indices};
pub(crate) use rerank::{
    aggregate_max_doc_scores, build_rerank_views, excerpt_query_terms, fuse_rerank_order,
    rerank_strided_batches, window_around_match,
};
#[cfg(test)]
pub(crate) use rerank::{best_first, format_rerank_body};
use rerank::{rarest_query_terms, MAX_RERANK_TOTAL_VIEWS};

pub(crate) fn context(memory: &Memory, options: &Options) -> ZResult<String> {
    let question = options.text();
    if question.trim().is_empty() {
        return Err(Status::invalid_argument("finch context needs a question"));
    }
    let sources = options.number("sources", CONTEXT_SOURCES)?;
    let rerank = memory.settings.rerank_command.as_deref();
    let pool = match rerank {
        Some(_) => options.number("pool", CONTEXT_POOL)?.max(sources),
        None => sources.saturating_mul(2).min(CONTEXT_POOL).max(sources),
    };
    let exact = options.flag("exact").is_some();
    let filter = memory.filter_from(options)?;
    let (candidate_ids, dense_hits, passage_query) =
        context_candidates(memory, &question, pool, exact, rerank.is_some(), filter)?;
    let selections = candidate_ids
        .into_iter()
        .map(|source_id| SourceSpanSelection {
            source_id,
            max_spans: CONTEXT_SPANS_PER_SOURCE,
        })
        .collect::<Vec<_>>();
    let passages = memory.store()?.search_selected_sources(
        &memory.settings.scope,
        &passage_query,
        &selections,
        &dense_hits,
        &memory.index,
        None,
    )?;
    let passages_of = dated_passages_by_source(memory, &passages);
    let mut selected_ids = rank_and_diversify_context(
        memory,
        &question,
        &passage_query,
        &selections,
        &passages_of,
        rerank,
        sources,
    )?;
    if let Some(sort) = options.flag("sort") {
        apply_sort_flag(&mut selected_ids, Some(sort), |id| {
            memory.index.source_date_ms(id)
        })?;
    }
    let sections = selected_ids
        .iter()
        .map(|source_id| {
            let list = passages_of
                .get(source_id)
                .map(|p| p.iter().map(String::as_str).collect())
                .unwrap_or_default();
            let heading = memory.heading(source_id);
            let meta = compact_metadata(memory, source_id, 180);
            let header = if meta.is_empty() {
                heading
            } else {
                format!("{heading}\n{meta}")
            };
            (header, list)
        })
        .collect::<Vec<_>>();
    let max_chars = options.number("chars", CONTEXT_CHARS)?;
    Ok(format_context_sections(&sections, max_chars))
}

pub(crate) fn source_heading(index: &SourceLexicalIndex, id: &str) -> String {
    let info = index.source_info(id);
    format!(
        "{id}  {}  {}  | {}",
        info.and_then(|info| info.date_ms)
            .map_or_else(|| "----------".to_string(), format_date),
        info.map_or("", |info| info.directory),
        info.map_or("", |info| info.title)
    )
}

fn dated_passages_by_source(
    memory: &Memory,
    passages: &[SpanSearchHit],
) -> BTreeMap<String, Vec<String>> {
    let mut passages_of = BTreeMap::<String, Vec<String>>::new();
    for hit in passages {
        let raw = hit.span.text.trim();
        let dated = match day_word_anchor_for_source(
            &memory.index,
            &hit.span.source_id,
            hit.span.valid_from_ms,
        ) {
            Some((ms, offset_min)) => date_day_words_in_text(raw, ms, offset_min),
            None => raw.to_string(),
        };
        passages_of
            .entry(hit.span.source_id.clone())
            .or_default()
            .push(dated);
    }
    passages_of
}

pub(crate) fn day_word_anchor_for_source(
    index: &SourceLexicalIndex,
    source_id: &str,
    fallback_ms: Option<i64>,
) -> Option<(i64, i32)> {
    let info = index.source_info(source_id);
    let meta = info.as_ref().map_or("", |info| info.metadata);
    let mut created_ms = None;
    let mut updated_ms = None;
    let mut first_offset = None;
    for line in meta.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();
        if matches!(key.as_str(), "created" | "created_at") && created_ms.is_none() {
            created_ms = first_date(value);
        } else if matches!(
            key.as_str(),
            "updated" | "updated_at" | "last_updated" | "last_modified"
        ) && updated_ms.is_none()
        {
            updated_ms = first_date(value);
        }
        if first_offset.is_none() && DATE_FIELDS.contains(&key.as_str()) {
            first_offset = DATE
                .captures(value)
                .and_then(|c| c.get(1))
                .and_then(|m| parse_date_parts(m.as_str())?.1);
        }
    }
    if let (Some(created), Some(updated)) = (created_ms, updated_ms) {
        if created != updated {
            return None;
        }
    }
    let anchor_ms = fallback_ms.or_else(|| info.and_then(|info| info.date_ms))?;
    Some((anchor_ms, first_offset.unwrap_or(0)))
}

fn rank_and_diversify_context(
    memory: &Memory,
    question: &str,
    passage_query: &str,
    selections: &[SourceSpanSelection],
    passages_of: &BTreeMap<String, Vec<String>>,
    rerank: Option<&str>,
    sources: usize,
) -> ZResult<Vec<String>> {
    let passages_for = |source_id: &str| -> Vec<&str> {
        passages_of
            .get(source_id)
            .map(|list| list.iter().map(String::as_str).collect())
            .unwrap_or_default()
    };
    let fps = selections
        .iter()
        .map(|sel| evidence_fingerprint(&passages_for(&sel.source_id).join("\n\n")))
        .collect::<Vec<_>>();
    let order = if let Some(command) = rerank {
        let query_terms = lexical_terms(passage_query);
        let rare_terms = rarest_query_terms(&memory.index, &query_terms);
        let mut extra_budget = MAX_RERANK_TOTAL_VIEWS.saturating_sub(selections.len());
        let mut documents = Vec::new();
        let mut view_doc_indices = Vec::new();
        for (doc_idx, selection) in selections.iter().enumerate() {
            let heading = memory.heading(&selection.source_id);
            let meta = compact_metadata(memory, &selection.source_id, 180);
            let mut views = build_rerank_views(
                &heading,
                &meta,
                &passages_for(&selection.source_id),
                &query_terms,
                Some(&rare_terms),
                RERANK_DOC_CHARS,
            );
            let extras = views.len().saturating_sub(1);
            if extras > extra_budget {
                views.truncate(1 + extra_budget);
                extra_budget = 0;
            } else {
                extra_budget -= extras;
            }
            for view in views {
                documents.push(view);
                view_doc_indices.push(doc_idx);
            }
        }
        let calibrated = rerank_strided_batches(
            &documents,
            Some(&view_doc_indices),
            RERANK_BATCH_SIZE,
            |batch| memory.settings.rerank(command, question, batch),
        )?;
        let scores = aggregate_max_doc_scores(
            &calibrated.scores,
            &calibrated.is_fallback,
            &view_doc_indices,
            selections.len(),
        );
        fuse_rerank_order(&scores, selections.len())
    } else {
        (0..selections.len()).collect()
    };
    Ok(mmr_select_indices(&order, &fps, sources)
        .into_iter()
        .map(|index| selections[index].source_id.clone())
        .collect())
}

pub(crate) fn format_context_sections(
    sections: &[(String, Vec<&str>)],
    max_chars: usize,
) -> String {
    let mut full = String::new();
    for (heading, passages) in sections {
        full.push_str(&format!("## {heading}\n"));
        for passage in passages {
            full.push_str(passage);
            full.push_str("\n...\n");
        }
        full.push('\n');
    }
    if full.chars().count() <= max_chars || sections.is_empty() {
        return full;
    }
    let mut out = String::new();
    let mut used = 0usize;
    let total = sections.len();
    for (idx, (heading, passages)) in sections.iter().enumerate() {
        let remaining_total = max_chars.saturating_sub(used);
        let remaining_docs = total - idx;
        let share = (remaining_total / remaining_docs).max(1);
        let prefix = format!("## {heading}\n");
        let prefix_chars = prefix.chars().count();
        if prefix_chars + 2 >= remaining_total {
            break;
        }
        let body_budget = share.min(remaining_total).saturating_sub(prefix_chars + 1);
        let mut body = String::new();
        for passage in passages {
            let entry = format!("{passage}\n...\n");
            if body.chars().count() + entry.chars().count() <= body_budget {
                body.push_str(&entry);
            } else {
                if body.is_empty() {
                    let take = body_budget.saturating_sub("\n...\n".chars().count());
                    body.push_str(clip(passage, take));
                    body.push_str("\n...\n");
                }
                break;
            }
        }
        let section = format!("{prefix}{body}\n");
        used += section.chars().count();
        out.push_str(&section);
    }
    out
}

fn compact_metadata(memory: &Memory, id: &str, max_chars: usize) -> String {
    let raw = memory
        .index
        .source_info(id)
        .map(|info| info.metadata)
        .unwrap_or("");
    if raw.is_empty() {
        return String::new();
    }
    let joined = raw.lines().collect::<Vec<_>>().join(" | ");
    clip(&joined, max_chars).to_string()
}

fn context_candidates(
    memory: &Memory,
    question: &str,
    pool: usize,
    exact: bool,
    use_rerank: bool,
    filter: SourceFilter<'_>,
) -> ZResult<(Vec<String>, Vec<SpanSearchHit>, String)> {
    let scan_limit = pool.max(1_000);
    let primary_lex = memory
        .index
        .search(question, scan_limit, 1.0, filter)?
        .into_iter()
        .map(|hit| hit.source_id)
        .collect::<Vec<_>>();
    let expansions = match memory.settings.expand_command.as_deref() {
        Some(cmd) if !exact => memory.settings.expand(cmd, question)?,
        _ => Vec::new(),
    };
    let mut queries = Vec::with_capacity(1 + expansions.len());
    queries.push(question.to_string());
    queries.extend(expansions);
    let passage_query = queries.join(" ");
    let vectors = if memory.settings.embed_command.is_some() && !exact {
        memory.settings.embed(&queries, EmbedKind::Query)?
    } else {
        Vec::new()
    };
    let primary_dense_hits = match vectors.first() {
        Some(vec) => {
            memory
                .query_dense_spans(vec.clone(), scan_limit, filter)?
                .hits
        }
        None => Vec::new(),
    };
    let primary_dense = filtered_dense_ids(memory, &primary_dense_hits, filter);
    let primary_hybrid = if exact || primary_dense.is_empty() {
        primary_lex
            .iter()
            .take(scan_limit)
            .cloned()
            .collect::<Vec<_>>()
    } else {
        fuse_source_rankings(&[&primary_dense, &primary_lex], scan_limit)
    };
    let primary_ranked = if use_rerank && !exact && !primary_dense.is_empty() {
        interleave_unique_many(&[&primary_hybrid, &primary_dense, &primary_lex], scan_limit)
    } else {
        primary_hybrid
    };
    let mut primary_pool = diversify_candidate_pool(&memory.index, &primary_ranked, pool);
    if queries.len() == 1 {
        return Ok((primary_pool, primary_dense_hits, passage_query));
    }
    let mut dense_lists = Vec::with_capacity(queries.len());
    dense_lists.push(primary_dense_hits);
    let exp_pool = expand_candidate_pool(
        memory,
        &queries[1..],
        vectors.get(1..).unwrap_or(&[]),
        scan_limit,
        pool,
        filter,
        &mut dense_lists,
    )?;
    let all_dense_hits = interleave_dense_hits(dense_lists);
    let primary_quota = (pool * 7 / 10).max(1).min(primary_pool.len());
    let primary_tail = primary_pool.split_off(primary_quota);
    let mut combined = primary_pool;
    let mut seen = combined.iter().cloned().collect::<BTreeSet<_>>();
    for id in exp_pool.into_iter().chain(primary_tail) {
        if combined.len() >= pool {
            break;
        }
        if seen.insert(id.clone()) {
            combined.push(id);
        }
    }
    Ok((combined, all_dense_hits, passage_query))
}

pub(crate) fn filtered_dense_ids(
    memory: &Memory,
    hits: &[SpanSearchHit],
    filter: SourceFilter<'_>,
) -> Vec<String> {
    unique_source_ids(hits, None)
        .into_iter()
        .filter(|id| memory.index.source_matches(id, filter))
        .collect()
}

pub(crate) fn interleave_dense_hits(lists: Vec<Vec<SpanSearchHit>>) -> Vec<SpanSearchHit> {
    let mut iters = lists
        .into_iter()
        .map(IntoIterator::into_iter)
        .collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    let mut merged = Vec::new();
    loop {
        let mut progressed = false;
        for iter in &mut iters {
            if let Some(hit) = iter.next() {
                progressed = true;
                if seen.insert(hit.span.id.clone()) {
                    merged.push(hit);
                }
            }
        }
        if !progressed {
            break;
        }
    }
    merged
}

fn expand_candidate_pool(
    memory: &Memory,
    expansions: &[String],
    vectors: &[Vec<f32>],
    scan_limit: usize,
    pool: usize,
    filter: SourceFilter<'_>,
    dense_lists: &mut Vec<Vec<SpanSearchHit>>,
) -> ZResult<Vec<String>> {
    let mut exp_dense = Vec::new();
    let mut exp_lex = Vec::new();
    for (idx, q) in expansions.iter().enumerate() {
        let lex = memory
            .index
            .search(q, scan_limit, 1.0, filter)?
            .into_iter()
            .map(|hit| hit.source_id)
            .collect::<Vec<_>>();
        exp_lex.push(lex);
        if let Some(vec) = vectors.get(idx) {
            let hits = memory
                .query_dense_spans(vec.clone(), scan_limit, filter)?
                .hits;
            exp_dense.push(filtered_dense_ids(memory, &hits, filter));
            dense_lists.push(hits);
        }
    }
    let all_refs: Vec<&[String]> = exp_lex
        .iter()
        .chain(&exp_dense)
        .map(Vec::as_slice)
        .collect();
    let exp_fused = fuse_source_rankings(&all_refs, scan_limit);
    let exp_ranked = if !exp_dense.is_empty() {
        let dense_fused = fuse_source_rankings(&all_refs[exp_lex.len()..], scan_limit);
        let lex_fused = fuse_source_rankings(&all_refs[..exp_lex.len()], scan_limit);
        interleave_unique_many(&[&exp_fused, &dense_fused, &lex_fused], scan_limit)
    } else {
        exp_fused
    };
    Ok(diversify_candidate_pool(&memory.index, &exp_ranked, pool))
}

pub(crate) fn fuse_source_rankings(rankings: &[&[String]], k: usize) -> Vec<String> {
    let mut scores = BTreeMap::<&str, f32>::new();
    for list in rankings {
        for (rank, id) in list.iter().enumerate() {
            *scores.entry(id.as_str()).or_insert(0.0) += 1.0 / (60.0 + rank as f32 + 1.0);
        }
    }
    let mut fused = scores.into_iter().collect::<Vec<_>>();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    fused
        .into_iter()
        .take(k)
        .map(|(id, _)| id.to_string())
        .collect()
}
