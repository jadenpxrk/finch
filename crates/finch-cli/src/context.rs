mod diversity;
mod rerank;

use crate::commands::{apply_sort_flag, clip, unique_source_ids};
use crate::dates::format_date;
use crate::links::interleave_unique_many;
use crate::{
    EmbedKind, Memory, Options, CONTEXT_CHARS, CONTEXT_POOL, CONTEXT_SOURCES,
    CONTEXT_SPANS_PER_SOURCE, RERANK_BATCH_SIZE, RERANK_DOC_CHARS,
};
use finch_memory::{
    lexical_terms, SourceFilter, SourceLexicalIndex, SourceSpanSelection, SpanSearchHit,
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

struct ContextCandidates {
    ids: Vec<String>,
    dense_hits: Vec<SpanSearchHit>,
    passage_query: String,
    query_vec: Vec<f32>,
}

fn section_header(memory: &Memory, source_id: &str) -> String {
    let heading = memory.heading(source_id);
    let meta = compact_metadata(memory, source_id, 360);
    if meta.is_empty() {
        heading
    } else {
        format!("{heading}\n{meta}")
    }
}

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
    let filter = memory.filter_from(options)?;
    let candidates =
        context_candidates(memory, &question, options, pool, rerank.is_some(), filter)?;
    let selections: Vec<SourceSpanSelection> = candidates
        .ids
        .into_iter()
        .map(|source_id| SourceSpanSelection {
            source_id,
            max_spans: CONTEXT_SPANS_PER_SOURCE,
        })
        .collect();
    let passages = memory.store()?.search_selected_sources(
        &memory.settings.scope,
        &candidates.passage_query,
        &selections,
        &candidates.dense_hits,
        &memory.index,
        None,
    )?;
    let mut passages_of = BTreeMap::<String, Vec<String>>::new();
    for hit in &passages {
        passages_of
            .entry(hit.span.source_id.clone())
            .or_default()
            .push(hit.span.text.trim().to_string());
    }
    let mut selected_ids = rank_and_diversify_context(
        memory,
        &question,
        &candidates.passage_query,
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
    let sections: Vec<(String, Vec<&str>)> = selected_ids
        .iter()
        .map(|id| {
            let list = passages_of
                .get(id)
                .map_or_else(Vec::new, |p| p.iter().map(String::as_str).collect());
            (section_header(memory, id), list)
        })
        .collect();
    let mut rendered = format_context_sections(&sections, options.number("chars", CONTEXT_CHARS)?);
    if let Ok(Some(facts_block)) = crate::facts::context_facts_section(
        memory.store()?,
        &memory.settings,
        &question,
        &candidates.query_vec,
        filter,
        8,
    ) {
        if !rendered.is_empty() && !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        rendered.push_str(&facts_block);
    }
    Ok(rendered)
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
        .map(|sel| {
            evidence_fingerprint(
                &passages_for(&sel.source_id).join("\n\n"),
                Some(&memory.index),
            )
        })
        .collect::<Vec<_>>();
    let order = if let Some(command) = rerank {
        let query_terms = lexical_terms(passage_query);
        let rare_terms = rarest_query_terms(&memory.index, &query_terms);
        let mut extra_budget = MAX_RERANK_TOTAL_VIEWS.saturating_sub(selections.len());
        let mut documents = Vec::new();
        let mut view_doc_indices = Vec::new();
        for (doc_idx, selection) in selections.iter().enumerate() {
            let heading = memory.heading(&selection.source_id);
            let meta = compact_metadata(memory, &selection.source_id, 360);
            let mut views = build_rerank_views(
                &heading,
                &meta,
                &passages_for(&selection.source_id),
                &query_terms,
                Some(&rare_terms),
                RERANK_DOC_CHARS,
                Some(&memory.index),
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

pub(crate) fn compact_metadata_str(raw: &str, max_chars: usize) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let mut lines = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    lines.sort_by_key(|line| {
        let val_len = line
            .split_once(':')
            .map_or(line.len(), |(_, v)| v.trim().len());
        (val_len > 60, *line)
    });
    let joined = lines.join(" | ");
    clip(&joined, max_chars).to_string()
}

pub(crate) fn compact_metadata(memory: &Memory, id: &str, max_chars: usize) -> String {
    let raw = memory
        .index
        .source_info(id)
        .map(|info| info.metadata)
        .unwrap_or("");
    compact_metadata_str(raw, max_chars)
}

fn context_queries(
    memory: &Memory,
    question: &str,
    options: &Options,
    exact: bool,
) -> ZResult<Vec<String>> {
    let mut expansions = options
        .flag_values("alt")
        .iter()
        .map(|q| q.trim().to_string())
        .filter(|q| !q.is_empty() && q != question)
        .take(3)
        .collect::<Vec<_>>();
    if expansions.is_empty() {
        if let Some(cmd) = memory.settings.expand_command.as_deref().filter(|_| !exact) {
            expansions = memory.settings.expand(cmd, question)?;
        }
    }
    let mut queries = Vec::with_capacity(1 + expansions.len());
    queries.push(question.to_string());
    queries.extend(expansions);
    Ok(queries)
}

fn context_candidates(
    memory: &Memory,
    question: &str,
    options: &Options,
    pool: usize,
    use_rerank: bool,
    filter: SourceFilter<'_>,
) -> ZResult<ContextCandidates> {
    let exact = options.flag("exact").is_some();
    let excluded = options.excluded_ids();
    let scan_limit = pool.saturating_add(excluded.len()).max(1_000);
    let primary_lex = memory
        .index
        .search(question, scan_limit, 1.0, filter)?
        .into_iter()
        .map(|hit| hit.source_id)
        .filter(|id| !excluded.contains(id))
        .collect::<Vec<_>>();
    let queries = context_queries(memory, question, options, exact)?;
    let passage_query = queries.join(" ");
    let vectors = if memory.settings.embed_command.is_some() && !exact {
        memory.settings.embed(&queries, EmbedKind::Query)?
    } else {
        Vec::new()
    };
    let query_vec = vectors.first().cloned().unwrap_or_default();
    let primary_dense_hits = match vectors.first() {
        Some(vec) => memory
            .query_dense_spans(vec.clone(), scan_limit, filter)?
            .hits
            .into_iter()
            .filter(|hit| !excluded.contains(&hit.span.source_id))
            .collect(),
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
        return Ok(ContextCandidates {
            ids: primary_pool,
            dense_hits: primary_dense_hits,
            passage_query,
            query_vec,
        });
    }
    let mut dense_lists = vec![primary_dense_hits];
    let exp_pool = expand_candidate_pool(
        memory,
        &queries[1..],
        vectors.get(1..).unwrap_or(&[]),
        (scan_limit, pool),
        filter,
        &excluded,
        &mut dense_lists,
    )?;
    let primary_quota = (pool * 7 / 10).max(1).min(primary_pool.len());
    let primary_tail = primary_pool.split_off(primary_quota);
    let mut seen: BTreeSet<String> = primary_pool.iter().cloned().collect();
    for id in exp_pool.into_iter().chain(primary_tail) {
        if primary_pool.len() >= pool {
            break;
        }
        if seen.insert(id.clone()) {
            primary_pool.push(id);
        }
    }
    Ok(ContextCandidates {
        ids: primary_pool,
        dense_hits: interleave_dense_hits(dense_lists),
        passage_query,
        query_vec,
    })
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
    (scan_limit, pool): (usize, usize),
    filter: SourceFilter<'_>,
    excluded: &BTreeSet<String>,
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
            .filter(|id| !excluded.contains(id))
            .collect::<Vec<_>>();
        exp_lex.push(lex);
        if let Some(vec) = vectors.get(idx) {
            let hits: Vec<SpanSearchHit> = memory
                .query_dense_spans(vec.clone(), scan_limit, filter)?
                .hits
                .into_iter()
                .filter(|hit| !excluded.contains(&hit.span.source_id))
                .collect();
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
