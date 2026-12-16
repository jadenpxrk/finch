use crate::commands::{apply_sort_flag, clip, fuse_source_rankings, unique_source_ids};
use crate::dates::{first_date, format_date, parse_utc_offset_ms, DATE, DATE_FIELDS};
use crate::links::interleave_unique_many;
use crate::{
    Memory, Options, RankMode, CONTEXT_CHARS, CONTEXT_POOL, CONTEXT_SOURCES,
    CONTEXT_SPANS_PER_SOURCE, RERANK_BATCH_SIZE, RERANK_DOC_CHARS,
};
use finch_memory::{
    date_day_words_in_text, lexical_terms, SourceFilter, SourceLexicalIndex, SourceSpanSelection,
    SpanSearchHit,
};
use finch_types::{Status, ZResult};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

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
    let mode = if options.flag("exact").is_some() {
        RankMode::Exact
    } else {
        RankMode::Hybrid
    };
    let filter = memory.filter_from(options)?;
    let (candidate_ids, dense_hits, passage_query) =
        context_candidates(memory, &question, pool, mode, rerank.is_some(), filter)?;
    let selections = candidate_ids
        .into_iter()
        .map(|source_id| SourceSpanSelection {
            source_id,
            max_spans: CONTEXT_SPANS_PER_SOURCE,
        })
        .collect::<Vec<_>>();
    let passages = memory.store.search_selected_sources(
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
            memory.index.source_info(id).and_then(|info| info.date_ms)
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
            first_offset = first_utc_offset_minutes(value);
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

fn first_utc_offset_minutes(text: &str) -> Option<i32> {
    let found = DATE.captures(text)?;
    let raw = found.get(1)?.as_str().trim();
    let rest = raw.get(10..)?;
    if !matches!(rest.as_bytes().first(), Some(b'T' | b' ')) {
        return None;
    }
    let time_part = &rest[1..];
    let mut pos = if time_part.as_bytes().get(5) == Some(&b':') {
        8
    } else {
        5
    };
    if time_part.as_bytes().get(pos) == Some(&b'.') {
        pos += 1;
        while time_part
            .as_bytes()
            .get(pos)
            .is_some_and(u8::is_ascii_digit)
        {
            pos += 1;
        }
    }
    let offset_ms = parse_utc_offset_ms(time_part.get(pos..)?)?;
    i32::try_from(offset_ms / 60_000).ok()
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
        let documents = selections
            .iter()
            .map(|selection| {
                let heading = memory.heading(&selection.source_id);
                let meta = compact_metadata(memory, &selection.source_id, 180);
                let body = format_rerank_body(
                    &passages_for(&selection.source_id),
                    &query_terms,
                    Some(&rare_terms),
                    RERANK_DOC_CHARS,
                );
                if meta.is_empty() {
                    format!("{heading}\n{body}")
                } else {
                    format!("{heading}\n{meta}\n{body}")
                }
            })
            .collect::<Vec<_>>();
        let scores = rerank_strided_batches(&documents, RERANK_BATCH_SIZE, |batch| {
            memory.settings.rerank(command, question, batch)
        })?;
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
    mode: RankMode,
    use_rerank: bool,
    filter: SourceFilter<'_>,
) -> ZResult<(Vec<String>, Vec<SpanSearchHit>, String)> {
    let scan_limit = pool.max(1_000);
    let primary_lex = if mode == RankMode::Semantic {
        Vec::new()
    } else {
        memory
            .index
            .search(question, scan_limit, 1.0, filter)?
            .into_iter()
            .map(|hit| hit.source_id)
            .collect::<Vec<_>>()
    };
    let expansions = match (memory.settings.expand_command.as_deref(), mode) {
        (Some(cmd), RankMode::Hybrid) => memory.settings.expand(cmd, question)?,
        _ => Vec::new(),
    };
    let mut queries = Vec::with_capacity(1 + expansions.len());
    queries.push(question.to_string());
    queries.extend(expansions);
    let passage_query = queries.join(" ");
    let vectors = if memory.settings.embed_command.is_some() && mode != RankMode::Exact {
        memory.settings.embed(&queries)?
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
    let primary_hybrid = if mode == RankMode::Exact || primary_dense.is_empty() {
        primary_lex
            .iter()
            .take(scan_limit)
            .cloned()
            .collect::<Vec<_>>()
    } else {
        fuse_source_rankings(&primary_dense, &primary_lex, scan_limit)
    };
    let primary_ranked = if use_rerank && mode == RankMode::Hybrid && !primary_dense.is_empty() {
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
        .filter(|id| {
            memory
                .index
                .source_info(id)
                .is_some_and(|info| filter.matches(info.directory, info.date_ms))
        })
        .collect()
}

const EXCERPT_STOPWORDS: &[&str] = &[
    "about", "after", "all", "also", "and", "any", "are", "been", "before", "being", "but", "can",
    "could", "did", "does", "for", "from", "had", "has", "have", "how", "into", "just", "not",
    "off", "our", "out", "over", "should", "than", "that", "the", "their", "them", "then", "there",
    "they", "this", "too", "very", "was", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
];

pub(crate) fn excerpt_query_terms(query_terms: &[String]) -> BTreeSet<&str> {
    let filtered = query_terms
        .iter()
        .map(String::as_str)
        .filter(|term| term.chars().count() >= 2 && EXCERPT_STOPWORDS.binary_search(term).is_err())
        .collect::<BTreeSet<_>>();
    if filtered.is_empty() {
        query_terms.iter().map(String::as_str).collect()
    } else {
        filtered
    }
}

fn rarest_query_terms(index: &SourceLexicalIndex, query_terms: &[String]) -> BTreeSet<String> {
    let mut scored = excerpt_query_terms(query_terms)
        .into_iter()
        .filter_map(|term| {
            let df = index.document_frequency(term);
            (df > 0).then_some((df, term.to_string()))
        })
        .collect::<Vec<_>>();
    if scored.is_empty() {
        return BTreeSet::new();
    }
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let take = scored.len().div_ceil(2).clamp(1, 4);
    scored.into_iter().take(take).map(|(_, t)| t).collect()
}

pub(crate) fn window_around_match<'a>(
    chunk: &'a str,
    terms: &BTreeSet<&str>,
    rare_terms: Option<&BTreeSet<String>>,
    budget: usize,
) -> &'a str {
    let char_starts = chunk.char_indices().map(|(b, _)| b).collect::<Vec<_>>();
    let total = char_starts.len();
    if total <= budget {
        return chunk;
    }
    let mut matches = Vec::<(usize, String)>::new();
    let mut start_byte = None;
    for (idx, ch) in chunk.char_indices() {
        if ch.is_alphanumeric() {
            start_byte.get_or_insert(idx);
        } else if let Some(s) = start_byte.take() {
            let lowered = chunk[s..idx].to_lowercase();
            if terms.contains(lowered.as_str()) {
                matches.push((char_starts.partition_point(|&b| b < s), lowered));
            }
        }
    }
    if let Some(s) = start_byte {
        let lowered = chunk[s..].to_lowercase();
        if terms.contains(lowered.as_str()) {
            matches.push((char_starts.partition_point(|&b| b < s), lowered));
        }
    }
    if matches.is_empty() {
        return clip(chunk, budget);
    }
    let mut best_anchor = matches[0].0;
    let mut best_key = (0usize, 0usize, Reverse(matches[0].0));
    for &(anchor_char, _) in &matches {
        let win_start = anchor_char
            .saturating_sub(budget / 3)
            .min(total.saturating_sub(budget));
        let win_end = win_start + budget;
        let mut distinct = BTreeSet::new();
        let mut rare_distinct = BTreeSet::new();
        for (pos, tok) in &matches {
            if *pos >= win_start && *pos < win_end {
                distinct.insert(tok.as_str());
                if rare_terms.is_some_and(|r| r.contains(tok.as_str())) {
                    rare_distinct.insert(tok.as_str());
                }
            }
        }
        let key = (rare_distinct.len(), distinct.len(), Reverse(anchor_char));
        if key > best_key {
            best_key = key;
            best_anchor = anchor_char;
        }
    }
    let win_start = best_anchor
        .saturating_sub(budget / 3)
        .min(total.saturating_sub(budget));
    let start = char_starts[win_start];
    let end = char_starts
        .get(win_start + budget)
        .copied()
        .unwrap_or(chunk.len());
    chunk[start..end].trim()
}

pub(crate) fn format_rerank_body(
    passages: &[&str],
    query_terms: &[String],
    rare_terms: Option<&BTreeSet<String>>,
    budget: usize,
) -> String {
    if passages.is_empty() || budget == 0 {
        return String::new();
    }
    let terms = excerpt_query_terms(query_terms);
    let sep = "\n...\n";
    let sep_chars = sep.chars().count();
    let total_sep = sep_chars.saturating_mul(passages.len().saturating_sub(1));
    let usable = budget.saturating_sub(total_sep);
    let mut remaining = usable;
    let mut out = String::new();
    for (idx, passage) in passages.iter().enumerate() {
        let left = passages.len() - idx;
        let share = if idx == 0 && passages.len() > 1 {
            (usable * 11 / 20).max(remaining / left).min(remaining)
        } else {
            (remaining / left).max(1)
        };
        let snippet = if terms.is_empty() {
            clip(passage, share)
        } else {
            window_around_match(passage, &terms, rare_terms, share)
        };
        if idx > 0 {
            out.push_str(sep);
        }
        out.push_str(snippet);
        remaining = remaining.saturating_sub(snippet.chars().count());
    }
    out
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
    let mut exp_rankings = Vec::new();
    let mut exp_dense = Vec::new();
    let mut exp_lex = Vec::new();
    for (idx, q) in expansions.iter().enumerate() {
        let lex = memory
            .index
            .search(q, scan_limit, 1.0, filter)?
            .into_iter()
            .map(|hit| hit.source_id)
            .collect::<Vec<_>>();
        exp_rankings.push((1.0, lex.clone()));
        exp_lex.push((1.0, lex));
        if let Some(vec) = vectors.get(idx) {
            let hits = memory
                .query_dense_spans(vec.clone(), scan_limit, filter)?
                .hits;
            let ids = filtered_dense_ids(memory, &hits, filter);
            exp_rankings.push((1.0, ids.clone()));
            exp_dense.push((1.0, ids));
            dense_lists.push(hits);
        }
    }
    let exp_fused = fuse_weighted_rankings(&exp_rankings, scan_limit);
    let exp_ranked = if !exp_dense.is_empty() {
        let dense_fused = fuse_weighted_rankings(&exp_dense, scan_limit);
        let lex_fused = fuse_weighted_rankings(&exp_lex, scan_limit);
        interleave_unique_many(&[&exp_fused, &dense_fused, &lex_fused], scan_limit)
    } else {
        exp_fused
    };
    Ok(diversify_candidate_pool(&memory.index, &exp_ranked, pool))
}

pub(crate) fn fuse_weighted_rankings(rankings: &[(f32, Vec<String>)], k: usize) -> Vec<String> {
    let mut scores = BTreeMap::<&str, f32>::new();
    for (weight, list) in rankings {
        for (rank, id) in list.iter().enumerate() {
            *scores.entry(id.as_str()).or_insert(0.0) += *weight / (60.0 + rank as f32 + 1.0);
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

pub(crate) fn best_first(scores: &[f32], n: usize) -> Vec<usize> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(n);
    order
}

pub(crate) fn rerank_strided_batches<F>(
    documents: &[String],
    batch_size: usize,
    score_batch: F,
) -> ZResult<Vec<f32>>
where
    F: Fn(&[String]) -> ZResult<Vec<f32>> + Sync,
{
    if documents.is_empty() {
        return Ok(Vec::new());
    }
    if documents.len() <= batch_size || batch_size == 0 {
        return score_batch(documents);
    }
    let anchors = if batch_size > 4 {
        let len = documents.len();
        let mut pts = vec![0, len / 6, len / 2, (5 * len) / 6];
        pts.sort_unstable();
        pts.dedup();
        pts
    } else {
        Vec::new()
    };
    let anchor_set = anchors.iter().copied().collect::<BTreeSet<_>>();
    let non_anchors = (0..documents.len())
        .filter(|i| !anchor_set.contains(i))
        .collect::<Vec<_>>();
    let unique_cap = batch_size.saturating_sub(anchors.len()).max(1);
    let batch_count = non_anchors.len().div_ceil(unique_cap).max(2);
    let mut batches: Vec<(Vec<usize>, Vec<String>)> = (0..batch_count)
        .map(|_| {
            let docs = anchors.iter().map(|&i| documents[i].clone()).collect();
            (anchors.clone(), docs)
        })
        .collect();
    for (pos, orig_idx) in non_anchors.into_iter().enumerate() {
        let bucket = pos % batch_count;
        batches[bucket].0.push(orig_idx);
        batches[bucket].1.push(documents[orig_idx].clone());
    }
    let results = std::thread::scope(|scope| {
        let handles = batches
            .iter()
            .map(|(_, docs)| scope.spawn(|| score_batch(docs)))
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(Status::internal("rerank worker thread panicked")))
            })
            .collect::<ZResult<Vec<_>>>()
    })?;
    Ok(merge_calibrated_batches(
        documents.len(),
        anchors.len(),
        batches,
        results,
    ))
}

fn is_flat_score_batch(scores: &[f32]) -> bool {
    if scores.is_empty() || !scores.iter().all(|s| s.is_finite()) {
        return true;
    }
    let min = scores.iter().copied().fold(f32::INFINITY, f32::min);
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (max - min) <= 1e-6
}

fn median_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn calibrate_batch_scores(
    batch_scores: &[f32],
    ref_anchors: &[f32],
    anchor_count: usize,
) -> Vec<f32> {
    if anchor_count == 0 || batch_scores.len() < anchor_count || ref_anchors.len() < anchor_count {
        return batch_scores.to_vec();
    }
    let cur = &batch_scores[..anchor_count];
    let max_diff = cur
        .iter()
        .zip(ref_anchors)
        .map(|(a, b)| (b - a).abs())
        .fold(0.0_f32, f32::max);
    if max_diff <= 1e-5 {
        return batch_scores.to_vec();
    }
    let med_cur = median_f32(cur);
    let med_ref = median_f32(ref_anchors);
    let span_cur = cur.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - cur.iter().copied().fold(f32::INFINITY, f32::min);
    let span_ref = ref_anchors
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
        - ref_anchors.iter().copied().fold(f32::INFINITY, f32::min);
    let scale = if span_cur > 1e-3 && span_ref > 1e-3 {
        (span_ref / span_cur).clamp(0.25, 4.0)
    } else {
        1.0
    };
    batch_scores
        .iter()
        .map(|&s| med_ref + (s - med_cur) * scale)
        .collect()
}

fn merge_calibrated_batches(
    total_docs: usize,
    anchor_count: usize,
    batches: Vec<(Vec<usize>, Vec<String>)>,
    results: Vec<Vec<f32>>,
) -> Vec<f32> {
    let flat_flags = results
        .iter()
        .map(|s| is_flat_score_batch(s))
        .collect::<Vec<_>>();
    let Some(ref_idx) = flat_flags.iter().position(|&flat| !flat) else {
        return vec![0.0_f32; total_docs];
    };
    let ref_anchors = results[ref_idx].get(..anchor_count).unwrap_or(&[]).to_vec();
    let mut scores = vec![0.0_f32; total_docs];
    let mut calibrated_pool = Vec::new();
    let mut flat_indices = Vec::new();
    for (b_idx, ((indices, _), batch_scores)) in batches.into_iter().zip(results).enumerate() {
        if flat_flags[b_idx] {
            flat_indices.extend(indices.into_iter().skip(anchor_count));
            continue;
        }
        let calibrated = calibrate_batch_scores(&batch_scores, &ref_anchors, anchor_count);
        for (pos, (orig_idx, score)) in indices.into_iter().zip(calibrated).enumerate() {
            if pos < anchor_count && b_idx != ref_idx {
                continue;
            }
            scores[orig_idx] = score;
            calibrated_pool.push(score);
        }
    }
    let fallback = median_f32(&calibrated_pool);
    for orig_idx in flat_indices {
        scores[orig_idx] = fallback;
    }
    scores
}

pub(crate) fn fuse_rerank_order(scores: &[f32], n: usize) -> Vec<usize> {
    let rerank_order = best_first(scores, scores.len());
    let mut fused = vec![0.0_f32; scores.len()];
    for (rerank_rank, &idx) in rerank_order.iter().enumerate() {
        fused[idx] = 0.92 / (20.0 + rerank_rank as f32 + 1.0) + 0.08 / (60.0 + idx as f32 + 1.0);
    }
    best_first(&fused, n)
}

pub(crate) fn evidence_fingerprint(text: &str) -> BTreeSet<String> {
    let tokens = lexical_terms(text)
        .into_iter()
        .filter(|t| t.chars().count() >= 3 && EXCERPT_STOPWORDS.binary_search(&t.as_str()).is_err())
        .collect::<Vec<_>>();
    let mut features = BTreeSet::new();
    for tok in &tokens {
        features.insert(tok.clone());
    }
    for win in tokens.windows(3) {
        features.insert(format!("{} {} {}", win[0], win[1], win[2]));
    }
    features
}

pub(crate) fn jaccard_similarity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

pub(crate) fn mmr_select_indices(
    order: &[usize],
    fps: &[BTreeSet<String>],
    limit: usize,
) -> Vec<usize> {
    let mut selected: Vec<usize> = Vec::with_capacity(limit.min(order.len()));
    let mut deferred = Vec::new();
    for &idx in order {
        if selected.len() >= limit {
            break;
        }
        let fp = &fps[idx];
        let redundant = fp.len() >= 6
            && selected.iter().any(|&chosen| {
                fps[chosen].len() >= 6 && jaccard_similarity(fp, &fps[chosen]) > 0.55
            });
        if redundant {
            deferred.push(idx);
        } else {
            selected.push(idx);
        }
    }
    for idx in deferred {
        if selected.len() >= limit {
            break;
        }
        selected.push(idx);
    }
    selected
}

pub(crate) fn diversify_candidate_pool(
    index: &SourceLexicalIndex,
    candidates: &[String],
    limit: usize,
) -> Vec<String> {
    let mut selected = Vec::with_capacity(limit.min(candidates.len()));
    let mut selected_fps: Vec<BTreeSet<String>> = Vec::new();
    let mut seen_exact: BTreeSet<String> = BTreeSet::new();
    let mut deferred = Vec::new();
    for id in candidates {
        if selected.len() >= limit {
            break;
        }
        let title = index.source_info(id).map_or("", |info| info.title);
        let cleaned = lexical_terms(title)
            .into_iter()
            .filter(|tok| !(tok.len() >= 6 && tok.chars().all(|c| c.is_ascii_digit())))
            .collect::<Vec<_>>()
            .join(" ");
        let fp = evidence_fingerprint(&cleaned);
        let redundant = (!cleaned.is_empty() && seen_exact.contains(&cleaned))
            || (fp.len() >= 6
                && selected_fps
                    .iter()
                    .any(|chosen| chosen.len() >= 6 && jaccard_similarity(&fp, chosen) > 0.55));
        if redundant {
            deferred.push(id.clone());
        } else {
            if !cleaned.is_empty() {
                seen_exact.insert(cleaned);
            }
            if fp.len() >= 6 {
                selected_fps.push(fp);
            }
            selected.push(id.clone());
        }
    }
    for id in deferred {
        if selected.len() >= limit {
            break;
        }
        selected.push(id);
    }
    selected
}
