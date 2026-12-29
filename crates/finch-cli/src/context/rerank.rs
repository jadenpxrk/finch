use crate::commands::clip;
use finch_memory::SourceLexicalIndex;
use finch_types::{Status, ZResult};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

const MAX_RERANK_VIEWS_PER_DOC: usize = 3;
const MIN_RERANK_TRUNCATION_CHARS: usize = 100;
pub(super) const MAX_RERANK_TOTAL_VIEWS: usize = 180;
const MAX_RERANK_CONCURRENCY: usize = 4;

pub(crate) fn is_corpus_stopword(index: &SourceLexicalIndex, term: &str) -> bool {
    let total = index.source_count();
    total >= 4 && index.document_frequency(term).saturating_mul(2) > total
}

pub(crate) fn excerpt_query_terms<'a>(
    query_terms: &'a [String],
    index: Option<&SourceLexicalIndex>,
) -> BTreeSet<&'a str> {
    let usable = |term: &&str| !term.is_ascii() || term.chars().count() >= 2;
    let filtered = query_terms
        .iter()
        .map(String::as_str)
        .filter(|term| usable(term) && index.is_none_or(|idx| !is_corpus_stopword(idx, term)))
        .collect::<BTreeSet<_>>();
    if !filtered.is_empty() {
        return filtered;
    }
    let fallback = query_terms
        .iter()
        .map(String::as_str)
        .filter(usable)
        .collect::<BTreeSet<_>>();
    if fallback.is_empty() {
        query_terms.iter().map(String::as_str).collect()
    } else {
        fallback
    }
}

pub(super) fn rarest_query_terms(
    index: &SourceLexicalIndex,
    query_terms: &[String],
) -> BTreeSet<String> {
    let mut scored = excerpt_query_terms(query_terms, Some(index))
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
    index: Option<&SourceLexicalIndex>,
) -> (String, Vec<(usize, usize)>) {
    if passages.is_empty() || budget == 0 {
        return (String::new(), Vec::new());
    }
    let terms = excerpt_query_terms(query_terms, index);
    let sep = "\n...\n";
    let sep_chars = sep.chars().count();
    let total_sep = sep_chars.saturating_mul(passages.len().saturating_sub(1));
    let usable = budget.saturating_sub(total_sep);
    let mut remaining = usable;
    let mut out = String::new();
    let mut losses = Vec::with_capacity(passages.len());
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
        let snippet_chars = snippet.chars().count();
        losses.push((passage.chars().count().saturating_sub(snippet_chars), idx));
        if idx > 0 {
            out.push_str(sep);
        }
        out.push_str(snippet);
        remaining = remaining.saturating_sub(snippet_chars);
    }
    (out, losses)
}

pub(crate) fn build_rerank_views(
    heading: &str,
    meta: &str,
    passages: &[&str],
    query_terms: &[String],
    rare_terms: Option<&BTreeSet<String>>,
    budget: usize,
    index: Option<&SourceLexicalIndex>,
) -> Vec<String> {
    let prefix = if meta.is_empty() {
        heading.to_string()
    } else {
        format!("{heading}\n{meta}")
    };
    let (primary_body, losses) =
        format_rerank_body(passages, query_terms, rare_terms, budget, index);
    let mut views = vec![format!("{prefix}\n{primary_body}")];
    if passages.len() <= 1 || budget == 0 {
        return views;
    }
    let mut candidates: Vec<(usize, usize, &str)> = losses
        .into_iter()
        .filter(|(lost, _)| *lost >= MIN_RERANK_TRUNCATION_CHARS)
        .map(|(lost, idx)| (lost, idx, passages[idx]))
        .collect();
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut seen_bodies = BTreeSet::from([primary_body]);
    for (_, _, passage) in candidates {
        if views.len() >= MAX_RERANK_VIEWS_PER_DOC {
            break;
        }
        let body = format_rerank_body(&[passage], query_terms, rare_terms, budget, index).0;
        if seen_bodies.insert(body.clone()) {
            views.push(format!("{prefix}\n{body}"));
        }
    }
    views
}

pub(crate) fn aggregate_max_doc_scores(
    view_scores: &[f32],
    is_fallback: &[bool],
    view_doc_indices: &[usize],
    doc_count: usize,
) -> Vec<f32> {
    debug_assert_eq!(view_scores.len(), view_doc_indices.len());
    let mut real: Vec<Option<f32>> = vec![None; doc_count];
    let mut fallback: Vec<Option<f32>> = vec![None; doc_count];
    for (idx, (&score, &doc_idx)) in view_scores.iter().zip(view_doc_indices).enumerate() {
        if doc_idx >= doc_count || !score.is_finite() {
            continue;
        }
        let slot = if is_fallback.get(idx).copied().unwrap_or(false) {
            &mut fallback[doc_idx]
        } else {
            &mut real[doc_idx]
        };
        if slot.is_none_or(|cur| score > cur) {
            *slot = Some(score);
        }
    }
    let merged: Vec<Option<f32>> = real
        .into_iter()
        .zip(fallback)
        .map(|(r, f)| r.or(f))
        .collect();
    let default_missing = if merged.iter().any(Option::is_some) {
        f32::NEG_INFINITY
    } else {
        0.0
    };
    merged
        .into_iter()
        .map(|s| s.unwrap_or(default_missing))
        .collect()
}

pub(crate) fn best_first(scores: &[f32], n: usize) -> Vec<usize> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(n);
    order
}

pub(crate) struct CalibratedScores {
    pub(crate) scores: Vec<f32>,
    pub(crate) is_fallback: Vec<bool>,
}

fn build_strided_batches(
    documents: &[String],
    doc_groups: Option<&[usize]>,
    anchors: &[usize],
    batch_size: usize,
) -> Vec<(Vec<usize>, Vec<String>)> {
    let anchor_set = anchors.iter().copied().collect::<BTreeSet<_>>();
    let non_anchors = (0..documents.len())
        .filter(|i| !anchor_set.contains(i))
        .collect::<Vec<_>>();
    let unique_cap = batch_size.saturating_sub(anchors.len()).max(1);
    let batch_count = non_anchors.len().div_ceil(unique_cap).max(2);
    let mut batches: Vec<(Vec<usize>, Vec<String>)> = (0..batch_count)
        .map(|_| {
            let docs = anchors.iter().map(|&i| documents[i].clone()).collect();
            (anchors.to_vec(), docs)
        })
        .collect();
    let mut group_order = Vec::new();
    let mut by_group: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for orig_idx in non_anchors {
        let group = doc_groups.map_or(orig_idx, |g| g[orig_idx]);
        if !by_group.contains_key(&group) {
            group_order.push(group);
        }
        by_group.entry(group).or_default().push(orig_idx);
    }
    for (pos, group) in group_order.into_iter().enumerate() {
        let bucket = pos % batch_count;
        for orig_idx in by_group.remove(&group).unwrap_or_default() {
            batches[bucket].0.push(orig_idx);
            batches[bucket].1.push(documents[orig_idx].clone());
        }
    }
    batches
}

pub(crate) fn rerank_strided_batches<F>(
    documents: &[String],
    doc_groups: Option<&[usize]>,
    batch_size: usize,
    score_batch: F,
) -> ZResult<CalibratedScores>
where
    F: Fn(&[String]) -> ZResult<Vec<f32>> + Sync,
{
    if documents.is_empty() {
        return Ok(CalibratedScores {
            scores: Vec::new(),
            is_fallback: Vec::new(),
        });
    }
    if documents.len() <= batch_size || batch_size == 0 {
        let scores = score_batch(documents)?;
        let is_fallback = vec![false; scores.len()];
        return Ok(CalibratedScores {
            scores,
            is_fallback,
        });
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
    let batches = build_strided_batches(documents, doc_groups, &anchors, batch_size);
    let mut results = Vec::with_capacity(batches.len());
    for chunk in batches.chunks(MAX_RERANK_CONCURRENCY) {
        let chunk_res = std::thread::scope(|scope| {
            let handles = chunk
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
        results.extend(chunk_res);
    }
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
) -> CalibratedScores {
    let flat_flags = results
        .iter()
        .map(|s| is_flat_score_batch(s))
        .collect::<Vec<_>>();
    let Some(ref_idx) = flat_flags.iter().position(|&flat| !flat) else {
        return CalibratedScores {
            scores: vec![0.0_f32; total_docs],
            is_fallback: vec![true; total_docs],
        };
    };
    let ref_anchors = results[ref_idx].get(..anchor_count).unwrap_or(&[]).to_vec();
    let mut scores = vec![0.0_f32; total_docs];
    let mut is_fallback = vec![false; total_docs];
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
        is_fallback[orig_idx] = true;
    }
    CalibratedScores {
        scores,
        is_fallback,
    }
}

pub(crate) fn fuse_rerank_order(scores: &[f32], n: usize) -> Vec<usize> {
    let rerank_order = best_first(scores, scores.len());
    let mut fused = vec![0.0_f32; scores.len()];
    for (rerank_rank, &idx) in rerank_order.iter().enumerate() {
        fused[idx] = 0.92 / (20.0 + rerank_rank as f32 + 1.0) + 0.08 / (60.0 + idx as f32 + 1.0);
    }
    best_first(&fused, n)
}
