use super::*;
use finch_memory::lexical_terms;
use std::collections::{HashMap, HashSet};

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const RRF_K: f32 = 60.0;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn term_hash(term: &str) -> u64 {
    let mut hash = FNV_OFFSET;
    for byte in term.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

pub(crate) struct SessionEntry {
    pub(crate) session_id: String,
    pub(crate) doc_len: u32,
    pub(crate) span_ids: Vec<String>,
}

pub(crate) struct SessionLexicalIndex {
    pub(crate) sources: Vec<SessionEntry>,
    postings: HashMap<u64, Vec<(u32, u32)>>,
    total_doc_len: u64,
    pub(crate) session_by_span_id: HashMap<String, (u32, usize)>,
}

impl SessionLexicalIndex {
    pub(crate) fn build(case: &BenchCase, ingest: &IngestCaseOutput) -> Self {
        let mut group_indexes = HashMap::<String, usize>::new();
        let mut grouped = Vec::<(String, Vec<&BenchEvent>)>::new();
        for event in &case.events {
            match group_indexes.get(&event.session_id) {
                Some(&index) => grouped[index].1.push(event),
                None => {
                    group_indexes.insert(event.session_id.clone(), grouped.len());
                    grouped.push((event.session_id.clone(), vec![event]));
                }
            }
        }

        let mut sources = Vec::with_capacity(grouped.len());
        let mut postings = HashMap::<u64, Vec<(u32, u32)>>::new();
        let mut total_doc_len = 0u64;
        let mut session_by_span_id = HashMap::<String, (u32, usize)>::new();

        for (session_id, events) in grouped {
            let ordinal = sources.len() as u32;
            let body = events
                .iter()
                .map(|event| event.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            let mut term_freq = HashMap::<u64, u32>::new();
            let mut doc_len = 0u32;
            for term in lexical_terms(&body) {
                doc_len = doc_len.saturating_add(1);
                *term_freq.entry(term_hash(&term)).or_insert(0) += 1;
            }
            for (term, tf) in term_freq {
                postings.entry(term).or_default().push((ordinal, tf));
            }
            total_doc_len += u64::from(doc_len);

            let mut span_ids = Vec::new();
            for event in events {
                let Some(event_span_ids) = ingest.span_ids_by_event_id.get(&event.event_id) else {
                    continue;
                };
                for span_id in event_span_ids {
                    let position = span_ids.len();
                    session_by_span_id.insert(span_id.clone(), (ordinal, position));
                    span_ids.push(span_id.clone());
                }
            }
            sources.push(SessionEntry {
                session_id,
                doc_len,
                span_ids,
            });
        }

        Self {
            sources,
            postings,
            total_doc_len,
            session_by_span_id,
        }
    }

    pub(crate) fn search(&self, query_text: &str, k: usize, max_df_ratio: f32) -> Vec<(u32, f32)> {
        if k == 0 || self.sources.is_empty() {
            return Vec::new();
        }
        let mut query_terms = lexical_terms(query_text)
            .into_iter()
            .map(|term| term_hash(&term))
            .collect::<Vec<_>>();
        query_terms.sort_unstable();
        query_terms.dedup();
        if query_terms.is_empty() {
            return Vec::new();
        }

        let source_count = self.sources.len() as f32;
        let avg_len = (self.total_doc_len as f32 / source_count).max(1.0);
        let max_df = (max_df_ratio.clamp(0.0, 1.0) * source_count).max(1.0);
        let mut scores = HashMap::<u32, f32>::new();
        for hash in query_terms {
            let Some(posting) = self.postings.get(&hash) else {
                continue;
            };
            if posting.len() as f32 > max_df {
                continue;
            }
            let df = posting.len() as f32;
            let idf = ((source_count - df + 0.5) / (df + 0.5) + 1.0).ln();
            for (ordinal, tf) in posting {
                let Some(source) = self.sources.get(*ordinal as usize) else {
                    continue;
                };
                let tf = *tf as f32;
                let doc_len = source.doc_len as f32;
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len / avg_len);
                *scores.entry(*ordinal).or_insert(0.0) += idf * (tf * (BM25_K1 + 1.0)) / denom;
            }
        }

        let mut hits = scores.into_iter().collect::<Vec<_>>();
        hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        hits.truncate(k);
        hits
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HybridSourceOptions {
    pub(crate) candidate_k: usize,
    pub(crate) lexical_source_k: usize,
    pub(crate) max_sources: usize,
    pub(crate) max_spans_per_source: usize,
    pub(crate) neighbor_radius: usize,
    pub(crate) lexical_max_df_ratio: f32,
    pub(crate) deep_sources: usize,
    pub(crate) deep_spans_per_source: usize,
}

impl HybridSourceOptions {
    pub(crate) fn for_k(k: usize) -> Self {
        Self {
            candidate_k: k.saturating_mul(8),
            lexical_source_k: 20,
            max_sources: k,
            max_spans_per_source: 3,
            neighbor_radius: 1,
            lexical_max_df_ratio: 0.5,
            deep_sources: 2,
            deep_spans_per_source: 6,
        }
    }
}

pub(crate) fn query_hybrid_source_spans(
    store: &MemoryStore,
    scope: &MemoryScope,
    query_embedding: Vec<f32>,
    query_text: &str,
    index: &SessionLexicalIndex,
    options: HybridSourceOptions,
    at_ms: Option<i64>,
) -> ZResult<Vec<SpanSearchHit>> {
    if options.candidate_k == 0 || options.max_sources == 0 || options.max_spans_per_source == 0 {
        return Ok(Vec::new());
    }
    let dense_hits = store.query_spans(scope, query_embedding, options.candidate_k, at_ms)?;
    let lexical_hits = index.search(
        query_text,
        options.lexical_source_k,
        options.lexical_max_df_ratio,
    );

    let mut dense_by_source = HashMap::<String, Vec<SpanSearchHit>>::new();
    let mut dense_source_order = Vec::new();
    for hit in dense_hits {
        let Some((ordinal, _)) = index.session_by_span_id.get(&hit.span.id) else {
            continue;
        };
        let session_id = index.sources[*ordinal as usize].session_id.clone();
        if !dense_by_source.contains_key(&session_id) {
            dense_source_order.push(session_id.clone());
        }
        dense_by_source.entry(session_id).or_default().push(hit);
    }

    let mut fused = HashMap::<String, f32>::new();
    for (rank, source_id) in dense_source_order.iter().enumerate() {
        *fused.entry(source_id.clone()).or_insert(0.0) += 1.0 / (RRF_K + rank as f32 + 1.0);
    }
    for (rank, (ordinal, _)) in lexical_hits.iter().enumerate() {
        let Some(source) = index.sources.get(*ordinal as usize) else {
            continue;
        };
        *fused.entry(source.session_id.clone()).or_insert(0.0) += 1.0 / (RRF_K + rank as f32 + 1.0);
    }
    let mut fused = fused.into_iter().collect::<Vec<_>>();
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    fused.truncate(options.max_sources);

    let mut fill_span_ids = Vec::new();
    let mut plans = Vec::with_capacity(fused.len());
    for (source_rank, (source_id, fused_score)) in fused.iter().enumerate() {
        let span_cap = if source_rank < options.deep_sources {
            options
                .deep_spans_per_source
                .max(options.max_spans_per_source)
        } else {
            options.max_spans_per_source
        };
        let mut spans = dense_by_source.remove(source_id).unwrap_or_default();
        spans.truncate(span_cap);
        let mut fill_ids = Vec::new();
        if spans.len() < span_cap {
            if let Some(source) = index
                .sources
                .iter()
                .find(|source| source.session_id == *source_id)
            {
                let span_ids = &source.span_ids;
                let present = spans
                    .iter()
                    .map(|hit| hit.span.id.as_str())
                    .collect::<HashSet<_>>();
                let mut candidates = Vec::new();
                for hit in &spans {
                    // Neighbor walk uses the session-wide registry position, not
                    // span.span_index (per-turn in this ingest path).
                    let Some((_, position)) = index.session_by_span_id.get(&hit.span.id) else {
                        continue;
                    };
                    for delta in 1..=options.neighbor_radius {
                        candidates.push(position.saturating_add(delta));
                        candidates.push(position.saturating_sub(delta));
                    }
                }
                candidates.extend(0..span_ids.len().min(span_cap));
                let mut seen = HashSet::new();
                for position in candidates {
                    if spans.len() + fill_ids.len() >= span_cap {
                        break;
                    }
                    let Some(span_id) = span_ids.get(position) else {
                        continue;
                    };
                    if present.contains(span_id.as_str()) || !seen.insert(span_id.clone()) {
                        continue;
                    }
                    fill_ids.push(span_id.clone());
                }
            }
        }
        fill_span_ids.extend(fill_ids.iter().cloned());
        plans.push((source_id.clone(), *fused_score, spans, fill_ids));
    }

    let hydrated = store.fetch_spans_by_ids(scope, &fill_span_ids, at_ms)?;
    let mut hydrated_by_id = hydrated
        .into_iter()
        .map(|span| (span.id.clone(), span))
        .collect::<HashMap<_, _>>();

    let mut per_source = Vec::with_capacity(plans.len());
    for (_, fused_score, mut spans, fill_ids) in plans {
        for span_id in fill_ids {
            if let Some(span) = hydrated_by_id.remove(&span_id) {
                spans.push(SpanSearchHit {
                    span,
                    score: fused_score,
                });
            }
        }
        per_source.push(spans);
    }

    let max_span_cap = if options.deep_sources == 0 {
        options.max_spans_per_source
    } else {
        options
            .deep_spans_per_source
            .max(options.max_spans_per_source)
    };
    let mut output = Vec::new();
    for rank_within_source in 0..max_span_cap {
        for spans in &per_source {
            if let Some(hit) = spans.get(rank_within_source) {
                output.push(hit.clone());
            }
        }
    }
    Ok(output)
}
