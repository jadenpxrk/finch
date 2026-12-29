use std::collections::{BTreeMap, BTreeSet, HashMap};

use finch_types::ZResult;

use crate::retrieval::lexical_terms;

use super::{SourceFilter, SourceLexicalHit, SourceLexicalIndex};

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;

impl SourceLexicalIndex {
    /// BM25 search over whole sources matching `filter`. Terms present in more than
    /// `max_df_ratio` of all sources are skipped as non-discriminative.
    pub fn search(
        &self,
        query_text: &str,
        k: usize,
        max_df_ratio: f32,
        filter: SourceFilter<'_>,
    ) -> ZResult<Vec<SourceLexicalHit>> {
        if k == 0 || self.metas.is_empty() {
            return Ok(Vec::new());
        }
        let mut query_terms = lexical_terms(query_text);
        query_terms.sort_unstable();
        query_terms.dedup();
        if query_terms.is_empty() {
            return Ok(Vec::new());
        }

        let terms_map = self.load_terms()?;
        let source_count = self.metas.len() as f32;
        let avg_len = (self.total_doc_len as f32 / source_count).max(1.0);
        let max_df = (max_df_ratio.clamp(0.0, 1.0) * source_count).max(1.0);
        let mut scores = HashMap::<u32, f32>::new();
        for term in query_terms {
            let Some(entry) = terms_map.get(&term) else {
                continue;
            };
            if entry.count as f32 > max_df {
                continue;
            }
            let postings = self.read_postings(entry)?;
            let df = postings.len() as f32;
            let idf = ((source_count - df + 0.5) / (df + 0.5) + 1.0).ln();
            for (ordinal, tf) in postings {
                let Some(meta) = self.metas.get(ordinal as usize) else {
                    continue;
                };
                if !filter.matches(self.dir_at(meta.dir_id), meta.date_ms) {
                    continue;
                }
                let tf = f32::from(tf);
                let doc_len = meta.doc_len as f32;
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len / avg_len);
                *scores.entry(ordinal).or_insert(0.0) += idf * (tf * (BM25_K1 + 1.0)) / denom;
            }
        }

        let mut hits = scores.into_iter().collect::<Vec<_>>();
        hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        hits.truncate(k);
        Ok(hits
            .into_iter()
            .map(|(ordinal, score)| SourceLexicalHit {
                source_id: self.id_at(ordinal as usize).to_string(),
                score,
            })
            .collect())
    }

    /// Exact count of sources matching `filter` that contain every term in `terms`.
    pub fn count_matching_all_terms(
        &self,
        terms: &[String],
        filter: SourceFilter<'_>,
    ) -> ZResult<usize> {
        Ok(self.intersect_all_terms(terms, filter)?.len())
    }

    /// Exact total match count and up to `limit` source ids matching `filter` that contain every
    /// term in `terms`, in deterministic index order.
    pub fn sources_matching_all_terms(
        &self,
        terms: &[String],
        limit: usize,
        filter: SourceFilter<'_>,
    ) -> ZResult<(usize, Vec<String>)> {
        let ordinals = self.intersect_all_terms(terms, filter)?;
        let total = ordinals.len();
        let ids = ordinals
            .into_iter()
            .take(limit)
            .filter(|&ordinal| (ordinal as usize) < self.metas.len())
            .map(|ordinal| self.id_at(ordinal as usize).to_string())
            .collect();
        Ok((total, ids))
    }

    fn intersect_all_terms(&self, terms: &[String], filter: SourceFilter<'_>) -> ZResult<Vec<u32>> {
        if terms.is_empty() || self.metas.is_empty() {
            return Ok(Vec::new());
        }
        let terms_map = self.load_terms()?;
        let mut entries = Vec::with_capacity(terms.len());
        let mut seen = BTreeSet::new();
        for term in terms {
            if !seen.insert(term.as_str()) {
                continue;
            }
            let Some(entry) = terms_map.get(term) else {
                return Ok(Vec::new());
            };
            entries.push(entry);
        }
        entries.sort_by_key(|entry| entry.count);
        let mut common = self
            .read_postings(entries[0])?
            .into_iter()
            .map(|(ordinal, _)| ordinal)
            .filter(|&ordinal| {
                self.metas
                    .get(ordinal as usize)
                    .is_some_and(|meta| filter.matches(self.dir_at(meta.dir_id), meta.date_ms))
            })
            .collect::<Vec<_>>();
        for entry in &entries[1..] {
            if common.is_empty() {
                return Ok(Vec::new());
            }
            let next = self.read_postings(entry)?;
            let (mut i, mut j) = (0usize, 0usize);
            let mut intersected = Vec::new();
            while i < common.len() && j < next.len() {
                match common[i].cmp(&next[j].0) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        intersected.push(common[i]);
                        i += 1;
                        j += 1;
                    }
                }
            }
            common = intersected;
        }
        Ok(common)
    }

    /// Prefilters up to `k` sources matching `filter` whose indexed vocabulary contains any
    /// needle as a substring, prioritizing exact matches, prefix matches, and multi-needle hits.
    pub fn sources_matching_term_substrings(
        &self,
        needles: &[String],
        k: usize,
        filter: SourceFilter<'_>,
    ) -> ZResult<Vec<String>> {
        const MAX_VOCAB_TERMS_PER_NEEDLE: usize = 512;
        if k == 0 || needles.is_empty() || self.metas.is_empty() {
            return Ok(Vec::new());
        }
        let mut unique_needles = needles
            .iter()
            .map(|w| w.to_lowercase())
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>();
        unique_needles.sort_unstable();
        unique_needles.dedup();
        if unique_needles.is_empty() {
            return Ok(Vec::new());
        }
        let terms_map = self.load_terms()?;
        let vocab = self.load_vocab()?;
        let mut stats = BTreeMap::<u32, usize>::new();
        for needle in &unique_needles {
            let mut exact = Vec::new();
            let mut prefix = Vec::new();
            let mut substr = Vec::new();
            for term in vocab {
                if term == needle {
                    exact.push(term.as_str());
                } else if term.starts_with(needle.as_str()) {
                    prefix.push(term.as_str());
                } else if term.contains(needle.as_str()) {
                    substr.push(term.as_str());
                }
            }
            let matched_terms = exact
                .into_iter()
                .chain(prefix)
                .chain(substr)
                .take(MAX_VOCAB_TERMS_PER_NEEDLE);
            let mut needle_docs = BTreeSet::new();
            for term in matched_terms {
                let Some(entry) = terms_map.get(term) else {
                    continue;
                };
                for (ordinal, _) in self.read_postings(entry)? {
                    let Some(meta) = self.metas.get(ordinal as usize) else {
                        continue;
                    };
                    if filter.matches(self.dir_at(meta.dir_id), meta.date_ms) {
                        needle_docs.insert(ordinal);
                    }
                }
            }
            for ordinal in needle_docs {
                *stats.entry(ordinal).or_insert(0) += 1;
            }
        }
        let mut ranked = stats.into_iter().collect::<Vec<_>>();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k);
        Ok(ranked
            .into_iter()
            .map(|(ordinal, _)| self.id_at(ordinal as usize).to_string())
            .collect())
    }
}
