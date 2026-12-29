use super::rerank::is_corpus_stopword;
use finch_memory::{lexical_terms, SourceLexicalIndex};
use std::collections::BTreeSet;

const SHORT_TITLE_TOKEN_THRESHOLD: usize = 4;

pub(crate) fn evidence_fingerprint(
    text: &str,
    index: Option<&SourceLexicalIndex>,
) -> BTreeSet<String> {
    let tokens = lexical_terms(text)
        .into_iter()
        .filter(|t| {
            (!t.is_ascii() || t.chars().count() >= 3)
                && index.is_none_or(|idx| !is_corpus_stopword(idx, t))
        })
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
    inter as f32 / union as f32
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

fn cleaned_pool_tokens(text: &str) -> Vec<String> {
    lexical_terms(text)
        .into_iter()
        .filter(|tok| !(tok.len() >= 6 && tok.chars().all(|c| c.is_ascii_digit())))
        .collect()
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
        let info = index.source_info(id);
        let mut tokens = cleaned_pool_tokens(info.map_or("", |info| info.title));
        let short_title = !tokens.is_empty() && tokens.len() < SHORT_TITLE_TOKEN_THRESHOLD;
        let has_summary = info.is_some_and(|info| !info.summary.is_empty());
        let check_fuzzy = if short_title {
            let extra = if has_summary {
                info.map_or("", |info| info.summary).to_string()
            } else {
                info.map(|info| {
                    info.metadata
                        .lines()
                        .map(|line| line.split_once(':').map_or(line, |(_, value)| value))
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default()
            };
            let extra_tokens: Vec<String> = {
                let title_set: BTreeSet<&str> = tokens.iter().map(String::as_str).collect();
                cleaned_pool_tokens(&extra)
                    .into_iter()
                    .filter(|tok| !title_set.contains(tok.as_str()))
                    .collect()
            };
            tokens.extend(extra_tokens);
            if !has_summary {
                if let Some(date_ms) = info.and_then(|info| info.date_ms) {
                    tokens.push(format!("date_{date_ms}"));
                }
            }
            has_summary
        } else {
            true
        };
        let cleaned = tokens.join(" ");
        let fp = if check_fuzzy {
            evidence_fingerprint(&cleaned, Some(index))
        } else {
            BTreeSet::new()
        };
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
