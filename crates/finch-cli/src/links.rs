use crate::commands::clip;
use crate::context::excerpt_query_terms;
use crate::dates::DATE;
use crate::{Memory, Options, LINKS_LIMIT, SIBLING_FOLDER_MAX};
use finch_memory::{lexical_terms, SourceFilter, SourceLexicalIndex};
use finch_types::ZResult;
use regex::Regex;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

static TICKET_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Z]{2,6}-\d{2,7})\b").expect("fixed ticket ref pattern is valid")
});
static PR_REF: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bPR[\s#]+(\d{3,7})\b").expect("fixed PR ref pattern is valid"));
static SLUG_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|[\s/,:(])([a-z0-9]+(?:[-_][a-z0-9]+){2,})(?:\.[a-z]{2,5})?(?:$|[\s,)\]])")
        .expect("fixed slug ref pattern is valid")
});

pub(crate) fn links(memory: &Memory, options: &Options) -> ZResult<String> {
    let id = options.text();
    let limit = options.number("limit", LINKS_LIMIT)?;
    let text = memory.text(&id)?;
    let info = memory.index.source_info(&id);
    let meta = info.map_or("", |info| info.metadata);
    let linked = resolve_references(&memory.index, &id, meta, &text, limit, false)?;
    let mut seen = BTreeSet::new();
    seen.insert(id.clone());
    for (target, _) in &linked {
        seen.insert(target.clone());
    }
    let backlinks = resolve_backlinks_and_shared(&memory.index, &id, limit, &seen, false)?;
    for (target, _) in &backlinks {
        seen.insert(target.clone());
    }
    let siblings = info
        .map(|info| info.directory)
        .filter(|dir| !dir.is_empty())
        .map(|dir| memory.index.sources_in_directory(dir))
        .filter(|docs| docs.len() <= SIBLING_FOLDER_MAX)
        .unwrap_or_default()
        .into_iter()
        .filter(|other| *other != id && !seen.contains(*other))
        .take(limit)
        .collect::<Vec<_>>();
    let mut output = format!("links for {}:\n", memory.heading(&id));
    if linked.is_empty() && backlinks.is_empty() && siblings.is_empty() {
        output.push_str("no referenced documents, backlinks, or small-folder siblings found\n");
        return Ok(output);
    }
    if !linked.is_empty() {
        output.push_str("Referenced documents:\n");
        for (n, (target, via)) in linked.iter().enumerate() {
            output.push_str(&format!(
                "{:>3}. {}  (via {via})\n",
                n + 1,
                memory.heading(target)
            ));
        }
    }
    if !backlinks.is_empty() {
        output.push_str("Backlinks and related documents:\n");
        for (n, (target, via)) in backlinks.iter().enumerate() {
            output.push_str(&format!(
                "{:>3}. {}  (via {via})\n",
                n + 1,
                memory.heading(target)
            ));
        }
    }
    if !siblings.is_empty() {
        output.push_str(&format!("Same-folder siblings ({}):\n", siblings.len()));
        for (n, sibling) in siblings.iter().enumerate() {
            output.push_str(&format!("{:>3}. {}\n", n + 1, memory.heading(sibling)));
        }
    }
    Ok(output)
}

pub(crate) fn resolve_references(
    index: &SourceLexicalIndex,
    self_id: &str,
    metadata: &str,
    body: &str,
    limit: usize,
    strict: bool,
) -> ZResult<Vec<(String, String)>> {
    let refs = extract_cross_references(metadata, body);
    let mut seen = BTreeSet::new();
    seen.insert(self_id.to_string());
    let mut linked = Vec::new();
    for reference in refs {
        let query = reference.replace(['-', '_'], " ");
        let ref_terms = lexical_terms(&query);
        if ref_terms.is_empty() {
            continue;
        }
        let is_ticket = TICKET_REF.is_match(&reference);
        let exact_ticket_ids = if is_ticket {
            let (_, ids) = index.sources_matching_all_terms(
                &ref_terms,
                usize::MAX,
                SourceFilter::default(),
            )?;
            Some(ids.into_iter().collect::<BTreeSet<_>>())
        } else {
            None
        };
        let mut hits = index.search(&query, 20, 1.0, SourceFilter::default())?;
        if let Some(exact_ids) = &exact_ticket_ids {
            hits.retain(|hit| exact_ids.contains(&hit.source_id));
        }
        let title_match = |id: &str| {
            let info = index.source_info(id);
            let title = info.map_or("", |info| info.title);
            let meta = info.map_or("", |info| info.metadata);
            let title_terms = lexical_terms(title).into_iter().collect::<BTreeSet<_>>();
            let header_terms = if is_ticket && !meta.is_empty() {
                title_terms
                    .iter()
                    .cloned()
                    .chain(lexical_terms(meta))
                    .collect::<BTreeSet<_>>()
            } else {
                title_terms.clone()
            };
            let matched = ref_terms
                .iter()
                .filter(|term| header_terms.contains(term.as_str()))
                .count();
            (matched, title_terms.len().abs_diff(ref_terms.len()))
        };
        hits.sort_by(|a, b| {
            let (ma, da) = title_match(&a.source_id);
            let (mb, db) = title_match(&b.source_id);
            mb.cmp(&ma)
                .then(da.cmp(&db))
                .then_with(|| b.score.total_cmp(&a.score))
        });
        let per_ref = if strict { 1 } else { 2 };
        for hit in hits.into_iter().take(per_ref) {
            if strict {
                let (matched, _) = title_match(&hit.source_id);
                let confident = if is_ticket {
                    matched >= ref_terms.len()
                } else {
                    matched >= 2 && matched * 2 >= ref_terms.len()
                };
                if !confident {
                    continue;
                }
            }
            if seen.insert(hit.source_id.clone()) {
                linked.push((hit.source_id, reference.clone()));
                if linked.len() >= limit {
                    return Ok(linked);
                }
            }
        }
    }
    Ok(linked)
}

const SKIP_LINK_METADATA_KEYS: &[&str] = &[
    "channel_type",
    "count",
    "created",
    "created_at",
    "date",
    "format",
    "kind",
    "last_modified",
    "last_updated",
    "message_count",
    "priority",
    "role",
    "sent",
    "source",
    "state",
    "status",
    "timestamp",
    "type",
    "updated",
    "updated_at",
    "visibility",
];

struct BacklinkKey {
    priority: u8,
    max_df: usize,
    label: String,
    terms: Vec<String>,
}

pub(crate) fn resolve_backlinks_and_shared(
    index: &SourceLexicalIndex,
    self_id: &str,
    limit: usize,
    exclude: &BTreeSet<String>,
    strict_only: bool,
) -> ZResult<Vec<(String, String)>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let Some(info) = index.source_info(self_id) else {
        return Ok(Vec::new());
    };
    let keys = collect_backlink_keys(index, self_id, info.title, info.metadata, strict_only)?;
    let mut best = BTreeMap::<String, (u8, usize, String)>::new();
    for key in keys {
        let (total, ids) = index.sources_matching_all_terms(
            &key.terms,
            key.max_df + 1,
            SourceFilter::default(),
        )?;
        if total == 0 || total > key.max_df {
            continue;
        }
        for target in ids {
            if target == self_id || exclude.contains(&target) {
                continue;
            }
            let replace = best
                .get(&target)
                .is_none_or(|(p, df, _)| (key.priority, total) < (*p, *df));
            if replace {
                best.insert(target, (key.priority, total, key.label.clone()));
            }
        }
    }
    let mut ranked = best.into_iter().collect::<Vec<_>>();
    ranked.sort_by(|(id_a, (pa, dfa, _)), (id_b, (pb, dfb, _))| {
        let info_a = index.source_info(id_a);
        let info_b = index.source_info(id_b);
        let same_dir_a = info_a.is_some_and(|i| i.directory == info.directory);
        let same_dir_b = info_b.is_some_and(|i| i.directory == info.directory);
        let date_a = info_a.and_then(|i| i.date_ms).unwrap_or(i64::MIN);
        let date_b = info_b.and_then(|i| i.date_ms).unwrap_or(i64::MIN);
        pa.cmp(pb)
            .then_with(|| dfa.cmp(dfb))
            .then_with(|| same_dir_a.cmp(&same_dir_b))
            .then_with(|| Reverse(date_a).cmp(&Reverse(date_b)))
            .then_with(|| id_a.cmp(id_b))
    });
    Ok(ranked
        .into_iter()
        .take(limit)
        .map(|(target, (_, _, label))| (target, label))
        .collect())
}

fn collect_backlink_keys(
    index: &SourceLexicalIndex,
    self_id: &str,
    title: &str,
    metadata: &str,
    strict_only: bool,
) -> ZResult<Vec<BacklinkKey>> {
    let id_max_df = if strict_only { 25 } else { 80 };
    let mut keys = Vec::new();
    let mut seen = BTreeSet::new();
    let mut push = |priority: u8, max_df: usize, label: String, terms: Vec<String>| {
        if !terms.is_empty() && seen.insert(terms.clone()) {
            keys.push(BacklinkKey {
                priority,
                max_df,
                label,
                terms,
            });
        }
    };
    let looks_like_id = self_id.len() >= 4
        && self_id
            .bytes()
            .any(|b| b.is_ascii_digit() || b == b'-' || b == b'_');
    if looks_like_id {
        let terms = lexical_terms(&self_id.replace(['-', '_', '/', '.'], " "));
        if !terms.is_empty() {
            push(0, id_max_df, format!("backlink {self_id}"), terms);
        }
    }
    for reference in extract_cross_references(title, metadata) {
        let terms = lexical_terms(&reference.replace(['-', '_'], " "));
        push(0, id_max_df, format!("backlink {reference}"), terms);
    }
    if strict_only {
        return Ok(keys);
    }
    for line in metadata.lines() {
        let Some((raw_key, raw_value)) = line.split_once(':') else {
            continue;
        };
        let key = raw_key.trim().to_lowercase();
        if SKIP_LINK_METADATA_KEYS.binary_search(&key.as_str()).is_ok() {
            continue;
        }
        for part in raw_value.split([',', ';']) {
            let item = part.trim();
            if item.len() < 3
                || DATE.is_match(item)
                || item
                    .chars()
                    .all(|c| c.is_ascii_digit() || c.is_whitespace() || c == '-' || c == ':')
            {
                continue;
            }
            let raw_terms = lexical_terms(&item.replace(['-', '_', '/', '.'], " "));
            let usable = excerpt_query_terms(&raw_terms)
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>();
            if usable.is_empty()
                || usable.len() > 6
                || (usable.len() == 1 && usable[0].chars().count() < 4)
            {
                continue;
            }
            push(1, 60, format!("{key}: {}", clip(item, 60)), usable);
        }
    }
    if let Some((label, terms)) = rare_title_link_key(index, title)? {
        push(2, 30, label, terms);
    }
    Ok(keys)
}

fn rare_title_link_key(
    index: &SourceLexicalIndex,
    title: &str,
) -> ZResult<Option<(String, Vec<String>)>> {
    let raw_terms = lexical_terms(title);
    let mut rare = excerpt_query_terms(&raw_terms)
        .into_iter()
        .filter_map(|term| {
            let df = index.document_frequency(term);
            (2..=500).contains(&df).then_some((df, term.to_string()))
        })
        .collect::<Vec<_>>();
    rare.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if rare.len() < 2 {
        return Ok(None);
    }
    let pair = vec![rare[0].1.clone(), rare[1].1.clone()];
    let pair_count = index.count_matching_all_terms(&pair, SourceFilter::default())?;
    if (2..=30).contains(&pair_count) {
        return Ok(Some((format!("title: {}", pair.join(" ")), pair)));
    }
    if rare.len() >= 3 {
        let triple = vec![rare[0].1.clone(), rare[1].1.clone(), rare[2].1.clone()];
        let triple_count = index.count_matching_all_terms(&triple, SourceFilter::default())?;
        if (2..=30).contains(&triple_count) {
            return Ok(Some((format!("title: {}", triple.join(" ")), triple)));
        }
    }
    Ok(None)
}

pub(crate) fn extract_cross_references(metadata: &str, body: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut refs = Vec::new();
    for source in [metadata, body] {
        for cap in TICKET_REF.captures_iter(source) {
            let token = cap[1].to_string();
            if seen.insert(token.clone()) {
                refs.push(token);
                if refs.len() >= 18 {
                    break;
                }
            }
        }
        for cap in PR_REF.captures_iter(source) {
            let token = format!("PR-{}", &cap[1]);
            if seen.insert(token.clone()) {
                refs.push(token);
                if refs.len() >= 22 {
                    break;
                }
            }
        }
    }
    let mut slugs = 0usize;
    for source in [metadata, body] {
        for cap in SLUG_REF.captures_iter(source) {
            let slug = cap[1].to_string();
            if slug.len() >= 10
                && slug.bytes().any(|b| b.is_ascii_alphabetic())
                && !looks_like_opaque_id(&slug)
                && seen.insert(slug.clone())
            {
                refs.push(slug);
                slugs += 1;
                if slugs >= 20 {
                    break;
                }
            }
        }
    }
    refs
}

fn looks_like_opaque_id(token: &str) -> bool {
    token
        .split_once('_')
        .is_some_and(|(_, tail)| tail.len() >= 12 && tail.bytes().all(|b| b.is_ascii_hexdigit()))
}

pub(crate) fn interleave_unique_many(lists: &[&[String]], limit: usize) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(limit);
    let max_len = lists.iter().map(|list| list.len()).max().unwrap_or(0);
    for i in 0..max_len {
        for list in lists {
            if let Some(id) = list.get(i) {
                if seen.insert(id.as_str()) {
                    out.push(id.clone());
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
        }
    }
    out
}
