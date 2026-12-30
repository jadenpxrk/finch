use crate::context::excerpt_query_terms;
use crate::links::{resolve_backlinks_and_shared, resolve_references};
use crate::{
    Memory, Options, RankMode, FILTERED_CANDIDATES, FIND_LIMIT, FIND_SORT_POOL, GREP_CANDIDATES,
    GREP_LIMIT, LIST_LIMIT, SHOW_LINES, SIMILAR_TERMS, TIMELINE_LIMIT,
};
use finch_memory::{lexical_terms, SourceFilter, SourceLexicalIndex, SourceTexts, SpanSearchHit};
use finch_types::{Status, ZResult};
use regex::{Regex, RegexBuilder};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn find(memory: &Memory, options: &Options) -> ZResult<String> {
    let query = options.text();
    if query.trim().is_empty() {
        return Err(Status::invalid_argument("finch find needs a query"));
    }
    let (offset, limit) = (
        options.number("offset", 0)?,
        options.number("limit", FIND_LIMIT)?,
    );
    let mode = match (
        options.flag("exact").is_some(),
        options.flag("semantic").is_some(),
    ) {
        (true, true) => {
            return Err(Status::invalid_argument(
                "pass either --exact or --semantic, not both",
            ));
        }
        (true, false) => RankMode::Exact,
        (false, true) => RankMode::Semantic,
        (false, false) => RankMode::Hybrid,
    };
    let filtered = ["source", "after", "before"]
        .iter()
        .any(|name| options.flag(name).is_some());
    let sort = options.flag("sort");
    let k = if sort.is_some() {
        if mode == RankMode::Exact {
            FILTERED_CANDIDATES
        } else {
            (offset + limit).max(FIND_SORT_POOL)
        }
    } else if filtered {
        FILTERED_CANDIDATES
    } else {
        offset + limit
    };
    let filter = memory.filter_from(options)?;
    let excluded = options.excluded_ids();
    let RankedDocs {
        mut ids,
        lexical_truncated,
        dense_truncated,
        rrf_truncated,
    } = memory.ranked(&query, k, mode, filter, &excluded)?;
    let relevance_capped = sort.is_some() && mode != RankMode::Exact && ids.len() >= k;
    apply_sort_flag(&mut ids, sort, |id| memory.index.source_date_ms(id))?;
    let query_terms = lexical_terms(&query);
    let body = memory.list(&ids, &query_terms, offset, limit)?;
    let mut prefix = sort_cap_note(
        sort,
        ids.len(),
        lexical_truncated,
        dense_truncated,
        rrf_truncated || relevance_capped,
    )
    .unwrap_or_default();
    if let Some(count_note) = find_match_count_note(memory, &query_terms, filter, offset + limit)? {
        prefix.push_str(&count_note);
    }
    Ok(format!("{prefix}{body}"))
}

fn find_match_count_note(
    memory: &Memory,
    query_terms: &[String],
    filter: SourceFilter<'_>,
    shown_end: usize,
) -> ZResult<Option<String>> {
    let mut rare = excerpt_query_terms(query_terms, Some(&memory.index))
        .into_iter()
        .filter_map(|term| {
            let df = memory.index.document_frequency(term);
            (df > 0).then_some((df, term))
        })
        .collect::<Vec<_>>();
    if rare.is_empty() {
        return Ok(None);
    }
    rare.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    rare.truncate(4);
    let terms = rare
        .iter()
        .map(|(_, term)| (*term).to_string())
        .collect::<Vec<_>>();
    let total = memory.index.count_matching_all_terms(&terms, filter)?;
    if total <= shown_end {
        return Ok(None);
    }
    Ok(Some(format!(
        "Note: {total} documents in scope contain all query terms ({}); use --offset/--limit or --after/--before to inspect more.\n",
        terms.join(", ")
    )))
}

pub(crate) struct RankedDocs {
    pub(crate) ids: Vec<String>,
    pub(crate) lexical_truncated: bool,
    pub(crate) dense_truncated: bool,
    pub(crate) rrf_truncated: bool,
}

pub(crate) fn sort_cap_note(
    sort: Option<&str>,
    candidate_count: usize,
    lexical_truncated: bool,
    dense_truncated: bool,
    rrf_truncated: bool,
) -> Option<String> {
    sort?;
    if dense_truncated {
        Some(format!(
            "Note: sorted only the top {candidate_count} relevance matches (vector retrieval cap reached before source/date filtering; use --exact with --source/--after/--before or finch list for complete chronological scans).\n"
        ))
    } else if lexical_truncated {
        Some(format!(
            "Note: sorted only the top {candidate_count} relevance matches (keyword cap reached); narrow with --source/--after/--before to include other matches.\n"
        ))
    } else if rrf_truncated {
        Some(format!(
            "Note: sorted only the top {candidate_count} relevance matches (hybrid fusion cap reached); narrow with --source/--after/--before to include other matches.\n"
        ))
    } else {
        None
    }
}

pub(crate) fn list(memory: &Memory, options: &Options) -> ZResult<String> {
    let dir_text = options.text();
    let prefix = if !dir_text.trim().is_empty() {
        Some(dir_text.trim())
    } else {
        options.flag("source")
    };
    let timeline = options.flag("timeline").is_some();
    let snippets = options.flag("snippets").is_some();
    let group = options.flag("group");
    if timeline && snippets {
        return Err(Status::invalid_argument(
            "pass either --snippets or --timeline, not both",
        ));
    }
    if group.is_some() && !timeline {
        return Err(Status::invalid_argument("--group requires --timeline"));
    }
    let (offset, limit) = (
        options.number("offset", 0)?,
        options.number("limit", if timeline { TIMELINE_LIMIT } else { LIST_LIMIT })?,
    );
    let filter = SourceFilter {
        directory_prefix: prefix,
        after_ms: options.date("after", false)?,
        before_ms: options.date("before", true)?,
    };
    let has_doc_flags = [
        "after", "before", "sort", "offset", "snippets", "timeline", "group",
    ]
    .iter()
    .any(|name| options.flag(name).is_some());
    let dirs = memory.index.list_directories(prefix);
    if (prefix.is_none() || dirs.len() > 1) && !has_doc_flags {
        return Ok(format_directory_listing(memory, prefix, &dirs, limit));
    }
    let matched = memory.index.sources_matching(filter);
    let total = matched.len();
    let sort = options
        .flag("sort")
        .or_else(|| timeline.then_some("oldest"));
    if let Some(group) = group {
        return crate::consolidate::format_grouped_timeline(
            memory, matched, group, sort, offset, limit,
        );
    }
    let page = select_sorted_page(matched, sort, offset, limit)?;
    format_list_page(memory, &page, total, offset, snippets, timeline)
}

fn format_list_page(
    memory: &Memory,
    page: &[&str],
    total: usize,
    offset: usize,
    snippets: bool,
    timeline: bool,
) -> ZResult<String> {
    let mut output = format!("{total} documents\n");
    if snippets {
        if total == 0 {
            output.push_str("no documents found\n");
            return Ok(output);
        }
        let shown: Vec<String> = page.iter().map(|id| (*id).to_string()).collect();
        let texts = memory.texts(&shown)?;
        for (n, id) in shown.iter().enumerate() {
            let line = texts
                .get(id)
                .map_or("", |text| best_line(text, &[], Some(&memory.index)));
            output.push_str(&format!(
                "{:>3}. {}\n       {}\n",
                offset + n + 1,
                memory.heading(id),
                clip(line, 220)
            ));
        }
    } else {
        for (n, id) in page.iter().enumerate() {
            output.push_str(&format!("{:>3}. {}\n", offset + n + 1, memory.heading(id)));
            if timeline {
                if let Some(summary) = memory
                    .index
                    .source_info(id)
                    .map(|info| info.summary)
                    .filter(|s| !s.is_empty())
                {
                    output.push_str(&format!("       {summary}\n"));
                }
            }
        }
    }
    let rest = total.saturating_sub(offset + page.len());
    if rest > 0 {
        let hint = if timeline {
            " (or --group day|week|month to zoom out)"
        } else {
            ""
        };
        output.push_str(&format!(
            "... {rest} more: add --offset {}{hint}\n",
            offset + page.len()
        ));
    }
    Ok(output)
}

fn select_sorted_page<'a>(
    mut matched: Vec<(&'a str, Option<i64>)>,
    sort: Option<&str>,
    offset: usize,
    limit: usize,
) -> ZResult<Vec<&'a str>> {
    let Some(oldest_first) = parse_sort_oldest_first(sort)? else {
        return Ok(matched
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|(id, _)| id)
            .collect());
    };
    let take_n = offset.saturating_add(limit).min(matched.len());
    if offset >= take_n {
        return Ok(Vec::new());
    }
    let cmp = |a: &(&str, Option<i64>), b: &(&str, Option<i64>)| {
        cmp_dated_ids(a.1, a.0, b.1, b.0, oldest_first)
    };
    if take_n < matched.len() {
        matched.select_nth_unstable_by(take_n - 1, cmp);
    }
    matched[..take_n].sort_unstable_by(cmp);
    Ok(matched[offset..take_n].iter().map(|(id, _)| *id).collect())
}

fn format_directory_listing(
    memory: &Memory,
    prefix: Option<&str>,
    dirs: &BTreeMap<String, usize>,
    limit: usize,
) -> String {
    let mut output = format!(
        "{} folders matching {}:\n",
        dirs.len(),
        prefix.unwrap_or("*")
    );
    for (dir, count) in dirs.iter().take(40) {
        output.push_str(&format!("  {dir}  ({count} documents)\n"));
    }
    if dirs.len() > 40 {
        output.push_str(&format!("... {} more folders\n", dirs.len() - 40));
    }
    let direct = prefix
        .map(|dir| memory.index.sources_in_directory(dir.trim_end_matches('/')))
        .unwrap_or_default();
    if !direct.is_empty() {
        output.push_str(&format!(
            "\n{} documents directly in folder:\n",
            direct.len()
        ));
        for (n, id) in direct.iter().take(limit).enumerate() {
            output.push_str(&format!("{:>3}. {}\n", n + 1, memory.heading(id)));
        }
    }
    output
}

pub(crate) fn show(memory: &Memory, options: &Options) -> ZResult<String> {
    let joined = options.text();
    if options.words.len() <= 1 || memory.index.contains_source(&joined) {
        let text = memory.text(&joined)?;
        return render_show_document(memory, &joined, &text, options);
    }
    let mut seen = BTreeSet::new();
    let ids = options
        .words
        .iter()
        .map(|w| w.trim())
        .filter(|w| !w.is_empty() && seen.insert((*w).to_string()))
        .take(20)
        .map(str::to_string)
        .collect::<Vec<_>>();
    let texts = memory.source_texts(&ids)?.texts;
    let mut blocks = Vec::new();
    let mut found = 0usize;
    for id in &ids {
        if let Some(text) = texts.get(id) {
            found += 1;
            blocks.push(render_show_document(memory, id, text, options)?);
        } else {
            blocks.push(format!("# {id}\n(document not found)\n"));
        }
    }
    if found == 0 {
        return Err(Status::not_found(format!("no document {}", ids.join(", "))));
    }
    Ok(blocks.join("\n"))
}

fn render_show_document(
    memory: &Memory,
    id: &str,
    text: &str,
    options: &Options,
) -> ZResult<String> {
    let lines = text.lines().collect::<Vec<_>>();
    let mut output = format!("# {}\n", memory.heading(id));
    let meta = memory
        .index
        .source_info(id)
        .map(|info| info.metadata)
        .unwrap_or("");
    if !meta.is_empty() {
        output.push_str(meta);
        output.push('\n');
    }
    output.push_str(&format!("{} lines\n\n", lines.len()));
    if let Some(term) = options.flag("grep") {
        output.push_str(&matching_paragraphs(&lines, term)?);
        return Ok(output);
    }
    let (first, last) = match options.flag("lines") {
        Some(range) => parse_range(range)?,
        None => (1, SHOW_LINES),
    };
    let start = first.saturating_sub(1).min(lines.len());
    let end = last.min(lines.len()).max(start);
    output.push_str(&lines[start..end].join("\n"));
    output.push('\n');
    if end < lines.len() {
        output.push_str(&format!(
            "\n... lines {first}-{end} of {}: add --lines {}-{}\n",
            lines.len(),
            end + 1,
            end + SHOW_LINES
        ));
    }
    if options.flag("lines").is_none() {
        let mut inline_links = resolve_references(&memory.index, id, meta, text, 8, true)?;
        if inline_links.len() < 8 {
            let mut exclude = inline_links
                .iter()
                .map(|(target, _)| target.clone())
                .collect::<BTreeSet<_>>();
            exclude.insert(id.to_string());
            let remaining = (8 - inline_links.len()).min(4);
            let strict_backlinks =
                resolve_backlinks_and_shared(&memory.index, id, remaining, &exclude, true)?;
            inline_links.extend(strict_backlinks);
        }
        if !inline_links.is_empty() {
            output.push_str("\nReferenced documents (run links for all):\n");
            for (target, via) in inline_links {
                output.push_str(&format!("  - {}  (via {via})\n", memory.heading(&target)));
            }
        }
    }
    Ok(output)
}

pub(crate) fn matching_paragraphs(lines: &[&str], term: &str) -> ZResult<String> {
    if let Ok(regex) = RegexBuilder::new(term).case_insensitive(true).build() {
        let matched = collect_matching_paragraphs(lines, &regex);
        if !matched.is_empty() {
            return Ok(matched);
        }
    }
    let literal = RegexBuilder::new(&regex::escape(term))
        .case_insensitive(true)
        .build()
        .map_err(|error| Status::invalid_argument(error.to_string()))?;
    let matched = collect_matching_paragraphs(lines, &literal);
    if !matched.is_empty() {
        return Ok(matched);
    }
    Ok(format!("no paragraph contains \"{term}\"\n"))
}

fn collect_matching_paragraphs(lines: &[&str], pattern: &Regex) -> String {
    let mut output = String::new();
    let mut paragraph = Vec::<(usize, &str)>::new();
    for (n, line) in lines.iter().chain(std::iter::once(&"")).enumerate() {
        if !line.trim().is_empty() {
            paragraph.push((n + 1, line));
            continue;
        }
        let hits = paragraph
            .iter()
            .enumerate()
            .filter(|(_, (_, text))| pattern.is_match(text))
            .map(|(k, _)| k)
            .collect::<Vec<_>>();
        if !hits.is_empty() {
            let keep = if paragraph.len() <= 15 {
                (0..paragraph.len()).collect::<BTreeSet<_>>()
            } else {
                hits.iter()
                    .flat_map(|k| k.saturating_sub(2)..(k + 3).min(paragraph.len()))
                    .collect()
            };
            for k in keep {
                output.push_str(&format!("{:>5}  {}\n", paragraph[k].0, paragraph[k].1));
            }
            output.push('\n');
        }
        paragraph.clear();
    }
    output
}

pub(crate) fn similar(memory: &Memory, options: &Options) -> ZResult<String> {
    let id = options.text();
    let text = memory.text(&id)?;
    let total = memory.index.source_count() as f64;
    let mut term_counts = BTreeMap::<String, usize>::new();
    for term in lexical_terms(&text) {
        *term_counts.entry(term).or_insert(0) += 1;
    }
    let mut weighted = term_counts
        .into_iter()
        .filter_map(|(term, count)| {
            let df = memory.index.document_frequency(&term) as f64;
            (df > 1.0 && df < total / 20.0)
                .then(|| ((1.0 + (count as f64).ln()) * (total / df).ln(), term))
        })
        .collect::<Vec<_>>();
    weighted.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut terms = weighted
        .into_iter()
        .take(SIMILAR_TERMS)
        .map(|(_, term)| term)
        .collect::<Vec<_>>();
    if let Some(info) = memory.index.source_info(&id) {
        terms.extend(lexical_terms(info.title));
    }
    let limit = options.number("limit", 15)?;
    let candidate_k = limit.max(50);
    let lexical_ids = memory
        .index
        .search(
            &terms.join(" "),
            candidate_k + 1,
            1.0,
            SourceFilter::default(),
        )?
        .into_iter()
        .map(|hit| hit.source_id)
        .filter(|other| *other != id)
        .take(candidate_k)
        .collect::<Vec<_>>();
    let dense_ids = similar_dense_ids(memory, &id, candidate_k)?;
    let ids = if dense_ids.is_empty() {
        lexical_ids.into_iter().take(limit).collect()
    } else {
        crate::context::fuse_source_rankings(&[&dense_ids, &lexical_ids], limit)
    };
    Ok(format!(
        "documents like {}:\n{}",
        memory.heading(&id),
        memory.list(&ids, &terms, 0, limit)?
    ))
}

fn similar_dense_ids(memory: &Memory, id: &str, limit: usize) -> ZResult<Vec<String>> {
    let Some(spans) = memory.index.span_ids_for_source(id) else {
        return Ok(Vec::new());
    };
    let store = memory.store()?;
    let mut vectors = Vec::new();
    for span_id in spans.iter().take(3) {
        if let Some(vec) = store.span_embedding(&memory.settings.scope, span_id, None)? {
            vectors.push(vec);
        }
    }
    let Some(embedding) = mean_unit_vector(&vectors) else {
        return Ok(Vec::new());
    };
    let hits = store
        .query_spans(
            &memory.settings.scope,
            embedding,
            (limit * 4).max(200),
            None,
            None,
        )?
        .hits;
    Ok(unique_source_ids(&hits, Some(id))
        .into_iter()
        .take(limit)
        .collect())
}

pub(crate) fn mean_unit_vector(vectors: &[Vec<f32>]) -> Option<Vec<f32>> {
    let dim = vectors.first()?.len();
    if dim == 0 {
        return None;
    }
    let mut sum = vec![0.0f32; dim];
    for vec in vectors {
        if vec.len() == dim {
            for (dst, src) in sum.iter_mut().zip(vec.iter()) {
                *dst += *src;
            }
        }
    }
    let norm = sum.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut sum {
            *v /= norm;
        }
    }
    Some(sum)
}

pub(crate) fn unique_source_ids(hits: &[SpanSearchHit], exclude: Option<&str>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut ids = Vec::new();
    for hit in hits {
        let source_id = hit.span.source_id.as_str();
        if exclude == Some(source_id) {
            continue;
        }
        if seen.insert(source_id) {
            ids.push(source_id.to_string());
        }
    }
    ids
}

pub(crate) fn grep(memory: &Memory, options: &Options) -> ZResult<String> {
    let pattern = options.text();
    if pattern.is_empty() {
        return Err(Status::invalid_argument("finch grep needs a pattern"));
    }
    let regex = RegexBuilder::new(&pattern)
        .case_insensitive(true)
        .build()
        .map_err(|error| Status::invalid_argument(error.to_string()))?;
    let filter = memory.filter_from(options)?;
    let scan = grep_candidates(memory, &pattern, filter)?;
    let SourceTexts {
        texts,
        incomplete_sources: missing,
    } = memory.source_texts(&scan.candidates)?;
    let mut matches = scan
        .candidates
        .iter()
        .enumerate()
        .filter_map(|(rank, id)| {
            let text = texts.get(id)?;
            let lines = text.lines().filter(|line| regex.is_match(line));
            let count = lines.clone().count();
            let first = lines.map(str::trim).next()?;
            Some((count, rank, id, first))
        })
        .collect::<Vec<_>>();
    matches.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let count_only = options.flag("count").is_some();
    let total_lines: usize = matches.iter().map(|(count, ..)| *count).sum();
    let mut output = grep_count_header(
        matches.len(),
        texts.len(),
        scan.scanned_label,
        scan.scope_total,
        scan.full_scan,
        missing,
    );
    if count_only {
        output.push_str(&format!("Total matching lines: {total_lines}\n"));
    }
    if matches.len() > 1 || (count_only && !matches.is_empty()) {
        let matched_ids = matches
            .iter()
            .map(|(_, _, id, _)| id.as_str())
            .collect::<Vec<_>>();
        if let Some(line) = folder_breakdown(memory, &matched_ids, count_only) {
            output.push_str(&line);
        }
    }
    if count_only {
        return Ok(output);
    }
    let (offset, limit) = (
        options.number("offset", 0)?,
        options.number("limit", GREP_LIMIT)?,
    );
    let shown = matches.iter().skip(offset).take(limit).collect::<Vec<_>>();
    for (count, _, id, first) in &shown {
        output.push_str(&format!(
            "{count:>4}x {}\n       {}\n",
            memory.heading(id),
            clip(first, 220)
        ));
    }
    let rest = matches.len().saturating_sub(offset + shown.len());
    if rest > 0 {
        output.push_str(&format!(
            "... {rest} more: add --offset {} or narrow with --source\n",
            offset + shown.len()
        ));
    }
    Ok(output)
}

pub(crate) struct GrepScan {
    candidates: Vec<String>,
    scanned_label: &'static str,
    scope_total: usize,
    full_scan: bool,
}

pub(crate) fn grep_count_header(
    matched: usize,
    loaded: usize,
    scanned_label: &str,
    scope_total: usize,
    full_scan: bool,
    missing: usize,
) -> String {
    if missing > 0 {
        return format!(
            "{matched} documents match, among {loaded} {scanned_label} ({missing} candidate documents failed to load; count is incomplete)\n"
        );
    }
    if full_scan {
        return format!(
            "{matched} documents match, among {loaded} {scanned_label} (exhaustive across all {scope_total} documents in scope)\n"
        );
    }
    if loaded >= GREP_CANDIDATES {
        format!(
            "{matched} documents match, among {loaded} {scanned_label} (out of {scope_total} in scope; keyword-prefiltered cap reached; narrow with --source/--after/--before for an exhaustive scan)\n"
        )
    } else {
        format!(
            "{matched} documents match, among {loaded} {scanned_label} (out of {scope_total} in scope; keyword-prefiltered, not a full regex scan; narrow with --source/--after/--before for an exhaustive scan)\n"
        )
    }
}

fn grep_candidates(memory: &Memory, pattern: &str, filter: SourceFilter<'_>) -> ZResult<GrepScan> {
    let unrestricted = filter.directory_prefix.is_none()
        && filter.after_ms.is_none()
        && filter.before_ms.is_none();
    let (total, bounded) = if unrestricted && memory.index.source_count() > GREP_CANDIDATES {
        (memory.index.source_count(), Vec::new())
    } else {
        let matched = memory.index.sources_matching(filter);
        let total = matched.len();
        let bounded = if total <= GREP_CANDIDATES {
            matched.into_iter().map(|(id, _)| id.to_string()).collect()
        } else {
            Vec::new()
        };
        (total, bounded)
    };
    if total <= GREP_CANDIDATES {
        let scanned_label = if filter.directory_prefix.is_some() {
            "documents in folder"
        } else {
            "documents"
        };
        return Ok(GrepScan {
            candidates: bounded,
            scanned_label,
            scope_total: total,
            full_scan: true,
        });
    }
    let words = grep_lexical_terms(pattern);
    if words.is_empty() {
        return Err(Status::invalid_argument(
            "finch grep needs a word in the pattern (or narrow scope below 5000 documents)",
        ));
    }
    let ids = memory
        .index
        .sources_matching_term_substrings(&words, GREP_CANDIDATES, filter)?;
    Ok(GrepScan {
        candidates: ids,
        scanned_label: "best keyword matches",
        scope_total: total,
        full_scan: false,
    })
}

fn folder_breakdown(memory: &Memory, ids: &[&str], show_all: bool) -> Option<String> {
    let mut by_dir = BTreeMap::<&str, usize>::new();
    for id in ids {
        let dir = memory.index.directory_of(id).unwrap_or("");
        if !dir.is_empty() {
            *by_dir.entry(dir).or_insert(0) += 1;
        }
    }
    if (!show_all && by_dir.len() <= 1) || by_dir.is_empty() {
        return None;
    }
    let mut ranked = by_dir.into_iter().collect::<Vec<_>>();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let limit = if show_all { ranked.len() } else { 10 };
    let summary = ranked
        .into_iter()
        .take(limit)
        .map(|(dir, count)| format!("{dir} ({count})"))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!("By folder: {summary}\n"))
}

pub(crate) fn parse_sort_oldest_first(sort: Option<&str>) -> ZResult<Option<bool>> {
    match sort {
        None => Ok(None),
        Some("date") => Ok(Some(false)),
        Some("oldest") => Ok(Some(true)),
        Some(other) => Err(Status::invalid_argument(format!(
            "unsupported --sort '{other}' (expected 'date' or 'oldest')"
        ))),
    }
}

pub(crate) fn apply_sort_flag(
    ids: &mut [String],
    sort: Option<&str>,
    date_of: impl Fn(&str) -> Option<i64>,
) -> ZResult<()> {
    if let Some(oldest_first) = parse_sort_oldest_first(sort)? {
        sort_by_date(ids, date_of, oldest_first);
    }
    Ok(())
}

fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let i_start = i;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            let j_start = j;
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let na = a[i_start..i].trim_start_matches('0');
            let nb = b[j_start..j].trim_start_matches('0');
            let ord = na.len().cmp(&nb.len()).then_with(|| na.cmp(nb));
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        } else {
            let ord = ab[i].cmp(&bb[j]);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
            i += 1;
            j += 1;
        }
    }
    (ab.len() - i).cmp(&(bb.len() - j)).then_with(|| a.cmp(b))
}

pub(crate) fn cmp_dated_ids(
    da: Option<i64>,
    a: &str,
    db: Option<i64>,
    b: &str,
    oldest_first: bool,
) -> std::cmp::Ordering {
    da.is_none().cmp(&db.is_none()).then_with(|| {
        if oldest_first {
            da.cmp(&db).then_with(|| natural_cmp(a, b))
        } else {
            db.cmp(&da).then_with(|| natural_cmp(b, a))
        }
    })
}

pub(crate) fn sort_by_date(
    ids: &mut [String],
    date_of: impl Fn(&str) -> Option<i64>,
    oldest_first: bool,
) {
    ids.sort_by(|a, b| cmp_dated_ids(date_of(a), a, date_of(b), b, oldest_first));
}

pub(crate) fn grep_lexical_terms(pattern: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(pattern.len());
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => match chars.next() {
                Some('b' | 'B' | 'd' | 'D' | 's' | 'S' | 'w' | 'W' | 'n' | 'r' | 't') => {
                    cleaned.push(' ');
                }
                Some(other) if other.is_alphanumeric() => cleaned.push(other),
                Some(_) | None => cleaned.push(' '),
            },
            '(' if chars.peek() == Some(&'?') => {
                chars.next();
                while let Some(&next) = chars.peek() {
                    if matches!(next, 'a'..='z' | 'A'..='Z' | '-' | ':') {
                        chars.next();
                    } else {
                        break;
                    }
                }
                cleaned.push(' ');
            }
            '{' => {
                for next in chars.by_ref() {
                    if next == '}' {
                        break;
                    }
                }
                cleaned.push(' ');
            }
            '[' => {
                let mut class = Vec::new();
                let mut has_escape = false;
                while let Some(next) = chars.next() {
                    if next == '\\' {
                        let _ = chars.next();
                        has_escape = true;
                        continue;
                    }
                    if next == ']' {
                        break;
                    }
                    class.push(next);
                }
                if !has_escape
                    && class.len() == 2
                    && class[0].is_alphabetic()
                    && class[0].eq_ignore_ascii_case(&class[1])
                {
                    cleaned.push(class[0].to_ascii_lowercase());
                } else {
                    cleaned.push(' ');
                }
            }
            c if c.is_alphanumeric() => cleaned.push(c),
            _ => cleaned.push(' '),
        }
    }
    lexical_terms(&cleaned)
}

pub(crate) fn check(memory: &Memory, options: &Options) -> ZResult<String> {
    let Some((id, quoted)) = options.words.split_first() else {
        return Err(Status::invalid_argument("usage: finch check ID \"TEXT\""));
    };
    let wanted = quoted.join(" ");
    let wanted = wanted.trim().trim_matches(['"', '\'']);
    if wanted.is_empty() {
        return Err(Status::invalid_argument("usage: finch check ID \"TEXT\""));
    }
    let text = memory.text(id)?;
    let lower = wanted.to_lowercase();
    let hits = text
        .lines()
        .enumerate()
        .filter(|(_, line)| line.to_lowercase().contains(&lower))
        .collect::<Vec<_>>();
    if !hits.is_empty() {
        let mut output = format!("FOUND in {id} ({} lines):\n", hits.len());
        for (n, line) in hits.iter().take(5) {
            output.push_str(&format!("{:>5}  {}\n", n + 1, clip(line.trim(), 300)));
        }
        return Ok(output);
    }
    let terms = lexical_terms(wanted).into_iter().collect::<BTreeSet<_>>();
    let mut near = text
        .lines()
        .enumerate()
        .map(|(n, line)| {
            let shared = lexical_terms(line)
                .into_iter()
                .collect::<BTreeSet<_>>()
                .intersection(&terms)
                .count();
            (shared, n, line)
        })
        .filter(|(shared, _, _)| *shared > 0)
        .collect::<Vec<_>>();
    near.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut output = format!("NOT FOUND in {id}: \"{wanted}\". Closest lines:\n");
    for (_, n, line) in near.iter().take(3) {
        output.push_str(&format!("{:>5}  {}\n", n + 1, clip(line.trim(), 300)));
    }
    Ok(output)
}

pub(crate) fn best_line<'a>(
    text: &'a str,
    terms: &[String],
    index: Option<&SourceLexicalIndex>,
) -> &'a str {
    let wanted = excerpt_query_terms(terms, index);
    let first = text.lines().map(str::trim).find(|line| !line.is_empty());
    let mut best = (first.unwrap_or(""), 0.0_f64, usize::MAX);
    let total_docs = index.map_or(1.0, |idx| idx.source_count().max(1) as f64);
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let matched = lexical_terms(trimmed)
            .into_iter()
            .filter(|term| wanted.contains(term.as_str()))
            .collect::<BTreeSet<_>>();
        let score: f64 = match index {
            Some(idx) => matched
                .iter()
                .map(|term| {
                    let df = idx.document_frequency(term) as f64;
                    ((total_docs - df + 0.5).max(0.5) / (df + 0.5) + 1.0).ln()
                })
                .sum(),
            None => matched.len() as f64,
        };
        let len = trimmed.chars().count();
        if score > best.1 + 1e-9 || ((score - best.1).abs() <= 1e-9 && score > 0.0 && len < best.2)
        {
            best = (trimmed, score, len);
        }
    }
    best.0
}

pub(crate) fn clip(text: &str, max_chars: usize) -> &str {
    text.char_indices()
        .nth(max_chars)
        .map_or(text, |(end, _)| &text[..end])
}

fn parse_range(range: &str) -> ZResult<(usize, usize)> {
    let parsed = range
        .split_once('-')
        .and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)));
    match parsed {
        Some((first, last)) if first >= 1 && last >= first => Ok((first, last)),
        _ => Err(Status::invalid_argument(
            "--lines needs a range such as 1-300",
        )),
    }
}
