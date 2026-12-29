use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

fn run_indexed_jobs_concurrently<T, F>(
    job_count: usize,
    worker_count: usize,
    run_job: F,
) -> ZResult<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> ZResult<T> + Sync,
{
    if job_count == 0 {
        return Ok(Vec::new());
    }
    let worker_count = worker_count.max(1).min(job_count);
    if worker_count == 1 {
        return (0..job_count).map(run_job).collect();
    }

    let next = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            let sender = sender.clone();
            let next = &next;
            let cancelled = &cancelled;
            let run_job = &run_job;
            scope.spawn(move || loop {
                if cancelled.load(Ordering::Acquire) {
                    break;
                }
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= job_count || cancelled.load(Ordering::Acquire) {
                    break;
                }
                let result = run_job(index);
                if result.is_err() {
                    cancelled.store(true, Ordering::Release);
                }
                if sender.send((index, result)).is_err() || cancelled.load(Ordering::Acquire) {
                    break;
                }
            });
        }
        drop(sender);

        let mut results = std::iter::repeat_with(|| None)
            .take(job_count)
            .collect::<Vec<_>>();
        let mut first_error = None;
        for (index, result) in receiver {
            match result {
                Ok(value) => results[index] = Some(value),
                Err(error) if first_error.is_none() => first_error = Some(error),
                Err(_) => {}
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        results
            .into_iter()
            .map(|result| {
                result.ok_or_else(|| Status::internal("memory stream worker returned no result"))
            })
            .collect()
    })
}

const INGEST_BATCH_DOCUMENTS: usize = 4_096;
const CORPUS_MANIFEST_VERSION: u32 = 2;
const LEXICAL_INDEX_MANIFEST_VERSION: u32 = 5;
const QUERY_WORKERS: usize = 8;

fn hybrid_retrieval_options(config: &BenchmarkRunConfig) -> HybridSourceDiverseOptions {
    HybridSourceDiverseOptions {
        candidate_k: config.scan_limit,
        lexical_source_k: config.scan_limit,
        max_sources: config.k,

        max_spans_per_source: 1,
        neighbor_radius: 0,
        lexical_max_df_ratio: 1.0,
        expansion_weight: 1.0,
        supplemental_sources: config.k,
        supplemental_spans_per_source: 1,
        supplemental_candidate_k: config.scan_limit,
    }
}
const CORPUS_SEGMENT_BUFFER_BYTES: u32 = 2 * 1024 * 1024 * 1024;
const CORPUS_HNSW_M: usize = 16;
const CORPUS_HNSW_EF_CONSTRUCTION: usize = 100;
const CORPUS_INDEX_SEGMENT_CONCURRENCY: usize = 3;

#[derive(Deserialize, Serialize)]
struct EnterpriseRagCorpusManifest {
    version: u32,
    embedding_dim: usize,
    hnsw_m: usize,
    hnsw_ef_construction: usize,
    max_buffer_size: u32,
    ingested_documents: usize,
    ingest: IngestCaseOutput,
}

#[derive(Deserialize)]
struct EnterpriseRagSearchBatchQuery {
    id: String,
    query: String,
}

struct EnterpriseRagToolSearchResult {
    source_id: String,
    directory: String,
    spans: Vec<EnterpriseRagToolSpan>,
}

struct EnterpriseRagToolSpan {
    memory_id: String,
    text: String,
}

struct EnterpriseRagSearchTools<'a> {
    store: &'a MemoryStore,
    lexical_index: &'a SourceLexicalIndex,
    embeddings: &'a EmbeddingLookup,
    scope: &'a MemoryScope,
}

#[derive(Clone, Copy)]
struct EnterpriseRagSearchLimits {
    scan_limit: usize,
    max_sources: usize,
    spans_per_source: usize,
}

pub fn run_enterpriserag_search_batch(
    run_dir: &Path,
    queries_path: &Path,
    output_path: &Path,
    max_sources: usize,
    spans_per_source: usize,
) -> ZResult<()> {
    if max_sources == 0 || spans_per_source == 0 {
        return Err(Status::invalid_argument(
            "search-batch source and span limits must be positive",
        ));
    }

    let config = enterpriserag_tool_config(run_dir, "search-batch")?;
    let embeddings = EmbeddingLookup::load(&config)?;
    let store =
        crate::util::open_memory_store(&config.work_dir.join("enterpriserag-vector-corpus"))?;
    let lexical_index =
        SourceLexicalIndex::open(&config.work_dir.join("enterpriserag-lexical-index"))?;
    let query_file = File::open(queries_path).map_err(Status::from)?;
    let queries = BufReader::new(query_file)
        .lines()
        .enumerate()
        .filter_map(|(line_index, line)| match line {
            Ok(line) if line.trim().is_empty() => None,
            line => Some((line_index, line)),
        })
        .map(|(line_index, line)| {
            let line = line.map_err(Status::from)?;
            serde_json::from_str::<EnterpriseRagSearchBatchQuery>(&line).map_err(|error| {
                Status::invalid_argument(format!(
                    "invalid search-batch query JSON at line {}: {error}",
                    line_index + 1
                ))
            })
        })
        .collect::<ZResult<Vec<_>>>()?;
    let scope = MemoryScope::new("memory");
    let tools = EnterpriseRagSearchTools {
        store: &store,
        lexical_index: &lexical_index,
        embeddings: &embeddings,
        scope: &scope,
    };
    let limits = EnterpriseRagSearchLimits {
        scan_limit: config.scan_limit,
        max_sources,
        spans_per_source,
    };

    let rows = run_indexed_jobs_concurrently(queries.len(), QUERY_WORKERS, |query_index| {
        let query = &queries[query_index];
        let results = search_enterpriserag_sources(&tools, &query.query, limits)?
            .into_iter()
            .map(search_result_json)
            .collect::<Vec<_>>();
        Ok(json!({
            "id": query.id,
            "results": results,
        }))
    })?;

    let mut writer = BufWriter::new(File::create(output_path).map_err(Status::from)?);
    for row in rows {
        serde_json::to_writer(&mut writer, &row)
            .map_err(|error| Status::internal(error.to_string()))?;
        writer.write_all(b"\n").map_err(Status::from)?;
    }
    writer.flush().map_err(Status::from)
}

fn search_result_json(result: EnterpriseRagToolSearchResult) -> Value {
    json!({
        "source_id": result.source_id,
        "spans": result.spans.into_iter().map(|span| {
            json!({
                "memory_id": span.memory_id,
                "text": span.text,
            })
        }).collect::<Vec<_>>(),
    })
}

pub fn run_enterpriserag_search_one(
    run_dir: &Path,
    query: &str,
    max_sources: usize,
    spans_per_source: usize,
) -> ZResult<String> {
    if max_sources == 0 || spans_per_source == 0 {
        return Err(Status::invalid_argument(
            "search-one source and span limits must be positive",
        ));
    }
    let config = enterpriserag_tool_config(run_dir, "search-one")?;
    let embeddings = EmbeddingLookup::load(&config)?;
    let store =
        crate::util::open_memory_store(&config.work_dir.join("enterpriserag-vector-corpus"))?;
    let lexical_index =
        SourceLexicalIndex::open(&config.work_dir.join("enterpriserag-lexical-index"))?;
    let results = search_enterpriserag_sources(
        &EnterpriseRagSearchTools {
            store: &store,
            lexical_index: &lexical_index,
            embeddings: &embeddings,
            scope: &MemoryScope::new("memory"),
        },
        query,
        EnterpriseRagSearchLimits {
            scan_limit: config.scan_limit,
            max_sources,
            spans_per_source,
        },
    )?;
    if results.is_empty() {
        return Ok("No results.\n".to_string());
    }

    let mut output = String::new();
    for result in results {
        output.push_str(&format!(
            "## {} (directory: {})\n",
            result.source_id, result.directory
        ));
        for span in result.spans {
            output.push_str(&span.text);
            output.push('\n');
        }
        output.push('\n');
    }
    Ok(output)
}

pub fn run_enterpriserag_list_directory(
    run_dir: &Path,
    directory: &str,
    limit: usize,
) -> ZResult<String> {
    if limit == 0 {
        return Err(Status::invalid_argument(
            "list-directory limit must be positive",
        ));
    }
    let config = enterpriserag_tool_config(run_dir, "list-directory")?;
    let store =
        crate::util::open_memory_store(&config.work_dir.join("enterpriserag-vector-corpus"))?;
    let lexical_index =
        SourceLexicalIndex::open(&config.work_dir.join("enterpriserag-lexical-index"))?;
    let selections = lexical_index
        .sources_in_directory(directory)
        .into_iter()
        .take(limit)
        .map(|source_id| SourceSpanSelection {
            source_id: source_id.to_string(),
            max_spans: 1,
        })
        .collect::<Vec<_>>();
    let hydrated = store.hydrate_selected_sources(
        &MemoryScope::new("memory"),
        &selections,
        &[],
        &lexical_index,
        None,
    )?;

    let mut output = String::new();
    for selection in selections {
        let snippet = hydrated
            .iter()
            .find(|hit| hit.span.source_id == selection.source_id)
            .and_then(|hit| hit.span.text.lines().next())
            .unwrap_or("")
            .trim()
            .chars()
            .take(120)
            .collect::<String>();
        output.push_str(&selection.source_id);
        output.push('\t');
        output.push_str(&snippet);
        output.push('\n');
    }
    Ok(output)
}

/// Prints one source's full text, rebuilt from its spans, cut at `max_chars`.
pub fn run_enterpriserag_open_document(
    run_dir: &Path,
    source_id: &str,
    max_chars: usize,
) -> ZResult<String> {
    let config = enterpriserag_tool_config(run_dir, "open-document")?;
    let store =
        crate::util::open_memory_store(&config.work_dir.join("enterpriserag-vector-corpus"))?;
    let lexical_index =
        SourceLexicalIndex::open(&config.work_dir.join("enterpriserag-lexical-index"))?;
    let Some(directory) = lexical_index.directory_of(source_id) else {
        return Ok(format!("No document {source_id}.\n"));
    };
    let text = enterpriserag_source_text(&store, &lexical_index, source_id)?;
    let shown = text.chars().take(max_chars).collect::<String>();
    let cut = if shown.len() < text.len() {
        format!(
            "\n[cut at {max_chars} of {} characters]\n",
            text.chars().count()
        )
    } else {
        String::new()
    };
    Ok(format!(
        "## {source_id} (directory: {directory})\n{shown}\n{cut}"
    ))
}

/// Prints the lines that contain `pattern`, ignoring case, from the keyword index's best sources.
pub fn run_enterpriserag_grep(
    run_dir: &Path,
    pattern: &str,
    max_sources: usize,
) -> ZResult<String> {
    let needle = pattern.trim().to_lowercase();
    if needle.is_empty() || max_sources == 0 {
        return Err(Status::invalid_argument(
            "grep needs a pattern and a positive source limit",
        ));
    }
    let config = enterpriserag_tool_config(run_dir, "grep")?;
    let store =
        crate::util::open_memory_store(&config.work_dir.join("enterpriserag-vector-corpus"))?;
    let lexical_index =
        SourceLexicalIndex::open(&config.work_dir.join("enterpriserag-lexical-index"))?;
    let mut output = String::new();
    let mut matched = 0;
    for hit in lexical_index.search(
        pattern,
        GREP_CANDIDATE_SOURCES,
        1.0,
        finch_memory::SourceFilter::default(),
    )? {
        let text = enterpriserag_source_text(&store, &lexical_index, &hit.source_id)?;
        let lines = text
            .lines()
            .filter(|line| line.to_lowercase().contains(&needle))
            .take(GREP_LINES_PER_SOURCE)
            .map(|line| {
                line.trim()
                    .chars()
                    .take(GREP_LINE_CHARS)
                    .collect::<String>()
            })
            .collect::<Vec<_>>();
        if lines.is_empty() {
            continue;
        }
        let directory = lexical_index.directory_of(&hit.source_id).unwrap_or("");
        output.push_str(&format!("## {} (directory: {directory})\n", hit.source_id));
        for line in lines {
            output.push_str(&line);
            output.push('\n');
        }
        output.push('\n');
        matched += 1;
        if matched == max_sources {
            break;
        }
    }
    if matched == 0 {
        return Ok("No results.\n".to_string());
    }
    Ok(output)
}

const GREP_CANDIDATE_SOURCES: usize = 200;
const GREP_LINES_PER_SOURCE: usize = 3;
const GREP_LINE_CHARS: usize = 300;

fn enterpriserag_source_text(
    store: &MemoryStore,
    lexical_index: &SourceLexicalIndex,
    source_id: &str,
) -> ZResult<String> {
    let mut spans = store
        .hydrate_selected_sources(
            &MemoryScope::new("memory"),
            &[SourceSpanSelection {
                source_id: source_id.to_string(),
                max_spans: usize::MAX,
            }],
            &[],
            lexical_index,
            None,
        )?
        .into_iter()
        .map(|hit| hit.span)
        .filter(|span| span.source_id == source_id)
        .collect::<Vec<_>>();
    spans.sort_by_key(|span| span.span_index);
    Ok(join_overlapping_spans(spans.iter().map(|span| {
        (span.byte_start, span.byte_end, span.text.as_str())
    })))
}

/// Joins spans in order; neighbor spans overlap, and the byte offsets say how much is already written.
pub(crate) fn join_overlapping_spans<'a>(
    spans: impl IntoIterator<Item = (i64, i64, &'a str)>,
) -> String {
    let mut text = String::new();
    let mut written_to = 0i64;
    for (byte_start, byte_end, span_text) in spans {
        let skip = usize::try_from(written_to - byte_start).unwrap_or(0);
        text.push_str(span_text.get(skip..).unwrap_or(""));
        written_to = written_to.max(byte_end);
    }
    text
}

fn enterpriserag_tool_config(run_dir: &Path, command: &str) -> ZResult<BenchmarkRunConfig> {
    let config = config_from_run_dir(run_dir)?;
    if config.benchmark != BenchmarkKind::EnterpriseRag {
        return Err(Status::invalid_argument(format!(
            "{command} requires an EnterpriseRAG run directory"
        )));
    }
    Ok(config)
}

fn search_enterpriserag_sources(
    tools: &EnterpriseRagSearchTools<'_>,
    query: &str,
    limits: EnterpriseRagSearchLimits,
) -> ZResult<Vec<EnterpriseRagToolSearchResult>> {
    if query.trim().is_empty() {
        return Ok(Vec::new());
    }
    let EnterpriseRagSearchTools {
        store,
        lexical_index,
        embeddings,
        scope,
    } = *tools;
    let EnterpriseRagSearchLimits {
        scan_limit,
        max_sources,
        spans_per_source,
    } = limits;
    let lexical_hits = lexical_index.search(
        query,
        scan_limit,
        1.0,
        finch_memory::SourceFilter::default(),
    )?;
    let dense_hits = embeddings
        .embed(query)
        .ok()
        .map(|embedding| {
            store
                .query_spans(scope, embedding, scan_limit, None, None)
                .map(|r| r.hits)
        })
        .transpose()?
        .unwrap_or_default();
    let fused = rrf_fused_sources(&dense_hits, &lexical_hits, max_sources);
    let selections = fused
        .into_iter()
        .map(|(source_id, _)| SourceSpanSelection {
            source_id,
            max_spans: spans_per_source,
        })
        .collect::<Vec<_>>();
    let hydrated = store.search_selected_sources(
        scope,
        query,
        &selections,
        &dense_hits,
        lexical_index,
        None,
    )?;
    Ok(selections
        .into_iter()
        .map(|selection| {
            let directory = lexical_index
                .directory_of(&selection.source_id)
                .unwrap_or("")
                .to_string();
            let spans = hydrated
                .iter()
                .filter(|hit| hit.span.source_id == selection.source_id)
                .map(|hit| EnterpriseRagToolSpan {
                    memory_id: hit.span.id.clone(),
                    text: hit.span.text.clone(),
                })
                .collect();
            EnterpriseRagToolSearchResult {
                source_id: selection.source_id,
                directory,
                spans,
            }
        })
        .collect())
}

fn rrf_fused_sources(
    dense_hits: &[SpanSearchHit],
    lexical_hits: &[finch_memory::SourceLexicalHit],
    max_sources: usize,
) -> Vec<(String, f32)> {
    let mut dense_source_order = Vec::new();
    let mut seen_dense_sources = HashSet::new();
    for hit in dense_hits {
        if seen_dense_sources.insert(hit.span.source_id.clone()) {
            dense_source_order.push(hit.span.source_id.clone());
        }
    }

    const RRF_K: f32 = 60.0;
    let mut fused = HashMap::<String, f32>::new();
    for (rank, source_id) in dense_source_order.iter().enumerate() {
        *fused.entry(source_id.clone()).or_insert(0.0) += 1.0 / (RRF_K + rank as f32 + 1.0);
    }
    for (rank, hit) in lexical_hits.iter().enumerate() {
        *fused.entry(hit.source_id.clone()).or_insert(0.0) += 1.0 / (RRF_K + rank as f32 + 1.0);
    }
    let mut fused = fused.into_iter().collect::<Vec<_>>();
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    fused.truncate(max_sources);
    fused
}

pub(crate) fn run_enterpriserag_outputs(
    cases: &[BenchCase],
    config: &BenchmarkRunConfig,
    embeddings: &EmbeddingLookup,
) -> ZResult<Vec<BenchCaseOutput>> {
    let Some(first_case) = cases.first() else {
        return Ok(Vec::new());
    };
    if config.extractor_command.is_some() || config.state_selector_command.is_some() {
        return Err(Status::invalid_argument(
            "EnterpriseRAG static-corpus runs do not support extractor or state-selector commands",
        ));
    }

    let (store, ingest, ingest_ms) =
        open_enterpriserag_corpus(cases, first_case, config, embeddings)?;

    eprintln!("ensuring EnterpriseRAG HNSW indexes are complete");
    let index_started = Instant::now();
    store.ensure_span_hnsw_index(
        HnswIndexParams::new(MetricType::Cosine)
            .with_m(CORPUS_HNSW_M)
            .with_ef_construction(CORPUS_HNSW_EF_CONSTRUCTION)
            .with_build_concurrency(1),
        Some(CORPUS_INDEX_SEGMENT_CONCURRENCY),
    )?;
    eprintln!(
        "EnterpriseRAG HNSW indexes ready in {:.1}s",
        index_started.elapsed().as_secs_f64()
    );

    let lexical_index = ensure_enterpriserag_lexical_index(first_case, config)?;

    let run = EnterpriseRagQueryRun {
        query: CaseQueryContext {
            store: &store,
            config,
            embeddings,
            ingest: &ingest,
        },
        lexical_index: &lexical_index,
    };
    let total = cases.len();
    let completed = std::sync::atomic::AtomicUsize::new(0);
    let outputs = run_indexed_jobs_concurrently(total, QUERY_WORKERS, |index| {
        let output =
            run_enterpriserag_case(&run, &cases[index], if index == 0 { ingest_ms } else { 0 })?;
        let done = completed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if done == 1 || done.is_multiple_of(25) || done == total {
            eprintln!("querying EnterpriseRAG case {done}/{total}");
        }
        Ok(output)
    })?;
    drop(store);
    Ok(outputs)
}

fn open_enterpriserag_corpus(
    cases: &[BenchCase],
    first_case: &BenchCase,
    config: &BenchmarkRunConfig,
    embeddings: &EmbeddingLookup,
) -> ZResult<(MemoryStore, IngestCaseOutput, u128)> {
    let gold_document_ids = cases
        .iter()
        .flat_map(|case| case.gold_event_ids.iter().cloned())
        .collect::<HashSet<_>>();
    let store_dir = config.work_dir.join("enterpriserag-vector-corpus");
    let manifest_path = config
        .work_dir
        .join("enterpriserag-vector-corpus.complete.json");
    if let Some(manifest) = load_corpus_manifest(&manifest_path, embeddings.dim)? {
        eprintln!(
            "reusing EnterpriseRAG vector index with {} documents",
            manifest.ingested_documents
        );
        return Ok((
            crate::util::open_memory_store(&store_dir)?,
            manifest.ingest,
            0,
        ));
    }
    let _ = fs::remove_file(&manifest_path);
    let _ = fs::remove_dir_all(&store_dir);
    let store = crate::util::create_memory_store(&store_dir, embeddings.dim)?;
    let ingest_started = Instant::now();
    let (ingest, ingested_documents) =
        ingest_enterpriserag_documents(&store, first_case, config, embeddings, &gold_document_ids)?;
    store.ensure_span_hnsw_index(
        HnswIndexParams::new(MetricType::Cosine)
            .with_m(CORPUS_HNSW_M)
            .with_ef_construction(CORPUS_HNSW_EF_CONSTRUCTION),
        None,
    )?;
    let ingest_ms = ingest_started.elapsed().as_millis();
    write_corpus_manifest(
        &manifest_path,
        &EnterpriseRagCorpusManifest {
            version: CORPUS_MANIFEST_VERSION,
            embedding_dim: embeddings.dim,
            hnsw_m: CORPUS_HNSW_M,
            hnsw_ef_construction: CORPUS_HNSW_EF_CONSTRUCTION,
            max_buffer_size: CORPUS_SEGMENT_BUFFER_BYTES,
            ingested_documents,
            ingest: ingest.clone(),
        },
    )?;
    Ok((store, ingest, ingest_ms))
}

struct EnterpriseRagQueryRun<'a> {
    query: CaseQueryContext<'a>,
    lexical_index: &'a SourceLexicalIndex,
}

fn run_enterpriserag_case(
    run: &EnterpriseRagQueryRun<'_>,
    case: &BenchCase,
    ingest_ms: u128,
) -> ZResult<BenchCaseOutput> {
    let expansions = enterpriserag_expansions(run.query.config, run.query.embeddings, case)?;
    let query_embedding = run.query.embeddings.embed(&case.question)?;
    let final_hits = retrieve_enterpriserag_hits(run, case, &expansions, query_embedding)?;
    let (final_hits, mode_label) = rerank_enterpriserag_sources(run, case, final_hits)?;
    run_bench_case_query_output(
        &run.query,
        case,
        CaseQueryOptions {
            ingest_ms,
            include_lexical_modes: false,
            evidence_window: 0,
            primary_retrieval: PrimaryRetrieval::Precomputed {
                hits: &final_hits,
                label: mode_label,
            },
        },
        Vec::new(),
    )
}

fn enterpriserag_cache_key(prompt_version: &str, case: &BenchCase, request: &Value) -> String {
    format!(
        "{}_{}_{}_{:016x}",
        prompt_version,
        "enterpriserag",
        safe_id(&case.case_id),
        value_hash(request)
    )
}

fn enterpriserag_expansions(
    config: &BenchmarkRunConfig,
    embeddings: &EmbeddingLookup,
    case: &BenchCase,
) -> ZResult<Vec<ExpansionQuery>> {
    let expansion_queries = if config.query_expander_command.is_some() {
        let cache_dir = config.query_expander_cache_dir.as_deref().ok_or_else(|| {
            Status::invalid_argument(
                "query_expander_cache_dir is required when query_expander_command is set",
            )
        })?;
        let request = query_expander_request(case);
        let cache_key = enterpriserag_cache_key(QUERY_EXPANDER_PROMPT_VERSION, case, &request);
        let (response, _, _) = read_or_run_cached_command(
            cache_dir,
            &cache_key,
            "query-expander",
            QUERY_EXPANDER_PROMPT_VERSION,
            &request,
            config.query_expander_command.as_deref(),
            "query expander cache miss; pass --query-expander-command to fill cache",
        )?;
        parse_query_expander_response(&response, &case.question)
    } else {
        Vec::new()
    };
    Ok(expansion_queries
        .into_iter()
        .map(|text| ExpansionQuery {
            embedding: embeddings.cached_embedding(&text),
            text,
        })
        .collect::<Vec<_>>())
}

fn enterpriserag_hybrid_hits(
    run: &EnterpriseRagQueryRun<'_>,
    case: &BenchCase,
    query_embedding: Vec<f32>,
    expansions: &[ExpansionQuery],
    supplemental_queries: &[ExpansionQuery],
) -> ZResult<Vec<SpanSearchHit>> {
    run.query.store.query_hybrid_source_diverse_spans(
        &scope_for_case(case),
        HybridSourceDiverseQuery {
            query_embedding,
            query_text: &case.question,
            expansions,
            supplemental_queries,
            index: run.lexical_index,
            at_ms: case.question_time_ms,
        },
        hybrid_retrieval_options(run.query.config),
    )
}

fn retrieve_enterpriserag_hits(
    run: &EnterpriseRagQueryRun<'_>,
    case: &BenchCase,
    expansions: &[ExpansionQuery],
    query_embedding: Vec<f32>,
) -> ZResult<Vec<SpanSearchHit>> {
    let config = run.query.config;
    if config.retrieval_gap_command.is_none() {
        return enterpriserag_hybrid_hits(run, case, query_embedding, expansions, &[]);
    }
    let cache_dir = config.retrieval_gap_cache_dir.as_deref().ok_or_else(|| {
        Status::invalid_argument(
            "retrieval_gap_cache_dir is required when retrieval_gap_command is set",
        )
    })?;
    let current_hits =
        enterpriserag_hybrid_hits(run, case, query_embedding.clone(), expansions, &[])?;
    let titles = source_titles(
        run.query.store,
        &scope_for_case(case),
        run.lexical_index,
        &current_hits,
        case.question_time_ms,
    )?;
    let request = retrieval_gap_request(case, &current_hits, &titles, 1);
    let cache_key = enterpriserag_cache_key(RETRIEVAL_GAP_PROMPT_VERSION, case, &request);
    let (response, _, _) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "retrieval-gap",
        RETRIEVAL_GAP_PROMPT_VERSION,
        &request,
        config.retrieval_gap_command.as_deref(),
        "retrieval gap cache miss; pass --retrieval-gap-command to fill cache",
    )?;
    let mut supplemental_queries = Vec::new();
    let mut seen_gap_queries = HashSet::from([case.question.trim().to_lowercase()]);
    for text in parse_search_query_response(&response, &case.question) {
        if !seen_gap_queries.insert(text.to_lowercase()) {
            continue;
        }
        supplemental_queries.push(ExpansionQuery {
            embedding: run.query.embeddings.cached_embedding(&text),
            text,
        });
    }
    if supplemental_queries.is_empty() {
        return Ok(current_hits);
    }
    enterpriserag_hybrid_hits(
        run,
        case,
        query_embedding,
        expansions,
        &supplemental_queries,
    )
}

fn hydrate_ranked_sources(
    run: &EnterpriseRagQueryRun<'_>,
    case: &BenchCase,
    selections: &[SourceSpanSelection],
    prior_hits: &[SpanSearchHit],
) -> ZResult<Vec<SpanSearchHit>> {
    let source_rank = selections
        .iter()
        .enumerate()
        .map(|(rank, selection)| (selection.source_id.as_str(), rank))
        .collect::<HashMap<_, _>>();
    let mut hydrated = run.query.store.hydrate_selected_sources(
        &scope_for_case(case),
        selections,
        prior_hits,
        run.lexical_index,
        case.question_time_ms,
    )?;
    hydrated.sort_by_key(|hit| source_rank[hit.span.source_id.as_str()]);
    Ok(hydrated)
}

fn ranked_source_selections(hits: &[SpanSearchHit]) -> Vec<SourceSpanSelection> {
    let mut seen_sources = HashSet::new();
    let source_ids = hits
        .iter()
        .filter(|hit| seen_sources.insert(hit.span.source_id.clone()))
        .map(|hit| hit.span.source_id.clone())
        .collect::<Vec<_>>();
    source_selections(source_ids)
}

fn rerank_enterpriserag_sources(
    run: &EnterpriseRagQueryRun<'_>,
    case: &BenchCase,
    final_hits: Vec<SpanSearchHit>,
) -> ZResult<(Vec<SpanSearchHit>, &'static str)> {
    let config = run.query.config;
    if config.source_rerank_command.is_none() {
        let selections = ranked_source_selections(&final_hits);
        let hydrated = hydrate_ranked_sources(run, case, &selections, &final_hits)?;
        return Ok((hydrated, "hybrid_source"));
    }
    let cache_dir = config.source_rerank_cache_dir.as_deref().ok_or_else(|| {
        Status::invalid_argument(
            "source_rerank_cache_dir is required when source_rerank_command is set",
        )
    })?;
    let titles = source_titles(
        run.query.store,
        &scope_for_case(case),
        run.lexical_index,
        &final_hits,
        case.question_time_ms,
    )?;
    let request = source_rerank_request(case, &final_hits, &titles);
    let cache_key = enterpriserag_cache_key(SOURCE_RERANK_PROMPT_VERSION, case, &request);
    let (response, _, _) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "source-rerank",
        SOURCE_RERANK_PROMPT_VERSION,
        &request,
        config.source_rerank_command.as_deref(),
        "source rerank cache miss; pass --source-rerank-command to fill cache",
    )?;
    let Some(selections) = source_rerank_selections(&response, &final_hits) else {
        let selections = ranked_source_selections(&final_hits);
        let hydrated = hydrate_ranked_sources(run, case, &selections, &final_hits)?;
        return Ok((hydrated, "hybrid_source"));
    };
    let hydrated = hydrate_ranked_sources(run, case, &selections, &final_hits)?;
    Ok((hydrated, "hybrid_rerank_prune"))
}

pub(crate) fn query_expander_request(case: &BenchCase) -> Value {
    json!({
        "purpose": "query-expansion",
        "question": case.question,
        "max_queries": 4,
    })
}

fn parse_query_expander_response(response: &Value, question: &str) -> Vec<String> {
    parse_search_query_response(response, question)
}

pub(crate) fn retrieval_gap_request(
    case: &BenchCase,
    hits: &[SpanSearchHit],
    titles: &HashMap<String, String>,
    round: usize,
) -> Value {
    json!({
        "purpose": "retrieval-gap-analysis",
        "question": case.question,
        "retrieved": source_digests(hits, titles),
        "max_queries": 4,
        "round": round,
    })
}

/// Title line of each source: the first non-empty line of its first span.
fn source_titles(
    store: &MemoryStore,
    scope: &MemoryScope,
    index: &SourceLexicalIndex,
    hits: &[SpanSearchHit],
    at_ms: Option<i64>,
) -> ZResult<HashMap<String, String>> {
    let mut seen = HashSet::new();
    let first_span_ids = hits
        .iter()
        .filter(|hit| seen.insert(hit.span.source_id.clone()))
        .filter_map(|hit| {
            index
                .span_ids_for_source(&hit.span.source_id)?
                .first()
                .cloned()
        })
        .collect::<Vec<_>>();
    Ok(store
        .fetch_spans_by_ids(scope, &first_span_ids, at_ms)?
        .into_iter()
        .map(|span| (span.source_id.clone(), first_line(&span.text)))
        .collect())
}

fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// One digest per distinct source, in hit order: the source title plus the
/// first line of its best-matching span.
fn source_digests(hits: &[SpanSearchHit], titles: &HashMap<String, String>) -> Vec<String> {
    let mut seen = HashSet::new();
    hits.iter()
        .filter(|hit| seen.insert(hit.span.source_id.clone()))
        .map(|hit| {
            let line = first_line(&hit.span.text);
            match titles.get(&hit.span.source_id) {
                Some(title) if !title.is_empty() && *title != line => {
                    format!("{}: {title} | {line}", hit.span.source_id)
                }
                _ => format!("{}: {line}", hit.span.source_id),
            }
        })
        .collect()
}

pub(crate) fn source_rerank_request(
    case: &BenchCase,
    hits: &[SpanSearchHit],
    titles: &HashMap<String, String>,
) -> Value {
    json!({
        "purpose": "source-rerank",
        "question": case.question,
        "sources": source_digests(hits, titles),
    })
}

fn source_rerank_selections(
    response: &Value,
    hits: &[SpanSearchHit],
) -> Option<Vec<SourceSpanSelection>> {
    let mut source_order = Vec::new();
    let mut seen_sources = HashSet::new();
    for hit in hits {
        if seen_sources.insert(hit.span.source_id.clone()) {
            source_order.push(hit.span.source_id.clone());
        }
    }
    let selected = response.get("selected")?.as_array()?;
    let allowed_sources = source_order.iter().cloned().collect::<HashSet<_>>();
    let mut seen_selected = HashSet::new();
    let mut selected_sources = selected
        .iter()
        .filter_map(Value::as_str)
        .filter(|source_id| allowed_sources.contains(*source_id))
        .filter(|source_id| seen_selected.insert((*source_id).to_string()))
        .map(str::to_string)
        .collect::<Vec<_>>();
    if selected_sources.is_empty() {
        return None;
    }

    for source_id in source_order {
        if seen_selected.insert(source_id.clone()) {
            selected_sources.push(source_id);
        }
    }
    Some(source_selections(selected_sources))
}

fn source_selections(source_ids: Vec<String>) -> Vec<SourceSpanSelection> {
    source_ids
        .into_iter()
        .map(|source_id| SourceSpanSelection {
            source_id,

            max_spans: usize::MAX,
        })
        .collect()
}

fn parse_search_query_response(response: &Value, question: &str) -> Vec<String> {
    let Some(queries) = response.get("queries").and_then(Value::as_array) else {
        return Vec::new();
    };
    queries
        .iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|query| !query.is_empty())
        .map(|query| query.chars().take(200).collect::<String>())
        .filter(|query| !query.eq_ignore_ascii_case(question))
        .take(4)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rerank_hit(source_id: &str) -> SpanSearchHit {
        SpanSearchHit {
            span: finch_memory::SpanRecord {
                id: format!("{source_id}_span"),
                scope: MemoryScope::new("test"),
                status: finch_memory::MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                source_type: finch_memory::SourceType::Episode,
                source_id: source_id.to_string(),
                byte_start: 0,
                byte_end: 4,
                char_start: 0,
                char_end: 4,
                token_start: None,
                token_end: None,
                span_index: 0,
                text: "text".to_string(),
                text_hash: "hash".to_string(),
                chunker_version: "test".to_string(),
                embedding_model: None,
                embedding_version: None,
                lexical_text: "text".to_string(),
                created_at_ms: 0,
                valid_from_ms: None,
                valid_to_ms: None,
                provenance: Vec::new(),
            },
            score: 1.0,
        }
    }

    #[test]
    fn malformed_query_expander_response_degrades_to_no_expansions() {
        assert!(parse_query_expander_response(&Value::Null, "question").is_empty());
        assert!(parse_query_expander_response(&json!({}), "question").is_empty());
        assert!(
            parse_query_expander_response(&json!({"queries": "not-an-array"}), "question")
                .is_empty()
        );
    }

    #[test]
    fn malformed_retrieval_gap_response_degrades_to_no_supplemental_queries() {
        assert!(parse_search_query_response(&Value::Null, "question").is_empty());
        assert!(parse_search_query_response(&json!({}), "question").is_empty());
        assert!(
            parse_search_query_response(&json!({"queries": "not-an-array"}), "question").is_empty()
        );
    }

    #[test]
    fn malformed_source_rerank_response_degrades_to_no_pruning() {
        assert!(source_rerank_selections(&Value::Null, &[]).is_none());
        assert!(source_rerank_selections(&json!({}), &[]).is_none());
        assert!(source_rerank_selections(&json!({"selected": []}), &[]).is_none());
        assert!(source_rerank_selections(&json!({"scores": {}}), &[]).is_none());
    }

    #[test]
    fn listwise_source_rerank_sanitizes_keeps_order_and_retains_all_candidates() {
        let hits = (0..20)
            .map(|index| rerank_hit(&format!("source_{index:02}")))
            .collect::<Vec<_>>();
        let response = json!({
            "selected": ["source_17", "unknown", "source_17", 3, "source_04", "source_02"]
        });

        let selections = source_rerank_selections(&response, &hits).unwrap();

        let ids = selections
            .iter()
            .map(|selection| selection.source_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            &ids[..5],
            [
                "source_17",
                "source_04",
                "source_02",
                "source_00",
                "source_01"
            ]
        );
        assert_eq!(ids.len(), 20);
        assert_eq!(ids.iter().collect::<HashSet<_>>().len(), 20);
        assert!(selections
            .iter()
            .all(|selection| selection.max_spans == usize::MAX));
    }

    #[test]
    fn source_digests_prefix_titles_and_collapse_to_first_line() {
        let mut hit = rerank_hit("source_a");
        hit.span.text = "  second para line\n\nmore".to_string();
        let titles = HashMap::from([("source_a".to_string(), "Doc Title".to_string())]);
        assert_eq!(
            source_digests(&[hit.clone(), hit.clone()], &titles),
            ["source_a: Doc Title | second para line"]
        );
        assert_eq!(
            source_digests(&[hit], &HashMap::new()),
            ["source_a: second para line"]
        );
    }
}

#[derive(Deserialize, Serialize)]
struct EnterpriseRagLexicalIndexManifest {
    version: u32,
    format: String,
    chunker_version: String,
    source_count: usize,
}

fn ensure_enterpriserag_lexical_index(
    case: &BenchCase,
    config: &BenchmarkRunConfig,
) -> ZResult<SourceLexicalIndex> {
    let index_dir = config.work_dir.join("enterpriserag-lexical-index");
    let manifest_path = config
        .work_dir
        .join("enterpriserag-lexical-index.complete.json");
    let chunk_options = ChunkOptions::default();
    if let Some(manifest) =
        load_reusable_lexical_index_manifest(&manifest_path, &chunk_options.chunker_version)?
    {
        eprintln!(
            "reusing EnterpriseRAG lexical index with {} sources",
            manifest.source_count
        );
        return SourceLexicalIndex::open(&index_dir);
    }

    eprintln!("building EnterpriseRAG lexical index");
    let build_started = Instant::now();
    let _ = fs::remove_file(&manifest_path);
    let sources_dir = enterpriserag_sources_dir(&config.input_path)?;
    let paths = collect_enterpriserag_document_paths(&config.input_path)?;
    let mut builder = SourceLexicalIndexBuilder::new();
    for path in paths {
        let Some(document) = load_enterpriserag_document(&sources_dir, &path)? else {
            continue;
        };
        add_lexical_source(&mut builder, case, &document, &chunk_options)?;
        if builder.source_count() == 1 || builder.source_count().is_multiple_of(50_000) {
            eprintln!(
                "indexed EnterpriseRAG lexical source {}",
                builder.source_count()
            );
        }
    }
    let source_count = builder.source_count();
    builder.write(&index_dir)?;
    let manifest = EnterpriseRagLexicalIndexManifest {
        version: LEXICAL_INDEX_MANIFEST_VERSION,
        format: finch_memory::SOURCE_LEXICAL_INDEX_FORMAT.to_string(),
        chunker_version: chunk_options.chunker_version,
        source_count,
    };
    let temp_path = manifest_path.with_extension("json.tmp");
    let mut writer = BufWriter::new(File::create(&temp_path).map_err(Status::from)?);
    serde_json::to_writer(&mut writer, &manifest)
        .map_err(|error| Status::internal(error.to_string()))?;
    writer.flush().map_err(Status::from)?;
    fs::rename(temp_path, &manifest_path).map_err(Status::from)?;
    eprintln!(
        "EnterpriseRAG lexical index ready with {source_count} sources in {:.1}s",
        build_started.elapsed().as_secs_f64()
    );
    SourceLexicalIndex::open(&index_dir)
}

fn load_reusable_lexical_index_manifest(
    manifest_path: &Path,
    chunker_version: &str,
) -> ZResult<Option<EnterpriseRagLexicalIndexManifest>> {
    if !manifest_path.is_file() {
        return Ok(None);
    }
    let manifest: EnterpriseRagLexicalIndexManifest = serde_json::from_reader(BufReader::new(
        File::open(manifest_path).map_err(Status::from)?,
    ))
    .map_err(|error| Status::invalid_argument(error.to_string()))?;
    let reusable = manifest.version == LEXICAL_INDEX_MANIFEST_VERSION
        && manifest.format == finch_memory::SOURCE_LEXICAL_INDEX_FORMAT
        && manifest.chunker_version == chunker_version;
    Ok(reusable.then_some(manifest))
}

fn add_lexical_source(
    builder: &mut SourceLexicalIndexBuilder,
    case: &BenchCase,
    document: &EnterpriseRagDocument,
    chunk_options: &ChunkOptions,
) -> ZResult<()> {
    let sequence_no = i64::try_from(builder.source_count()).unwrap_or(i64::MAX);
    let ingested = ingest_episode(
        EpisodeInput {
            id: Some(document.document_id.clone()),
            scope: scope_for_case(case),
            visibility: Visibility::Shared,
            policy_tags: Vec::new(),
            source_kind: SourceKind::Import,
            actor: ActorKind::External,
            sequence_no,
            event_time_ms: None,
            valid_from_ms: None,
            valid_to_ms: None,
            raw_text: document.text.clone(),
            blob_ref: Some(document.relative_path.clone()),
            mime_type: Some("text/plain".to_string()),
            causal_parent_ids: Vec::new(),
            metadata_json: None,
        },
        sequence_no,
        chunk_options,
    );
    let span_ids = ingested
        .spans
        .iter()
        .map(|span| span.id.clone())
        .collect::<Vec<_>>();
    let directory = Path::new(&document.relative_path)
        .parent()
        .and_then(Path::to_str)
        .unwrap_or("");

    builder.add_source(finch_memory::IndexedSource {
        source_id: &document.document_id,
        title: "",
        metadata: "",
        directory,
        body: &document.text,
        date_ms: None,
        summary: "",
        span_ids,
    })
}

fn load_corpus_manifest(
    path: &Path,
    embedding_dim: usize,
) -> ZResult<Option<EnterpriseRagCorpusManifest>> {
    if !path.is_file() {
        return Ok(None);
    }
    let manifest: EnterpriseRagCorpusManifest =
        serde_json::from_reader(BufReader::new(File::open(path).map_err(Status::from)?))
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
    if manifest.version != CORPUS_MANIFEST_VERSION
        || manifest.embedding_dim != embedding_dim
        || manifest.hnsw_m != CORPUS_HNSW_M
        || manifest.hnsw_ef_construction != CORPUS_HNSW_EF_CONSTRUCTION
        || manifest.max_buffer_size != CORPUS_SEGMENT_BUFFER_BYTES
    {
        return Ok(None);
    }
    Ok(Some(manifest))
}

fn write_corpus_manifest(path: &Path, manifest: &EnterpriseRagCorpusManifest) -> ZResult<()> {
    let temp_path = path.with_extension("json.tmp");
    let mut writer = BufWriter::new(File::create(&temp_path).map_err(Status::from)?);
    serde_json::to_writer(&mut writer, manifest)
        .map_err(|error| Status::internal(error.to_string()))?;
    writer.flush().map_err(Status::from)?;
    fs::rename(temp_path, path).map_err(Status::from)
}

fn ingest_enterpriserag_documents(
    store: &MemoryStore,
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    embeddings: &EmbeddingLookup,
    gold_document_ids: &HashSet<String>,
) -> ZResult<(IngestCaseOutput, usize)> {
    let sources_dir = enterpriserag_sources_dir(&config.input_path)?;
    let paths = collect_enterpriserag_document_paths(&config.input_path)?;
    let total_paths = paths.len();
    let mut ingest = IngestCaseOutput::default();
    let mut batch = Vec::with_capacity(INGEST_BATCH_DOCUMENTS);
    let mut ingested_documents = 0usize;

    for path in paths {
        let Some(document) = load_enterpriserag_document(&sources_dir, &path)? else {
            continue;
        };
        let sequence_no = i64::try_from(ingested_documents).unwrap_or(i64::MAX);
        let metadata_json = json!({
            "dataset_doc_uuid": document.document_id,
            "source_type": document.source_type,
            "relative_path": document.relative_path,
        })
        .to_string();
        let ingested = ingest_episode(
            EpisodeInput {
                id: Some(document.document_id.clone()),
                scope: scope_for_case(case),
                visibility: Visibility::Shared,
                policy_tags: Vec::new(),
                source_kind: SourceKind::Import,
                actor: ActorKind::External,
                sequence_no,
                event_time_ms: None,
                valid_from_ms: None,
                valid_to_ms: None,
                raw_text: document.text,
                blob_ref: Some(document.relative_path.clone()),
                mime_type: Some("text/plain".to_string()),
                causal_parent_ids: Vec::new(),
                metadata_json: Some(metadata_json),
            },
            sequence_no,
            &ChunkOptions::default(),
        );
        let mut span_ids = Vec::with_capacity(ingested.spans.len());
        for span in ingested.spans {
            let embedding = embeddings.embed(&span.text)?;
            span_ids.push(span.id.clone());
            batch.push((span, embedding));
        }
        if gold_document_ids.contains(&document.document_id) {
            ingest
                .span_ids_by_event_id
                .insert(document.document_id, span_ids);
        }
        ingested_documents += 1;

        if ingested_documents.is_multiple_of(INGEST_BATCH_DOCUMENTS) {
            store.append_vector_spans(&batch)?;
            batch.clear();
        }
        if ingested_documents == 1 || ingested_documents.is_multiple_of(5_000) {
            eprintln!("ingested EnterpriseRAG document {ingested_documents}/{total_paths}");
        }
    }
    if !batch.is_empty() {
        store.append_vector_spans(&batch)?;
    }
    if ingested_documents == 0 {
        return Err(Status::invalid_argument(
            "EnterpriseRAG corpus contains no valid documents",
        ));
    }
    eprintln!("ingested {ingested_documents} EnterpriseRAG documents");
    Ok((ingest, ingested_documents))
}
