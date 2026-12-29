use finch_memory_bench::{
    answer_benchmark_artifact_dir, diff_benchmark_artifact_dirs, judge_benchmark_artifact_dir,
    prepare_benchmark_artifact_dir, retrieve_benchmark_artifact_dir, run_benchmark_artifact_dir,
    run_benchmark_jsonl, run_enterpriserag_grep, run_enterpriserag_list_directory,
    run_enterpriserag_open_document, run_enterpriserag_search_batch, run_enterpriserag_search_one,
    score_benchmark_artifact_dir, BenchmarkKind, BenchmarkRunConfig,
};
use finch_types::{Status, ZResult};
use std::env;
use std::path::PathBuf;

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}

fn run() -> ZResult<()> {
    let mut raw_args = env::args().skip(1).collect::<Vec<_>>();
    let command = if raw_args.first().is_some_and(|arg| !arg.starts_with('-')) {
        raw_args.remove(0)
    } else {
        "run".to_string()
    };
    let Some(cli) = CliArgs::parse(raw_args)? else {
        print_help();
        return Ok(());
    };
    cli.check_prepare_only_flags(&command)?;
    if let Some(result) = run_artifact_command(&command, &cli) {
        return result;
    }
    run_or_prepare(&command, cli)
}

struct CliArgs {
    benchmark: Option<String>,
    input_path: Option<PathBuf>,
    queries_path: Option<PathBuf>,
    query: Option<String>,
    directory: Option<String>,
    source: Option<String>,
    output_path: Option<PathBuf>,
    run_dir: Option<PathBuf>,
    base_dir: Option<PathBuf>,
    candidate_dir: Option<PathBuf>,
    reader_command: Option<String>,
    answer_mode: Option<String>,
    answer_workers: usize,
    judge_command: Option<String>,
    embedding_cache_path: Option<PathBuf>,
    embedding_overlay_cache_path: Option<PathBuf>,
    rerank_command: Option<String>,
    query_expander_command: Option<String>,
    retrieval_gap_command: Option<String>,
    hypothetical_answer_command: Option<String>,
    source_rerank_command: Option<String>,
    state_selector_command: Option<String>,
    extractor_command: Option<String>,
    lifecycle_repair: bool,
    lifecycle_repair_command: Option<String>,
    work_dir: PathBuf,
    write_policy: Option<String>,
    budgets: Vec<usize>,
    k: usize,
    scan_limit: usize,
    embedding_dim: usize,
    limit: Option<usize>,
    max_sources: usize,
    spans_per_source: usize,
}

impl CliArgs {
    fn defaults() -> Self {
        Self {
            benchmark: None,
            input_path: None,
            queries_path: None,
            query: None,
            directory: None,
            source: None,
            output_path: None,
            run_dir: None,
            base_dir: None,
            candidate_dir: None,
            reader_command: None,
            answer_mode: None,
            answer_workers: env_usize("FINCH_MEMORY_ANSWER_WORKERS").unwrap_or(1),
            judge_command: None,
            embedding_cache_path: None,
            embedding_overlay_cache_path: None,
            rerank_command: None,
            query_expander_command: None,
            retrieval_gap_command: None,
            hypothetical_answer_command: None,
            source_rerank_command: None,
            state_selector_command: None,
            extractor_command: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            work_dir: PathBuf::from("target/finch-memory-bench-work"),
            write_policy: None,
            budgets: vec![512, 1024, 2048, 4096, 8192, 16384],
            k: 20usize,
            scan_limit: 1000usize,
            embedding_dim: 256usize,
            limit: None,
            max_sources: 6usize,
            spans_per_source: 3usize,
        }
    }

    fn parse(raw_args: Vec<String>) -> ZResult<Option<Self>> {
        let mut cli = Self::defaults();
        let mut args = raw_args.into_iter();
        while let Some(arg) = args.next() {
            if matches!(arg.as_str(), "--help" | "-h") {
                return Ok(None);
            }
            let matched = cli.parse_text_arg(&arg, &mut args)?
                || cli.parse_path_arg(&arg, &mut args)?
                || cli.parse_command_arg(&arg, &mut args)?
                || cli.parse_number_arg(&arg, &mut args)?;
            if !matched {
                return Err(Status::invalid_argument(format!("unknown argument: {arg}")));
            }
        }
        Ok(Some(cli))
    }

    fn parse_text_arg(
        &mut self,
        arg: &str,
        args: &mut impl Iterator<Item = String>,
    ) -> ZResult<bool> {
        let slot = match arg {
            "--benchmark" => &mut self.benchmark,
            "--query" => &mut self.query,
            "--dir" => &mut self.directory,
            "--source" => &mut self.source,
            "--answer-mode" => &mut self.answer_mode,
            "--write-policy" => &mut self.write_policy,
            _ => return Ok(false),
        };
        *slot = Some(next_value(args, arg)?);
        Ok(true)
    }

    fn parse_path_arg(
        &mut self,
        arg: &str,
        args: &mut impl Iterator<Item = String>,
    ) -> ZResult<bool> {
        if arg == "--work-dir" {
            self.work_dir = PathBuf::from(next_value(args, arg)?);
            return Ok(true);
        }
        let slot = match arg {
            "--input" => &mut self.input_path,
            "--queries" => &mut self.queries_path,
            "--out" => &mut self.output_path,
            "--run-dir" => &mut self.run_dir,
            "--base" => &mut self.base_dir,
            "--candidate" => &mut self.candidate_dir,
            "--embedding-cache" => &mut self.embedding_cache_path,
            "--embedding-overlay-cache" => &mut self.embedding_overlay_cache_path,
            _ => return Ok(false),
        };
        *slot = Some(PathBuf::from(next_value(args, arg)?));
        Ok(true)
    }

    fn parse_command_arg(
        &mut self,
        arg: &str,
        args: &mut impl Iterator<Item = String>,
    ) -> ZResult<bool> {
        let slot = match arg {
            "--lifecycle-repair" => {
                self.lifecycle_repair = true;
                return Ok(true);
            }
            "--reader-command" => &mut self.reader_command,
            "--judge-command" => &mut self.judge_command,
            "--rerank-command" => &mut self.rerank_command,
            "--query-expander-command" => &mut self.query_expander_command,
            "--retrieval-gap-command" => &mut self.retrieval_gap_command,
            "--hypothetical-answer-command" => &mut self.hypothetical_answer_command,
            "--source-rerank-command" => &mut self.source_rerank_command,
            "--state-selector-command" => &mut self.state_selector_command,
            "--extractor-command" => &mut self.extractor_command,
            "--lifecycle-repair-command" => &mut self.lifecycle_repair_command,
            _ => return Ok(false),
        };
        *slot = Some(next_value(args, arg)?);
        Ok(true)
    }

    fn parse_number_arg(
        &mut self,
        arg: &str,
        args: &mut impl Iterator<Item = String>,
    ) -> ZResult<bool> {
        if arg == "--budgets" {
            self.budgets = parse_budgets(&next_value(args, "--budgets")?)?;
            return Ok(true);
        }
        let slot = match arg {
            "--answer-workers" => &mut self.answer_workers,
            "--k" => &mut self.k,
            "--scan-limit" => &mut self.scan_limit,
            "--embedding-dim" => &mut self.embedding_dim,
            "--max-sources" => &mut self.max_sources,
            "--spans-per-source" => &mut self.spans_per_source,
            "--limit" => {
                self.limit = Some(parse_usize(&next_value(args, "--limit")?, "--limit")?);
                return Ok(true);
            }
            _ => return Ok(false),
        };
        *slot = parse_usize(&next_value(args, arg)?, arg)?;
        Ok(true)
    }

    fn check_prepare_only_flags(&self, command: &str) -> ZResult<()> {
        if !matches!(command, "run" | "prepare")
            && (self.embedding_cache_path.is_some()
                || self.embedding_overlay_cache_path.is_some()
                || self.write_policy.is_some()
                || self.rerank_command.is_some()
                || self.query_expander_command.is_some()
                || self.retrieval_gap_command.is_some()
                || self.hypothetical_answer_command.is_some()
                || self.source_rerank_command.is_some()
                || self.state_selector_command.is_some()
                || self.extractor_command.is_some()
                || self.lifecycle_repair
                || self.lifecycle_repair_command.is_some())
        {
            return Err(Status::invalid_argument(
                "--embedding-cache, --embedding-overlay-cache, --write-policy, --rerank-command, --query-expander-command, --retrieval-gap-command, --hypothetical-answer-command, --source-rerank-command, --state-selector-command, --extractor-command, --lifecycle-repair, and --lifecycle-repair-command must be set during prepare or run",
            ));
        }
        Ok(())
    }
}

fn required<'a, T>(value: &'a Option<T>, message: &str) -> ZResult<&'a T> {
    value
        .as_ref()
        .ok_or_else(|| Status::invalid_argument(message))
}

fn run_artifact_command(command: &str, cli: &CliArgs) -> Option<ZResult<()>> {
    let run_dir = || required(&cli.run_dir, "--run-dir is required");
    let result = match command {
        "retrieve" => run_dir().and_then(|dir| retrieve_benchmark_artifact_dir(dir)),
        "score" | "report" => run_dir().and_then(|dir| score_benchmark_artifact_dir(dir)),
        "answer" => run_dir().and_then(|dir| {
            answer_benchmark_artifact_dir(
                dir,
                cli.reader_command.as_deref(),
                cli.answer_mode.as_deref(),
                cli.answer_workers,
            )
        }),
        "judge" => run_dir()
            .and_then(|dir| judge_benchmark_artifact_dir(dir, cli.judge_command.as_deref())),
        "diff" => run_diff_command(cli),
        "search-batch" => run_search_batch_command(cli),
        "search-one" => run_search_one_command(cli),
        "list-directory" => run_list_directory_command(cli),
        "open-document" => run_open_document_command(cli),
        "grep" => run_grep_command(cli),
        "run" | "prepare" => return None,
        other => Err(Status::invalid_argument(format!(
            "unknown command: {other}"
        ))),
    };
    Some(result)
}

fn run_diff_command(cli: &CliArgs) -> ZResult<()> {
    diff_benchmark_artifact_dirs(
        required(&cli.base_dir, "--base is required")?,
        required(&cli.candidate_dir, "--candidate is required")?,
        required(&cli.output_path, "--out is required")?,
    )
}

fn run_search_batch_command(cli: &CliArgs) -> ZResult<()> {
    run_enterpriserag_search_batch(
        required(&cli.run_dir, "--run-dir is required")?,
        required(&cli.queries_path, "--queries is required")?,
        required(&cli.output_path, "--out is required")?,
        cli.max_sources,
        cli.spans_per_source,
    )
}

fn run_search_one_command(cli: &CliArgs) -> ZResult<()> {
    let output = run_enterpriserag_search_one(
        required(&cli.run_dir, "--run-dir is required")?,
        required(&cli.query, "--query is required")?,
        cli.max_sources,
        cli.spans_per_source,
    )?;
    print!("{output}");
    Ok(())
}

fn run_list_directory_command(cli: &CliArgs) -> ZResult<()> {
    let output = run_enterpriserag_list_directory(
        required(&cli.run_dir, "--run-dir is required")?,
        required(&cli.directory, "--dir is required")?,
        cli.limit.unwrap_or(50),
    )?;
    print!("{output}");
    Ok(())
}

const OPEN_DOCUMENT_CHARS: usize = 24_000;

fn run_open_document_command(cli: &CliArgs) -> ZResult<()> {
    let output = run_enterpriserag_open_document(
        required(&cli.run_dir, "--run-dir is required")?,
        required(&cli.source, "--source is required")?,
        OPEN_DOCUMENT_CHARS,
    )?;
    print!("{output}");
    Ok(())
}

fn run_grep_command(cli: &CliArgs) -> ZResult<()> {
    let output = run_enterpriserag_grep(
        required(&cli.run_dir, "--run-dir is required")?,
        required(&cli.query, "--query is required")?,
        cli.max_sources,
    )?;
    print!("{output}");
    Ok(())
}

fn run_or_prepare(command: &str, cli: CliArgs) -> ZResult<()> {
    let benchmark = BenchmarkKind::parse(
        cli.benchmark
            .as_deref()
            .ok_or_else(|| Status::invalid_argument("--benchmark is required"))?,
    )?;
    let input_path = cli
        .input_path
        .ok_or_else(|| Status::invalid_argument("--input is required"))?;
    let run_dir = cli.run_dir;
    let output_path = cli
        .output_path
        .or_else(|| {
            run_dir
                .as_ref()
                .map(|dir| dir.join("retrieval").join("retrieval_rows.jsonl"))
        })
        .ok_or_else(|| Status::invalid_argument("--out or --run-dir is required"))?;

    let work_dir = cli.work_dir;
    let rerank_cache_dir = Some(work_dir.join("caches").join("llm"));
    let query_expander_cache_dir = Some(work_dir.join("caches").join("llm"));
    let retrieval_gap_cache_dir = Some(work_dir.join("caches").join("llm"));
    let hypothetical_answer_cache_dir = Some(work_dir.join("caches").join("llm"));
    let source_rerank_cache_dir = Some(work_dir.join("caches").join("llm"));
    let extractor_cache_dir = Some(work_dir.join("caches").join("llm"));
    let config = BenchmarkRunConfig {
        benchmark,
        input_path,
        work_dir,
        output_path,
        budgets: cli.budgets,
        k: cli.k,
        scan_limit: cli.scan_limit,
        embedding_dim: cli.embedding_dim,
        embedding_cache_path: cli.embedding_cache_path,
        embedding_overlay_cache_path: cli.embedding_overlay_cache_path,
        write_policy: cli.write_policy.unwrap_or_else(|| "raw-only".to_string()),
        rerank_command: cli.rerank_command,
        rerank_cache_dir,
        query_expander_command: cli.query_expander_command,
        query_expander_cache_dir,
        retrieval_gap_command: cli.retrieval_gap_command,
        retrieval_gap_cache_dir,
        hypothetical_answer_command: cli.hypothetical_answer_command,
        hypothetical_answer_cache_dir,
        source_rerank_command: cli.source_rerank_command,
        source_rerank_cache_dir,
        state_selector_command: cli.state_selector_command,
        extractor_command: cli.extractor_command,
        extractor_cache_dir,
        lifecycle_repair: cli.lifecycle_repair,
        lifecycle_repair_command: cli.lifecycle_repair_command,
        limit: cli.limit,
    };
    match (command, run_dir) {
        ("prepare", Some(run_dir)) => prepare_benchmark_artifact_dir(&config, &run_dir),
        ("prepare", None) => Err(Status::invalid_argument("--run-dir is required")),
        ("run", Some(run_dir)) => run_benchmark_artifact_dir(&config, &run_dir),
        ("run", None) => run_benchmark_jsonl(&config),
        _ => unreachable!(),
    }
}

fn print_help() {
    println!(
        "\
Usage:
  cargo run -p finch-memory-bench --release -- run \\
    --benchmark longmemeval \\
    --input path/to/longmemeval_s_cleaned.json \\
    --run-dir runs/longmemeval-s

Commands:
  run        prepare, retrieve, score, and report
  prepare    write config and dataset manifest
  retrieve   write retrieval/retrieval_rows.jsonl from an existing run dir
  score      aggregate existing retrieval rows and write metrics/report
  answer     answer packed contexts with cached external-command reader
  judge      judge reader answers with cached external-command judge
  report     alias for score
  diff       compare two scored run dirs
  search-batch search reader-supplied queries over an existing EnterpriseRAG run
  search-one search one query over an existing EnterpriseRAG run and print source spans
  list-directory list source IDs and snippets from one EnterpriseRAG source directory
  open-document print one EnterpriseRAG source's full text, up to 24000 characters
  grep       print lines that contain the --query text, ignoring case, from EnterpriseRAG sources

Benchmarks:
  enterpriserag EnterpriseRAG-Bench repository directory containing questions.jsonl
                and generated_data/sources; use one budget and one answer mode,
                then export and run the official evaluator
  meme          MEME official/headline target; use filler32k full 100 episodes,
                imported text-embedding-3-small embeddings, vector k=5,
                gpt-4.1-mini answers, and official MEME export/judge
  longmemeval   LongMemEval cleaned JSON array; legacy regression only
  memora        Memora period directory, for example data/weekly; legacy regression only
  memorystress  MemoryStress JSON object (sessions + questions); one shared
                stream with phase checkpoints. Generalization check only, not
                a MEME headline substitute. Do not use question_type routing.

Options:
  --work-dir PATH       temporary Finch stores [default: target/finch-memory-bench-work]
  --run-dir PATH        staged run directory with manifest, metrics, report, and JSONL rows
  --base PATH           base run dir for diff
  --candidate PATH      candidate run dir for diff
  --queries PATH        search-batch input JSONL with id and query fields
  --query TEXT          search-one query text
  --dir DIRECTORY       list-directory source directory
  --source ID           open-document source ID
  --max-sources N       search-batch/search-one/grep source limit [default: 6]
  --spans-per-source N  search-batch/search-one span limit per source [default: 3]
  --budgets CSV         token budgets [default: 512,1024,2048,4096,8192,16384]
  --k N                 top-k candidates per mode [default: 20; MEME headline uses 5]
  --scan-limit N        keyword/hybrid scan limit [default: 1000]
  --embedding-dim N     deterministic local embedding dimension for plumbing only [default: 256]
  --embedding-cache PATH imported JSONL embeddings with text_hash/text and vector;
                       required for MEME headline runs
  --embedding-overlay-cache PATH secondary disk embedding cache consulted after the primary
  --write-policy NAME   raw-only [default: raw-only]
  --rerank-command CMD  optional command to rerank hybrid candidates; must not use labels,
                       gold, task IDs, question IDs, or MEME-specific shortcuts
  --query-expander-command CMD optional command to generate lexical search-query alternatives;
                       receives only purpose, question, and max_queries
  --retrieval-gap-command CMD optional command to generate missing-information queries from
                       the question and one-line digests of already retrieved sources
  --hypothetical-answer-command CMD optional command to generate an answer-shaped search probe
                       from the question; the probe is used only for supplemental retrieval
  --source-rerank-command CMD optional command to score retrieved source digests and prune
                       low-relevance sources before deep hydration and packing
  --extractor-command CMD optional command to extract claims/corrections/rules from visible
                       events only; no gold, task labels, IDs, or deterministic MEME helpers
  --lifecycle-repair    enable the selective lifecycle-repair extraction phase; replays cached
                       repair responses and fails on a cache miss without a repair command
  --lifecycle-repair-command CMD optional command that repairs uncovered lifecycle evidence for
                       waiting on_change triggers; enables the repair phase
  --limit N             run only the first N cases; never a MEME headline substitute;\n                        list-directory defaults to 50
      --reader-command CMD  command that reads a reader JSON request on stdin and writes JSON on stdout
      --answer-mode MODE    answer only one packed-context mode, e.g. vector; predeclare for scoring
	  --answer-workers N    parallel reader commands [default: FINCH_MEMORY_ANSWER_WORKERS or 1]
	  --judge-command CMD   command that reads a judge JSON request on stdin and writes JSON on stdout;
	                       MEME headline scoring must use the official MEME evaluator
"
    );
}

fn next_value(args: &mut impl Iterator<Item = String>, name: &str) -> ZResult<String> {
    args.next()
        .ok_or_else(|| Status::invalid_argument(format!("{name} requires a value")))
}

fn parse_usize(value: &str, name: &str) -> ZResult<usize> {
    let parsed = value
        .parse::<usize>()
        .map_err(|_| Status::invalid_argument(format!("{name} must be a positive integer")))?;
    if parsed == 0 {
        return Err(Status::invalid_argument(format!(
            "{name} must be a positive integer"
        )));
    }
    Ok(parsed)
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok()
}

fn parse_budgets(value: &str) -> ZResult<Vec<usize>> {
    let budgets = value
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| parse_usize(value, "--budgets"))
        .collect::<ZResult<Vec<_>>>()?;
    if budgets.is_empty() {
        return Err(Status::invalid_argument("--budgets cannot be empty"));
    }
    Ok(budgets)
}
