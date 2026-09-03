use finch_memory_bench::{
    answer_benchmark_artifact_dir, diff_benchmark_artifact_dirs, judge_benchmark_artifact_dir,
    prepare_benchmark_artifact_dir, retrieve_benchmark_artifact_dir, run_benchmark_artifact_dir,
    run_benchmark_jsonl, score_benchmark_artifact_dir, BenchmarkKind, BenchmarkRunConfig,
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
    let mut benchmark = None;
    let mut input_path = None;
    let mut output_path = None;
    let mut run_dir = None;
    let mut base_dir = None;
    let mut candidate_dir = None;
    let mut reader_command = None;
    let mut answer_mode = None;
    let mut answer_workers = env_usize("FINCH_MEMORY_ANSWER_WORKERS").unwrap_or(1);
    let mut judge_command = None;
    let mut embedding_cache_path = None;
    let mut rerank_command = None;
    let mut state_selector_command = None;
    let mut extractor_command = None;
    let mut lifecycle_repair = false;
    let mut lifecycle_repair_command = None;
    let mut hybrid_source = false;
    let mut work_dir = PathBuf::from("target/finch-memory-bench-work");
    let mut write_policy = None;
    let mut budgets = vec![512, 1024, 2048, 4096, 8192, 16384];
    let mut k = 20usize;
    let mut scan_limit = 1000usize;
    let mut embedding_dim = 256usize;
    let mut limit = None;

    let mut args = raw_args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_help();
                return Ok(());
            }
            "--benchmark" => benchmark = Some(next_value(&mut args, "--benchmark")?),
            "--input" => input_path = Some(PathBuf::from(next_value(&mut args, "--input")?)),
            "--out" => output_path = Some(PathBuf::from(next_value(&mut args, "--out")?)),
            "--run-dir" => run_dir = Some(PathBuf::from(next_value(&mut args, "--run-dir")?)),
            "--base" => base_dir = Some(PathBuf::from(next_value(&mut args, "--base")?)),
            "--candidate" => {
                candidate_dir = Some(PathBuf::from(next_value(&mut args, "--candidate")?))
            }
            "--reader-command" => reader_command = Some(next_value(&mut args, "--reader-command")?),
            "--answer-mode" => answer_mode = Some(next_value(&mut args, "--answer-mode")?),
            "--answer-workers" => {
                answer_workers = parse_usize(
                    &next_value(&mut args, "--answer-workers")?,
                    "--answer-workers",
                )?
            }
            "--judge-command" => judge_command = Some(next_value(&mut args, "--judge-command")?),
            "--rerank-command" => rerank_command = Some(next_value(&mut args, "--rerank-command")?),
            "--state-selector-command" => {
                state_selector_command = Some(next_value(&mut args, "--state-selector-command")?)
            }
            "--extractor-command" => {
                extractor_command = Some(next_value(&mut args, "--extractor-command")?)
            }
            "--lifecycle-repair" => lifecycle_repair = true,
            "--lifecycle-repair-command" => {
                lifecycle_repair_command =
                    Some(next_value(&mut args, "--lifecycle-repair-command")?)
            }
            "--hybrid-source" => hybrid_source = true,
            "--embedding-cache" => {
                embedding_cache_path =
                    Some(PathBuf::from(next_value(&mut args, "--embedding-cache")?))
            }
            "--work-dir" => work_dir = PathBuf::from(next_value(&mut args, "--work-dir")?),
            "--write-policy" => write_policy = Some(next_value(&mut args, "--write-policy")?),
            "--budgets" => budgets = parse_budgets(&next_value(&mut args, "--budgets")?)?,
            "--k" => k = parse_usize(&next_value(&mut args, "--k")?, "--k")?,
            "--scan-limit" => {
                scan_limit = parse_usize(&next_value(&mut args, "--scan-limit")?, "--scan-limit")?
            }
            "--embedding-dim" => {
                embedding_dim = parse_usize(
                    &next_value(&mut args, "--embedding-dim")?,
                    "--embedding-dim",
                )?
            }
            "--limit" => limit = Some(parse_usize(&next_value(&mut args, "--limit")?, "--limit")?),
            other => {
                return Err(Status::invalid_argument(format!(
                    "unknown argument: {other}"
                )));
            }
        }
    }

    if !matches!(command.as_str(), "run" | "prepare")
        && (embedding_cache_path.is_some()
            || write_policy.is_some()
            || rerank_command.is_some()
            || state_selector_command.is_some()
            || extractor_command.is_some()
            || lifecycle_repair
            || lifecycle_repair_command.is_some()
            || hybrid_source)
    {
        return Err(Status::invalid_argument(
            "--embedding-cache, --write-policy, --rerank-command, --state-selector-command, --extractor-command, --lifecycle-repair, --lifecycle-repair-command, and --hybrid-source must be set during prepare or run",
        ));
    }

    match command.as_str() {
        "retrieve" => {
            return retrieve_benchmark_artifact_dir(
                &run_dir.ok_or_else(|| Status::invalid_argument("--run-dir is required"))?,
            );
        }
        "score" | "report" => {
            return score_benchmark_artifact_dir(
                &run_dir.ok_or_else(|| Status::invalid_argument("--run-dir is required"))?,
            );
        }
        "answer" => {
            return answer_benchmark_artifact_dir(
                &run_dir.ok_or_else(|| Status::invalid_argument("--run-dir is required"))?,
                reader_command.as_deref(),
                answer_mode.as_deref(),
                answer_workers,
            );
        }
        "judge" => {
            return judge_benchmark_artifact_dir(
                &run_dir.ok_or_else(|| Status::invalid_argument("--run-dir is required"))?,
                judge_command.as_deref(),
            );
        }
        "diff" => {
            return diff_benchmark_artifact_dirs(
                &base_dir.ok_or_else(|| Status::invalid_argument("--base is required"))?,
                &candidate_dir
                    .ok_or_else(|| Status::invalid_argument("--candidate is required"))?,
                &output_path.ok_or_else(|| Status::invalid_argument("--out is required"))?,
            );
        }
        "run" | "prepare" => {}
        other => {
            return Err(Status::invalid_argument(format!(
                "unknown command: {other}"
            )))
        }
    }

    let benchmark = BenchmarkKind::parse(
        benchmark
            .as_deref()
            .ok_or_else(|| Status::invalid_argument("--benchmark is required"))?,
    )?;
    let input_path = input_path.ok_or_else(|| Status::invalid_argument("--input is required"))?;
    let output_path = output_path
        .or_else(|| {
            run_dir
                .as_ref()
                .map(|dir| dir.join("retrieval").join("retrieval_rows.jsonl"))
        })
        .ok_or_else(|| Status::invalid_argument("--out or --run-dir is required"))?;

    let rerank_cache_dir = Some(work_dir.join("caches").join("llm"));
    let extractor_cache_dir = Some(work_dir.join("caches").join("llm"));
    let config = BenchmarkRunConfig {
        benchmark,
        input_path,
        work_dir,
        output_path,
        budgets,
        k,
        scan_limit,
        embedding_dim,
        embedding_cache_path,
        write_policy: write_policy.unwrap_or_else(|| "raw-only".to_string()),
        rerank_command,
        rerank_cache_dir,
        state_selector_command,
        extractor_command,
        extractor_cache_dir,
        lifecycle_repair,
        lifecycle_repair_command,
        hybrid_source,
        limit,
    };
    match (command.as_str(), run_dir) {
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

Benchmarks:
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
  --budgets CSV         token budgets [default: 512,1024,2048,4096,8192,16384]
  --k N                 top-k candidates per mode [default: 20; MEME headline uses 5]
  --scan-limit N        keyword/hybrid scan limit [default: 1000]
  --embedding-dim N     deterministic local embedding dimension for plumbing only [default: 256]
  --embedding-cache PATH imported JSONL embeddings with text_hash/text and vector;
                       required for MEME headline runs
  --write-policy NAME   raw-only [default: raw-only]
  --rerank-command CMD  optional command to rerank hybrid candidates; must not use labels,
                       gold, task IDs, question IDs, or MEME-specific shortcuts
  --extractor-command CMD optional command to extract claims/corrections/rules from visible
                       events only; no gold, task labels, IDs, or deterministic MEME helpers
  --lifecycle-repair    enable the selective lifecycle-repair extraction phase; replays cached
                       repair responses and fails on a cache miss without a repair command
  --lifecycle-repair-command CMD optional command that repairs uncovered lifecycle evidence for
                       waiting on_change triggers; enables the repair phase
  --hybrid-source       longmemeval-only session BM25 + dense RRF retrieval mode
  --limit N             run only the first N cases; never a MEME headline substitute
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
