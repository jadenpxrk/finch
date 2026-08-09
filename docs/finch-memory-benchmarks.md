# Finch Memory Benchmarks

Finch Memory optimization is currently MEME-first. LongMemEval and Memora are
legacy regression checks only: they can catch obvious retrieval/staleness
breakage, but they are not headline evidence for a real memory system.

The only MEME headline number is produced by exporting Finch answers to the
official MEME evaluator and running that evaluator. Finch's local MEME judge is
removed and must not be reintroduced as a headline score.

Current headline target:

- MEME `filler32k`;
- full 100-episode setting;
- `text-embedding-3-small` embedding cache;
- dense/vector mode, `k=5`;
- Finch answer model `gpt-4.1-mini`;
- official MEME answer protocol marker `official-unified-v1`;
- official MEME judge pipeline.

Current best valid official result:

- `248/694 = 0.3573`;
- Cascade `32/164`;
- Absence `6/130`;
- Deletion `32/100`;
- Aggregation `6/100`;
- Tracking `74/100`;
- Exact Recall `98/100`;
- source `target/bench-runs/meme-filler32k-entity-card-suppressed-artifact-20260708`;
- export `target/bench-runs/meme-official-filler32k-entity-card-suppressed-vector-20260708`;
- judge `target/bench-runs/meme-official-filler32k-entity-card-suppressed-vector-judge-20260708`;
- summary `target/bench-runs/meme-official-filler32k-entity-card-suppressed-vector-judge-20260708/summary.json`.

The active implementation target is not more benchmark hardening. Build the
full N71-style state substrate: canonical slots/entities, durable current
state, bi-temporal validity, supersession, tombstones, unsupported state,
explicit dependency propagation, and set-valued state. Major architecture
changes are allowed and expected when they replace benchmark-runner glue with
product-general memory behavior.

The runner lives in the Rust crate so it exercises the real Finch-backed memory
store, not a separate Python script.

Current local baseline results are summarized in
[`finch-memory-benchmark-results.md`](finch-memory-benchmark-results.md).
External state-memory research notes are summarized in
[`finch-memory-external-research-notes.md`](finch-memory-external-research-notes.md).
The resolver-owned state protocol plan is in
[`finch-memory-state-protocol-plan.md`](finch-memory-state-protocol-plan.md).

## Hard Anti-Cheating Contract

Future agents must also follow
[`finch-memory-meme-agent-guardrails.md`](finch-memory-meme-agent-guardrails.md)
before MEME, memory, retrieval, rerank, packing, reader, extractor, benchmark,
or scoring work.

Do not add deterministic helpers, lexical shortcuts, phrase lists, persona
rules, task-type branches, question-ID branches, or benchmark-window constants
to improve MEME numbers. These are reward hacking, even if they are called
"state", "rules", "normalization", "router", or "adapter" code.

Also do not add deterministic answer validators or post-reader rewrite helpers
that key on answer wording. If the reader emits stale answers, fix the state
surface and maintained memory semantics; do not patch the answer string.

Allowed in ingest/retrieval/rerank/packing/reader/extractor behavior:

- visible episode text;
- visible source/session metadata;
- timestamps supplied as ordinary event/question time;
- model outputs derived only from visible episode text;
- generic lifecycle semantics: current state, tombstone, unsupported,
  superseded, set-valued relation, explicit rule, derived state.

Forbidden before Finch has produced an answer:

- `answer`, `expected_answer`, `gold`, `gold_answer`, `reference_answer`;
- `rubric`, `has_answer`, `answer_session_ids`;
- `memory_evidence`, `forgetting_evidence`, `evaluation_type`;
- `task_type`, MEME task names, task labels, question IDs;
- `entity_values`, `evidence_session_indices`;
- persona-specific or benchmark-specific answer fields;
- hardcoded MEME phrases, entities, values, domains, time windows, or task
  quirks;
- deterministic helper code that recognizes benchmark wording or expected
  answer structure rather than maintaining general memory state.

Dataset names may select adapters/exporters/scorers only. Gold/task/rubric
fields may be loaded only after Finch has produced answers, for official
scoring, failure reports, and export validation.

### Model Discipline

MEME-default-aligned runs use `gpt-4.1-mini` for any Finch answer path. If an
extractor/state-writer is part of a MEME run being compared as a candidate
system, use `gpt-4.1-mini` there too unless the run is explicitly labeled
non-headline research.

Do not use GPT-5.5, flagship GPT-5.x, or any stronger frontier model in MEME
ingest, extraction, retrieval, reranking, packing, reading, adjudication, or
analysis intended to inform implementation. Treat those models as especially
high-risk for benchmark leakage, reward hacking, and implicit gold-answer
reconstruction. They may not inspect MEME failures, rubrics, task labels, gold
answers, official judge traces, or benchmark artifacts for design guidance.

If a future agent proposes a "deterministic" MEME improvement, require this
audit before implementation:

1. Could it be written only after seeing MEME task mechanics, labels, gold, or
   failure examples?
2. Does it key on wording, entities, IDs, task labels, count patterns, or time
   windows that are not general memory semantics?
3. Would the same code be reasonable in a production user-memory system with no
   benchmark?
4. Does it preserve raw provenance and work on non-MEME conversations?

If any answer is bad or unclear, do not implement it.

### Deterministic Checks Are Guardrails Only

Do not optimize MEME against Finch-local deterministic metrics. Local recall,
exact-token hits, evidence-session hits, context-recall numbers, and tiny
`--limit` slices are not MEME performance evidence. They are useful only for
plumbing and anti-leakage checks.

Use deterministic checks to answer narrow questions:

- did requests avoid forbidden fields;
- did the run use the required model, embedding profile, `k`, and protocol;
- did official export reject non-headline inputs;
- did extractor/reranker/reader requests have the right shape;
- did compile/tests pass.

Use the official MEME evaluator for performance claims.

## Recording Progress Without Full MEME

Use
[`finch-memory-benchmark-results.md`](finch-memory-benchmark-results.md#meme-progress-tracking)
to record progress in two separate columns:

- mechanism validation: product-shaped tests/smokes, leakage checks, export
  guardrails, compile/test health;
- official MEME performance: full official evaluator results only.

Do not write local deterministic MEME diagnostics into the performance column.
If official MEME was not run, write `Not run`.

## Datasets

Headline:

- MEME: `filler32k`, full 100 episodes, official evaluator.

Secondary only after `filler32k` is clean:

- MEME `filler128k`, full 100 episodes, official evaluator.

Legacy regression checks only:

- LongMemEval-S;
- Memora weekly.

Do not optimize for LongMemEval/Memora at the expense of MEME. Their role is to
catch broad breakage, not to define the product direction.

## Run MEME Official Headline Path

Prepare a fresh MEME run using real embeddings, not hash-local fallback. Use an
extractor command when evaluating state-memory changes; otherwise the run does
not exercise the state substrate.

```sh
cargo run -p finch-memory-bench --release -- \
  prepare \
  --benchmark meme \
  --input /path/to/MEME/code/data/filler32k \
  --run-dir target/bench-runs/meme-filler32k \
  --budgets 4096 \
  --k 5 \
  --extractor-command "python3 tools/finch_memory_openai_command.py extractor --model gpt-4.1-mini"

python3 tools/finch_memory_openai_embeddings.py \
  --input target/bench-runs/meme-filler32k/ingest/embedding_inputs.jsonl \
  --out target/bench-caches/meme-filler32k-text-embedding-3-small.jsonl

cargo run -p finch-memory-bench --release -- \
  prepare \
  --benchmark meme \
  --input /path/to/MEME/code/data/filler32k \
  --run-dir target/bench-runs/meme-filler32k \
  --budgets 4096 \
  --k 5 \
  --embedding-cache target/bench-caches/meme-filler32k-text-embedding-3-small.jsonl \
  --extractor-command "python3 tools/finch_memory_openai_command.py extractor --model gpt-4.1-mini"

cargo run -p finch-memory-bench --release -- \
  retrieve --run-dir target/bench-runs/meme-filler32k

cargo run -p finch-memory-bench --release -- \
  answer --run-dir target/bench-runs/meme-filler32k \
  --answer-mode vector \
  --answer-workers 32 \
  --reader-command "python3 tools/finch_memory_meme_answer_official.py"

python3 tools/finch_memory_meme_official.py check-reader-requests \
  --run-dir target/bench-runs/meme-filler32k

python3 tools/finch_memory_meme_official.py export \
  --run-dir target/bench-runs/meme-filler32k \
  --out-dir target/bench-runs/meme-official-filler32k \
  --setting filler32k \
  --mode vector \
  --budget-tokens 4096 \
  --meme-public-dir "$MEME_PUBLIC_DIR"

cd "$MEME_PUBLIC_DIR/code"
python -m eval.judge \
  -d /Users/jaehyeongpark/Programming/finch/finch/target/bench-runs/meme-official-filler32k \
  -o /Users/jaehyeongpark/Programming/finch/finch/target/bench-runs/meme-official-filler32k-judge \
  --judge-model gpt-4o \
  -w 32 \
  --check-workers 64
```

Then summarize:

```sh
python3 tools/finch_memory_meme_official.py summarize \
  --judge-dir target/bench-runs/meme-official-filler32k-judge \
  --out target/bench-runs/meme-official-filler32k-judge/summary.json
```

Official export hard-fails non-headline inputs: hash-local embeddings,
non-`gpt-4.1-mini` answers, non-official answer protocol, missing answers, or
reader-request leakage.

## Run LongMemEval

Legacy regression only.

```sh
cargo run -p finch-memory-bench --release -- \
  run \
  --benchmark longmemeval \
  --input /path/to/longmemeval_s_cleaned.json \
  --run-dir runs/longmemeval-s
```

## Run Memora

Legacy regression only.

```sh
cargo run -p finch-memory-bench --release -- \
  run \
  --benchmark memora \
  --input /path/to/Memora/data/weekly \
  --run-dir runs/memora-weekly
```

Use `--out path/to/file.jsonl` instead of `--run-dir` only when you want the
old single-file retrieval/context output.

## Staged Runs

The same runner can execute stages separately:

```sh
cargo run -p finch-memory-bench --release -- \
  prepare \
  --benchmark memora \
  --input /path/to/Memora/data/weekly \
  --run-dir runs/memora-weekly \
  --embedding-cache /path/to/embeddings.jsonl \
  --extractor-command ./scripts/memory-extractor \
  --rerank-command ./scripts/memory-reranker

cargo run -p finch-memory-bench --release -- \
  retrieve --run-dir runs/memora-weekly

cargo run -p finch-memory-bench --release -- \
  score --run-dir runs/memora-weekly

cargo run -p finch-memory-bench --release -- \
  answer --run-dir runs/memora-weekly \
  --reader-command "python3 tools/finch_memory_openai_command.py reader"

cargo run -p finch-memory-bench --release -- \
  judge --run-dir runs/memora-weekly \
  --judge-command "python3 tools/finch_memory_openai_command.py judge"

cargo run -p finch-memory-bench --release -- \
  diff --base runs/memora-weekly-old --candidate runs/memora-weekly --out runs/memora-diff.md
```

## Useful Knobs

```sh
--budgets 512,1024,2048,4096,8192,16384
--k 20
--scan-limit 1000
--embedding-dim 256
--embedding-cache /path/to/embeddings.jsonl
--write-policy raw-only
--extractor-command ./scripts/memory-extractor
--rerank-command ./scripts/memory-reranker
--limit 50
```

`--limit` is only for local iteration. It is not a substitute for full MEME
official scoring.

## What The Runner Does

For each benchmark case, the runner:

1. creates a fresh Finch memory store scoped to that case;
2. ingests every eligible conversation turn as an episode;
3. chunks episodes into spans;
4. uses imported embeddings when supplied, otherwise writes deterministic local
   hash embeddings for plumbing-only span search;
5. runs vector, keyword, and hybrid retrieval;
6. optionally runs an extractor over events only, producing auditable claims and
   corrections;
7. optionally reranks hybrid candidates into a separate `hybrid_rerank` mode;
8. completes neighboring span evidence;
9. packs source-less and retrieved-source-overlapping state before raw evidence,
   admits query-selected sourced state when extractor output exists; otherwise
   packs raw evidence only;
10. emits one JSONL row per search mode and budget.

With `--run-dir`, the runner also writes:

```text
manifest.json
config.json
dataset_manifest.json
ingest/embedding_inputs.jsonl
ingest/extractions.jsonl
ingest/ingest_metrics.json
retrieval/retrieval_rows.jsonl
retrieval/retrieval_metrics.json
packing/packed_contexts.jsonl
packing/context_metrics.json
answers/reader_requests.jsonl
answers/reader_outputs.jsonl
answers/reader_metrics.json
judgments/judge_requests.jsonl
judgments/judge_outputs.jsonl
judgments/judgment_metrics.json
failures/retrieval_missing_gold.jsonl
failures/stale_context_hits.jsonl
failures/exact_token_misses.jsonl
failures/context_truncated.jsonl
failures/citation_failures.jsonl
scores/metrics_overall.json
reports/report.md
```

The hash embedding is intentionally local and dependency-free. It is for
plumbing-only tests. It is not MEME-headline eligible, not a production semantic
embedding model, and not acceptable for any MEME number reported as comparable
to the official benchmark.

`--write-policy raw-only` is the only supported write policy. The retired
`oracle-share-memory` and `oracle-mutation` modes are rejected because they used
benchmark annotations as write-time behavior.

`--extractor-command` is an optional external command for extraction-generated
claims/corrections. It receives only benchmark events, not the question,
reference answer, gold evidence labels, or evaluation rubrics. It writes JSON on
stdout:

```json
{
  "claims": [
    {
      "id": "claim_optional",
      "text": "Project Zephyr uses Finch memory.",
      "source_event_ids": ["1:0"],
      "valid_from_ms": 1759363200000,
      "confidence": 0.8
    }
  ],
  "corrections": [
    {
      "operation": "forget",
      "target_type": "claim",
      "target_selector": "old address",
      "effective_at_ms": 1759449600000
    }
  ]
}
```

Use relationship claims for set/list memberships, one object per claim. Emit
rules only for explicit dependency or conditional statements in the events. When
rules and later visible trigger claims determine dependent current values, Finch
materializes derived claims for up to three explicit rule hops with all source
events cited. Use corrections or uncertain claims only for explicit deletion,
retraction, stale, or unsupported changes. Extractor responses are cached under
`caches/llm/` and audited in `ingest/extractions.jsonl`. Extracted claims and
derived claims keep raw event/span provenance.

Do not add deterministic extractors that recognize MEME task structure, answer
templates, task labels, benchmark entities, or gold-derived patterns. A valid
extractor should still make sense on ordinary user-memory conversations.

For legacy quality runs, use imported embeddings too:

```sh
cargo run -p finch-memory-bench --release -- \
  prepare --benchmark memora --input /path/to/Memora/data/weekly --run-dir runs/memora-weekly

# Embed every unique text from runs/memora-weekly/ingest/embedding_inputs.jsonl
# and write JSONL records:
# {"text_hash":"...","vector":[0.01, ...]}

cargo run -p finch-memory-bench --release -- \
  retrieve --run-dir runs/memora-weekly
```

If `--embedding-cache` is set, missing text hashes are errors. The runner does
not make live embedding calls.

Use the OpenAI cache builder for MEME-comparable dense retrieval. It consumes
the prepared run's `ingest/embedding_inputs.jsonl` and writes Finch's existing
`text_hash`/`vector` JSONL cache format with `text-embedding-3-small` by
default:

```sh
python3 tools/finch_memory_openai_embeddings.py \
  --input runs/meme-filler32k/ingest/embedding_inputs.jsonl \
  --out target/bench-caches/meme-filler32k-text-embedding-3-small.jsonl
```

`--rerank-command` is an optional external command configured during `prepare`
or `run`. The command receives a JSON request on stdin with the question and
hybrid candidates, and writes either ordered IDs or numeric scores:

```json
{"ordered_ids":["span_..."]}
```

```json
{"scores":{"span_...":0.91}}
```

The local OpenAI helper supports this command shape for non-headline research
and legacy checks:

```sh
cargo run -p finch-memory-bench --release -- \
  run \
  --benchmark longmemeval \
  --input target/bench-data/longmemeval-cleaned/longmemeval_s_cleaned.json \
  --run-dir target/bench-runs/lme-s-nomic-turn-gold-openai-rerank \
  --embedding-cache target/bench-caches/lme-s-nomic-embed-text.jsonl \
  --embedding-dim 256 \
  --rerank-command "python3 tools/finch_memory_openai_command.py rerank"
```

This uses `FINCH_MEMORY_OPENAI_MODEL` from `.env`, writes cached reranker
responses under `caches/llm/`, and emits an additional `hybrid_rerank` mode. Do
not use stronger frontier models or GPT-5.5 to tune MEME reranking.

Reranker responses are cached under `caches/llm/`. The output is reported as
`hybrid_rerank` so it is compared against tuned hybrid under the same budgets
instead of replacing the baseline.

Graph fixture expansion was removed from the clean harness. Graph experiments
must be reintroduced only as derived data that cannot key behavior on benchmark
case IDs or gold annotations.

## JSONL Output

Each row includes:

- `benchmark`, `case_id`, and scorer-only task metadata;
- `mode`: `vector`, `keyword`, `hybrid`, or optional `hybrid_rerank`;
- `budget_tokens`;
- retrieval metrics: recall, MRR, NDCG, exact-token miss rate;
- hybrid lift over vector and keyword on hybrid rows;
- context metrics: packed tokens, item count, truncation, positive evidence
  recall, negative evidence pass rate, stale hit count;
- latency metrics: ingest, query, and pack milliseconds.

LongMemEval turn-level gold evidence is mapped from `has_answer` turns.
`answer_session_ids` is session-level diagnostic data, not span gold. Memora
positive and negative evidence is mapped from
`memory_evidence` and `forgetting_evidence`. These fields are scoring-only and
must not influence ingest, retrieval, rerank, packing, reader, extractor, or
state-maintenance behavior.

`packing/packed_contexts.jsonl` stores the exact question, packed context body,
included memory IDs, and budget for every mode/budget row. It intentionally
does not carry reference answers, rubrics, or evidence terms. Later reader and
judge stages must consume this file
instead of rebuilding context.

The `failures/*.jsonl` files are deterministic slices from the scored rows:
missing gold retrieval, stale context hits, exact-token misses, and truncated
contexts. They are for inspection and regression triage, not headline metrics.

The `answer` stage is provider-neutral. It sends one JSON request per packed
context to `--reader-command` on stdin and expects JSON on stdout:

```json
{"answer":"...","citations":["span_..."],"confidence":"high"}
```

Reader responses are cached under `caches/llm/`. Re-running `answer` without
`--reader-command` succeeds only when all requested answers are already cached.
`answers/reader_metrics.json` reports cache hit rate, reader latency, citation
presence, and whether cited memory IDs were actually present in the packed
context. Invalid citations and citations to known stale/negative evidence are
written to `failures/citation_failures.jsonl`.

The `judge` stage is provider-neutral too. For LongMemEval it asks whether the
reader answer is correct against the reference answer. For Memora it asks each
dataset evaluation subquestion and computes MPA, FAA, and FAMA in
`judgments/judgment_metrics.json`. MEME is not scored by Finch's local judge;
MEME answer numbers must come from the official MEME evaluator below. Judge
responses are cached under `caches/llm/` and can be replayed without
`--judge-command`.

For OpenAI-compatible legacy answer scoring, use the checked-in command
wrapper. It calls the Responses API and asks for strict JSON output. It selects
the model from `--model`, otherwise from `FINCH_MEMORY_OPENAI_MODEL`, and has no
benchmark-name branch; these are not MEME headline numbers. The mandated MEME
answer model is owned by `tools/finch_memory_meme_answer_official.py`, which
reads `--model` or `FINCH_MEMORY_MEME_ANSWER_MODEL` and requires `gpt-4.1-mini`.

`.env` is ignored by git and may contain:

```dotenv
OPENAI_API_KEY=sk-...
FINCH_MEMORY_OPENAI_MODEL=gpt-5.4-mini
FINCH_MEMORY_MEME_ANSWER_MODEL=gpt-4.1-mini
FINCH_MEMORY_EMBEDDING_MODEL=text-embedding-3-small
```

```bash
cargo run -p finch-memory-bench --release -- answer \
  --run-dir target/bench-runs/lme-s-nomic-turn-gold \
  --reader-command "python3 tools/finch_memory_openai_command.py reader"

cargo run -p finch-memory-bench --release -- judge \
  --run-dir target/bench-runs/lme-s-nomic-turn-gold \
  --judge-command "python3 tools/finch_memory_openai_command.py judge"
```

Do not use expensive flagship models for normal benchmark work. Keep model
changes explicit in the run report because reader/judge drift changes headline
answer metrics.

## Official MEME Evaluator

Finch MEME headline scores use the official evaluator from `MEME_PUBLIC_DIR`
or, by default, the external checkout at
`target/bench-data/MEME/MEME-public`. Do not vendor that repository into Finch.
The Finch reader must finish before export; gold/task fields are joined only in
the post-hoc official agent-output files consumed by MEME's judge. Exports fail
unless the source run uses `text-embedding-3-small` cache inputs, the Finch
source answers were produced with `gpt-4.1-mini`, and the MEME answer protocol
is `official-unified-v1`.

Use the command sequence in
[`Run MEME Official Headline Path`](#run-meme-official-headline-path). The
official judge output and `summary.json` are the only MEME scoring artifacts.

## Reporting Rule

Do not merge benchmark reports into one score. Keep these separate:

- retrieval quality;
- stale-memory false positives;
- context packing quality;
- latency;
- answer quality from reader and judge stages.

The first hard gates should be:

- scope leakage must be zero in synthetic regressions;
- packed items must preserve provenance;
- hard-forgotten text must not reappear after reindex;
- hybrid must not underperform both vector and keyword on average;
- stale-memory rates must be reported separately instead of hidden inside answer
  accuracy.
