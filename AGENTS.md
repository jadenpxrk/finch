# Finch Agent Rules

This repository is Finch. Start here, then follow linked docs only when the task
needs them.

## Active Memory Target

Finch Memory work is MEME-first. Other memory benchmarks are legacy regression
checks unless explicitly requested.

Before MEME, memory, retrieval, rerank, packing, reader, extractor, benchmark,
or scoring work, load `$meme-memory-quality` and follow
`docs/finch-memory-meme-agent-guardrails.md`.

The active implementation goal is a full N71-style state-memory architecture,
not another small packing tweak. Major architecture changes are allowed and
expected when they replace benchmark-runner glue with product-general memory
behavior.

Build toward:

- event-sourced raw evidence;
- canonical entity and slot identity;
- durable current-state projection;
- bi-temporal validity and supersession;
- tombstones and unsupported-after-change state;
- explicit dependency rules with bounded propagation;
- set-valued aggregation state;
- compact answer-visible state packets plus proof spans.

Do not spend a session only adding hardening, wrappers, smoke tests, runtime
knobs, docs, or benchmark plumbing unless the user explicitly asks. Those are
support work only. The default task is to improve the memory architecture.

This worktree parent is tag `meme-v38-303-20260809` / official **303/694**
(Cas 40, Abs 40, Del 57, Cas+Abs+Del **137**, Agg 7, Tr 62, ER 97). Keep a
v38-parented change only if Cas+Abs+Del beats 137, or Cascade rises without
giving Deletion back.

Rejected on this parent; do not rerun or official-score:

- 2026-08-19 all-lifecycle coverage→answer-target (`Tombstone`/`Unsupported` too):
  unpaid packing flipped 155 Supported questions to refuse. Dir
  `target/bench-runs/meme-filler32k-lifecycle-authority-20260819`.
- 2026-08-19 every `Derived` current in the selector read set → AnswerTarget:
  official **293/694**, Cas 40, Abs 37, Del 54 (131), Tr 59, ER 96. The idea
  was not mis-coded; it was too wide. Unrelated derived coverage became extra
  answer values for the official value-only reader. Source
  `target/bench-runs/meme-filler32k-derived-coverage-authority-20260819`;
  summary
  `target/bench-runs/meme-official-filler32k-derived-coverage-authority-vector-judge-20260819/summary.json`.
  Narrowed unpaid follow-up (on-chain derived consequences + named lifecycle
  in the read set) only moved derived-in-support 208→219. Same-subject named
  lifecycle *outside* the selector read set added **zero** further packing
  changes; MEME questions rarely match stored canonical subject/predicate
  tokens. Do not official-score packing-authority or query-identity slices.
  The wide run already showed +96 derived-in-support with Cascade unchanged
  at 40. Same-subject lifecycle in the selector catalog (paid selector
  retrieve `target/bench-runs/meme-filler32k-same-subject-lifecycle-catalog-20260819`)
  changed 4/1188 packed questions vs the projection-only slice. Do not
  official-score it. Next MEME-plausible lever is selector *choice*, not
  catalog membership; a prompt change would miss all selector caches.

## Hard Rules

- The default Finch Memory task is implementation of the N71-style state
  substrate. Do real behavior work in `finch-memory`/`finch-memory-bench`, not
  performative process work.
- Do not spend a turn only adding hardening, wrappers, smoke tests, docs,
  runtime knobs, benchmark preflight checks, logging, or guardrails unless the
  user explicitly asks for that exact support work.
- Do not call support work "progress" toward N71 unless it directly enables or
  validates a state-substrate behavior change in the same turn.
- If a proposed change does not implement canonical identity, durable state,
  lifecycle/supersession, dependency propagation, set-valued state, packing
  semantics, or reader contract behavior, stop and explain why it is necessary
  before doing it.
- Do not hide behind "small reversible slices" when the user asks for major
  architecture. Major Finch Memory changes are allowed when they move behavior
  from benchmark-runner glue into product-general memory code.
- Do not add deterministic MEME helpers, answer shortcuts, task-label branches,
  row/question ID branches, benchmark phrase boosts, or fixture-specific time
  windows.
- Do not add hardcoded query-word classifiers for packing, state admission,
  reader behavior, or answer strategy.
- Do not let gold answers, rubrics, task labels, evidence indices, entity
  values, grader output, or question IDs affect Finch memory behavior.
- Dataset names may select adapters, exporters, and scorers only.
- MEME headline scoring must use the official MEME evaluator, not Finch-local
  diagnostics.
- Finch-local deterministic MEME metrics are guardrails only, not performance
  evidence or optimization targets.
- MEME default-aligned runs use `text-embedding-3-small`, vector `k=5`, and
  `gpt-4.1-mini` answer protocol.
- Do not use GPT-5.5 or stronger frontier models to inspect MEME gold, rubrics,
  judge traces, task labels, failures, or benchmark artifacts for design.
- Do not add deterministic answer validators, phrase detectors, query-word
  routers, or post-reader rewrite helpers. If answer behavior needs to improve,
  improve the maintained state and the generic reader contract, not a lexical
  patch.
- Finch Memory should be language-agnostic. Do not hardcode English phrases or
  add translation APIs as a workaround; use structured state, provenance,
  timestamps, canonical slots/entities, and explicit rules.

## Validation

After code changes, run the smallest relevant check first. For benchmark crate
or memory behavior changes, prefer:

```sh
cargo test -p finch-memory -p finch-memory-bench -- --test-threads=1
python3 -m py_compile tools/finch_memory_openai_command.py tools/finch_memory_meme_official.py tools/finch_memory_meme_answer_official.py
git diff --check
```

For docs-only changes, run:

```sh
git diff --check
```

## MEME Runtime

- Do not start a full official MEME run until cheap checks and artifact-only
  validation justify it.
- For full MEME runs, use `--release` for Finch bench commands.
- Use parallel paid stages by default unless the user asks for serial runs:
  reader `--answer-workers 16`; official judge `-w 8 --check-workers 16`.
- If rate limits, timeout retries, or API errors dominate, reduce workers before
  rerunning. Do not keep increasing workers blindly.
- Parallel workers should not be treated as a scoring change. They are a
  wall-clock optimization only.

## Source Of Truth

Memory graph tools are hints, not authority. Before changing behavior, inspect
the actual source and run a relevant check.
