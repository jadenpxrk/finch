# Finch Memory campaign — full summary (2026-08-22 → 2026-08-26)

Handoff document. Detail per experiment: AGENTS.md. Per-run data:
docs/finch-memory-run-ledger.md. Production plan:
docs/finch-memory-production-design.md + finch-memory-api-contract.md.

## Headline results (official MEME protocol, untouched reader+judge)
| extractor (store3 code) | full 694 | subset /65 |
|---|---|---|
| gpt-4.1-mini | 302 | 29 |
| DeepSeek V4 Flash (~$28) | 420 | 37* |
| Cursor Grok 4.6 high | not run (lost subset) | 37 |
| Claude Haiku | — | 35 |
| **Claude Opus (best)** | **477 (68.7%)** | 41 |
| Routed Haiku→Opus (11% escalation) | — | 42 |

- N71 published best: 57.4%. Benchmark's own measured ceiling (per N71's
  table): 0.873 → 477 = **79% of achievable**. ER at ceiling; Abs/Del ~85–90%
  of ceiling; real headroom: Cascade, Tracking (extraction recall).
- Starting point was 312. +175 came from: extractor model swap (majority),
  set-view fix, three store fixes, fast path (neutral score, −35% read calls).

## Key findings
1. **Extraction intelligence is the bottleneck**; the store now serves what
   it's given faithfully (tuned reader prompt changed nothing: 458 vs 459).
2. **Store fixes compound with extraction quality**: Opus +23, mini −10.
   Co-current state amplifies noise from weak extractors.
3. **Routing works**: Haiku everywhere + Opus on the 11% of batches Haiku's
   own output flags as state-bearing = Opus quality at ~1/8 cost.
4. **Selector fast path**: 40% of reads skip the LLM (~50 ms) at no MEME
   cost; MEME-tuned only — env-gated (FINCH_MEMORY_SELECTOR_FAST_PATH=0),
   suspected cause of the MemoryStress 71/300 confound (isolation rerun
   paused mid-flight, resumable).
5. Determinism verified (two-process A/A, 0 structural diffs).
6. Omega Memory audit: no answer-key cheating, but their score comes from
   benchmark-tuned adapter glue (recency multiplier, category-shaped
   prompt), with their product pipeline bypassed (skip_inference=True).
7. Grok 4.6 (Cursor): strong on single probes, 37/65 on the subset —
   Cascade 3/14 kills it; ties DeepSeek, loses to Opus.

## MemoryStress (Omega's benchmark, their protocol)
Prior best 116/300 (MEME-unsafe cfg) / 102 (safe cfg) vs Omega's 98.
Routed-Opus + new code scored 71 (confounded). Clean isolation rerun
(`memorystress-nofp2-20260825`, fast path off, identical extraction) is
**paused** ~90% ingested; resume: `nohup target/bench-runs/memorystress-nofp2-20260825/run_arm.sh &`
(keeper script in scratchpad auto-retries around quota limits).

## Product state
- `apps/memory-web`: Ask screen + contract-faithful mock server, built and
  committed (Grok-delegated, supervised fixes). `pnpm dev` to view.
- `base-design-system`: orange accent reskin done + validated, **uncommitted**
  pending Jaehyeong's visual check.
- Next briefs queued: Inspector+Activity screens, then the axum backend per
  docs/finch-memory-api-contract.md.
- Fine-tune plan (specialist extractor, $25k AWS credits, verifier-filtered
  distillation, benchmarks held out as test-only) discussed and scoped in
  the session; not yet written to a dedicated doc.

## Housekeeping
- ~300 GB on disk is run artifacts; cleanup plan agreed but NOT executed:
  keep caches/llm + judge dirs (≈10–15 GB), ledger everything, then delete.
- Fireworks credits used ≈ $30 of $500; OpenAI spend this campaign ≈ $150.
- Best-state tags: `meme-store3-477-20260825`, `meme-opus-setview-459-20260823`.
