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
(Cas 40, Abs 40, Del 57, Cas+Abs+Del **137**, Agg 7, Tr 62, ER 97). Branch
best as of 2026-08-23 (commit after `a20aee6`, catalog-aware extraction +
live selector): **312/694** (Cas 50, Abs 37, Del 64, Cas+Abs+Del **151**).
Keep a change only if Cas+Abs+Del beats 151, or Cascade rises without giving
Deletion back.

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
  official-score it. Standing `continuous_projection` overlap at rule ingest
  (unpaid retrieve
  `target/bench-runs/meme-filler32k-standing-derive-current-20260819`) did
  not move Cas/Abs/Del packing contracts vs that catalog run: Deleted 52,
  Unsupported 138, Supported 959, `outside_validity_window` 1427. 128 body
  diffs were SetState version hashes only. Do not official-score it. Those
  packing outcomes stay `on_change` (no fabricated trigger change). Next
  write-time lever is current-state retrieval, not another packing slice.
- 2026-08-20/21 MemoryStress (product generalization check, not MEME): the
  60/300 baseline `target/bench-runs/memorystress-full-20260819` fails on the
  write side, not retrieval. The slot-binder's claim bindings are never applied
  (`ManualClaimInput` has no `slot_id`), so claim slots are canonical
  `(entity, predicate)` and under-merged; the 70-version "mega-slots" are
  canonical-surface `derive_value`/`mark_unsupported` rule chains copying a busy
  trigger's value down 2-4 hops. 210/726 answer-target blocks were
  rule-originated `unsupported` (refuse) with the direct assertion hidden and
  its raw spans withheld. Implemented: `ClaimRecord.slot_facet` /
  `StateRecord.slot_facet` (proposed bindings under another surface are
  co-current facets; `bind_rule_endpoints` adopts a slot's surface only for
  identity-proven bindings) and `ResolvedAnswerSlot.overridden_direct_assertion`
  (rule-originated derived/unsupported targets pack the overridden direct
  assertion as `asserted_text` + proof spans, never a `value:` line). Unpaid
  validation via the offline replay resolver
  (`tools/finch_memory_replay_resolver.py`, binder replayed by `candidates`,
  selector by question; zero API calls): facets alone changed 0 packets;
  overridden assertions changed 123/300 packets (266/762 target blocks, 230
  of them unsupported-by-rule). Runs:
  `target/bench-runs/memorystress-facets-20260820`,
  `target/bench-runs/memorystress-overridden-final-20260821`; compare with
  `tools/finch_memorystress_compare_packing.py`. Paid gpt-4o answer + Omega
  grade on the final replay: **65/300 (21.7%)** vs 60/300 baseline
  (`.../memorystress-overridden-final-20260821/omega_protocol/metrics.json`);
  among the 123 changed packets correct went 9→13, so exposing the overridden
  assertion under a `refuse` contract recovers little. The remaining lever is
  upstream: the rule-originated `unsupported`/derived states themselves
  (extracted `derive_value`/`mark_unsupported` chains firing on unrelated
  triggers), i.e. rule admission and bounded propagation, not packing.
  Same day, rule admission: `retract_birth_inconsistent_derive_rules` (a
  `derive_value` rule whose projection at its own start contradicts a direct
  assertion of its target is retracted) cut derived claims 1,090→609 and
  graded **74/300 (24.7%)** (`target/bench-runs/memorystress-birth-20260821`;
  cross_agent 4→9, cold_start 0→3). Remaining refusal mass is rule-applied
  `unsupported` (217/227 unsupported targets; `missing_trigger` 123 outcomes).
  Follow-ups the same day: on_change transitions ignore a token-subset
  refinement of the trigger value (76/300); missing-trigger invalidation is
  scoped to `derive_value` rules (`mark_unsupported` waits for an observed
  transition; 74/300, no packing change); rule endpoint bindings rebind to
  their own surface when the surface has claim evidence and the proposal has
  none (78/300, no packing change). Root cause of 91/92 all-refuse cases is
  now pinned: 5 extractor `any_active_slot_for_subject` `mark_unsupported`
  rules over `user` on volatile triggers (`user/wants` restated every
  session). The store already rejects the continuous form and the on_change
  form is a kept contract (`…structured_generic_target` test); the remaining
  fix is the extractor contract (explicit subject-wide statements only), a
  paid re-extraction. Do not add a store-side wildcard cutoff heuristic.
  Superseded the same day by a principled store rule: a subject-wide
  (`any_active_slot_for_subject`) rule whose own target surface has claim
  evidence is demoted to `exact_slot` (evidence fixes scope; placeholder
  generic targets stay wildcard, so `…structured_generic_target` and
  `generic_fallback…` contracts hold). Plus selector-less fallback reads only
  the top vector slot as answer target. Result **113/300 (37.7%)**
  (`target/bench-runs/memorystress-wildcard-20260821`), above Omega's 32.7%
  with the same gpt-4o protocol; refuse blocks 103→5, 98 cases flipped
  unsupported→supported. 2026-08-22: coverage state after the answer targets
  is capped at half of the remaining budget so retrieved evidence keeps the
  rest (`memorystress-coverage-20260822`: truncated 92→10, **114/300**).
  Current-view answer targets also carry their non-authoritative version
  history (`SlotHistory`, support view stays Current;
  `memorystress-history-20260822`: **116/300**, contradiction 17→19).
  Full session progression 60→65→74→76→78→81→113→114→116 with zero extractor,
  binder, or selector re-runs. Re-running only the selector live
  (gpt-4.1-mini, fresher catalogs; `memorystress-selector-live-20260822`)
  changed 116 target sets but scored 115/300 — selector choice is not moved
  by cleaner catalogs at this model. A larger selector model was tried once
  and scored worse (105/300); the internal model is now pinned to
  gpt-4.1-mini in `tools/finch_memory_openai_command.py` — do not change it.
  Instrument ceiling (oracle: gpt-4o reads only the planted sessions, same
  grader; benchmark metadata only, never Finch input):
  `target/bench-runs/memorystress-oracle-ceiling-20260822` **232/300 (77.3%)**.
  Finch 116/300 is ~50% of achievable; the gap is write-side identity and the
  needle tail, not the answer/grade protocol. Miss attribution (116 run, 184
  wrong): 92 planted turn neither retrieved nor in the slot catalog (reach),
  49 span retrieved but state not surfaced, 34 right state packed as coverage
  with a neighbor slot as target, 7 target right (reader), 2 no claim
  extracted. Re-extraction/binder identity would touch only the 34+49 pool
  with no proof of merges (2,052/2,285 binder claim bindings lack identity
  evidence) — not worth paid runs without new evidence.
  MEME packing impact of the MemoryStress slices (unpaid replay vs
  `meme-filler32k-same-subject-lifecycle-catalog-20260819`,
  `meme-filler32k-memorystress-slices-replay-20260822`): 317 packets changed;
  Deleted 52→36, Unsupported 138→93, Supported 959→1025. 40 refuse→answer came
  from the top-1 fallback dropping a same-subject tombstone/unsupported vector
  slot (fixed: fallback promotes any tombstone/unsupported vector candidate
  to a target; `meme-filler32k-fallback-lifecycle-replay3-20260822`: Deleted
  54, Unsupported 107, Supported 993 vs baseline 52/138/959; MemoryStress
  `memorystress-fallback-lifecycle2-20260822` 110/300 with only 4/300
  packets changed — gpt-4o answer noise; identical-packet runs scored
  114–117, so treat ±5 as the noise band). The
  remaining ~55 refuse→answer and ~37 answer→refuse come from the
  rule-scoping slices themselves. **Official MEME on this branch
  (`meme-official-filler32k-memorystress-slices-vector-20260822-judge`):
  253/694 — Abs 11 (was 40), Cas 11 (was 40), Del 65 (was 57), Agg 6, Tr 61,
  ER 99; Cas+Abs+Del 87 vs 137.** The MemoryStress slices (rule endpoint
  rebinding to own surface, birth-consistency retraction, missing-trigger
  scoped to derive_value, wildcard demotion, overridden assertions in
  packets) are MEME-negative as a set; bisect before keeping any on a MEME
  branch. Official answer+judge from already-packed contexts costs ~$3.
  Bisect (branch `bisect/meme-recovery`): reverting those five slices while
  keeping facets, lifecycle fallback, coverage cap, and target history scores
  **300/694 — Abs 36, Cas 35, Del 63** (`meme-official-filler32k-bisect-armA-revert5-vector-20260822-judge`),
  i.e. the kept slices are MEME-neutral. Endpoint rebinding and
  missing-trigger/refinement scoping changed zero MemoryStress packets and
  stay reverted; wildcard demotion, birth-consistency, and overridden
  assertions are re-tested one at a time. Arm B (wildcard demotion only):
  **298/694 — Abs 35, Cas 35, Del 65** → MEME-neutral, keep. Arm C
  (birth-consistency retraction only): **279 — Cas 13**, Abs 34, Del 64 → the
  Cascade killer (a "from now on Y follows X" rule is legitimately stated
  while Y's current value differs); permanently out. Arm D (overridden
  direct assertions in packets): **279 — Abs 15**, Cas 36, Del 61 → the
  Absence killer (the reader answers from `asserted_text`); feature removed.
  Final: five reverts + wildcard demotion, with facets, lifecycle fallback,
  coverage cap, and target history kept — official **296/694 — Abs 35,
  Cas 35, Del 62** (`meme-official-filler32k-bisect-final-vector-20260822-judge`),
  parent-level within noise (arms A/B/final: 300/298/296). Identity arms
  2026-08-23: admitting binder claim proposals (`admit_bound_claim_slots`,
  alias synthesis) 298 — no change, because the bench already applies binder
  bindings by rewriting claim surfaces (`normalize_extractor_slot_references`)
  and the binder binds only 5% of claims; same-subject predicate token-subset
  identity 301 — no change and unsafe (114/4,454 binds, some wrong), reverted.
  Cas/Abs `outside_validity_window` (84) is predicate-surface splitting by the
  extractor itself (`residence` vs `residence location`); the identity
  extractor emits aliases only on explicit statements (2/100 episodes) by
  design. Next lever, running 2026-08-23: catalog-aware extraction
  (`extractor-v30-catalog-aware`: the extractor request carries the memory's
  existing `subject / predicate` surfaces and must reuse a known surface for
  the same attribute of the same entity; the slot-binder pass is off for v30).
  Run `target/bench-runs/meme-filler32k-catalog-aware-20260823` (paid
  extractor/identity/repair ≈ $15 actual, 5,231 live calls; selector
  replayed; official judge): **302/694 — Cas 49 (35), Abs 30 (38), Del 63,
  Tr 60, ER 97, Agg 3**. Cascade `real` passes 28→44 (never_knew 36→23);
  Absence `real` unchanged at 22, the drop is `trivial` passes 16→8 (Finch now
  knows the pre-change value more often). Cas+Abs+Del 142 vs 137 → kept.
  Activation-failure reasons are now split (`no_prior_value`,
  `no_value_change`); Cas/Abs `outside_validity_window` fell 72→~10 on this
  run. Caveat: that run replayed the baseline's selector picks by question;
  with reused surfaces the picked slot ids no longer existed, so 1,023/1,188
  questions fell back to vector targets (234 in the parent run) — the 302 is
  with a mostly-broken selector. Re-scored with the selector live
  (`meme-filler32k-catalog-aware-liveselector-20260823`, ~$11 selector + $3
  judge): **312/694 — Abs 37, Cas 50, Del 64, Tr 59, ER 99, Agg 3**
  (Cas+Abs+Del 151 vs 137; fallback questions 180 vs 234). New branch best
  (`meme-official-filler32k-catalog-aware-liveselector-vector-20260823-judge`).
  Rule for future replays: any change to slot identity invalidates replayed
  selections; score with a live selector.
- 2026-08-22 diagnosis of the 312 run (free; packed contexts + extractor
  caches + a zero-cost re-ingest with slot/entity diagnostics,
  `target/bench-runs/meme-filler32k-diag-20260822`; claim rows now carry
  `slot_id`/`subject_entity_id`, rule rows carry endpoint slot/entity ids):
  of 593 extracted rules only 162 have a trigger slot that changes after the
  rule; 78 are self-loops (trigger == target), 65 triggers and 163 targets
  bind to slots with no claims. 306 claims were dropped as
  `conditional_not_current`; only 58 are consumed by a fixed-value rule, 163
  are valued claims a no-value dependency rule names as its target (the
  slot's current assertion mislabelled "conditional", e.g. `home_type =
  condo`), 85 have no rule at all. Rule endpoints were absent from the
  extractor's known-slot catalog, so later changes of an endpoint attribute
  opened new surfaces (pl_001 `health condition` → `medical_condition`).
  Fixes: rule endpoints join `canonical_slot_binding_contexts`; primary
  self-loop rules are dropped before the repair pass; valued conditional
  claims named as no-value dependency targets stay current. Arm A
  (`meme-filler32k-v31a-20260822`: self-loop + conditional fixes, replayed
  selector) and arm B (`meme-filler32k-v31-endpoints-20260822`: + catalog
  endpoints, live selector) record the effect. Arm A scored 308/694 (Abs 21,
  Cas 64, Del 63) but 515/1188 packets fell back (vs 180): the replayed picks
  no longer matched the catalogs once ~160 claims were restored, so A is not
  a clean read (Abs trivial passes 14→3, knew_but_failed 83→95 — the values
  are now known but the rules still do not fire). Arm B (all three, live
  selector, 178 fallbacks) scored **305/694** (Abs 26, Cas 60 with 39
  `trivial`, Del 58, Agg 2): the valued-conditional restore was too broad —
  conditional claims named by a no-value `derive_value` rule are the stated
  outcome ("will change to yoga 2x/week"), and restoring them created
  co-current values (Cas accidental passes, Abs/Del losses). Only 58
  extract batches re-ran under the endpoint catalog, yet they yielded 669
  claims vs 845 for the same events, and rule firing did not improve
  (applied:derived 49→36, no_rule 31→47): any request perturbation
  re-rolls the extractor, so single-run comparisons of re-extraction arms
  are ±5–10 per task. Decisions: catalog endpoints reverted; the
  conditional restore is limited to `mark_unsupported` targets (an action
  with no outcome value cannot make its target conditional); self-loop drop
  kept. `tools/finch_memory_replay_resolver.py` now re-maps replayed
  selector picks by slot surface (subject/predicate/entity), so store- and
  bench-side changes that keep extraction requests identical can be scored
  deterministically for ~$3 (arm C `meme-filler32k-v31c-20260823`) — this
  did NOT work: C scored 294 with 422 fallbacks because the selector's
  candidate catalog itself changes when rules change, so replayed picks name
  slots that are no longer offered. Any store-side change needs the live
  selector (~$11). Arm D (`meme-filler32k-v31d-liveselector-20260823`:
  self-loop drop + mark_unsupported-only conditional restore, extraction
  identical to the 312 run, live selector, 176 fallbacks) scored **299/694**
  (Abs 26, Cas 45, Del 65) — a clean loss vs 312 (Abs 37, Cas 50, Del 64).
  Both bench-side fixes were reverted; product code is back at the 312
  state (`a20aee6`) plus diagnostics rows. Remaining from this wave:
  claim/rule diagnostic columns, the surface-aware replay resolver, and
  `tools/finch_memory_claude_command.py` (claude -p backend; see arm E).
- **Arm E — extractor model swap (2026-08-23).** First 10 episodes (110
  cases, `--limit 110`), identical pipeline, only the extractor model
  changed to Claude Opus through `claude -p` (logged-in account, no API
  key; `tools/finch_memory_claude_command.py extractor --model opus
  --effort medium`, same prompts/schemas, `--json-schema` structured
  output, 4 stream workers, ~55 s/batch). Same 10 episodes, same
  reader/judge: gpt-4.1-mini extractor **29/65** (Abs 5/11, Cas 4/14,
  Del 6/10, Tr 4/10, ER 10/10, Agg 0/10) vs Opus extractor **41/65**
  (Abs 10/11, Cas 7/14, Del 8/10, Tr 6/10, ER 9/10, Agg 1/10). On the
  same 103 extraction batches Opus emitted 0 self-loop rules (4.1-mini:
  23), 29 rules carrying the outcome value (13), 45 rules total (127,
  mostly junk). Runs: `target/bench-runs/meme-filler32k-claude-opus-10ep-20260823`,
  judge `meme-official-filler32k-claude-opus-10ep-vector-20260823-judge`
  (export needs `--diagnostic-non-headline` for a subset; headline
  exports must be all 100 episodes). Conclusion: extraction quality is
  model-bound, not harness-bound. A full run costs ~3.5–4 h of Opus
  subscription time (~1,700 `claude -p` calls) + ~$14 OpenAI (live
  selector + judge).
- **Full Opus-medium extractor run (2026-08-23): 454/694 (65.4%)** — Abs
  102/130, Cas 114/164, Del 70/100, Tr 67/100, ER 93/100, Agg 8/100;
  passes are real (Abs real 101, Cas real 112), fallback packets 119.
  Extraction: 480 rules, 0 self-loops, 262 with outcome values, 11,981
  claims; 1 batch refused by the `[cyber]` safety filter and replaced by
  an empty batch (`_claude_error_fallback` in
  tools/finch_memory_claude_command.py). Same product code as the 312 run
  (`b30ff81`); only the extractor model changed (claude -p opus, effort
  medium). Run: `target/bench-runs/meme-filler32k-claude-opus-med-full-20260823`,
  judge `meme-official-filler32k-claude-opus-med-full-vector-20260823-judge`.
  vs parent 303 and best gpt-4.1-mini 312. Effort low is untested (run
  stopped early at user request for medium).
- **Set-view fix (2026-08-23): 459/694, new best** (tag
  `meme-opus-setview-459-20260823`). A set read over scalar history lists
  every value the slot has held (projection.rs: synthesized members +
  history/support for Set targets). Same Opus extraction from cache, live
  selector: Agg 8→11, Del 70→72, Tr 67→68, Abs 102→101, Cas/ER unchanged.
  Remaining Agg mass is extraction-side: distinct activity attributes
  (hobby/sports/club) collapse into one surface and some values are never
  extracted at all.
- **Determinism A/A (2026-08-23, this branch at `0798f53`):** two-process
  cache-only replays of the setview run are structurally identical —
  extractions 20,906/20,906 and projection traces 1,188/1,188 byte-equal
  (volatile fields masked), 3/3,564 packed contexts differ only in the 4th
  decimal of keyword/hybrid span scores (float summation order; vector mode
  0 diffs). The BTreeMap `by_target` propagation fix is present; all 8
  `chunks(MAX_CONTAINS_FILTER_VALUES)` sites take sorted input. Harness:
  scratchpad `aa_test.sh`, runs `target/bench-runs/meme-aa{1,2}-20260823`.
- **Selector fast path (2026-08-24):** measurement on the 459 run showed
  vector and lexical retrieval agree on the top slot for 600/1188 questions
  and the live selector picked exactly that slot 417/433 single-target
  times. Gate = modalities agree AND `slot_state_version_count(slot) <= 1`
  (full history — gating on visible temporal_state alone cost Tracking 6
  points in fastpath v1, 456). v2: **457/694** with 420/1188 reads skipping
  the selector call (Tr 67, Del 70, rest = baseline; within reader/judge
  rerun noise of 459). The gain was MEME-specific, so the fast path is not
  part of the system: the selector always runs when claims are packed. What
  remains is `query_current_state_slot_rankings` and the `slot_rankings`
  diagnostics on packed rows. Runs `meme-fastpath-20260823` (v1),
  `meme-fastpath2-20260824` (v2).
- **Routed extraction (2026-08-24): 42/65 on the 10-episode subset** —
  equals pure Opus (41/65) with only 23/212 batches (11%) escalated.
  `tools/finch_memory_routed_claude_command.py`: Haiku extracts every
  batch; a batch re-runs on Opus only when Haiku's own output contains
  rules, corrections, or conditional claims (no text classifiers, no
  benchmark fields). The 5 "missed" Opus-rule batches in the signal audit
  were filler noise where Opus over-extracted generic-knowledge rules —
  Haiku's silence was correct. Run
  `target/bench-runs/meme-filler32k-routed-10ep-20260824`.
- **Set-cardinality prompt experiment (2026-08-24): negative, reverted.**
  Teaching the extractor to label coexisting values as `relationship`
  (which already accumulates via `is_projectable_set_member`) scored 39/65
  vs routed 42/65: Agg 1→3 but the label over-fired (384 relationship
  claims) and broke wanted supersession (Del 7→5, Abs 10→8) — the same
  Agg/Deletion tradeoff N71 reported. Additive-vs-replacing needs
  finer-than-prompt judgment (fine-tune target). Run
  `target/bench-runs/meme-filler32k-setcard-10ep-20260824`; prompt and
  `EXTRACTOR_PROMPT_VERSION` reverted to extractor-v30-catalog-aware.
- **Tuned-reader diagnostic (2026-08-25, NON-OFFICIAL):** replacing the
  official bare answer prompt with a general memory-consumption contract
  (trust state packets, refuse on deleted/unsupported, enumerate members)
  on the identical 459 packing scored **458/694** — every task within ±1.
  The packets already carry the reasoning; reader prompt tuning adds
  nothing. Remaining failures are memory-content, not reader
  comprehension. Tool `tools/finch_memory_meme_answer_tuned_diagnostic.py`,
  run `meme-tunedreader-DIAGNOSTIC-20260825`. Never report as official.
- **MemoryStress routed-Opus run (2026-08-25): 71/300 — inconclusive-negative.**
  Down in every category vs the 102/300 prior (4.1-mini extractor, pre-fastpath
  code): cold 2/16, contra 10/56, cross 9/32, fact 24/80, pref 8/35,
  single 10/47, temporal 8/34. Two variables changed at once (routed Claude
  extractor AND the MEME-validated selector fast path in the binary); the
  uniform drop points at the fast path misfiring on MemoryStress's
  1,000-session catalogs. Do NOT quote a MemoryStress number from this
  config; gate the fast path per benchmark before re-running. Run
  `target/bench-runs/memorystress-routed-20260824` (~34 h subscription
  extraction).
- **LongMemEval-S stratified slice (2026-08-29): 28/60 (47%)** — 10 per
  question type, DeepSeek extractor (~$25 credits), Finch reader
  gpt-4.1-mini, gpt-4o judge, fast path OFF, store3 code. Per type:
  needle 9/10, knowledge-update 6/10, assistant 5/10, preference 3/10,
  multi-session 3/10, temporal 2/10; abstention 3/8. Pattern matches MEME:
  single-fact state strong, cross-session synthesis + temporal reasoning
  weak. Dataset slice `target/bench-data/longmemeval_s_stratified60.json`
  (the full dataset is SORTED BY TYPE — never use --limit for slices).
  Judge purpose now allows gpt-4o (memory-side pin unchanged). Run
  `lme-s-deepseek-strat60-20260828`.
- **Cursor Grok 4.6 subset (2026-08-26): 37/65** (Abs 8, Cas 3(!), Del 7,
  Tr 7, ER 10, Agg 2) via `tools/finch_memory_cursor_command.py`
  (cursor-agent, non-fast, high effort, 10 workers). Ties DeepSeek, beats
  Haiku, loses to Opus 41 — Cascade collapse despite a perfect single-batch
  probe. Full run not launched per beat-Opus rule. Campaign summary:
  docs/finch-memory-campaign-summary-20260826.md.
- **gpt-4.1-mini on store3 code (2026-08-26): 302/694** — LOWER than its
  pre-fixes 312 (Abs 26 vs 37, Cas 45 vs 50, Del 67 vs 64, Agg 2, ER 99,
  Tr 63). Key finding: the store fixes COMPOUND with extraction quality —
  Opus +23, mini −10. Preference co-currency accumulates mini's noisy
  claims instead of superseding them; precise extraction is a precondition
  for co-current state. Full-run grid on identical store3 code:
  mini 302 / DeepSeek 420 / Opus 477. Run
  `target/bench-runs/meme-mini-store3-full-20260826`.
- **DeepSeek V4 Flash full run (2026-08-25): 420/694 (60.5%)** on the
  store3 code (Opus = 477 on the same code): Abs 82, Cas 101, Del 60,
  Tr 69, ER 98, Agg 10. Extractor `tools/finch_memory_fireworks_command.py`
  (Fireworks, json_object+schema, 24k output cap — reasoning tokens eat
  ~4k/call; an 8k cap silently truncates to empty rule arrays). Actual
  usage 1,571 calls, 11.0M in / 11.9M out ≈ $28 Fireworks + $14 OpenAI.
  Probe gotcha: an early "0 rules" verdict came from probing a batch with
  no dependency statements — probe the batch containing the behavior.
- **Store-fixes arm (2026-08-25): 477/694 (68.7%), NEW BEST** (tag
  `meme-store3-477-20260825`). Three product fixes on the cached Opus
  extraction + fast path: (1) preference values are co-current set members
  (`claim_projection_key` + `is_projectable_set_member` include
  Preference) — Agg 11→23, ER 93→100; (2) retroactive on_change windows: a
  rule stated after the trigger's transition governs a target asserted
  before it (`rule_activation_evidence_with_reason_for_target`,
  `retroactively_governs` gates) — Cas 114→116; (3) alias-aware
  `rules_for_target_slot` (alias surfaces join the target filter). Del 72,
  Abs 100, Tr 66 (noise). Run `meme-store3-20260825`; note: two arm
  instances collided first (Fjall corruption) — always verify a single
  instance per run dir. (same pipeline/judge):
  gpt-4.1-mini 29/65, claude-haiku 35/65 (0 self-loops, 37 rules),
  claude-opus 41/65 (0 self-loops, 45 rules). Haiku extrapolates to ~375
  full-run. N71 discloses only the protocol models (gpt-4.1-mini answerer,
  gpt-4o judge) and withholds its memory-side models ("How we achieve them
  stays ours"). Haiku run:
  `target/bench-runs/meme-filler32k-claude-haiku-10ep-20260823` (subset
  export needs `--diagnostic-non-headline`, judge run manually). MemoryStress v29 caches no longer match (`extractor-v30`); a MemoryStress
  number on this build needs a paid re-extraction (~$5–10). The
  top-1 fallback
  was then also restored to the parent's all-vector-targets behavior (bench
  contract test: the unsupported-after-change packet must keep the old
  value's raw span; a lone fail-closed target withheld it):
  `meme-official-filler32k-bisect-final2-vector-20260822-judge` **298/694 —
  Abs 39, Cas 36, Del 61** (Cas+Abs+Del 136 vs 137). MemoryStress on the
  same build: `memorystress-final2-20260822` **102/300 (34.0%)** — still above
  Omega's 32.7% with the same gpt-4o protocol (116 was with the three
  MEME-harmful slices). Keep rule: MEME Cas/Abs/Del first; MemoryStress is a
  generalization check.
  **MemoryStress-best config is preserved**: tag `memorystress-v38-116-20260822`
  (commit 2b22796, run `target/bench-runs/memorystress-history-20260822`,
  116/300 = 38.7%) and `memorystress-v38-117-20260822` (commit 409e628,
  `memorystress-fallback-lifecycle-20260822`). Those commits include the
  birth-consistency retraction, overridden-assertion packets, and top-1
  fallback that cost MEME Abs/Cas; reuse them only on a MemoryStress-specific
  branch, never on the MEME line. Next paid step: extractor contract for
  subject-wide rules + `ManualClaimInput.slot_id` passthrough with
  identity-proven, fail-closed binding (re-extraction ~$35).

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
