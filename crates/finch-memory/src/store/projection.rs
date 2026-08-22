use super::*;

fn state_read_selection_views(
    selections: &[StateReadSelection],
) -> ZResult<HashMap<MemoryId, StateReadView>> {
    let mut views = HashMap::new();
    for selection in selections {
        if selection.slot_id.trim().is_empty() {
            return Err(Status::invalid_argument(
                "state read selection requires a non-empty slot_id",
            ));
        }
        if let Some(existing) = views.insert(selection.slot_id.clone(), selection.view) {
            if existing != selection.view {
                return Err(Status::invalid_argument(format!(
                    "state read selection repeats slot {} with conflicting views",
                    selection.slot_id
                )));
            }
        }
    }
    Ok(views)
}

fn state_read_selection_plan(
    selections: &[StateReadSelection],
) -> ZResult<(HashMap<MemoryId, StateReadView>, HashSet<MemoryId>)> {
    let views = state_read_selection_views(selections)?;
    let targets = selections
        .iter()
        .filter(|selection| matches!(selection.role, StateReadRole::AnswerTarget))
        .map(|selection| selection.slot_id.clone())
        .collect::<HashSet<_>>();
    if !views.is_empty() && targets.is_empty() {
        return Err(Status::invalid_argument(
            "state read selections require at least one answer_target",
        ));
    }
    Ok((views, targets))
}

fn state_record_visible_for_read_view(kind: StateRecordKind, view: StateReadView) -> bool {
    match view {
        StateReadView::Current | StateReadView::Timeline => true,
        StateReadView::Set => matches!(
            kind,
            StateRecordKind::Set
                | StateRecordKind::Tombstone
                | StateRecordKind::Unsupported
                | StateRecordKind::Rule
        ),
    }
}

impl AnswerReadyStateProjection {
    pub fn resolved_answer_slots(&self) -> Vec<ResolvedAnswerSlot> {
        let mut resolved = self
            .support
            .slots
            .iter()
            .map(|support| {
                let claims = self
                    .claims
                    .iter()
                    .filter(|claim| claim_slot_lifecycle_key(claim) == support.slot_id)
                    .collect::<Vec<_>>();
                let current_claim = claims.iter().copied().reduce(|current, candidate| {
                    if claim_is_newer(candidate, current) {
                        candidate
                    } else {
                        current
                    }
                });
                let set_state = self
                    .set_states
                    .iter()
                    .filter(|state| state.slot_id.as_ref() == Some(&support.slot_id))
                    .max_by_key(|state| (state.valid_from_ms, state.observed_at_ms, &state.id));
                let history = self
                    .slot_histories
                    .iter()
                    .find(|history| history.slot_id == support.slot_id);

                let subject = support
                    .subject
                    .clone()
                    .or_else(|| current_claim.and_then(|claim| claim.subject.clone()))
                    .or_else(|| set_state.and_then(|state| state.subject.clone()))
                    .or_else(|| history.and_then(|history| history.subject.clone()));
                let predicate = support
                    .predicate
                    .clone()
                    .or_else(|| current_claim.and_then(|claim| claim.predicate.clone()))
                    .or_else(|| set_state.and_then(|state| state.predicate.clone()))
                    .or_else(|| history.and_then(|history| history.predicate.clone()));
                let state_kind = match support.state {
                    AnswerSupportState::Deleted => Some(StateRecordKind::Tombstone),
                    AnswerSupportState::Unsupported => Some(StateRecordKind::Unsupported),
                    AnswerSupportState::Supported if set_state.is_some() => {
                        Some(StateRecordKind::Set)
                    }
                    AnswerSupportState::Supported => current_claim.map(claim_state_record_kind),
                    AnswerSupportState::NoEvidence => None,
                };
                let facets = resolved_slot_facets(&claims);
                let distinct_supported_values = facets
                    .iter()
                    .filter(|facet| matches!(facet.support_state, AnswerSupportState::Supported))
                    .filter_map(|facet| facet.value.as_deref().map(canonical_slot_part))
                    .collect::<HashSet<_>>();
                // Several co-current supported facets with different values mean the store has
                // no evidence that one replaced the others; expose the facets, not a guess.
                let current_value = (matches!(support.state, AnswerSupportState::Supported)
                    && distinct_supported_values.len() <= 1)
                    .then(|| current_claim.and_then(|claim| claim.object_value.clone()))
                    .flatten();
                let members = if matches!(support.state, AnswerSupportState::Supported) {
                    set_state
                        .map(|state| state.members.clone())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };

                let source_claim_ids = support.source_claim_ids.clone();
                let source_claim_id_set = source_claim_ids
                    .iter()
                    .map(String::as_str)
                    .collect::<HashSet<_>>();
                let mut dependency_rule_ids = Vec::new();
                let mut dependency_trigger_slot_ids = Vec::new();
                let mut frontier = vec![support.slot_id.clone()];
                let mut visited_slots = HashSet::new();
                while let Some(target_slot_id) = frontier.pop() {
                    if !visited_slots.insert(target_slot_id.clone()) {
                        continue;
                    }
                    for outcome in &self.rule_outcomes {
                        let applied = matches!(
                            outcome.status,
                            RuleResolutionStatus::AppliedDerived
                                | RuleResolutionStatus::AppliedUnsupported
                        );
                        let resolves_visible_target = target_slot_id != support.slot_id
                            || outcome
                                .resolved_claim_id
                                .as_deref()
                                .is_some_and(|claim_id| source_claim_id_set.contains(claim_id));
                        if applied
                            && outcome.target_slot_id.as_ref() == Some(&target_slot_id)
                            && resolves_visible_target
                        {
                            dependency_rule_ids.push(outcome.rule_id.clone());
                            if let Some(trigger_slot_id) = outcome.trigger_slot_id.clone() {
                                dependency_trigger_slot_ids.push(trigger_slot_id.clone());
                                frontier.push(trigger_slot_id);
                            }
                        }
                    }
                }
                dependency_rule_ids.sort();
                dependency_rule_ids.dedup();
                dependency_trigger_slot_ids.sort();
                dependency_trigger_slot_ids.dedup();

                let (valid_from_ms, valid_to_ms) = current_claim
                    .map(|claim| (claim.valid_from_ms, claim.valid_to_ms))
                    .or_else(|| set_state.map(|state| (state.valid_from_ms, state.valid_to_ms)))
                    .unwrap_or((None, None));

                ResolvedAnswerSlot {
                    slot_id: support.slot_id.clone(),
                    read_view: support.view,
                    support_state: support.state,
                    state_kind,
                    subject,
                    predicate,
                    current_value,
                    members,
                    facets,
                    overridden_direct_assertion: self
                        .overridden_direct_claims
                        .iter()
                        .filter(|claim| claim_slot_lifecycle_key(claim) == support.slot_id)
                        .map(|claim| resolved_slot_facets(&[claim]))
                        .find_map(|facets| facets.into_iter().next()),
                    source_claim_ids,
                    source_span_ids: support.source_span_ids.clone(),
                    dependency_rule_ids,
                    dependency_trigger_slot_ids,
                    valid_from_ms,
                    valid_to_ms,
                }
            })
            .collect::<Vec<_>>();
        resolved.sort_by(|a, b| a.slot_id.cmp(&b.slot_id));
        resolved
    }
}

/// Claims whose lifecycle state a dependency rule produced rather than evidence asserting it.
fn claim_is_rule_originated(claim: &ClaimRecord) -> bool {
    claim.asserted_by == crate::DERIVED_STATE_ASSERTED_BY
        || claim.asserted_by == "dependency_resolution"
}

/// A direct, affirmative, still-active assertion that a rule-originated state may have overrode.
fn claim_is_overridable_direct_assertion(claim: &ClaimRecord) -> bool {
    crate::is_direct_state_claim(claim)
        && claim.asserted_by != "dependency_resolution"
        && matches!(claim.status, MemoryStatus::Active)
        && matches!(claim.polarity, ClaimPolarity::Affirmative)
        && claim.object_value.is_some()
}

/// One entry per surface facet projected for a slot family, newest first.
fn resolved_slot_facets(claims: &[&ClaimRecord]) -> Vec<ResolvedSlotFacet> {
    let mut by_facet = BTreeMap::<String, Vec<&ClaimRecord>>::new();
    for claim in claims {
        by_facet
            .entry(claim_facet_lifecycle_key(claim))
            .or_default()
            .push(claim);
    }
    let mut facets = by_facet
        .into_values()
        .filter_map(|group| {
            let newest = group.iter().copied().reduce(|current, candidate| {
                if claim_is_newer(candidate, current) {
                    candidate
                } else {
                    current
                }
            })?;
            let support_state = support_state_for_claim_refs(&group, false);
            let mut claim_ids = group.iter().map(|claim| claim.id.clone()).collect::<Vec<_>>();
            claim_ids.sort();
            claim_ids.dedup();
            let mut source_span_ids = group
                .iter()
                .flat_map(|claim| claim.source_span_ids.iter().cloned())
                .collect::<Vec<_>>();
            source_span_ids.sort();
            source_span_ids.dedup();
            Some(ResolvedSlotFacet {
                subject: newest.subject.clone(),
                predicate: newest.predicate.clone(),
                support_state,
                state_kind: Some(claim_state_record_kind(newest)),
                value: matches!(support_state, AnswerSupportState::Supported)
                    .then(|| newest.object_value.clone())
                    .flatten(),
                state_text: Some(newest.claim_text.clone()),
                claim_ids,
                source_span_ids,
                valid_from_ms: newest.valid_from_ms,
                valid_to_ms: newest.valid_to_ms,
            })
        })
        .collect::<Vec<_>>();
    facets.sort_by(|a, b| {
        b.valid_from_ms
            .cmp(&a.valid_from_ms)
            .then_with(|| a.predicate.cmp(&b.predicate))
            .then_with(|| a.claim_ids.cmp(&b.claim_ids))
    });
    facets
}

impl MemoryStore {
    /// For each answer-target slot whose current claim is rule-originated, the newest direct,
    /// affirmative, active claim it overrode (valid at `at_ms`).
    fn overridden_direct_claims_for_targets(
        &self,
        scope: &MemoryScope,
        answer_target_slot_ids: &HashSet<MemoryId>,
        rule_originated_slot_ids: &HashSet<MemoryId>,
        projected_claims: &[ClaimRecord],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        let mut current_by_slot = HashMap::<String, &ClaimRecord>::new();
        for claim in projected_claims {
            let key = claim_slot_lifecycle_key(claim);
            if !answer_target_slot_ids.contains(&key) {
                continue;
            }
            current_by_slot
                .entry(key)
                .and_modify(|current| {
                    if claim_is_newer(claim, current) {
                        *current = claim;
                    }
                })
                .or_insert(claim);
        }
        let rule_overridden_slot_ids = current_by_slot
            .iter()
            .filter(|(slot_id, claim)| {
                claim_is_rule_originated(claim) || rule_originated_slot_ids.contains(*slot_id)
            })
            .map(|(slot_id, _)| slot_id.clone())
            .collect::<HashSet<_>>();
        if rule_overridden_slot_ids.is_empty() {
            return Ok(Vec::new());
        }
        let versions =
            self.scan_claim_versions_for_slot_ids(scope, &rule_overridden_slot_ids, usize::MAX, at_ms)?;
        let corrections = self.scan_claim_corrections_for_claims(scope, &versions, at_ms)?;
        let versions = apply_corrections_to_claims(versions, &corrections, at_ms);
        let mut newest_direct = HashMap::<String, ClaimRecord>::new();
        for claim in versions {
            if !claim_is_overridable_direct_assertion(&claim) {
                continue;
            }
            let key = claim_slot_lifecycle_key(&claim);
            let Some(current) = current_by_slot.get(&key) else {
                continue;
            };
            if claim.slot_facet != current.slot_facet || !claim_is_newer(current, &claim) {
                continue;
            }
            newest_direct
                .entry(key)
                .and_modify(|best| {
                    if claim_is_newer(&claim, best) {
                        *best = claim.clone();
                    }
                })
                .or_insert(claim);
        }
        let mut out = newest_direct.into_values().collect::<Vec<_>>();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }

    pub fn hydrate_answer_ready_state_evidence(
        &self,
        scope: &MemoryScope,
        projection: &AnswerReadyStateProjection,
        retrieved_hits: &[SpanSearchHit],
    ) -> ZResult<Vec<SpanSearchHit>> {
        let mut required_span_ids = projection
            .resolved_answer_slots()
            .into_iter()
            .flat_map(|slot| {
                let overridden = slot
                    .overridden_direct_assertion
                    .as_ref()
                    .map(|facet| facet.source_span_ids.clone())
                    .unwrap_or_default();
                slot.source_span_ids.into_iter().chain(overridden)
            })
            .collect::<Vec<_>>();
        required_span_ids.sort();
        required_span_ids.dedup();

        let retrieved_by_id = retrieved_hits
            .iter()
            .map(|hit| (hit.span.id.as_str(), hit))
            .collect::<HashMap<_, _>>();
        let missing_span_ids = required_span_ids
            .iter()
            .filter(|span_id| !retrieved_by_id.contains_key(span_id.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        let fetched_by_id = self
            .fetch_spans_by_ids(scope, &missing_span_ids, None)?
            .into_iter()
            .map(|span| (span.id.clone(), span))
            .collect::<HashMap<_, _>>();

        let mut hydrated = Vec::with_capacity(retrieved_hits.len() + fetched_by_id.len());
        let mut seen = HashSet::new();
        for span_id in required_span_ids {
            if let Some(hit) = retrieved_by_id.get(span_id.as_str()) {
                hydrated.push((*hit).clone());
                seen.insert(span_id);
            } else if let Some(span) = fetched_by_id.get(&span_id) {
                hydrated.push(SpanSearchHit {
                    span: span.clone(),
                    score: 1.0,
                });
                seen.insert(span_id);
            }
        }
        hydrated.extend(
            retrieved_hits
                .iter()
                .filter(|hit| seen.insert(hit.span.id.clone()))
                .cloned(),
        );
        Ok(hydrated)
    }

    pub fn project_answer_ready_state(
        &self,
        projection_seed: &str,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        claim_limit: usize,
        entity_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<AnswerReadyStateProjection> {
        self.project_answer_ready_state_bitemporal(
            projection_seed,
            scope,
            query_text,
            evidence_hits,
            claim_limit,
            entity_limit,
            BiTemporalQuery {
                valid_at_ms: at_ms,
                transaction_at_ms: None,
            },
        )
    }

    pub fn project_answer_ready_state_for_slots(
        &self,
        projection_seed: &str,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        preferred_slot_ids: &[MemoryId],
        claim_limit: usize,
        entity_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<AnswerReadyStateProjection> {
        let selections = preferred_slot_ids
            .iter()
            .cloned()
            .map(|slot_id| StateReadSelection {
                slot_id,
                view: StateReadView::Current,
                role: StateReadRole::AnswerTarget,
            })
            .collect::<Vec<_>>();
        self.project_answer_ready_state_for_selections(
            projection_seed,
            scope,
            query_text,
            evidence_hits,
            &selections,
            claim_limit,
            entity_limit,
            at_ms,
        )
    }

    pub fn project_answer_ready_state_for_selections(
        &self,
        projection_seed: &str,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        selections: &[StateReadSelection],
        claim_limit: usize,
        entity_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<AnswerReadyStateProjection> {
        self.project_answer_ready_state_bitemporal_for_selections(
            projection_seed,
            scope,
            query_text,
            evidence_hits,
            selections,
            claim_limit,
            entity_limit,
            BiTemporalQuery {
                valid_at_ms: at_ms,
                transaction_at_ms: None,
            },
        )
    }

    pub fn project_answer_ready_state_for_target_and_coverage_selections(
        &self,
        projection_seed: &str,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        target_selections: &[StateReadSelection],
        coverage_selections: &[StateReadSelection],
        claim_limit: usize,
        entity_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<AnswerReadyStateProjection> {
        let mut target_views = state_read_selection_views(target_selections)?;
        let mut selection_views = state_read_selection_views(coverage_selections)?;
        if target_views.is_empty() {
            target_views = selection_views.clone();
        } else {
            selection_views.extend(target_views.clone());
        }
        let target_slot_ids = target_views.keys().cloned().collect::<HashSet<_>>();
        self.project_answer_ready_state_bitemporal_for_slots(
            projection_seed,
            scope,
            query_text,
            evidence_hits,
            &selection_views,
            Some(&target_slot_ids),
            claim_limit,
            entity_limit,
            BiTemporalQuery {
                valid_at_ms: at_ms,
                transaction_at_ms: None,
            },
        )
    }

    pub fn project_answer_ready_state_bitemporal_for_selections(
        &self,
        projection_seed: &str,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        selections: &[StateReadSelection],
        claim_limit: usize,
        entity_limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<AnswerReadyStateProjection> {
        let (selection_views, answer_target_slot_ids) = state_read_selection_plan(selections)?;
        self.project_answer_ready_state_bitemporal_for_slots(
            projection_seed,
            scope,
            query_text,
            evidence_hits,
            &selection_views,
            Some(&answer_target_slot_ids),
            claim_limit,
            entity_limit,
            temporal,
        )
    }

    pub fn explain_answer_ready_state_for_slots(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        preferred_slot_ids: &[MemoryId],
        claim_limit: usize,
        at_ms: Option<i64>,
        projection: &AnswerReadyStateProjection,
    ) -> ZResult<AnswerReadyStateProjectionTrace> {
        self.explain_answer_ready_state_for_target_slots(
            scope,
            query_text,
            evidence_hits,
            preferred_slot_ids,
            preferred_slot_ids,
            claim_limit,
            at_ms,
            projection,
        )
    }

    pub fn explain_answer_ready_state_for_target_slots(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        preferred_slot_ids: &[MemoryId],
        answer_target_slot_ids: &[MemoryId],
        claim_limit: usize,
        at_ms: Option<i64>,
        projection: &AnswerReadyStateProjection,
    ) -> ZResult<AnswerReadyStateProjectionTrace> {
        let temporal = BiTemporalQuery {
            valid_at_ms: at_ms,
            transaction_at_ms: None,
        };
        let preferred_slot_ids = preferred_slot_ids.iter().cloned().collect::<HashSet<_>>();
        let evidence_span_ids = evidence_hits
            .iter()
            .map(|hit| hit.span.id.as_str())
            .collect::<HashSet<_>>();
        let evidence_episode_ids = evidence_hits
            .iter()
            .map(|hit| hit.span.source_id.as_str())
            .collect::<HashSet<_>>();
        let evidence_slot_ids =
            self.claim_slot_ids_for_evidence(scope, &evidence_span_ids, &evidence_episode_ids)?;
        let entities = self.scan_entities(scope, usize::MAX)?;
        let scope_states = self.scan_state_records_bitemporal(scope, usize::MAX, temporal)?;
        let (query_slot_ids, mentioned_entity_ids) = query_state_identity_matches(
            query_text,
            &entities,
            &self.scan_slots(scope, usize::MAX, temporal.valid_at_ms)?,
        );
        let mut candidate_slot_ids = preferred_slot_ids.clone();
        candidate_slot_ids.extend(evidence_slot_ids.iter().cloned());
        candidate_slot_ids.extend(query_slot_ids);
        let mut candidate_entity_ids = mentioned_entity_ids;
        candidate_entity_ids.extend(scope_states.iter().filter_map(|state| {
            state
                .slot_id
                .as_ref()
                .is_some_and(|slot_id| candidate_slot_ids.contains(slot_id))
                .then(|| state.subject_entity_id.clone())
                .flatten()
        }));
        let mut eligible_states = scope_states
            .iter()
            .filter(|state| {
                state
                    .slot_id
                    .as_ref()
                    .is_some_and(|slot_id| candidate_slot_ids.contains(slot_id))
                    || state
                        .subject_entity_id
                        .as_ref()
                        .is_some_and(|entity_id| candidate_entity_ids.contains(entity_id))
            })
            .cloned()
            .collect::<Vec<_>>();
        if eligible_states.is_empty() {
            eligible_states = scope_states.clone();
        }
        let eligible_state_ids = eligible_states
            .iter()
            .map(|state| state.id.as_str())
            .collect::<HashSet<_>>();
        let assessments = assess_state_records(
            &eligible_states,
            query_text,
            evidence_hits,
            &entities,
            &preferred_slot_ids,
            &evidence_slot_ids,
        );
        let selected_state_ids = select_state_records(
            eligible_states.clone(),
            query_text,
            evidence_hits,
            &entities,
            &preferred_slot_ids,
            &evidence_slot_ids,
            claim_limit,
        )
        .into_iter()
        .map(|state| state.id)
        .collect::<HashSet<_>>();

        let mut candidates = scope_states
            .into_iter()
            .map(|state| {
                let candidate_filtered = !eligible_state_ids.contains(state.id.as_str());
                let assessment = assessments.get(&state.id);
                let score = assessment.map_or(0, |assessment| assessment.score);
                let signals = assessment.map_or(
                    StateSelectionSignals {
                        preferred_slot: false,
                        evidence: false,
                        anchored_slot: false,
                        set_entity: false,
                    },
                    |assessment| assessment.signals.clone(),
                );
                let disposition = if candidate_filtered {
                    StateSelectionDisposition::CandidateFiltered
                } else if selected_state_ids.contains(&state.id) {
                    StateSelectionDisposition::Selected
                } else if score == 0 {
                    StateSelectionDisposition::NoSelectionSignal
                } else {
                    StateSelectionDisposition::ClaimLimit
                };
                StateSelectionTraceItem {
                    state_id: state.id,
                    state_kind: state.state_kind,
                    slot_id: state.slot_id,
                    subject_entity_id: state.subject_entity_id,
                    subject: state.subject,
                    predicate: state.predicate,
                    score,
                    signals,
                    disposition,
                }
            })
            .collect::<Vec<_>>();
        candidates.sort_by(|a, b| a.state_id.cmp(&b.state_id));

        let mut history_by_slot = BTreeMap::<MemoryId, Vec<ClaimRecord>>::new();
        for claim in self.scan_claims(scope, usize::MAX, None)? {
            history_by_slot
                .entry(claim_slot_lifecycle_key(&claim))
                .or_default()
                .push(claim);
        }
        let slot_histories = history_by_slot
            .into_iter()
            .filter_map(|(slot_id, mut claims)| {
                if claims.len() < 2 {
                    return None;
                }
                claims.sort_by(|a, b| {
                    a.valid_from_ms
                        .unwrap_or(a.observed_at_ms)
                        .cmp(&b.valid_from_ms.unwrap_or(b.observed_at_ms))
                        .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                        .then_with(|| a.id.cmp(&b.id))
                });
                let representative = claims.first();
                let subject_entity_id =
                    representative.and_then(|claim| claim.subject_entity_id.clone());
                let subject = representative.and_then(|claim| claim.subject.clone());
                let predicate = representative.and_then(|claim| claim.predicate.clone());
                let version_count = claims.len();
                let distinct_value_count = claims
                    .iter()
                    .filter_map(|claim| claim.object_value.as_deref())
                    .map(|value| stable_hash_hex(&[value]))
                    .collect::<HashSet<_>>()
                    .len();
                let first_observed_at_ms = claims.first().map_or(0, |claim| claim.observed_at_ms);
                let last_observed_at_ms = claims.last().map_or(0, |claim| claim.observed_at_ms);
                let first_valid_from_ms =
                    claims.iter().filter_map(|claim| claim.valid_from_ms).min();
                let last_valid_from_ms =
                    claims.iter().filter_map(|claim| claim.valid_from_ms).max();
                Some(SlotHistoryTrace {
                    slot_id,
                    subject_entity_id,
                    subject,
                    predicate,
                    version_count,
                    distinct_value_count,
                    first_observed_at_ms,
                    last_observed_at_ms,
                    first_valid_from_ms,
                    last_valid_from_ms,
                })
            })
            .collect();

        let mut preferred_slot_ids = preferred_slot_ids.into_iter().collect::<Vec<_>>();
        let mut answer_target_slot_ids = answer_target_slot_ids.to_vec();
        let mut evidence_span_ids = evidence_hits
            .iter()
            .map(|hit| hit.span.id.clone())
            .collect::<Vec<_>>();
        let mut projected_claim_ids = projection
            .claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<Vec<_>>();
        let mut projected_set_state_ids = projection
            .set_states
            .iter()
            .map(|state| state.id.clone())
            .collect::<Vec<_>>();
        let mut projected_rule_ids = projection
            .rules
            .iter()
            .map(|rule| rule.id.clone())
            .collect::<Vec<_>>();
        preferred_slot_ids.sort();
        answer_target_slot_ids.sort();
        answer_target_slot_ids.dedup();
        evidence_span_ids.sort();
        evidence_span_ids.dedup();
        projected_claim_ids.sort();
        projected_claim_ids.dedup();
        projected_set_state_ids.sort();
        projected_set_state_ids.dedup();
        projected_rule_ids.sort();
        projected_rule_ids.dedup();

        Ok(AnswerReadyStateProjectionTrace {
            preferred_slot_ids,
            answer_target_slot_ids,
            evidence_span_ids,
            candidates,
            slot_histories,
            projected_claim_ids,
            projected_set_state_ids,
            projected_rule_ids,
        })
    }

    pub fn project_answer_ready_state_bitemporal(
        &self,
        projection_seed: &str,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        claim_limit: usize,
        entity_limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<AnswerReadyStateProjection> {
        self.project_answer_ready_state_bitemporal_for_slots(
            projection_seed,
            scope,
            query_text,
            evidence_hits,
            &HashMap::new(),
            None,
            claim_limit,
            entity_limit,
            temporal,
        )
    }

    fn derived_consequences_of_selected_targets_in_read_set(
        &self,
        scope: &MemoryScope,
        read_set_slot_ids: &HashSet<MemoryId>,
        selected_answer_target_slot_ids: &HashSet<MemoryId>,
        temporal: BiTemporalQuery,
    ) -> ZResult<HashSet<MemoryId>> {
        if read_set_slot_ids.is_empty() || selected_answer_target_slot_ids.is_empty() {
            return Ok(HashSet::new());
        }
        let candidate_slot_ids = self
            .scan_rules(scope, usize::MAX, temporal.valid_at_ms)?
            .into_iter()
            .filter(|rule| {
                matches!(rule.trigger_binding_status, RuleBindingStatus::Bound)
                    && matches!(rule.target_binding_status, RuleBindingStatus::Bound)
                    && matches!(rule.target_match, RuleTargetMatch::ExactSlot)
                    && matches!(rule.action, RuleAction::DeriveValue)
            })
            .filter_map(|rule| {
                let trigger_id = rule.trigger_slot_id.as_ref()?;
                let target_id = rule.target_slot_id.as_ref()?;
                if selected_answer_target_slot_ids.contains(trigger_id)
                    && read_set_slot_ids.contains(target_id)
                {
                    Some(target_id.clone())
                } else {
                    None
                }
            })
            .collect::<HashSet<_>>();
        if candidate_slot_ids.is_empty() {
            return Ok(HashSet::new());
        }
        let records = self.scan_state_records_bitemporal_for_slot_ids(
            scope,
            &candidate_slot_ids,
            usize::MAX,
            temporal,
        )?;
        let mut current_kind = HashMap::<MemoryId, StateRecordKind>::new();
        for record in records {
            let Some(slot_id) = record.slot_id.clone() else {
                continue;
            };
            if !candidate_slot_ids.contains(&slot_id) {
                continue;
            }
            let replace = current_kind.get(&slot_id).is_none_or(|existing| {
                state_record_priority(record.state_kind) < state_record_priority(*existing)
            });
            if replace {
                current_kind.insert(slot_id, record.state_kind);
            }
        }
        Ok(current_kind
            .into_iter()
            .filter(|(_, kind)| matches!(kind, StateRecordKind::Derived))
            .map(|(slot_id, _)| slot_id)
            .collect())
    }

    fn query_matched_lifecycle_answer_target_slot_ids(
        &self,
        scope: &MemoryScope,
        query_slot_ids: &HashSet<MemoryId>,
        selected_answer_target_slot_ids: &HashSet<MemoryId>,
        read_set_slot_ids: &HashSet<MemoryId>,
        canonical_slots: &[CanonicalSlotRecord],
        temporal: BiTemporalQuery,
    ) -> ZResult<HashSet<MemoryId>> {
        if query_slot_ids.is_empty() {
            return Ok(HashSet::new());
        }
        let records = self.scan_state_records_bitemporal_for_slot_ids(
            scope,
            query_slot_ids,
            usize::MAX,
            temporal,
        )?;
        let mut current_kind = HashMap::<MemoryId, StateRecordKind>::new();
        for record in records {
            let Some(slot_id) = record.slot_id.clone() else {
                continue;
            };
            if !query_slot_ids.contains(&slot_id) {
                continue;
            }
            let replace = current_kind.get(&slot_id).is_none_or(|existing| {
                state_record_priority(record.state_kind) < state_record_priority(*existing)
            });
            if replace {
                current_kind.insert(slot_id, record.state_kind);
            }
        }
        let lifecycle_ids = current_kind
            .into_iter()
            .filter(|(_, kind)| {
                matches!(
                    kind,
                    StateRecordKind::Derived
                        | StateRecordKind::Tombstone
                        | StateRecordKind::Unsupported
                )
            })
            .map(|(slot_id, _)| slot_id)
            .collect::<HashSet<_>>();
        if lifecycle_ids.is_empty() {
            return Ok(HashSet::new());
        }
        let slots_by_id = canonical_slots
            .iter()
            .map(|slot| (slot.slot_key.as_str(), slot))
            .collect::<HashMap<_, _>>();
        let selected_subjects = selected_answer_target_slot_ids
            .iter()
            .filter_map(|slot_id| slots_by_id.get(slot_id.as_str()).copied())
            .map(|slot| {
                (
                    slot.subject_entity_id.as_deref(),
                    slot.subject_key.as_str(),
                )
            })
            .collect::<Vec<_>>();
        Ok(lifecycle_ids
            .into_iter()
            .filter(|slot_id| {
                if read_set_slot_ids.contains(slot_id) {
                    return true;
                }
                let Some(slot) = slots_by_id.get(slot_id.as_str()) else {
                    return false;
                };
                selected_subjects.iter().any(|(entity_id, subject_key)| {
                    (entity_id.is_some() && *entity_id == slot.subject_entity_id.as_deref())
                        || *subject_key == slot.subject_key.as_str()
                })
            })
            .collect())
    }

    fn project_answer_ready_state_bitemporal_for_slots(
        &self,
        projection_seed: &str,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        selection_views: &HashMap<MemoryId, StateReadView>,
        answer_target_slot_ids: Option<&HashSet<MemoryId>>,
        claim_limit: usize,
        entity_limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<AnswerReadyStateProjection> {
        let at_ms = temporal.valid_at_ms;
        let preferred_slot_ids = selection_views.keys().cloned().collect::<HashSet<_>>();
        let mut answer_target_slot_ids = answer_target_slot_ids
            .cloned()
            .unwrap_or_else(|| preferred_slot_ids.clone());
        if claim_limit == 0 {
            return Ok(AnswerReadyStateProjection {
                claims: Vec::new(),
                set_states: Vec::new(),
                slot_histories: Vec::new(),
                rules: Vec::new(),
                rule_outcomes: Vec::new(),
                corrections: Vec::new(),
                entities: Vec::new(),
                proof_span_ids: Vec::new(),
                overridden_direct_claims: Vec::new(),
                support: AnswerSupportContract {
                    state: AnswerSupportState::NoEvidence,
                    source_claim_ids: Vec::new(),
                    source_span_ids: Vec::new(),
                    slots: Vec::new(),
                },
            });
        }

        let evidence_span_ids = evidence_hits
            .iter()
            .map(|hit| hit.span.id.as_str())
            .collect::<HashSet<_>>();
        let evidence_episode_ids = evidence_hits
            .iter()
            .map(|hit| hit.span.source_id.as_str())
            .collect::<HashSet<_>>();
        let evidence_slot_ids =
            self.claim_slot_ids_for_evidence(scope, &evidence_span_ids, &evidence_episode_ids)?;
        let entities = if entity_limit == 0 {
            Vec::new()
        } else {
            self.scan_entities(scope, usize::MAX)?
        };
        let canonical_slots = self.scan_slots(scope, usize::MAX, at_ms)?;
        let (query_slot_ids, mentioned_entity_ids) =
            query_state_identity_matches(query_text, &entities, &canonical_slots);
        let explicit_selection = !selection_views.is_empty();
        if explicit_selection {
            answer_target_slot_ids.extend(
                self.derived_consequences_of_selected_targets_in_read_set(
                    scope,
                    &preferred_slot_ids,
                    &answer_target_slot_ids,
                    temporal,
                )?,
            );
            answer_target_slot_ids.extend(
                self.query_matched_lifecycle_answer_target_slot_ids(
                    scope,
                    &query_slot_ids,
                    &answer_target_slot_ids,
                    &preferred_slot_ids,
                    &canonical_slots,
                    temporal,
                )?,
            );
        }
        let (_, initial_dependency_slot_ids) = if explicit_selection {
            self.dependency_closure(
                scope,
                &preferred_slot_ids,
                &answer_target_slot_ids,
                &HashSet::new(),
                at_ms,
                8,
            )?
        } else {
            (Vec::new(), HashSet::new())
        };
        let mut candidate_slot_ids = if explicit_selection {
            initial_dependency_slot_ids
        } else {
            let mut slot_ids = evidence_slot_ids.clone();
            slot_ids.extend(query_slot_ids);
            slot_ids
        };
        candidate_slot_ids.extend(preferred_slot_ids.iter().cloned());
        candidate_slot_ids.extend(answer_target_slot_ids.iter().cloned());
        let mut persisted_states = self.scan_state_records_bitemporal_for_slot_ids(
            scope,
            &candidate_slot_ids,
            usize::MAX,
            temporal,
        )?;
        if !explicit_selection {
            let mut candidate_entity_ids = mentioned_entity_ids;
            candidate_entity_ids.extend(
                persisted_states
                    .iter()
                    .filter_map(|state| state.subject_entity_id.clone()),
            );
            persisted_states.extend(self.scan_state_records_bitemporal_for_subject_entity_ids(
                scope,
                &candidate_entity_ids,
                usize::MAX,
                temporal,
            )?);
        }
        if persisted_states.is_empty() && !explicit_selection {
            persisted_states = self.scan_state_records_bitemporal(scope, usize::MAX, temporal)?;
        } else {
            let mut seen = HashSet::new();
            persisted_states.retain(|state| seen.insert(state.id.clone()));
        }
        if !persisted_states.is_empty() {
            let selection_signal_slot_ids = if explicit_selection {
                &candidate_slot_ids
            } else {
                &preferred_slot_ids
            };
            let mut selected_states = select_state_records(
                persisted_states,
                query_text,
                evidence_hits,
                &entities,
                selection_signal_slot_ids,
                &evidence_slot_ids,
                claim_limit,
            );
            if explicit_selection {
                selected_states.retain(|state| {
                    state.slot_id.as_ref().is_some_and(|slot_id| {
                        selection_views.get(slot_id).map_or(true, |view| {
                            state_record_visible_for_read_view(state.state_kind, *view)
                        })
                    })
                });
            }
            let dependency_traces =
                self.scan_dependency_traces_bitemporal(scope, usize::MAX, temporal)?;
            merge_trace_rule_ids(&mut selected_states, &dependency_traces);
            let resolution_root_slot_ids = if explicit_selection {
                preferred_slot_ids.clone()
            } else {
                selected_states
                    .iter()
                    .filter_map(|state| state.slot_id.clone())
                    .collect::<HashSet<_>>()
            };
            let target_rule_ids = selected_states
                .iter()
                .flat_map(|state| state.rule_ids.iter().cloned())
                .collect::<HashSet<_>>();
            let (dependency_rules, dependency_slot_ids) = self.dependency_closure(
                scope,
                &resolution_root_slot_ids,
                &answer_target_slot_ids,
                &target_rule_ids,
                at_ms,
                8,
            )?;
            if !dependency_slot_ids.is_empty() {
                let known_state_ids = selected_states
                    .iter()
                    .map(|state| state.id.clone())
                    .collect::<HashSet<_>>();
                selected_states.extend(
                    self.scan_state_records_bitemporal_for_slot_ids(
                        scope,
                        &dependency_slot_ids,
                        usize::MAX,
                        temporal,
                    )?
                    .into_iter()
                    .filter(|state| !known_state_ids.contains(&state.id)),
                );
            }
            // Timeline reads carry their history; a current read of an answer target also carries
            // its version history (non-authoritative) so supersession is visible, not implied.
            let selected_slot_ids = if explicit_selection {
                selection_views
                    .iter()
                    .filter_map(|(slot_id, view)| {
                        (matches!(view, StateReadView::Timeline)
                            || (matches!(view, StateReadView::Current)
                                && answer_target_slot_ids.contains(slot_id)))
                        .then(|| slot_id.clone())
                    })
                    .collect::<HashSet<_>>()
            } else {
                HashSet::new()
            };
            let slot_histories = state_records_to_slot_histories(
                self.scan_state_record_history_for_slot_ids(scope, &selected_slot_ids, temporal)?,
            );
            let projected_slot_ids = selected_states
                .iter()
                .filter_map(|state| state.slot_id.clone())
                .collect::<HashSet<_>>();
            let missing_dependency_slot_ids = dependency_slot_ids
                .difference(&projected_slot_ids)
                .cloned()
                .collect::<HashSet<_>>();
            let dependency_claim_fallback = self.scan_current_claims_for_slot_ids(
                scope,
                &missing_dependency_slot_ids,
                usize::MAX,
                at_ms,
            )?;
            let dependency_trigger_claims =
                self.current_claims_for_rule_triggers(scope, &dependency_rules, at_ms)?;
            let mut persisted_rule_outcomes = Vec::new();
            for state in &selected_states {
                let status = match state.state_kind {
                    StateRecordKind::Derived => RuleResolutionStatus::AppliedDerived,
                    StateRecordKind::Unsupported => RuleResolutionStatus::AppliedUnsupported,
                    _ => continue,
                };
                for rule_id in &state.rule_ids {
                    persisted_rule_outcomes.push(RuleResolutionOutcome {
                        rule_id: rule_id.clone(),
                        trigger_slot_id: dependency_rules
                            .iter()
                            .find(|rule| rule.id == *rule_id)
                            .and_then(|rule| rule.trigger_slot_id.clone()),
                        target_slot_id: state.slot_id.clone(),
                        status,
                        resolved_claim_id: state.claim_ids.first().cloned(),
                    });
                }
            }
            // Lifecycle produced by dependency rules (derived, or unsupported through a rule) is
            // recorded on the state records; the projected claims lose that origin.
            let rule_originated_slot_ids = selected_states
                .iter()
                .filter(|state| {
                    matches!(state.state_kind, StateRecordKind::Derived)
                        || (matches!(state.state_kind, StateRecordKind::Unsupported)
                            && !state.rule_ids.is_empty())
                })
                .filter_map(|state| state.slot_id.clone())
                .collect::<HashSet<_>>();
            let mut projection = state_records_to_projection(selected_states);
            projection.slot_histories = slot_histories;
            projection.claims.extend(dependency_claim_fallback);
            projection.claims.extend(dependency_trigger_claims);
            projection.claims = resolve_current_claims(projection.claims, usize::MAX);
            projection.rules = dependency_rules;
            let known_ids = projection
                .claims
                .iter()
                .map(|claim| claim.id.clone())
                .collect::<HashSet<_>>();
            let mut read_time_applications = self.resolve_rules_for_changed_claims(
                projection_seed,
                &projection.claims,
                &known_ids,
                8,
            )?;
            if !projection.rules.is_empty() {
                let relevant_rule_ids = projection
                    .rules
                    .iter()
                    .map(|rule| rule.id.as_str())
                    .collect::<HashSet<_>>();
                read_time_applications
                    .retain(|application| relevant_rule_ids.contains(application.rule_id.as_str()));
            }
            let applied_rule_ids = read_time_applications
                .iter()
                .map(|application| application.rule_id.clone())
                .collect::<HashSet<_>>();
            let known_rule_ids = projection
                .rules
                .iter()
                .map(|rule| rule.id.clone())
                .collect::<HashSet<_>>();
            projection.rules.extend(
                self.scan_rules(scope, usize::MAX, at_ms)?
                    .into_iter()
                    .filter(|rule| {
                        applied_rule_ids.contains(&rule.id) && !known_rule_ids.contains(&rule.id)
                    }),
            );
            projection.rules.sort_by(|a, b| a.id.cmp(&b.id));
            let completion = self.complete_target_dependency_chains(
                &projection.rules,
                &projection.claims,
                &read_time_applications,
                8,
            )?;
            let mut rule_outcomes = completion.outcomes;
            for persisted in persisted_rule_outcomes {
                if persisted
                    .resolved_claim_id
                    .as_ref()
                    .is_some_and(|claim_id| completion.suppressed_claim_ids.contains(claim_id))
                {
                    continue;
                }
                if let Some(outcome) = rule_outcomes.iter_mut().find(|outcome| {
                    outcome.rule_id == persisted.rule_id
                        && outcome.target_slot_id == persisted.target_slot_id
                }) {
                    if !matches!(
                        outcome.status,
                        RuleResolutionStatus::AppliedDerived
                            | RuleResolutionStatus::AppliedUnsupported
                    ) {
                        *outcome = persisted;
                    }
                } else {
                    rule_outcomes.push(persisted);
                }
            }
            rule_outcomes.sort_by(|a, b| {
                a.rule_id
                    .cmp(&b.rule_id)
                    .then_with(|| a.target_slot_id.cmp(&b.target_slot_id))
            });
            let visible_rule_ids = rule_outcomes
                .iter()
                .filter(|outcome| {
                    matches!(
                        outcome.status,
                        RuleResolutionStatus::AppliedDerived
                            | RuleResolutionStatus::AppliedUnsupported
                    )
                })
                .map(|outcome| outcome.rule_id.as_str())
                .collect::<HashSet<_>>();
            projection
                .rules
                .retain(|rule| visible_rule_ids.contains(rule.id.as_str()));
            read_time_applications = completion.applications;
            projection.rule_outcomes = rule_outcomes;
            projection
                .claims
                .retain(|claim| !completion.suppressed_claim_ids.contains(&claim.id));
            projection.claims.extend(completion.projected_claims);
            let mut seen_application_claim_ids = HashSet::new();
            read_time_applications.retain(|application| {
                seen_application_claim_ids.insert(application.claim.id.clone())
            });
            projection.claims.extend(
                read_time_applications
                    .into_iter()
                    .map(|application| application.claim),
            );
            projection.claims = resolve_current_claims(projection.claims, usize::MAX);
            reconcile_set_states_with_slot_lifecycle(
                &projection.claims,
                &mut projection.set_states,
            );
            projection.corrections =
                self.scan_context_corrections(scope, &projection.claims, evidence_hits, at_ms)?;
            if explicit_selection {
                projection.overridden_direct_claims = self.overridden_direct_claims_for_targets(
                    scope,
                    &answer_target_slot_ids,
                    &rule_originated_slot_ids,
                    &projection.claims,
                    at_ms,
                )?;
            }
            projection.entities = entities.into_iter().take(entity_limit).collect();
            projection.proof_span_ids = proof_span_ids_for_claims(&projection.claims);
            projection.proof_span_ids.extend(
                projection
                    .set_states
                    .iter()
                    .flat_map(|state| state.source_span_ids.clone()),
            );
            projection.proof_span_ids.extend(
                projection
                    .slot_histories
                    .iter()
                    .flat_map(|history| history.versions.iter())
                    .flat_map(|version| version.source_span_ids.iter().cloned()),
            );
            projection.proof_span_ids.sort();
            projection.proof_span_ids.dedup();
            projection.support = support_contract_for_target_slots(
                &projection.claims,
                &projection.set_states,
                if explicit_selection {
                    &answer_target_slot_ids
                } else {
                    &resolution_root_slot_ids
                },
                &canonical_slots,
            );
            apply_read_views_to_support(
                &mut projection.support,
                selection_views,
                &projection.slot_histories,
            );
            return Ok(projection);
        }

        if explicit_selection {
            let mut support = support_contract_for_target_slots(
                &[],
                &[],
                &answer_target_slot_ids,
                &canonical_slots,
            );
            apply_read_views_to_support(&mut support, selection_views, &[]);
            return Ok(AnswerReadyStateProjection {
                claims: Vec::new(),
                set_states: Vec::new(),
                slot_histories: Vec::new(),
                rules: Vec::new(),
                rule_outcomes: Vec::new(),
                corrections: Vec::new(),
                entities: Vec::new(),
                proof_span_ids: Vec::new(),
                overridden_direct_claims: Vec::new(),
                support,
            });
        }

        if temporal.transaction_at_ms.is_some() {
            return Ok(AnswerReadyStateProjection {
                claims: Vec::new(),
                set_states: Vec::new(),
                slot_histories: Vec::new(),
                rules: Vec::new(),
                rule_outcomes: Vec::new(),
                corrections: Vec::new(),
                entities: Vec::new(),
                proof_span_ids: Vec::new(),
                overridden_direct_claims: Vec::new(),
                support: AnswerSupportContract::default(),
            });
        }

        let broad_claims = self.scan_current_claims(scope, usize::MAX, at_ms)?;
        let mut claims =
            filter_claims_for_state_query(broad_claims.clone(), query_text, claim_limit);
        claims.extend(self.project_missing_read_time_rule_state(
            projection_seed,
            scope,
            &broad_claims,
            &claims,
            at_ms,
        )?);
        dedupe_claims_by_id(&mut claims);
        claims.truncate(claim_limit);
        let set_states = project_set_states(scope, &claims);

        let corrections = self.scan_context_corrections(scope, &claims, evidence_hits, at_ms)?;
        let entities = if entity_limit == 0 {
            Vec::new()
        } else {
            self.scan_entities(scope, entity_limit)?
        };
        let proof_span_ids = proof_span_ids_for_claims(&claims);
        let support = support_contract_for_claims(&claims, &set_states);

        Ok(AnswerReadyStateProjection {
            claims,
            set_states,
            slot_histories: Vec::new(),
            rules: Vec::new(),
            rule_outcomes: Vec::new(),
            corrections,
            entities,
            proof_span_ids,
            overridden_direct_claims: Vec::new(),
            support,
        })
    }

    pub fn scan_state_records(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<StateRecord>> {
        self.scan_state_records_bitemporal(
            scope,
            limit,
            BiTemporalQuery {
                valid_at_ms: at_ms,
                transaction_at_ms: None,
            },
        )
    }

    pub fn scan_state_records_bitemporal(
        &self,
        scope: &MemoryScope,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<StateRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                STATE_RECORD_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut records = self
            .state_records
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| state_record_from_doc(&doc))
            .filter_map(Result::ok)
            .filter(|record| state_record_visible_at(record, scope, temporal))
            .collect::<Vec<_>>();
        records.sort_by(|a, b| {
            state_record_priority(a.state_kind)
                .cmp(&state_record_priority(b.state_kind))
                .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        records.truncate(limit);
        Ok(records)
    }

    pub(crate) fn scan_state_records_bitemporal_for_slot_ids(
        &self,
        scope: &MemoryScope,
        slot_ids: &HashSet<MemoryId>,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<StateRecord>> {
        if slot_ids.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut slot_ids = slot_ids.iter().cloned().collect::<Vec<_>>();
        slot_ids.sort_unstable();
        let mut by_id = HashMap::<MemoryId, StateRecord>::new();
        for chunk in slot_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let query = VectorQuery::new("", Vec::new(), limit)
                .with_filter(format!(
                    "{} AND ({})",
                    scope_filter(scope),
                    sql_or_eq_list("slot_id", chunk.iter().map(String::as_str)),
                ))
                .with_output_fields(
                    STATE_RECORD_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .state_records
                .scan_filter_only(query)?
                .into_iter()
                .map(|doc| state_record_from_doc(&doc))
                .filter_map(Result::ok)
                .filter(|record| state_record_visible_at(record, scope, temporal))
            {
                by_id.insert(record.id.clone(), record);
            }
        }
        let mut records = by_id.into_values().collect::<Vec<_>>();
        records.sort_by(|a, b| {
            state_record_priority(a.state_kind)
                .cmp(&state_record_priority(b.state_kind))
                .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        records.truncate(limit);
        Ok(records)
    }

    fn scan_state_records_bitemporal_for_subject_entity_ids(
        &self,
        scope: &MemoryScope,
        subject_entity_ids: &HashSet<MemoryId>,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<StateRecord>> {
        if subject_entity_ids.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut subject_entity_ids = subject_entity_ids.iter().cloned().collect::<Vec<_>>();
        subject_entity_ids.sort_unstable();
        let mut by_id = HashMap::<MemoryId, StateRecord>::new();
        for chunk in subject_entity_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let query = VectorQuery::new("", Vec::new(), limit)
                .with_filter(format!(
                    "{} AND ({})",
                    scope_filter(scope),
                    sql_or_eq_list("subject_entity_id", chunk.iter().map(String::as_str)),
                ))
                .with_output_fields(
                    STATE_RECORD_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .state_records
                .scan_filter_only(query)?
                .into_iter()
                .map(|doc| state_record_from_doc(&doc))
                .filter_map(Result::ok)
                .filter(|record| state_record_visible_at(record, scope, temporal))
            {
                by_id.insert(record.id.clone(), record);
            }
        }
        let mut records = by_id.into_values().collect::<Vec<_>>();
        records.sort_by(|a, b| {
            state_record_priority(a.state_kind)
                .cmp(&state_record_priority(b.state_kind))
                .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        records.truncate(limit);
        Ok(records)
    }

    fn scan_state_record_history_for_slot_ids(
        &self,
        scope: &MemoryScope,
        slot_ids: &HashSet<MemoryId>,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<StateRecord>> {
        if slot_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut slot_ids = slot_ids.iter().cloned().collect::<Vec<_>>();
        slot_ids.sort_unstable();
        let mut by_id = HashMap::<MemoryId, StateRecord>::new();
        for chunk in slot_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(format!(
                    "{} AND ({})",
                    scope_filter(scope),
                    sql_or_eq_list("slot_id", chunk.iter().map(String::as_str)),
                ))
                .with_output_fields(
                    STATE_RECORD_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .state_records
                .scan_filter_only(query)?
                .into_iter()
                .map(|doc| state_record_from_doc(&doc))
                .filter_map(Result::ok)
            {
                if record.scope.matches_filter(scope)
                    && transaction_visible_at(
                        record.recorded_at_ms,
                        record.superseded_at_ms,
                        temporal.transaction_at_ms,
                    )
                    && temporal.valid_at_ms.is_none_or(|at| {
                        record.valid_from_ms.unwrap_or(record.observed_at_ms) <= at
                    })
                {
                    by_id.insert(record.id.clone(), record);
                }
            }
        }
        let mut records = by_id.into_values().collect::<Vec<_>>();
        records.sort_by(|a, b| {
            a.observed_at_ms
                .cmp(&b.observed_at_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(records)
    }

    pub(super) fn current_state_records_for_slot_ids(
        &self,
        scope: &MemoryScope,
        slot_ids: &HashSet<MemoryId>,
    ) -> ZResult<Vec<StateRecord>> {
        if slot_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut by_id = HashMap::new();
        let mut slot_ids = slot_ids.iter().cloned().collect::<Vec<_>>();
        slot_ids.sort_unstable();
        for chunk in slot_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let filter = format!(
                "{} AND ({})",
                scope_filter(scope),
                sql_or_eq_list("slot_id", chunk.iter().map(String::as_str)),
            );
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(filter)
                .with_output_fields(
                    STATE_RECORD_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .state_records
                .scan_filter_only(query)?
                .into_iter()
                .map(|doc| state_record_from_doc(&doc))
                .filter_map(Result::ok)
            {
                if record.scope.matches_filter(scope)
                    && record
                        .slot_id
                        .as_ref()
                        .is_some_and(|slot_id| slot_ids.contains(slot_id))
                    && transaction_visible_at(record.recorded_at_ms, record.superseded_at_ms, None)
                {
                    by_id.insert(record.id.clone(), record);
                }
            }
        }
        let mut records = by_id.into_values().collect::<Vec<_>>();
        records.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(records)
    }

    pub fn scan_dependency_traces(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<DependencyTraceRecord>> {
        self.scan_dependency_traces_bitemporal(
            scope,
            limit,
            BiTemporalQuery {
                valid_at_ms: at_ms,
                transaction_at_ms: None,
            },
        )
    }

    pub fn scan_dependency_traces_bitemporal(
        &self,
        scope: &MemoryScope,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<DependencyTraceRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                DEPENDENCY_TRACE_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut records = self
            .dependency_traces
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| dependency_trace_from_doc(&doc))
            .filter_map(Result::ok)
            .filter(|record| record.scope.matches_filter(scope))
            .filter(|record| {
                transaction_visible_at(
                    record.recorded_at_ms,
                    record.superseded_at_ms,
                    temporal.transaction_at_ms,
                )
            })
            .filter(|record| {
                temporal.valid_at_ms.map_or(true, |at| {
                    record.valid_from_ms.map_or(true, |from| from <= at)
                        && record.valid_to_ms.map_or(true, |to| at < to)
                })
            })
            .collect::<Vec<_>>();
        records.sort_by(|a, b| {
            a.hop
                .cmp(&b.hop)
                .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        records.truncate(limit);
        Ok(records)
    }

    fn current_dependency_traces_for_slot_ids(
        &self,
        scope: &MemoryScope,
        slot_ids: &HashSet<MemoryId>,
    ) -> ZResult<Vec<DependencyTraceRecord>> {
        if slot_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut by_id = HashMap::new();
        let mut slot_ids = slot_ids.iter().cloned().collect::<Vec<_>>();
        slot_ids.sort_unstable();
        for chunk in slot_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let filter = format!(
                "{} AND ({})",
                scope_filter(scope),
                sql_or_eq_list("target_slot_id", chunk.iter().map(String::as_str)),
            );
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(filter)
                .with_output_fields(
                    DEPENDENCY_TRACE_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .dependency_traces
                .scan_filter_only(query)?
                .into_iter()
                .map(|doc| dependency_trace_from_doc(&doc))
                .filter_map(Result::ok)
            {
                if record.scope.matches_filter(scope)
                    && record
                        .target_slot_id
                        .as_ref()
                        .is_some_and(|slot_id| slot_ids.contains(slot_id))
                    && transaction_visible_at(record.recorded_at_ms, record.superseded_at_ms, None)
                {
                    by_id.insert(record.id.clone(), record);
                }
            }
        }
        let mut records = by_id.into_values().collect::<Vec<_>>();
        records.sort_by(|a, b| {
            a.hop
                .cmp(&b.hop)
                .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(records)
    }

    pub fn scan_slots(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CanonicalSlotRecord>> {
        self.scan_slots_bitemporal(
            scope,
            limit,
            BiTemporalQuery {
                valid_at_ms: at_ms,
                transaction_at_ms: None,
            },
        )
    }

    pub fn scan_slots_bitemporal(
        &self,
        scope: &MemoryScope,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<CanonicalSlotRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), usize::MAX)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                SLOT_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let stored_records = self
            .slots
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| slot_from_doc(&doc))
            .filter_map(Result::ok)
            .filter(|record| record.scope.matches_filter(scope))
            .filter(|record| {
                temporal
                    .transaction_at_ms
                    .is_none_or(|at| record.recorded_at_ms <= at)
            })
            .collect::<Vec<_>>();
        let mut records = Vec::new();
        merge_slot_identity_records(&mut records, stored_records);
        records.sort_by(|a, b| a.slot_key.cmp(&b.slot_key));
        records.truncate(limit);
        Ok(records)
    }

    pub(super) fn current_slots_for_slot_keys(
        &self,
        scope: &MemoryScope,
        slot_keys: &HashSet<MemoryId>,
    ) -> ZResult<Vec<CanonicalSlotRecord>> {
        if slot_keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut records = Vec::new();
        let slot_keys = slot_keys.iter().cloned().collect::<Vec<_>>();
        for chunk in slot_keys.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let filter = format!(
                "{} AND ({})",
                scope_filter(scope),
                sql_or_eq_list("slot_key", chunk.iter().map(String::as_str)),
            );
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(filter)
                .with_output_fields(
                    SLOT_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .slots
                .scan_filter_only(query)?
                .into_iter()
                .map(|doc| slot_from_doc(&doc))
                .filter_map(Result::ok)
            {
                if record.scope.matches_filter(scope) && slot_keys.contains(&record.slot_key) {
                    records.push(record);
                }
            }
        }
        let mut identities = Vec::new();
        merge_slot_identity_records(&mut identities, records);
        Ok(identities)
    }

    pub(crate) fn canonical_registry_for_names<I, S>(
        &self,
        scope: &MemoryScope,
        names: I,
    ) -> ZResult<CanonicalRegistry>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.canonical_registry_for_names_at(scope, names, None)
    }

    pub(crate) fn canonical_registry_for_names_at<I, S>(
        &self,
        scope: &MemoryScope,
        names: I,
        at_ms: Option<i64>,
    ) -> ZResult<CanonicalRegistry>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let alias_keys = names
            .into_iter()
            .map(|name| canonical_slot_part(name.as_ref()))
            .filter(|name| !name.is_empty())
            .collect::<Vec<_>>();
        Ok(CanonicalRegistry::from_alias_records(
            &self.entity_aliases_for_keys(scope, &alias_keys)?,
            &self.scan_slot_aliases(scope, usize::MAX, at_ms)?,
        ))
    }

    pub fn refresh_state_projection(
        &self,
        scope: &MemoryScope,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<StateRecord>> {
        self.refresh_state_projection_at(scope, at_ms, system_time_ms())
    }

    pub fn refresh_state_projection_at(
        &self,
        scope: &MemoryScope,
        valid_at_ms: Option<i64>,
        transaction_time_ms: i64,
    ) -> ZResult<Vec<StateRecord>> {
        let mut claims = self.scan_current_claims(scope, usize::MAX, valid_at_ms)?;
        let registry = self.canonical_registry_for_names_at(
            scope,
            claims.iter().filter_map(|claim| claim.subject.as_deref()),
            valid_at_ms,
        )?;
        claims = claims
            .into_iter()
            .map(|claim| canonicalize_claim(&claim, &registry))
            .collect();
        let applications =
            self.resolve_rules_for_changed_claims("state_projection", &claims, &HashSet::new(), 8)?;
        let rules = self.scan_rules(scope, usize::MAX, valid_at_ms)?;
        let mut rule_ids_by_claim = HashMap::<MemoryId, Vec<MemoryId>>::new();
        for application in &applications {
            rule_ids_by_claim
                .entry(application.claim.id.clone())
                .or_default()
                .push(application.rule_id.clone());
            claims.push(application.claim.clone());
        }
        dedupe_claims_by_id(&mut claims);
        let projected_at_ms = transaction_time_ms;
        let mut records =
            state_records_from_claims(scope, &claims, &rule_ids_by_claim, transaction_time_ms);
        for record in &mut records {
            record.projected_at_ms = transaction_time_ms;
            record.recorded_at_ms = transaction_time_ms;
            record.superseded_at_ms = None;
            record.id = versioned_projection_id(
                &record.state_key,
                transaction_time_ms,
                &[
                    record.state_kind.as_str(),
                    record.object_value.as_deref().unwrap_or_default(),
                    &record.members.join("\u{0}"),
                    &record.claim_ids.join("\u{0}"),
                ],
            );
        }
        records.sort_by(|a, b| a.id.cmp(&b.id));
        let mut slots = slot_records_from_projection(
            scope,
            &claims,
            &rules,
            &applications,
            transaction_time_ms,
            valid_at_ms,
        );
        merge_slot_identity_records(&mut slots, self.scan_slots(scope, usize::MAX, None)?);
        prepare_slot_identity_revisions(&mut slots, transaction_time_ms);

        let mut stale = self
            .scan_state_records(scope, usize::MAX, None)?
            .into_iter()
            .map(|mut record| {
                record.status = MemoryStatus::Superseded;
                record.projected_at_ms = projected_at_ms;
                record.superseded_at_ms = Some(transaction_time_ms);
                record
            })
            .collect::<Vec<_>>();

        let mut docs = records
            .iter()
            .chain(stale.iter())
            .map(|record| state_record_doc(record).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        upsert_many(&self.state_records, std::mem::take(&mut docs))?;
        stale.clear();

        let mut traces = applications
            .iter()
            .map(|application| {
                dependency_trace_from_application(scope, application, transaction_time_ms)
            })
            .collect::<Vec<_>>();
        for record in &mut traces {
            record.projected_at_ms = transaction_time_ms;
            record.recorded_at_ms = transaction_time_ms;
            record.superseded_at_ms = None;
            record.id = versioned_projection_id(
                &record.trace_key,
                transaction_time_ms,
                &[
                    &record.rule_id,
                    &record.trigger_claim_id,
                    &record.derived_claim_id,
                ],
            );
        }
        traces.sort_by(|a, b| a.id.cmp(&b.id));
        let mut stale_traces = self
            .scan_dependency_traces(scope, usize::MAX, None)?
            .into_iter()
            .map(|mut record| {
                record.status = MemoryStatus::Superseded;
                record.projected_at_ms = projected_at_ms;
                record.superseded_at_ms = Some(transaction_time_ms);
                record
            })
            .collect::<Vec<_>>();
        let mut trace_docs = traces
            .iter()
            .chain(stale_traces.iter())
            .map(|record| dependency_trace_doc(record).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        upsert_many(&self.dependency_traces, std::mem::take(&mut trace_docs))?;
        stale_traces.clear();

        let mut slot_docs = slots
            .iter()
            .map(|record| slot_doc(record).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        upsert_many(&self.slots, std::mem::take(&mut slot_docs))?;
        Ok(records)
    }

    pub fn refresh_affected_state_projection_at(
        &self,
        scope: &MemoryScope,
        affected_slot_ids: &HashSet<MemoryId>,
        valid_at_ms: Option<i64>,
        transaction_time_ms: i64,
        applications: &[ResolvedRuleApplication],
    ) -> ZResult<Vec<StateRecord>> {
        if affected_slot_ids.is_empty() {
            return Ok(Vec::new());
        }
        let claims = self.scan_current_claims_for_slot_ids(
            scope,
            affected_slot_ids,
            usize::MAX,
            valid_at_ms,
        )?;
        let rules = self
            .scan_rules(scope, usize::MAX, valid_at_ms)?
            .into_iter()
            .filter(|rule| {
                rule.trigger_slot_id
                    .as_ref()
                    .is_some_and(|slot_id| affected_slot_ids.contains(slot_id))
                    || rule
                        .target_slot_id
                        .as_ref()
                        .is_some_and(|slot_id| affected_slot_ids.contains(slot_id))
            })
            .collect::<Vec<_>>();
        let mut rule_ids_by_claim = HashMap::<MemoryId, Vec<MemoryId>>::new();
        for application in applications {
            rule_ids_by_claim
                .entry(application.claim.id.clone())
                .or_default()
                .push(application.rule_id.clone());
        }
        let mut records =
            state_records_from_claims(scope, &claims, &rule_ids_by_claim, transaction_time_ms);
        for record in &mut records {
            record.projected_at_ms = transaction_time_ms;
            record.recorded_at_ms = transaction_time_ms;
            record.superseded_at_ms = None;
            record.id = versioned_projection_id(
                &record.state_key,
                transaction_time_ms,
                &[
                    record.state_kind.as_str(),
                    record.object_value.as_deref().unwrap_or_default(),
                    &record.members.join("\u{0}"),
                    &record.claim_ids.join("\u{0}"),
                ],
            );
        }
        records.sort_by(|a, b| a.id.cmp(&b.id));

        let mut slots = slot_records_from_projection(
            scope,
            &claims,
            &rules,
            applications,
            transaction_time_ms,
            valid_at_ms,
        );
        let active_slots = self.current_slots_for_slot_keys(scope, affected_slot_ids)?;
        merge_slot_identity_records(&mut slots, active_slots);
        prepare_slot_identity_revisions(&mut slots, transaction_time_ms);
        let slot_docs = slots
            .iter()
            .map(|record| slot_doc(record).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        if !slot_docs.is_empty() {
            self.capture_state_mutation_docs(SLOTS_COLLECTION, &self.slots, &slot_docs)?;
            upsert_many(&self.slots, slot_docs)?;
        }

        let active_records = self.current_state_records_for_slot_ids(scope, affected_slot_ids)?;
        records.extend(self.project_future_set_snapshots(
            scope,
            affected_slot_ids,
            &active_records,
            &rule_ids_by_claim,
            valid_at_ms,
            transaction_time_ms,
        )?);
        let records_at_valid_time = active_records
            .iter()
            .filter(|record| state_record_valid_at(record, valid_at_ms))
            .cloned()
            .collect::<Vec<_>>();
        if applications.is_empty()
            && state_record_sets_semantically_equal(&records, &records_at_valid_time)
        {
            return Ok(records_at_valid_time);
        }

        let (historical_revisions, superseded_records) = reconcile_state_record_intervals(
            &mut records,
            active_records,
            transaction_time_ms,
            valid_at_ms,
        );
        let state_docs = records
            .iter()
            .chain(historical_revisions.iter())
            .chain(superseded_records.iter())
            .map(|record| state_record_doc(record).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        self.capture_state_mutation_docs(
            STATE_RECORDS_COLLECTION,
            &self.state_records,
            &state_docs,
        )?;
        upsert_many(&self.state_records, state_docs)?;

        let mut traces = applications
            .iter()
            .filter(|application| {
                application
                    .claim
                    .slot_id
                    .as_ref()
                    .is_some_and(|slot_id| affected_slot_ids.contains(slot_id))
            })
            .map(|application| {
                dependency_trace_from_application(scope, application, transaction_time_ms)
            })
            .collect::<Vec<_>>();
        for record in &mut traces {
            record.recorded_at_ms = transaction_time_ms;
            record.superseded_at_ms = None;
            record.id = versioned_projection_id(
                &record.trace_key,
                transaction_time_ms,
                &[
                    &record.rule_id,
                    &record.trigger_claim_id,
                    &record.derived_claim_id,
                ],
            );
        }
        let active_traces =
            self.current_dependency_traces_for_slot_ids(scope, affected_slot_ids)?;
        let active_claim_ids = claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        let (historical_traces, superseded_traces) = reconcile_dependency_trace_intervals(
            &mut traces,
            active_traces,
            &active_claim_ids,
            transaction_time_ms,
            valid_at_ms,
        );
        let trace_docs = traces
            .iter()
            .chain(historical_traces.iter())
            .chain(superseded_traces.iter())
            .map(|record| dependency_trace_doc(record).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        self.capture_state_mutation_docs(
            DEPENDENCY_TRACES_COLLECTION,
            &self.dependency_traces,
            &trace_docs,
        )?;
        upsert_many(&self.dependency_traces, trace_docs)?;

        Ok(records)
    }
}

fn query_state_identity_matches(
    query_text: &str,
    entities: &[EntityRecord],
    slots: &[CanonicalSlotRecord],
) -> (HashSet<MemoryId>, HashSet<MemoryId>) {
    let normalized_query = canonical_slot_part(query_text);
    let entity_ids = mentioned_entity_ids(query_text, entities);
    let slot_ids = slots
        .iter()
        .filter(|slot| {
            let subject_match = slot
                .subject
                .as_deref()
                .is_some_and(|subject| normalized_phrase_present(&normalized_query, subject))
                || normalized_phrase_present(&normalized_query, &slot.subject_key);
            let predicate_match =
                slot.predicate.as_deref().is_some_and(|predicate| {
                    normalized_phrase_present(&normalized_query, predicate)
                }) || normalized_phrase_present(&normalized_query, &slot.predicate_key);
            predicate_match
                && (subject_match
                    || slot
                        .subject_entity_id
                        .as_ref()
                        .is_some_and(|entity_id| entity_ids.contains(entity_id)))
        })
        .map(|slot| slot.slot_key.clone())
        .collect();
    (slot_ids, entity_ids)
}

fn support_contract_for_target_slots(
    claims: &[ClaimRecord],
    set_states: &[SetStateRecord],
    target_slot_ids: &HashSet<MemoryId>,
    canonical_slots: &[CanonicalSlotRecord],
) -> AnswerSupportContract {
    if target_slot_ids.is_empty() {
        return support_contract_for_claims(claims, set_states);
    }
    let target_claims = claims
        .iter()
        .filter(|claim| target_slot_ids.contains(&claim_slot_lifecycle_key(claim)))
        .cloned()
        .collect::<Vec<_>>();
    let target_sets = set_states
        .iter()
        .filter(|state| {
            state
                .slot_id
                .as_ref()
                .is_some_and(|slot_id| target_slot_ids.contains(slot_id))
        })
        .cloned()
        .collect::<Vec<_>>();
    let mut support = support_contract_for_claims(&target_claims, &target_sets);
    let slots_by_id = canonical_slots
        .iter()
        .map(|slot| (slot.slot_key.as_str(), slot))
        .collect::<HashMap<_, _>>();
    for slot in &mut support.slots {
        let Some(canonical) = slots_by_id.get(slot.slot_id.as_str()) else {
            continue;
        };
        if slot.subject.is_none() {
            slot.subject = canonical.subject.clone();
        }
        if slot.predicate.is_none() {
            slot.predicate = canonical.predicate.clone();
        }
    }
    let present_slot_ids = support
        .slots
        .iter()
        .map(|slot| slot.slot_id.as_str())
        .collect::<HashSet<_>>();
    let mut missing_slots = target_slot_ids
        .iter()
        .filter(|slot_id| !present_slot_ids.contains(slot_id.as_str()))
        .map(|slot_id| {
            let canonical = slots_by_id.get(slot_id.as_str());
            AnswerSlotSupport {
                slot_id: slot_id.clone(),
                subject: canonical.and_then(|slot| slot.subject.clone()),
                predicate: canonical.and_then(|slot| slot.predicate.clone()),
                view: StateReadView::Current,
                state: AnswerSupportState::NoEvidence,
                source_claim_ids: Vec::new(),
                source_span_ids: Vec::new(),
            }
        })
        .collect::<Vec<_>>();
    support.slots.append(&mut missing_slots);
    support.slots.sort_by(|a, b| a.slot_id.cmp(&b.slot_id));
    support.state = aggregate_support_state(&support.slots);
    support.source_claim_ids = support
        .slots
        .iter()
        .flat_map(|slot| slot.source_claim_ids.iter().cloned())
        .collect();
    support.source_claim_ids.sort();
    support.source_claim_ids.dedup();
    support.source_span_ids = support
        .slots
        .iter()
        .flat_map(|slot| slot.source_span_ids.iter().cloned())
        .collect();
    support.source_span_ids.sort();
    support.source_span_ids.dedup();
    support
}

fn apply_read_views_to_support(
    support: &mut AnswerSupportContract,
    selection_views: &HashMap<MemoryId, StateReadView>,
    histories: &[SlotHistoryRecord],
) {
    let histories_by_slot = histories
        .iter()
        .map(|history| (history.slot_id.as_str(), history))
        .collect::<HashMap<_, _>>();

    for slot in &mut support.slots {
        slot.view = selection_views
            .get(&slot.slot_id)
            .copied()
            .unwrap_or(StateReadView::Current);
        if !matches!(slot.view, StateReadView::Timeline) {
            continue;
        }
        let Some(history) = histories_by_slot.get(slot.slot_id.as_str()) else {
            continue;
        };
        let supported_versions = history.versions.iter().filter(|version| {
            matches!(
                version.state_kind,
                StateRecordKind::Current | StateRecordKind::Derived | StateRecordKind::Set
            ) && (version.object_value.is_some() || !version.members.is_empty())
        });
        let mut found_supported = false;
        for version in supported_versions {
            found_supported = true;
            slot.source_claim_ids
                .extend(version.claim_ids.iter().cloned());
            slot.source_span_ids
                .extend(version.source_span_ids.iter().cloned());
        }
        if found_supported {
            slot.state = AnswerSupportState::Supported;
            slot.source_claim_ids.sort();
            slot.source_claim_ids.dedup();
            slot.source_span_ids.sort();
            slot.source_span_ids.dedup();
        }
    }

    support.state = aggregate_support_state(&support.slots);
    support.source_claim_ids = support
        .slots
        .iter()
        .flat_map(|slot| slot.source_claim_ids.iter().cloned())
        .collect();
    support.source_claim_ids.sort();
    support.source_claim_ids.dedup();
    support.source_span_ids = support
        .slots
        .iter()
        .flat_map(|slot| slot.source_span_ids.iter().cloned())
        .collect();
    support.source_span_ids.sort();
    support.source_span_ids.dedup();
}
