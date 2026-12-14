use super::*;

struct CorrectedSlotVersions {
    versions: Vec<ClaimRecord>,
    ended_members: Vec<ClaimRecord>,
    multi_slots: MultiValuedSlotKeys,
}

impl MemoryStore {
    /// Maintenance rebuild of a whole scope as one state mutation.
    pub fn refresh_state_projection(
        &self,
        scope: &MemoryScope,
        valid_at_ms: Option<i64>,
    ) -> ZResult<()> {
        self.with_state_mutation(scope, false, || {
            self.rebuild_state_projection(scope, valid_at_ms, system_time_ms())
        })
    }

    /// The write-time projector run over every slot of `scope` that has current evidence or a
    /// rule endpoint. State and traces of any other slot are retired. The rebuild writes and
    /// retires records at `transaction_time_ms`.
    pub(crate) fn rebuild_state_projection(
        &self,
        scope: &MemoryScope,
        valid_at_ms: Option<i64>,
        transaction_time_ms: i64,
    ) -> ZResult<()> {
        let (claims, applications, merged) = self.rebuild_current_claims(scope, valid_at_ms)?;
        let derived = applications
            .iter()
            .map(|application| &application.claim)
            .collect::<Vec<_>>();
        self.write_derived_claims(scope, &derived, &mut BTreeMap::new())?;
        let slot_ids = self.rebuild_frontier_slot_ids(scope, &claims, valid_at_ms)?;
        let active_states = self.scan_unsuperseded_state_records(scope)?;
        // The read filter also returns narrower scopes' records, which this rebuild must not retire.
        let active_traces = self
            .scan_dependency_traces(scope, usize::MAX, None)?
            .into_iter()
            .filter(|record| record.scope == *scope)
            .collect::<Vec<_>>();
        let write_key =
            rebuild_write_key(scope, valid_at_ms, &claims, &active_states, &active_traces);
        let write = ProjectionWrite {
            time_ms: transaction_time_ms,
            key: &write_key,
        };
        self.retire_outside_frontier(&slot_ids, active_states, active_traces, valid_at_ms, write)?;
        // A slot that took the claims of another slot takes their history too.
        if valid_at_ms.is_none() {
            for &boundary in &merged.boundaries {
                self.project_merged_slots_at(scope, &merged.slot_ids, boundary, write)?;
            }
        }
        self.project_state_slots(
            scope,
            StateProjectionFrontier {
                slot_ids: &slot_ids,
                claims: Some(claims),
                applications: &applications,
                valid_at_ms,
                write,
            },
        )?;
        Ok(())
    }

    /// Projects the merged slots at `boundary` from the claims re-canonicalised there.
    fn project_merged_slots_at(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
        boundary: i64,
        write: ProjectionWrite<'_>,
    ) -> ZResult<()> {
        let (mut claims, mut applications, _) =
            self.rebuild_current_claims(scope, Some(boundary))?;
        let on_slots = |claim: &ClaimRecord| {
            claim
                .slot_id
                .as_ref()
                .is_some_and(|id| slot_ids.contains(id))
        };
        claims.retain(on_slots);
        applications.retain(|application| on_slots(&application.claim));
        let derived = applications
            .iter()
            .map(|application| &application.claim)
            .collect::<Vec<_>>();
        self.write_derived_claims(scope, &derived, &mut BTreeMap::new())?;
        self.project_state_slots(
            scope,
            StateProjectionFrontier {
                slot_ids,
                claims: Some(claims),
                applications: &applications,
                valid_at_ms: Some(boundary),
                write,
            },
        )?;
        Ok(())
    }

    /// The scope's current claims re-canonicalised, plus the claims its rules derive from them,
    /// and the slots that took all the claims of another slot.
    fn rebuild_current_claims(
        &self,
        scope: &MemoryScope,
        valid_at_ms: Option<i64>,
    ) -> ZResult<(Vec<ClaimRecord>, Vec<ResolvedRuleApplication>, MergedSlots)> {
        let versions = self.scan_claims(scope, usize::MAX, None)?;
        let registry = self.canonical_registry_for_names_at(
            scope,
            versions.iter().filter_map(|claim| claim.subject.as_deref()),
            valid_at_ms,
        )?;
        // Corrections and newest-wins run on the re-canonicalised slots, so claims that an alias
        // merges compete.
        let canonical = versions
            .iter()
            .map(|claim| canonicalize_claim(claim.clone(), &registry))
            .collect::<Vec<_>>();
        let mut corrections = self.scan_claim_corrections_for_claims(
            scope,
            &[versions.as_slice(), canonical.as_slice()].concat(),
            valid_at_ms,
        )?;
        let moves = versions
            .iter()
            .zip(&canonical)
            .filter(|(version, _)| version.scope == *scope)
            .filter_map(|(version, claim)| {
                let place = (claim.slot_id.clone()?, claim.subject_entity_id.clone());
                Some((version.slot_id.clone()?, place))
            });
        let moves = whole_slot_moves(moves);
        follow_slot_moves(&mut corrections, &moves);
        let merged = merged_slots(&moves, &canonical, &corrections);
        let mut claims = corrected_versions_at(canonical, &corrections, valid_at_ms);
        claims.retain(|claim| claim.scope == *scope);
        let mut claims = resolve_current_claims(claims, usize::MAX);
        let applications =
            self.resolve_rules_for_changed_claims(&claims, &BTreeSet::new(), MAX_RULE_HOPS)?;
        claims.extend(
            applications
                .iter()
                .map(|application| application.claim.clone()),
        );
        dedupe_claims_by_id(&mut claims);
        Ok((claims, applications, merged))
    }

    /// Every slot with current evidence or a rule endpoint.
    fn rebuild_frontier_slot_ids(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        valid_at_ms: Option<i64>,
    ) -> ZResult<BTreeSet<MemoryId>> {
        let rule_endpoints = self
            .scan_rules(scope, usize::MAX, valid_at_ms)?
            .into_iter()
            .filter(|rule| rule.scope == *scope)
            .flat_map(|rule| rule.trigger_slot_id.into_iter().chain(rule.target_slot_id));
        Ok(claims
            .iter()
            .filter_map(|claim| claim.slot_id.clone())
            .chain(rule_endpoints)
            .collect())
    }

    /// Supersedes the states and traces of every slot outside the rebuild frontier. A rebuild at
    /// `valid_at_ms` keeps what ended by then, and it ends there what holds across it.
    pub(crate) fn retire_outside_frontier(
        &self,
        slot_ids: &BTreeSet<MemoryId>,
        active_states: Vec<StateRecord>,
        active_traces: Vec<DependencyTraceRecord>,
        valid_at_ms: Option<i64>,
        write: ProjectionWrite<'_>,
    ) -> ZResult<()> {
        let in_frontier =
            |slot_id: &Option<MemoryId>| slot_id.as_ref().is_some_and(|id| slot_ids.contains(id));
        let kept = |valid_to_ms: Option<i64>| {
            valid_to_ms
                .zip(valid_at_ms)
                .is_some_and(|(to, at)| to <= at)
        };
        let ended_at = |start: i64| valid_at_ms.filter(|&at| start < at);
        let mut state_docs = Vec::new();
        for mut record in active_states {
            if in_frontier(&record.slot_id) || kept(record.valid_to_ms) {
                continue;
            }
            if let Some(at) = ended_at(state_record_start_ms(&record)) {
                state_docs.push(state_record_doc(&historical_revision(&record, at, write)));
            }
            record.status = MemoryStatus::Superseded;
            record.projected_at_ms = write.time_ms;
            record.superseded_at_ms = Some(write.time_ms);
            state_docs.push(state_record_doc(&record));
        }
        let state_docs = state_docs
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .map_err(json_error)?;
        upsert_many(&self.state_records, state_docs)?;
        let mut trace_docs = Vec::new();
        for mut record in active_traces {
            if in_frontier(&record.target_slot_id) || kept(record.valid_to_ms) {
                continue;
            }
            if let Some(at) = ended_at(record.valid_from_ms.unwrap_or(record.observed_at_ms)) {
                let revision = historical_trace_revision(&record, at, write);
                trace_docs.push(dependency_trace_doc(&revision));
            }
            record.status = MemoryStatus::Superseded;
            record.projected_at_ms = write.time_ms;
            record.superseded_at_ms = Some(write.time_ms);
            trace_docs.push(dependency_trace_doc(&record));
        }
        let trace_docs = trace_docs
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .map_err(json_error)?;
        upsert_many(&self.dependency_traces, trace_docs)
    }

    /// The one state projector: projects the current claims of `frontier.slot_ids` into durable
    /// state and dependency traces, reconciling validity intervals against the active versions.
    /// Writes and the scope rebuild both call it; only the frontier differs.
    pub(crate) fn project_state_slots(
        &self,
        scope: &MemoryScope,
        frontier: StateProjectionFrontier<'_>,
    ) -> ZResult<Vec<StateRecord>> {
        let StateProjectionFrontier {
            slot_ids,
            claims,
            applications,
            valid_at_ms,
            write,
        } = frontier;
        if slot_ids.is_empty() {
            return Ok(Vec::new());
        }
        let corrected =
            self.corrected_slot_versions_and_ended_members(scope, slot_ids, valid_at_ms)?;
        let mut claims = match claims {
            Some(mut claims) => {
                apply_slot_cardinality(&mut claims, &corrected.multi_slots);
                claims
            }
            None => resolve_current_claims(corrected.versions.clone(), usize::MAX),
        };
        claims.retain(|claim| claim.scope == *scope);
        let rules = self.rules_touching_slots(scope, slot_ids, valid_at_ms)?;
        let rule_ids_by_claim = self.rule_ids_for_projected_claims(scope, &claims, applications)?;
        let mut records = versioned_state_records(
            scope,
            &claims,
            &corrected.ended_members,
            &rule_ids_by_claim,
            write,
        );
        records.extend(
            same_instant_predecessors(&corrected.versions, &claims)
                .map(|claim| state_record_from_claim(claim, &rule_ids_by_claim, write.time_ms))
                .map(|record| versioned_state_record(record, write)),
        );
        let mut slots = slot_records_from_projection(
            scope,
            &claims,
            &rules,
            applications,
            write.time_ms,
            valid_at_ms,
        );
        self.write_slot_identities(scope, slot_ids, &mut slots, write)?;

        let active_records = self.current_state_records_for_slot_ids(scope, slot_ids)?;
        let future = self.project_future_set_snapshots(
            scope,
            slot_ids,
            &active_records,
            (&rule_ids_by_claim, &corrected.multi_slots),
            (valid_at_ms, &records),
            write,
        )?;
        records.extend(future.snapshots);
        let records_at_valid_time = active_records
            .iter()
            .filter(|record| state_record_valid_at(record, valid_at_ms))
            .cloned()
            .collect::<Vec<_>>();
        if applications.is_empty()
            && future.emptied.is_empty()
            && state_record_sets_semantically_equal(&records, &records_at_valid_time)
        {
            return Ok(records_at_valid_time);
        }
        self.write_state_versions(
            &mut records,
            active_records,
            write,
            valid_at_ms,
            &future.emptied,
        )?;
        self.write_dependency_traces(scope, slot_ids, &claims, applications, valid_at_ms, write)?;
        Ok(records)
    }

    fn corrected_slot_versions_and_ended_members(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
        valid_at_ms: Option<i64>,
    ) -> ZResult<CorrectedSlotVersions> {
        let all_versions =
            self.scan_claim_versions_for_slot_ids(scope, slot_ids, usize::MAX, None)?;
        let multi_slots = multi_valued_slot_keys(&all_versions);
        let ended = all_versions
            .iter()
            .filter(|claim| {
                let is_set = claim.is_set_valued()
                    || (claim.cardinality.is_none()
                        && matches!(claim.status, MemoryStatus::Active)
                        && matches!(claim.polarity, ClaimPolarity::Affirmative)
                        && crate::is_direct_state_claim(claim)
                        && !matches!(claim.claim_kind, ClaimKind::Constraint)
                        && claim.object_value.is_some()
                        && multi_slots
                            .contains(&(claim_slot_lifecycle_key(claim), claim.scope.clone())));
                is_set
                    && claim
                        .valid_to_ms
                        .zip(valid_at_ms)
                        .is_some_and(|(to, at)| to <= at)
            })
            .cloned()
            .collect::<Vec<_>>();
        let corrections =
            self.scan_claim_corrections_for_claims(scope, &all_versions, valid_at_ms)?;
        let mut ended = ended
            .into_iter()
            .flat_map(|claim| {
                let before_end = claim.valid_to_ms.map(|to| to.saturating_sub(1));
                let context = all_versions
                    .iter()
                    .filter(|other| other.id != claim.id)
                    .cloned()
                    .collect::<Vec<_>>();
                apply_corrections_to_claims(vec![claim], &context, &corrections, before_end)
            })
            .collect::<Vec<_>>();
        apply_slot_cardinality(&mut ended, &multi_slots);
        let mut versions = corrected_versions_at(all_versions, &corrections, valid_at_ms);
        apply_slot_cardinality(&mut versions, &multi_slots);
        versions.retain(|claim| claim.scope == *scope);
        ended.retain(|claim| claim.scope == *scope);
        Ok(CorrectedSlotVersions {
            versions,
            ended_members: ended,
            multi_slots,
        })
    }

    fn rule_ids_for_projected_claims(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        applications: &[ResolvedRuleApplication],
    ) -> ZResult<BTreeMap<MemoryId, Vec<MemoryId>>> {
        let mut rule_ids_by_claim = rule_ids_by_claim(applications);
        // An active derived claim that no application of this projection derives keeps the rules
        // of its traces.
        let underived_ids = claims
            .iter()
            .filter(|claim| {
                claim_state_record_kind(claim) == StateRecordKind::Derived
                    && !rule_ids_by_claim.contains_key(&claim.id)
            })
            .map(|claim| claim.id.clone())
            .collect::<BTreeSet<_>>();
        for trace in
            self.current_dependency_traces(scope, TraceLink::DerivedClaim, &underived_ids)?
        {
            let rule_ids = rule_ids_by_claim.entry(trace.derived_claim_id).or_default();
            if !rule_ids.contains(&trace.rule_id) {
                rule_ids.push(trace.rule_id);
            }
        }
        Ok(rule_ids_by_claim)
    }

    /// Rules whose trigger or target is one of `slot_ids`.
    fn rules_touching_slots(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
        valid_at_ms: Option<i64>,
    ) -> ZResult<Vec<RuleRecord>> {
        let touches = |slot_id: &Option<MemoryId>| {
            slot_id
                .as_ref()
                .is_some_and(|slot_id| slot_ids.contains(slot_id))
        };
        Ok(self
            .scan_rules(scope, usize::MAX, valid_at_ms)?
            .into_iter()
            .filter(|rule| rule.scope == *scope)
            .filter(|rule| touches(&rule.trigger_slot_id) || touches(&rule.target_slot_id))
            .collect())
    }

    /// Merges the projected slot identities with the active ones and writes their revisions.
    fn write_slot_identities(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
        slots: &mut Vec<CanonicalSlotRecord>,
        write: ProjectionWrite<'_>,
    ) -> ZResult<()> {
        let active_slots = self.current_slots_for_slot_keys(scope, slot_ids)?;
        merge_slot_identity_records(slots, active_slots);
        prepare_slot_identity_revisions(slots, write);
        let slot_docs = slots
            .iter()
            .map(|record| slot_doc(record).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        if !slot_docs.is_empty() {
            upsert_many(&self.slots, slot_docs)?;
        }
        Ok(())
    }

    /// Reconciles the new state versions' validity intervals against the active versions and
    /// writes the new, historical, and superseded versions.
    fn write_state_versions(
        &self,
        records: &mut Vec<StateRecord>,
        active_records: Vec<StateRecord>,
        write: ProjectionWrite<'_>,
        valid_at_ms: Option<i64>,
        emptied_sets: &BTreeMap<MemoryId, i64>,
    ) -> ZResult<()> {
        let (historical_revisions, superseded_records) = reconcile_state_record_intervals(
            records,
            active_records,
            write,
            valid_at_ms,
            emptied_sets,
        );
        let state_docs = records
            .iter()
            .chain(historical_revisions.iter())
            .chain(superseded_records.iter())
            .map(|record| state_record_doc(record).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        upsert_many(&self.state_records, state_docs)
    }

    /// Writes one dependency trace per rule application on the frontier, reconciled against the
    /// active traces of those slots.
    fn write_dependency_traces(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
        claims: &[ClaimRecord],
        applications: &[ResolvedRuleApplication],
        valid_at_ms: Option<i64>,
        write: ProjectionWrite<'_>,
    ) -> ZResult<()> {
        let mut traces = versioned_dependency_traces(scope, slot_ids, applications, write);
        let active_traces =
            self.current_dependency_traces(scope, TraceLink::TargetSlot, slot_ids)?;
        let active_claim_ids = claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<BTreeSet<_>>();
        let (historical_traces, superseded_traces) = reconcile_dependency_trace_intervals(
            &mut traces,
            active_traces,
            &active_claim_ids,
            write,
            valid_at_ms,
        );
        let trace_docs = traces
            .iter()
            .chain(historical_traces.iter())
            .chain(superseded_traces.iter())
            .map(|record| dependency_trace_doc(record).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        upsert_many(&self.dependency_traces, trace_docs)
    }
}

/// A rebuild is named by its inputs and by the versions it starts from, so two rebuilds over the
/// same claims still write distinct versions.
fn rebuild_write_key(
    scope: &MemoryScope,
    valid_at_ms: Option<i64>,
    claims: &[ClaimRecord],
    active_states: &[StateRecord],
    active_traces: &[DependencyTraceRecord],
) -> String {
    let mut claim_ids = claims
        .iter()
        .map(|claim| claim.id.as_str())
        .collect::<Vec<_>>();
    claim_ids.sort_unstable();
    let prior_ids = active_states
        .iter()
        .map(|record| record.id.as_str())
        .chain(active_traces.iter().map(|record| record.id.as_str()))
        .collect::<Vec<_>>();
    let valid_at = valid_at_ms.map(|at| at.to_string()).unwrap_or_default();
    stable_hash_hex(&[
        &scope.space_id,
        &valid_at,
        &claim_ids.join("\u{0}"),
        &prior_ids.join("\u{0}"),
    ])
}

fn rule_ids_by_claim(
    applications: &[ResolvedRuleApplication],
) -> BTreeMap<MemoryId, Vec<MemoryId>> {
    let mut rule_ids = BTreeMap::<MemoryId, Vec<MemoryId>>::new();
    for application in applications {
        rule_ids
            .entry(application.claim.id.clone())
            .or_default()
            .push(application.rule_id.clone());
    }
    rule_ids
}

/// State records of `claims` as new versions of this write, sorted by id. A set starts no
/// earlier than the end of a member in `ended_set_members` that left it.
fn versioned_state_records(
    scope: &MemoryScope,
    claims: &[ClaimRecord],
    ended_set_members: &[ClaimRecord],
    rule_ids_by_claim: &BTreeMap<MemoryId, Vec<MemoryId>>,
    write: ProjectionWrite<'_>,
) -> Vec<StateRecord> {
    let mut records = state_records_from_claims(scope, claims, rule_ids_by_claim, write.time_ms);
    start_set_states_after_member_ends(&mut records, ended_set_members);
    let mut records = records
        .into_iter()
        .map(|record| versioned_state_record(record, write))
        .collect::<Vec<_>>();
    records.sort_by(|a, b| a.id.cmp(&b.id));
    records
}

/// `record` as a new version of this write. One write can project the same state at two valid
/// times, so the start of the version is part of its id.
fn versioned_state_record(mut record: StateRecord, write: ProjectionWrite<'_>) -> StateRecord {
    record.projected_at_ms = write.time_ms;
    record.recorded_at_ms = write.time_ms;
    record.superseded_at_ms = None;
    record.id = versioned_projection_id(
        &record.state_key,
        write.key,
        &[
            record.state_kind.as_str(),
            record.object_value.as_deref().unwrap_or_default(),
            &record.members.join("\u{0}"),
            &record.claim_ids.join("\u{0}"),
            &record
                .valid_from_ms
                .map(|from| from.to_string())
                .unwrap_or_default(),
        ],
    );
    record
}

/// Dependency traces of the applications that derived a claim on one of `slot_ids`, as new
/// versions of this write.
fn versioned_dependency_traces(
    scope: &MemoryScope,
    slot_ids: &BTreeSet<MemoryId>,
    applications: &[ResolvedRuleApplication],
    write: ProjectionWrite<'_>,
) -> Vec<DependencyTraceRecord> {
    applications
        .iter()
        .filter(|application| {
            application
                .claim
                .slot_id
                .as_ref()
                .is_some_and(|slot_id| slot_ids.contains(slot_id))
        })
        .map(|application| {
            let mut record = dependency_trace_from_application(scope, application, write.time_ms);
            record.recorded_at_ms = write.time_ms;
            record.superseded_at_ms = None;
            record.id = versioned_projection_id(
                &record.trace_key,
                write.key,
                &[
                    &record.rule_id,
                    &record.trigger_claim_id,
                    &record.derived_claim_id,
                ],
            );
            record
        })
        .collect()
}

/// The slots that took all the claims of another slot, and the times their claims and
/// corrections change them.
struct MergedSlots {
    slot_ids: BTreeSet<MemoryId>,
    boundaries: BTreeSet<i64>,
}

fn merged_slots(
    moves: &BTreeMap<MemoryId, SlotPlace>,
    canonical: &[ClaimRecord],
    corrections: &[CorrectionRecord],
) -> MergedSlots {
    let slot_ids = moves
        .values()
        .map(|(slot_id, _)| slot_id.clone())
        .collect::<BTreeSet<_>>();
    let on_slots =
        |slot_id: &Option<MemoryId>| slot_id.as_ref().is_some_and(|id| slot_ids.contains(id));
    let claims = canonical
        .iter()
        .filter(|claim| on_slots(&claim.slot_id))
        .collect::<Vec<_>>();
    let boundaries = claims
        .iter()
        .map(|claim| claim.valid_from_ms.unwrap_or(claim.observed_at_ms))
        .chain(claims.iter().filter_map(|claim| claim.valid_to_ms))
        .chain(
            corrections
                .iter()
                .filter(|correction| on_slots(&correction.target_slot_id))
                .map(|correction| correction.effective_at_ms),
        )
        .collect();
    MergedSlots {
        slot_ids,
        boundaries,
    }
}
