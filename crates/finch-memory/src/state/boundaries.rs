use super::*;

impl MemoryStore {
    pub(super) fn plan_batch_boundaries(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        corrections: &[CorrectionRecord],
        rules: &[RuleRecord],
        restated: &RestatedClaims<'_>,
    ) -> ZResult<BoundaryPlan> {
        let mut rule_trigger_claims = self.rule_trigger_claims_by_boundary(rules)?;
        // A stored claim that the batch retired changes its slot, and the rules it triggers, at
        // its start.
        for claim in restated.retired {
            rule_trigger_claims
                .entry(claim_start_ms(claim))
                .or_default()
                .push(claim.clone());
        }
        let mut valid_boundaries = batch_valid_boundaries(claims, corrections, rules);
        let ending = restated
            .rescanned
            .iter()
            .filter(|claim| claim.valid_to_ms.is_some())
            .cloned()
            .collect::<Vec<_>>();
        let mut rescan_boundaries = restated
            .rescanned
            .iter()
            .map(claim_start_ms)
            .chain(ending.iter().filter_map(|claim| claim.valid_to_ms))
            .chain(
                restated
                    .corrections
                    .iter()
                    .map(|correction| correction.effective_at_ms),
            )
            .collect::<BTreeSet<_>>();
        valid_boundaries.extend(rescan_boundaries.iter().copied());
        let mut rescanned_slot_ids = self.correction_target_slot_ids(scope, corrections)?;
        rescanned_slot_ids.extend(self.correction_target_slot_ids(scope, restated.corrections)?);
        rescanned_slot_ids.extend(
            restated
                .rescanned
                .iter()
                .filter_map(|claim| claim.slot_id.clone()),
        );
        // A stored correction after the batch's earliest boundary can end what the batch writes.
        let later_corrections = match valid_boundaries.iter().min() {
            Some(&earliest) => {
                let slot_ids = claims
                    .iter()
                    .filter_map(|claim| claim.slot_id.clone())
                    .chain(rescanned_slot_ids.iter().cloned())
                    .collect();
                self.claim_corrections_after(scope, &slot_ids, earliest)?
            }
            None => Vec::new(),
        };
        valid_boundaries.extend(later_corrections.iter().map(|c| c.effective_at_ms));
        rescanned_slot_ids.extend(self.correction_target_slot_ids(scope, &later_corrections)?);
        let all_corrections = [corrections, restated.corrections].concat();
        rescan_boundaries.extend(self.forgotten_claim_starts_after(scope, &all_corrections)?);
        valid_boundaries.extend(rescan_boundaries.iter().copied());
        valid_boundaries.extend(rule_trigger_claims.keys().copied());
        // A moved claim or correction can reach a later-starting rule on its new slot.
        let start_claims = [claims, restated.retired, restated.rescanned].concat();
        let rule_starts = self.rule_starts_after_batch(scope, &start_claims, &all_corrections)?;
        valid_boundaries.extend(rule_starts.keys().copied());
        valid_boundaries.sort_unstable();
        valid_boundaries.dedup();
        Ok(BoundaryPlan {
            valid_boundaries,
            rule_trigger_claims,
            rule_starts,
            later_corrections,
            rescan_boundaries,
            rescanned_slot_ids,
            ending,
        })
    }

    /// The trigger claims the batch fires the reconciled rules on, by boundary.
    fn rule_trigger_claims_by_boundary(
        &self,
        rules: &[RuleRecord],
    ) -> ZResult<BTreeMap<i64, Vec<ClaimRecord>>> {
        let mut by_boundary = BTreeMap::<i64, Vec<ClaimRecord>>::new();
        for rule in rules {
            for (at_ms, trigger_claims) in self.rule_trigger_firings(rule)? {
                if let Some(at_ms) = at_ms {
                    by_boundary.entry(at_ms).or_default().extend(trigger_claims);
                }
            }
        }
        Ok(by_boundary)
    }

    /// The stored rules that start after a batch claim on their trigger, or after a batch
    /// correction while a claim it corrects holds.
    fn rule_starts_after_batch(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        corrections: &[CorrectionRecord],
    ) -> ZResult<RuleStarts> {
        let mut rule_starts = RuleStarts::new();
        self.queue_rule_starts_after_claims(scope, claims, None, &mut rule_starts)?;
        for correction in corrections {
            let one = std::slice::from_ref(correction);
            let slot_ids = self.correction_target_slot_ids(scope, one)?;
            // A forget also changes its slots where a claim it forgets starts.
            let forgotten_starts = self.forgotten_claim_starts_after(scope, one)?;
            for at_ms in std::iter::once(correction.effective_at_ms).chain(forgotten_starts) {
                let at_ms = Some(at_ms);
                let mut corrected =
                    self.scan_current_claims_for_slot_ids(scope, &slot_ids, usize::MAX, at_ms)?;
                corrected.retain(|claim| claim.scope == *scope);
                self.queue_rule_starts_after_claims(scope, &corrected, at_ms, &mut rule_starts)?;
            }
        }
        Ok(rule_starts)
    }

    /// Slots the corrections target directly or through the claims they target.
    pub(crate) fn correction_target_slot_ids(
        &self,
        scope: &MemoryScope,
        corrections: &[CorrectionRecord],
    ) -> ZResult<BTreeSet<MemoryId>> {
        let target_ids = corrections
            .iter()
            .flat_map(|correction| correction.target_ids.iter().cloned())
            .collect::<BTreeSet<_>>();
        let target_claims = if target_ids.is_empty() {
            Vec::new()
        } else {
            self.claims_by_ids(scope, &target_ids.into_iter().collect::<Vec<_>>())?
        };
        Ok(corrections
            .iter()
            .filter_map(|correction| correction.target_slot_id.clone())
            .chain(target_claims.into_iter().filter_map(|claim| claim.slot_id))
            .collect())
    }

    /// Evaluates the rules at every boundary in valid-time order, writing each boundary's
    /// derived claims before the next boundary evaluates. A stored rule that starts after a
    /// derived claim adds its start as a boundary.
    pub(super) fn propagate_batch_boundaries(
        &self,
        inputs: &BoundaryInputs<'_>,
        claim_embeddings: &mut BTreeMap<MemoryId, Vec<f32>>,
    ) -> ZResult<BatchPropagation> {
        let mut changed_claims = Vec::new();
        let mut known_ids = inputs
            .claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<BTreeSet<_>>();
        let mut rule_applications = Vec::new();
        let mut boundary_application_ranges = BTreeMap::new();
        let mut boundaries = inputs
            .plan
            .valid_boundaries
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let mut rule_starts = inputs.plan.rule_starts.clone();
        while let Some(boundary) = boundaries.pop_first() {
            let mut boundary_claims = self.claims_changed_at_boundary(inputs, boundary)?;
            boundary_claims.extend(self.rule_start_trigger_claims(&mut rule_starts, boundary)?);
            dedupe_claims_by_id(&mut boundary_claims);
            let applications =
                self.rule_applications_at_boundary(inputs, boundary, &boundary_claims, &known_ids)?;
            changed_claims.extend(boundary_claims);
            changed_claims
                .extend(self.retire_derivations_of_replaced_triggers(inputs.scope, &applications)?);
            let derived = applications
                .iter()
                .map(|application| &application.claim)
                .collect::<Vec<_>>();
            self.write_derived_claims(inputs.scope, &derived, claim_embeddings)?;
            known_ids.extend(derived.iter().map(|claim| claim.id.clone()));
            let derived = derived.into_iter().cloned().collect::<Vec<_>>();
            self.queue_rule_starts_after_claims(
                inputs.scope,
                &derived,
                Some(boundary),
                &mut rule_starts,
            )?;
            boundaries.extend(rule_starts.keys().copied());
            let start = rule_applications.len();
            rule_applications.extend(applications);
            boundary_application_ranges.insert(boundary, (start, rule_applications.len()));
        }
        dedupe_claims_by_id(&mut changed_claims);
        Ok(BatchPropagation {
            changed_claims,
            rule_applications,
            boundary_application_ranges,
        })
    }

    /// Claims whose state changes at `boundary`: batch claims starting or ending there, the
    /// trigger claims a rule fires on there, and the current claims of the rescanned slots when a
    /// batch or later stored correction takes effect there, or at a rescan boundary.
    fn claims_changed_at_boundary(
        &self,
        inputs: &BoundaryInputs<'_>,
        boundary: i64,
    ) -> ZResult<Vec<ClaimRecord>> {
        let plan = inputs.plan;
        let mut changed = inputs
            .claims
            .iter()
            .filter(|claim| claim_start_ms(claim) == boundary)
            .cloned()
            .collect::<Vec<_>>();
        changed.extend(
            inputs
                .claims
                .iter()
                .filter(|claim| claim.valid_to_ms == Some(boundary))
                .map(|claim| expired_at(claim.clone(), boundary)),
        );
        if let Some(trigger_claims) = plan.rule_trigger_claims.get(&boundary) {
            changed.extend(trigger_claims.iter().cloned());
        }
        // A rescanned claim that a correction ended earlier does not end again.
        let ending_ids = plan
            .ending
            .iter()
            .filter(|claim| claim.valid_to_ms == Some(boundary))
            .map(|claim| claim.id.clone())
            .collect::<BTreeSet<_>>();
        if !ending_ids.is_empty() {
            let slot_ids = plan
                .ending
                .iter()
                .filter(|claim| ending_ids.contains(&claim.id))
                .filter_map(|claim| claim.slot_id.clone())
                .collect();
            changed.extend(
                self.scan_current_claims_for_slot_ids(
                    inputs.scope,
                    &slot_ids,
                    usize::MAX,
                    Some(boundary.saturating_sub(1)),
                )?
                .into_iter()
                .filter(|claim| {
                    ending_ids.contains(&claim.id) && matches!(claim.status, MemoryStatus::Active)
                })
                .map(|claim| expired_at(claim, boundary)),
            );
        }
        if plan.rescan_boundaries.contains(&boundary)
            || inputs
                .corrections
                .iter()
                .chain(&plan.later_corrections)
                .any(|correction| correction.effective_at_ms == boundary)
        {
            changed.extend(
                self.scan_current_claims_for_slot_ids(
                    inputs.scope,
                    &plan.rescanned_slot_ids,
                    usize::MAX,
                    Some(boundary),
                )?
                .into_iter()
                .filter(|claim| claim.scope == *inputs.scope),
            );
        }
        dedupe_claims_by_id(&mut changed);
        Ok(changed)
    }

    /// Rule applications at `boundary`: the changed claims', plus the retraction of whatever a
    /// rule ending there had derived from its trigger.
    fn rule_applications_at_boundary(
        &self,
        inputs: &BoundaryInputs<'_>,
        boundary: i64,
        boundary_claims: &[ClaimRecord],
        known_ids: &BTreeSet<MemoryId>,
    ) -> ZResult<Vec<ResolvedRuleApplication>> {
        let mut applications = self.resolve_rules_for_changed_claims_at(
            boundary_claims,
            known_ids,
            inputs.max_rule_hops,
            Some(boundary),
        )?;
        let expiring_trigger_slot_ids = inputs
            .rules
            .iter()
            .filter(|rule| rule.valid_to_ms == Some(boundary))
            .filter_map(|rule| rule.trigger_slot_id.clone())
            .collect::<BTreeSet<_>>();
        if expiring_trigger_slot_ids.is_empty() {
            return Ok(applications);
        }
        let before_expiry = boundary.saturating_sub(1);
        let expired_triggers = self
            .scan_current_claims_for_slot_ids(
                inputs.scope,
                &expiring_trigger_slot_ids,
                usize::MAX,
                Some(before_expiry),
            )?
            .into_iter()
            .filter(|claim| claim.scope == *inputs.scope)
            .map(|claim| expired_at(claim, boundary))
            .collect::<Vec<_>>();
        applications.extend(self.resolve_rules_for_changed_claims_at(
            &expired_triggers,
            known_ids,
            inputs.max_rule_hops,
            Some(before_expiry),
        )?);
        retain_first_by_id(&mut applications, |application| &application.claim.id);
        Ok(applications)
    }

    pub(crate) fn write_derived_claims(
        &self,
        scope: &MemoryScope,
        derived: &[&ClaimRecord],
        claim_embeddings: &mut BTreeMap<MemoryId, Vec<f32>>,
    ) -> ZResult<()> {
        // A stored derived claim keeps the embedding that its first write gave it.
        let unembedded = derived
            .iter()
            .filter(|claim| !claim_embeddings.contains_key(&claim.id))
            .map(|claim| claim.id.clone())
            .collect::<Vec<_>>();
        if !unembedded.is_empty() {
            let fetched = self.claims.fetch(unembedded.clone())?;
            for id in unembedded {
                let Some(doc) = fetched.get(&id) else {
                    continue;
                };
                if let Some(embedding) = doc
                    .get_vec_f32("embedding")
                    .filter(|embedding| doc_matches_scope(doc, scope) && !embedding.is_empty())
                {
                    claim_embeddings.insert(id, embedding.to_vec());
                }
            }
        }
        self.extend_claim_embeddings_from_sources(scope, derived, claim_embeddings)?;
        let derived_docs = claim_docs_with_embeddings(derived, claim_embeddings, &BTreeSet::new())?;
        upsert_many(&self.claims, derived_docs)
    }

    /// One batch is one write: every boundary shares its key. The versions it starts from are
    /// part of its identity, so repeating a batch never reuses a key.
    pub(super) fn batch_write_key(
        &self,
        scope: &MemoryScope,
        propagation_seed: &str,
        written: &BatchRecords<'_>,
        affected_slot_ids: &BTreeSet<MemoryId>,
    ) -> ZResult<String> {
        let mut write_ids = written
            .claims
            .iter()
            .map(|claim| claim.id.as_str())
            .chain(written.rules.iter().map(|rule| rule.id.as_str()))
            .chain(
                written
                    .corrections
                    .iter()
                    .map(|correction| correction.id.as_str()),
            )
            .chain(written.entities.iter().map(|entity| entity.id.as_str()))
            .chain(written.slot_aliases.iter().map(|alias| alias.id.as_str()))
            .collect::<Vec<_>>();
        write_ids.sort_unstable();
        let prior_ids = self
            .current_state_records_for_slot_ids(scope, affected_slot_ids)?
            .into_iter()
            .map(|record| record.id)
            .collect::<Vec<_>>();
        Ok(stable_hash_hex(&[
            propagation_seed,
            &write_ids.join("\u{0}"),
            &prior_ids.join("\u{0}"),
        ]))
    }

    /// Projects the affected slots once per boundary with that boundary's rule applications, or
    /// once at the current time when the batch has no boundary.
    pub(super) fn project_batch_boundaries(
        &self,
        scope: &MemoryScope,
        affected_slot_ids: &BTreeSet<MemoryId>,
        valid_boundaries: &[i64],
        propagation: &BatchPropagation,
        write: ProjectionWrite<'_>,
    ) -> ZResult<Vec<StateRecord>> {
        if valid_boundaries.is_empty() {
            return self.project_state_slots(
                scope,
                StateProjectionFrontier {
                    slot_ids: affected_slot_ids,
                    claims: None,
                    applications: &propagation.rule_applications,
                    valid_at_ms: None,
                    write,
                },
            );
        }
        let mut state_records = Vec::new();
        for &boundary in valid_boundaries {
            let applications = propagation
                .boundary_application_ranges
                .get(&boundary)
                .and_then(|&(start, end)| propagation.rule_applications.get(start..end))
                .unwrap_or_default();
            state_records.extend(self.project_state_slots(
                scope,
                StateProjectionFrontier {
                    slot_ids: affected_slot_ids,
                    claims: None,
                    applications,
                    valid_at_ms: Some(boundary),
                    write,
                },
            )?);
        }
        Ok(state_records)
    }
}

fn claim_start_ms(claim: &ClaimRecord) -> i64 {
    claim.valid_from_ms.unwrap_or(claim.observed_at_ms)
}

/// `claim` restated as having expired at `boundary`.
fn expired_at(mut claim: ClaimRecord, boundary: i64) -> ClaimRecord {
    claim.status = MemoryStatus::Expired;
    claim.observed_at_ms = boundary;
    claim.valid_from_ms = Some(boundary);
    claim.valid_to_ms = None;
    claim
}

/// Starts and ends of the batch's claims, correction times, and reconciled rule windows.
fn batch_valid_boundaries(
    claims: &[ClaimRecord],
    corrections: &[CorrectionRecord],
    rules: &[RuleRecord],
) -> Vec<i64> {
    claims
        .iter()
        .map(claim_start_ms)
        .chain(claims.iter().filter_map(|claim| claim.valid_to_ms))
        .chain(
            corrections
                .iter()
                .map(|correction| correction.effective_at_ms),
        )
        .chain(rules.iter().filter_map(|rule| rule.valid_from_ms))
        .chain(rules.iter().filter_map(|rule| rule.valid_to_ms))
        .collect()
}

/// Every slot the batch touches: those of its changed and derived claims, its reconciled
/// rules' endpoints, and its rescanned slots.
pub(super) fn batch_affected_slot_ids(
    inputs: &BoundaryInputs<'_>,
    propagation: &BatchPropagation,
    derived_claims: &[ClaimRecord],
) -> BTreeSet<MemoryId> {
    propagation
        .changed_claims
        .iter()
        .chain(derived_claims)
        .filter_map(|claim| claim.slot_id.clone())
        .chain(rule_endpoint_slot_ids(inputs.rules))
        .chain(inputs.plan.rescanned_slot_ids.iter().cloned())
        .collect()
}

fn rule_endpoint_slot_ids(rules: &[RuleRecord]) -> impl Iterator<Item = MemoryId> + '_ {
    rules
        .iter()
        .filter_map(|rule| rule.trigger_slot_id.clone())
        .chain(rules.iter().filter_map(|rule| rule.target_slot_id.clone()))
}
