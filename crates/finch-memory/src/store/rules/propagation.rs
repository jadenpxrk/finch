use super::*;

impl MemoryStore {
    /// Fires a newly stored rule on its trigger's claims and projects what it derives. A rule
    /// whose trigger has no claim and whose endpoint slots already exist changes nothing.
    pub(super) fn propagate_new_rule(&self, record: &RuleRecord) -> ZResult<()> {
        if record.trigger_slot_id.is_none() {
            return Ok(());
        }
        let mut firings = self.rule_trigger_firings(record)?;
        if firings.is_empty() {
            if self.rule_endpoint_slots_exist(record)? {
                return Ok(());
            }
            // The projection still writes the rule's endpoint slots.
            firings.insert(record.valid_from_ms, Vec::new());
        }
        self.store_rule_firings(
            &record.scope,
            record.target_slot_id.as_ref(),
            firings,
            RuleStarts::new(),
            &record.id,
        )
    }

    /// The claims a rule fires on, by the valid time it fires at: the trigger's current claims
    /// at the rule's start, and again at each later change of the trigger while the rule is in
    /// force. A change is the start of a trigger claim or a correction of one. Every firing has
    /// a valid time.
    pub(crate) fn rule_trigger_firings(
        &self,
        rule: &RuleRecord,
    ) -> ZResult<BTreeMap<Option<i64>, Vec<ClaimRecord>>> {
        let Some(trigger_slot_id) = rule.trigger_slot_id.clone() else {
            return Ok(BTreeMap::new());
        };
        // One read of the trigger slot serves every change time.
        let versions = self.scan_claim_versions_for_slot_ids(
            &rule.scope,
            &BTreeSet::from([trigger_slot_id]),
            usize::MAX,
            None,
        )?;
        let corrections = self.scan_claim_corrections_for_claims(&rule.scope, &versions, None)?;
        let change_times = versions
            .iter()
            .filter(|claim| claim.scope == rule.scope)
            .map(claim_effective_from_ms)
            .chain(
                corrections
                    .iter()
                    .map(|correction| correction.effective_at_ms),
            )
            .filter(|at| {
                rule.valid_from_ms.is_none_or(|from| *at > from)
                    && rule_in_force_at(rule, Some(*at))
            })
            .map(Some)
            .collect::<BTreeSet<_>>();
        let mut firings = BTreeMap::new();
        let mut previous = None;
        // A rule without a start fires first at the earliest change of its trigger.
        let start = rule.valid_from_ms.map(Some);
        for at_ms in start.into_iter().chain(change_times) {
            let mut claims = resolve_current_claims(
                corrected_versions_at(versions.clone(), &corrections, at_ms),
                usize::MAX,
            );
            claims.retain(|claim| claim.scope == rule.scope);
            // The rule fires again only where its trigger's claims change.
            if previous.as_ref() == Some(&claims) {
                continue;
            }
            if !claims.is_empty() {
                firings.insert(at_ms, claims.clone());
            }
            previous = Some(claims);
        }
        Ok(firings)
    }

    /// Queues, by start, the bound rules of `scope` triggered by a claim's slot that start while
    /// the claim holds, after its start and after `after_ms`. It reads only the rules on the
    /// claims' slots.
    pub(crate) fn queue_rule_starts_after_claims(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        after_ms: Option<i64>,
        starts: &mut RuleStarts,
    ) -> ZResult<()> {
        let starts_inside = |rule: &RuleRecord, claim: &ClaimRecord| {
            rule.trigger_slot_id.is_some()
                && rule.trigger_slot_id == claim.slot_id
                && rule.valid_from_ms.is_some_and(|from| {
                    from > claim_effective_from_ms(claim)
                        && after_ms.is_none_or(|after| from > after)
                        && claim.valid_to_ms.is_none_or(|to| from < to)
                })
        };
        let slot_ids = claims
            .iter()
            .filter_map(|claim| claim.slot_id.as_deref())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        for chunk in slot_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(format!(
                    "{} AND status = 'active' AND ({})",
                    scope_filter(scope),
                    sql_or_eq_list("trigger_slot_id", chunk.iter().copied()),
                ))
                .with_output_fields(output_fields(RULE_OUTPUT_FIELDS));
            for doc in self.rules.scan_filter_only(query)? {
                let rule = rule_from_doc(&doc)?;
                if rule.scope != *scope
                    || !rule_endpoints_bound(&rule)
                    || !claims.iter().any(|claim| starts_inside(&rule, claim))
                {
                    continue;
                }
                if let Some(start) = rule.valid_from_ms {
                    starts
                        .entry(start)
                        .or_default()
                        .insert(rule.id.clone(), rule);
                }
            }
        }
        Ok(())
    }

    /// Takes the rules queued to start at `at_ms` and returns the claims of each rule's own
    /// scope current on its trigger slot now, after every earlier firing is written.
    pub(crate) fn rule_start_trigger_claims(
        &self,
        starts: &mut RuleStarts,
        at_ms: i64,
    ) -> ZResult<Vec<ClaimRecord>> {
        let mut claims = Vec::new();
        for rule in starts.remove(&at_ms).unwrap_or_default().into_values() {
            let mut trigger_claims = self.scan_current_claims_for_slot_ids(
                &rule.scope,
                &rule.trigger_slot_id.iter().cloned().collect(),
                usize::MAX,
                Some(at_ms),
            )?;
            trigger_claims.retain(|claim| claim.scope == rule.scope);
            claims.extend(trigger_claims);
        }
        Ok(claims)
    }

    /// Resolves and projects each firing in valid-time order as one write keyed by `write_key`.
    /// Each rule in `rule_starts`, and each stored rule that starts after a claim derived at one
    /// firing, fires at its start, as in a batch.
    pub(crate) fn store_rule_firings(
        &self,
        scope: &MemoryScope,
        anchor_slot_id: Option<&MemoryId>,
        mut firings: BTreeMap<Option<i64>, Vec<ClaimRecord>>,
        mut rule_starts: RuleStarts,
        write_key: &str,
    ) -> ZResult<()> {
        let mut known_ids = BTreeSet::new();
        for start in rule_starts.keys() {
            firings.entry(Some(*start)).or_default();
        }
        while let Some((valid_at_ms, mut changed_claims)) = firings.pop_first() {
            if let Some(at_ms) = valid_at_ms {
                changed_claims.extend(self.rule_start_trigger_claims(&mut rule_starts, at_ms)?);
            }
            dedupe_claims_by_id(&mut changed_claims);
            known_ids.extend(changed_claims.iter().map(|claim| claim.id.clone()));
            let applications = self.resolve_rules_for_changed_claims_at(
                &changed_claims,
                &known_ids,
                MAX_RULE_HOPS,
                valid_at_ms,
            )?;
            known_ids.extend(
                applications
                    .iter()
                    .map(|application| application.claim.id.clone()),
            );
            self.store_and_project_applications(
                scope,
                anchor_slot_id,
                &applications,
                valid_at_ms,
                write_key,
            )?;
            let derived = applications
                .into_iter()
                .map(|application| application.claim)
                .collect::<Vec<_>>();
            if valid_at_ms.is_some() {
                self.queue_rule_starts_after_claims(
                    scope,
                    &derived,
                    valid_at_ms,
                    &mut rule_starts,
                )?;
                for start in rule_starts.keys() {
                    firings.entry(Some(*start)).or_default();
                }
            }
        }
        Ok(())
    }

    /// Retires the claims that `applications` replace, with the claims derived from them. Such a
    /// claim is active and the same rule derived it on the same slot at the same valid time,
    /// from a trigger that the newer trigger of an application replaced. A later-starting rule
    /// can derive both, when a derived trigger value starts after a direct one.
    pub(crate) fn retire_derivations_of_replaced_triggers(
        &self,
        scope: &MemoryScope,
        applications: &[ResolvedRuleApplication],
    ) -> ZResult<Vec<ClaimRecord>> {
        let slot_ids = applications
            .iter()
            .filter_map(|application| application.claim.slot_id.clone())
            .collect::<BTreeSet<_>>();
        let new_ids = applications
            .iter()
            .map(|application| application.claim.id.clone())
            .collect::<BTreeSet<_>>();
        let rivals = self
            .current_dependency_traces(scope, TraceLink::TargetSlot, &slot_ids)?
            .into_iter()
            .filter(|trace| !new_ids.contains(&trace.derived_claim_id))
            .collect::<Vec<_>>();
        if rivals.is_empty() {
            return Ok(Vec::new());
        }
        let ids = applications
            .iter()
            .map(|application| application.trigger_claim_id.clone())
            .chain(rivals.iter().flat_map(|trace| {
                [
                    trace.trigger_claim_id.clone(),
                    trace.derived_claim_id.clone(),
                ]
            }))
            .collect::<BTreeSet<_>>();
        let mut claims = self
            .claims_by_ids(scope, &ids.into_iter().collect::<Vec<_>>())?
            .into_iter()
            .map(|claim| (claim.id.clone(), claim))
            .collect::<BTreeMap<_, _>>();
        // A trigger that this write derives is not stored yet.
        for application in applications {
            claims
                .entry(application.claim.id.clone())
                .or_insert_with(|| application.claim.clone());
        }
        let replacements = rivals
            .iter()
            .flat_map(|trace| {
                applications
                    .iter()
                    .filter(|application| {
                        application_replaces_derived_trace(scope, &claims, application, trace)
                    })
                    .map(|application| (trace.derived_claim_id.clone(), &application.claim))
            })
            .collect::<Vec<_>>();
        let Some(replacing_observed_at) = replacements
            .iter()
            .map(|(_, claim)| claim.observed_at_ms)
            .min()
        else {
            return Ok(Vec::new());
        };
        let replaced_ids = replacements
            .into_iter()
            .map(|(id, _)| id)
            .collect::<BTreeSet<_>>();
        let mut retired = self.retire_derived_claims(scope, &BTreeSet::new(), &replaced_ids)?;
        // A retired claim is still a version of its slot. It orders before the claims that
        // replaced it, so it does not win their valid time.
        self.order_retired_claims_before(&mut retired, replacing_observed_at.saturating_sub(1))?;
        Ok(retired)
    }

    fn order_retired_claims_before(
        &self,
        retired: &mut [ClaimRecord],
        ordered_before: i64,
    ) -> ZResult<()> {
        let docs = self.claims.fetch(
            retired
                .iter()
                .filter(|claim| claim.observed_at_ms > ordered_before)
                .map(|claim| claim.id.clone())
                .collect(),
        )?;
        let mut reordered_docs = Vec::new();
        for claim in retired {
            if let Some(doc) = docs.get(&claim.id) {
                claim.observed_at_ms = ordered_before;
                reordered_docs.push(
                    (**doc)
                        .clone()
                        .set("observed_at_ms", finch_types::Value::I64(ordered_before)),
                );
            }
        }
        upsert_many(&self.claims, reordered_docs)
    }

    /// Retires what rule binding changes leave without a trigger: the claims of each rule that
    /// stopped binding, and the claims that a rule bound to other slots derived from a claim
    /// outside its trigger slot now. A claim that moved with the rule's trigger slot stays.
    pub(crate) fn retire_unbound_derivations(
        &self,
        scope: &MemoryScope,
        changes: &RuleBindingChanges,
    ) -> ZResult<Vec<ClaimRecord>> {
        let trigger_slots = changes
            .newly_bound
            .iter()
            .filter(|rule| changes.rebound_rule_ids.contains(&rule.id))
            .map(|rule| (rule.id.clone(), rule.trigger_slot_id.clone()))
            .collect::<BTreeMap<_, _>>();
        let mut off_trigger_ids = BTreeSet::new();
        if !trigger_slots.is_empty() {
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(scope_filter(scope))
                .with_output_fields(output_fields(DEPENDENCY_TRACE_OUTPUT_FIELDS));
            let traces = self
                .dependency_traces
                .scan_filter_only(query)?
                .iter()
                .map(|doc| dependency_trace_from_doc(doc))
                .collect::<ZResult<Vec<_>>>()?
                .into_iter()
                .filter(|trace| trace.scope == *scope && trigger_slots.contains_key(&trace.rule_id))
                .collect::<Vec<_>>();
            let trigger_ids = traces
                .iter()
                .map(|trace| trace.trigger_claim_id.clone())
                .collect::<Vec<_>>();
            let trigger_slot_ids = self
                .claims_by_ids(scope, &trigger_ids)?
                .into_iter()
                .map(|claim| (claim.id, claim.slot_id))
                .collect::<BTreeMap<_, _>>();
            off_trigger_ids.extend(
                traces
                    .into_iter()
                    .filter(|trace| {
                        trigger_slot_ids
                            .get(&trace.trigger_claim_id)
                            .is_some_and(|slot_id| {
                                Some(slot_id) != trigger_slots.get(&trace.rule_id)
                            })
                    })
                    .map(|trace| trace.derived_claim_id),
            );
        }
        self.retire_derived_claims(scope, &changes.unbound_rule_ids, &off_trigger_ids)
    }

    /// Retires the active claims that the given rules derived, the given derived claims, and the
    /// claims derived from those, because a rule that does not bind derives nothing. Returns the
    /// retired claims; the caller projects them at their starts, as it does a retracted claim.
    pub(crate) fn retire_derived_claims(
        &self,
        scope: &MemoryScope,
        rule_ids: &BTreeSet<MemoryId>,
        claim_ids: &BTreeSet<MemoryId>,
    ) -> ZResult<Vec<ClaimRecord>> {
        if rule_ids.is_empty() && claim_ids.is_empty() {
            return Ok(Vec::new());
        }
        // Superseded traces count too: a rebuild of the projection can supersede the trace of a
        // derived claim that is still active.
        let query = VectorQuery::new("", Vec::new(), usize::MAX)
            .with_filter(scope_filter(scope))
            .with_output_fields(output_fields(DEPENDENCY_TRACE_OUTPUT_FIELDS));
        let traces = self
            .dependency_traces
            .scan_filter_only(query)?
            .iter()
            .map(|doc| dependency_trace_from_doc(doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .filter(|trace| trace.scope == *scope)
            .collect::<Vec<_>>();
        let mut derived_ids = traces
            .iter()
            .filter(|trace| rule_ids.contains(&trace.rule_id))
            .map(|trace| trace.derived_claim_id.clone())
            .chain(claim_ids.iter().cloned())
            .collect::<BTreeSet<_>>();
        // A claim derived from a retired claim falls with it, at every hop of the chain.
        loop {
            let next = traces
                .iter()
                .filter(|trace| derived_ids.contains(&trace.trigger_claim_id))
                .map(|trace| trace.derived_claim_id.clone())
                .filter(|id| !derived_ids.contains(id))
                .collect::<Vec<_>>();
            if next.is_empty() {
                break;
            }
            derived_ids.extend(next);
        }
        let docs = self.claims.fetch(derived_ids.iter().cloned().collect())?;
        let mut retired = Vec::new();
        let mut retired_docs = Vec::new();
        for doc in derived_ids.iter().filter_map(|id| docs.get(id)) {
            let mut claim = claim_from_doc(doc)?;
            if claim.scope != *scope
                || !matches!(claim.status, MemoryStatus::Active)
                || crate::is_direct_state_claim(&claim)
            {
                continue;
            }
            claim.status = MemoryStatus::Superseded;
            retired_docs.push((**doc).clone().set(
                "status",
                finch_types::Value::String(claim.status.as_str().to_string()),
            ));
            retired.push(claim);
        }
        upsert_many(&self.claims, retired_docs)?;
        Ok(retired)
    }

    fn rule_endpoint_slots_exist(&self, record: &RuleRecord) -> ZResult<bool> {
        let endpoint_slot_ids = record
            .trigger_slot_id
            .iter()
            .chain(record.target_slot_id.iter())
            .cloned()
            .collect::<BTreeSet<_>>();
        let existing_slot_ids = self
            .current_slots_for_slot_keys(&record.scope, &endpoint_slot_ids)?
            .into_iter()
            .map(|slot| slot.slot_key)
            .collect::<BTreeSet<_>>();
        Ok(endpoint_slot_ids.is_subset(&existing_slot_ids))
    }

    pub(crate) fn resolve_rules_for_changed_claims(
        &self,
        changed_claims: &[ClaimRecord],
        existing_ids: &BTreeSet<String>,
        max_hops: usize,
    ) -> ZResult<Vec<ResolvedRuleApplication>> {
        let at_ms = changed_claims
            .iter()
            .map(|claim| claim.valid_from_ms.unwrap_or(claim.observed_at_ms))
            .max();
        self.resolve_rules_for_changed_claims_at(changed_claims, existing_ids, max_hops, at_ms)
    }

    pub(crate) fn resolve_rules_for_changed_claims_at(
        &self,
        changed_claims: &[ClaimRecord],
        existing_ids: &BTreeSet<String>,
        max_hops: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ResolvedRuleApplication>> {
        if max_hops == 0 {
            return Ok(Vec::new());
        }
        // A rule fires only on claims of its own scope, so each scope propagates on its own.
        let mut claims_by_scope = BTreeMap::<&MemoryScope, Vec<ClaimRecord>>::new();
        for claim in changed_claims {
            claims_by_scope
                .entry(&claim.scope)
                .or_default()
                .push(claim.clone());
        }
        let mut applications = Vec::new();
        for (scope, claims) in claims_by_scope {
            applications.extend(self.resolve_rules_in_scope(
                scope,
                &claims,
                existing_ids,
                max_hops,
                at_ms,
            )?);
        }
        Ok(applications)
    }

    /// Propagation from changed claims that all belong to `scope`.
    fn resolve_rules_in_scope(
        &self,
        scope: &MemoryScope,
        changed_claims: &[ClaimRecord],
        existing_ids: &BTreeSet<String>,
        max_hops: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ResolvedRuleApplication>> {
        let registry = self.canonical_registry_for_names_at(
            scope,
            changed_claims
                .iter()
                .filter_map(|claim| claim.subject.as_deref()),
            at_ms,
        )?;
        let mut propagation = RulePropagation {
            scope,
            registry: &registry,
            at_ms,
            known_ids: existing_ids.clone(),
            queue: changed_claims
                .iter()
                .filter_map(PropagationStep::initial)
                .collect(),
            visited: BTreeSet::new(),
            changed_claims,
            applications: Vec::new(),
        };
        while let Some(step) = propagation.queue.pop_front() {
            if step.hop < max_hops {
                self.propagate_from_trigger(&mut propagation, &step)?;
            }
        }
        Ok(propagation.applications)
    }

    /// Resolves every target slot the rules of one trigger claim reach: a derivation where the
    /// trigger carries a value, otherwise an unsupported mark on the targets it made stale.
    fn propagate_from_trigger(
        &self,
        propagation: &mut RulePropagation<'_>,
        step: &PropagationStep,
    ) -> ZResult<()> {
        let Some(trigger_slot) = claim_slot(&step.trigger) else {
            return Ok(());
        };
        let rules = self
            .rules_for_trigger_claim(
                propagation.scope,
                &step.trigger,
                usize::MAX,
                propagation.at_ms,
            )?
            .into_iter()
            .map(|rule| canonicalize_rule(rule, propagation.registry))
            .collect::<Vec<_>>();
        if rules.is_empty() {
            return Ok(());
        }
        let trigger = TriggerStep {
            step,
            trigger_slot,
            trigger_supports_value: matches!(step.trigger.status, MemoryStatus::Active)
                && matches!(step.trigger.polarity, ClaimPolarity::Affirmative)
                && step.trigger.object_value.is_some(),
            specific_target_slots: rules
                .iter()
                .filter(|rule| matches!(rule.target_match, RuleTargetMatch::ExactSlot))
                .map(rule_target_slot)
                .collect(),
        };
        let mut rules_by_target = BTreeMap::<CanonicalSlot, Vec<&RuleRecord>>::new();
        for rule in &rules {
            rules_by_target
                .entry(rule_target_slot(rule))
                .or_default()
                .push(rule);
        }
        for (target_slot, target_rules) in rules_by_target {
            if step.path.contains(&target_slot)
                || !propagation.visited.insert(trigger.visit_key(&target_slot))
            {
                continue;
            }
            if self.derive_target(propagation, &trigger, &target_slot, &target_rules)? {
                continue;
            }
            self.mark_stale_targets_unsupported(
                propagation,
                &trigger,
                &target_slot,
                &target_rules,
            )?;
        }
        Ok(())
    }

    /// Applies the target's derivation rules to a trigger that carries a value. Returns whether
    /// any of them derived the target.
    fn derive_target(
        &self,
        propagation: &mut RulePropagation<'_>,
        trigger: &TriggerStep<'_>,
        target_slot: &CanonicalSlot,
        target_rules: &[&RuleRecord],
    ) -> ZResult<bool> {
        let mut derived_target = false;
        for rule in target_rules
            .iter()
            .filter(|rule| matches!(rule.action, RuleAction::DeriveValue))
        {
            let (activated, prior_trigger) =
                self.rule_activation_evidence(rule, &trigger.step.trigger)?;
            if !activated || !trigger.trigger_supports_value {
                continue;
            }
            let Some(mut record) =
                materialize_rule_application(&trigger.step.trigger, rule, false, &BTreeSet::new())?
            else {
                continue;
            };
            derived_target = true;
            merge_prior_trigger_evidence(&mut record, prior_trigger.as_ref());
            propagation.record(
                trigger.step,
                rule,
                target_slot,
                prior_trigger.as_ref(),
                record,
            );
        }
        Ok(derived_target)
    }

    /// Marks unsupported the target slots whose active assertion predates the trigger's change,
    /// unless a subject-wide rule's own target slot is still actively asserted.
    fn mark_stale_targets_unsupported(
        &self,
        propagation: &mut RulePropagation<'_>,
        trigger: &TriggerStep<'_>,
        target_slot: &CanonicalSlot,
        target_rules: &[&RuleRecord],
    ) -> ZResult<()> {
        let target_is_generic = target_rules
            .iter()
            .any(|rule| matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject));
        let target_claims = self.current_claims_for_rule_targets(
            propagation.scope,
            target_rules,
            propagation.generated_claims(),
            propagation.at_ms,
        )?;
        if target_is_generic
            && target_claims.iter().any(|claim| {
                claim_slot(claim).is_some_and(|slot| slot == *target_slot)
                    && claim_actively_affirmed(claim)
            })
        {
            return Ok(());
        }
        let derived_by_target_rules = if trigger.trigger_supports_value {
            BTreeSet::new()
        } else {
            self.claims_derived_by_rules(propagation, target_rules, &target_claims)?
        };
        let mut marking = None;
        for rule in unsupported_mark_rules(target_rules, trigger.trigger_supports_value) {
            let stale_slots = trigger.stale_target_slots(
                target_slot,
                target_is_generic,
                &target_claims,
                &derived_by_target_rules,
                rule.valid_from_ms,
            );
            if stale_slots.is_empty() {
                continue;
            }
            let (activated, prior_trigger) =
                self.rule_activation_evidence(rule, &trigger.step.trigger)?;
            if activated {
                marking = Some((rule, stale_slots, prior_trigger));
                break;
            }
        }
        let Some((rule, stale_slots, prior_trigger)) = marking else {
            return Ok(());
        };
        for stale_slot in stale_slots {
            let concrete_rule = if target_is_generic {
                exact_rule_for_slot(rule, &stale_slot, &target_claims, propagation.registry)
            } else {
                rule.clone()
            };
            let Some(mut record) = materialize_rule_application(
                &trigger.step.trigger,
                &concrete_rule,
                true,
                &propagation.known_ids,
            )?
            else {
                continue;
            };
            merge_prior_trigger_evidence(&mut record, prior_trigger.as_ref());
            propagation.record(
                trigger.step,
                &concrete_rule,
                &stale_slot,
                prior_trigger.as_ref(),
                record,
            );
        }
        Ok(())
    }

    /// Ids of the `claims` that one of `rules` derived, in this propagation or an earlier write.
    fn claims_derived_by_rules(
        &self,
        propagation: &RulePropagation<'_>,
        rules: &[&RuleRecord],
        claims: &[ClaimRecord],
    ) -> ZResult<BTreeSet<MemoryId>> {
        let rule_ids = rules
            .iter()
            .map(|rule| rule.id.as_str())
            .collect::<BTreeSet<_>>();
        // A trace keeps the slot it was written for when its derived claim moves to another one.
        let derived_ids = claims
            .iter()
            .filter(|claim| !crate::is_direct_state_claim(claim))
            .map(|claim| claim.id.clone())
            .collect::<BTreeSet<_>>();
        let stored = self
            .current_dependency_traces(propagation.scope, TraceLink::DerivedClaim, &derived_ids)?
            .into_iter()
            .filter(|trace| rule_ids.contains(trace.rule_id.as_str()))
            .map(|trace| trace.derived_claim_id);
        let generated = propagation
            .applications
            .iter()
            .filter(|application| rule_ids.contains(application.rule_id.as_str()))
            .map(|application| application.claim.id.clone());
        Ok(stored.chain(generated).collect())
    }
}

/// Queue entry of the write-time propagation: a claim to evaluate as a trigger.
struct PropagationStep {
    trigger: ClaimRecord,
    hop: usize,
    /// Target slots already reached along this chain; a chain never revisits one.
    path: Vec<CanonicalSlot>,
    parent_trace_ids: Vec<MemoryId>,
}

/// Working state of the write-time rule propagation from a set of changed claims.
struct RulePropagation<'a> {
    scope: &'a MemoryScope,
    registry: &'a CanonicalRegistry,
    at_ms: Option<i64>,
    known_ids: BTreeSet<MemoryId>,
    queue: VecDeque<PropagationStep>,
    visited: BTreeSet<String>,
    changed_claims: &'a [ClaimRecord],
    applications: Vec<ResolvedRuleApplication>,
}

impl PropagationStep {
    fn initial(claim: &ClaimRecord) -> Option<Self> {
        Some(Self {
            path: vec![claim_slot(claim)?],
            trigger: claim.clone(),
            hop: 0,
            parent_trace_ids: Vec::new(),
        })
    }
}

impl RulePropagation<'_> {
    /// The changed claims and every claim derived from them so far.
    fn generated_claims(&self) -> impl Iterator<Item = &ClaimRecord> {
        self.changed_claims.iter().chain(
            self.applications
                .iter()
                .map(|application| &application.claim),
        )
    }

    /// Records a newly derived claim: queues it as the next trigger and emits its application.
    fn record(
        &mut self,
        step: &PropagationStep,
        rule: &RuleRecord,
        target_slot: &CanonicalSlot,
        prior_trigger: Option<&ClaimRecord>,
        claim: ClaimRecord,
    ) {
        if !self.known_ids.insert(claim.id.clone()) {
            return;
        }
        let trace_id = dependency_trace_id(&rule.id, &step.trigger.id, &claim.id);
        let mut path = step.path.clone();
        path.push(target_slot.clone());
        let mut parent_trace_ids = step.parent_trace_ids.clone();
        parent_trace_ids.push(trace_id.clone());
        self.queue.push_back(PropagationStep {
            trigger: claim.clone(),
            hop: step.hop + 1,
            path,
            parent_trace_ids,
        });
        self.applications.push(ResolvedRuleApplication {
            rule_id: rule.id.clone(),
            trace_id,
            trigger_claim_id: step.trigger.id.clone(),
            prior_trigger_claim_id: prior_trigger.map(|claim| claim.id.clone()),
            claim,
            target_subject_key: rule.target_subject_key.clone(),
            target_predicate_key: target_slot.predicate_key.clone(),
            hop: step.hop + 1,
            parent_trace_ids: step.parent_trace_ids.clone(),
        });
    }
}

/// One dequeued trigger claim with the facts every target of its rules is resolved against.
struct TriggerStep<'a> {
    step: &'a PropagationStep,
    trigger_slot: CanonicalSlot,
    trigger_supports_value: bool,
    /// Target slots some exact-slot rule of the trigger names.
    specific_target_slots: BTreeSet<CanonicalSlot>,
}

impl TriggerStep<'_> {
    fn visit_key(&self, target_slot: &CanonicalSlot) -> String {
        format!(
            "{}\u{0}{}\u{0}{}\u{0}{}\u{0}{}\u{0}{}",
            self.step.trigger.id,
            self.trigger_slot.subject_key,
            self.trigger_slot.predicate_key,
            target_slot.subject_key,
            target_slot.predicate_key,
            self.step.hop
        )
    }

    /// Slots of the target's subject whose active assertion predates the trigger's change: the
    /// rules' own target slot, or for a subject-wide rule every slot no exact rule names.
    fn stale_target_slots(
        &self,
        target_slot: &CanonicalSlot,
        target_is_generic: bool,
        target_claims: &[ClaimRecord],
        derived_by_target_rules: &BTreeSet<MemoryId>,
        rule_from_ms: Option<i64>,
    ) -> BTreeSet<CanonicalSlot> {
        let trigger = &self.step.trigger;
        // A rule acts no earlier than its start, where it also put what it derived before.
        let trigger_change_at =
            claim_effective_from_ms(trigger).max(rule_from_ms.unwrap_or(i64::MIN));
        target_claims
            .iter()
            .filter_map(|claim| {
                let slot = claim_slot(claim)?;
                let in_rule_scope = if target_is_generic {
                    !self.specific_target_slots.contains(&slot)
                } else {
                    slot == *target_slot
                };
                let claim_at = (claim_effective_from_ms(claim), claim.source_sequence_no);
                // A trigger that no longer holds a value also ends a value its rules derived at
                // its position.
                let derived_at_trigger = !self.trigger_supports_value
                    && derived_by_target_rules.contains(&claim.id)
                    && claim_at == (trigger_change_at, trigger.source_sequence_no);
                let predates_trigger = derived_at_trigger
                    || temporal_position_is_after(
                        trigger_change_at,
                        trigger.source_sequence_no,
                        claim_at.0,
                        claim_at.1,
                    );
                (slot != self.trigger_slot
                    && slot.subject_key == target_slot.subject_key
                    && claim_actively_affirmed(claim)
                    && predates_trigger
                    && in_rule_scope)
                    .then_some(slot)
            })
            .collect()
    }
}

pub(super) fn claim_actively_affirmed(claim: &ClaimRecord) -> bool {
    matches!(claim.status, MemoryStatus::Active)
        && matches!(claim.polarity, ClaimPolarity::Affirmative)
}

pub(super) fn rule_target_slot(rule: &RuleRecord) -> CanonicalSlot {
    CanonicalSlot {
        subject_key: rule
            .target_subject_entity_id
            .clone()
            .unwrap_or_else(|| rule.target_subject_key.clone()),
        predicate_key: rule.target_predicate_key.clone(),
    }
}

/// The rules that can mark a stale target unsupported, in the order they are tried: the
/// explicit marks, then the derivations when the trigger no longer carries a value. A
/// derivation ends what it derived where no mark acts, as at another start or without a prior.
fn unsupported_mark_rules<'a, 'r>(
    target_rules: &'r [&'a RuleRecord],
    trigger_supports_value: bool,
) -> impl Iterator<Item = &'a RuleRecord> + 'r {
    let with_action = move |action: RuleAction| {
        target_rules
            .iter()
            .copied()
            .filter(move |rule| rule.action == action)
    };
    with_action(RuleAction::MarkUnsupported)
        .chain(with_action(RuleAction::DeriveValue).filter(move |_| !trigger_supports_value))
}

/// A subject-wide rule narrowed to one target slot, labelled with the surface that slot's
/// claim uses.
fn exact_rule_for_slot(
    rule: &RuleRecord,
    target_slot: &CanonicalSlot,
    target_claims: &[ClaimRecord],
    registry: &CanonicalRegistry,
) -> RuleRecord {
    let (subject, predicate) = target_claims
        .iter()
        .find(|claim| claim_slot(claim).is_some_and(|slot| slot == *target_slot))
        .map(|claim| {
            (
                claim.subject.as_deref().unwrap_or_default().to_string(),
                claim.predicate.as_deref().unwrap_or_default().to_string(),
            )
        })
        .unwrap_or_else(|| {
            (
                target_slot.subject_key.clone(),
                target_slot.predicate_key.clone(),
            )
        });
    let mut concrete_rule = rule.clone();
    concrete_rule.target_subject = Some(subject);
    concrete_rule.target_predicate = Some(predicate);
    concrete_rule.target_subject_key = target_slot.subject_key.clone();
    concrete_rule.target_predicate_key = target_slot.predicate_key.clone();
    concrete_rule.target_match = RuleTargetMatch::ExactSlot;
    concrete_rule.target_slot_id = Some(canonical_slot_id(
        concrete_rule.target_subject_entity_id.as_deref(),
        &target_slot.subject_key,
        &target_slot.predicate_key,
    ));
    concrete_rule.target_binding_status = RuleBindingStatus::Bound;
    canonicalize_rule(concrete_rule, registry)
}

fn application_replaces_derived_trace(
    scope: &MemoryScope,
    claims: &BTreeMap<MemoryId, ClaimRecord>,
    application: &ResolvedRuleApplication,
    trace: &DependencyTraceRecord,
) -> bool {
    let (Some(derived), Some(old_trigger), Some(new_trigger)) = (
        claims.get(&trace.derived_claim_id),
        claims.get(&trace.trigger_claim_id),
        claims.get(&application.trigger_claim_id),
    ) else {
        return false;
    };
    let one_value_of_one_slot = |claim: &ClaimRecord| {
        claim.slot_id == new_trigger.slot_id
            && claim.slot_facet == new_trigger.slot_facet
            && !claim.claim_kind.is_set_valued()
    };
    trace.rule_id == application.rule_id
        && derived.scope == *scope
        && matches!(derived.status, MemoryStatus::Active)
        && !crate::is_direct_state_claim(derived)
        && derived.slot_id == application.claim.slot_id
        && derived.valid_from_ms == application.claim.valid_from_ms
        && one_value_of_one_slot(old_trigger)
        && one_value_of_one_slot(new_trigger)
        && claim_is_newer(new_trigger, old_trigger)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_rule(id: &str, action: RuleAction, from_ms: i64) -> RuleRecord {
        rule_record_from_input(RuleInput {
            id: Some(id.to_string()),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            trigger_subject_key: "project".to_string(),
            trigger_predicate_key: "budget".to_string(),
            target_subject_key: "team".to_string(),
            target_predicate_key: "plan".to_string(),
            trigger_slot_id: None,
            target_slot_id: None,
            trigger_subject: None,
            trigger_predicate: None,
            target_subject: None,
            target_predicate: None,
            target_match: RuleTargetMatch::ExactSlot,
            activation: RuleActivation::OnChange,
            action,
            value_template: Some("{value}".to_string()),
            value: None,
            source_span_ids: vec!["span_rule".to_string()],
            source_episode_ids: vec!["ep_rule".to_string()],
            valid_from_ms: Some(from_ms),
            valid_to_ms: None,
            confidence: Some(1.0),
        })
        .unwrap()
    }

    #[test]
    fn every_mark_and_then_every_derivation_can_mark_a_stale_target() {
        // The first mark starts after a change that the second mark reaches.
        let rules = [
            plan_rule("rule_a_mark", RuleAction::MarkUnsupported, 25),
            plan_rule("rule_b_derive", RuleAction::DeriveValue, 0),
            plan_rule("rule_c_mark", RuleAction::MarkUnsupported, 0),
            plan_rule("rule_d_derive", RuleAction::DeriveValue, 0),
        ];
        let target_rules = rules.iter().collect::<Vec<_>>();
        let tried = |trigger_supports_value: bool| {
            unsupported_mark_rules(&target_rules, trigger_supports_value)
                .map(|rule| rule.id.as_str())
                .collect::<Vec<_>>()
        };
        assert_eq!(tried(true), ["rule_a_mark", "rule_c_mark"]);
        assert_eq!(
            tried(false),
            [
                "rule_a_mark",
                "rule_c_mark",
                "rule_b_derive",
                "rule_d_derive"
            ]
        );
    }
}
