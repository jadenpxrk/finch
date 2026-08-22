use super::*;

pub(super) struct DependencyChainResolution {
    pub applications: Vec<ResolvedRuleApplication>,
    pub projected_claims: Vec<ClaimRecord>,
    pub suppressed_claim_ids: HashSet<MemoryId>,
    pub outcomes: Vec<RuleResolutionOutcome>,
}

impl MemoryStore {
    pub fn append_rule(&self, record: &RuleRecord) -> ZResult<()> {
        let _mutation_guard = self.lock_state_mutation()?;
        #[cfg(not(test))]
        self.validate_evidence_references(
            &record.scope,
            &record.source_span_ids,
            &record.source_episode_ids,
        )?;
        let mut record = record.clone();
        record.source_sequence_no =
            self.source_sequence_no_for_episode_ids(&record.scope, &record.source_episode_ids)?;
        let registry = self.canonical_registry_for_names_at(
            &record.scope,
            [
                record.trigger_subject.as_deref(),
                record.target_subject.as_deref(),
            ]
            .into_iter()
            .flatten(),
            record.valid_from_ms,
        )?;
        let record = canonicalize_rule(&record, &registry);
        let at_ms = record.valid_from_ms;
        let record = self.bind_rule_endpoints(record, at_ms)?;
        insert_one(&self.rules, rule_doc(&record).map_err(json_error)?)?;
        let trigger_slot_ids = record
            .trigger_slot_id
            .iter()
            .cloned()
            .collect::<HashSet<_>>();
        if trigger_slot_ids.is_empty() {
            return Ok(());
        }
        let valid_at_ms = record.valid_from_ms;
        let changed_claims = self.scan_current_claims_for_slot_ids(
            &record.scope,
            &trigger_slot_ids,
            usize::MAX,
            valid_at_ms,
        )?;
        if changed_claims.is_empty() {
            let endpoint_slot_ids = record
                .trigger_slot_id
                .iter()
                .chain(record.target_slot_id.iter())
                .cloned()
                .collect::<HashSet<_>>();
            let existing_slot_ids = self
                .current_slots_for_slot_keys(&record.scope, &endpoint_slot_ids)?
                .into_iter()
                .map(|slot| slot.slot_key)
                .collect::<HashSet<_>>();
            if endpoint_slot_ids.is_subset(&existing_slot_ids) {
                return Ok(());
            }
        }
        let known_ids = changed_claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        let applications = self.resolve_rules_for_changed_claims_at(
            &record.id,
            &changed_claims,
            &known_ids,
            8,
            valid_at_ms,
        )?;
        let derived = applications
            .iter()
            .map(|application| application.claim.clone())
            .collect::<Vec<_>>();
        insert_many(
            &self.claims,
            derived
                .iter()
                .map(|claim| claim_doc(claim, None).map_err(json_error))
                .collect::<ZResult<Vec<_>>>()?,
        )?;
        let affected_slot_ids = record
            .target_slot_id
            .iter()
            .cloned()
            .chain(derived.iter().filter_map(|claim| claim.slot_id.clone()))
            .collect::<HashSet<_>>();
        self.refresh_affected_state_projection_at(
            &record.scope,
            &affected_slot_ids,
            valid_at_ms,
            system_time_ms(),
            &applications,
        )?;
        Ok(())
    }

    pub fn add_rule(&self, input: RuleInput) -> ZResult<RuleRecord> {
        let record = self.build_rule_record(input)?;
        self.append_rule(&record)?;
        Ok(record)
    }

    pub(crate) fn build_rule_record(&self, input: RuleInput) -> ZResult<RuleRecord> {
        if input.source_span_ids.is_empty() || input.source_episode_ids.is_empty() {
            return Err(Status::invalid_argument(
                "explicit rule record requires source evidence ids",
            ));
        }
        if matches!(input.activation, RuleActivation::ContinuousProjection)
            && matches!(input.action, RuleAction::MarkUnsupported)
        {
            return Err(Status::invalid_argument(
                "continuous rules must derive a supported value",
            ));
        }
        let trigger_subject_key = canonical_slot_part(&input.trigger_subject_key);
        let trigger_predicate_key = canonical_slot_part(&input.trigger_predicate_key);
        let target_subject_key = canonical_slot_part(&input.target_subject_key);
        let target_predicate_key = canonical_slot_part(&input.target_predicate_key);
        let mut provenance_keys = input.source_span_ids.clone();
        provenance_keys.extend_from_slice(&input.source_episode_ids);
        provenance_keys.sort_unstable();
        provenance_keys.dedup();
        let id = input.id.unwrap_or_else(|| {
            let rule_hash = stable_hash_hex(&[
                &input.scope.space_id,
                &trigger_subject_key,
                &trigger_predicate_key,
                &target_subject_key,
                &target_predicate_key,
                input.target_match.as_str(),
                input.activation.as_str(),
                &input.action.as_str(),
                &provenance_keys.join(","),
            ]);
            format!("rule_{rule_hash}")
        });
        let target_slot_id = matches!(input.target_match, RuleTargetMatch::ExactSlot)
            .then(|| input.target_slot_id.clone())
            .flatten();
        let mut record = RuleRecord {
            id,
            scope: input.scope,
            status: input.status,
            visibility: input.visibility,
            policy_tags: input.policy_tags,
            trigger_subject_key,
            trigger_predicate_key,
            target_subject_key,
            target_predicate_key,
            trigger_subject_entity_id: None,
            target_subject_entity_id: None,
            trigger_slot_id: input.trigger_slot_id,
            target_slot_id,
            trigger_binding_status: RuleBindingStatus::Pending,
            target_binding_status: RuleBindingStatus::Pending,
            trigger_subject: input.trigger_subject,
            trigger_predicate: input.trigger_predicate,
            target_subject: input.target_subject,
            target_predicate: input.target_predicate,
            target_match: input.target_match,
            activation: input.activation,
            action: input.action,
            value_template: input.value_template,
            value: input.value,
            source_span_ids: input.source_span_ids,
            source_episode_ids: input.source_episode_ids,
            source_sequence_no: None,
            valid_from_ms: input.valid_from_ms,
            valid_to_ms: input.valid_to_ms,
            confidence: input.confidence,
        };
        record.source_sequence_no =
            self.source_sequence_no_for_episode_ids(&record.scope, &record.source_episode_ids)?;
        let registry = self.canonical_registry_for_names_at(
            &record.scope,
            [
                record.trigger_subject.as_deref(),
                record.target_subject.as_deref(),
            ]
            .into_iter()
            .flatten(),
            record.valid_from_ms,
        )?;
        let record = canonicalize_rule(&record, &registry);
        let at_ms = record.valid_from_ms;
        self.bind_rule_endpoints(record, at_ms)
    }

    fn bind_rule_endpoints(&self, rule: RuleRecord, at_ms: Option<i64>) -> ZResult<RuleRecord> {
        let registry = self.canonical_registry_for_names_at(
            &rule.scope,
            [
                rule.trigger_subject.as_deref(),
                rule.target_subject.as_deref(),
            ]
            .into_iter()
            .flatten(),
            at_ms,
        )?;
        let mut rule = canonicalize_rule(&rule, &registry);
        let claims = self
            .scan_claims(&rule.scope, usize::MAX, at_ms)?
            .into_iter()
            .map(|claim| canonicalize_claim(&claim, &registry))
            .collect::<Vec<_>>();

        if !matches!(rule.trigger_binding_status, RuleBindingStatus::Ambiguous) {
            let trigger = bind_exact_rule_endpoint(
                &claims,
                rule.trigger_subject_entity_id.as_deref(),
                &rule.trigger_subject_key,
                &rule.trigger_predicate_key,
                rule.trigger_slot_id.as_deref(),
            );
            rule.trigger_binding_status = trigger.0;
            rule.trigger_slot_id = trigger.1;
        }

        // A subject-wide target is a proposal about scope. When the rule's own target surface is
        // already a concrete slot with claim evidence, that evidence fixes the scope: the rule is
        // about that slot, not about every slot of the subject.
        if matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject)
            && endpoint_surface_has_evidence(
                &claims,
                rule.target_subject_entity_id.as_deref(),
                &rule.target_subject_key,
                &rule.target_predicate_key,
            )
        {
            rule.target_match = RuleTargetMatch::ExactSlot;
        }
        let target = if matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject) {
            bind_rule_subject(
                &claims,
                rule.target_subject_entity_id.as_deref(),
                &rule.target_subject_key,
            )
        } else {
            bind_exact_rule_endpoint(
                &claims,
                rule.target_subject_entity_id.as_deref(),
                &rule.target_subject_key,
                &rule.target_predicate_key,
                rule.target_slot_id.as_deref(),
            )
        };
        if !matches!(rule.target_binding_status, RuleBindingStatus::Ambiguous) {
            rule.target_binding_status = target.0;
            if !matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject) {
                rule.target_slot_id = target.1;
            }
        }
        let trigger_identity_lookup = rule.trigger_slot_id.as_ref().filter(|slot_id| {
            **slot_id
                != canonical_slot_id(
                    rule.trigger_subject_entity_id.as_deref(),
                    &rule.trigger_subject_key,
                    &rule.trigger_predicate_key,
                )
        });
        let target_identity_lookup = rule.target_slot_id.as_ref().filter(|slot_id| {
            **slot_id
                != canonical_slot_id(
                    rule.target_subject_entity_id.as_deref(),
                    &rule.target_subject_key,
                    &rule.target_predicate_key,
                )
        });
        let bound_slot_ids = trigger_identity_lookup
            .into_iter()
            .chain(target_identity_lookup)
            .cloned()
            .collect::<HashSet<_>>();
        let slots = self.current_slots_for_slot_keys(&rule.scope, &bound_slot_ids)?;
        // A proposed endpoint binding without identity evidence (an evidence-backed alias, the
        // same surface on that slot, or claims of this surface already living in that slot) does
        // not move the rule onto another slot when the endpoint surface has evidence of its own:
        // evidence beats a proposal, and the endpoint binds to its own canonical surface. A
        // proposal still fills the void for a surface no claim has ever used.
        if !matches!(rule.trigger_binding_status, RuleBindingStatus::Ambiguous) {
            if let Some(bound) = rule.trigger_slot_id.clone() {
                let own = canonical_slot_id(
                    rule.trigger_subject_entity_id.as_deref(),
                    &rule.trigger_subject_key,
                    &rule.trigger_predicate_key,
                );
                if bound != own
                    && endpoint_surface_has_evidence(
                        &claims,
                        rule.trigger_subject_entity_id.as_deref(),
                        &rule.trigger_subject_key,
                        &rule.trigger_predicate_key,
                    )
                    && !endpoint_binding_is_proven(
                        &registry,
                        &claims,
                        &slots,
                        rule.trigger_subject_entity_id.as_deref(),
                        &rule.trigger_subject_key,
                        &rule.trigger_predicate_key,
                        &bound,
                    )
                {
                    rule.trigger_slot_id = Some(own);
                }
            }
        }
        if !matches!(rule.target_binding_status, RuleBindingStatus::Ambiguous)
            && !matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject)
        {
            if let Some(bound) = rule.target_slot_id.clone() {
                let own = canonical_slot_id(
                    rule.target_subject_entity_id.as_deref(),
                    &rule.target_subject_key,
                    &rule.target_predicate_key,
                );
                if bound != own
                    && endpoint_surface_has_evidence(
                        &claims,
                        rule.target_subject_entity_id.as_deref(),
                        &rule.target_subject_key,
                        &rule.target_predicate_key,
                    )
                    && !endpoint_binding_is_proven(
                        &registry,
                        &claims,
                        &slots,
                        rule.target_subject_entity_id.as_deref(),
                        &rule.target_subject_key,
                        &rule.target_predicate_key,
                        &bound,
                    )
                {
                    rule.target_slot_id = Some(own);
                }
            }
        }
        // Only an identity-proven binding (evidence-backed alias, or the same surface rebound to
        // an entity-keyed slot) may adopt the slot's canonical surface. A proposed binding under
        // another surface keeps its own surface so its derivations project as co-current facets.
        if let Some(slot) = rule
            .trigger_slot_id
            .as_ref()
            .and_then(|slot_id| slots.iter().find(|slot| slot.slot_key == *slot_id))
            .filter(|slot| {
                endpoint_identity_matches_slot(
                    &registry,
                    rule.trigger_subject_entity_id.as_deref(),
                    &rule.trigger_subject_key,
                    &rule.trigger_predicate_key,
                    slot,
                )
            })
        {
            rule.trigger_subject_entity_id = slot.subject_entity_id.clone();
            rule.trigger_subject_key = slot.subject_key.clone();
            rule.trigger_predicate_key = slot.predicate_key.clone();
            rule.trigger_subject = slot.subject.clone().or(rule.trigger_subject);
            rule.trigger_predicate = slot.predicate.clone().or(rule.trigger_predicate);
        }
        if let Some(slot) = rule
            .target_slot_id
            .as_ref()
            .and_then(|slot_id| slots.iter().find(|slot| slot.slot_key == *slot_id))
            .filter(|slot| {
                endpoint_identity_matches_slot(
                    &registry,
                    rule.target_subject_entity_id.as_deref(),
                    &rule.target_subject_key,
                    &rule.target_predicate_key,
                    slot,
                )
            })
        {
            rule.target_subject_entity_id = slot.subject_entity_id.clone();
            rule.target_subject_key = slot.subject_key.clone();
            rule.target_predicate_key = slot.predicate_key.clone();
            rule.target_subject = slot.subject.clone().or(rule.target_subject);
            rule.target_predicate = slot.predicate.clone().or(rule.target_predicate);
        }
        Ok(rule)
    }

    /// Retracts incoming `DeriveValue` rules whose projection, evaluated on the state present at
    /// the rule's own start, contradicts a direct assertion of the target slot. Returns the ids
    /// of the retracted rules; their records are updated in place and persisted.
    pub(crate) fn retract_birth_inconsistent_derive_rules(
        &self,
        scope: &MemoryScope,
        incoming_rule_ids: &HashSet<MemoryId>,
        rules: &mut [RuleRecord],
    ) -> ZResult<HashSet<MemoryId>> {
        let mut retracted = HashSet::new();
        for rule in rules.iter_mut() {
            if !incoming_rule_ids.contains(&rule.id) || !matches!(rule.status, MemoryStatus::Active)
            {
                continue;
            }
            if !matches!(rule.action, RuleAction::DeriveValue)
                || !matches!(rule.target_match, RuleTargetMatch::ExactSlot)
            {
                continue;
            }
            let (Some(trigger_slot_id), Some(target_slot_id)) =
                (rule.trigger_slot_id.clone(), rule.target_slot_id.clone())
            else {
                continue;
            };
            if trigger_slot_id == target_slot_id {
                continue;
            }
            let at_ms = rule.valid_from_ms;
            let trigger = self
                .scan_current_claims_for_slot_ids(
                    scope,
                    &HashSet::from([trigger_slot_id]),
                    usize::MAX,
                    at_ms,
                )?
                .into_iter()
                .filter(|claim| {
                    claim.slot_facet.is_none()
                        && matches!(claim.status, MemoryStatus::Active)
                        && matches!(claim.polarity, ClaimPolarity::Affirmative)
                        && claim.object_value.is_some()
                })
                .reduce(|current, candidate| {
                    if claim_is_newer(&candidate, &current) {
                        candidate
                    } else {
                        current
                    }
                });
            let Some(trigger) = trigger else {
                continue;
            };
            let target_direct = self
                .scan_current_claims_for_slot_ids(
                    scope,
                    &HashSet::from([target_slot_id]),
                    usize::MAX,
                    at_ms,
                )?
                .into_iter()
                .filter(|claim| {
                    claim.slot_facet.is_none()
                        && crate::is_direct_state_claim(claim)
                        && claim.asserted_by != "dependency_resolution"
                        && matches!(claim.status, MemoryStatus::Active)
                        && matches!(claim.polarity, ClaimPolarity::Affirmative)
                        && claim.object_value.is_some()
                })
                .reduce(|current, candidate| {
                    if claim_is_newer(&candidate, &current) {
                        candidate
                    } else {
                        current
                    }
                });
            let Some(target_direct) = target_direct else {
                continue;
            };
            let Some((Some(projected), ClaimPolarity::Affirmative, _)) =
                materialized_rule_value(rule, &trigger, false)?
            else {
                continue;
            };
            let asserted = target_direct.object_value.as_deref().unwrap_or_default();
            if !rule_values_agree(&projected, asserted) {
                rule.status = MemoryStatus::Retracted;
                retracted.insert(rule.id.clone());
            }
        }
        if !retracted.is_empty() {
            upsert_many(
                &self.rules,
                rules
                    .iter()
                    .filter(|rule| retracted.contains(&rule.id))
                    .map(|rule| rule_doc(rule).map_err(json_error))
                    .collect::<ZResult<Vec<_>>>()?,
            )?;
        }
        Ok(retracted)
    }

    pub(crate) fn rebind_rules_for_scope(
        &self,
        scope: &MemoryScope,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<RuleRecord>> {
        let rules = self.scan_rules(scope, usize::MAX, at_ms)?;
        let mut rebound = Vec::with_capacity(rules.len());
        for rule in rules {
            rebound.push(self.bind_rule_endpoints(rule, at_ms)?);
        }
        upsert_many(
            &self.rules,
            rebound
                .iter()
                .map(|rule| rule_doc(rule).map_err(json_error))
                .collect::<ZResult<Vec<_>>>()?,
        )?;
        Ok(rebound)
    }

    pub fn scan_rules(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<RuleRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                RULE_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut rules = self
            .rules
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| rule_from_doc(&doc))
            .filter_map(|rule| match rule {
                Ok(rule) => Some(rule),
                Err(_) => None,
            })
            .filter(|rule| rule.scope.matches_filter(scope))
            .filter(|rule| matches!(rule.status, MemoryStatus::Active))
            .filter(|rule| {
                at_ms.map_or(true, |at| {
                    rule.valid_from_ms.unwrap_or(i64::MIN) <= at
                        && rule.valid_to_ms.map_or(true, |to| at < to)
                })
            })
            .collect::<Vec<_>>();
        rules.sort_by(|a, b| {
            a.id.cmp(&b.id)
                .then_with(|| a.trigger_subject_key.cmp(&b.trigger_subject_key))
        });
        rules.truncate(limit);
        Ok(rules)
    }

    /// Canonical trigger slots whose transitions an active `on_change` rule still propagates.
    ///
    /// `on_change` rules apply to every proven transition, so a slot stays listed after it has
    /// already changed: only the comparison baseline moves. A slot is listed when its rule is
    /// active at `at_ms`, the rule names a canonical trigger slot, that slot exists, and the slot
    /// carries directly asserted current state that supplies a value or state text to compare a
    /// later transition against. Results are deduplicated and ordered by slot ID.
    pub fn repairable_trigger_slots(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<RepairableTriggerSlot>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let trigger_slot_ids = self
            .scan_rules(scope, usize::MAX, at_ms)?
            .into_iter()
            .filter(|rule| matches!(rule.activation, RuleActivation::OnChange))
            .filter_map(|rule| rule.trigger_slot_id)
            .collect::<HashSet<_>>();
        if trigger_slot_ids.is_empty() {
            return Ok(Vec::new());
        }
        let slots = self
            .scan_slots(scope, usize::MAX, at_ms)?
            .into_iter()
            .filter(|slot| trigger_slot_ids.contains(&slot.slot_key))
            .map(|slot| (slot.slot_key.clone(), slot))
            .collect::<HashMap<_, _>>();
        let mut current = HashMap::<MemoryId, ClaimRecord>::new();
        for claim in
            self.scan_current_claims_for_slot_ids(scope, &trigger_slot_ids, usize::MAX, at_ms)?
        {
            let Some(slot_id) = claim.slot_id.clone() else {
                continue;
            };
            if !matches!(claim.status, MemoryStatus::Active)
                || !matches!(claim.polarity, ClaimPolarity::Affirmative)
                || !crate::is_direct_state_claim(&claim)
                || (claim.object_value.is_none() && claim.claim_text.trim().is_empty())
            {
                continue;
            }
            current
                .entry(slot_id)
                .and_modify(|held| {
                    if (claim_effective_from_ms(&claim), &claim.id)
                        > (claim_effective_from_ms(held), &held.id)
                    {
                        *held = claim.clone();
                    }
                })
                .or_insert(claim);
        }

        let mut repairable = current
            .into_iter()
            .filter_map(|(slot_id, claim)| {
                let slot = slots.get(&slot_id)?;
                Some(RepairableTriggerSlot {
                    slot_id,
                    subject_key: slot.subject_key.clone(),
                    predicate_key: slot.predicate_key.clone(),
                    subject_entity_id: slot.subject_entity_id.clone(),
                    subject: slot.subject.clone(),
                    predicate: slot.predicate.clone(),
                    current_value: claim.object_value,
                    current_state_text: claim.claim_text,
                    current_valid_from_ms: claim.valid_from_ms,
                    current_observed_at_ms: claim.observed_at_ms,
                })
            })
            .collect::<Vec<_>>();
        repairable.sort_by(|a, b| a.slot_id.cmp(&b.slot_id));
        repairable.truncate(limit);
        Ok(repairable)
    }

    pub fn rules_for_trigger_slot(
        &self,
        scope: &MemoryScope,
        trigger_subject: &str,
        trigger_predicate: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<RuleRecord>> {
        let trigger_subject_key = canonical_slot_part(trigger_subject);
        let trigger_predicate_key = canonical_slot_part(trigger_predicate);
        if limit == 0 {
            return Ok(Vec::new());
        }
        let filter = format!(
            "{} AND status = 'active' AND trigger_subject_key = '{}' AND trigger_predicate_key = '{}'",
            scope_filter(scope),
            sql_escape(&trigger_subject_key),
            sql_escape(&trigger_predicate_key),
        );
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(filter)
            .with_output_fields(
                RULE_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut rules = self
            .rules
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| rule_from_doc(&doc))
            .filter_map(Result::ok)
            .filter(|rule| {
                rule.trigger_subject_key == trigger_subject_key
                    && rule.trigger_predicate_key == trigger_predicate_key
            })
            .filter(|rule| {
                matches!(rule.trigger_binding_status, RuleBindingStatus::Bound)
                    && matches!(rule.target_binding_status, RuleBindingStatus::Bound)
            })
            .filter(|rule| {
                at_ms.map_or(true, |at| {
                    rule.valid_from_ms.unwrap_or(i64::MIN) <= at
                        && rule.valid_to_ms.map_or(true, |to| at < to)
                })
            })
            .collect::<Vec<_>>();
        rules.sort_by(|a, b| a.id.cmp(&b.id));
        rules.truncate(limit);
        Ok(rules)
    }

    pub fn rules_for_target_slot(
        &self,
        scope: &MemoryScope,
        slot: &CanonicalSlot,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<RuleRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let target_subject_key = canonical_slot_part(&slot.subject_key);
        let target_predicate_key = canonical_slot_part(&slot.predicate_key);
        let target_slot_id = canonical_slot_id(None, &target_subject_key, &target_predicate_key);
        let target_entity = self
            .entities_by_ids(scope, std::slice::from_ref(&slot.subject_key))?
            .into_iter()
            .next();
        let mut subject_keys = target_entity
            .iter()
            .flat_map(|entity| {
                std::iter::once(entity.canonical_name.as_str())
                    .chain(entity.aliases.iter().map(String::as_str))
            })
            .map(canonical_slot_part)
            .chain(std::iter::once(target_subject_key.clone()))
            .filter(|key| !key.is_empty())
            .collect::<Vec<_>>();
        subject_keys.sort();
        subject_keys.dedup();
        let filter = format!(
            "{} AND status = 'active' AND (target_slot_id = '{}' OR (({}) AND (target_predicate_key = '{}' OR target_match = 'any_active_slot_for_subject')))",
            scope_filter(scope),
            sql_escape(&target_slot_id),
            sql_or_eq_list("target_subject_key", subject_keys.iter().map(String::as_str)),
            sql_escape(&target_predicate_key),
        );
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(filter)
            .with_output_fields(
                RULE_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let rules = self
            .rules
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| rule_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        let endpoint_names = rules
            .iter()
            .flat_map(|rule| {
                [
                    rule.trigger_subject.as_deref(),
                    rule.target_subject.as_deref(),
                ]
                .into_iter()
                .flatten()
            })
            .collect::<Vec<_>>();
        let registry = self.canonical_registry_for_names_at(scope, endpoint_names, at_ms)?;
        let mut rules = rules
            .into_iter()
            .map(|rule| canonicalize_rule(&rule, &registry))
            .filter(|rule| {
                rule.scope.matches_filter(scope)
                    && matches!(rule.status, MemoryStatus::Active)
                    && matches!(rule.trigger_binding_status, RuleBindingStatus::Bound)
                    && matches!(rule.target_binding_status, RuleBindingStatus::Bound)
                    && at_ms.map_or(true, |at| {
                        rule.valid_from_ms.unwrap_or(i64::MIN) <= at
                            && rule.valid_to_ms.map_or(true, |to| at < to)
                    })
                    && (CanonicalSlot {
                        subject_key: rule
                            .target_subject_entity_id
                            .clone()
                            .unwrap_or_else(|| rule.target_subject_key.clone()),
                        predicate_key: rule.target_predicate_key.clone(),
                    } == *slot
                        || (matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject)
                            && rule
                                .target_subject_entity_id
                                .as_deref()
                                .unwrap_or(&rule.target_subject_key)
                                == slot.subject_key))
            })
            .collect::<Vec<_>>();
        rules.sort_by(|a, b| a.id.cmp(&b.id));
        rules.truncate(limit);
        Ok(rules)
    }

    pub(super) fn rules_for_trigger_claim(
        &self,
        scope: &MemoryScope,
        trigger: &ClaimRecord,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<RuleRecord>> {
        let trigger_registry = self.canonical_registry_for_names_at(
            scope,
            trigger.subject.as_deref().into_iter(),
            at_ms,
        )?;
        let trigger = canonicalize_claim(trigger, &trigger_registry);
        let predicate_key = canonical_slot_part(trigger.predicate.as_deref().unwrap_or_default());
        let mut subject_keys = trigger
            .subject
            .as_deref()
            .map(canonical_slot_part)
            .into_iter()
            .collect::<Vec<_>>();
        if let Some(entity_id) = trigger.subject_entity_id.as_ref() {
            for entity in self.entities_by_ids(scope, std::slice::from_ref(entity_id))? {
                subject_keys.extend(
                    std::iter::once(entity.canonical_name.as_str())
                        .chain(entity.aliases.iter().map(String::as_str))
                        .map(canonical_slot_part),
                );
            }
        }
        subject_keys.retain(|key| !key.is_empty());
        subject_keys.sort();
        subject_keys.dedup();
        let mut endpoint_clauses = Vec::new();
        if let Some(slot_id) = trigger.slot_id.as_ref() {
            endpoint_clauses.push(format!("trigger_slot_id = '{}'", sql_escape(slot_id)));
        }
        if !subject_keys.is_empty() {
            endpoint_clauses.push(format!(
                "(({}) AND trigger_predicate_key = '{}')",
                sql_or_eq_list(
                    "trigger_subject_key",
                    subject_keys.iter().map(String::as_str)
                ),
                sql_escape(&predicate_key),
            ));
        }
        if endpoint_clauses.is_empty() {
            return Ok(Vec::new());
        }
        let filter = format!(
            "{} AND status = 'active' AND ({})",
            scope_filter(scope),
            endpoint_clauses.join(" OR "),
        );
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(filter)
            .with_output_fields(
                RULE_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let rules = self
            .rules
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| rule_from_doc(&doc))
            .filter_map(Result::ok)
            .filter(|rule| {
                matches!(rule.trigger_binding_status, RuleBindingStatus::Bound)
                    && matches!(rule.target_binding_status, RuleBindingStatus::Bound)
            })
            .filter(|rule| {
                at_ms.map_or(true, |at| {
                    rule.valid_from_ms.unwrap_or(i64::MIN) <= at
                        && rule.valid_to_ms.map_or(true, |to| at < to)
                })
            })
            .collect::<Vec<_>>();
        let endpoint_names = rules
            .iter()
            .flat_map(|rule| {
                [
                    rule.trigger_subject.as_deref(),
                    rule.target_subject.as_deref(),
                ]
                .into_iter()
                .flatten()
            })
            .chain(trigger.subject.as_deref())
            .collect::<Vec<_>>();
        let registry = self.canonical_registry_for_names_at(scope, endpoint_names, at_ms)?;
        let trigger_slot = claim_slot(&trigger);
        let mut rules = rules
            .into_iter()
            .map(|rule| canonicalize_rule(&rule, &registry))
            .filter(|rule| {
                trigger_slot.as_ref().is_some_and(|trigger_slot| {
                    rule.trigger_slot_id.as_ref() == trigger.slot_id.as_ref()
                        || (rule.trigger_subject_key == trigger_slot.subject_key
                            && rule.trigger_predicate_key == trigger_slot.predicate_key)
                })
            })
            .collect::<Vec<_>>();
        rules.sort_by(|a, b| a.id.cmp(&b.id));
        rules.truncate(limit);
        Ok(rules)
    }

    pub fn resolve_rules_for_changed_claims(
        &self,
        _projection_seed: &str,
        changed_claims: &[ClaimRecord],
        existing_ids: &HashSet<String>,
        max_hops: usize,
    ) -> ZResult<Vec<ResolvedRuleApplication>> {
        let at_ms = changed_claims
            .iter()
            .map(|claim| claim.valid_from_ms.unwrap_or(claim.observed_at_ms))
            .max();
        self.resolve_rules_for_changed_claims_at(
            _projection_seed,
            changed_claims,
            existing_ids,
            max_hops,
            at_ms,
        )
    }

    pub(crate) fn resolve_rules_for_changed_claims_at(
        &self,
        _projection_seed: &str,
        changed_claims: &[ClaimRecord],
        existing_ids: &HashSet<String>,
        max_hops: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ResolvedRuleApplication>> {
        if changed_claims.is_empty() || max_hops == 0 {
            return Ok(Vec::new());
        }

        let mut out = Vec::new();
        let mut known_ids = existing_ids.clone();
        let Some(scope) = changed_claims.first().map(|claim| &claim.scope) else {
            return Ok(Vec::new());
        };
        let registry = self.canonical_registry_for_names_at(
            scope,
            changed_claims
                .iter()
                .filter_map(|claim| claim.subject.as_deref()),
            at_ms,
        )?;
        let mut queue = changed_claims
            .iter()
            .filter_map(|claim| {
                claim_slot(claim)
                    .map(|slot| (claim.clone(), 0usize, vec![slot], Vec::<MemoryId>::new()))
            })
            .collect::<VecDeque<_>>();
        let mut visited = HashSet::new();

        let mut generated_claims = changed_claims.to_vec();
        let materialization_known_ids = HashSet::new();

        while let Some((trigger, hop, path, parent_trace_ids)) = queue.pop_front() {
            if hop >= max_hops {
                continue;
            }
            let trigger_supports_value = matches!(trigger.status, MemoryStatus::Active)
                && matches!(trigger.polarity, crate::types::ClaimPolarity::Affirmative)
                && trigger.object_value.is_some();
            let Some(trigger_slot) = claim_slot(&trigger) else {
                continue;
            };
            let rules = self
                .rules_for_trigger_claim(scope, &trigger, usize::MAX, at_ms)?
                .into_iter()
                .map(|rule| canonicalize_rule(&rule, &registry))
                .collect::<Vec<_>>();
            if rules.is_empty() {
                continue;
            }
            let mut specific_target_slots = HashSet::<CanonicalSlot>::new();
            for rule in &rules {
                if matches!(rule.target_match, RuleTargetMatch::ExactSlot) {
                    specific_target_slots.insert(CanonicalSlot {
                        subject_key: rule
                            .target_subject_entity_id
                            .clone()
                            .unwrap_or_else(|| rule.target_subject_key.clone()),
                        predicate_key: rule.target_predicate_key.clone(),
                    });
                }
            }

            let mut by_target = BTreeMap::<CanonicalSlot, Vec<&RuleRecord>>::new();
            for rule in &rules {
                by_target
                    .entry(CanonicalSlot {
                        subject_key: rule
                            .target_subject_entity_id
                            .clone()
                            .unwrap_or_else(|| rule.target_subject_key.clone()),
                        predicate_key: rule.target_predicate_key.clone(),
                    })
                    .or_default()
                    .push(rule);
            }

            for (target_slot, target_rules) in by_target {
                if path.contains(&target_slot) {
                    continue;
                }
                let visit_key = format!(
                    "{}\u{0}{}\u{0}{}\u{0}{}\u{0}{}\u{0}{}",
                    trigger.id,
                    trigger_slot.subject_key,
                    trigger_slot.predicate_key,
                    target_slot.subject_key,
                    target_slot.predicate_key,
                    hop
                );
                if !visited.insert(visit_key) {
                    continue;
                }

                let mut derived_target = false;
                for rule in target_rules
                    .iter()
                    .filter(|rule| matches!(rule.action, RuleAction::DeriveValue))
                {
                    let (activated, prior_trigger) =
                        self.rule_activation_evidence(rule, &trigger)?;
                    if !activated || !trigger_supports_value {
                        continue;
                    }
                    if let Some(mut record) = materialize_rule_application(
                        &trigger,
                        rule,
                        false,
                        &materialization_known_ids,
                    )? {
                        derived_target = true;
                        merge_prior_trigger_evidence(&mut record, prior_trigger.as_ref());
                        if known_ids.insert(record.id.clone()) {
                            let trace_id = dependency_trace_id(&rule.id, &trigger.id, &record.id);
                            let mut next_path = path.clone();
                            next_path.push(target_slot.clone());
                            let mut next_parent_trace_ids = parent_trace_ids.clone();
                            next_parent_trace_ids.push(trace_id.clone());
                            queue.push_back((
                                record.clone(),
                                hop + 1,
                                next_path,
                                next_parent_trace_ids,
                            ));
                            generated_claims.push(record.clone());
                            out.push(ResolvedRuleApplication {
                                rule_id: rule.id.clone(),
                                trace_id,
                                trigger_claim_id: trigger.id.clone(),
                                prior_trigger_claim_id: prior_trigger
                                    .as_ref()
                                    .map(|claim| claim.id.clone()),
                                claim: record,
                                target_subject_key: rule.target_subject_key.clone(),
                                target_predicate_key: target_slot.predicate_key.clone(),
                                hop: hop + 1,
                                parent_trace_ids: parent_trace_ids.clone(),
                            });
                        }
                    }
                }

                if derived_target {
                    continue;
                }

                let target_is_generic = target_rules.iter().any(|rule| {
                    matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject)
                });
                let target_rule_records = target_rules
                    .iter()
                    .map(|rule| (*rule).clone())
                    .collect::<Vec<_>>();
                let target_claims = self.current_claims_for_rule_targets(
                    scope,
                    &target_rule_records,
                    &generated_claims,
                    at_ms,
                )?;
                if target_is_generic
                    && target_claims.iter().any(|claim| {
                        claim_slot(claim).is_some_and(|slot| slot == target_slot)
                            && matches!(claim.status, MemoryStatus::Active)
                            && matches!(claim.polarity, ClaimPolarity::Affirmative)
                    })
                {
                    continue;
                }

                let mut target_slots_for_unsupported = BTreeSet::new();
                let trigger_change_at = trigger.valid_from_ms.unwrap_or(trigger.observed_at_ms);

                for claim in &target_claims {
                    let slot = match claim_slot(claim) {
                        Some(slot) => slot,
                        None => continue,
                    };
                    if slot == trigger_slot {
                        continue;
                    }
                    if slot.subject_key != target_slot.subject_key {
                        continue;
                    }
                    if !matches!(claim.status, MemoryStatus::Active)
                        || !matches!(claim.polarity, ClaimPolarity::Affirmative)
                    {
                        continue;
                    }
                    let target_supported_at = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
                    if !temporal_position_is_after(
                        trigger_change_at,
                        trigger.source_sequence_no,
                        target_supported_at,
                        claim.source_sequence_no,
                    ) {
                        continue;
                    }
                    if target_is_generic && specific_target_slots.contains(&slot) {
                        continue;
                    }
                    if !target_is_generic && slot != target_slot {
                        continue;
                    }
                    target_slots_for_unsupported.insert(slot);
                }

                if target_slots_for_unsupported.is_empty() {
                    continue;
                }

                if let Some(rule) = target_rules
                    .iter()
                    .find(|rule| matches!(rule.action, RuleAction::MarkUnsupported))
                    .or_else(|| {
                        (!trigger_supports_value)
                            .then(|| {
                                target_rules
                                    .iter()
                                    .find(|rule| matches!(rule.action, RuleAction::DeriveValue))
                            })
                            .flatten()
                    })
                {
                    let (activated, prior_trigger) =
                        self.rule_activation_evidence(rule, &trigger)?;
                    if !activated {
                        continue;
                    }
                    for target_slot in target_slots_for_unsupported {
                        let mut concrete_rule = (*rule).clone();
                        if target_is_generic {
                            let subject = target_claims
                                .iter()
                                .find_map(|claim| {
                                    claim_slot(claim).and_then(|slot| {
                                        (slot == target_slot).then(|| {
                                            (
                                                claim
                                                    .subject
                                                    .as_deref()
                                                    .unwrap_or_default()
                                                    .to_string(),
                                                claim
                                                    .predicate
                                                    .as_deref()
                                                    .unwrap_or_default()
                                                    .to_string(),
                                            )
                                        })
                                    })
                                })
                                .unwrap_or_else(|| {
                                    (
                                        target_slot.subject_key.clone(),
                                        target_slot.predicate_key.clone(),
                                    )
                                });
                            concrete_rule.target_subject = Some(subject.0);
                            concrete_rule.target_predicate = Some(subject.1);
                            concrete_rule.target_subject_key = target_slot.subject_key.clone();
                            concrete_rule.target_predicate_key = target_slot.predicate_key.clone();
                            concrete_rule.target_match = RuleTargetMatch::ExactSlot;
                            concrete_rule.target_slot_id = Some(canonical_slot_id(
                                concrete_rule.target_subject_entity_id.as_deref(),
                                &target_slot.subject_key,
                                &target_slot.predicate_key,
                            ));
                            concrete_rule.target_binding_status = RuleBindingStatus::Bound;
                            concrete_rule = canonicalize_rule(&concrete_rule, &registry);
                        }
                        if let Some(mut record) = materialize_rule_application(
                            &trigger,
                            &concrete_rule,
                            true,
                            &known_ids,
                        )? {
                            merge_prior_trigger_evidence(&mut record, prior_trigger.as_ref());
                            if known_ids.insert(record.id.clone()) {
                                let trace_id =
                                    dependency_trace_id(&concrete_rule.id, &trigger.id, &record.id);
                                let mut next_path = path.clone();
                                next_path.push(target_slot.clone());
                                let mut next_parent_trace_ids = parent_trace_ids.clone();
                                next_parent_trace_ids.push(trace_id.clone());
                                queue.push_back((
                                    record.clone(),
                                    hop + 1,
                                    next_path,
                                    next_parent_trace_ids,
                                ));
                                generated_claims.push(record.clone());
                                out.push(ResolvedRuleApplication {
                                    rule_id: concrete_rule.id.clone(),
                                    trace_id,
                                    trigger_claim_id: trigger.id.clone(),
                                    prior_trigger_claim_id: prior_trigger
                                        .as_ref()
                                        .map(|claim| claim.id.clone()),
                                    claim: record,
                                    target_subject_key: concrete_rule.target_subject_key.clone(),
                                    target_predicate_key: target_slot.predicate_key.clone(),
                                    hop: hop + 1,
                                    parent_trace_ids: parent_trace_ids.clone(),
                                });
                            }
                        }
                    }
                }
            }
        }

        Ok(out)
    }

    fn rule_activation_evidence(
        &self,
        rule: &RuleRecord,
        trigger: &ClaimRecord,
    ) -> ZResult<(bool, Option<ClaimRecord>)> {
        let trigger_time = trigger.valid_from_ms.unwrap_or(trigger.observed_at_ms);
        let rule_time = rule.valid_from_ms.unwrap_or(i64::MIN);
        if matches!(rule.activation, RuleActivation::ContinuousProjection) {
            if trigger_time < rule_time {
                return Ok((rule_trigger_interval(rule, trigger).is_some(), None));
            }
            return Ok((true, None));
        }
        if trigger_time < rule_time {
            return Ok((false, None));
        }
        if !temporal_position_is_after(
            trigger_time,
            trigger.source_sequence_no,
            rule_time,
            rule.source_sequence_no,
        ) {
            return Ok((false, None));
        }
        let sequence_aware_change = trigger.source_sequence_no.is_some();
        let prior_at_ms = Some(if sequence_aware_change {
            trigger_time
        } else {
            trigger_time.saturating_sub(1)
        });
        let slot_ids = [rule.trigger_slot_id.clone(), trigger.slot_id.clone()]
            .into_iter()
            .flatten()
            .collect::<HashSet<_>>();
        let mut prior_candidates = if sequence_aware_change && !slot_ids.is_empty() {
            self.scan_claim_versions_for_slot_ids(
                &trigger.scope,
                &slot_ids,
                usize::MAX,
                prior_at_ms,
            )?
        } else if sequence_aware_change {
            self.scan_claims(&trigger.scope, usize::MAX, prior_at_ms)?
        } else {
            self.scan_current_claims_for_slot_ids(
                &trigger.scope,
                &slot_ids,
                usize::MAX,
                prior_at_ms,
            )?
        };
        if !prior_candidates
            .iter()
            .any(|claim| rule_trigger_matches_claim(rule, claim))
        {
            prior_candidates.extend(self.scan_current_claims(
                &trigger.scope,
                usize::MAX,
                prior_at_ms,
            )?);
        }
        if !prior_candidates
            .iter()
            .any(|claim| rule_trigger_matches_claim(rule, claim))
        {
            let endpoint_names = prior_candidates
                .iter()
                .filter_map(|claim| claim.subject.as_deref())
                .chain(rule.trigger_subject.as_deref())
                .chain(trigger.subject.as_deref())
                .collect::<Vec<_>>();
            let registry = self.canonical_registry_for_names_at(
                &trigger.scope,
                endpoint_names,
                Some(trigger_time),
            )?;
            prior_candidates = resolve_current_claims(
                prior_candidates
                    .into_iter()
                    .map(|claim| canonicalize_claim(&claim, &registry))
                    .collect(),
                usize::MAX,
            );
        }
        let prior = prior_candidates
            .into_iter()
            .filter(|claim| rule_trigger_matches_claim(rule, claim))
            .filter(|claim| claim.slot_facet == trigger.slot_facet)
            .filter(|claim| {
                temporal_position_is_after(
                    trigger_time,
                    trigger.source_sequence_no,
                    claim.valid_from_ms.unwrap_or(claim.observed_at_ms),
                    claim.source_sequence_no,
                )
            })
            .reduce(|current, candidate| {
                if claim_is_newer(&candidate, &current) {
                    candidate
                } else {
                    current
                }
            });
        let Some(prior) = prior else {
            return Ok((false, None));
        };
        // A restatement that only refines the same value (token subset/superset) is not a value
        // transition; only a genuinely different value, status, or polarity counts as a change.
        let value_changed = match (prior.object_value.as_deref(), trigger.object_value.as_deref()) {
            (Some(before), Some(after)) => !rule_values_agree(before, after),
            (before, after) => before != after,
        };
        let changed =
            prior.status != trigger.status || prior.polarity != trigger.polarity || value_changed;
        Ok((changed, changed.then_some(prior)))
    }

    pub fn project_missing_read_time_rule_state(
        &self,
        _projection_seed: &str,
        scope: &MemoryScope,
        broad_claims: &[ClaimRecord],
        selected_claims: &[ClaimRecord],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        if broad_claims.is_empty() || selected_claims.is_empty() {
            return Ok(Vec::new());
        }
        let mut projected = Vec::new();
        let mut known_ids = selected_claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        for trigger in selected_claims {
            if !matches!(trigger.status, MemoryStatus::Active)
                || !matches!(trigger.polarity, ClaimPolarity::Affirmative)
            {
                continue;
            }
            let rules = self.rules_for_trigger_claim(scope, trigger, usize::MAX, at_ms)?;
            for rule in &rules {
                if !matches!(rule.action, RuleAction::DeriveValue) {
                    continue;
                }
                if target_slot_exists(selected_claims, rule)
                    || target_slot_exists(broad_claims, rule)
                {
                    continue;
                }
                let Some(record) = materialize_rule_application(trigger, rule, false, &known_ids)?
                else {
                    continue;
                };
                known_ids.insert(record.id.clone());
                projected.push(record);
            }
        }
        Ok(projected)
    }

    pub(super) fn dependency_closure(
        &self,
        scope: &MemoryScope,
        selected_slot_ids: &HashSet<MemoryId>,
        subject_wide_target_slot_ids: &HashSet<MemoryId>,
        selected_rule_ids: &HashSet<MemoryId>,
        at_ms: Option<i64>,
        max_hops: usize,
    ) -> ZResult<(Vec<RuleRecord>, HashSet<MemoryId>)> {
        if max_hops == 0 || (selected_slot_ids.is_empty() && selected_rule_ids.is_empty()) {
            return Ok((Vec::new(), HashSet::new()));
        }
        let rules = self
            .scan_rules(scope, usize::MAX, at_ms)?
            .into_iter()
            .filter(|rule| {
                matches!(rule.trigger_binding_status, RuleBindingStatus::Bound)
                    && matches!(rule.target_binding_status, RuleBindingStatus::Bound)
            })
            .collect::<Vec<_>>();
        let mut frontier = selected_slot_ids.clone();
        let mut closure_slot_ids = selected_slot_ids.clone();
        let requested_rule_ids = selected_rule_ids;
        let mut closure_rule_targets = HashSet::new();
        let mut closure_rules = Vec::new();
        let subject_wide_target_slots = self
            .scan_slots(scope, usize::MAX, at_ms)?
            .into_iter()
            .filter(|slot| subject_wide_target_slot_ids.contains(&slot.slot_key))
            .collect::<Vec<_>>();

        for _ in 0..max_hops {
            let mut next = HashSet::new();
            for rule in &rules {
                let mut candidates = Vec::new();
                if matches!(rule.target_match, RuleTargetMatch::ExactSlot) {
                    let resolves_frontier = rule
                        .target_slot_id
                        .as_ref()
                        .is_some_and(|slot_id| frontier.contains(slot_id));
                    if resolves_frontier || requested_rule_ids.contains(&rule.id) {
                        candidates.push(rule.clone());
                    }
                } else if matches!(rule.action, RuleAction::MarkUnsupported) {
                    candidates.extend(
                        subject_wide_target_slots
                            .iter()
                            .filter(|slot| rule_target_subject_matches_slot(rule, slot))
                            .map(|slot| concretize_subject_wide_rule_target(rule, slot)),
                    );
                }

                for candidate in candidates {
                    let closure_key = (candidate.id.clone(), candidate.target_slot_id.clone());
                    if !closure_rule_targets.insert(closure_key) {
                        continue;
                    }
                    if let Some(slot_id) = candidate.target_slot_id.as_ref() {
                        closure_slot_ids.insert(slot_id.clone());
                    }
                    if let Some(slot_id) = candidate.trigger_slot_id.as_ref() {
                        if closure_slot_ids.insert(slot_id.clone()) {
                            next.insert(slot_id.clone());
                        }
                    }
                    closure_rules.push(candidate);
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        closure_rules.sort_by(|a, b| a.id.cmp(&b.id));
        Ok((closure_rules, closure_slot_ids))
    }

    pub(super) fn complete_target_dependency_chains(
        &self,
        rules: &[RuleRecord],
        available_claims: &[ClaimRecord],
        existing_applications: &[ResolvedRuleApplication],
        max_hops: usize,
    ) -> ZResult<DependencyChainResolution> {
        let mut applications = existing_applications.to_vec();
        let mut unresolved_claims = Vec::new();
        let mut suppressed_claim_ids = HashSet::new();
        let mut claims = available_claims.to_vec();
        claims.extend(
            existing_applications
                .iter()
                .map(|application| application.claim.clone()),
        );
        claims = resolve_current_claims(claims, usize::MAX);
        let mut known_ids = claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        let materialization_known_ids = HashSet::new();
        let mut outcomes = HashMap::<(MemoryId, Option<MemoryId>), RuleResolutionOutcome>::new();

        for application in existing_applications {
            let matching_rule = rules
                .iter()
                .find(|rule| {
                    rule.id == application.rule_id
                        && rule.target_slot_id == application.claim.slot_id
                })
                .or_else(|| rules.iter().find(|rule| rule.id == application.rule_id));
            let outcome = resolution_outcome(matching_rule, application);
            outcomes.insert(
                (outcome.rule_id.clone(), outcome.target_slot_id.clone()),
                outcome,
            );
        }

        for hop in 0..max_hops {
            let mut progressed = false;
            for rule in rules {
                let outcome_key = (rule.id.clone(), rule.target_slot_id.clone());
                if outcomes.get(&outcome_key).is_some_and(|outcome| {
                    matches!(
                        outcome.status,
                        RuleResolutionStatus::AppliedDerived
                            | RuleResolutionStatus::AppliedUnsupported
                    )
                }) {
                    continue;
                }
                if !matches!(rule.target_match, RuleTargetMatch::ExactSlot) {
                    outcomes.entry(outcome_key).or_insert_with(|| {
                        unresolved_rule_outcome(rule, RuleResolutionStatus::NotApplicable)
                    });
                    continue;
                }
                let Some(trigger) = claims
                    .iter()
                    .find(|claim| rule_trigger_matches_claim(rule, claim))
                    .cloned()
                else {
                    outcomes.insert(
                        outcome_key,
                        unresolved_rule_outcome(rule, RuleResolutionStatus::MissingTrigger),
                    );
                    continue;
                };
                let trigger_time = trigger.valid_from_ms.unwrap_or(trigger.observed_at_ms);
                let rule_time = rule.valid_from_ms.unwrap_or(i64::MIN);
                let trigger_after_rule = temporal_position_is_after(
                    trigger_time,
                    trigger.source_sequence_no,
                    rule_time,
                    rule.source_sequence_no,
                );
                let target = claims
                    .iter()
                    .find(|claim| rule_target_matches_claim(rule, claim));
                let trigger_supports_value = matches!(trigger.status, MemoryStatus::Active)
                    && matches!(trigger.polarity, ClaimPolarity::Affirmative)
                    && trigger.object_value.is_some();
                let (activated, prior_trigger) = self.rule_activation_evidence(rule, &trigger)?;
                if !activated {
                    outcomes.insert(
                        outcome_key,
                        unresolved_rule_outcome(rule, RuleResolutionStatus::OutsideValidityWindow),
                    );
                    continue;
                }

                let mut materialized = match rule.action {
                    RuleAction::DeriveValue if trigger_supports_value => {
                        if rule_trigger_interval(rule, &trigger).is_none() {
                            outcomes.insert(
                                outcome_key.clone(),
                                unresolved_rule_outcome(
                                    rule,
                                    RuleResolutionStatus::OutsideValidityWindow,
                                ),
                            );
                            None
                        } else {
                            materialize_rule_application(
                                &trigger,
                                rule,
                                false,
                                &materialization_known_ids,
                            )?
                        }
                    }
                    RuleAction::DeriveValue => {
                        let restoration_boundary = if matches!(
                            (trigger.status, trigger.polarity),
                            (MemoryStatus::Active, ClaimPolarity::Affirmative)
                        ) {
                            (rule_time, rule.source_sequence_no)
                        } else {
                            (trigger_time, trigger.source_sequence_no)
                        };
                        let independently_reasserted = target.is_some_and(|claim| {
                            independently_supports_slot_after(
                                claim,
                                restoration_boundary.0,
                                restoration_boundary.1,
                            )
                        });
                        if !independently_reasserted && trigger_after_rule {
                            materialize_rule_application(
                                &trigger,
                                rule,
                                true,
                                &materialization_known_ids,
                            )?
                        } else {
                            outcomes.insert(
                                outcome_key.clone(),
                                unresolved_rule_outcome(
                                    rule,
                                    RuleResolutionStatus::MissingTriggerValue,
                                ),
                            );
                            None
                        }
                    }
                    RuleAction::MarkUnsupported => {
                        let existing_materialized = materialize_rule_application(
                            &trigger,
                            rule,
                            true,
                            &materialization_known_ids,
                        )?;
                        if existing_materialized
                            .as_ref()
                            .is_some_and(|claim| known_ids.contains(&claim.id))
                        {
                            existing_materialized
                        } else {
                            let stale_target = target.is_some_and(|claim| {
                                matches!(claim.status, MemoryStatus::Active)
                                    && matches!(claim.polarity, ClaimPolarity::Affirmative)
                                    && temporal_position_is_after(
                                        trigger_time,
                                        trigger.source_sequence_no,
                                        claim.valid_from_ms.unwrap_or(claim.observed_at_ms),
                                        claim.source_sequence_no,
                                    )
                            });
                            if stale_target && trigger_after_rule {
                                existing_materialized
                            } else {
                                outcomes.insert(
                                    outcome_key.clone(),
                                    unresolved_rule_outcome(
                                        rule,
                                        RuleResolutionStatus::NotApplicable,
                                    ),
                                );
                                None
                            }
                        }
                    }
                };
                if let Some(claim) = materialized.as_mut() {
                    merge_prior_trigger_evidence(claim, prior_trigger.as_ref());
                }
                let Some(claim) = materialized else {
                    continue;
                };
                let is_new_claim = known_ids.insert(claim.id.clone());
                let trace_id = dependency_trace_id(&rule.id, &trigger.id, &claim.id);
                let application = ResolvedRuleApplication {
                    rule_id: rule.id.clone(),
                    trace_id,
                    trigger_claim_id: trigger.id.clone(),
                    prior_trigger_claim_id: prior_trigger.as_ref().map(|claim| claim.id.clone()),
                    claim: claim.clone(),
                    target_subject_key: rule.target_subject_key.clone(),
                    target_predicate_key: rule.target_predicate_key.clone(),
                    hop: hop + 1,
                    parent_trace_ids: Vec::new(),
                };
                outcomes.insert(outcome_key, resolution_outcome(Some(rule), &application));
                if !is_new_claim {
                    continue;
                }
                applications.push(application);
                claims.push(claim);
                claims = resolve_current_claims(claims, usize::MAX);
                progressed = true;
            }

            let redundant_unsupported_claim_ids =
                redundant_same_transition_unsupported_claim_ids(rules, &applications);
            if !redundant_unsupported_claim_ids.is_empty() {
                suppressed_claim_ids.extend(redundant_unsupported_claim_ids.iter().cloned());
                applications.retain(|application| {
                    !redundant_unsupported_claim_ids.contains(&application.claim.id)
                });
                claims.retain(|claim| !redundant_unsupported_claim_ids.contains(&claim.id));
                for claim_id in &redundant_unsupported_claim_ids {
                    known_ids.remove(claim_id);
                }
                for outcome in outcomes.values_mut() {
                    if matches!(outcome.status, RuleResolutionStatus::AppliedUnsupported)
                        && outcome.resolved_claim_id.as_ref().is_some_and(|claim_id| {
                            redundant_unsupported_claim_ids.contains(claim_id)
                        })
                    {
                        outcome.status = RuleResolutionStatus::NotApplicable;
                        outcome.resolved_claim_id = None;
                    }
                }
                claims = resolve_current_claims(claims, usize::MAX);
            }

            let derived_target_slot_ids = outcomes
                .values()
                .filter(|outcome| matches!(outcome.status, RuleResolutionStatus::AppliedDerived))
                .filter_map(|outcome| outcome.target_slot_id.clone())
                .collect::<HashSet<_>>();
            let superseded_unresolved_ids = unresolved_claims
                .iter()
                .filter(|claim| derived_target_slot_ids.contains(&claim_slot_lifecycle_key(claim)))
                .map(|claim| claim.id.clone())
                .collect::<HashSet<_>>();
            if !superseded_unresolved_ids.is_empty() {
                unresolved_claims.retain(|claim| !superseded_unresolved_ids.contains(&claim.id));
                claims.retain(|claim| !superseded_unresolved_ids.contains(&claim.id));
                for claim_id in &superseded_unresolved_ids {
                    known_ids.remove(claim_id);
                }
                claims = resolve_current_claims(claims, usize::MAX);
            }

            // Only a derivation (the target is a function of the trigger) makes an unknown trigger
            // retire an earlier target assertion. A mark_unsupported rule waits for an observed
            // transition of its trigger; a trigger that was never observed is not one.
            let missing_by_target = rules
                .iter()
                .filter(|rule| matches!(rule.action, RuleAction::DeriveValue))
                .filter_map(|rule| {
                    let target_slot_id = rule.target_slot_id.as_ref()?;
                    let outcome = outcomes.get(&(rule.id.clone(), Some(target_slot_id.clone())))?;
                    matches!(outcome.status, RuleResolutionStatus::MissingTrigger)
                        .then_some((target_slot_id.clone(), rule))
                })
                .fold(
                    BTreeMap::<MemoryId, Vec<&RuleRecord>>::new(),
                    |mut grouped, (target_slot_id, rule)| {
                        grouped.entry(target_slot_id).or_default().push(rule);
                        grouped
                    },
                );
            let mut newly_unsupported_slot_ids = HashSet::new();
            for (target_slot_id, missing_rules) in missing_by_target {
                let target_already_resolved = outcomes.values().any(|outcome| {
                    outcome.target_slot_id.as_ref() == Some(&target_slot_id)
                        && matches!(
                            outcome.status,
                            RuleResolutionStatus::AppliedDerived
                                | RuleResolutionStatus::AppliedUnsupported
                        )
                });
                if target_already_resolved {
                    continue;
                }
                let current_target = claims
                    .iter()
                    .filter(|claim| claim_slot_lifecycle_key(claim) == target_slot_id)
                    .reduce(|current, candidate| {
                        if claim_is_newer(candidate, current) {
                            candidate
                        } else {
                            current
                        }
                    });
                let dependency_boundary = missing_rules
                    .iter()
                    .filter_map(|rule| {
                        rule.valid_from_ms
                            .map(|at_ms| (at_ms, rule.source_sequence_no))
                    })
                    .max()
                    .or_else(|| {
                        current_target
                            .map(|claim| (claim_effective_from_ms(claim), claim.source_sequence_no))
                    });
                let Some(dependency_boundary) = dependency_boundary else {
                    continue;
                };
                if current_target.is_some_and(|claim| {
                    independently_supports_slot_after(
                        claim,
                        dependency_boundary.0,
                        dependency_boundary.1,
                    )
                }) {
                    continue;
                }
                let Some(claim) = materialize_missing_trigger_state(
                    &target_slot_id,
                    &missing_rules,
                    current_target,
                    dependency_boundary.0,
                    dependency_boundary.1,
                ) else {
                    continue;
                };
                if !known_ids.insert(claim.id.clone()) {
                    continue;
                }
                for rule in missing_rules {
                    outcomes.insert(
                        (rule.id.clone(), Some(target_slot_id.clone())),
                        RuleResolutionOutcome {
                            rule_id: rule.id.clone(),
                            trigger_slot_id: rule.trigger_slot_id.clone(),
                            target_slot_id: Some(target_slot_id.clone()),
                            status: RuleResolutionStatus::AppliedUnsupported,
                            resolved_claim_id: Some(claim.id.clone()),
                        },
                    );
                }
                claims.push(claim.clone());
                claims = resolve_current_claims(claims, usize::MAX);
                unresolved_claims.push(claim);
                newly_unsupported_slot_ids.insert(target_slot_id);
                progressed = true;
            }
            if !newly_unsupported_slot_ids.is_empty() {
                let invalidated_claim_ids = outcomes
                    .values()
                    .filter(|outcome| {
                        matches!(outcome.status, RuleResolutionStatus::AppliedDerived)
                            && outcome
                                .trigger_slot_id
                                .as_ref()
                                .is_some_and(|slot_id| newly_unsupported_slot_ids.contains(slot_id))
                    })
                    .filter_map(|outcome| outcome.resolved_claim_id.clone())
                    .collect::<HashSet<_>>();
                if !invalidated_claim_ids.is_empty() {
                    suppressed_claim_ids.extend(invalidated_claim_ids.iter().cloned());
                    outcomes.retain(|_, outcome| {
                        !outcome
                            .resolved_claim_id
                            .as_ref()
                            .is_some_and(|claim_id| invalidated_claim_ids.contains(claim_id))
                    });
                    applications.retain(|application| {
                        !invalidated_claim_ids.contains(&application.claim.id)
                    });
                    claims.retain(|claim| !invalidated_claim_ids.contains(&claim.id));
                    for claim_id in &invalidated_claim_ids {
                        known_ids.remove(claim_id);
                    }
                    claims = resolve_current_claims(claims, usize::MAX);
                }
            }
            if !progressed {
                break;
            }
        }

        for rule in rules {
            outcomes
                .entry((rule.id.clone(), rule.target_slot_id.clone()))
                .or_insert_with(|| {
                    unresolved_rule_outcome(rule, RuleResolutionStatus::NotApplicable)
                });
        }
        let mut outcomes = outcomes.into_values().collect::<Vec<_>>();
        outcomes.sort_by(|a, b| {
            a.rule_id
                .cmp(&b.rule_id)
                .then_with(|| a.target_slot_id.cmp(&b.target_slot_id))
        });
        Ok(DependencyChainResolution {
            applications,
            projected_claims: unresolved_claims,
            suppressed_claim_ids,
            outcomes,
        })
    }
}

fn redundant_same_transition_unsupported_claim_ids(
    rules: &[RuleRecord],
    applications: &[ResolvedRuleApplication],
) -> HashSet<MemoryId> {
    let rules_by_id = rules
        .iter()
        .map(|rule| (rule.id.as_str(), rule))
        .collect::<HashMap<_, _>>();
    let derived_transitions = applications
        .iter()
        .filter_map(|application| {
            let rule = rules_by_id.get(application.rule_id.as_str())?;
            (matches!(rule.action, RuleAction::DeriveValue)
                && matches!(application.claim.status, MemoryStatus::Active)
                && matches!(application.claim.polarity, ClaimPolarity::Affirmative)
                && application.claim.object_value.is_some())
            .then(|| {
                (
                    rule.trigger_slot_id.clone(),
                    application.claim.slot_id.clone(),
                    application.trigger_claim_id.clone(),
                )
            })
        })
        .collect::<HashSet<_>>();

    applications
        .iter()
        .filter_map(|application| {
            let rule = rules_by_id.get(application.rule_id.as_str())?;
            if !matches!(rule.action, RuleAction::MarkUnsupported) {
                return None;
            }
            derived_transitions
                .contains(&(
                    rule.trigger_slot_id.clone(),
                    application.claim.slot_id.clone(),
                    application.trigger_claim_id.clone(),
                ))
                .then(|| application.claim.id.clone())
        })
        .collect()
}

fn claim_effective_from_ms(claim: &ClaimRecord) -> i64 {
    claim.valid_from_ms.unwrap_or(claim.observed_at_ms)
}

fn independently_supports_slot_after(
    claim: &ClaimRecord,
    boundary_ms: i64,
    boundary_sequence_no: Option<i64>,
) -> bool {
    !matches!(claim.claim_kind, ClaimKind::Relationship | ClaimKind::Event)
        && matches!(claim.status, MemoryStatus::Active)
        && matches!(claim.polarity, ClaimPolarity::Affirmative)
        && claim.object_value.is_some()
        && crate::is_direct_state_claim(claim)
        && temporal_position_is_after(
            claim_effective_from_ms(claim),
            claim.source_sequence_no,
            boundary_ms,
            boundary_sequence_no,
        )
}

fn materialize_missing_trigger_state(
    target_slot_id: &MemoryId,
    rules: &[&RuleRecord],
    current_target: Option<&ClaimRecord>,
    dependency_boundary: i64,
    dependency_sequence_no: Option<i64>,
) -> Option<ClaimRecord> {
    let representative = rules
        .iter()
        .copied()
        .max_by_key(|rule| (rule.valid_from_ms, &rule.id))?;
    let subject = current_target
        .and_then(|claim| claim.subject.clone())
        .or_else(|| representative.target_subject.clone())?;
    let predicate = current_target
        .and_then(|claim| claim.predicate.clone())
        .or_else(|| representative.target_predicate.clone())?;
    let mut rule_ids = rules.iter().map(|rule| rule.id.clone()).collect::<Vec<_>>();
    rule_ids.sort();
    rule_ids.dedup();
    let mut source_span_ids = rules
        .iter()
        .flat_map(|rule| rule.source_span_ids.iter().cloned())
        .collect::<Vec<_>>();
    let mut source_episode_ids = rules
        .iter()
        .flat_map(|rule| rule.source_episode_ids.iter().cloned())
        .collect::<Vec<_>>();
    if let Some(target) = current_target {
        source_span_ids.extend(target.source_span_ids.iter().cloned());
        source_episode_ids.extend(target.source_episode_ids.iter().cloned());
    }
    source_span_ids.sort();
    source_span_ids.dedup();
    source_episode_ids.sort();
    source_episode_ids.dedup();
    let id = format!(
        "derived_{}",
        stable_hash_hex(&[
            "missing_dependency_trigger",
            target_slot_id,
            &rule_ids.join("\u{1f}"),
            &dependency_boundary.to_string(),
            &dependency_sequence_no.unwrap_or(i64::MIN).to_string(),
        ])
    );
    Some(ClaimRecord {
        id,
        scope: representative.scope.clone(),
        status: MemoryStatus::Active,
        visibility: current_target
            .map(|claim| claim.visibility)
            .unwrap_or(representative.visibility),
        policy_tags: representative.policy_tags.clone(),
        claim_text: serde_json::json!({
            "subject": subject,
            "predicate": predicate,
            "support_state": "unsupported",
            "reason": "missing_dependency_trigger",
            "rule_ids": rule_ids,
        })
        .to_string(),
        subject: Some(subject),
        predicate: Some(predicate),
        object_value: None,
        subject_entity_id: current_target
            .and_then(|claim| claim.subject_entity_id.clone())
            .or_else(|| representative.target_subject_entity_id.clone()),
        slot_id: Some(target_slot_id.clone()),
        slot_facet: current_target.and_then(|claim| claim.slot_facet.clone()),
        claim_kind: current_target
            .map(|claim| claim.claim_kind)
            .unwrap_or(ClaimKind::Fact),
        polarity: ClaimPolarity::Uncertain,
        source_span_ids,
        source_episode_ids,
        source_sequence_no: dependency_sequence_no,
        asserted_by: "dependency_resolution".to_string(),
        extractor_version: None,
        confidence: representative.confidence,
        observed_at_ms: dependency_boundary,
        valid_from_ms: Some(dependency_boundary),
        valid_to_ms: rules.iter().filter_map(|rule| rule.valid_to_ms).min(),
        correction_ids: Vec::new(),
    })
}

fn rule_target_subject_matches_slot(rule: &RuleRecord, slot: &CanonicalSlotRecord) -> bool {
    match (
        rule.target_subject_entity_id.as_deref(),
        slot.subject_entity_id.as_deref(),
    ) {
        (Some(expected), Some(actual)) => expected == actual,
        (Some(_), None) => false,
        (None, _) => rule.target_subject_key == slot.subject_key,
    }
}

fn concretize_subject_wide_rule_target(
    rule: &RuleRecord,
    slot: &CanonicalSlotRecord,
) -> RuleRecord {
    let mut concrete = rule.clone();
    concrete.target_subject_key = slot.subject_key.clone();
    concrete.target_predicate_key = slot.predicate_key.clone();
    concrete.target_subject_entity_id = slot.subject_entity_id.clone();
    concrete.target_slot_id = Some(slot.slot_key.clone());
    concrete.target_subject = slot.subject.clone().or(concrete.target_subject);
    concrete.target_predicate = slot.predicate.clone();
    concrete.target_match = RuleTargetMatch::ExactSlot;
    concrete.target_binding_status = RuleBindingStatus::Bound;
    concrete
}

fn merge_prior_trigger_evidence(claim: &mut ClaimRecord, prior: Option<&ClaimRecord>) {
    let Some(prior) = prior else {
        return;
    };
    claim.source_span_ids.extend(prior.source_span_ids.clone());
    claim.source_span_ids.sort();
    claim.source_span_ids.dedup();
    claim
        .source_episode_ids
        .extend(prior.source_episode_ids.clone());
    claim.source_episode_ids.sort();
    claim.source_episode_ids.dedup();
}

fn resolution_outcome(
    rule: Option<&RuleRecord>,
    application: &ResolvedRuleApplication,
) -> RuleResolutionOutcome {
    RuleResolutionOutcome {
        rule_id: application.rule_id.clone(),
        trigger_slot_id: rule.and_then(|rule| rule.trigger_slot_id.clone()),
        target_slot_id: application
            .claim
            .slot_id
            .clone()
            .or_else(|| rule.and_then(|rule| rule.target_slot_id.clone())),
        status: if matches!(application.claim.polarity, ClaimPolarity::Uncertain) {
            RuleResolutionStatus::AppliedUnsupported
        } else {
            RuleResolutionStatus::AppliedDerived
        },
        resolved_claim_id: Some(application.claim.id.clone()),
    }
}

fn unresolved_rule_outcome(
    rule: &RuleRecord,
    status: RuleResolutionStatus,
) -> RuleResolutionOutcome {
    RuleResolutionOutcome {
        rule_id: rule.id.clone(),
        trigger_slot_id: rule.trigger_slot_id.clone(),
        target_slot_id: rule.target_slot_id.clone(),
        status,
        resolved_claim_id: None,
    }
}

/// Two values agree when their canonical forms are equal or one is a token-prefix/superset of
/// the other (e.g. a short name versus the full name). Language-agnostic token comparison only.
fn rule_values_agree(left: &str, right: &str) -> bool {
    let left = canonical_slot_part(left);
    let right = canonical_slot_part(right);
    if left.is_empty() || right.is_empty() || left == right {
        return left == right;
    }
    let left_terms = left.split(' ').collect::<HashSet<_>>();
    let right_terms = right.split(' ').collect::<HashSet<_>>();
    left_terms.is_subset(&right_terms) || right_terms.is_subset(&left_terms)
}

/// Whether any claim carries this endpoint surface (same subject identity and predicate key).
fn endpoint_surface_has_evidence(
    claims: &[ClaimRecord],
    subject_entity_id: Option<&str>,
    subject_key: &str,
    predicate_key: &str,
) -> bool {
    claims.iter().any(|claim| {
        canonical_slot_part(claim.predicate.as_deref().unwrap_or_default()) == predicate_key
            && match (subject_entity_id, claim.subject_entity_id.as_deref()) {
                (Some(expected), Some(actual)) => expected == actual,
                _ => canonical_slot_part(claim.subject.as_deref().unwrap_or_default()) == subject_key,
            }
    })
}

/// Evidence that an endpoint surface belongs to `bound`: an alias resolves it there, the slot
/// record carries the same surface, or claims with this surface already live in that slot.
fn endpoint_binding_is_proven(
    registry: &CanonicalRegistry,
    claims: &[ClaimRecord],
    slots: &[CanonicalSlotRecord],
    subject_entity_id: Option<&str>,
    subject_key: &str,
    predicate_key: &str,
    bound: &str,
) -> bool {
    if slots
        .iter()
        .filter(|slot| slot.slot_key == bound)
        .any(|slot| {
            endpoint_identity_matches_slot(registry, subject_entity_id, subject_key, predicate_key, slot)
        })
    {
        return true;
    }
    if registry
        .slot_id(subject_entity_id, subject_key, predicate_key)
        .is_some_and(|aliased| aliased == bound)
    {
        return true;
    }
    claims.iter().any(|claim| {
        claim.slot_id.as_deref() == Some(bound)
            && canonical_slot_part(claim.predicate.as_deref().unwrap_or_default()) == predicate_key
            && match (subject_entity_id, claim.subject_entity_id.as_deref()) {
                (Some(expected), Some(actual)) => expected == actual,
                _ => canonical_slot_part(claim.subject.as_deref().unwrap_or_default()) == subject_key,
            }
    })
}

/// A bound endpoint shares the slot's identity when an evidence-backed alias resolves its surface
/// to that slot, or when it is the same predicate on the same subject (entity rebinding).
fn endpoint_identity_matches_slot(
    registry: &CanonicalRegistry,
    subject_entity_id: Option<&str>,
    subject_key: &str,
    predicate_key: &str,
    slot: &CanonicalSlotRecord,
) -> bool {
    if registry
        .slot_id(subject_entity_id, subject_key, predicate_key)
        .is_some_and(|aliased| aliased == slot.slot_key)
    {
        return true;
    }
    if predicate_key != slot.predicate_key {
        return false;
    }
    let slot_subject_surface = slot
        .subject
        .as_deref()
        .map(canonical_slot_part)
        .unwrap_or_default();
    match (subject_entity_id, slot.subject_entity_id.as_deref()) {
        (Some(expected), Some(actual)) => expected == actual,
        _ => subject_key == slot.subject_key || subject_key == slot_subject_surface,
    }
}

fn bind_exact_rule_endpoint(
    claims: &[ClaimRecord],
    subject_entity_id: Option<&str>,
    subject_key: &str,
    predicate_key: &str,
    existing_slot_id: Option<&str>,
) -> (RuleBindingStatus, Option<MemoryId>) {
    let mut slot_ids = existing_slot_id
        .map(str::to_string)
        .into_iter()
        .collect::<HashSet<_>>();
    for claim in claims {
        let claim_subject_key = canonical_slot_part(claim.subject.as_deref().unwrap_or_default());
        let same_subject = match (subject_entity_id, claim.subject_entity_id.as_deref()) {
            (Some(expected), Some(actual)) => expected == actual,
            _ => claim_subject_key == subject_key,
        };
        if same_subject
            && canonical_slot_part(claim.predicate.as_deref().unwrap_or_default()) == predicate_key
        {
            if let Some(slot_id) = claim.slot_id.as_ref() {
                slot_ids.insert(slot_id.clone());
            }
        }
    }
    match slot_ids.len() {
        0 if !subject_key.is_empty() && !predicate_key.is_empty() => (
            RuleBindingStatus::Bound,
            Some(canonical_slot_id(
                subject_entity_id,
                subject_key,
                predicate_key,
            )),
        ),
        0 => (RuleBindingStatus::Pending, None),
        1 => (RuleBindingStatus::Bound, slot_ids.into_iter().next()),
        _ => (RuleBindingStatus::Ambiguous, None),
    }
}

fn bind_rule_subject(
    claims: &[ClaimRecord],
    subject_entity_id: Option<&str>,
    subject_key: &str,
) -> (RuleBindingStatus, Option<MemoryId>) {
    if subject_entity_id.is_some() {
        return (RuleBindingStatus::Bound, None);
    }
    let identities = claims
        .iter()
        .filter(|claim| {
            canonical_slot_part(claim.subject.as_deref().unwrap_or_default()) == subject_key
        })
        .map(|claim| {
            claim
                .subject_entity_id
                .clone()
                .unwrap_or_else(|| subject_key.to_string())
        })
        .collect::<HashSet<_>>();
    match identities.len() {
        0 if !subject_key.is_empty() => (RuleBindingStatus::Bound, None),
        0 => (RuleBindingStatus::Pending, None),
        1 => (RuleBindingStatus::Bound, None),
        _ => (RuleBindingStatus::Ambiguous, None),
    }
}
