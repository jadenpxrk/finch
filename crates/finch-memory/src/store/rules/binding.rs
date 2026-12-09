use super::*;

impl MemoryStore {
    /// Stamps the rule's source order, canonicalises it, and binds its endpoints against all
    /// claims of its scope, as a rebind does.
    pub(super) fn sequence_and_bind_rule(&self, mut record: RuleRecord) -> ZResult<RuleRecord> {
        record.source_sequence_no =
            self.source_sequence_no_for_episode_ids(&record.scope, &record.source_episode_ids)?;
        let record = self.canonicalize_rule_at(record, None)?;
        let claims = self.scope_claims(&record.scope)?;
        let rules = self.scan_rules(&record.scope, usize::MAX, None)?;
        self.bind_rule_endpoints(record, &claims, &rules)
    }

    /// Every claim stored in `scope` itself, at any valid time.
    fn scope_claims(&self, scope: &MemoryScope) -> ZResult<Vec<ClaimRecord>> {
        let mut claims = self.scan_claims(scope, usize::MAX, None)?;
        claims.retain(|claim| claim.scope == *scope);
        Ok(claims)
    }

    fn canonicalize_rule_at(&self, rule: RuleRecord, at_ms: Option<i64>) -> ZResult<RuleRecord> {
        let endpoint_subjects = [
            rule.trigger_subject.as_deref(),
            rule.target_subject.as_deref(),
        ];
        let registry = self.canonical_registry_for_names_at(
            &rule.scope,
            endpoint_subjects.into_iter().flatten(),
            at_ms,
        )?;
        Ok(canonicalize_rule(rule, &registry))
    }

    /// Binds the rule's endpoints against `claims`, the claims of its scope. `rules` are the
    /// stored rules of the scope, among which the rule finds its siblings.
    fn bind_rule_endpoints(
        &self,
        rule: RuleRecord,
        claims: &[ClaimRecord],
        rules: &[RuleRecord],
    ) -> ZResult<RuleRecord> {
        let registry = self.canonical_registry_for_names_at(
            &rule.scope,
            [
                rule.trigger_subject.as_deref(),
                rule.target_subject.as_deref(),
            ]
            .into_iter()
            .flatten(),
            None,
        )?;
        let mut rule = canonicalize_rule(rule, &registry);
        let claims = claims
            .iter()
            .map(|claim| canonicalize_claim(claim.clone(), &registry))
            .collect::<Vec<_>>();
        release_adopted_sibling_trigger(&mut rule, &claims, rules);
        bind_trigger_endpoint(&mut rule, &claims);
        bind_target_endpoint(&mut rule, &claims);
        self.adopt_bound_slot_identities(&mut rule)?;
        // An adopted trigger keeps the rule's own surface, so a later bind can leave it.
        adopt_evidenced_sibling_trigger(&mut rule, &claims, rules);
        Ok(rule)
    }

    /// An endpoint bound to a slot other than its own surface's canonical slot takes that
    /// slot's identity (entity, keys, and any labels it has).
    fn adopt_bound_slot_identities(&self, rule: &mut RuleRecord) -> ZResult<()> {
        let trigger_lookup = rule.trigger_slot_id.as_ref().filter(|slot_id| {
            **slot_id
                != canonical_slot_id(
                    rule.trigger_subject_entity_id.as_deref(),
                    &rule.trigger_subject_key,
                    &rule.trigger_predicate_key,
                )
        });
        let target_lookup = rule.target_slot_id.as_ref().filter(|slot_id| {
            **slot_id
                != canonical_slot_id(
                    rule.target_subject_entity_id.as_deref(),
                    &rule.target_subject_key,
                    &rule.target_predicate_key,
                )
        });
        let bound_slot_ids = trigger_lookup
            .into_iter()
            .chain(target_lookup)
            .cloned()
            .collect::<BTreeSet<_>>();
        let slots = self.current_slots_for_slot_keys(&rule.scope, &bound_slot_ids)?;
        if let Some(slot) = slot_with_key(&slots, rule.trigger_slot_id.as_ref()) {
            rule.trigger_subject_entity_id = slot.subject_entity_id.clone();
            rule.trigger_subject_key = slot.subject_key.clone();
            rule.trigger_predicate_key = slot.predicate_key.clone();
            rule.trigger_subject = slot.subject.clone().or(rule.trigger_subject.take());
            rule.trigger_predicate = slot.predicate.clone().or(rule.trigger_predicate.take());
        }
        if let Some(slot) = slot_with_key(&slots, rule.target_slot_id.as_ref()) {
            rule.target_subject_entity_id = slot.subject_entity_id.clone();
            rule.target_subject_key = slot.subject_key.clone();
            rule.target_predicate_key = slot.predicate_key.clone();
            rule.target_subject = slot.subject.clone().or(rule.target_subject.take());
            rule.target_predicate = slot.predicate.clone().or(rule.target_predicate.take());
        }
        Ok(())
    }

    /// The rules stored in `scope` itself, by id.
    pub(crate) fn rules_by_id(
        &self,
        scope: &MemoryScope,
    ) -> ZResult<BTreeMap<MemoryId, RuleRecord>> {
        Ok(self
            .scan_rules(scope, usize::MAX, None)?
            .into_iter()
            .filter(|rule| rule.scope == *scope)
            .map(|rule| (rule.id.clone(), rule))
            .collect())
    }

    /// Binds the rules of `scope` again against all of its claims, so the result does not
    /// depend on the valid time or the order of the writes. With `written`, it binds only the
    /// rules whose binding that claim can change. It stores the rules whose binding changed and
    /// returns every rule of the scope with the changes. Only the caller acts on the changes.
    pub(crate) fn rebind_rules_for_scope(
        &self,
        scope: &MemoryScope,
        written: Option<&ClaimRecord>,
    ) -> ZResult<(Vec<RuleRecord>, RuleBindingChanges)> {
        let before = self.rules_by_id(scope)?;
        let selected = match written {
            Some(claim) => {
                // A rule binds against the claim as the slot aliases of any valid time resolve it.
                let registry =
                    self.canonical_registry_for_names_at(scope, claim.subject.as_deref(), None)?;
                let resolved = canonicalize_claim(claim.clone(), &registry);
                let mut selected = rules_a_claim_can_rebind(&before, claim);
                selected.extend(rules_a_claim_can_rebind(&before, &resolved));
                selected
            }
            None => before.keys().cloned().collect(),
        };
        if selected.is_empty() {
            return Ok((
                before.into_values().collect(),
                RuleBindingChanges::default(),
            ));
        }
        // One read of the scope's claims serves every rule.
        let claims = self.scope_claims(scope)?;
        let stored_rules = before.values().cloned().collect::<Vec<_>>();
        let mut rebound = before.clone();
        for (id, rule) in before.iter().filter(|(id, _)| selected.contains(*id)) {
            let rule_now = self.bind_rule_endpoints(rule.clone(), &claims, &stored_rules)?;
            rebound.insert(id.clone(), rule_now);
        }
        // A rule adopts a sibling's trigger by the sibling's new binding, so the rules on the old
        // and new target slots of a changed rule bind again against the new bindings.
        let changed_targets = rebound
            .values()
            .filter_map(|rule| Some((before.get(&rule.id)?, rule)))
            .filter(|(was, rule)| was != rule)
            .flat_map(|(was, rule)| [was.target_slot_id.clone(), rule.target_slot_id.clone()])
            .flatten()
            .collect::<BTreeSet<_>>();
        if !changed_targets.is_empty() {
            let siblings = rebound.values().cloned().collect::<Vec<_>>();
            for (id, rule) in before.iter().filter(|(id, _)| selected.contains(*id)) {
                let on_changed_target = rebound
                    .get(id)
                    .and_then(|rule| rule.target_slot_id.as_ref())
                    .is_some_and(|slot_id| changed_targets.contains(slot_id));
                if on_changed_target {
                    let rule_now = self.bind_rule_endpoints(rule.clone(), &claims, &siblings)?;
                    rebound.insert(id.clone(), rule_now);
                }
            }
        }
        let changed_docs = rebound
            .values()
            .filter(|rule| before.get(&rule.id) != Some(*rule))
            .map(|rule| rule_doc(rule).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        upsert_many(&self.rules, changed_docs)?;
        let rebound = rebound.into_values().collect::<Vec<_>>();
        let changes = RuleBindingChanges::between(&before, &rebound);
        Ok((rebound, changes))
    }

    /// Acts on rule binding changes in a single write: retires what the changes leave without a
    /// trigger, as of the claim's start, and fires each rule that binds again or binds to other
    /// slots.
    pub(crate) fn apply_rule_binding_changes(
        &self,
        scope: &MemoryScope,
        changes: &RuleBindingChanges,
    ) -> ZResult<()> {
        for claim in self.retire_unbound_derivations(scope, changes)? {
            let firings =
                BTreeMap::from([(Some(claim_effective_from_ms(&claim)), vec![claim.clone()])]);
            self.store_rule_firings(
                scope,
                claim.slot_id.as_ref(),
                firings,
                RuleStarts::new(),
                &claim.id,
            )?;
        }
        for rule in &changes.newly_bound {
            self.propagate_new_rule(rule)?;
        }
        Ok(())
    }

    /// Canonicalises rules against the entity registry of their endpoint subjects (plus
    /// `extra_subject`).
    pub(super) fn canonicalize_rules_at(
        &self,
        scope: &MemoryScope,
        rules: Vec<RuleRecord>,
        extra_subject: Option<&str>,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<RuleRecord>> {
        let endpoint_names = rules
            .iter()
            .flat_map(|rule| {
                [
                    rule.trigger_subject.as_deref(),
                    rule.target_subject.as_deref(),
                ]
            })
            .flatten()
            .chain(extra_subject)
            .collect::<Vec<_>>();
        let registry = self.canonical_registry_for_names_at(scope, endpoint_names, at_ms)?;
        Ok(rules
            .into_iter()
            .map(|rule| canonicalize_rule(rule, &registry))
            .collect())
    }
}

/// Whether any claim carries this endpoint surface (same subject identity and predicate key).
/// A rule record for `input`, with endpoint keys canonical and bindings pending.
pub(super) fn rule_record_from_input(input: RuleInput) -> ZResult<RuleRecord> {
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
    let id = input.id.unwrap_or_else(|| {
        let mut provenance_keys = input.source_span_ids.clone();
        provenance_keys.extend_from_slice(&input.source_episode_ids);
        provenance_keys.sort_unstable();
        provenance_keys.dedup();
        crate::ingest::generated_id(
            "rule",
            &input.scope,
            &[
                &trigger_subject_key,
                &trigger_predicate_key,
                &target_subject_key,
                &target_predicate_key,
                input.target_match.as_str(),
                input.activation.as_str(),
                input.action.as_str(),
                &provenance_keys.join(","),
            ],
        )
    });
    let target_slot_id = matches!(input.target_match, RuleTargetMatch::ExactSlot)
        .then_some(input.target_slot_id)
        .flatten();
    Ok(RuleRecord {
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
    })
}

fn bind_trigger_endpoint(rule: &mut RuleRecord, claims: &[ClaimRecord]) {
    if matches!(rule.trigger_binding_status, RuleBindingStatus::Ambiguous) {
        return;
    }
    let (status, slot_id) = bind_exact_rule_endpoint(
        claims,
        rule.trigger_subject_entity_id.as_deref(),
        &rule.trigger_subject_key,
        &rule.trigger_predicate_key,
        rule.trigger_slot_id.as_deref(),
    );
    rule.trigger_binding_status = status;
    rule.trigger_slot_id = slot_id;
}

/// A subject-wide target is a proposal about scope. When the rule's own target surface is
/// already a concrete slot with claim evidence, that evidence fixes the scope: the rule is
/// about that slot, not about every slot of the subject.
fn bind_target_endpoint(rule: &mut RuleRecord, claims: &[ClaimRecord]) {
    if matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject)
        && endpoint_surface_has_evidence(
            claims,
            rule.target_subject_entity_id.as_deref(),
            &rule.target_subject_key,
            &rule.target_predicate_key,
        )
    {
        rule.target_match = RuleTargetMatch::ExactSlot;
    }
    let subject_wide = matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject);
    let (status, slot_id) = if subject_wide {
        bind_rule_subject(
            claims,
            rule.target_subject_entity_id.as_deref(),
            &rule.target_subject_key,
        )
    } else {
        bind_exact_rule_endpoint(
            claims,
            rule.target_subject_entity_id.as_deref(),
            &rule.target_subject_key,
            &rule.target_predicate_key,
            rule.target_slot_id.as_deref(),
        )
    };
    if matches!(rule.target_binding_status, RuleBindingStatus::Ambiguous) {
        return;
    }
    rule.target_binding_status = status;
    if !subject_wide {
        rule.target_slot_id = slot_id;
    }
}

/// Frees a trigger that the rule adopted from a sibling, so the rule binds its own surface again.
/// An adopted trigger is a sibling's trigger slot on an on-change derivation, other than the
/// surface's own slot, while no claim carries that surface. A rule that still meets those
/// conditions adopts the trigger again after it binds.
fn release_adopted_sibling_trigger(
    rule: &mut RuleRecord,
    claims: &[ClaimRecord],
    rules: &[RuleRecord],
) {
    if !matches!(rule.action, RuleAction::DeriveValue)
        || !matches!(rule.activation, RuleActivation::OnChange)
        || !matches!(rule.target_match, RuleTargetMatch::ExactSlot)
        || !matches!(rule.trigger_binding_status, RuleBindingStatus::Bound)
    {
        return;
    }
    let Some(trigger_slot_id) = rule.trigger_slot_id.clone() else {
        return;
    };
    let own_slot_id = canonical_slot_id(
        rule.trigger_subject_entity_id.as_deref(),
        &rule.trigger_subject_key,
        &rule.trigger_predicate_key,
    );
    let sibling_trigger = rules.iter().any(|sibling| {
        sibling.id != rule.id
            && sibling.scope == rule.scope
            && sibling.target_slot_id == rule.target_slot_id
            && sibling.trigger_slot_id.as_ref() == Some(&trigger_slot_id)
    });
    if sibling_trigger
        && trigger_slot_id != own_slot_id
        && !endpoint_surface_has_evidence(
            claims,
            rule.trigger_subject_entity_id.as_deref(),
            &rule.trigger_subject_key,
            &rule.trigger_predicate_key,
        )
    {
        rule.trigger_slot_id = None;
        rule.trigger_binding_status = RuleBindingStatus::Pending;
    }
}

/// An on-change derivation whose trigger no claim carries can never see a change. When the
/// other rules on its target slot watch exactly one trigger slot that a claim does carry, the
/// derivation watches that slot: both rules state what the target depends on.
fn adopt_evidenced_sibling_trigger(
    rule: &mut RuleRecord,
    claims: &[ClaimRecord],
    rules: &[RuleRecord],
) {
    if !matches!(rule.action, RuleAction::DeriveValue)
        || !matches!(rule.activation, RuleActivation::OnChange)
        || !matches!(rule.target_match, RuleTargetMatch::ExactSlot)
        || !matches!(rule.trigger_binding_status, RuleBindingStatus::Bound)
        || rule.target_slot_id.is_none()
        || trigger_has_evidence(rule, claims)
    {
        return;
    }
    let sibling_trigger_slot_ids = rules
        .iter()
        .filter(|sibling| {
            sibling.id != rule.id
                && sibling.scope == rule.scope
                && matches!(sibling.target_match, RuleTargetMatch::ExactSlot)
                && sibling.target_slot_id == rule.target_slot_id
                && sibling.trigger_slot_id != rule.target_slot_id
                && same_trigger_subject(sibling, rule)
                && trigger_has_evidence(sibling, claims)
        })
        .filter_map(|sibling| sibling.trigger_slot_id.clone())
        .collect::<BTreeSet<_>>();
    if sibling_trigger_slot_ids.len() == 1 {
        rule.trigger_slot_id = sibling_trigger_slot_ids.into_iter().next();
    }
}

/// The stored rules whose binding a write changed.
#[derive(Debug, Default)]
pub(crate) struct RuleBindingChanges {
    /// Rules that were bound and are not bound now.
    pub unbound_rule_ids: BTreeSet<MemoryId>,
    /// Rules that were bound and are bound to other slots now.
    pub rebound_rule_ids: BTreeSet<MemoryId>,
    /// Rules that are bound now and were not bound, or were bound to other slots.
    pub newly_bound: Vec<RuleRecord>,
}

impl RuleBindingChanges {
    /// The changes from the stored rules `before` to `after`. A rule that `before` does not hold
    /// is new, and its own write fires it.
    pub(crate) fn between(before: &BTreeMap<MemoryId, RuleRecord>, after: &[RuleRecord]) -> Self {
        let mut changes = Self::default();
        for rule in after {
            let Some(was) = before.get(&rule.id) else {
                continue;
            };
            match (rule_endpoints_bound(was), rule_endpoints_bound(rule)) {
                (true, false) => {
                    changes.unbound_rule_ids.insert(rule.id.clone());
                }
                (false, true) => changes.newly_bound.push(rule.clone()),
                (true, true)
                    if was.trigger_slot_id != rule.trigger_slot_id
                        || was.target_slot_id != rule.target_slot_id =>
                {
                    changes.rebound_rule_ids.insert(rule.id.clone());
                    changes.newly_bound.push(rule.clone());
                }
                _ => {}
            }
        }
        changes
    }
}

/// The rules whose binding a written claim can change: each rule with an endpoint that the
/// claim's subject names by key, entity, or slot, and each rule that shares a target slot with
/// one of them, since such a rule can adopt its sibling's trigger.
fn rules_a_claim_can_rebind(
    rules: &BTreeMap<MemoryId, RuleRecord>,
    claim: &ClaimRecord,
) -> BTreeSet<MemoryId> {
    let subject_key = canonical_slot_part(claim.subject.as_deref().unwrap_or_default());
    let names_claim =
        |key: &str, surface: Option<&str>, entity: Option<&str>, slot: Option<&str>| {
            key == subject_key
                || surface.is_some_and(|surface| canonical_slot_part(surface) == subject_key)
                || entity.is_some_and(|entity| claim.subject_entity_id.as_deref() == Some(entity))
                || slot.is_some_and(|slot| claim.slot_id.as_deref() == Some(slot))
        };
    let named = rules
        .values()
        .filter(|rule| {
            names_claim(
                &rule.trigger_subject_key,
                rule.trigger_subject.as_deref(),
                rule.trigger_subject_entity_id.as_deref(),
                rule.trigger_slot_id.as_deref(),
            ) || names_claim(
                &rule.target_subject_key,
                rule.target_subject.as_deref(),
                rule.target_subject_entity_id.as_deref(),
                rule.target_slot_id.as_deref(),
            )
        })
        .collect::<Vec<_>>();
    let named_targets = named
        .iter()
        .filter_map(|rule| rule.target_slot_id.as_ref())
        .collect::<BTreeSet<_>>();
    rules
        .values()
        .filter(|rule| {
            named.iter().any(|named| named.id == rule.id)
                || rule
                    .target_slot_id
                    .as_ref()
                    .is_some_and(|slot| named_targets.contains(slot))
        })
        .map(|rule| rule.id.clone())
        .collect()
}

fn slot_with_key<'a>(
    slots: &'a [CanonicalSlotRecord],
    slot_id: Option<&MemoryId>,
) -> Option<&'a CanonicalSlotRecord> {
    let slot_id = slot_id?;
    slots.iter().find(|slot| slot.slot_key == *slot_id)
}

/// Whether any claim sits in the rule's trigger slot or carries its trigger surface.
fn trigger_has_evidence(rule: &RuleRecord, claims: &[ClaimRecord]) -> bool {
    claims
        .iter()
        .any(|claim| rule.trigger_slot_id.is_some() && claim.slot_id == rule.trigger_slot_id)
        || endpoint_surface_has_evidence(
            claims,
            rule.trigger_subject_entity_id.as_deref(),
            &rule.trigger_subject_key,
            &rule.trigger_predicate_key,
        )
}

fn same_trigger_subject(left: &RuleRecord, right: &RuleRecord) -> bool {
    match (
        left.trigger_subject_entity_id.as_deref(),
        right.trigger_subject_entity_id.as_deref(),
    ) {
        (Some(left), Some(right)) => left == right,
        _ => left.trigger_subject_key == right.trigger_subject_key,
    }
}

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
                _ => {
                    canonical_slot_part(claim.subject.as_deref().unwrap_or_default()) == subject_key
                }
            }
    })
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
        .collect::<BTreeSet<_>>();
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
        .collect::<BTreeSet<_>>();
    match identities.len() {
        0 if !subject_key.is_empty() => (RuleBindingStatus::Bound, None),
        0 => (RuleBindingStatus::Pending, None),
        1 => (RuleBindingStatus::Bound, None),
        _ => (RuleBindingStatus::Ambiguous, None),
    }
}
