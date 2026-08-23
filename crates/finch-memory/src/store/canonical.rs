use super::*;

#[derive(Debug, Clone)]
pub(crate) struct CanonicalRegistry {
    entity_by_alias: HashMap<String, MemoryId>,
    ambiguous_aliases: HashSet<String>,
    slot_by_alias: HashMap<(String, String), MemoryId>,
    ambiguous_slot_aliases: HashSet<(String, String)>,
}

impl CanonicalRegistry {
    pub(super) fn from_alias_records(
        aliases: &[EntityAliasRecord],
        slot_aliases: &[SlotAliasRecord],
    ) -> Self {
        let mut entity_by_alias = HashMap::<String, MemoryId>::new();
        let mut ambiguous_aliases = HashSet::new();
        for alias in aliases {
            if !matches!(alias.status, MemoryStatus::Active)
                || alias.superseded_at_ms.is_some()
                || alias.alias_key.is_empty()
                || ambiguous_aliases.contains(&alias.alias_key)
            {
                continue;
            }
            if let Some(existing) = entity_by_alias.get(&alias.alias_key) {
                if existing != &alias.entity_id {
                    entity_by_alias.remove(&alias.alias_key);
                    ambiguous_aliases.insert(alias.alias_key.clone());
                }
            } else {
                entity_by_alias.insert(alias.alias_key.clone(), alias.entity_id.clone());
            }
        }
        let mut slot_by_alias = HashMap::<(String, String), MemoryId>::new();
        let mut ambiguous_slot_aliases = HashSet::new();
        for alias in slot_aliases {
            if !matches!(alias.status, MemoryStatus::Active)
                || alias.superseded_at_ms.is_some()
                || alias.source_claim_ids.is_empty()
            {
                continue;
            }
            let subject_key = alias
                .alias_subject_entity_id
                .clone()
                .unwrap_or_else(|| alias.alias_subject_key.clone());
            let key = (subject_key, alias.alias_predicate_key.clone());
            if key.0.is_empty() || key.1.is_empty() || ambiguous_slot_aliases.contains(&key) {
                continue;
            }
            if let Some(existing) = slot_by_alias.get(&key) {
                if existing != &alias.canonical_slot_id {
                    slot_by_alias.remove(&key);
                    ambiguous_slot_aliases.insert(key);
                }
            } else {
                slot_by_alias.insert(key, alias.canonical_slot_id.clone());
            }
        }
        Self {
            entity_by_alias,
            ambiguous_aliases,
            slot_by_alias,
            ambiguous_slot_aliases,
        }
    }

    pub(crate) fn subject_entity_id(&self, subject: Option<&str>) -> Option<MemoryId> {
        let key = canonical_slot_part(subject?);
        if self.ambiguous_aliases.contains(&key) {
            return None;
        }
        self.entity_by_alias.get(&key).cloned()
    }

    pub(crate) fn subject_is_ambiguous(&self, subject: Option<&str>) -> bool {
        subject
            .map(canonical_slot_part)
            .is_some_and(|key| self.ambiguous_aliases.contains(&key))
    }

    pub(super) fn slot_id(
        &self,
        subject_entity_id: Option<&str>,
        subject_key: &str,
        predicate_key: &str,
    ) -> Option<MemoryId> {
        let mut subject_identities = subject_entity_id
            .into_iter()
            .chain(std::iter::once(subject_key))
            .collect::<Vec<_>>();
        subject_identities.sort_unstable();
        subject_identities.dedup();
        let mut resolved = None;
        for subject_identity in subject_identities {
            let key = (subject_identity.to_string(), predicate_key.to_string());
            if self.ambiguous_slot_aliases.contains(&key) {
                return None;
            }
            if let Some(slot_id) = self.slot_by_alias.get(&key) {
                if resolved
                    .as_ref()
                    .is_some_and(|existing| existing != slot_id)
                {
                    return None;
                }
                resolved = Some(slot_id.clone());
            }
        }
        resolved
    }

    pub(crate) fn slot_is_ambiguous(
        &self,
        subject_entity_id: Option<&str>,
        subject_key: &str,
        predicate_key: &str,
    ) -> bool {
        subject_entity_id
            .into_iter()
            .chain(std::iter::once(subject_key))
            .map(|subject| (subject.to_string(), predicate_key.to_string()))
            .any(|key| self.ambiguous_slot_aliases.contains(&key))
    }
}

impl MemoryStore {
    pub fn canonical_slot_binding_contexts(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CanonicalSlotBindingContext>> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let entities = self.scan_entities(scope, usize::MAX)?;
        let entities_by_id = entities
            .iter()
            .map(|entity| (entity.id.as_str(), entity))
            .collect::<HashMap<_, _>>();
        let mut entity_alias_owners = HashMap::<String, HashSet<MemoryId>>::new();
        for entity in &entities {
            for alias in std::iter::once(entity.canonical_name.as_str())
                .chain(entity.aliases.iter().map(String::as_str))
            {
                let key = canonical_slot_part(alias);
                if !key.is_empty() {
                    entity_alias_owners
                        .entry(key)
                        .or_default()
                        .insert(entity.id.clone());
                }
            }
        }

        let slot_aliases = self.scan_slot_aliases(scope, usize::MAX, at_ms)?;
        let mut slot_alias_owners = HashMap::<(String, String), HashSet<MemoryId>>::new();
        for alias in &slot_aliases {
            slot_alias_owners
                .entry((
                    alias.alias_subject_key.clone(),
                    alias.alias_predicate_key.clone(),
                ))
                .or_default()
                .insert(alias.canonical_slot_id.clone());
        }
        let mut aliases_by_slot = HashMap::<MemoryId, Vec<SlotSurfaceAlias>>::new();
        for alias in slot_aliases {
            let key = (
                alias.alias_subject_key.clone(),
                alias.alias_predicate_key.clone(),
            );
            if slot_alias_owners
                .get(&key)
                .is_some_and(|owners| owners.len() == 1)
            {
                aliases_by_slot
                    .entry(alias.canonical_slot_id)
                    .or_default()
                    .push(SlotSurfaceAlias {
                        subject: alias.alias_subject_key,
                        predicate: alias.alias_predicate_key,
                    });
            }
        }

        let mut states_by_slot = HashMap::<MemoryId, Vec<SlotTemporalState>>::new();
        for state in self.scan_state_records(scope, usize::MAX, at_ms)? {
            let Some(slot_id) = state.slot_id else {
                continue;
            };
            states_by_slot
                .entry(slot_id)
                .or_default()
                .push(SlotTemporalState {
                    state_kind: state.state_kind,
                    state_text: state.state_text,
                    observed_at_ms: state.observed_at_ms,
                    valid_from_ms: state.valid_from_ms,
                    valid_to_ms: state.valid_to_ms,
                });
        }
        for states in states_by_slot.values_mut() {
            states.sort_by(|a, b| {
                b.observed_at_ms
                    .cmp(&a.observed_at_ms)
                    .then_with(|| a.state_kind.as_str().cmp(b.state_kind.as_str()))
                    .then_with(|| a.state_text.cmp(&b.state_text))
            });
            states.dedup_by(|a, b| {
                a.state_kind == b.state_kind
                    && a.state_text == b.state_text
                    && a.valid_from_ms == b.valid_from_ms
                    && a.valid_to_ms == b.valid_to_ms
            });
            states.truncate(8);
        }

        let mut trigger_ids = HashMap::<MemoryId, BTreeSet<MemoryId>>::new();
        let mut target_ids = HashMap::<MemoryId, BTreeSet<MemoryId>>::new();
        let rules = self.scan_rules(scope, usize::MAX, at_ms)?;
        for rule in &rules {
            let (Some(trigger_slot_id), Some(target_slot_id)) =
                (rule.trigger_slot_id.as_ref(), rule.target_slot_id.as_ref())
            else {
                continue;
            };
            trigger_ids
                .entry(target_slot_id.clone())
                .or_default()
                .insert(trigger_slot_id.clone());
            target_ids
                .entry(trigger_slot_id.clone())
                .or_default()
                .insert(target_slot_id.clone());
        }

        let mut contexts = self
            .scan_slots(scope, usize::MAX, at_ms)?
            .into_iter()
            .map(|slot| {
                let entity = slot
                    .subject_entity_id
                    .as_deref()
                    .and_then(|entity_id| entities_by_id.get(entity_id).copied());
                let mut entity_aliases = entity
                    .into_iter()
                    .flat_map(|entity| {
                        std::iter::once(entity.canonical_name.as_str())
                            .chain(entity.aliases.iter().map(String::as_str))
                    })
                    .filter(|alias| {
                        let key = canonical_slot_part(alias);
                        entity_alias_owners
                            .get(&key)
                            .is_some_and(|owners| owners.len() == 1)
                    })
                    .map(str::to_string)
                    .collect::<Vec<_>>();
                entity_aliases.sort();
                entity_aliases.dedup();
                let mut slot_aliases = aliases_by_slot.remove(&slot.slot_key).unwrap_or_default();
                slot_aliases.sort_by(|a, b| {
                    a.subject
                        .cmp(&b.subject)
                        .then_with(|| a.predicate.cmp(&b.predicate))
                });
                slot_aliases.dedup();
                CanonicalSlotBindingContext {
                    slot_id: slot.slot_key.clone(),
                    subject: slot.subject.unwrap_or(slot.subject_key),
                    predicate: slot.predicate.unwrap_or(slot.predicate_key),
                    subject_entity_id: slot.subject_entity_id,
                    entity_type: entity.map(|entity| entity.entity_type.clone()),
                    canonical_entity_name: entity.map(|entity| entity.canonical_name.clone()),
                    entity_aliases,
                    slot_aliases,
                    temporal_state: states_by_slot.remove(&slot.slot_key).unwrap_or_default(),
                    dependency_trigger_slot_ids: trigger_ids
                        .remove(&slot.slot_key)
                        .unwrap_or_default()
                        .into_iter()
                        .collect(),
                    dependency_target_slot_ids: target_ids
                        .remove(&slot.slot_key)
                        .unwrap_or_default()
                        .into_iter()
                        .collect(),
                }
            })
            .collect::<Vec<_>>();
        // Dependency endpoints are part of the memory's schema even before any claim lands on
        // them: a rule that names a trigger or target surface fixes that surface's identity, so
        // later evidence about it must bind there rather than open a new surface.
        let mut known_slot_ids = contexts
            .iter()
            .map(|context| context.slot_id.clone())
            .collect::<HashSet<_>>();
        for rule in &rules {
            let endpoints = [
                (
                    rule.trigger_slot_id.as_ref(),
                    rule.trigger_subject_entity_id.as_ref(),
                    rule.trigger_subject
                        .clone()
                        .unwrap_or_else(|| rule.trigger_subject_key.clone()),
                    rule.trigger_predicate
                        .clone()
                        .unwrap_or_else(|| rule.trigger_predicate_key.clone()),
                ),
                (
                    rule.target_slot_id.as_ref(),
                    rule.target_subject_entity_id.as_ref(),
                    rule.target_subject
                        .clone()
                        .unwrap_or_else(|| rule.target_subject_key.clone()),
                    rule.target_predicate
                        .clone()
                        .unwrap_or_else(|| rule.target_predicate_key.clone()),
                ),
            ];
            for (slot_id, subject_entity_id, subject, predicate) in endpoints {
                let Some(slot_id) = slot_id else {
                    continue;
                };
                if subject.is_empty()
                    || predicate.is_empty()
                    || !known_slot_ids.insert(slot_id.clone())
                {
                    continue;
                }
                let entity = subject_entity_id
                    .and_then(|entity_id| entities_by_id.get(entity_id.as_str()).copied());
                contexts.push(CanonicalSlotBindingContext {
                    slot_id: slot_id.clone(),
                    subject,
                    predicate,
                    subject_entity_id: subject_entity_id.cloned(),
                    entity_type: entity.map(|entity| entity.entity_type.clone()),
                    canonical_entity_name: entity.map(|entity| entity.canonical_name.clone()),
                    entity_aliases: Vec::new(),
                    slot_aliases: Vec::new(),
                    temporal_state: Vec::new(),
                    dependency_trigger_slot_ids: trigger_ids
                        .remove(slot_id)
                        .unwrap_or_default()
                        .into_iter()
                        .collect(),
                    dependency_target_slot_ids: target_ids
                        .remove(slot_id)
                        .unwrap_or_default()
                        .into_iter()
                        .collect(),
                });
            }
        }
        contexts.sort_by(|a, b| a.slot_id.cmp(&b.slot_id));
        contexts.truncate(limit);
        Ok(contexts)
    }
}

impl MemoryStore {
    /// Admits or clears caller-proposed `slot_id` bindings on incoming claims. A binding is kept
    /// only when the bound slot exists and shares the claim's subject identity (entity id, or
    /// canonical subject key); an admitted binding under another predicate surface yields an
    /// evidence-backed slot alias sourced by the claim, so the surface becomes identity now and
    /// for later claims.
    pub(crate) fn admit_bound_claim_slots(
        &self,
        scope: &MemoryScope,
        claims: &mut [ClaimRecord],
    ) -> ZResult<Vec<SlotAliasInput>> {
        let preset = claims
            .iter()
            .filter_map(|claim| claim.slot_id.clone())
            .collect::<HashSet<_>>();
        let proposed_slots = self
            .current_slots_for_slot_keys(scope, &preset)?
            .into_iter()
            .map(|slot| (slot.slot_key.clone(), slot))
            .collect::<HashMap<_, _>>();
        let mut aliases = Vec::new();
        let mut seen = HashSet::new();
        for claim in claims.iter_mut() {
            let (Some(subject), Some(predicate)) = (claim.subject.clone(), claim.predicate.clone())
            else {
                claim.slot_id = None;
                continue;
            };
            let subject_key = canonical_slot_part(&subject);
            let predicate_key = canonical_slot_part(&predicate);
            if subject_key.is_empty() || predicate_key.is_empty() {
                claim.slot_id = None;
                continue;
            }
            let registry = self.canonical_registry_for_names_at(
                scope,
                std::iter::once(subject.as_str()),
                claim.valid_from_ms.or(Some(claim.observed_at_ms)),
            )?;
            let entity = claim
                .subject_entity_id
                .clone()
                .or_else(|| registry.subject_entity_id(Some(&subject)));
            let same_subject = |slot: &CanonicalSlotRecord| match (entity.as_deref(), slot.subject_entity_id.as_deref()) {
                (Some(expected), Some(actual)) => expected == actual,
                _ => {
                    slot.subject_key == subject_key
                        || slot.subject.as_deref().map(canonical_slot_part).as_deref()
                            == Some(subject_key.as_str())
                }
            };
            let own = canonical_slot_id(entity.as_deref(), &subject_key, &predicate_key);
            // Already identity-resolved surfaces need nothing here.
            if registry
                .slot_id(entity.as_deref(), &subject_key, &predicate_key)
                .is_some()
            {
                claim.slot_id = None;
                continue;
            }
            let mut bound: Option<MemoryId> = None;
            if let Some(preset_id) = claim.slot_id.clone() {
                match proposed_slots.get(&preset_id) {
                    Some(slot) if same_subject(slot) => bound = Some(preset_id),
                    _ => {}
                }
            }
            let Some(bound) = bound else {
                claim.slot_id = None;
                continue;
            };
            if bound == own {
                claim.slot_id = None;
                continue;
            }
            claim.slot_id = Some(bound.clone());
            let bound_predicate_key = proposed_slots
                .get(&bound)
                .map(|slot| slot.predicate_key.clone())
                .unwrap_or_default();
            if bound_predicate_key == predicate_key {
                continue;
            }
            if seen.insert((subject_key.clone(), predicate_key.clone(), bound.clone())) {
                aliases.push(SlotAliasInput {
                    id: None,
                    scope: scope.clone(),
                    visibility: claim.visibility,
                    policy_tags: claim.policy_tags.clone(),
                    alias_subject: subject,
                    alias_predicate: predicate,
                    canonical_slot_id: Some(bound),
                    target_claim_id: None,
                    source_claim_ids: vec![claim.id.clone()],
                    valid_from_ms: claim.valid_from_ms.or(Some(claim.observed_at_ms)),
                    valid_to_ms: None,
                });
            }
        }
        Ok(aliases)
    }
}

pub(super) fn canonical_slot_id(
    subject_entity_id: Option<&str>,
    subject_key: &str,
    predicate_key: &str,
) -> MemoryId {
    let subject_part = subject_entity_id.unwrap_or(subject_key);
    format!("slot_{}", stable_hash_hex(&[subject_part, predicate_key]))
}

pub(crate) fn canonicalize_claim(claim: &ClaimRecord, registry: &CanonicalRegistry) -> ClaimRecord {
    let Some(subject) = claim.subject.as_deref() else {
        return claim.clone();
    };
    let Some(predicate) = claim.predicate.as_deref() else {
        return claim.clone();
    };
    let subject_key = canonical_slot_part(subject);
    let predicate_key = canonical_slot_part(predicate);
    let resolved_entity_id = registry.subject_entity_id(Some(subject));
    let subject_entity_id = claim
        .subject_entity_id
        .clone()
        .or_else(|| resolved_entity_id.clone());
    let aliased_slot_id =
        registry.slot_id(subject_entity_id.as_deref(), &subject_key, &predicate_key);
    let alias_resolved = aliased_slot_id.is_some();
    let slot_id = if alias_resolved {
        aliased_slot_id
    } else if claim.subject_entity_id.is_none() && resolved_entity_id.is_some() {
        Some(canonical_slot_id(
            resolved_entity_id.as_deref(),
            &subject_key,
            &predicate_key,
        ))
    } else {
        claim.slot_id.clone().or_else(|| {
            Some(canonical_slot_id(
                subject_entity_id.as_deref(),
                &subject_key,
                &predicate_key,
            ))
        })
    };
    let own_slot_id = canonical_slot_id(subject_entity_id.as_deref(), &subject_key, &predicate_key);
    // An alias-resolved binding is evidence-backed identity; any other preset slot that differs
    // from the claim's own surface slot is a proposed merge and stays a co-current facet.
    let slot_facet = if alias_resolved {
        None
    } else {
        slot_id
            .as_deref()
            .filter(|bound| *bound != own_slot_id)
            .map(|_| own_slot_id)
    };
    let mut out = claim.clone();
    out.subject_entity_id = subject_entity_id;
    out.slot_id = slot_id;
    out.slot_facet = slot_facet;
    out
}

pub(crate) fn canonicalize_rule(rule: &RuleRecord, registry: &CanonicalRegistry) -> RuleRecord {
    let mut out = rule.clone();
    let resolved_trigger_entity_id = registry.subject_entity_id(out.trigger_subject.as_deref());
    let resolved_target_entity_id = registry.subject_entity_id(out.target_subject.as_deref());
    out.trigger_subject_entity_id = out
        .trigger_subject_entity_id
        .clone()
        .or_else(|| resolved_trigger_entity_id.clone());
    out.target_subject_entity_id = out
        .target_subject_entity_id
        .clone()
        .or_else(|| resolved_target_entity_id.clone());
    let aliased_trigger_slot_id = registry.slot_id(
        out.trigger_subject_entity_id.as_deref(),
        &out.trigger_subject_key,
        &out.trigger_predicate_key,
    );
    out.trigger_slot_id = aliased_trigger_slot_id.or_else(|| {
        if rule.trigger_subject_entity_id.is_none() && resolved_trigger_entity_id.is_some() {
            Some(canonical_slot_id(
                out.trigger_subject_entity_id.as_deref(),
                &out.trigger_subject_key,
                &out.trigger_predicate_key,
            ))
        } else {
            out.trigger_slot_id.clone()
        }
    });
    out.trigger_binding_status = if registry.subject_is_ambiguous(out.trigger_subject.as_deref())
        || registry.slot_is_ambiguous(
            out.trigger_subject_entity_id.as_deref(),
            &out.trigger_subject_key,
            &out.trigger_predicate_key,
        ) {
        RuleBindingStatus::Ambiguous
    } else if out.trigger_slot_id.is_some() {
        RuleBindingStatus::Bound
    } else {
        RuleBindingStatus::Pending
    };
    let aliased_target_slot_id = registry.slot_id(
        out.target_subject_entity_id.as_deref(),
        &out.target_subject_key,
        &out.target_predicate_key,
    );
    out.target_slot_id = aliased_target_slot_id.or_else(|| {
        if rule.target_subject_entity_id.is_none() && resolved_target_entity_id.is_some() {
            Some(canonical_slot_id(
                out.target_subject_entity_id.as_deref(),
                &out.target_subject_key,
                &out.target_predicate_key,
            ))
        } else {
            out.target_slot_id.clone()
        }
    });
    out.target_binding_status = if registry.subject_is_ambiguous(out.target_subject.as_deref())
        || registry.slot_is_ambiguous(
            out.target_subject_entity_id.as_deref(),
            &out.target_subject_key,
            &out.target_predicate_key,
        ) {
        RuleBindingStatus::Ambiguous
    } else if out.target_slot_id.is_some()
        || (matches!(out.target_match, RuleTargetMatch::AnyActiveSlotForSubject)
            && out.target_subject_entity_id.is_some())
    {
        RuleBindingStatus::Bound
    } else {
        RuleBindingStatus::Pending
    };
    out
}

pub(crate) fn canonicalize_correction(
    correction: &CorrectionRecord,
    registry: &CanonicalRegistry,
) -> CorrectionRecord {
    let mut out = correction.clone();
    out.target_subject_key = out
        .target_subject_key
        .as_deref()
        .map(canonical_slot_part)
        .filter(|value| !value.is_empty());
    out.target_predicate_key = out
        .target_predicate_key
        .as_deref()
        .map(canonical_slot_part)
        .filter(|value| !value.is_empty());
    out.target_subject_entity_id = out
        .target_subject_entity_id
        .clone()
        .or_else(|| registry.subject_entity_id(out.target_subject_key.as_deref()));
    out.target_slot_id = out.target_slot_id.clone().or_else(|| {
        out.target_subject_key
            .as_deref()
            .zip(out.target_predicate_key.as_deref())
            .and_then(|(subject, predicate)| {
                registry.slot_id(out.target_subject_entity_id.as_deref(), subject, predicate)
            })
    });
    out
}
