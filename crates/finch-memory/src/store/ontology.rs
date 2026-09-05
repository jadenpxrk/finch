use super::*;

const ONTOLOGY_OUTPUT_FIELDS: &[&str] = &[
    "id",
    "space_id",
    "tenant_id",
    "user_id",
    "agent_id",
    "project_id",
    "thread_id",
    "visibility",
    "policy_tags_json",
    "status",
    "kind",
    "ontology_json",
    "entity_type",
    "predicate_key",
    "count",
    "recorded_at_ms",
];

fn ontology_row_id(scope: &MemoryScope) -> MemoryId {
    format!("ontology_{}", stable_hash_hex(&[&scope_filter(scope)]))
}

fn open_predicate_row_id(scope: &MemoryScope, entity_type: &str, predicate_key: &str) -> MemoryId {
    format!(
        "ontology_open_{}",
        stable_hash_hex(&[&scope_filter(scope), entity_type, predicate_key])
    )
}

impl MemoryStore {
    fn ontology_docs(&self, scope: &MemoryScope, kind: &str) -> ZResult<Vec<Arc<Doc>>> {
        let filter = format!(
            "{} AND status = 'active' AND kind = '{}'",
            scope_filter(scope),
            sql_escape(kind)
        );
        let query = VectorQuery::new("", Vec::new(), usize::MAX)
            .with_filter(filter)
            .with_output_fields(
                ONTOLOGY_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut docs = self.ontologies.scan_filter_only(query)?;
        docs.sort_by(|a, b| a.pk.cmp(&b.pk));
        Ok(docs)
    }

    fn ontology_record(&self, scope: &MemoryScope) -> ZResult<Option<OntologyRecord>> {
        let id = ontology_row_id(scope);
        Ok(self
            .ontology_docs(scope, ONTOLOGY_RECORD_KIND)?
            .iter()
            .map(|doc| ontology_from_doc(doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .find(|record| record.id == id && record.scope.matches_filter(scope)))
    }

    /// The schema registry installed for `scope`, or `None` when no ontology is installed. Every
    /// ontology hook is a no-op on `None`, so untyped stores behave exactly as before.
    pub fn ontology(&self, scope: &MemoryScope) -> ZResult<Option<Ontology>> {
        Ok(self.ontology_record(scope)?.map(|record| record.ontology))
    }

    pub fn install_ontology(&self, scope: &MemoryScope, ontology: &Ontology) -> ZResult<()> {
        let record = OntologyRecord {
            id: ontology_row_id(scope),
            scope: scope.clone(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            kind: ONTOLOGY_RECORD_KIND.to_string(),
            ontology: ontology.clone(),
            recorded_at_ms: system_time_ms(),
        };
        let doc = ontology_doc(&record).map_err(json_error)?;
        self.capture_state_mutation_docs(
            ONTOLOGY_COLLECTION,
            &self.ontologies,
            std::slice::from_ref(&doc),
        )?;
        upsert_many(&self.ontologies, vec![doc])
    }

    pub fn extend_ontology(
        &self,
        scope: &MemoryScope,
        entity_types: Vec<EntityTypeDef>,
        structural_rules: Vec<StructuralRuleDef>,
    ) -> ZResult<Ontology> {
        let mut ontology = self.ontology(scope)?.unwrap_or_default();
        ontology.merge(entity_types, structural_rules);
        self.install_ontology(scope, &ontology)?;
        Ok(ontology)
    }

    pub fn resolve_predicate(
        &self,
        scope: &MemoryScope,
        entity_type: &str,
        surface: &str,
    ) -> ZResult<Option<(String, OntologyValueType)>> {
        Ok(self
            .ontology(scope)?
            .and_then(|ontology| ontology.resolve_predicate(entity_type, surface)))
    }

    /// Counts a predicate the schema does not know. Returns true when this sighting promoted it
    /// into the entity type, so the caller can resolve it again.
    pub fn note_open_predicate(
        &self,
        scope: &MemoryScope,
        entity_type: &str,
        surface: &str,
    ) -> ZResult<bool> {
        let Some(mut ontology) = self.ontology(scope)? else {
            return Ok(false);
        };
        let Some(type_name) = ontology
            .entity_type(entity_type)
            .map(|definition| definition.name.clone())
        else {
            return Ok(false);
        };
        let predicate_key = canonical_slot_part(surface);
        if predicate_key.is_empty() {
            return Ok(false);
        }
        let type_key = canonical_slot_part(&type_name);
        let id = open_predicate_row_id(scope, &type_key, &predicate_key);
        let existing = self
            .ontologies
            .fetch(vec![id.clone()])?
            .get(&id)
            .map(|doc| open_predicate_from_doc(doc))
            .transpose()?;
        let count = existing.map_or(1, |record| record.count.saturating_add(1));
        let record = OpenPredicateRecord {
            id,
            scope: scope.clone(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            kind: OPEN_PREDICATE_RECORD_KIND.to_string(),
            entity_type: type_key,
            predicate_key: predicate_key.clone(),
            count,
            recorded_at_ms: system_time_ms(),
        };
        let doc = open_predicate_doc(&record).map_err(json_error)?;
        self.capture_state_mutation_docs(
            ONTOLOGY_COLLECTION,
            &self.ontologies,
            std::slice::from_ref(&doc),
        )?;
        upsert_many(&self.ontologies, vec![doc])?;
        if count < ontology.promote_open_after {
            return Ok(false);
        }
        ontology.merge(
            vec![EntityTypeDef {
                name: type_name,
                predicates: vec![PredicateDef {
                    name: predicate_key,
                    value_type: OntologyValueType::Scalar,
                    aliases: Vec::new(),
                }],
            }],
            Vec::new(),
        );
        self.install_ontology(scope, &ontology)?;
        Ok(true)
    }

    pub fn structural_rules_triggered_by(
        &self,
        scope: &MemoryScope,
        entity_type: &str,
        predicate: &str,
    ) -> ZResult<Vec<StructuralRuleDef>> {
        Ok(self.ontology(scope)?.map_or_else(Vec::new, |ontology| {
            ontology.structural_rules_triggered_by(entity_type, predicate)
        }))
    }

    /// The subject's ontology type: its entity record's type when the entity is known, otherwise
    /// the type the extractor asserted (`fallback`), so a subject with no entity record yet still
    /// gets its predicates canonicalized.
    fn entity_type_for_subject(
        &self,
        scope: &MemoryScope,
        subject_entity_id: Option<&str>,
        subject: Option<&str>,
        fallback: Option<&str>,
        at_ms: Option<i64>,
    ) -> ZResult<Option<String>> {
        let entity_id = match subject_entity_id {
            Some(entity_id) => Some(entity_id.to_string()),
            None => match subject {
                Some(subject) => {
                    let registry = self.canonical_registry_for_names_at(
                        scope,
                        std::iter::once(subject),
                        at_ms,
                    )?;
                    registry.subject_entity_id(Some(subject))
                }
                None => None,
            },
        };
        if let Some(entity_id) = entity_id {
            if let Some(entity) = self
                .entities_by_ids(scope, std::slice::from_ref(&entity_id))?
                .into_iter()
                .next()
            {
                return Ok(Some(entity.entity_type));
            }
        }
        Ok(fallback
            .filter(|value| !value.trim().is_empty())
            .map(str::to_string))
    }

    /// Rewrites a claim's predicate surface to the schema's canonical predicate. Unresolved
    /// predicates are counted as open (and promoted once they recur); the claim itself is never
    /// dropped, only tagged.
    pub(crate) fn apply_ontology_predicate_to_claim(
        &self,
        scope: &MemoryScope,
        claim: &mut ClaimRecord,
    ) -> ZResult<()> {
        let Some(ontology) = self.ontology(scope)? else {
            return Ok(());
        };
        let Some(predicate) = claim.predicate.clone() else {
            return Ok(());
        };
        let at_ms = claim.valid_from_ms.or(Some(claim.observed_at_ms));
        let Some(entity_type) = self.entity_type_for_subject(
            scope,
            claim.subject_entity_id.as_deref(),
            claim.subject.as_deref(),
            claim.subject_entity_type.as_deref(),
            at_ms,
        )?
        else {
            return Ok(());
        };
        if ontology.entity_type(&entity_type).is_none() {
            return Ok(());
        }
        if let Some((name, _)) = ontology.resolve_predicate(&entity_type, &predicate) {
            claim.predicate = Some(name);
            return Ok(());
        }
        if self.note_open_predicate(scope, &entity_type, &predicate)? {
            if let Some((name, _)) = self
                .ontology(scope)?
                .and_then(|ontology| ontology.resolve_predicate(&entity_type, &predicate))
            {
                claim.predicate = Some(name);
                return Ok(());
            }
        }
        if !claim
            .policy_tags
            .iter()
            .any(|tag| tag == ONTOLOGY_OPEN_POLICY_TAG)
        {
            claim.policy_tags.push(ONTOLOGY_OPEN_POLICY_TAG.to_string());
        }
        Ok(())
    }

    /// The same predicate mapping on both rule endpoints, so an aliased dependency binds to the
    /// canonical slot the claims live on.
    pub(crate) fn apply_ontology_predicate_to_rule_input(
        &self,
        input: &mut RuleInput,
    ) -> ZResult<()> {
        let Some(ontology) = self.ontology(&input.scope)? else {
            return Ok(());
        };
        let scope = input.scope.clone();
        let at_ms = input.valid_from_ms;
        for (subject, subject_key, predicate, predicate_key) in [
            (
                input.trigger_subject.clone(),
                input.trigger_subject_key.clone(),
                &mut input.trigger_predicate,
                &mut input.trigger_predicate_key,
            ),
            (
                input.target_subject.clone(),
                input.target_subject_key.clone(),
                &mut input.target_predicate,
                &mut input.target_predicate_key,
            ),
        ] {
            let surface = predicate.clone().unwrap_or_else(|| predicate_key.clone());
            let Some(entity_type) = self.entity_type_for_subject(
                &scope,
                None,
                subject.as_deref().or(Some(subject_key.as_str())),
                None,
                at_ms,
            )?
            else {
                continue;
            };
            if let Some((name, _)) = ontology.resolve_predicate(&entity_type, &surface) {
                *predicate = Some(name.clone());
                *predicate_key = name;
            }
        }
        Ok(())
    }

    /// Schema admission for a rule: an endpoint whose predicate the installed schema does not know
    /// for a typed subject is `Invalid`, so the rule stays recorded but never fires.
    pub(crate) fn apply_ontology_rule_admission(
        &self,
        rule: &mut RuleRecord,
        at_ms: Option<i64>,
    ) -> ZResult<()> {
        let Some(ontology) = self.ontology(&rule.scope)? else {
            return Ok(());
        };
        let scope = rule.scope.clone();
        let mut unbound = false;
        for (entity_id, subject, subject_key, predicate, predicate_key, status) in [
            (
                rule.trigger_subject_entity_id.clone(),
                rule.trigger_subject.clone(),
                rule.trigger_subject_key.clone(),
                rule.trigger_predicate.clone(),
                rule.trigger_predicate_key.clone(),
                &mut rule.trigger_binding_status,
            ),
            (
                rule.target_subject_entity_id.clone(),
                rule.target_subject.clone(),
                rule.target_subject_key.clone(),
                rule.target_predicate.clone(),
                rule.target_predicate_key.clone(),
                &mut rule.target_binding_status,
            ),
        ] {
            let surface = predicate.unwrap_or_else(|| predicate_key.clone());
            let Some(entity_type) = self.entity_type_for_subject(
                &scope,
                entity_id.as_deref(),
                subject.as_deref().or(Some(subject_key.as_str())),
                None,
                at_ms,
            )?
            else {
                continue;
            };
            if ontology.entity_type(&entity_type).is_none() {
                continue;
            }
            if ontology.resolve_predicate(&entity_type, &surface).is_none() {
                *status = RuleBindingStatus::Invalid;
                unbound = true;
            }
        }
        if unbound
            && !rule
                .policy_tags
                .iter()
                .any(|tag| tag == ONTOLOGY_UNBOUND_POLICY_TAG)
        {
            rule.policy_tags
                .push(ONTOLOGY_UNBOUND_POLICY_TAG.to_string());
        }
        Ok(())
    }

    /// Materializes the ontology's structural dependencies for a changed slot as ordinary rule
    /// records, so traces, `rules_for_target_slot`, and packing see them like any stated rule.
    pub(crate) fn materialize_structural_rules_for_trigger(
        &self,
        scope: &MemoryScope,
        ontology: &Ontology,
        trigger: &ClaimRecord,
        at_ms: Option<i64>,
    ) -> ZResult<()> {
        let (Some(trigger_slot_id), Some(trigger_entity_id)) =
            (trigger.slot_id.clone(), trigger.subject_entity_id.clone())
        else {
            return Ok(());
        };
        let Some(trigger_entity) = self
            .entities_by_ids(scope, std::slice::from_ref(&trigger_entity_id))?
            .into_iter()
            .next()
        else {
            return Ok(());
        };
        let predicate_key = canonical_slot_part(trigger.predicate.as_deref().unwrap_or_default());
        let definitions =
            ontology.structural_rules_triggered_by(&trigger_entity.entity_type, &predicate_key);
        if definitions.is_empty() {
            return Ok(());
        }

        let trigger_names = std::iter::once(trigger_entity.canonical_name.as_str())
            .chain(trigger_entity.aliases.iter().map(String::as_str))
            .map(canonical_slot_part)
            .filter(|name| !name.is_empty())
            .collect::<BTreeSet<_>>();
        let entity_types = self
            .scan_entities(scope, usize::MAX)?
            .into_iter()
            .map(|entity| (entity.id, entity.entity_type))
            .collect::<BTreeMap<_, _>>();
        let slots = self.scan_slots(scope, usize::MAX, at_ms)?;

        for definition in definitions {
            let via_key = canonical_slot_part(&definition.via_predicate);
            let target_predicate_key = canonical_slot_part(&definition.target_predicate);
            let target_type_key = canonical_slot_part(&definition.target_type);
            let via_slots = slots
                .iter()
                .filter(|slot| slot.predicate_key == via_key)
                .filter(|slot| {
                    slot.subject_entity_id
                        .as_ref()
                        .and_then(|entity_id| entity_types.get(entity_id))
                        .is_some_and(|entity_type| {
                            canonical_slot_part(entity_type) == target_type_key
                        })
                })
                .collect::<Vec<_>>();
            if via_slots.is_empty() {
                continue;
            }
            let via_slot_ids = via_slots
                .iter()
                .map(|slot| slot.slot_key.clone())
                .collect::<HashSet<_>>();
            // The via slot's *projected* value, so a set predicate contributes every member and a
            // scalar contributes only the value that currently holds.
            let mut names_by_slot = BTreeMap::<MemoryId, BTreeSet<String>>::new();
            for state in self.scan_state_records(scope, usize::MAX, at_ms)? {
                let Some(slot_id) = state.slot_id.clone() else {
                    continue;
                };
                if !via_slot_ids.contains(&slot_id)
                    || !matches!(
                        state.state_kind,
                        StateRecordKind::Current | StateRecordKind::Set | StateRecordKind::Derived
                    )
                {
                    continue;
                }
                let names = names_by_slot.entry(slot_id).or_default();
                for value in state.object_value.iter().chain(state.members.iter()) {
                    let key = canonical_slot_part(value);
                    if !key.is_empty() {
                        names.insert(key);
                    }
                }
            }

            // Sorted slot ids keep rule materialization order (and therefore trace order)
            // independent of scan order.
            let mut candidates = via_slots;
            candidates.sort_by(|a, b| a.slot_key.cmp(&b.slot_key));
            for via_slot in candidates {
                if !names_by_slot
                    .get(&via_slot.slot_key)
                    .is_some_and(|names| names.intersection(&trigger_names).next().is_some())
                {
                    continue;
                }
                let Some(target_slot) = slots.iter().find(|slot| {
                    slot.predicate_key == target_predicate_key
                        && slot.subject_entity_id == via_slot.subject_entity_id
                        && slot.subject_key == via_slot.subject_key
                }) else {
                    continue;
                };
                if target_slot.slot_key == trigger_slot_id {
                    continue;
                }
                self.persist_structural_rule(
                    scope,
                    &definition,
                    trigger,
                    &trigger_entity,
                    &trigger_slot_id,
                    target_slot,
                )?;
            }
        }
        Ok(())
    }

    fn persist_structural_rule(
        &self,
        scope: &MemoryScope,
        definition: &StructuralRuleDef,
        trigger: &ClaimRecord,
        trigger_entity: &EntityRecord,
        trigger_slot_id: &str,
        target_slot: &CanonicalSlotRecord,
    ) -> ZResult<()> {
        let id = format!(
            "rule_struct_{}",
            stable_hash_hex(&[
                &scope_filter(scope),
                trigger_slot_id,
                &target_slot.slot_key,
                definition.action.as_str(),
            ])
        );
        if self.rules.fetch(vec![id.clone()])?.contains_key(&id) {
            return Ok(());
        }
        let record = RuleRecord {
            id,
            scope: scope.clone(),
            status: MemoryStatus::Active,
            visibility: trigger.visibility,
            policy_tags: vec![ONTOLOGY_STRUCTURAL_POLICY_TAG.to_string()],
            trigger_subject_key: canonical_slot_part(&trigger_entity.canonical_name),
            trigger_predicate_key: canonical_slot_part(
                trigger.predicate.as_deref().unwrap_or_default(),
            ),
            target_subject_key: target_slot.subject_key.clone(),
            target_predicate_key: target_slot.predicate_key.clone(),
            trigger_subject_entity_id: Some(trigger_entity.id.clone()),
            target_subject_entity_id: target_slot.subject_entity_id.clone(),
            trigger_slot_id: Some(trigger_slot_id.to_string()),
            target_slot_id: Some(target_slot.slot_key.clone()),
            trigger_binding_status: RuleBindingStatus::Bound,
            target_binding_status: RuleBindingStatus::Bound,
            trigger_subject: Some(trigger_entity.canonical_name.clone()),
            trigger_predicate: trigger.predicate.clone(),
            target_subject: target_slot
                .subject
                .clone()
                .or_else(|| Some(target_slot.subject_key.clone())),
            target_predicate: target_slot
                .predicate
                .clone()
                .or_else(|| Some(target_slot.predicate_key.clone())),
            target_match: RuleTargetMatch::ExactSlot,
            activation: RuleActivation::OnChange,
            action: definition.action,
            value_template: definition.value_template.clone(),
            value: None,
            source_span_ids: trigger.source_span_ids.clone(),
            source_episode_ids: trigger.source_episode_ids.clone(),
            source_sequence_no: trigger.source_sequence_no,
            valid_from_ms: None,
            valid_to_ms: None,
            confidence: trigger.confidence,
        };
        let doc = rule_doc(&record).map_err(json_error)?;
        self.capture_state_mutation_docs(
            RULES_COLLECTION,
            &self.rules,
            std::slice::from_ref(&doc),
        )?;
        upsert_many(&self.rules, vec![doc])
    }
}
