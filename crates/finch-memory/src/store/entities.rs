use super::*;

fn directory_entity_id(scope: &MemoryScope, external_source: &str, external_id: &str) -> MemoryId {
    format!(
        "ent_dir_{}",
        stable_hash_hex(&[&scope_filter(scope), external_source, external_id])
    )
}

fn candidate_entity_id(scope: &MemoryScope, entity_type: &str, alias_key: &str) -> MemoryId {
    format!(
        "ent_cand_{}",
        stable_hash_hex(&[&scope_filter(scope), entity_type, alias_key])
    )
}

/// Every canonical alias key an entity owns: its canonical name plus its aliases.
fn entity_alias_keys(entity: &EntityRecord) -> BTreeSet<String> {
    std::iter::once(entity.canonical_name.as_str())
        .chain(entity.aliases.iter().map(String::as_str))
        .map(canonical_slot_part)
        .filter(|key| !key.is_empty())
        .collect()
}

fn sorted_unique(values: impl IntoIterator<Item = String>) -> Vec<String> {
    values
        .into_iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

impl MemoryStore {
    fn stored_embedding(&self, collection: &Collection, id: &str) -> ZResult<Option<Vec<f32>>> {
        Ok(collection
            .fetch(vec![id.to_string()])?
            .get(id)
            .and_then(|doc| match doc.fields.get("embedding") {
                Some(Value::VecF32(values)) => Some(values.clone()),
                _ => None,
            }))
    }

    /// Journaled write of entity rows, preserving any embedding already stored for them.
    fn write_entities(&self, entities: &[EntityRecord]) -> ZResult<()> {
        let docs = entities
            .iter()
            .map(|entity| {
                let embedding = self.stored_embedding(&self.entities, &entity.id)?;
                entity_doc(entity, embedding.as_deref()).map_err(json_error)
            })
            .collect::<ZResult<Vec<_>>>()?;
        self.capture_state_mutation_docs(ENTITIES_COLLECTION, &self.entities, &docs)?;
        upsert_many(&self.entities, docs)
    }

    fn write_entity_aliases(&self, aliases: &[EntityAliasRecord]) -> ZResult<()> {
        let docs = aliases
            .iter()
            .map(entity_alias_doc)
            .collect::<Result<Vec<_>, _>>()
            .map_err(json_error)?;
        self.capture_state_mutation_docs(ENTITY_ALIASES_COLLECTION, &self.entity_aliases, &docs)?;
        upsert_many(&self.entity_aliases, docs)
    }

    /// One entity row by id whatever its status, so a merged-away row is seen rather than
    /// silently recreated.
    fn entity_by_id(&self, id: &MemoryId) -> ZResult<Option<EntityRecord>> {
        self.entities
            .fetch(vec![id.clone()])?
            .get(id)
            .map(|doc| entity_from_doc(doc))
            .transpose()
    }

    /// Installs a directory export as confirmed entities. Idempotent on
    /// `(external_source, external_id)`: a re-seed refreshes name and type and unions aliases.
    pub fn seed_entities(
        &self,
        scope: &MemoryScope,
        inputs: Vec<DirectoryEntityInput>,
    ) -> ZResult<SeedReport> {
        let _mutation_guard = self.lock_state_mutation()?;
        let mut entities: Vec<EntityRecord> = Vec::new();
        for input in inputs {
            if input.external_source.is_empty() || input.external_id.is_empty() {
                return Err(Status::invalid_argument(
                    "directory entities require external_source and external_id",
                ));
            }
            if canonical_slot_part(&input.canonical_name).is_empty() {
                return Err(Status::invalid_argument(
                    "directory entities require a canonical name",
                ));
            }
            let id = directory_entity_id(scope, &input.external_source, &input.external_id);
            let existing = self.entity_by_id(&id)?;
            // The directory row was merged away: its aliases now belong to the merge target, so a
            // re-seed refreshes the target instead of resurrecting a second owner for them.
            if let Some(merged_into) = existing
                .as_ref()
                .and_then(|entity| entity.merged_into_id.clone())
            {
                let Some(mut target) = self.entity_by_id(&merged_into)? else {
                    return Err(Status::invalid_argument(format!(
                        "entity {id} was merged into unknown entity {merged_into}"
                    )));
                };
                target.aliases = sorted_unique(
                    target
                        .aliases
                        .into_iter()
                        .chain(input.aliases)
                        .chain(std::iter::once(input.canonical_name))
                        .filter(|alias| {
                            !canonical_slot_part(alias).is_empty()
                                && canonical_slot_part(alias)
                                    != canonical_slot_part(&target.canonical_name)
                        }),
                );
                target.policy_tags =
                    sorted_unique(target.policy_tags.into_iter().chain(input.policy_tags));
                push_or_union(&mut entities, target);
                continue;
            }
            let aliases = sorted_unique(
                input
                    .aliases
                    .into_iter()
                    .chain(existing.iter().flat_map(|entity| entity.aliases.clone()))
                    .filter(|alias| !canonical_slot_part(alias).is_empty()),
            );
            let policy_tags = sorted_unique(
                input.policy_tags.into_iter().chain(
                    existing
                        .iter()
                        .flat_map(|entity| entity.policy_tags.clone()),
                ),
            );
            push_or_union(
                &mut entities,
                EntityRecord {
                    id,
                    scope: scope.clone(),
                    status: MemoryStatus::Active,
                    visibility: existing
                        .as_ref()
                        .map_or(Visibility::Private, |entity| entity.visibility),
                    policy_tags,
                    entity_type: input.entity_type,
                    canonical_name: input.canonical_name,
                    aliases,
                    source_claim_ids: existing
                        .as_ref()
                        .map_or_else(Vec::new, |entity| entity.source_claim_ids.clone()),
                    merge_parent_ids: existing
                        .as_ref()
                        .map_or_else(Vec::new, |entity| entity.merge_parent_ids.clone()),
                    split_from_id: existing
                        .as_ref()
                        .and_then(|entity| entity.split_from_id.clone()),
                    confidence: existing
                        .as_ref()
                        .and_then(|entity| entity.confidence)
                        .or(Some(1.0)),
                    origin: EntityOrigin::Directory,
                    confirmed: true,
                    external_source: Some(input.external_source),
                    external_id: Some(input.external_id),
                    merged_into_id: None,
                },
            );
        }

        let seeded_ids = entities
            .iter()
            .map(|entity| entity.id.clone())
            .collect::<BTreeSet<_>>();
        let mut owners = BTreeMap::<String, BTreeSet<MemoryId>>::new();
        for entity in self
            .scan_entities(scope, usize::MAX)?
            .iter()
            .filter(|entity| entity.confirmed && !seeded_ids.contains(&entity.id))
            .chain(entities.iter())
        {
            for key in entity_alias_keys(entity) {
                owners.entry(key).or_default().insert(entity.id.clone());
            }
        }
        let mut alias_collisions = Vec::new();
        for entity in &entities {
            for key in entity_alias_keys(entity) {
                for existing_entity_id in owners.get(&key).into_iter().flatten() {
                    if existing_entity_id != &entity.id {
                        alias_collisions.push(EntityAliasCollision {
                            alias_key: key.clone(),
                            entity_id: entity.id.clone(),
                            existing_entity_id: existing_entity_id.clone(),
                        });
                    }
                }
            }
        }

        self.journaled(scope, || {
            self.write_entities(&entities)?;
            self.upsert_entity_aliases(&entities, system_time_ms())
        })?;
        Ok(SeedReport {
            entities,
            alias_collisions,
        })
    }

    /// Every entity that owns any of these alias keys. Entity type is deliberately not a filter:
    /// a surface an entity already owns must resolve to that entity whatever type the caller
    /// guessed this time, or the same surface would end up owned by two ids and fail closed.
    fn entities_for_alias_keys(
        &self,
        scope: &MemoryScope,
        alias_keys: &[String],
    ) -> ZResult<Vec<EntityRecord>> {
        let entity_ids = self
            .entity_aliases_for_keys(scope, alias_keys)?
            .into_iter()
            .filter(|alias| alias_keys.contains(&alias.alias_key))
            .map(|alias| alias.entity_id)
            .collect::<Vec<_>>();
        self.entities_by_ids(scope, &entity_ids)
    }

    /// Resolves a text surface to an entity. Confirmed entities win; an unknown surface becomes a
    /// candidate that never silently merges with a confirmed entity, and a surface owned by more
    /// than one entity fails closed without creating anything.
    pub fn resolve_entity_surface(
        &self,
        scope: &MemoryScope,
        surface: &str,
        entity_type: Option<&str>,
        evidence_claim_ids: &[MemoryId],
        at_ms: Option<i64>,
    ) -> ZResult<EntityResolution> {
        self.resolve_entity(scope, surface, &[], entity_type, evidence_claim_ids, at_ms)
    }

    /// Resolves one entity as a unit: its canonical surface plus every alias the caller believes
    /// it owns. Resolving the surfaces together is what keeps one entity from splitting into one
    /// candidate per surface.
    pub fn resolve_entity(
        &self,
        scope: &MemoryScope,
        canonical_name: &str,
        aliases: &[String],
        entity_type: Option<&str>,
        evidence_claim_ids: &[MemoryId],
        at_ms: Option<i64>,
    ) -> ZResult<EntityResolution> {
        let _mutation_guard = self.lock_state_mutation()?;
        let surfaces = sorted_unique(
            std::iter::once(canonical_name.to_string())
                .chain(aliases.iter().cloned())
                .filter(|surface| !canonical_slot_part(surface).is_empty()),
        );
        let alias_key = canonical_slot_part(canonical_name);
        if alias_key.is_empty() || surfaces.is_empty() {
            return Err(Status::invalid_argument(
                "entity surfaces must be non-empty",
            ));
        }
        let alias_keys = sorted_unique(surfaces.iter().map(|surface| canonical_slot_part(surface)));
        let matches = self.entities_for_alias_keys(scope, &alias_keys)?;
        let (confirmed, candidates): (Vec<_>, Vec<_>) =
            matches.into_iter().partition(|entity| entity.confirmed);
        let recorded_at_ms = at_ms.unwrap_or_else(system_time_ms);

        if confirmed.len() > 1 {
            return Ok(EntityResolution::Ambiguous(
                confirmed.into_iter().map(|entity| entity.id).collect(),
            ));
        }
        if let Some(entity) = confirmed.into_iter().next() {
            return Ok(EntityResolution::Confirmed(entity));
        }
        if candidates.len() > 1 {
            return Ok(EntityResolution::Ambiguous(
                candidates.into_iter().map(|entity| entity.id).collect(),
            ));
        }
        if let Some(mut candidate) = candidates.into_iter().next() {
            let evidence = sorted_unique(
                candidate
                    .source_claim_ids
                    .iter()
                    .chain(evidence_claim_ids.iter())
                    .cloned(),
            );
            let owned = sorted_unique(
                candidate
                    .aliases
                    .iter()
                    .cloned()
                    .chain(surfaces.iter().cloned())
                    .filter(|alias| {
                        canonical_slot_part(alias) != canonical_slot_part(&candidate.canonical_name)
                    }),
            );
            if evidence != candidate.source_claim_ids || owned != candidate.aliases {
                candidate.source_claim_ids = evidence;
                candidate.aliases = owned;
                self.journaled(scope, || {
                    self.write_entities(std::slice::from_ref(&candidate))?;
                    self.upsert_entity_aliases(std::slice::from_ref(&candidate), recorded_at_ms)
                })?;
            }
            return Ok(EntityResolution::Candidate(candidate));
        }

        let candidate = EntityRecord {
            id: candidate_entity_id(scope, entity_type.unwrap_or_default(), &alias_key),
            scope: scope.clone(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            entity_type: entity_type.unwrap_or("unknown").to_string(),
            canonical_name: canonical_name.to_string(),
            aliases: surfaces,
            source_claim_ids: sorted_unique(evidence_claim_ids.iter().cloned()),
            merge_parent_ids: Vec::new(),
            split_from_id: None,
            confidence: None,
            origin: EntityOrigin::Extracted,
            confirmed: false,
            external_source: None,
            external_id: None,
            merged_into_id: None,
        };
        self.journaled(scope, || {
            self.write_entities(std::slice::from_ref(&candidate))?;
            self.upsert_entity_aliases(std::slice::from_ref(&candidate), recorded_at_ms)
        })?;
        Ok(EntityResolution::Candidate(candidate))
    }

    /// Re-derives entity binding and slot identity for stored claims whose subjects the entity
    /// registry only learned about after the claims landed.
    pub fn rebind_claim_entities(
        &self,
        scope: &MemoryScope,
        claim_ids: &[MemoryId],
    ) -> ZResult<usize> {
        if claim_ids.is_empty() {
            return Ok(0);
        }
        let _mutation_guard = self.lock_state_mutation()?;
        let claims = self.claims_by_ids(scope, claim_ids)?;
        if claims.is_empty() {
            return Ok(0);
        }
        self.journaled(scope, || {
            let mut docs = Vec::with_capacity(claims.len());
            let mut rebound = 0;
            for claim in &claims {
                let registry = self.canonical_registry_for_names_at(
                    scope,
                    claim.subject.as_deref().into_iter(),
                    claim.valid_from_ms.or(Some(claim.observed_at_ms)),
                )?;
                let canonical = canonicalize_claim(claim, &registry);
                if &canonical == claim {
                    continue;
                }
                rebound += 1;
                let embedding = self.stored_embedding(&self.claims, &canonical.id)?;
                docs.push(claim_doc(&canonical, embedding.as_deref()).map_err(json_error)?);
            }
            if docs.is_empty() {
                return Ok(0);
            }
            self.capture_state_mutation_docs(CLAIMS_COLLECTION, &self.claims, &docs)?;
            upsert_many(&self.claims, docs)?;
            self.refresh_state_projection(scope, None)?;
            Ok(rebound)
        })
    }

    /// Unconfirmed entities awaiting a human (or a directory sync) in the inspector.
    pub fn scan_candidates(&self, scope: &MemoryScope, limit: usize) -> ZResult<Vec<EntityRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut candidates = self
            .scan_entities(scope, usize::MAX)?
            .into_iter()
            .filter(|entity| !entity.confirmed)
            .collect::<Vec<_>>();
        candidates.truncate(limit);
        Ok(candidates)
    }

    pub fn confirm_entity(&self, scope: &MemoryScope, id: &MemoryId) -> ZResult<EntityRecord> {
        let _mutation_guard = self.lock_state_mutation()?;
        let mut entity = self
            .entities_by_ids(scope, std::slice::from_ref(id))?
            .into_iter()
            .next()
            .ok_or_else(|| Status::invalid_argument(format!("unknown entity {id}")))?;
        if entity.confirmed {
            return Err(Status::invalid_argument(format!(
                "entity {id} is already confirmed"
            )));
        }
        entity.confirmed = true;
        if !matches!(entity.origin, EntityOrigin::Directory) {
            entity.origin = EntityOrigin::Manual;
        }
        self.journaled(scope, || {
            self.write_entities(std::slice::from_ref(&entity))?;
            self.upsert_entity_aliases(std::slice::from_ref(&entity), system_time_ms())
        })?;
        Ok(entity)
    }

    /// Folds `from` into the confirmed entity `into`: aliases move, `from` is superseded, and every
    /// claim and rule that named `from` is re-bound to `into`'s canonical slots.
    pub fn merge_entities(
        &self,
        scope: &MemoryScope,
        from: &MemoryId,
        into: &MemoryId,
        at_ms: i64,
    ) -> ZResult<MergeReport> {
        let _mutation_guard = self.lock_state_mutation()?;
        self.journaled(scope, || {
            self.merge_entities_inner(scope, from, into, at_ms)
        })
    }

    fn merge_entities_inner(
        &self,
        scope: &MemoryScope,
        from: &MemoryId,
        into: &MemoryId,
        at_ms: i64,
    ) -> ZResult<MergeReport> {
        if from == into {
            return Err(Status::invalid_argument(
                "entity merge source and target must differ",
            ));
        }
        let records = self.entities_by_ids(scope, &[from.clone(), into.clone()])?;
        let from_entity = records
            .iter()
            .find(|entity| &entity.id == from)
            .cloned()
            .ok_or_else(|| Status::invalid_argument(format!("unknown entity {from}")))?;
        let into_entity = records
            .iter()
            .find(|entity| &entity.id == into)
            .cloned()
            .ok_or_else(|| Status::invalid_argument(format!("unknown entity {into}")))?;
        if !into_entity.confirmed {
            return Err(Status::invalid_argument(format!(
                "entity merge target {into} is not confirmed"
            )));
        }

        let into_keys = entity_alias_keys(&into_entity);
        let incoming_keys = entity_alias_keys(&from_entity)
            .into_iter()
            .filter(|key| !into_keys.contains(key))
            .collect::<BTreeSet<_>>();
        for other in self.scan_entities(scope, usize::MAX)? {
            if !other.confirmed || &other.id == from || &other.id == into {
                continue;
            }
            if let Some(key) = entity_alias_keys(&other)
                .into_iter()
                .find(|key| incoming_keys.contains(key))
            {
                return Err(Status::invalid_argument(format!(
                    "entity merge into {into} collides with confirmed entity {} on alias `{key}`",
                    other.id
                )));
            }
        }

        let mut into_updated = into_entity;
        into_updated.aliases = sorted_unique(
            into_updated
                .aliases
                .iter()
                .cloned()
                .chain(from_entity.aliases.iter().cloned())
                .chain(std::iter::once(from_entity.canonical_name.clone()))
                .filter(|alias| {
                    canonical_slot_part(alias) != canonical_slot_part(&into_updated.canonical_name)
                }),
        );
        into_updated.merge_parent_ids = sorted_unique(
            into_updated
                .merge_parent_ids
                .iter()
                .cloned()
                .chain(std::iter::once(from.clone())),
        );
        self.write_entities(std::slice::from_ref(&into_updated))?;
        self.upsert_entity_aliases(std::slice::from_ref(&into_updated), at_ms)?;

        let from_keys = entity_alias_keys(&from_entity)
            .into_iter()
            .collect::<Vec<_>>();
        let superseded = self
            .entity_aliases_for_keys(scope, &from_keys)?
            .into_iter()
            .filter(|alias| &alias.entity_id == from)
            .map(|mut alias| {
                alias.superseded_at_ms = Some(at_ms);
                alias
            })
            .collect::<Vec<_>>();
        self.write_entity_aliases(&superseded)?;

        let mut from_updated = from_entity;
        from_updated.status = MemoryStatus::Superseded;
        from_updated.merged_into_id = Some(into.clone());
        self.write_entities(std::slice::from_ref(&from_updated))?;

        let mut slots_touched = BTreeSet::<MemoryId>::new();
        let mut claims = self
            .scan_claims(scope, usize::MAX, None)?
            .into_iter()
            .filter(|claim| claim.subject_entity_id.as_deref() == Some(from.as_str()))
            .collect::<Vec<_>>();
        claims.sort_by(|a, b| a.id.cmp(&b.id));
        let claims_rebound = claims.len();
        for claim in &mut claims {
            slots_touched.extend(claim.slot_id.clone());
            claim.subject_entity_id = Some(into.clone());
            claim.slot_id = None;
            claim.slot_facet = None;
        }
        self.admit_bound_claim_slots(scope, &mut claims)?;
        let mut claim_docs = Vec::new();
        for claim in &claims {
            let registry = self.canonical_registry_for_names_at(
                scope,
                claim.subject.iter().map(String::as_str),
                claim.valid_from_ms.or(Some(claim.observed_at_ms)),
            )?;
            let rebound = canonicalize_claim(claim, &registry);
            slots_touched.extend(rebound.slot_id.clone());
            let embedding = self.stored_embedding(&self.claims, &rebound.id)?;
            claim_docs.push(claim_doc(&rebound, embedding.as_deref()).map_err(json_error)?);
        }
        self.capture_state_mutation_docs(CLAIMS_COLLECTION, &self.claims, &claim_docs)?;
        upsert_many(&self.claims, claim_docs)?;

        let mut rules = self
            .scan_rules(scope, usize::MAX, None)?
            .into_iter()
            .filter(|rule| {
                rule.trigger_subject_entity_id.as_deref() == Some(from.as_str())
                    || rule.target_subject_entity_id.as_deref() == Some(from.as_str())
            })
            .collect::<Vec<_>>();
        rules.sort_by(|a, b| a.id.cmp(&b.id));
        let rules_rebound = rules.len();
        let mut rule_docs = Vec::new();
        for rule in &mut rules {
            let mut trigger_moved = false;
            let mut target_moved = false;
            if rule.trigger_subject_entity_id.as_deref() == Some(from.as_str()) {
                rule.trigger_subject_entity_id = Some(into.clone());
                slots_touched.extend(rule.trigger_slot_id.take());
                trigger_moved = true;
            }
            if rule.target_subject_entity_id.as_deref() == Some(from.as_str()) {
                rule.target_subject_entity_id = Some(into.clone());
                slots_touched.extend(rule.target_slot_id.take());
                target_moved = true;
            }
            let registry = self.canonical_registry_for_names_at(
                scope,
                [
                    rule.trigger_subject.as_deref(),
                    rule.target_subject.as_deref(),
                ]
                .into_iter()
                .flatten(),
                rule.valid_from_ms,
            )?;
            let mut rebound = canonicalize_rule(rule, &registry);
            // `canonicalize_rule` only re-derives a slot for a rule whose entity id was unset, so
            // an endpoint moved onto `into` has to be re-bound here or it stays Pending forever.
            if trigger_moved && rebound.trigger_slot_id.is_none() {
                rebound.trigger_slot_id = Some(canonical_slot_id(
                    Some(into.as_str()),
                    &rebound.trigger_subject_key,
                    &rebound.trigger_predicate_key,
                ));
                rebound.trigger_binding_status = RuleBindingStatus::Bound;
            }
            if target_moved && rebound.target_slot_id.is_none() {
                rebound.target_slot_id = Some(canonical_slot_id(
                    Some(into.as_str()),
                    &rebound.target_subject_key,
                    &rebound.target_predicate_key,
                ));
                rebound.target_binding_status = RuleBindingStatus::Bound;
            }
            slots_touched.extend(rebound.trigger_slot_id.clone());
            slots_touched.extend(rebound.target_slot_id.clone());
            rule_docs.push(rule_doc(&rebound).map_err(json_error)?);
        }
        self.capture_state_mutation_docs(RULES_COLLECTION, &self.rules, &rule_docs)?;
        upsert_many(&self.rules, rule_docs)?;

        self.refresh_state_projection_at(scope, Some(at_ms), system_time_ms())?;
        Ok(MergeReport {
            from: from.clone(),
            into: into.clone(),
            claims_rebound,
            rules_rebound,
            slots_touched: slots_touched.into_iter().collect(),
        })
    }

    /// Deletes claims (and the spans and projected state only they supported) under the state
    /// mutation lock and journal, so a forget cannot interleave with an in-flight ingest.
    pub fn forget_claims(
        &self,
        scope: &MemoryScope,
        claim_ids: &BTreeSet<MemoryId>,
        span_ids: &BTreeSet<MemoryId>,
        slot_ids: &BTreeSet<MemoryId>,
    ) -> ZResult<usize> {
        let _mutation_guard = self.lock_state_mutation()?;
        self.journaled(scope, || {
            self.forget_claims_inner(scope, claim_ids, span_ids, slot_ids)
        })
    }

    fn forget_claims_inner(
        &self,
        scope: &MemoryScope,
        claim_ids: &BTreeSet<MemoryId>,
        span_ids: &BTreeSet<MemoryId>,
        slot_ids: &BTreeSet<MemoryId>,
    ) -> ZResult<usize> {
        let removed = claim_ids.len();
        let all_claims = self.scan_claims(scope, usize::MAX, None)?;
        // A span still cited by a surviving claim is evidence for it and never removed.
        let surviving_span_ids = all_claims
            .iter()
            .filter(|claim| !claim_ids.contains(&claim.id))
            .flat_map(|claim| claim.source_span_ids.iter().cloned())
            .collect::<BTreeSet<_>>();
        let doomed_span_ids = span_ids
            .iter()
            .cloned()
            .chain(
                all_claims
                    .iter()
                    .filter(|claim| claim_ids.contains(&claim.id))
                    .flat_map(|claim| claim.source_span_ids.iter().cloned()),
            )
            .filter(|span_id| !surviving_span_ids.contains(span_id))
            .collect::<Vec<_>>();

        let state_ids = self
            .scan_state_records(scope, usize::MAX, None)?
            .into_iter()
            .filter(|state| {
                state
                    .slot_id
                    .as_ref()
                    .is_some_and(|slot_id| slot_ids.contains(slot_id))
                    || (!state.claim_ids.is_empty()
                        && state
                            .claim_ids
                            .iter()
                            .all(|claim_id| claim_ids.contains(claim_id)))
            })
            .map(|state| state.id)
            .collect::<Vec<_>>();

        if !claim_ids.is_empty() {
            self.capture_state_mutation_documents(
                CLAIMS_COLLECTION,
                &self.claims,
                claim_ids.iter().cloned(),
            )?;
            self.claims.delete(claim_ids.iter().cloned().collect())?;
        }
        if !doomed_span_ids.is_empty() {
            // The lexical index is keyed on the span, not on the claim: leaving its term rows
            // behind both keeps forgotten text searchable and blocks re-ingesting the same span.
            for span_id in &doomed_span_ids {
                self.terms
                    .delete_by_filter(&format!("span_id = '{span_id}'"))?;
            }
            self.spans.delete(doomed_span_ids)?;
        }
        if !state_ids.is_empty() {
            self.capture_state_mutation_documents(
                STATE_RECORDS_COLLECTION,
                &self.state_records,
                state_ids.iter().cloned(),
            )?;
            self.state_records.delete(state_ids)?;
        }
        self.refresh_state_projection(scope, None)?;
        // After the refresh: the projection rewrites slot identity rows, so a slot forgotten
        // before it runs would come straight back.
        if !slot_ids.is_empty() {
            let alias_ids = self
                .scan_slot_aliases(scope, usize::MAX, None)?
                .into_iter()
                .filter(|alias| slot_ids.contains(&alias.canonical_slot_id))
                .map(|alias| alias.id)
                .collect::<Vec<_>>();
            if !alias_ids.is_empty() {
                self.capture_state_mutation_documents(
                    SLOT_ALIASES_COLLECTION,
                    &self.slot_aliases,
                    alias_ids.iter().cloned(),
                )?;
                self.slot_aliases.delete(alias_ids)?;
            }
            for slot_id in slot_ids {
                self.slots
                    .delete_by_filter(&format!("slot_key = '{slot_id}'"))?;
            }
        }
        Ok(removed)
    }
}

/// Two directory rows can name the same merge target; the second one unions into the first
/// instead of queuing a second write of the same id.
fn push_or_union(entities: &mut Vec<EntityRecord>, entity: EntityRecord) {
    match entities.iter_mut().find(|other| other.id == entity.id) {
        Some(existing) => {
            existing.aliases =
                sorted_unique(existing.aliases.iter().cloned().chain(entity.aliases));
            existing.policy_tags = sorted_unique(
                existing
                    .policy_tags
                    .iter()
                    .cloned()
                    .chain(entity.policy_tags),
            );
        }
        None => entities.push(entity),
    }
}
