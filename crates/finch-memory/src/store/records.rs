use super::*;

impl MemoryStore {
    pub fn append_claim(&self, record: &ClaimRecord, embedding: Option<&[f32]>) -> ZResult<()> {
        let _mutation_guard = self.lock_state_mutation()?;
        #[cfg(not(test))]
        if !record.source_span_ids.is_empty() || !record.source_episode_ids.is_empty() {
            self.validate_evidence_references(
                &record.scope,
                &record.source_span_ids,
                &record.source_episode_ids,
            )?;
        }
        let mut record = record.clone();
        record.source_sequence_no =
            self.source_sequence_no_for_episode_ids(&record.scope, &record.source_episode_ids)?;
        let record_scope = record.scope.clone();
        self.apply_ontology_predicate_to_claim(&record_scope, &mut record)?;
        let alias_inputs =
            self.admit_bound_claim_slots(&record_scope, std::slice::from_mut(&mut record))?;
        let registry = self.canonical_registry_for_names_at(
            &record.scope,
            record.subject.iter().map(String::as_str),
            record.valid_from_ms.or(Some(record.observed_at_ms)),
        )?;
        let mut record = canonicalize_claim(&record, &registry);
        insert_one(
            &self.claims,
            claim_doc(&record, embedding).map_err(json_error)?,
        )?;
        if !alias_inputs.is_empty() {
            let recorded_at_ms = system_time_ms();
            let target_slot_ids = record.slot_id.iter().cloned().collect::<HashSet<_>>();
            let alias_records = alias_inputs
                .into_iter()
                .map(|input| self.build_slot_alias_record(input, recorded_at_ms, &target_slot_ids))
                .collect::<ZResult<Vec<_>>>()?;
            upsert_many(
                &self.slot_aliases,
                alias_records
                    .iter()
                    .map(|alias| slot_alias_doc(alias).map_err(json_error))
                    .collect::<ZResult<Vec<_>>>()?,
            )?;
            let registry = self.canonical_registry_for_names_at(
                &record.scope,
                record.subject.iter().map(String::as_str),
                record.valid_from_ms.or(Some(record.observed_at_ms)),
            )?;
            record = canonicalize_claim(&record, &registry);
            upsert_many(
                &self.claims,
                vec![claim_doc(&record, embedding).map_err(json_error)?],
            )?;
        }
        self.rebind_rules_for_scope(
            &record.scope,
            record.valid_from_ms.or(Some(record.observed_at_ms)),
        )?;
        let known_ids = HashSet::from([record.id.clone()]);
        let applications = self.resolve_rules_for_changed_claims(
            &record.id,
            std::slice::from_ref(&record),
            &known_ids,
            8,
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
            .slot_id
            .iter()
            .cloned()
            .chain(derived.iter().filter_map(|claim| claim.slot_id.clone()))
            .collect::<HashSet<_>>();
        self.refresh_affected_state_projection_at(
            &record.scope,
            &affected_slot_ids,
            record.valid_from_ms.or(Some(record.observed_at_ms)),
            system_time_ms(),
            &applications,
        )?;
        Ok(())
    }

    pub fn add_manual_claim(
        &self,
        input: ManualClaimInput,
        embedding: Option<&[f32]>,
    ) -> ZResult<ClaimRecord> {
        let mut claim = create_manual_claim(input);
        claim.source_sequence_no =
            self.source_sequence_no_for_episode_ids(&claim.scope, &claim.source_episode_ids)?;
        let registry = self.canonical_registry_for_names_at(
            &claim.scope,
            claim.subject.iter().map(String::as_str),
            claim.valid_from_ms.or(Some(claim.observed_at_ms)),
        )?;
        let claim = canonicalize_claim(&claim, &registry);
        self.append_claim(&claim, embedding)?;
        Ok(claim)
    }

    pub fn append_profile(&self, record: &ProfileRecord) -> ZResult<()> {
        insert_one(&self.profiles, profile_doc(record).map_err(json_error)?)
    }

    pub fn add_profile(&self, input: ProfileInput) -> ZResult<ProfileRecord> {
        let profile = crate::ingest::create_profile(input);
        self.append_profile(&profile)?;
        Ok(profile)
    }

    pub fn append_entity(&self, record: &EntityRecord, embedding: Option<&[f32]>) -> ZResult<()> {
        let _mutation_guard = self.lock_state_mutation()?;
        #[cfg(not(test))]
        if !record.aliases.is_empty() && record.source_claim_ids.is_empty() {
            return Err(Status::invalid_argument(
                "entity aliases require source claim evidence",
            ));
        }
        #[cfg(not(test))]
        if !record.source_claim_ids.is_empty()
            && !self.validate_claim_references(
                &record.scope,
                &record.source_claim_ids,
                &HashSet::new(),
            )?
        {
            return Err(Status::invalid_argument(
                "entity source claims must exist in the entity scope",
            ));
        }
        upsert_many(
            &self.entities,
            vec![entity_doc(record, embedding).map_err(json_error)?],
        )?;
        self.upsert_entity_aliases(std::slice::from_ref(record), system_time_ms())?;
        self.rebind_rules_for_scope(&record.scope, None)?;
        self.refresh_state_projection(&record.scope, None)?;
        Ok(())
    }

    pub fn add_entity(
        &self,
        input: EntityInput,
        embedding: Option<&[f32]>,
    ) -> ZResult<EntityRecord> {
        let mut entity = create_entity(input);
        if let Some(existing) = self
            .entities_by_ids(&entity.scope, std::slice::from_ref(&entity.id))?
            .into_iter()
            .next()
        {
            entity.canonical_name = existing.canonical_name.clone();
            entity.aliases.extend(existing.aliases);
            entity.aliases.sort();
            entity.aliases.dedup();
            entity.source_claim_ids.extend(existing.source_claim_ids);
            entity.source_claim_ids.sort();
            entity.source_claim_ids.dedup();
            entity.merge_parent_ids.extend(existing.merge_parent_ids);
            entity.merge_parent_ids.sort();
            entity.merge_parent_ids.dedup();
            entity.confidence = match (entity.confidence, existing.confidence) {
                (Some(left), Some(right)) => Some(left.max(right)),
                (left, right) => left.or(right),
            };
        }
        self.append_entity(&entity, embedding)?;
        Ok(entity)
    }

    pub fn append_edge(&self, record: &EdgeRecord) -> ZResult<()> {
        insert_one(&self.edges, edge_doc(record).map_err(json_error)?)
    }

    pub fn add_edge(&self, input: EdgeInput) -> ZResult<EdgeRecord> {
        let edge = create_edge(input);
        self.append_edge(&edge)?;
        Ok(edge)
    }
}
