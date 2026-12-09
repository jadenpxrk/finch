use super::*;

impl MemoryStore {
    /// Writes a claim with an optional embedding.
    pub fn append_claim(&self, record: &ClaimRecord, embedding: Option<&[f32]>) -> ZResult<()> {
        self.write_claim(record, embedding).map(drop)
    }

    /// Writes a claim with an optional embedding and returns it as stored.
    fn write_claim(&self, record: &ClaimRecord, embedding: Option<&[f32]>) -> ZResult<ClaimRecord> {
        let explicit_subject_entity = record.subject_entity_id.is_some();
        self.with_state_mutation(&record.scope, false, || {
            if !record.source_span_ids.is_empty() || !record.source_episode_ids.is_empty() {
                self.validate_evidence_references(
                    &record.scope,
                    &record.source_span_ids,
                    &record.source_episode_ids,
                )?;
            }
            let scope = &record.scope;
            let mut record = record.clone();
            record.source_sequence_no =
                self.source_sequence_no_for_episode_ids(scope, &record.source_episode_ids)?;
            let alias_inputs =
                self.admit_bound_claim_slots(scope, std::slice::from_mut(&mut record))?;
            let mut record = self.canonicalize_claim_at_valid_time(scope, record)?;
            let doc = claim_doc(&record, embedding, explicit_subject_entity).map_err(json_error)?;
            insert_many(&self.claims, vec![doc])?;
            if !alias_inputs.is_empty() {
                self.write_claim_slot_aliases(alias_inputs, &record)?;
                record = self.canonicalize_claim_at_valid_time(scope, record)?;
                let doc =
                    claim_doc(&record, embedding, explicit_subject_entity).map_err(json_error)?;
                upsert_many(&self.claims, vec![doc])?;
            }
            let valid_at_ms = record.valid_from_ms.or(Some(record.observed_at_ms));
            let (_, binding_changes) = self.rebind_rules_for_scope(scope, Some(&record))?;
            self.apply_rule_binding_changes(scope, &binding_changes)?;
            let known_ids = BTreeSet::from([record.id.clone()]);
            let applications = self.resolve_rules_for_changed_claims(
                std::slice::from_ref(&record),
                &known_ids,
                MAX_RULE_HOPS,
            )?;
            self.store_and_project_applications(
                scope,
                record.slot_id.as_ref(),
                &applications,
                valid_at_ms,
                &record.id,
            )?;
            let mut written_claims = vec![record.clone()];
            written_claims.extend(
                applications
                    .iter()
                    .map(|application| application.claim.clone()),
            );
            // A stored rule that starts while a written claim holds fires at its start.
            let mut rule_starts = RuleStarts::new();
            self.queue_rule_starts_after_claims(scope, &written_claims, None, &mut rule_starts)?;
            // As in a batch, the claim's end and later corrections of its slot fire as boundaries.
            let slot_ids = record.slot_id.iter().cloned().collect::<BTreeSet<_>>();
            let start = valid_at_ms.unwrap_or(record.observed_at_ms);
            let mut firings = BTreeMap::<Option<i64>, Vec<ClaimRecord>>::new();
            for correction in self.claim_corrections_after(scope, &slot_ids, start)? {
                let at_ms = Some(correction.effective_at_ms);
                if let std::collections::btree_map::Entry::Vacant(entry) = firings.entry(at_ms) {
                    let mut claims =
                        self.scan_current_claims_for_slot_ids(scope, &slot_ids, usize::MAX, at_ms)?;
                    claims.retain(|claim| claim.scope == *scope);
                    entry.insert(claims);
                }
            }
            if let Some(end) = record.valid_to_ms {
                firings.entry(Some(end)).or_default();
            }
            self.store_rule_firings(
                scope,
                record.slot_id.as_ref(),
                firings,
                rule_starts,
                &record.id,
            )?;
            Ok(record)
        })
    }

    fn write_claim_slot_aliases(
        &self,
        alias_inputs: Vec<SlotAliasInput>,
        record: &ClaimRecord,
    ) -> ZResult<()> {
        let recorded_at_ms = system_time_ms();
        let target_slot_ids = record.slot_id.iter().cloned().collect::<BTreeSet<_>>();
        let alias_docs = alias_inputs
            .into_iter()
            .map(|input| {
                let alias =
                    self.build_slot_alias_record(input, recorded_at_ms, &target_slot_ids)?;
                slot_alias_doc(&alias).map_err(json_error)
            })
            .collect::<ZResult<Vec<_>>>()?;
        upsert_many(&self.slot_aliases, alias_docs)
    }

    /// The stored claim corrections that target a claim of `slot_ids` and take effect after
    /// `after_ms`. A write that changes these slots before such a time projects them again then.
    pub(crate) fn claim_corrections_after(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
        after_ms: i64,
    ) -> ZResult<Vec<CorrectionRecord>> {
        let versions = self.scan_claim_versions_for_slot_ids(scope, slot_ids, usize::MAX, None)?;
        let later = format!("status = 'active' AND effective_at_ms > {after_ms}");
        let mut corrections = self.scan_claim_corrections_matching(scope, &versions, &later)?;
        corrections.retain(|correction| {
            versions
                .iter()
                .any(|claim| correction_targets_claim(correction, claim))
        });
        Ok(corrections)
    }

    /// The starts of the claims that `corrections` forget by id and that begin after the
    /// forget. The forget also ends each of these claims at its start.
    pub(crate) fn forgotten_claim_starts_after(
        &self,
        scope: &MemoryScope,
        corrections: &[CorrectionRecord],
    ) -> ZResult<BTreeSet<i64>> {
        let mut starts = BTreeSet::new();
        for forget in corrections.iter().filter(|correction| {
            matches!(correction.operation, CorrectionOperation::Forget)
                && !correction.target_ids.is_empty()
        }) {
            for claim in self.claims_by_ids(scope, &forget.target_ids)? {
                let start = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
                if start > forget.effective_at_ms && correction_targets_claim(forget, &claim) {
                    starts.insert(start);
                }
            }
        }
        Ok(starts)
    }

    /// Stores the claims rule applications derived and projects them, with `anchor_slot_id`,
    /// as one write keyed by `write_key`.
    pub(super) fn store_and_project_applications(
        &self,
        scope: &MemoryScope,
        anchor_slot_id: Option<&MemoryId>,
        applications: &[ResolvedRuleApplication],
        valid_at_ms: Option<i64>,
        write_key: &str,
    ) -> ZResult<()> {
        // A derived id hashes its rule and trigger, so an active stored row is this claim with
        // the embedding a batch write gave it. A retired row becomes active with that embedding.
        let stored = self.claims.fetch(
            applications
                .iter()
                .map(|application| application.claim.id.clone())
                .collect(),
        )?;
        let mut derived_docs = Vec::new();
        for application in applications {
            let stored_row = stored.get(&application.claim.id);
            let stored_status = stored_row
                .and_then(|doc| doc.fields.get("status"))
                .and_then(finch_types::Value::as_str);
            if stored_status == Some(MemoryStatus::Active.as_str()) {
                continue;
            }
            let embedding = stored_row
                .and_then(|doc| doc.fields.get("embedding"))
                .cloned()
                .unwrap_or(finch_types::Value::Null);
            let doc = claim_doc(&application.claim, None, false).map_err(json_error)?;
            derived_docs.push(doc.set("embedding", embedding));
        }
        let retired = self.retire_derivations_of_replaced_triggers(scope, applications)?;
        upsert_many(&self.claims, derived_docs)?;
        let affected_slot_ids = anchor_slot_id
            .into_iter()
            .cloned()
            .chain(
                applications
                    .iter()
                    .map(|application| &application.claim)
                    .chain(&retired)
                    .filter_map(|claim| claim.slot_id.clone()),
            )
            .collect::<BTreeSet<_>>();
        self.project_state_slots(
            scope,
            StateProjectionFrontier {
                slot_ids: &affected_slot_ids,
                claims: None,
                applications,
                valid_at_ms,
                write: ProjectionWrite {
                    time_ms: system_time_ms(),
                    key: write_key,
                },
            },
        )?;
        Ok(())
    }

    /// Makes a claim from the input, checks its evidence, and writes it.
    pub fn add_manual_claim(
        &self,
        input: ManualClaimInput,
        embedding: Option<&[f32]>,
    ) -> ZResult<ClaimRecord> {
        // The write canonicalises the claim, so an entity that the name gives is not explicit.
        self.write_claim(&create_manual_claim(input), embedding)
    }

    pub(crate) fn append_profile(&self, record: &ProfileRecord) -> ZResult<()> {
        insert_one(&self.profiles, profile_doc(record).map_err(json_error)?)
    }

    pub(crate) fn add_profile(&self, input: ProfileInput) -> ZResult<ProfileRecord> {
        let profile = crate::ingest::create_profile(input);
        self.with_write_transaction(&[&profile.scope], || self.append_profile(&profile))?;
        Ok(profile)
    }

    /// Merges into any stored entity with the same id under the mutation lock, so concurrent
    /// additions cannot overwrite each other's provenance.
    pub(crate) fn append_entity(
        &self,
        record: &EntityRecord,
        embedding: Option<&[f32]>,
    ) -> ZResult<EntityRecord> {
        self.with_state_mutation(&record.scope, false, || {
            let mut record = record.clone();
            if let Some(mut existing) = self
                .entities_by_ids(&record.scope, std::slice::from_ref(&record.id))?
                .into_iter()
                .next()
            {
                record.canonical_name = std::mem::take(&mut existing.canonical_name);
                record.absorb_provenance(existing);
            }
            if !record.aliases.is_empty() && record.source_claim_ids.is_empty() {
                return Err(Status::invalid_argument(
                    "entity aliases require source claim evidence",
                ));
            }
            if !record.source_claim_ids.is_empty()
                && !self.validate_claim_references(
                    &record.scope,
                    &record.source_claim_ids,
                    &BTreeSet::new(),
                )?
            {
                return Err(Status::invalid_argument(
                    "entity source claims must exist in the entity scope",
                ));
            }
            self.ensure_entity_ids_owned_by_scope(std::slice::from_ref(&record))?;
            // Moving the entity's claims also rebinds the rules, so the changes count from here.
            let rules_before = self.rules_by_id(&record.scope)?;
            let entity_docs = vec![entity_doc(&record, embedding).map_err(json_error)?];
            upsert_many(&self.entities, entity_docs)?;
            let transaction_time_ms = system_time_ms();
            let moves =
                self.upsert_entity_aliases(std::slice::from_ref(&record), transaction_time_ms)?;
            self.project_entity_write(&record, &moves, &rules_before, transaction_time_ms)?;
            Ok(record)
        })
    }

    pub(crate) fn add_entity(
        &self,
        input: EntityInput,
        embedding: Option<&[f32]>,
    ) -> ZResult<EntityRecord> {
        self.append_entity(&create_entity(input), embedding)
    }

    pub(crate) fn append_edge(&self, record: &EdgeRecord) -> ZResult<()> {
        insert_one(&self.edges, edge_doc(record).map_err(json_error)?)
    }

    pub(crate) fn add_edge(&self, input: EdgeInput) -> ZResult<EdgeRecord> {
        let edge = create_edge(input);
        self.with_write_transaction(&[&edge.scope], || self.append_edge(&edge))?;
        Ok(edge)
    }
}
