use super::*;

impl MemoryStore {
    pub fn resolve_existing_correction_target(
        &self,
        correction: &CorrectionRecord,
    ) -> ZResult<CorrectionRecord> {
        self.resolve_correction_target_with_pending_claims(correction, &[])
    }

    pub fn resolve_correction_target_with_pending_claims(
        &self,
        correction: &CorrectionRecord,
        pending_claims: &[ClaimRecord],
    ) -> ZResult<CorrectionRecord> {
        let pending_claims = pending_claims
            .iter()
            .filter(|claim| claim.scope == correction.scope)
            .collect::<Vec<_>>();
        let registry = self.canonical_registry_for_names_at(
            &correction.scope,
            correction
                .target_subject_key
                .iter()
                .map(String::as_str)
                .chain(
                    pending_claims
                        .iter()
                        .filter_map(|claim| claim.subject.as_deref()),
                ),
            Some(correction.effective_at_ms),
        )?;
        let mut correction = canonicalize_correction(correction, &registry);
        let pending_claims = pending_claims
            .into_iter()
            .map(|claim| canonicalize_claim(claim, &registry))
            .collect::<Vec<_>>();
        if correction.target_type != "claim"
            || !correction.operation.requires_existing_claim_target()
        {
            return Ok(correction);
        }

        let identities = self.scan_slots(&correction.scope, usize::MAX, None)?;
        let identity_by_id = identities
            .iter()
            .map(|slot| (slot.slot_key.as_str(), slot))
            .collect::<HashMap<_, _>>();
        let mut existing_target_claims =
            self.claims_by_ids(&correction.scope, &correction.target_ids)?;
        let requested_target_ids = correction
            .target_ids
            .iter()
            .map(String::as_str)
            .collect::<HashSet<_>>();
        existing_target_claims.extend(
            pending_claims
                .iter()
                .filter(|claim| requested_target_ids.contains(claim.id.as_str()))
                .cloned(),
        );
        let mut existing_target_ids = existing_target_claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        let mut structured_slot_ids = HashSet::<MemoryId>::new();
        let mut claim_slot_ids = existing_target_claims
            .iter()
            .filter_map(|claim| claim.slot_id.clone())
            .collect::<HashSet<_>>();

        if let Some(slot_id) = correction.target_slot_id.as_ref() {
            let claim_confirms_slot = existing_target_claims
                .iter()
                .chain(pending_claims.iter())
                .any(|claim| claim.slot_id.as_ref() == Some(slot_id));
            if !identity_by_id.contains_key(slot_id.as_str()) && !claim_confirms_slot {
                return Err(Status::invalid_argument(
                    "destructive correction target slot does not exist",
                ));
            }
            structured_slot_ids.insert(slot_id.clone());
        }

        if let (Some(subject_key), Some(predicate_key)) = (
            correction.target_subject_key.as_deref(),
            correction.target_predicate_key.as_deref(),
        ) {
            structured_slot_ids.extend(
                identities
                    .iter()
                    .filter(|slot| slot.predicate_key == predicate_key)
                    .filter(|slot| {
                        correction.target_subject_entity_id.as_ref().map_or_else(
                            || slot.subject_key == subject_key,
                            |entity_id| slot.subject_entity_id.as_ref() == Some(entity_id),
                        )
                    })
                    .map(|slot| slot.slot_key.clone()),
            );
            structured_slot_ids.extend(
                pending_claims
                    .iter()
                    .filter(|claim| {
                        correction.target_subject_entity_id.as_ref().map_or_else(
                            || {
                                canonical_slot_part(claim.subject.as_deref().unwrap_or_default())
                                    == subject_key
                            },
                            |entity_id| claim.subject_entity_id.as_ref() == Some(entity_id),
                        )
                    })
                    .filter(|claim| {
                        canonical_slot_part(claim.predicate.as_deref().unwrap_or_default())
                            == predicate_key
                    })
                    .filter_map(|claim| claim.slot_id.clone()),
            );
        }

        if let Some(selector) = correction.target_selector.as_deref() {
            let selector_claims = self
                .scan_claims(&correction.scope, usize::MAX, None)?
                .into_iter()
                .filter(|claim| claim_matches_selector(claim, selector))
                .filter(|claim| correction_applies_to_claim_time(&correction, claim))
                .collect::<Vec<_>>();
            claim_slot_ids.extend(
                selector_claims
                    .iter()
                    .filter_map(|claim| claim.slot_id.clone()),
            );
            existing_target_ids.extend(selector_claims.iter().map(|claim| claim.id.clone()));
            correction.target_ids.extend(
                selector_claims
                    .into_iter()
                    .map(|claim| claim.id)
                    .collect::<Vec<_>>(),
            );
        }

        let candidate_slot_ids = match correction.target_match {
            CorrectionTargetMatch::CanonicalSlot if !structured_slot_ids.is_empty() => {
                structured_slot_ids
            }
            CorrectionTargetMatch::CanonicalSlot => claim_slot_ids,
            CorrectionTargetMatch::ClaimVersions => structured_slot_ids
                .into_iter()
                .chain(claim_slot_ids)
                .collect(),
        };
        if candidate_slot_ids.len() != 1 {
            let message = if candidate_slot_ids.is_empty() {
                "destructive correction requires an existing canonical slot"
            } else {
                "destructive correction target is ambiguous across canonical slots"
            };
            return Err(Status::invalid_argument(message));
        }

        let slot_id = candidate_slot_ids.into_iter().next().expect("one slot");
        correction.target_slot_id = Some(slot_id.clone());
        correction
            .target_ids
            .retain(|claim_id| existing_target_ids.contains(claim_id));
        if let Some(slot) = identity_by_id.get(slot_id.as_str()) {
            correction.target_subject_key = Some(slot.subject_key.clone());
            correction.target_predicate_key = Some(slot.predicate_key.clone());
            correction.target_subject_entity_id = slot.subject_entity_id.clone();
        } else if let Some(claim) = pending_claims
            .iter()
            .find(|claim| claim.slot_id.as_ref() == Some(&slot_id))
        {
            correction.target_subject_key = claim.subject.as_deref().map(canonical_slot_part);
            correction.target_predicate_key = claim.predicate.as_deref().map(canonical_slot_part);
            correction.target_subject_entity_id = claim.subject_entity_id.clone();
        }
        correction.target_ids.sort();
        correction.target_ids.dedup();
        Ok(correction)
    }
}
