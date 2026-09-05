use crate::ingest::create_entity;
use crate::row::{claim_doc, correction_doc, entity_doc, rule_doc, slot_alias_doc};
use crate::store::canonical::{canonicalize_claim, canonicalize_correction};
use crate::store::{insert_many, json_error, upsert_many, MemoryStore};
use crate::{
    ActorKind, ClaimRecord, CompiledMemoryContext, CorrectionRecord, EntityInput, EntityRecord,
    MemoryId, MemoryScope, MemoryStatus, ResolvedRuleApplication, RuleInput, RuleRecord,
    StateReadView, StateRecord,
};
use crate::{
    CLAIMS_COLLECTION, CORRECTIONS_COLLECTION, ENTITIES_COLLECTION, RULES_COLLECTION,
    SLOT_ALIASES_COLLECTION,
};
use finch_types::{Doc, Status, Value, ZResult};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiTemporalQuery {
    pub valid_at_ms: Option<i64>,
    pub transaction_at_ms: Option<i64>,
}

impl BiTemporalQuery {
    pub fn current() -> Self {
        Self::default()
    }

    pub fn valid_at(valid_at_ms: i64) -> Self {
        Self {
            valid_at_ms: Some(valid_at_ms),
            transaction_at_ms: None,
        }
    }

    pub fn as_of(valid_at_ms: i64, transaction_at_ms: i64) -> Self {
        Self {
            valid_at_ms: Some(valid_at_ms),
            transaction_at_ms: Some(transaction_at_ms),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateMutationBatch {
    pub scope: MemoryScope,
    pub transaction_time_ms: i64,
    pub propagation_seed: String,
    pub max_rule_hops: usize,
    pub claims: Vec<ClaimRecord>,
    pub entities: Vec<EntityInput>,
    pub rules: Vec<RuleInput>,
    #[serde(default)]
    pub slot_aliases: Vec<crate::SlotAliasInput>,
    pub corrections: Vec<CorrectionRecord>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateMutationResult {
    pub claims: Vec<ClaimRecord>,
    pub entities: Vec<EntityRecord>,
    pub rules: Vec<RuleRecord>,
    pub slot_aliases: Vec<crate::SlotAliasRecord>,
    pub corrections: Vec<CorrectionRecord>,
    pub derived_claims: Vec<ClaimRecord>,
    pub rule_applications: Vec<ResolvedRuleApplication>,
    pub state_records: Vec<StateRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharedStateEvidenceRole {
    StateBearing,
    AdvisoryOnly,
}

pub fn shared_state_evidence_role(
    actors: impl IntoIterator<Item = ActorKind>,
) -> SharedStateEvidenceRole {
    for actor in actors {
        if !matches!(actor, ActorKind::Assistant) {
            return SharedStateEvidenceRole::StateBearing;
        }
    }
    SharedStateEvidenceRole::AdvisoryOnly
}

/// `asserted_by` marker for state a dependency rule projected instead of evidence asserting it.
pub const DERIVED_STATE_ASSERTED_BY: &str = "extractor_derived";

/// Whether a claim carries directly asserted state rather than rule-derived projection output.
///
/// Derived state restates whatever a rule projected from another slot, so it cannot prove a
/// transition or act as the baseline one is compared against.
pub fn is_direct_state_claim(claim: &ClaimRecord) -> bool {
    claim.asserted_by != DERIVED_STATE_ASSERTED_BY
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerSupportState {
    Supported,
    Unsupported,
    Deleted,
    NoEvidence,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerSupportContract {
    pub state: AnswerSupportState,
    pub source_claim_ids: Vec<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
    #[serde(default)]
    pub slots: Vec<AnswerSlotSupport>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerSlotSupport {
    pub slot_id: MemoryId,
    #[serde(default)]
    pub subject: Option<String>,
    #[serde(default)]
    pub predicate: Option<String>,
    #[serde(default)]
    pub view: StateReadView,
    pub state: AnswerSupportState,
    pub source_claim_ids: Vec<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerDisposition {
    Answer,
    Refuse,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerEvidence {
    pub span_id: MemoryId,
    pub quote: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundedAnswerClaim {
    pub text: String,
    #[serde(default)]
    pub slot_id: Option<MemoryId>,
    pub evidence: Vec<AnswerEvidence>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerEmission {
    pub disposition: AnswerDisposition,
    pub claims: Vec<GroundedAnswerClaim>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedAnswerEmission {
    pub disposition: AnswerDisposition,
    pub claims: Vec<GroundedAnswerClaim>,
    pub source_span_ids: Vec<MemoryId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerClaimDecision {
    Emitted,
    Rejected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerClaimRejectionReason {
    RefusalContainsClaims,
    MissingText,
    MissingEvidence,
    AmbiguousSlot,
    UnknownSlot,
    UnsupportedSlot,
    DeletedSlot,
    NoEvidence,
    EvidenceOutsideSupport,
    EvidenceUnavailable,
    QuoteMismatch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerRefusalReason {
    Requested,
    UnsupportedState,
    DeletedState,
    NoEvidence,
    NoValidClaims,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerClaimValidation {
    pub input_index: usize,
    pub decision: AnswerClaimDecision,
    pub slot_id: Option<MemoryId>,
    pub rejection_reason: Option<AnswerClaimRejectionReason>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundedAnswerResult {
    pub disposition: AnswerDisposition,
    pub claims: Vec<GroundedAnswerClaim>,
    pub source_span_ids: Vec<MemoryId>,
    pub refusal_reason: Option<AnswerRefusalReason>,
    pub claim_validations: Vec<AnswerClaimValidation>,
}

impl Default for AnswerSupportContract {
    fn default() -> Self {
        Self {
            state: AnswerSupportState::NoEvidence,
            source_claim_ids: Vec::new(),
            source_span_ids: Vec::new(),
            slots: Vec::new(),
        }
    }
}

impl AnswerSupportContract {
    pub fn restrict_to_context(
        &self,
        included_slot_ids: &HashSet<MemoryId>,
        included_span_ids: &HashSet<MemoryId>,
    ) -> Self {
        if self.slots.is_empty() {
            let source_span_ids = self
                .source_span_ids
                .iter()
                .filter(|span_id| included_span_ids.contains(*span_id))
                .cloned()
                .collect::<Vec<_>>();
            return Self {
                state: if matches!(self.state, AnswerSupportState::Supported)
                    && source_span_ids.is_empty()
                {
                    AnswerSupportState::NoEvidence
                } else {
                    self.state
                },
                source_claim_ids: self.source_claim_ids.clone(),
                source_span_ids,
                slots: Vec::new(),
            };
        }

        let slots = self
            .slots
            .iter()
            .filter(|slot| included_slot_ids.contains(&slot.slot_id))
            .map(|slot| {
                let source_span_ids = slot
                    .source_span_ids
                    .iter()
                    .filter(|span_id| included_span_ids.contains(*span_id))
                    .cloned()
                    .collect::<Vec<_>>();
                AnswerSlotSupport {
                    slot_id: slot.slot_id.clone(),
                    subject: slot.subject.clone(),
                    predicate: slot.predicate.clone(),
                    view: slot.view,
                    state: if matches!(slot.state, AnswerSupportState::Supported)
                        && source_span_ids.is_empty()
                    {
                        AnswerSupportState::NoEvidence
                    } else {
                        slot.state
                    },
                    source_claim_ids: slot.source_claim_ids.clone(),
                    source_span_ids,
                }
            })
            .collect::<Vec<_>>();
        let mut source_claim_ids = slots
            .iter()
            .flat_map(|slot| slot.source_claim_ids.iter().cloned())
            .collect::<Vec<_>>();
        let mut source_span_ids = slots
            .iter()
            .flat_map(|slot| slot.source_span_ids.iter().cloned())
            .collect::<Vec<_>>();
        source_claim_ids.sort();
        source_claim_ids.dedup();
        source_span_ids.sort();
        source_span_ids.dedup();
        Self {
            state: aggregate_support_state(&slots),
            source_claim_ids,
            source_span_ids,
            slots,
        }
    }
}

pub(crate) fn aggregate_support_state(slots: &[AnswerSlotSupport]) -> AnswerSupportState {
    if slots
        .iter()
        .any(|slot| matches!(slot.state, AnswerSupportState::Deleted))
    {
        AnswerSupportState::Deleted
    } else if slots
        .iter()
        .any(|slot| matches!(slot.state, AnswerSupportState::Unsupported))
    {
        AnswerSupportState::Unsupported
    } else if slots
        .iter()
        .any(|slot| matches!(slot.state, AnswerSupportState::Supported))
    {
        AnswerSupportState::Supported
    } else {
        AnswerSupportState::NoEvidence
    }
}

impl MemoryStore {
    pub fn validate_answer_context(
        &self,
        scope: &MemoryScope,
        context: &CompiledMemoryContext,
        emission: AnswerEmission,
    ) -> ZResult<ValidatedAnswerEmission> {
        let validated = validate_packed_answer_emission(context, emission)?;
        self.validate_scoped_answer_evidence(scope, &validated)?;
        Ok(validated)
    }

    pub fn finalize_answer_context(
        &self,
        scope: &MemoryScope,
        context: &CompiledMemoryContext,
        emission: AnswerEmission,
    ) -> ZResult<GroundedAnswerResult> {
        let included_slot_ids = context
            .included
            .iter()
            .flat_map(|item| item.slot_ids.iter().cloned())
            .collect::<HashSet<_>>();
        let included_span_ids = context
            .included
            .iter()
            .filter(|item| item.kind == "span")
            .map(|item| item.id.clone())
            .collect::<HashSet<_>>();
        let support = context
            .support
            .restrict_to_context(&included_slot_ids, &included_span_ids);
        let requested_span_ids = emission
            .claims
            .iter()
            .flat_map(|claim| claim.evidence.iter())
            .map(|evidence| evidence.span_id.clone())
            .collect::<HashSet<_>>();
        let spans = self.fetch_spans_by_ids(
            scope,
            &requested_span_ids.into_iter().collect::<Vec<_>>(),
            None,
        )?;
        let span_text_by_id = spans
            .into_iter()
            .map(|span| (span.id, span.text))
            .collect::<HashMap<_, _>>();
        Ok(finalize_answer_support(&support, emission, |span_id| {
            span_text_by_id.get(span_id).map(String::as_str)
        }))
    }

    pub fn validate_answer_emission(
        &self,
        scope: &MemoryScope,
        support: &AnswerSupportContract,
        emission: AnswerEmission,
    ) -> ZResult<ValidatedAnswerEmission> {
        let validated = validate_answer_support(support, emission)?;
        self.validate_scoped_answer_evidence(scope, &validated)?;
        Ok(validated)
    }

    fn validate_scoped_answer_evidence(
        &self,
        scope: &MemoryScope,
        emission: &ValidatedAnswerEmission,
    ) -> ZResult<()> {
        if emission.source_span_ids.is_empty() {
            return Ok(());
        }
        let spans = self.fetch_spans_by_ids(scope, &emission.source_span_ids, None)?;
        let spans_by_id = spans
            .into_iter()
            .map(|span| (span.id.clone(), span))
            .collect::<HashMap<_, _>>();
        validate_evidence_quotes(emission, |span_id| {
            spans_by_id.get(span_id).map(|span| span.text.as_str())
        })
    }

    pub fn apply_state_mutation_batch(
        &self,
        batch: StateMutationBatch,
    ) -> ZResult<StateMutationResult> {
        self.apply_state_mutation_batch_with_claim_embeddings(batch, &HashMap::new())
    }

    pub fn apply_state_mutation_batch_with_claim_embeddings(
        &self,
        batch: StateMutationBatch,
        claim_embeddings: &HashMap<MemoryId, Vec<f32>>,
    ) -> ZResult<StateMutationResult> {
        validate_batch_scope(&batch)?;
        #[cfg(not(test))]
        self.validate_batch_evidence(&batch)?;
        self.apply_validated_state_mutation_batch(batch, claim_embeddings)
    }

    fn apply_validated_state_mutation_batch(
        &self,
        mut batch: StateMutationBatch,
        claim_embeddings: &HashMap<MemoryId, Vec<f32>>,
    ) -> ZResult<StateMutationResult> {
        let _mutation_guard = self.lock_state_mutation()?;
        for correction in &mut batch.corrections {
            *correction =
                self.resolve_correction_target_with_pending_claims(correction, &batch.claims)?;
        }
        self.begin_state_mutation_journal(&batch.scope)?;
        match self.apply_state_mutation_batch_inner(batch, claim_embeddings) {
            Ok(result) => {
                self.commit_state_mutation_journal()?;
                Ok(result)
            }
            Err(error) => {
                self.recover_pending_state_mutation()?;
                Err(error)
            }
        }
    }

    pub(crate) fn validate_batch_evidence(&self, batch: &StateMutationBatch) -> ZResult<()> {
        let span_ids = batch
            .claims
            .iter()
            .flat_map(|record| record.source_span_ids.iter())
            .chain(
                batch
                    .rules
                    .iter()
                    .flat_map(|record| record.source_span_ids.iter()),
            )
            .chain(
                batch
                    .corrections
                    .iter()
                    .flat_map(|record| record.source_span_ids.iter()),
            )
            .cloned()
            .collect::<HashSet<_>>();
        let episode_ids = batch
            .claims
            .iter()
            .flat_map(|record| record.source_episode_ids.iter())
            .chain(
                batch
                    .rules
                    .iter()
                    .flat_map(|record| record.source_episode_ids.iter()),
            )
            .chain(
                batch
                    .corrections
                    .iter()
                    .flat_map(|record| record.source_episode_ids.iter()),
            )
            .cloned()
            .collect::<HashSet<_>>();
        if !span_ids.is_empty() || !episode_ids.is_empty() {
            self.validate_evidence_references(
                &batch.scope,
                &span_ids.into_iter().collect::<Vec<_>>(),
                &episode_ids.into_iter().collect::<Vec<_>>(),
            )?;
        }

        let source_claim_ids = batch
            .entities
            .iter()
            .flat_map(|entity| entity.source_claim_ids.iter())
            .chain(
                batch
                    .slot_aliases
                    .iter()
                    .flat_map(|alias| alias.source_claim_ids.iter()),
            )
            .cloned()
            .collect::<HashSet<_>>();
        let incoming_claim_ids = batch
            .claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        if !self.validate_claim_references(
            &batch.scope,
            &source_claim_ids.into_iter().collect::<Vec<_>>(),
            &incoming_claim_ids,
        )? {
            return Err(Status::invalid_argument(
                "state mutation entity provenance claims must exist in the batch scope",
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_evidence_references(
        &self,
        scope: &MemoryScope,
        span_ids: &[MemoryId],
        episode_ids: &[MemoryId],
    ) -> ZResult<()> {
        let span_ids = span_ids.iter().cloned().collect::<HashSet<_>>();
        let episode_ids = episode_ids.iter().cloned().collect::<HashSet<_>>();
        if span_ids.is_empty() || episode_ids.is_empty() {
            return Err(Status::invalid_argument(
                "evidence references require both span and episode ids",
            ));
        }
        let spans =
            self.fetch_spans_by_ids(scope, &span_ids.iter().cloned().collect::<Vec<_>>(), None)?;
        if spans
            .iter()
            .map(|span| span.id.clone())
            .collect::<HashSet<_>>()
            != span_ids
        {
            return Err(Status::invalid_argument(
                "evidence spans must exist in the requested scope",
            ));
        }
        if spans.iter().any(|span| {
            !matches!(span.source_type, crate::SourceType::Episode)
                || !episode_ids.contains(&span.source_id)
        }) {
            return Err(Status::invalid_argument(
                "evidence spans must reference a cited episode",
            ));
        }
        let episode_docs = self
            .episodes
            .fetch(episode_ids.iter().cloned().collect::<Vec<_>>())?;
        let found_episode_ids = episode_docs
            .values()
            .filter(|doc| doc_matches_scope(doc, scope))
            .map(|doc| doc.pk.clone())
            .collect::<HashSet<_>>();
        if found_episode_ids != episode_ids {
            return Err(Status::invalid_argument(
                "evidence episodes must exist in the requested scope",
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_claim_references(
        &self,
        scope: &MemoryScope,
        claim_ids: &[MemoryId],
        additional_valid_ids: &HashSet<MemoryId>,
    ) -> ZResult<bool> {
        let requested = claim_ids.iter().cloned().collect::<HashSet<_>>();
        let mut found = self
            .claims_by_ids(scope, &requested.iter().cloned().collect::<Vec<_>>())?
            .into_iter()
            .map(|claim| claim.id)
            .collect::<HashSet<_>>();
        found.extend(additional_valid_ids.iter().cloned());
        Ok(requested.is_subset(&found))
    }

    pub(crate) fn source_sequence_no_for_episode_ids(
        &self,
        scope: &MemoryScope,
        episode_ids: &[MemoryId],
    ) -> ZResult<Option<i64>> {
        if episode_ids.is_empty() {
            return Ok(None);
        }
        let episode_docs = self.episodes.fetch(episode_ids.to_vec())?;
        Ok(episode_docs
            .values()
            .filter(|doc| doc_matches_scope(doc, scope))
            .filter_map(|doc| doc.fields.get("sequence_no").and_then(Value::as_i64))
            .max())
    }

    fn apply_state_mutation_batch_inner(
        &self,
        batch: StateMutationBatch,
        claim_embeddings: &HashMap<MemoryId, Vec<f32>>,
    ) -> ZResult<StateMutationResult> {
        let mut claim_embeddings = claim_embeddings.clone();
        let mut incoming_entities = Vec::with_capacity(batch.entities.len());
        for mut input in batch.entities {
            let registry = self.canonical_registry_for_names(
                &batch.scope,
                std::iter::once(input.canonical_name.as_str())
                    .chain(input.aliases.iter().map(String::as_str)),
            )?;
            let resolved_ids = std::iter::once(input.canonical_name.as_str())
                .chain(input.aliases.iter().map(String::as_str))
                .filter_map(|name| registry.subject_entity_id(Some(name)))
                .collect::<HashSet<_>>();
            if resolved_ids.len() == 1 {
                input.id = resolved_ids.into_iter().next();
            }
            incoming_entities.push(create_entity(input));
        }
        let candidate_entity_ids = incoming_entities
            .iter()
            .map(|entity| entity.id.clone())
            .collect::<Vec<_>>();
        let mut entities_by_id = self
            .entities_by_ids(&batch.scope, &candidate_entity_ids)?
            .into_iter()
            .map(|entity| (entity.id.clone(), entity))
            .collect::<HashMap<_, _>>();
        let mut entities = Vec::with_capacity(incoming_entities.len());
        for mut entity in incoming_entities {
            if let Some(existing) = entities_by_id.remove(&entity.id) {
                merge_entity_history(&mut entity, existing);
            }
            entities_by_id.insert(entity.id.clone(), entity.clone());
            entities.push(entity);
        }
        let entity_docs = entities
            .iter()
            .map(|entity| entity_doc(entity, None).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        self.capture_state_mutation_docs(ENTITIES_COLLECTION, &self.entities, &entity_docs)?;
        upsert_many(&self.entities, entity_docs)?;
        self.upsert_entity_aliases(&entities, batch.transaction_time_ms)?;

        // A caller-proposed slot binding on a claim is admitted only when the bound slot shares the
        // claim's subject identity; an admitted binding under a different predicate surface is
        // recorded as an evidence-backed slot alias so the surface merges now and in the future.
        let mut incoming_claims = batch.claims;
        // The ontology rewrite has to land before slot admission, or a slot alias keys on the raw
        // predicate surface and the same input lands on a different slot in the next batch.
        for claim in &mut incoming_claims {
            self.apply_ontology_predicate_to_claim(&batch.scope, claim)?;
        }
        let mut alias_inputs = batch.slot_aliases;
        alias_inputs.extend(self.admit_bound_claim_slots(&batch.scope, &mut incoming_claims)?);
        let mut claims = Vec::with_capacity(incoming_claims.len());
        for mut claim in incoming_claims {
            claim.source_sequence_no =
                self.source_sequence_no_for_episode_ids(&batch.scope, &claim.source_episode_ids)?;
            let registry = self.canonical_registry_for_names_at(
                &batch.scope,
                claim.subject.as_deref().into_iter(),
                claim.valid_from_ms.or(Some(claim.observed_at_ms)),
            )?;
            claims.push(canonicalize_claim(&claim, &registry));
        }
        self.extend_claim_embeddings_from_sources(&batch.scope, &claims, &mut claim_embeddings)?;
        let claim_docs = claims
            .iter()
            .map(|claim| {
                claim_doc(claim, claim_embeddings.get(&claim.id).map(Vec::as_slice))
                    .map_err(json_error)
            })
            .collect::<ZResult<Vec<_>>>()?;
        self.capture_state_mutation_docs(CLAIMS_COLLECTION, &self.claims, &claim_docs)?;
        insert_many(&self.claims, claim_docs)?;

        let target_slot_ids = claims
            .iter()
            .filter_map(|claim| claim.slot_id.clone())
            .collect::<HashSet<_>>();
        let mut slot_aliases = Vec::with_capacity(alias_inputs.len());
        for input in alias_inputs {
            slot_aliases.push(self.build_slot_alias_record(
                input,
                batch.transaction_time_ms,
                &target_slot_ids,
            )?);
        }
        let slot_alias_docs = slot_aliases
            .iter()
            .map(slot_alias_doc)
            .collect::<Result<Vec<_>, _>>()
            .map_err(json_error)?;
        self.capture_state_mutation_docs(
            SLOT_ALIASES_COLLECTION,
            &self.slot_aliases,
            &slot_alias_docs,
        )?;
        upsert_many(&self.slot_aliases, slot_alias_docs)?;
        for claim in &mut claims {
            let registry = self.canonical_registry_for_names_at(
                &batch.scope,
                claim.subject.as_deref().into_iter(),
                claim.valid_from_ms.or(Some(claim.observed_at_ms)),
            )?;
            *claim = canonicalize_claim(claim, &registry);
        }
        upsert_many(
            &self.claims,
            claims
                .iter()
                .map(|claim| {
                    claim_doc(claim, claim_embeddings.get(&claim.id).map(Vec::as_slice))
                        .map_err(json_error)
                })
                .collect::<ZResult<Vec<_>>>()?,
        )?;

        let mut rules = Vec::with_capacity(batch.rules.len());
        for input in batch.rules {
            rules.push(self.build_rule_record(input)?);
        }
        let incoming_rule_ids = rules
            .iter()
            .map(|rule| rule.id.clone())
            .collect::<HashSet<_>>();
        let rule_docs = rules
            .iter()
            .map(|rule| rule_doc(rule).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        self.capture_state_mutation_docs(RULES_COLLECTION, &self.rules, &rule_docs)?;
        insert_many(&self.rules, rule_docs)?;
        let rules_before_rebind = self
            .scan_rules(&batch.scope, usize::MAX, None)?
            .into_iter()
            .map(|rule| (rule.id.clone(), rule))
            .collect::<HashMap<_, _>>();
        let rebound_rule_records = self.rebind_rules_for_scope(&batch.scope, None)?;
        let reconciliation_rules = rebound_rule_records
            .iter()
            .filter(|rule| {
                incoming_rule_ids.contains(&rule.id)
                    || rules_before_rebind
                        .get(&rule.id)
                        .is_some_and(|before| rule_binding_changed(before, rule))
            })
            .cloned()
            .collect::<Vec<_>>();
        let rebound_rules = rebound_rule_records
            .into_iter()
            .map(|rule| (rule.id.clone(), rule))
            .collect::<HashMap<_, _>>();
        for rule in &mut rules {
            if let Some(rebound) = rebound_rules.get(&rule.id) {
                *rule = rebound.clone();
            }
        }

        let mut corrections = Vec::with_capacity(batch.corrections.len());
        for correction in &batch.corrections {
            let mut correction = correction.clone();
            correction.source_sequence_no = self
                .source_sequence_no_for_episode_ids(&batch.scope, &correction.source_episode_ids)?;
            let registry = self.canonical_registry_for_names_at(
                &batch.scope,
                correction.target_subject_key.as_deref().into_iter(),
                Some(correction.effective_at_ms),
            )?;
            corrections.push(canonicalize_correction(&correction, &registry));
        }
        let correction_docs = corrections
            .iter()
            .map(|correction| correction_doc(correction).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        self.capture_state_mutation_docs(
            CORRECTIONS_COLLECTION,
            &self.corrections,
            &correction_docs,
        )?;
        insert_many(&self.corrections, correction_docs)?;

        let mut valid_boundaries = claims
            .iter()
            .map(|claim| claim.valid_from_ms.unwrap_or(claim.observed_at_ms))
            .chain(claims.iter().filter_map(|claim| claim.valid_to_ms))
            .chain(
                corrections
                    .iter()
                    .map(|correction| correction.effective_at_ms),
            )
            .chain(
                reconciliation_rules
                    .iter()
                    .filter_map(|rule| rule.valid_from_ms),
            )
            .chain(
                reconciliation_rules
                    .iter()
                    .filter_map(|rule| rule.valid_to_ms),
            )
            .collect::<Vec<_>>();
        let rule_trigger_slot_ids = reconciliation_rules
            .iter()
            .filter_map(|rule| rule.trigger_slot_id.clone())
            .collect::<HashSet<_>>();
        let rule_activation_claims = self.scan_current_claims_for_slot_ids(
            &batch.scope,
            &rule_trigger_slot_ids,
            usize::MAX,
            None,
        )?;
        let mut trigger_slots_by_rule_from = HashMap::<i64, HashSet<MemoryId>>::new();
        for rule in &reconciliation_rules {
            if let (Some(from), Some(slot_id)) = (rule.valid_from_ms, rule.trigger_slot_id.clone()) {
                trigger_slots_by_rule_from
                    .entry(from)
                    .or_default()
                    .insert(slot_id);
            }
        }
        let mut rule_start_trigger_claims = HashMap::<i64, Vec<ClaimRecord>>::new();
        for (from, slot_ids) in &trigger_slots_by_rule_from {
            rule_start_trigger_claims.insert(
                *from,
                self.scan_current_claims_for_slot_ids(
                    &batch.scope,
                    slot_ids,
                    usize::MAX,
                    Some(*from),
                )?,
            );
        }
        valid_boundaries.extend(
            rule_activation_claims
                .iter()
                .map(|claim| claim.valid_from_ms.unwrap_or(claim.observed_at_ms)),
        );
        valid_boundaries.sort_unstable();
        valid_boundaries.dedup();
        let correction_target_ids = corrections
            .iter()
            .flat_map(|correction| correction.target_ids.iter().cloned())
            .collect::<HashSet<_>>();
        let correction_target_claims = self.claims_by_ids(
            &batch.scope,
            &correction_target_ids.iter().cloned().collect::<Vec<_>>(),
        )?;
        let correction_target_slot_ids = corrections
            .iter()
            .filter_map(|correction| correction.target_slot_id.clone())
            .chain(
                correction_target_claims
                    .iter()
                    .filter_map(|claim| claim.slot_id.clone()),
            )
            .collect::<HashSet<_>>();
        let mut changed_claims = Vec::new();
        let mut known_ids = claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        let mut rule_applications = Vec::new();
        let mut applications_by_boundary = HashMap::<i64, Vec<ResolvedRuleApplication>>::new();

        for boundary in &valid_boundaries {
            let mut boundary_claims = claims
                .iter()
                .filter(|claim| claim.valid_from_ms.unwrap_or(claim.observed_at_ms) == *boundary)
                .cloned()
                .collect::<Vec<_>>();
            boundary_claims.extend(
                claims
                    .iter()
                    .filter(|claim| claim.valid_to_ms == Some(*boundary))
                    .map(|claim| {
                        let mut expired = claim.clone();
                        expired.status = MemoryStatus::Expired;
                        expired.observed_at_ms = *boundary;
                        expired.valid_from_ms = Some(*boundary);
                        expired.valid_to_ms = None;
                        expired
                    }),
            );
            boundary_claims.extend(rule_activation_claims.iter().filter_map(|claim| {
                let claim_time = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
                let active_rule = reconciliation_rules.iter().any(|rule| {
                    rule.trigger_slot_id.as_ref() == claim.slot_id.as_ref()
                        && rule.valid_from_ms.map_or(true, |from| from <= *boundary)
                        && rule.valid_to_ms.map_or(true, |to| *boundary < to)
                });
                (claim_time == *boundary && active_rule).then(|| claim.clone())
            }));
            if let Some(current_triggers) = rule_start_trigger_claims.get(boundary) {
                boundary_claims.extend(current_triggers.iter().cloned());
            }

            if corrections
                .iter()
                .any(|correction| correction.effective_at_ms == *boundary)
            {
                boundary_claims.extend(self.scan_current_claims_for_slot_ids(
                    &batch.scope,
                    &correction_target_slot_ids,
                    usize::MAX,
                    Some(*boundary),
                )?);
            }

            dedupe_claim_records(&mut boundary_claims);
            changed_claims.extend(boundary_claims.iter().cloned());
            let mut applications = self.resolve_rules_for_changed_claims_at(
                &format!("{}:{boundary}", batch.propagation_seed),
                &boundary_claims,
                &known_ids,
                batch.max_rule_hops,
                Some(*boundary),
            )?;
            let expiring_trigger_slot_ids = reconciliation_rules
                .iter()
                .filter(|rule| rule.valid_to_ms == Some(*boundary))
                .filter_map(|rule| rule.trigger_slot_id.clone())
                .collect::<HashSet<_>>();
            if !expiring_trigger_slot_ids.is_empty() {
                let before_expiry = boundary.saturating_sub(1);
                let expired_triggers = self
                    .scan_current_claims_for_slot_ids(
                        &batch.scope,
                        &expiring_trigger_slot_ids,
                        usize::MAX,
                        Some(before_expiry),
                    )?
                    .into_iter()
                    .map(|mut claim| {
                        claim.status = MemoryStatus::Expired;
                        claim.observed_at_ms = *boundary;
                        claim.valid_from_ms = Some(*boundary);
                        claim.valid_to_ms = None;
                        claim
                    })
                    .collect::<Vec<_>>();
                applications.extend(self.resolve_rules_for_changed_claims_at(
                    &format!("{}:{boundary}:rule_expiry", batch.propagation_seed),
                    &expired_triggers,
                    &known_ids,
                    batch.max_rule_hops,
                    Some(before_expiry),
                )?);
                let mut seen = HashSet::new();
                applications.retain(|application| seen.insert(application.claim.id.clone()));
            }
            let derived = applications
                .iter()
                .map(|application| application.claim.clone())
                .collect::<Vec<_>>();
            self.extend_claim_embeddings_from_sources(
                &batch.scope,
                &derived,
                &mut claim_embeddings,
            )?;
            let derived_docs = derived
                .iter()
                .map(|claim| {
                    claim_doc(claim, claim_embeddings.get(&claim.id).map(Vec::as_slice))
                        .map_err(json_error)
                })
                .collect::<ZResult<Vec<_>>>()?;
            self.capture_state_mutation_docs(CLAIMS_COLLECTION, &self.claims, &derived_docs)?;
            upsert_many(&self.claims, derived_docs)?;
            known_ids.extend(derived.iter().map(|claim| claim.id.clone()));
            applications_by_boundary.insert(*boundary, applications.clone());
            rule_applications.extend(applications);
        }
        dedupe_claim_records(&mut changed_claims);
        let mut derived_claims = rule_applications
            .iter()
            .map(|application| application.claim.clone())
            .collect::<Vec<_>>();
        dedupe_claim_records(&mut derived_claims);

        let affected_slot_ids = changed_claims
            .iter()
            .chain(derived_claims.iter())
            .filter_map(|claim| claim.slot_id.clone())
            .chain(
                reconciliation_rules
                    .iter()
                    .filter_map(|rule| rule.trigger_slot_id.clone()),
            )
            .chain(
                reconciliation_rules
                    .iter()
                    .filter_map(|rule| rule.target_slot_id.clone()),
            )
            .chain(correction_target_slot_ids)
            .collect::<HashSet<_>>();
        let mut state_records = Vec::new();
        if valid_boundaries.is_empty() {
            state_records.extend(self.refresh_affected_state_projection_at(
                &batch.scope,
                &affected_slot_ids,
                None,
                batch.transaction_time_ms,
                &rule_applications,
            )?);
        } else {
            for boundary in valid_boundaries {
                let boundary_applications = applications_by_boundary
                    .get(&boundary)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                state_records.extend(self.refresh_affected_state_projection_at(
                    &batch.scope,
                    &affected_slot_ids,
                    Some(boundary),
                    batch.transaction_time_ms,
                    boundary_applications,
                )?);
            }
        }

        Ok(StateMutationResult {
            claims,
            entities,
            rules,
            slot_aliases,
            corrections,
            derived_claims,
            rule_applications,
            state_records,
        })
    }

    fn extend_claim_embeddings_from_sources(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        embeddings: &mut HashMap<MemoryId, Vec<f32>>,
    ) -> ZResult<()> {
        let source_span_ids = claims
            .iter()
            .filter(|claim| !embeddings.contains_key(&claim.id))
            .flat_map(|claim| claim.source_span_ids.iter().cloned())
            .collect::<HashSet<_>>();
        if source_span_ids.is_empty() {
            return Ok(());
        }
        let docs = self
            .spans
            .fetch(source_span_ids.into_iter().collect::<Vec<_>>())?;
        let source_embeddings = docs
            .into_iter()
            .filter(|(_, doc)| doc_matches_scope(doc, scope))
            .filter_map(|(span_id, doc)| {
                doc.get_vec_f32("embedding")
                    .filter(|embedding| !embedding.is_empty())
                    .map(|embedding| (span_id, embedding.to_vec()))
            })
            .collect::<HashMap<_, _>>();

        for claim in claims {
            if embeddings.contains_key(&claim.id) {
                continue;
            }
            let vectors = claim
                .source_span_ids
                .iter()
                .filter_map(|span_id| source_embeddings.get(span_id))
                .collect::<Vec<_>>();
            let Some(first) = vectors.first() else {
                continue;
            };
            let mut mean = vec![0.0f32; first.len()];
            let mut count = 0usize;
            for vector in vectors {
                if vector.len() != mean.len() {
                    continue;
                }
                for (sum, value) in mean.iter_mut().zip(vector.iter()) {
                    *sum += value;
                }
                count += 1;
            }
            if count == 0 {
                continue;
            }
            for value in &mut mean {
                *value /= count as f32;
            }
            let norm = mean.iter().map(|value| value * value).sum::<f32>().sqrt();
            if norm > 0.0 {
                for value in &mut mean {
                    *value /= norm;
                }
                embeddings.insert(claim.id.clone(), mean);
            }
        }
        Ok(())
    }
}

pub fn validate_packed_answer_emission(
    context: &CompiledMemoryContext,
    emission: AnswerEmission,
) -> ZResult<ValidatedAnswerEmission> {
    let included_slot_ids = context
        .included
        .iter()
        .flat_map(|item| item.slot_ids.iter().cloned())
        .collect::<HashSet<_>>();
    let evidence_by_id = context
        .included
        .iter()
        .filter(|item| item.kind == "span")
        .filter_map(|item| {
            item.source_text
                .as_deref()
                .map(|text| (item.id.as_str(), text))
        })
        .collect::<HashMap<_, _>>();
    let included_span_ids = evidence_by_id
        .keys()
        .map(|span_id| (*span_id).to_string())
        .collect::<HashSet<_>>();
    let support = context
        .support
        .restrict_to_context(&included_slot_ids, &included_span_ids);
    let validated = validate_answer_support(&support, emission)?;
    validate_evidence_quotes(&validated, |span_id| evidence_by_id.get(span_id).copied())?;
    Ok(validated)
}

fn validate_answer_support(
    support: &AnswerSupportContract,
    emission: AnswerEmission,
) -> ZResult<ValidatedAnswerEmission> {
    if matches!(emission.disposition, AnswerDisposition::Refuse) {
        if !emission.claims.is_empty() {
            return Err(Status::invalid_argument(
                "a structured refusal cannot contain answer claims",
            ));
        }
        return Ok(ValidatedAnswerEmission {
            disposition: AnswerDisposition::Refuse,
            claims: Vec::new(),
            source_span_ids: Vec::new(),
        });
    }
    if support.slots.is_empty() && !matches!(support.state, AnswerSupportState::Supported) {
        return Err(Status::invalid_argument(
            "unsupported, deleted, or absent state requires a structured refusal",
        ));
    }
    if !matches!(emission.disposition, AnswerDisposition::Answer) || emission.claims.is_empty() {
        return Err(Status::invalid_argument(
            "supported state requires at least one grounded answer claim",
        ));
    }

    let slot_support = support
        .slots
        .iter()
        .map(|slot| (slot.slot_id.as_str(), slot))
        .collect::<HashMap<_, _>>();
    let globally_allowed = support
        .source_span_ids
        .iter()
        .cloned()
        .collect::<HashSet<_>>();
    for claim in &emission.claims {
        if support.slots.is_empty() {
            if claim
                .evidence
                .iter()
                .any(|evidence| !globally_allowed.contains(&evidence.span_id))
            {
                return Err(Status::invalid_argument(
                    "answer claims must cite spans from the answer support contract",
                ));
            }
            continue;
        }
        let selected = match claim.slot_id.as_deref() {
            Some(slot_id) => slot_support.get(slot_id).copied(),
            None if support.slots.len() == 1 => support.slots.first(),
            None => None,
        }
        .ok_or_else(|| {
            Status::invalid_argument("answer claims must identify one projected canonical slot")
        })?;
        if !matches!(selected.state, AnswerSupportState::Supported) {
            return Err(Status::invalid_argument(
                "answer claims cannot use an unsupported, deleted, or absent slot",
            ));
        }
        if claim
            .evidence
            .iter()
            .any(|evidence| !selected.source_span_ids.contains(&evidence.span_id))
        {
            return Err(Status::invalid_argument(
                "answer claim evidence is outside its canonical slot support",
            ));
        }
    }
    let requested = emission
        .claims
        .iter()
        .flat_map(|claim| {
            claim
                .evidence
                .iter()
                .map(|evidence| evidence.span_id.clone())
        })
        .collect::<HashSet<_>>();
    if requested.is_empty() {
        return Err(Status::invalid_argument(
            "answer claims must cite spans from the answer support contract",
        ));
    }
    if emission
        .claims
        .iter()
        .any(|claim| claim.text.trim().is_empty() || claim.evidence.is_empty())
    {
        return Err(Status::invalid_argument(
            "every answer claim requires text and source evidence",
        ));
    }

    let mut source_span_ids = requested.into_iter().collect::<Vec<_>>();
    source_span_ids.sort();
    Ok(ValidatedAnswerEmission {
        disposition: AnswerDisposition::Answer,
        claims: emission.claims,
        source_span_ids,
    })
}

fn finalize_answer_support<'a>(
    support: &AnswerSupportContract,
    emission: AnswerEmission,
    mut source_text: impl FnMut(&str) -> Option<&'a str>,
) -> GroundedAnswerResult {
    if matches!(emission.disposition, AnswerDisposition::Refuse) {
        let claim_validations = emission
            .claims
            .iter()
            .enumerate()
            .map(|(input_index, claim)| AnswerClaimValidation {
                input_index,
                decision: AnswerClaimDecision::Rejected,
                slot_id: claim.slot_id.clone(),
                rejection_reason: Some(AnswerClaimRejectionReason::RefusalContainsClaims),
            })
            .collect();
        return GroundedAnswerResult {
            disposition: AnswerDisposition::Refuse,
            claims: Vec::new(),
            source_span_ids: Vec::new(),
            refusal_reason: Some(
                answer_refusal_reason_for_support(support)
                    .unwrap_or(AnswerRefusalReason::Requested),
            ),
            claim_validations,
        };
    }

    let slots_by_id = support
        .slots
        .iter()
        .map(|slot| (slot.slot_id.as_str(), slot))
        .collect::<HashMap<_, _>>();
    let mut emitted_claims = Vec::new();
    let mut claim_validations = Vec::with_capacity(emission.claims.len());

    for (input_index, mut claim) in emission.claims.into_iter().enumerate() {
        let selected_slot = if support.slots.is_empty() {
            None
        } else {
            match claim.slot_id.as_deref() {
                Some(slot_id) => match slots_by_id.get(slot_id).copied() {
                    Some(slot) => Some(slot),
                    None => {
                        claim_validations.push(rejected_claim_validation(
                            input_index,
                            claim.slot_id,
                            AnswerClaimRejectionReason::UnknownSlot,
                        ));
                        continue;
                    }
                },
                None if support.slots.len() == 1 => support.slots.first(),
                None => {
                    claim_validations.push(rejected_claim_validation(
                        input_index,
                        None,
                        AnswerClaimRejectionReason::AmbiguousSlot,
                    ));
                    continue;
                }
            }
        };
        let support_state = selected_slot
            .map(|slot| slot.state)
            .unwrap_or(support.state);
        if let Some(reason) = answer_claim_rejection_for_support_state(support_state) {
            claim_validations.push(rejected_claim_validation(
                input_index,
                selected_slot.map(|slot| slot.slot_id.clone()),
                reason,
            ));
            continue;
        }
        if claim.text.trim().is_empty() {
            claim_validations.push(rejected_claim_validation(
                input_index,
                selected_slot.map(|slot| slot.slot_id.clone()),
                AnswerClaimRejectionReason::MissingText,
            ));
            continue;
        }
        if claim.evidence.is_empty() {
            claim_validations.push(rejected_claim_validation(
                input_index,
                selected_slot.map(|slot| slot.slot_id.clone()),
                AnswerClaimRejectionReason::MissingEvidence,
            ));
            continue;
        }
        let allowed_span_ids = selected_slot
            .map(|slot| slot.source_span_ids.as_slice())
            .unwrap_or(support.source_span_ids.as_slice());
        if claim
            .evidence
            .iter()
            .any(|evidence| !allowed_span_ids.contains(&evidence.span_id))
        {
            claim_validations.push(rejected_claim_validation(
                input_index,
                selected_slot.map(|slot| slot.slot_id.clone()),
                AnswerClaimRejectionReason::EvidenceOutsideSupport,
            ));
            continue;
        }
        let mut evidence_rejection = None;
        for evidence in &claim.evidence {
            let Some(text) = source_text(&evidence.span_id) else {
                evidence_rejection = Some(AnswerClaimRejectionReason::EvidenceUnavailable);
                break;
            };
            if evidence.quote.trim().is_empty() || !text.contains(&evidence.quote) {
                evidence_rejection = Some(AnswerClaimRejectionReason::QuoteMismatch);
                break;
            }
        }
        if let Some(reason) = evidence_rejection {
            claim_validations.push(rejected_claim_validation(
                input_index,
                selected_slot.map(|slot| slot.slot_id.clone()),
                reason,
            ));
            continue;
        }
        if claim.slot_id.is_none() {
            claim.slot_id = selected_slot.map(|slot| slot.slot_id.clone());
        }
        claim_validations.push(AnswerClaimValidation {
            input_index,
            decision: AnswerClaimDecision::Emitted,
            slot_id: claim.slot_id.clone(),
            rejection_reason: None,
        });
        emitted_claims.push(claim);
    }

    if emitted_claims.is_empty() {
        return GroundedAnswerResult {
            disposition: AnswerDisposition::Refuse,
            claims: Vec::new(),
            source_span_ids: Vec::new(),
            refusal_reason: Some(
                answer_refusal_reason_for_support(support)
                    .unwrap_or(AnswerRefusalReason::NoValidClaims),
            ),
            claim_validations,
        };
    }

    let mut source_span_ids = emitted_claims
        .iter()
        .flat_map(|claim| claim.evidence.iter())
        .map(|evidence| evidence.span_id.clone())
        .collect::<Vec<_>>();
    source_span_ids.sort();
    source_span_ids.dedup();
    GroundedAnswerResult {
        disposition: AnswerDisposition::Answer,
        claims: emitted_claims,
        source_span_ids,
        refusal_reason: None,
        claim_validations,
    }
}

fn rejected_claim_validation(
    input_index: usize,
    slot_id: Option<MemoryId>,
    rejection_reason: AnswerClaimRejectionReason,
) -> AnswerClaimValidation {
    AnswerClaimValidation {
        input_index,
        decision: AnswerClaimDecision::Rejected,
        slot_id,
        rejection_reason: Some(rejection_reason),
    }
}

fn answer_claim_rejection_for_support_state(
    state: AnswerSupportState,
) -> Option<AnswerClaimRejectionReason> {
    match state {
        AnswerSupportState::Supported => None,
        AnswerSupportState::Unsupported => Some(AnswerClaimRejectionReason::UnsupportedSlot),
        AnswerSupportState::Deleted => Some(AnswerClaimRejectionReason::DeletedSlot),
        AnswerSupportState::NoEvidence => Some(AnswerClaimRejectionReason::NoEvidence),
    }
}

fn answer_refusal_reason_for_support(
    support: &AnswerSupportContract,
) -> Option<AnswerRefusalReason> {
    let mut states = support
        .slots
        .iter()
        .map(|slot| slot.state)
        .chain(std::iter::once(support.state));
    if states
        .clone()
        .any(|state| matches!(state, AnswerSupportState::Deleted))
    {
        Some(AnswerRefusalReason::DeletedState)
    } else if states
        .clone()
        .any(|state| matches!(state, AnswerSupportState::Unsupported))
    {
        Some(AnswerRefusalReason::UnsupportedState)
    } else if states.any(|state| matches!(state, AnswerSupportState::NoEvidence)) {
        Some(AnswerRefusalReason::NoEvidence)
    } else {
        None
    }
}

fn validate_evidence_quotes<'a>(
    emission: &ValidatedAnswerEmission,
    mut source_text: impl FnMut(&str) -> Option<&'a str>,
) -> ZResult<()> {
    for evidence in emission
        .claims
        .iter()
        .flat_map(|claim| claim.evidence.iter())
    {
        let Some(text) = source_text(&evidence.span_id) else {
            return Err(Status::invalid_argument(
                "answer evidence span is not available in the validated context",
            ));
        };
        if evidence.quote.trim().is_empty() || !text.contains(&evidence.quote) {
            return Err(Status::invalid_argument(
                "answer evidence quote is not present in the cited span",
            ));
        }
    }
    Ok(())
}

fn rule_binding_changed(before: &RuleRecord, after: &RuleRecord) -> bool {
    before.trigger_subject_entity_id != after.trigger_subject_entity_id
        || before.target_subject_entity_id != after.target_subject_entity_id
        || before.trigger_slot_id != after.trigger_slot_id
        || before.target_slot_id != after.target_slot_id
        || before.trigger_binding_status != after.trigger_binding_status
        || before.target_binding_status != after.target_binding_status
}

fn doc_matches_scope(doc: &Doc, scope: &MemoryScope) -> bool {
    let string_field = |name: &str| doc.fields.get(name).and_then(Value::as_str);
    string_field("space_id") == Some(scope.space_id.as_str())
        && string_field("tenant_id") == scope.tenant_id.as_deref()
        && string_field("user_id") == scope.user_id.as_deref()
        && string_field("agent_id") == scope.agent_id.as_deref()
        && string_field("project_id") == scope.project_id.as_deref()
        && string_field("thread_id") == scope.thread_id.as_deref()
}

fn validate_batch_scope(batch: &StateMutationBatch) -> ZResult<()> {
    let wrong_scope = batch
        .claims
        .iter()
        .any(|record| record.scope != batch.scope)
        || batch.rules.iter().any(|record| record.scope != batch.scope)
        || batch
            .slot_aliases
            .iter()
            .any(|record| record.scope != batch.scope)
        || batch
            .entities
            .iter()
            .any(|record| record.scope != batch.scope)
        || batch
            .corrections
            .iter()
            .any(|record| record.scope != batch.scope);
    if wrong_scope {
        return Err(Status::invalid_argument(
            "state mutation batch records must share one scope",
        ));
    }
    if batch
        .claims
        .iter()
        .any(|record| record.source_span_ids.is_empty() || record.source_episode_ids.is_empty())
    {
        return Err(Status::invalid_argument(
            "state mutation claims require source evidence ids",
        ));
    }
    if batch
        .rules
        .iter()
        .any(|record| record.source_span_ids.is_empty() || record.source_episode_ids.is_empty())
    {
        return Err(Status::invalid_argument(
            "state mutation rules require source evidence ids",
        ));
    }
    if batch
        .entities
        .iter()
        .any(|record| record.source_claim_ids.is_empty())
    {
        return Err(Status::invalid_argument(
            "state mutation entities require source claim ids",
        ));
    }
    if batch
        .slot_aliases
        .iter()
        .any(|record| record.source_claim_ids.is_empty())
    {
        return Err(Status::invalid_argument(
            "state mutation slot aliases require source claim ids",
        ));
    }
    if batch
        .corrections
        .iter()
        .any(|record| record.source_span_ids.is_empty() || record.source_episode_ids.is_empty())
    {
        return Err(Status::invalid_argument(
            "state mutation corrections require source evidence ids",
        ));
    }
    Ok(())
}

fn merge_entity_history(entity: &mut EntityRecord, existing: EntityRecord) {
    let incoming_canonical_name = entity.canonical_name.clone();
    entity.canonical_name = existing.canonical_name.clone();
    if crate::canonical_slot_part(&incoming_canonical_name)
        != crate::canonical_slot_part(&entity.canonical_name)
    {
        entity.aliases.push(incoming_canonical_name);
    }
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

fn dedupe_claim_records(claims: &mut Vec<ClaimRecord>) {
    let mut seen = HashSet::new();
    claims.retain(|claim| seen.insert(claim.id.clone()));
}
