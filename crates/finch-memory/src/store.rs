use crate::ingest::{
    chunk_artifact_text, create_edge, create_entity, create_manual_claim, ingest_episode,
    stable_hash_hex, ChunkOptions, EdgeInput, EntityInput, EpisodeInput, IngestedArtifact,
    IngestedEpisode, ManualClaimInput, ProfileInput,
};
use crate::postgres::PgSession;
use crate::retrieval::{
    apply_corrections_to_span_hits_at, hybrid_fuse_rrf, lexical_terms, span_active_at,
    SpanSearchHit,
};
use crate::row::{
    artifact_doc, artifact_from_doc, claim_doc, claim_from_doc, correction_doc,
    correction_from_doc, dependency_trace_doc, dependency_trace_from_doc, edge_doc, edge_from_doc,
    entity_alias_doc, entity_alias_from_doc, entity_doc, entity_from_doc, episode_doc,
    extraction_job_doc, has_explicit_subject_entity, profile_doc, profile_from_doc, rule_doc,
    rule_from_doc, slot_alias_doc, slot_alias_from_doc, slot_doc, slot_from_doc, span_doc,
    span_from_doc, state_record_doc, state_record_from_doc,
};
use crate::schema::{
    active_collection_schemas, ARTIFACTS_COLLECTION, CLAIMS_COLLECTION, CORRECTIONS_COLLECTION,
    DEPENDENCY_TRACES_COLLECTION, EDGES_COLLECTION, ENTITIES_COLLECTION, ENTITY_ALIASES_COLLECTION,
    EPISODES_COLLECTION, EXTRACTION_JOBS_COLLECTION, PROFILES_COLLECTION, RULES_COLLECTION,
    SLOTS_COLLECTION, SLOT_ALIASES_COLLECTION, SPANS_COLLECTION, STATE_RECORDS_COLLECTION,
};
use crate::state::{
    aggregate_support_state, AnswerSlotSupport, AnswerSupportContract, AnswerSupportState,
    BiTemporalQuery,
};
use crate::table::{MemoryTable, ReadCachedTable};
use crate::types::{
    canonical_slot_part, AnswerReadyStateRequest, ArtifactRecord, CanonicalSlot,
    CanonicalSlotBindingContext, CanonicalSlotRecord, ClaimKind, ClaimPolarity, ClaimRecord,
    CorrectionOperation, CorrectionRecord, CorrectionTargetMatch, DependencyTraceRecord,
    EdgeRecord, EntityAliasRecord, EntityRecord, EpisodeRecord, HybridSpanSearch, MemoryId,
    MemoryScope, MemoryStatus, ProfileRecord, RepairableTriggerSlot, ResolvedRuleApplication,
    RuleAction, RuleActivation, RuleBindingStatus, RuleInput, RuleRecord, RuleResolutionOutcome,
    RuleResolutionStatus, RuleTargetMatch, SetStateRecord, SlotAliasInput, SlotAliasRecord,
    SlotCardinality, SlotHistoryRecord, SlotHistoryVersion, SlotSurfaceAlias, SlotTemporalState,
    SpanRecord, StateReadRole, StateReadSelection, StateReadView, StateRecord, StateRecordKind,
    StateRecordScan, Visibility,
};
use finch_types::{CollectionSchema, Doc, HnswIndexParams, Status, VectorQuery, ZResult};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub(crate) mod canonical;
mod corrections;
use corrections::{follow_slot_moves, whole_slot_moves, SlotPlace};
mod erasure;
mod extraction_jobs;
mod graph;
pub(crate) use graph::EntityMoves;
mod hybrid;
mod lifecycle;
mod projection;
mod records;
mod rules;
pub(crate) use rules::{RuleBindingChanges, RuleStarts};
mod search;
pub(crate) mod state_records;
mod timeline;

use erasure::CutEdges;
pub use erasure::ErasureReport;
pub(crate) use extraction_jobs::OPEN_JOBS_INDEX_DDL;
pub use extraction_jobs::{
    ExtractionBacklog, ExtractionFailure, ExtractionJob, ExtractionJobCompletion,
    ExtractionJobStatus, ExtractionLeaseRequest,
};
pub use search::{
    ExpansionQuery, HybridSourceDiverseOptions, HybridSourceDiverseQuery, SourceSearch,
    SourceSpanSelection, SourceTexts, SpanQueryFilter, SpanQueryResult,
};

use canonical::{
    canonical_slot_id, canonicalize_claim, canonicalize_correction, canonicalize_rule,
    entity_names, CanonicalRegistry,
};
use lifecycle::{
    active_correction_filter, apply_corrections_to_claims, claim_facet_lifecycle_key,
    claim_is_newer, claim_matches_selector, claim_slot, claim_slot_lifecycle_key,
    corrected_versions_at, correction_already_projected, correction_applies_to_claim_time,
    correction_targets_claim, insert_scoped_correction, interval_filter_clause, interval_holds_at,
    materialize_rule_application, newest_claim, resolve_current_claims, rule_target_matches_claim,
    rule_trigger_interval, rule_trigger_matches_claim, sort_corrections_by_effect,
    temporal_position_is_after,
};
pub(crate) use lifecycle::{check_correction_id, dedupe_claims_by_id};
pub(crate) use projection::{StateProjectionFrontier, TraceLink};
pub(crate) use state_records::ProjectionWrite;
use state_records::{
    apply_slot_cardinality, assess_state_records, can_promote_to_multi_slot,
    claim_state_record_kind, current_state_query_overlap, dependency_trace_from_application,
    dependency_trace_id, lexical_query_terms, mentioned_entity_ids, merge_slot_identity_records,
    merge_trace_rule_ids, multi_valued_slot_keys, normalized_phrase_present,
    normalized_query_ngrams, prepare_slot_identity_revisions, proof_span_ids_for_claims,
    reconcile_set_states_with_slot_lifecycle, same_instant_predecessors, select_state_records,
    slot_records_from_projection, sorted_unique_ids, start_set_states_after_member_ends,
    state_lexical_fields, state_record_from_claim, state_record_priority, state_record_recorded_at,
    state_record_sets_semantically_equal, state_record_valid_at, state_record_visible_at,
    state_records_from_claims, state_records_semantically_equal, state_records_to_projection,
    state_records_to_slot_histories, support_contract_for_claims, support_state_for_claim_refs,
    system_time_ms, transaction_visible_at, versioned_projection_id, MultiValuedSlotKeys,
    StateSelectionAssessment, StateSelectionQuery,
};
use timeline::{
    historical_revision, historical_trace_revision, reconcile_dependency_trace_intervals,
    reconcile_state_record_intervals, state_record_start_ms,
};

/// Agent memory for one named store in Postgres.
pub struct MemoryStore {
    pub(crate) episodes: Arc<dyn MemoryTable>,
    pub(crate) spans: Arc<dyn MemoryTable>,
    artifacts: Arc<dyn MemoryTable>,
    pub(crate) corrections: Arc<dyn MemoryTable>,
    pub(crate) claims: Arc<dyn MemoryTable>,
    profiles: Arc<dyn MemoryTable>,
    pub(crate) entities: Arc<dyn MemoryTable>,
    entity_aliases: Arc<dyn MemoryTable>,
    edges: Arc<dyn MemoryTable>,
    pub(crate) rules: Arc<dyn MemoryTable>,
    state_records: Arc<dyn MemoryTable>,
    dependency_traces: Arc<dyn MemoryTable>,
    slots: Arc<dyn MemoryTable>,
    pub(crate) slot_aliases: Arc<dyn MemoryTable>,
    extraction_jobs: Arc<dyn MemoryTable>,
    pub(crate) session: Arc<PgSession>,
}

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(0);

/// Held by a public read. The outermost read runs in one snapshot transaction, so it sees each
/// state mutation whole or not at all, and serves its repeated state-table reads from memory.
pub(crate) struct StateReadGuard<'a> {
    session: Option<&'a PgSession>,
    ends_cache: bool,
}

#[cfg(test)]
impl StateReadGuard<'_> {
    /// False when the calling thread is already inside a transaction of the store.
    pub(crate) fn takes_snapshot(&self) -> bool {
        self.session.is_some()
    }
}

impl Drop for StateReadGuard<'_> {
    fn drop(&mut self) {
        if self.ends_cache {
            crate::table::end_read_cache();
        }
        if let Some(session) = self.session {
            // A read-only snapshot holds no writes, so ending it cannot lose data.
            let _ = session.rollback();
        }
    }
}

impl MemoryStore {
    /// Starts the snapshot of a public read at `scope`, unless the thread is in a transaction.
    pub(crate) fn lock_state_read(&self, scope: &MemoryScope) -> ZResult<StateReadGuard<'_>> {
        if self.session.in_transaction() {
            return Ok(StateReadGuard {
                session: None,
                ends_cache: false,
            });
        }
        self.session.begin_snapshot(self.bound_tenant(scope)?)?;
        Ok(StateReadGuard {
            session: Some(&self.session),
            ends_cache: crate::table::begin_read_cache(),
        })
    }

    /// Runs a state mutation under state locks and, for erasure, erase locks.
    /// Commits on success or rolls back on error.
    pub(crate) fn with_state_mutation<T>(
        &self,
        scope: &MemoryScope,
        erase: bool,
        mutate: impl FnOnce() -> ZResult<T>,
    ) -> ZResult<T> {
        let (broader, own) = scope_lock_keys(scope, false);
        let (erase_broader, erase_own) = if erase {
            let (broader, own) = scope_lock_keys(scope, true);
            (broader, Some(own))
        } else {
            (Vec::new(), None)
        };
        self.session.begin_write(
            &[(&broader, Some(own)), (&erase_broader, erase_own)],
            self.bound_tenant(scope)?,
        )?;
        self.session.finish(mutate())
    }

    /// Runs writes under shared erase locks for every record scope and its broader scopes.
    /// Uses the first scope's tenant when tenant isolation is on.
    /// A thread inside a transaction runs the writes in it.
    pub(crate) fn with_write_transaction<T>(
        &self,
        scopes: &[&MemoryScope],
        write: impl FnOnce() -> ZResult<T>,
    ) -> ZResult<T> {
        if self.session.in_transaction() {
            return write();
        }
        let mut shared = Vec::new();
        for scope in scopes.iter().copied().collect::<BTreeSet<_>>() {
            let (broader, own) = scope_lock_keys(scope, true);
            shared.extend(broader);
            shared.push(own);
        }
        shared.sort_unstable();
        shared.dedup();
        let tenant = scopes
            .first()
            .map(|scope| self.bound_tenant(scope))
            .transpose()?
            .flatten();
        self.session.begin_write(&[(&shared, None)], tenant)?;
        self.session.finish(write())
    }

    /// The tenant that a transaction at `scope` sets: none while tenant isolation is off.
    fn bound_tenant<'a>(&self, scope: &'a MemoryScope) -> ZResult<Option<&'a str>> {
        if !self.session.tenant_isolation {
            return Ok(None);
        }
        match scope.tenant_id.as_deref() {
            Some(tenant) if !tenant.is_empty() => Ok(Some(tenant)),
            _ => Err(Status::permission_denied(
                "tenant isolation is on, so the operation needs a scope with a tenant_id",
            )),
        }
    }
}

/// Returns broader scope keys and the exact scope key in the state or erase namespace.
fn scope_lock_keys(scope: &MemoryScope, erase: bool) -> (Vec<i64>, i64) {
    let fields = [
        scope.tenant_id.as_deref(),
        scope.user_id.as_deref(),
        scope.agent_id.as_deref(),
        scope.project_id.as_deref(),
        scope.thread_id.as_deref(),
    ];
    let set = fields
        .iter()
        .enumerate()
        .filter(|(_, field)| field.is_some())
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    let key = |kept: &[usize]| {
        let parts =
            std::iter::once(if erase { "erase" } else { "state" })
                .chain(std::iter::once(scope.space_id.as_str()))
                .chain(fields.iter().enumerate().map(|(index, field)| {
                    field.filter(|_| kept.contains(&index)).unwrap_or("\u{0}")
                }))
                .collect::<Vec<_>>();
        let hash = crate::ingest::stable_hash_hex(&parts);
        let key = u64::from_str_radix(&hash, 16).map_or(0, |key| key as i64) & i64::MAX;
        // The sign bit keeps the erase and state key spaces disjoint.
        if erase {
            key | i64::MIN
        } else {
            key
        }
    };
    let mut broader = (0..(1usize << set.len()) - 1)
        .map(|mask| {
            let kept = set
                .iter()
                .enumerate()
                .filter(|(bit, _)| mask & (1 << bit) != 0)
                .map(|(_, index)| *index)
                .collect::<Vec<_>>();
            key(&kept)
        })
        .collect::<Vec<_>>();
    broader.sort_unstable();
    broader.dedup();
    (broader, key(&set))
}

/// State that the store selects to answer one query, with its proof.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnswerReadyStateProjection {
    /// Current claims of the selected slots.
    pub claims: Vec<ClaimRecord>,
    /// Members of the selected set-valued slots.
    pub set_states: Vec<SetStateRecord>,
    /// Version history of each selected slot.
    #[serde(default)]
    pub slot_histories: Vec<SlotHistoryRecord>,
    /// Rules that link the selected slots.
    pub rules: Vec<RuleRecord>,
    /// Result of each rule the projection resolved.
    #[serde(default)]
    pub rule_outcomes: Vec<RuleResolutionOutcome>,
    /// Corrections that changed the selected claims.
    pub corrections: Vec<CorrectionRecord>,
    /// Entities of the selected subjects.
    pub entities: Vec<EntityRecord>,
    /// Ids of the spans that prove the selected state.
    pub proof_span_ids: Vec<MemoryId>,
    /// Evidence that an answer from the projection may cite.
    pub support: AnswerSupportContract,
}

/// Answer-ready view of one slot: its value, support, and proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedAnswerSlot {
    /// Id of the slot.
    pub slot_id: MemoryId,
    /// How the answer reads the slot.
    pub read_view: StateReadView,
    /// Whether evidence supports the state.
    pub support_state: AnswerSupportState,
    /// Kind of the current state. `None` means the slot has no state.
    pub state_kind: Option<StateRecordKind>,
    /// Subject text as the evidence states it.
    pub subject: Option<String>,
    /// Predicate text as the evidence states it.
    pub predicate: Option<String>,
    /// Current value of the slot. `None` means the slot has no single value.
    pub current_value: Option<String>,
    /// Members of a set-valued slot.
    pub members: Vec<String>,
    /// Co-current surface facets of the slot family, newest first. A slot with more than one
    /// supported facet value has no single authoritative `current_value`; the reader sees every
    /// facet with its own validity and proof instead of a newest-wins guess.
    #[serde(default)]
    pub facets: Vec<ResolvedSlotFacet>,
    /// Ids of the claims behind the value.
    pub source_claim_ids: Vec<MemoryId>,
    /// Ids of the spans that prove the value.
    pub source_span_ids: Vec<MemoryId>,
    /// Ids of the rules that can change the slot.
    pub dependency_rule_ids: Vec<MemoryId>,
    /// Ids of the slots whose rules can change this slot.
    pub dependency_trigger_slot_ids: Vec<MemoryId>,
    /// Start of the valid-time interval in Unix ms, inclusive. `None` means no lower bound.
    pub valid_from_ms: Option<i64>,
    /// End of the valid-time interval in Unix ms, exclusive. `None` means no upper bound.
    pub valid_to_ms: Option<i64>,
}

/// One surface facet of a slot family, with its own value and proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedSlotFacet {
    /// Subject text as the evidence states it.
    pub subject: Option<String>,
    /// Predicate text as the evidence states it.
    pub predicate: Option<String>,
    /// Whether evidence supports the state.
    pub support_state: AnswerSupportState,
    /// Kind of the facet state. `None` means the facet has no state.
    pub state_kind: Option<StateRecordKind>,
    /// Current value of the facet.
    pub value: Option<String>,
    /// Evidence-side statement text of the newest claim in the facet.
    #[serde(default)]
    pub state_text: Option<String>,
    /// Ids of the claims in the facet.
    pub claim_ids: Vec<MemoryId>,
    /// Ids of the spans that prove the facet value.
    pub source_span_ids: Vec<MemoryId>,
    /// Start of the valid-time interval in Unix ms, inclusive. `None` means no lower bound.
    pub valid_from_ms: Option<i64>,
    /// End of the valid-time interval in Unix ms, exclusive. `None` means no upper bound.
    pub valid_to_ms: Option<i64>,
}

/// What the selection did with a state candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateSelectionDisposition {
    /// The projection includes the candidate.
    Selected,
    /// Removed because it is not in a preferred slot.
    PreferredSlotFiltered,
    /// Removed by the candidate filter.
    CandidateFiltered,
    /// Removed because no signal applies.
    NoSelectionSignal,
    /// Removed by the claim limit.
    ClaimLimit,
}

/// Signals that apply to a state candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSelectionSignals {
    /// The candidate is in a preferred slot.
    pub preferred_slot: bool,
    /// The candidate cites a retrieved span or is on a slot of the retrieved evidence.
    pub evidence: bool,
    /// The query names the predicate and the subject of the candidate.
    pub anchored_slot: bool,
    /// The candidate is a set state whose subject the query names.
    pub set_entity: bool,
}

/// Selection decision for one state candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSelectionTraceItem {
    /// Id of the state record.
    pub state_id: MemoryId,
    /// Kind of state the record holds.
    pub state_kind: StateRecordKind,
    /// Id of the canonical slot of the record. `None` means the record has no slot.
    pub slot_id: Option<MemoryId>,
    /// Id of the entity that the subject resolves to. `None` means no entity matches.
    pub subject_entity_id: Option<MemoryId>,
    /// Subject text as the evidence states it.
    pub subject: Option<String>,
    /// Predicate text as the evidence states it.
    pub predicate: Option<String>,
    /// Weighted sum of the signals. A higher score ranks first.
    pub score: u8,
    /// Signals that apply to the candidate.
    pub signals: StateSelectionSignals,
    /// What the selection did with the candidate.
    pub disposition: StateSelectionDisposition,
}

/// Version summary of one slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotHistoryTrace {
    /// Id of the slot.
    pub slot_id: MemoryId,
    /// Id of the entity that the subject resolves to. `None` means no entity matches.
    pub subject_entity_id: Option<MemoryId>,
    /// Subject text as the evidence states it.
    pub subject: Option<String>,
    /// Predicate text as the evidence states it.
    pub predicate: Option<String>,
    /// Number of versions of the slot.
    pub version_count: usize,
    /// Number of distinct values over all versions.
    pub distinct_value_count: usize,
    /// Observation time of the oldest version, in Unix ms.
    pub first_observed_at_ms: i64,
    /// Observation time of the newest version, in Unix ms.
    pub last_observed_at_ms: i64,
    /// Earliest valid-from time over all versions, in Unix ms. `None` means no version has one.
    pub first_valid_from_ms: Option<i64>,
    /// Latest valid-from time over all versions, in Unix ms. `None` means no version has one.
    pub last_valid_from_ms: Option<i64>,
}

/// Inputs and decisions of one answer-ready state projection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerReadyStateProjectionTrace {
    /// Ids of the slots the request preferred.
    pub preferred_slot_ids: Vec<MemoryId>,
    /// Ids of the slots the answer is about.
    #[serde(default)]
    pub answer_target_slot_ids: Vec<MemoryId>,
    /// Ids of the retrieved evidence spans.
    pub evidence_span_ids: Vec<MemoryId>,
    /// Selection decision for each state candidate.
    pub candidates: Vec<StateSelectionTraceItem>,
    /// Version summary of each selected slot.
    pub slot_histories: Vec<SlotHistoryTrace>,
    /// Ids of the claims in the projection.
    pub projected_claim_ids: Vec<MemoryId>,
    /// Ids of the set states in the projection.
    pub projected_set_state_ids: Vec<MemoryId>,
    /// Ids of the rules in the projection.
    pub projected_rule_ids: Vec<MemoryId>,
}

const RULE_OUTPUT_FIELDS: &[&str] = &[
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
    "trigger_subject_key",
    "trigger_predicate_key",
    "target_subject_key",
    "target_predicate_key",
    "trigger_subject_entity_id",
    "target_subject_entity_id",
    "trigger_slot_id",
    "target_slot_id",
    "trigger_binding_status",
    "target_binding_status",
    "trigger_subject",
    "trigger_predicate",
    "target_subject",
    "target_predicate",
    "target_match",
    "activation",
    "action",
    "value_template",
    "value",
    "source_span_ids_json",
    "source_eps_json",
    "source_sequence_no",
    "valid_from_ms",
    "valid_to_ms",
    "confidence",
];

const SLOT_ALIAS_OUTPUT_FIELDS: &[&str] = &[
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
    "alias_subject_key",
    "alias_predicate_key",
    "alias_subject_entity_id",
    "canonical_slot_id",
    "source_claims_json",
    "valid_from_ms",
    "valid_to_ms",
    "recorded_at_ms",
    "superseded_at_ms",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct GraphExpansionHit {
    pub edge: EdgeRecord,
    pub depth: usize,
    pub score: f32,
}

/// Vector, keyword, and fused hit lists of one hybrid search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridSearchDebug {
    /// Hits from vector search.
    pub vector_hits: Vec<SpanSearchHit>,
    /// Hits from keyword search.
    pub keyword_hits: Vec<SpanSearchHit>,
    /// Hits after rank fusion, best first.
    pub fused_hits: Vec<SpanSearchHit>,
}

const SPAN_OUTPUT_FIELDS: &[&str] = &[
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
    "source_type",
    "source_id",
    "byte_start",
    "byte_end",
    "char_start",
    "char_end",
    "token_start",
    "token_end",
    "span_index",
    "text",
    "text_hash",
    "chunker_version",
    "embedding_model",
    "embedding_version",
    "lexical_text",
    "created_at_ms",
    "valid_from_ms",
    "valid_to_ms",
    "provenance_json",
];

const CORRECTION_OUTPUT_FIELDS: &[&str] = &[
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
    "operation",
    "target_type",
    "target_match",
    "target_ids_json",
    "target_selector",
    "target_subject_key",
    "target_predicate_key",
    "target_subject_entity_id",
    "target_slot_id",
    "new_value",
    "reason",
    "actor_kind",
    "authority",
    "created_at_ms",
    "effective_at_ms",
    "applies_from_ms",
    "applies_to_ms",
    "cascade_policy",
    "source_spans_json",
    "source_eps_json",
    "source_sequence_no",
    "metadata_json",
];

const MAX_VECTOR_QUERY_TOPK: usize = 1024;
const MAX_CONTAINS_FILTER_VALUES: usize = 1024;
const SPAN_VECTOR_FETCH_MULTIPLIER: usize = 8;
const CLAIM_SLOT_VECTOR_FETCH_MULTIPLIER: usize = 8;
pub(crate) const MAX_RULE_HOPS: usize = 8;

fn expanded_span_vector_fetch_k(k: usize) -> usize {
    k.saturating_mul(SPAN_VECTOR_FETCH_MULTIPLIER)
        .max(k)
        .min(MAX_VECTOR_QUERY_TOPK)
}

fn expanded_claim_slot_vector_fetch_k(k: usize) -> usize {
    k.saturating_mul(CLAIM_SLOT_VECTOR_FETCH_MULTIPLIER)
        .max(k)
        .min(MAX_VECTOR_QUERY_TOPK)
}

const ARTIFACT_OUTPUT_FIELDS: &[&str] = &[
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
    "artifact_kind",
    "title",
    "uri",
    "blob_ref",
    "mime_type",
    "content_hash",
    "source_created_ms",
    "source_modified_ms",
    "created_at_ms",
    "ingested_at_ms",
    "valid_from_ms",
    "valid_to_ms",
    "extracted_text_ref",
    "metadata_json",
];

const CLAIM_OUTPUT_FIELDS: &[&str] = &[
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
    "claim_text",
    "subject",
    "predicate",
    "object_value",
    "subject_entity_id",
    "slot_id",
    "slot_facet",
    "claim_kind",
    "cardinality",
    "polarity",
    "source_spans_json",
    "source_eps_json",
    "source_sequence_no",
    "asserted_by",
    "extractor_version",
    "confidence",
    "observed_at_ms",
    "valid_from_ms",
    "valid_to_ms",
    "correction_ids_json",
];

const PROFILE_OUTPUT_FIELDS: &[&str] = &[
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
    "subject_id",
    "profile_key",
    "profile_text",
    "value_json",
    "evidence_claims_json",
    "source_spans_json",
    "generated_at_ms",
    "generator_version",
    "valid_from_ms",
    "valid_to_ms",
    "correction_watermark",
];

const ENTITY_OUTPUT_FIELDS: &[&str] = &[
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
    "entity_type",
    "canonical_name",
    "aliases_json",
    "source_claims_json",
    "merge_parents_json",
    "split_from_id",
    "confidence",
];

const ENTITY_ALIAS_OUTPUT_FIELDS: &[&str] = &[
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
    "alias_key",
    "entity_id",
    "entity_type",
    "source_claims_json",
    "recorded_at_ms",
    "superseded_at_ms",
];

const EDGE_OUTPUT_FIELDS: &[&str] = &[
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
    "src_entity_id",
    "dst_entity_id",
    "relation_type",
    "claim_id",
    "source_spans_json",
    "valid_from_ms",
    "valid_to_ms",
    "confidence",
];

const STATE_RECORD_OUTPUT_FIELDS: &[&str] = &[
    "id",
    "state_key",
    "space_id",
    "tenant_id",
    "user_id",
    "agent_id",
    "project_id",
    "thread_id",
    "visibility",
    "policy_tags_json",
    "status",
    "state_kind",
    "claim_kind",
    "cardinality",
    "subject",
    "predicate",
    "object_value",
    "subject_entity_id",
    "slot_id",
    "slot_facet",
    "state_text",
    "members_json",
    "claim_ids_json",
    "correction_ids_json",
    "rule_ids_json",
    "source_spans_json",
    "source_eps_json",
    "source_sequence_no",
    "observed_at_ms",
    "valid_from_ms",
    "valid_to_ms",
    "projected_at_ms",
    "recorded_at_ms",
    "superseded_at_ms",
];

const DEPENDENCY_TRACE_OUTPUT_FIELDS: &[&str] = &[
    "id",
    "trace_key",
    "space_id",
    "tenant_id",
    "user_id",
    "agent_id",
    "project_id",
    "thread_id",
    "visibility",
    "policy_tags_json",
    "status",
    "rule_id",
    "trigger_claim_id",
    "prior_trigger_claim_id",
    "derived_claim_id",
    "target_subject_key",
    "target_predicate_key",
    "target_subject_entity_id",
    "target_slot_id",
    "target_subject",
    "target_predicate",
    "state_kind",
    "hop",
    "parent_trace_ids_json",
    "source_spans_json",
    "source_eps_json",
    "observed_at_ms",
    "valid_from_ms",
    "valid_to_ms",
    "projected_at_ms",
    "recorded_at_ms",
    "superseded_at_ms",
];

const SLOT_OUTPUT_FIELDS: &[&str] = &[
    "id",
    "slot_key",
    "space_id",
    "tenant_id",
    "user_id",
    "agent_id",
    "project_id",
    "thread_id",
    "visibility",
    "policy_tags_json",
    "status",
    "subject_key",
    "predicate_key",
    "subject_entity_id",
    "subject",
    "predicate",
    "cardinality",
    "source_claim_ids_json",
    "source_rule_ids_json",
    "source_entity_ids_json",
    "observed_at_ms",
    "valid_from_ms",
    "valid_to_ms",
    "projected_at_ms",
    "recorded_at_ms",
    "superseded_at_ms",
];

impl MemoryStore {
    /// Builds the HNSW index on span and claim embeddings with the given parameters.
    ///
    /// To bulk-load many spans, create the store without `vector_index`, write the spans, and
    /// then call this method. At 100,000 spans this is about three times faster than updating
    /// the index on each write.
    pub fn ensure_span_hnsw_index(
        &self,
        hnsw_params: HnswIndexParams,
        concurrency: Option<usize>,
    ) -> ZResult<()> {
        self.spans
            .create_hnsw_index("embedding", hnsw_params.clone(), concurrency)?;
        self.claims
            .create_hnsw_index("embedding", hnsw_params, concurrency)
    }

    /// Returns the configured vector dimension of the store's embedding columns.
    pub fn embedding_dim(&self) -> ZResult<usize> {
        self.session.embedding_dim()
    }

    /// Returns the subset of `episode_ids` that already exist as episodes in `scope`.
    pub fn existing_episode_ids(
        &self,
        scope: &MemoryScope,
        episode_ids: &[MemoryId],
    ) -> ZResult<BTreeSet<MemoryId>> {
        if episode_ids.is_empty() {
            return Ok(BTreeSet::new());
        }
        let _state_guard = self.lock_state_read(scope)?;
        let ids: Vec<&str> = episode_ids.iter().map(String::as_str).collect();
        let docs = scan_in_chunks(
            &self.episodes,
            &ids,
            usize::MAX,
            erasure::SCOPE_FIELDS,
            |chunk| scoped_field_in(scope, "id", chunk),
        )?;
        Ok(docs
            .into_iter()
            .filter(|doc| erasure::doc_scope(doc) == *scope)
            .map(|doc| doc.pk.clone())
            .collect())
    }

    /// Builds the store from one table per collection of the session's schema.
    pub(crate) fn from_tables(
        session: Arc<PgSession>,
        mut table: impl FnMut(&'static str) -> ZResult<Arc<dyn MemoryTable>>,
    ) -> ZResult<Self> {
        let id = NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            episodes: table(EPISODES_COLLECTION)?,
            spans: table(SPANS_COLLECTION)?,
            artifacts: table(ARTIFACTS_COLLECTION)?,
            corrections: read_cached(id, CORRECTIONS_COLLECTION, table(CORRECTIONS_COLLECTION)?),
            claims: read_cached(id, CLAIMS_COLLECTION, table(CLAIMS_COLLECTION)?),
            profiles: table(PROFILES_COLLECTION)?,
            entities: read_cached(id, ENTITIES_COLLECTION, table(ENTITIES_COLLECTION)?),
            entity_aliases: read_cached(
                id,
                ENTITY_ALIASES_COLLECTION,
                table(ENTITY_ALIASES_COLLECTION)?,
            ),
            edges: table(EDGES_COLLECTION)?,
            rules: read_cached(id, RULES_COLLECTION, table(RULES_COLLECTION)?),
            state_records: read_cached(
                id,
                STATE_RECORDS_COLLECTION,
                table(STATE_RECORDS_COLLECTION)?,
            ),
            dependency_traces: read_cached(
                id,
                DEPENDENCY_TRACES_COLLECTION,
                table(DEPENDENCY_TRACES_COLLECTION)?,
            ),
            slots: read_cached(id, SLOTS_COLLECTION, table(SLOTS_COLLECTION)?),
            slot_aliases: read_cached(id, SLOT_ALIASES_COLLECTION, table(SLOT_ALIASES_COLLECTION)?),
            extraction_jobs: table(EXTRACTION_JOBS_COLLECTION)?,
            session,
        })
    }

    /// Writes the episode and its extraction job in one transaction.
    pub(crate) fn append_episode(&self, record: &EpisodeRecord) -> ZResult<()> {
        let episode = episode_doc(record).map_err(json_error)?;
        let job = extraction_job_doc(record).map_err(json_error)?;
        self.with_write_transaction(&[&record.scope], || {
            insert_one(&self.episodes, episode)?;
            insert_one(&self.extraction_jobs, job)
        })
    }

    pub(crate) fn append_span(
        &self,
        record: &SpanRecord,
        embedding: Option<&[f32]>,
    ) -> ZResult<()> {
        insert_one(
            &self.spans,
            span_doc(record, embedding, true).map_err(json_error)?,
        )
    }

    /// Writes ingested episodes with one embedding for each span, and one extraction job for
    /// each episode, in one transaction. Fails when the counts differ.
    pub fn append_ingested_episodes_with_embeddings(
        &self,
        records: &[(IngestedEpisode, Vec<Vec<f32>>)],
    ) -> ZResult<()> {
        let mut episode_docs = Vec::new();
        let mut job_docs = Vec::new();
        let mut span_docs = Vec::new();

        for (ingested, embeddings) in records {
            if ingested.spans.len() != embeddings.len() {
                return Err(Status::invalid_argument(
                    "span embedding count does not match ingested span count",
                ));
            }
            episode_docs.push(episode_doc(&ingested.episode).map_err(json_error)?);
            job_docs.push(extraction_job_doc(&ingested.episode).map_err(json_error)?);
            for (span, embedding) in ingested.spans.iter().zip(embeddings) {
                let vector = (!embedding.is_empty()).then_some(embedding.as_slice());
                span_docs.push(span_doc(span, vector, true).map_err(json_error)?);
            }
        }

        if records.is_empty() {
            return Ok(());
        }
        let scopes = records
            .iter()
            .flat_map(|(ingested, _)| {
                std::iter::once(&ingested.episode.scope)
                    .chain(ingested.spans.iter().map(|span| &span.scope))
            })
            .collect::<Vec<_>>();
        self.with_write_transaction(&scopes, || {
            insert_many(&self.episodes, episode_docs)?;
            insert_many(&self.extraction_jobs, job_docs)?;
            insert_many(&self.spans, span_docs)
        })
    }

    /// Writes spans with their embeddings.
    pub fn append_vector_spans(&self, records: &[(SpanRecord, Vec<f32>)]) -> ZResult<()> {
        let docs = records
            .iter()
            .map(|(span, embedding)| {
                let vector = (!embedding.is_empty()).then_some(embedding.as_slice());
                span_doc(span, vector, false).map_err(json_error)
            })
            .collect::<ZResult<Vec<_>>>()?;
        if records.is_empty() {
            return Ok(());
        }
        let scopes = records
            .iter()
            .map(|(span, _)| &span.scope)
            .collect::<Vec<_>>();
        self.with_write_transaction(&scopes, || insert_many(&self.spans, docs))
    }

    pub(crate) fn append_artifact(&self, record: &ArtifactRecord) -> ZResult<()> {
        self.with_write_transaction(&[&record.scope], || {
            insert_one(&self.artifacts, artifact_doc(record).map_err(json_error)?)
        })
    }

    pub(crate) fn ingest_artifact_text(
        &self,
        record: ArtifactRecord,
        text: &str,
        chunk_options: &ChunkOptions,
    ) -> ZResult<IngestedArtifact> {
        let spans = chunk_artifact_text(&record, text, chunk_options);
        self.with_write_transaction(&[&record.scope], || {
            self.append_artifact(&record)?;
            for span in &spans {
                self.append_span(span, None)?;
            }
            Ok(())
        })?;
        Ok(IngestedArtifact {
            artifact: record,
            spans,
        })
    }

    /// Writes a correction after a check of its evidence.
    pub fn add_correction(&self, record: &CorrectionRecord) -> ZResult<()> {
        check_correction_id(record)?;
        self.with_state_mutation(&record.scope, false, || {
            if !record.source_span_ids.is_empty() || !record.source_episode_ids.is_empty() {
                self.validate_evidence_references(
                    &record.scope,
                    &record.source_span_ids,
                    &record.source_episode_ids,
                )?;
            } else if !matches!(record.actor, crate::ActorKind::User) {
                return Err(Status::invalid_argument(
                    "non-user corrections require source evidence",
                ));
            }
            let mut record = self.resolve_existing_correction_target(record)?;
            record.source_sequence_no =
                self.source_sequence_no_for_episode_ids(&record.scope, &record.source_episode_ids)?;
            let correction_docs = vec![correction_doc(&record).map_err(json_error)?];
            insert_many(&self.corrections, correction_docs)?;
            if record.target_type != "claim" {
                return Ok(());
            }
            let affected_slot_ids = self.correction_target_slot_ids_of(&record)?;
            if affected_slot_ids.is_empty() {
                if record.target_selector.is_some() {
                    self.rebuild_state_projection(
                        &record.scope,
                        Some(record.effective_at_ms),
                        system_time_ms(),
                    )?;
                }
                return Ok(());
            }
            let projected =
                self.current_state_records_for_slot_ids(&record.scope, &affected_slot_ids)?;
            if correction_already_projected(&record, &projected) {
                return Ok(());
            }
            self.project_correction(&record, affected_slot_ids)
        })
    }

    /// The slot a stored claim correction names plus the slots of the claims it targets.
    fn correction_target_slot_ids_of(
        &self,
        record: &CorrectionRecord,
    ) -> ZResult<BTreeSet<MemoryId>> {
        let mut slot_ids = record
            .target_slot_id
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>();
        if !record.target_ids.is_empty() {
            slot_ids.extend(
                self.claims_by_ids(&record.scope, &record.target_ids)?
                    .into_iter()
                    .filter_map(|claim| claim.slot_id),
            );
        }
        Ok(slot_ids)
    }

    /// Re-evaluates the rules over the corrected slots' current claims and projects the slots
    /// at the correction's effective time.
    fn project_correction(
        &self,
        record: &CorrectionRecord,
        mut affected_slot_ids: BTreeSet<MemoryId>,
    ) -> ZResult<()> {
        let transaction_time_ms = system_time_ms();
        let mut changed_claims = self.scan_current_claims_for_slot_ids(
            &record.scope,
            &affected_slot_ids,
            usize::MAX,
            Some(record.effective_at_ms),
        )?;
        changed_claims.retain(|claim| claim.scope == record.scope);
        let known_ids = changed_claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<BTreeSet<_>>();
        let applications =
            self.resolve_rules_for_changed_claims(&changed_claims, &known_ids, MAX_RULE_HOPS)?;
        // A stored rule that starts after the correction while a changed claim holds fires at
        // its start on the corrected trigger.
        let mut rule_starts = RuleStarts::new();
        changed_claims.extend(
            applications
                .iter()
                .map(|application| application.claim.clone()),
        );
        self.queue_rule_starts_after_claims(
            &record.scope,
            &changed_claims,
            Some(record.effective_at_ms),
            &mut rule_starts,
        )?;
        let derived = applications
            .iter()
            .map(|application| &application.claim)
            .collect::<Vec<_>>();
        // Surviving triggers re-derive claims already stored under the same deterministic ids.
        self.write_derived_claims(&record.scope, &derived, &mut BTreeMap::new())?;
        affected_slot_ids.extend(
            applications
                .iter()
                .filter_map(|application| application.claim.slot_id.clone()),
        );
        let write = ProjectionWrite {
            time_ms: transaction_time_ms,
            key: &record.id,
        };
        self.project_state_slots(
            &record.scope,
            StateProjectionFrontier {
                slot_ids: &affected_slot_ids,
                claims: None,
                applications: &applications,
                valid_at_ms: Some(record.effective_at_ms),
                write,
            },
        )?;
        // The slots change again where a claim that the correction forgets starts.
        let later_times =
            self.forgotten_claim_starts_after(&record.scope, std::slice::from_ref(record))?;
        let mut firings = BTreeMap::new();
        for at_ms in later_times {
            self.project_state_slots(
                &record.scope,
                StateProjectionFrontier {
                    slot_ids: &affected_slot_ids,
                    claims: None,
                    applications: &[],
                    valid_at_ms: Some(at_ms),
                    write,
                },
            )?;
            let mut claims = self.scan_current_claims_for_slot_ids(
                &record.scope,
                &affected_slot_ids,
                usize::MAX,
                Some(at_ms),
            )?;
            claims.retain(|claim| claim.scope == record.scope);
            self.queue_rule_starts_after_claims(
                &record.scope,
                &claims,
                Some(at_ms),
                &mut rule_starts,
            )?;
            firings.insert(Some(at_ms), claims);
        }
        self.store_rule_firings(&record.scope, None, firings, rule_starts, &record.id)
    }
}

fn insert_one(collection: &dyn MemoryTable, doc: Doc) -> ZResult<()> {
    let statuses = collection.insert(vec![doc])?;
    match statuses.into_iter().next() {
        Some(status) if status.ok() => Ok(()),
        Some(status) => Err(status),
        None => Err(Status::internal("insert returned no status")),
    }
}

pub(crate) fn insert_many(collection: &dyn MemoryTable, docs: Vec<Doc>) -> ZResult<()> {
    for chunk in docs.chunks(1024) {
        let statuses = collection.insert(chunk.to_vec())?;
        for status in statuses {
            if !status.ok() {
                return Err(status);
            }
        }
    }
    Ok(())
}

pub(crate) fn upsert_many(collection: &dyn MemoryTable, docs: Vec<Doc>) -> ZResult<()> {
    for chunk in docs.chunks(1024) {
        let statuses = collection.upsert(chunk.to_vec())?;
        for status in statuses {
            if !status.ok() {
                return Err(status);
            }
        }
    }
    Ok(())
}

/// Each term of the span's lexical text with its count, and the text's length in terms.
pub(crate) fn span_term_counts(span: &SpanRecord) -> (BTreeMap<String, i64>, i64) {
    let text = if span.lexical_text.is_empty() {
        &span.text
    } else {
        &span.lexical_text
    };
    let terms = lexical_terms(text);
    let doc_len = terms.len() as i64;
    let mut counts = BTreeMap::<String, i64>::new();
    for term in terms {
        *counts.entry(term).or_default() += 1;
    }
    (counts, doc_len)
}

struct TermPosting {
    term: String,
    span_id: String,
    tf: f32,
    doc_len: f32,
}

fn bm25_posting_scores(query_terms: &[String], postings: &[TermPosting]) -> BTreeMap<String, f32> {
    let doc_count = postings
        .iter()
        .map(|posting| posting.span_id.as_str())
        .collect::<BTreeSet<_>>()
        .len()
        .max(1) as f32;
    let avg_len = (postings
        .iter()
        .map(|posting| (posting.span_id.as_str(), posting.doc_len))
        .collect::<BTreeMap<_, _>>()
        .values()
        .sum::<f32>()
        / doc_count)
        .max(1.0);
    let mut df = BTreeMap::<&str, usize>::new();
    for term in query_terms {
        let docs = postings
            .iter()
            .filter(|posting| posting.term == *term)
            .map(|posting| posting.span_id.as_str())
            .collect::<BTreeSet<_>>();
        df.insert(term.as_str(), docs.len());
    }
    let mut scores = BTreeMap::<String, f32>::new();
    for posting in postings {
        if !query_terms.iter().any(|term| term == &posting.term) {
            continue;
        }
        let doc_freq = *df.get(posting.term.as_str()).unwrap_or(&0) as f32;
        let idf = ((doc_count - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
        let k1 = 1.2;
        let b = 0.75;
        let denom = posting.tf + k1 * (1.0 - b + b * posting.doc_len / avg_len);
        *scores.entry(posting.span_id.clone()).or_default() +=
            idf * (posting.tf * (k1 + 1.0)) / denom;
    }
    scores
}

/// Keeps the first item of each id, in order.
pub(crate) fn retain_first_by_id<T>(items: &mut Vec<T>, id: impl Fn(&T) -> &str) {
    let first_of_id = {
        let mut seen = BTreeSet::new();
        items
            .iter()
            .map(|item| seen.insert(id(item)))
            .collect::<Vec<_>>()
    };
    let mut first_of_id = first_of_id.into_iter();
    items.retain(|_| first_of_id.next().unwrap_or(false));
}

fn unique_strings(items: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for item in items {
        if seen.insert(item.clone()) {
            out.push(item);
        }
    }
    out
}

// The state tables change only under the write lock, so a read may cache them.
fn read_cached(id: u64, name: &str, table: Arc<dyn MemoryTable>) -> Arc<dyn MemoryTable> {
    Arc::new(ReadCachedTable::new(table, id, name))
}

/// Every collection's schema by name, with `spans` as the span collection's schema.
pub(crate) fn collection_schemas(
    embedding_dim: usize,
    spans: CollectionSchema,
) -> BTreeMap<String, CollectionSchema> {
    let mut schemas = active_collection_schemas(embedding_dim)
        .into_iter()
        .map(|schema| (schema.name.clone(), schema))
        .collect::<BTreeMap<_, _>>();
    schemas.insert(SPANS_COLLECTION.to_string(), spans);
    schemas
}

pub(crate) fn take_schema(
    schemas: &mut BTreeMap<String, CollectionSchema>,
    name: &str,
) -> ZResult<CollectionSchema> {
    schemas
        .remove(name)
        .ok_or_else(|| Status::internal(format!("no schema for collection {name}")))
}

fn output_fields(fields: &[&str]) -> Vec<String> {
    fields.iter().map(|field| (*field).to_string()).collect()
}

/// Scans `collection` once per chunk of `values`, each chunk small enough for one filter.
fn scan_in_chunks<T>(
    collection: &dyn MemoryTable,
    values: &[T],
    limit: usize,
    fields: &[&str],
    chunk_filter: impl Fn(&[T]) -> String,
) -> ZResult<Vec<Arc<Doc>>> {
    let mut docs = Vec::new();
    for chunk in values.chunks(MAX_CONTAINS_FILTER_VALUES) {
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(chunk_filter(chunk))
            .with_output_fields(output_fields(fields));
        docs.extend(collection.scan_filter_only(query)?);
    }
    Ok(docs)
}

/// `scope`'s filter AND `field` equal to one of `values`.
fn scoped_field_in(scope: &MemoryScope, field: &str, values: &[&str]) -> String {
    format!(
        "{} AND ({})",
        scope_filter(scope),
        sql_or_eq_list(field, values.iter().copied()),
    )
}

fn scope_filter(scope: &MemoryScope) -> String {
    let mut clauses = vec![format!("space_id = '{}'", sql_escape(&scope.space_id))];
    for (field, value) in [
        ("tenant_id", &scope.tenant_id),
        ("user_id", &scope.user_id),
        ("agent_id", &scope.agent_id),
        ("project_id", &scope.project_id),
        ("thread_id", &scope.thread_id),
    ] {
        if let Some(value) = value {
            clauses.push(format!("{field} = '{}'", sql_escape(value)));
        }
    }
    clauses.join(" AND ")
}

fn sql_string_list<'a>(items: impl Iterator<Item = &'a str>) -> String {
    items
        .map(|item| format!("'{}'", sql_escape(item)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn sql_or_eq_list<'a>(field: &str, items: impl Iterator<Item = &'a str>) -> String {
    let list = sql_string_list(items);
    if list.is_empty() {
        return list;
    }
    format!("{field} IN ({list})")
}

// The filter dialect escapes quotes with a backslash and rejects SQL quote doubling.
// Backslashes that reach a quote or the end of the literal are read in pairs by the filter parser.
// The parser also drops the last two backslashes of a run before a double quote.
fn sql_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut run = 0;
    for c in value.chars() {
        match c {
            '\\' => run += 1,
            '\'' => {
                out.push_str(&"\\".repeat(2 * run + 1));
                out.push('\'');
                run = 0;
            }
            '"' => {
                if run > 0 {
                    out.push_str(&"\\".repeat(run + 2));
                }
                out.push('"');
                run = 0;
            }
            _ => {
                out.push_str(&"\\".repeat(run));
                out.push(c);
                run = 0;
            }
        }
    }
    out.push_str(&"\\".repeat(2 * run));
    out
}

pub(crate) fn json_error(err: serde_json::Error) -> Status {
    Status::invalid_argument(format!("memory record JSON encoding failed: {err}"))
}

#[cfg(test)]
mod tests;
