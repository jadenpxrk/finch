use crate::ingest::{
    chunk_artifact_text, create_edge, create_entity, create_manual_claim, ingest_episode,
    stable_hash_hex, ChunkOptions, EdgeInput, EntityInput, EpisodeInput, IngestedArtifact,
    IngestedEpisode, ManualClaimInput, ProfileInput,
};
use crate::retrieval::{
    apply_corrections_to_span_hits_at, hybrid_fuse_rrf, lexical_terms, span_active_at,
    SpanSearchHit,
};
use crate::row::{
    artifact_doc, artifact_from_doc, claim_doc, claim_from_doc, correction_doc,
    correction_from_doc, dependency_trace_doc, dependency_trace_from_doc, edge_doc, edge_from_doc,
    entity_alias_doc, entity_alias_from_doc, entity_doc, entity_from_doc, episode_doc,
    ontology_doc, ontology_from_doc, open_predicate_doc, open_predicate_from_doc, profile_doc,
    profile_from_doc, rule_doc, rule_from_doc, slot_alias_doc, slot_alias_from_doc, slot_doc,
    slot_from_doc, span_doc, span_from_doc, state_record_doc, state_record_from_doc,
};
use crate::schema::{
    artifact_schema, claim_schema, correction_schema, dependency_trace_schema, edge_schema,
    entity_alias_schema, entity_schema, episode_schema, ontology_schema, profile_schema,
    slot_alias_schema, slot_schema, span_schema, state_record_schema, term_schema,
    ARTIFACTS_COLLECTION, CLAIMS_COLLECTION, CORRECTIONS_COLLECTION, DEPENDENCY_TRACES_COLLECTION,
    EDGES_COLLECTION, ENTITIES_COLLECTION, ENTITY_ALIASES_COLLECTION, EPISODES_COLLECTION,
    ONTOLOGY_COLLECTION, PROFILES_COLLECTION, RULES_COLLECTION, SLOTS_COLLECTION,
    SLOT_ALIASES_COLLECTION, SPANS_COLLECTION, STATE_RECORDS_COLLECTION, TERMS_COLLECTION,
};
use crate::state::{
    aggregate_support_state, AnswerSlotSupport, AnswerSupportContract, AnswerSupportState,
    BiTemporalQuery,
};
use crate::types::{
    canonical_slot_part, ArtifactRecord, CanonicalSlot, CanonicalSlotBindingContext,
    CanonicalSlotRecord, ClaimKind, ClaimPolarity, ClaimRecord, CorrectionOperation,
    CorrectionRecord, CorrectionTargetMatch, DependencyTraceRecord, DirectoryEntityInput,
    EdgeRecord, EntityAliasCollision, EntityAliasRecord, EntityOrigin, EntityRecord,
    EntityResolution, EntityTypeDef, EpisodeRecord, MemoryId, MemoryScope, MemoryStatus,
    MergeReport, Ontology, OntologyRecord, OntologyValueType, OpenPredicateRecord, PredicateDef,
    ProfileRecord, RepairableTriggerSlot, ResolvedRuleApplication, RuleAction, RuleActivation,
    RuleBindingStatus, RuleInput, RuleRecord, RuleResolutionOutcome, RuleResolutionStatus,
    RuleTargetMatch, SeedReport, SetStateRecord, SlotAliasInput, SlotAliasRecord,
    SlotHistoryRecord, SlotHistoryVersion, SlotSurfaceAlias, SlotTemporalState, SpanRecord,
    StateReadRole, StateReadSelection, StateReadView, StateRecord, StateRecordKind,
    StructuralRuleDef, Visibility, ONTOLOGY_OPEN_POLICY_TAG, ONTOLOGY_RECORD_KIND,
    ONTOLOGY_STRUCTURAL_POLICY_TAG, ONTOLOGY_UNBOUND_POLICY_TAG, OPEN_PREDICATE_RECORD_KIND,
};
use finch_db::Collection;
use finch_types::{
    AddColumnOptions, CollectionOptions, CollectionSchema, Doc, FieldSchema, Status, Value,
    VectorQuery, ZResult,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

pub(crate) mod canonical;
mod corrections;
mod entities;
mod graph;
mod hybrid;
mod lifecycle;
mod mutation_journal;
mod ontology;
mod projection;
mod records;
mod rules;
mod search;
mod state_records;
mod timeline;

use canonical::*;
use lifecycle::*;
use state_records::*;
use timeline::*;

pub struct MemoryStore {
    pub path: PathBuf,
    pub episodes: Arc<Collection>,
    pub spans: Arc<Collection>,
    pub artifacts: Arc<Collection>,
    pub corrections: Arc<Collection>,
    pub terms: Arc<Collection>,
    pub claims: Arc<Collection>,
    pub profiles: Arc<Collection>,
    pub entities: Arc<Collection>,
    pub entity_aliases: Arc<Collection>,
    pub edges: Arc<Collection>,
    pub rules: Arc<Collection>,
    pub state_records: Arc<Collection>,
    pub dependency_traces: Arc<Collection>,
    pub slots: Arc<Collection>,
    pub slot_aliases: Arc<Collection>,
    pub ontologies: Arc<Collection>,
    pub(crate) state_mutation_lock: Mutex<()>,
}

impl MemoryStore {
    pub(crate) fn lock_state_mutation(&self) -> ZResult<MutexGuard<'_, ()>> {
        self.state_mutation_lock
            .lock()
            .map_err(|_| Status::internal("state mutation lock poisoned"))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnswerReadyStateProjection {
    pub claims: Vec<ClaimRecord>,
    pub set_states: Vec<SetStateRecord>,
    #[serde(default)]
    pub slot_histories: Vec<SlotHistoryRecord>,
    pub rules: Vec<RuleRecord>,
    #[serde(default)]
    pub rule_outcomes: Vec<RuleResolutionOutcome>,
    pub corrections: Vec<CorrectionRecord>,
    pub entities: Vec<EntityRecord>,
    pub proof_span_ids: Vec<MemoryId>,
    pub support: AnswerSupportContract,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedAnswerSlot {
    pub slot_id: MemoryId,
    pub read_view: StateReadView,
    pub support_state: AnswerSupportState,
    pub state_kind: Option<StateRecordKind>,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub current_value: Option<String>,
    pub members: Vec<String>,
    /// Co-current surface facets of the slot family, newest first. A slot with more than one
    /// supported facet value has no single authoritative `current_value`; the reader sees every
    /// facet with its own validity and proof instead of a newest-wins guess.
    #[serde(default)]
    pub facets: Vec<ResolvedSlotFacet>,
    pub source_claim_ids: Vec<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
    pub dependency_rule_ids: Vec<MemoryId>,
    pub dependency_trigger_slot_ids: Vec<MemoryId>,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedSlotFacet {
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub support_state: AnswerSupportState,
    pub state_kind: Option<StateRecordKind>,
    pub value: Option<String>,
    /// Evidence-side statement text of the newest claim in the facet.
    #[serde(default)]
    pub state_text: Option<String>,
    pub claim_ids: Vec<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateSelectionDisposition {
    Selected,
    PreferredSlotFiltered,
    CandidateFiltered,
    NoSelectionSignal,
    ClaimLimit,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSelectionSignals {
    pub preferred_slot: bool,
    pub evidence: bool,
    pub anchored_slot: bool,
    pub set_entity: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSelectionTraceItem {
    pub state_id: MemoryId,
    pub state_kind: StateRecordKind,
    pub slot_id: Option<MemoryId>,
    pub subject_entity_id: Option<MemoryId>,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub score: u8,
    pub signals: StateSelectionSignals,
    pub disposition: StateSelectionDisposition,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotHistoryTrace {
    pub slot_id: MemoryId,
    pub subject_entity_id: Option<MemoryId>,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub version_count: usize,
    pub distinct_value_count: usize,
    pub first_observed_at_ms: i64,
    pub last_observed_at_ms: i64,
    pub first_valid_from_ms: Option<i64>,
    pub last_valid_from_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerReadyStateProjectionTrace {
    pub preferred_slot_ids: Vec<MemoryId>,
    #[serde(default)]
    pub answer_target_slot_ids: Vec<MemoryId>,
    pub evidence_span_ids: Vec<MemoryId>,
    pub candidates: Vec<StateSelectionTraceItem>,
    pub slot_histories: Vec<SlotHistoryTrace>,
    pub projected_claim_ids: Vec<MemoryId>,
    pub projected_set_state_ids: Vec<MemoryId>,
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
pub struct GraphExpansionHit {
    pub edge: EdgeRecord,
    pub depth: usize,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridSearchDebug {
    pub vector_hits: Vec<SpanSearchHit>,
    pub keyword_hits: Vec<SpanSearchHit>,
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

const DEFAULT_CORRECTION_SCAN_LIMIT: usize = 1024;
const MAX_VECTOR_QUERY_TOPK: usize = 1024;
const MAX_CONTAINS_FILTER_VALUES: usize = 31;
const SPAN_VECTOR_FETCH_MULTIPLIER: usize = 8;
const CLAIM_SLOT_VECTOR_FETCH_MULTIPLIER: usize = 8;

const TERM_OUTPUT_FIELDS: &[&str] = &["term", "span_id", "tf", "doc_len"];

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
    "subject_entity_type",
    "slot_id",
    "slot_facet",
    "claim_kind",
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
    "origin",
    "confirmed",
    "external_source",
    "external_id",
    "merged_into_id",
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
    pub fn create(path: &Path, embedding_dim: usize, options: CollectionOptions) -> ZResult<Self> {
        fs::create_dir_all(path).map_err(|e| Status::io_error(e.to_string()))?;
        let store = Self {
            path: path.to_path_buf(),
            episodes: Collection::create_and_open(
                &path.join(EPISODES_COLLECTION),
                episode_schema(),
                options.clone(),
            )?,
            spans: Collection::create_and_open(
                &path.join(SPANS_COLLECTION),
                span_schema(embedding_dim),
                options.clone(),
            )?,
            artifacts: Collection::create_and_open(
                &path.join(ARTIFACTS_COLLECTION),
                artifact_schema(),
                options.clone(),
            )?,
            corrections: Collection::create_and_open(
                &path.join(CORRECTIONS_COLLECTION),
                correction_schema(),
                options.clone(),
            )?,
            terms: Collection::create_and_open(
                &path.join(TERMS_COLLECTION),
                term_schema(),
                options.clone(),
            )?,
            claims: Collection::create_and_open(
                &path.join(CLAIMS_COLLECTION),
                claim_schema(embedding_dim),
                options.clone(),
            )?,
            profiles: Collection::create_and_open(
                &path.join(PROFILES_COLLECTION),
                profile_schema(),
                options.clone(),
            )?,
            entities: Collection::create_and_open(
                &path.join(ENTITIES_COLLECTION),
                entity_schema(embedding_dim),
                options.clone(),
            )?,
            entity_aliases: Collection::create_and_open(
                &path.join(ENTITY_ALIASES_COLLECTION),
                entity_alias_schema(),
                options.clone(),
            )?,
            edges: Collection::create_and_open(
                &path.join(EDGES_COLLECTION),
                edge_schema(),
                options.clone(),
            )?,
            rules: Collection::create_and_open(
                &path.join(RULES_COLLECTION),
                crate::schema::rule_schema(),
                options.clone(),
            )?,
            state_records: Collection::create_and_open(
                &path.join(STATE_RECORDS_COLLECTION),
                state_record_schema(),
                options.clone(),
            )?,
            dependency_traces: Collection::create_and_open(
                &path.join(DEPENDENCY_TRACES_COLLECTION),
                dependency_trace_schema(),
                options.clone(),
            )?,
            slots: Collection::create_and_open(
                &path.join(SLOTS_COLLECTION),
                slot_schema(),
                options.clone(),
            )?,
            slot_aliases: Collection::create_and_open(
                &path.join(SLOT_ALIASES_COLLECTION),
                slot_alias_schema(),
                options.clone(),
            )?,
            ontologies: Collection::create_and_open(
                &path.join(ONTOLOGY_COLLECTION),
                ontology_schema(),
                options,
            )?,
            state_mutation_lock: Mutex::new(()),
        };
        store.recover_pending_state_mutation()?;
        Ok(store)
    }

    pub fn open(path: &Path, options: CollectionOptions) -> ZResult<Self> {
        let state_records_path = path.join(STATE_RECORDS_COLLECTION);
        let dependency_traces_path = path.join(DEPENDENCY_TRACES_COLLECTION);
        let slots_path = path.join(SLOTS_COLLECTION);
        let entity_aliases_path = path.join(ENTITY_ALIASES_COLLECTION);
        let slot_aliases_path = path.join(SLOT_ALIASES_COLLECTION);
        let ontology_path = path.join(ONTOLOGY_COLLECTION);
        let state_records = if state_records_path.exists() {
            Collection::open(&state_records_path, options.clone())?
        } else if options.read_only {
            return Err(Status::not_found(format!(
                "memory state projection collection missing at {}",
                state_records_path.display()
            )));
        } else {
            Collection::create_and_open(
                &state_records_path,
                state_record_schema(),
                options.clone(),
            )?
        };
        let dependency_traces = if dependency_traces_path.exists() {
            Collection::open(&dependency_traces_path, options.clone())?
        } else if options.read_only {
            return Err(Status::not_found(format!(
                "memory dependency trace collection missing at {}",
                dependency_traces_path.display()
            )));
        } else {
            Collection::create_and_open(
                &dependency_traces_path,
                dependency_trace_schema(),
                options.clone(),
            )?
        };
        let slots = if slots_path.exists() {
            Collection::open(&slots_path, options.clone())?
        } else if options.read_only {
            return Err(Status::not_found(format!(
                "memory slot registry collection missing at {}",
                slots_path.display()
            )));
        } else {
            Collection::create_and_open(&slots_path, slot_schema(), options.clone())?
        };
        let entity_aliases = if entity_aliases_path.exists() {
            Collection::open(&entity_aliases_path, options.clone())?
        } else if options.read_only {
            return Err(Status::not_found(format!(
                "memory entity alias registry collection missing at {}",
                entity_aliases_path.display()
            )));
        } else {
            Collection::create_and_open(
                &entity_aliases_path,
                entity_alias_schema(),
                options.clone(),
            )?
        };
        let slot_aliases = if slot_aliases_path.exists() {
            Collection::open(&slot_aliases_path, options.clone())?
        } else if options.read_only {
            return Err(Status::not_found(format!(
                "memory slot alias registry collection missing at {}",
                slot_aliases_path.display()
            )));
        } else {
            Collection::create_and_open(&slot_aliases_path, slot_alias_schema(), options.clone())?
        };
        let ontology = if ontology_path.exists() {
            Collection::open(&ontology_path, options.clone())?
        } else if options.read_only {
            return Err(Status::not_found(format!(
                "memory ontology registry collection missing at {}",
                ontology_path.display()
            )));
        } else {
            Collection::create_and_open(&ontology_path, ontology_schema(), options.clone())?
        };
        let store = Self {
            path: path.to_path_buf(),
            episodes: Collection::open(&path.join(EPISODES_COLLECTION), options.clone())?,
            spans: Collection::open(&path.join(SPANS_COLLECTION), options.clone())?,
            artifacts: Collection::open(&path.join(ARTIFACTS_COLLECTION), options.clone())?,
            corrections: Collection::open(&path.join(CORRECTIONS_COLLECTION), options.clone())?,
            terms: Collection::open(&path.join(TERMS_COLLECTION), options.clone())?,
            claims: Collection::open(&path.join(CLAIMS_COLLECTION), options.clone())?,
            profiles: Collection::open(&path.join(PROFILES_COLLECTION), options.clone())?,
            entities: Collection::open(&path.join(ENTITIES_COLLECTION), options.clone())?,
            entity_aliases,
            edges: Collection::open(&path.join(EDGES_COLLECTION), options.clone())?,
            rules: Collection::open(&path.join(RULES_COLLECTION), options.clone())?,
            state_records,
            dependency_traces,
            slots,
            slot_aliases,
            ontologies: ontology,
            state_mutation_lock: Mutex::new(()),
        };
        if !options.read_only {
            store.migrate_missing_columns()?;
        }
        store.recover_pending_state_mutation()?;
        Ok(store)
    }

    /// A store written before a column was added keeps the old persisted schema, and every write
    /// touching the new field then fails validation. Adding the missing scalar columns on open
    /// backfills them as NULL, which is what a record written before the column meant anyway.
    fn migrate_missing_columns(&self) -> ZResult<()> {
        // Vector fields carry a dimension the schema functions take as an argument; only scalar
        // columns are compared here, so the placeholder dimension is never used.
        let collections: [(&Collection, CollectionSchema); 16] = [
            (&self.episodes, episode_schema()),
            (&self.spans, crate::schema::span_schema(1)),
            (&self.artifacts, artifact_schema()),
            (&self.corrections, correction_schema()),
            (&self.terms, term_schema()),
            (&self.claims, claim_schema(1)),
            (&self.profiles, profile_schema()),
            (&self.entities, entity_schema(1)),
            (&self.entity_aliases, entity_alias_schema()),
            (&self.edges, edge_schema()),
            (&self.rules, crate::schema::rule_schema()),
            (&self.state_records, state_record_schema()),
            (&self.dependency_traces, dependency_trace_schema()),
            (&self.slots, slot_schema()),
            (&self.slot_aliases, slot_alias_schema()),
            (&self.ontologies, ontology_schema()),
        ];
        for (collection, current) in collections {
            let persisted = collection.schema_info();
            for field in current.fields.into_iter().filter(FieldSchema::is_scalar) {
                if persisted.has_field(&field.name) {
                    continue;
                }
                collection.add_column(field, AddColumnOptions::default())?;
            }
        }
        Ok(())
    }

    pub fn append_episode(&self, record: &EpisodeRecord) -> ZResult<()> {
        insert_one(&self.episodes, episode_doc(record).map_err(json_error)?)
    }

    pub fn append_span(&self, record: &SpanRecord, embedding: Option<&[f32]>) -> ZResult<()> {
        insert_one(
            &self.spans,
            span_doc(record, embedding).map_err(json_error)?,
        )?;
        self.index_span_terms(record)
    }

    pub fn append_ingested_episodes_with_embeddings(
        &self,
        records: &[(IngestedEpisode, Vec<Vec<f32>>)],
    ) -> ZResult<()> {
        let mut episode_docs = Vec::new();
        let mut span_docs = Vec::new();
        let mut term_docs = Vec::new();

        for (ingested, embeddings) in records {
            if ingested.spans.len() != embeddings.len() {
                return Err(Status::invalid_argument(
                    "span embedding count does not match ingested span count",
                ));
            }
            episode_docs.push(episode_doc(&ingested.episode).map_err(json_error)?);
            for (span, embedding) in ingested.spans.iter().zip(embeddings) {
                span_docs.push(span_doc(span, Some(embedding)).map_err(json_error)?);
                term_docs.extend(term_docs_for_span(span));
            }
        }

        insert_many(&self.episodes, episode_docs)?;
        insert_many(&self.spans, span_docs)?;
        insert_many(&self.terms, term_docs)
    }

    pub fn append_artifact(&self, record: &ArtifactRecord) -> ZResult<()> {
        insert_one(&self.artifacts, artifact_doc(record).map_err(json_error)?)
    }

    pub fn ingest_artifact_text(
        &self,
        record: ArtifactRecord,
        text: &str,
        chunk_options: &ChunkOptions,
    ) -> ZResult<IngestedArtifact> {
        let spans = chunk_artifact_text(&record, text, chunk_options);
        self.append_artifact(&record)?;
        for span in &spans {
            self.append_span(span, None)?;
        }
        Ok(IngestedArtifact {
            artifact: record,
            spans,
        })
    }

    pub fn add_correction(&self, record: &CorrectionRecord) -> ZResult<()> {
        let _mutation_guard = self.lock_state_mutation()?;
        #[cfg(not(test))]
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
        insert_one(
            &self.corrections,
            correction_doc(&record).map_err(json_error)?,
        )?;
        if record.target_type != "claim" {
            return Ok(());
        }
        let mut affected_slot_ids = record
            .target_slot_id
            .iter()
            .cloned()
            .collect::<HashSet<_>>();
        if !record.target_ids.is_empty() {
            affected_slot_ids.extend(
                self.claims_by_ids(&record.scope, &record.target_ids)?
                    .into_iter()
                    .filter_map(|claim| claim.slot_id),
            );
        }
        if affected_slot_ids.is_empty() {
            if record.target_selector.is_some() {
                self.refresh_state_projection(&record.scope, Some(record.effective_at_ms))?;
            }
            return Ok(());
        }
        let projected =
            self.current_state_records_for_slot_ids(&record.scope, &affected_slot_ids)?;
        if correction_already_projected(&record, &projected) {
            return Ok(());
        }
        let transaction_time_ms = system_time_ms();
        let changed_claims = self.scan_current_claims_for_slot_ids(
            &record.scope,
            &affected_slot_ids,
            MAX_VECTOR_QUERY_TOPK,
            Some(record.effective_at_ms),
        )?;
        let known_ids = changed_claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        let applications =
            self.resolve_rules_for_changed_claims(&record.id, &changed_claims, &known_ids, 8)?;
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
        affected_slot_ids.extend(derived.iter().filter_map(|claim| claim.slot_id.clone()));
        self.refresh_affected_state_projection_at(
            &record.scope,
            &affected_slot_ids,
            Some(record.effective_at_ms),
            transaction_time_ms,
            &applications,
        )?;
        Ok(())
    }
}

fn insert_one(collection: &Collection, doc: Doc) -> ZResult<()> {
    let statuses = collection.insert(vec![doc])?;
    match statuses.into_iter().next() {
        Some(status) if status.ok() => Ok(()),
        Some(status) => Err(status),
        None => Err(Status::internal("insert returned no status")),
    }
}

pub(crate) fn insert_many(collection: &Collection, docs: Vec<Doc>) -> ZResult<()> {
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

pub(crate) fn upsert_many(collection: &Collection, docs: Vec<Doc>) -> ZResult<()> {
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

fn term_docs_for_span(span: &SpanRecord) -> Vec<Doc> {
    let text = if span.lexical_text.is_empty() {
        &span.text
    } else {
        &span.lexical_text
    };
    let terms = lexical_terms(text);
    if terms.is_empty() {
        return Vec::new();
    }
    let doc_len = terms.len() as i64;
    let mut counts = HashMap::<String, i64>::new();
    for term in terms {
        *counts.entry(term).or_default() += 1;
    }
    counts
        .into_iter()
        .map(|(term, tf)| {
            let id = stable_hash_hex(&[span.id.as_str(), term.as_str()]);
            term_doc(&id, span, &term, tf, doc_len)
        })
        .collect()
}

fn term_doc(id: &str, span: &SpanRecord, term: &str, tf: i64, doc_len: i64) -> Doc {
    Doc::new(id.to_string())
        .set("id", Value::String(id.to_string()))
        .set("space_id", Value::String(span.scope.space_id.clone()))
        .set(
            "tenant_id",
            span.scope
                .tenant_id
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        )
        .set(
            "user_id",
            span.scope
                .user_id
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        )
        .set(
            "agent_id",
            span.scope
                .agent_id
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        )
        .set(
            "project_id",
            span.scope
                .project_id
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        )
        .set(
            "thread_id",
            span.scope
                .thread_id
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        )
        .set(
            "visibility",
            Value::String(span.visibility.as_str().to_string()),
        )
        .set(
            "policy_tags_json",
            Value::String(serde_json::to_string(&span.policy_tags).unwrap_or_default()),
        )
        .set("term", Value::String(term.to_string()))
        .set("span_id", Value::String(span.id.clone()))
        .set("tf", Value::I64(tf))
        .set("doc_len", Value::I64(doc_len))
}

struct TermPosting {
    term: String,
    span_id: String,
    tf: f32,
    doc_len: f32,
}

fn bm25_posting_scores(query_terms: &[String], postings: &[TermPosting]) -> HashMap<String, f32> {
    let doc_count = postings
        .iter()
        .map(|posting| posting.span_id.as_str())
        .collect::<HashSet<_>>()
        .len()
        .max(1) as f32;
    let avg_len = (postings
        .iter()
        .map(|posting| (posting.span_id.as_str(), posting.doc_len))
        .collect::<HashMap<_, _>>()
        .values()
        .sum::<f32>()
        / doc_count)
        .max(1.0);
    let mut df = HashMap::<&str, usize>::new();
    for term in query_terms {
        let docs = postings
            .iter()
            .filter(|posting| posting.term == *term)
            .map(|posting| posting.span_id.as_str())
            .collect::<HashSet<_>>();
        df.insert(term.as_str(), docs.len());
    }
    let mut scores = HashMap::<String, f32>::new();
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

fn unique_strings(items: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in items {
        if seen.insert(item.clone()) {
            out.push(item);
        }
    }
    out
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
    items
        .map(|item| format!("{field} = '{}'", sql_escape(item)))
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn sql_escape(value: &str) -> String {
    value.replace('\'', "''")
}

fn required_doc_string(doc: &Doc, field: &str) -> ZResult<String> {
    doc.fields
        .get(field)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| Status::invalid_argument(format!("memory term row missing `{field}`")))
}

fn required_doc_i64(doc: &Doc, field: &str) -> ZResult<i64> {
    doc.fields
        .get(field)
        .and_then(Value::as_i64)
        .ok_or_else(|| Status::invalid_argument(format!("memory term row missing `{field}`")))
}

pub(crate) fn json_error(err: serde_json::Error) -> Status {
    Status::invalid_argument(format!("memory record JSON encoding failed: {err}"))
}

#[cfg(test)]
mod tests;
