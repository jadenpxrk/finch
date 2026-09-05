use serde::{Deserialize, Serialize};

/// Caller-owned ID. Use UUIDv7/ULID or another sortable unique string.
pub type MemoryId = String;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryScope {
    pub space_id: String,
    pub tenant_id: Option<String>,
    pub user_id: Option<String>,
    pub agent_id: Option<String>,
    pub project_id: Option<String>,
    pub thread_id: Option<String>,
}

impl MemoryScope {
    pub fn new(space_id: impl Into<String>) -> Self {
        Self {
            space_id: space_id.into(),
            tenant_id: None,
            user_id: None,
            agent_id: None,
            project_id: None,
            thread_id: None,
        }
    }

    pub fn matches_filter(&self, filter: &MemoryScope) -> bool {
        self.space_id == filter.space_id
            && optional_scope_matches(&self.tenant_id, &filter.tenant_id)
            && optional_scope_matches(&self.user_id, &filter.user_id)
            && optional_scope_matches(&self.agent_id, &filter.agent_id)
            && optional_scope_matches(&self.project_id, &filter.project_id)
            && optional_scope_matches(&self.thread_id, &filter.thread_id)
    }
}

fn optional_scope_matches(value: &Option<String>, filter: &Option<String>) -> bool {
    filter
        .as_ref()
        .map_or(true, |expected| value.as_ref() == Some(expected))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryStatus {
    Active,
    Superseded,
    Retracted,
    Tombstoned,
    Expired,
    Redacted,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CanonicalSlot {
    pub subject_key: String,
    pub predicate_key: String,
}

impl CanonicalSlot {
    pub fn new(subject: &str, predicate: &str) -> Self {
        Self {
            subject_key: canonical_slot_part(subject),
            predicate_key: canonical_slot_part(predicate),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleAction {
    DeriveValue,
    MarkUnsupported,
}

impl RuleAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DeriveValue => "derive_value",
            Self::MarkUnsupported => "mark_unsupported",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleActivation {
    ContinuousProjection,
    #[default]
    OnChange,
}

impl RuleActivation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ContinuousProjection => "continuous_projection",
            Self::OnChange => "on_change",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleTargetMatch {
    ExactSlot,
    AnyActiveSlotForSubject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleBindingStatus {
    Pending,
    Bound,
    Ambiguous,
    Invalid,
}

impl RuleBindingStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Bound => "bound",
            Self::Ambiguous => "ambiguous",
            Self::Invalid => "invalid",
        }
    }
}

impl RuleTargetMatch {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExactSlot => "exact_slot",
            Self::AnyActiveSlotForSubject => "any_active_slot_for_subject",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleInput {
    pub id: Option<MemoryId>,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub trigger_subject_key: String,
    pub trigger_predicate_key: String,
    pub target_subject_key: String,
    pub target_predicate_key: String,
    #[serde(default)]
    pub trigger_slot_id: Option<MemoryId>,
    #[serde(default)]
    pub target_slot_id: Option<MemoryId>,
    pub trigger_subject: Option<String>,
    pub trigger_predicate: Option<String>,
    pub target_subject: Option<String>,
    pub target_predicate: Option<String>,
    pub target_match: RuleTargetMatch,
    #[serde(default)]
    pub activation: RuleActivation,
    pub action: RuleAction,
    pub value_template: Option<String>,
    pub value: Option<String>,
    pub source_span_ids: Vec<MemoryId>,
    pub source_episode_ids: Vec<MemoryId>,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub trigger_subject_key: String,
    pub trigger_predicate_key: String,
    pub target_subject_key: String,
    pub target_predicate_key: String,
    pub trigger_subject_entity_id: Option<MemoryId>,
    pub target_subject_entity_id: Option<MemoryId>,
    pub trigger_slot_id: Option<MemoryId>,
    pub target_slot_id: Option<MemoryId>,
    pub trigger_binding_status: RuleBindingStatus,
    pub target_binding_status: RuleBindingStatus,
    pub trigger_subject: Option<String>,
    pub trigger_predicate: Option<String>,
    pub target_subject: Option<String>,
    pub target_predicate: Option<String>,
    pub target_match: RuleTargetMatch,
    #[serde(default)]
    pub activation: RuleActivation,
    pub action: RuleAction,
    pub value_template: Option<String>,
    pub value: Option<String>,
    pub source_span_ids: Vec<MemoryId>,
    pub source_episode_ids: Vec<MemoryId>,
    #[serde(default)]
    pub source_sequence_no: Option<i64>,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedRuleApplication {
    pub rule_id: MemoryId,
    pub trace_id: MemoryId,
    pub trigger_claim_id: MemoryId,
    #[serde(default)]
    pub prior_trigger_claim_id: Option<MemoryId>,
    pub claim: ClaimRecord,
    pub target_subject_key: String,
    pub target_predicate_key: String,
    pub hop: usize,
    pub parent_trace_ids: Vec<MemoryId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleResolutionStatus {
    AppliedDerived,
    AppliedUnsupported,
    MissingTrigger,
    MissingTriggerValue,
    OutsideValidityWindow,
    /// The trigger slot has no earlier value to compare against, so no transition is provable.
    NoPriorValue,
    /// The trigger was restated with the same value, status, and polarity.
    NoValueChange,
    NotApplicable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleResolutionOutcome {
    pub rule_id: MemoryId,
    pub trigger_slot_id: Option<MemoryId>,
    pub target_slot_id: Option<MemoryId>,
    pub status: RuleResolutionStatus,
    pub resolved_claim_id: Option<MemoryId>,
}

impl MemoryStatus {
    pub fn is_active_for_default_retrieval(self) -> bool {
        matches!(self, MemoryStatus::Active)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            MemoryStatus::Active => "active",
            MemoryStatus::Superseded => "superseded",
            MemoryStatus::Retracted => "retracted",
            MemoryStatus::Tombstoned => "tombstoned",
            MemoryStatus::Expired => "expired",
            MemoryStatus::Redacted => "redacted",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    Private,
    Shared,
    System,
    Tool,
}

impl Visibility {
    pub fn as_str(self) -> &'static str {
        match self {
            Visibility::Private => "private",
            Visibility::Shared => "shared",
            Visibility::System => "system",
            Visibility::Tool => "tool",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    UserMessage,
    AssistantMessage,
    ToolCall,
    ToolResult,
    Import,
    SystemEvent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActorKind {
    User,
    Assistant,
    Tool,
    System,
    External,
}

impl ActorKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
            Self::System => "system",
            Self::External => "external",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    File,
    Url,
    ToolOutput,
    Document,
    Image,
    Code,
    Email,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionOperation {
    Assert,
    Retract,
    Replace,
    Tombstone,
    Restore,
    Forget,
    Merge,
    Split,
    MarkStale,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionTargetMatch {
    #[default]
    ClaimVersions,
    CanonicalSlot,
}

impl CorrectionTargetMatch {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ClaimVersions => "claim_versions",
            Self::CanonicalSlot => "canonical_slot",
        }
    }
}

impl CorrectionOperation {
    pub fn requires_existing_claim_target(self) -> bool {
        matches!(
            self,
            Self::Retract
                | Self::Replace
                | Self::Tombstone
                | Self::Restore
                | Self::Forget
                | Self::MarkStale
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionAuthority {
    User,
    Admin,
    System,
    Policy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceType {
    Episode,
    Artifact,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalFields {
    pub created_at_ms: i64,
    pub ingested_at_ms: i64,
    pub event_time_ms: Option<i64>,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
}

impl TemporalFields {
    pub fn valid_at(&self, at_ms: i64) -> bool {
        self.valid_from_ms.map_or(true, |from| from <= at_ms)
            && self.valid_to_ms.map_or(true, |to| at_ms < to)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceRef {
    pub source_type: SourceType,
    pub source_id: MemoryId,
    pub span_id: Option<MemoryId>,
    #[serde(default)]
    pub actor: Option<ActorKind>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub source_kind: SourceKind,
    pub actor: ActorKind,
    pub sequence_no: i64,
    pub temporal: TemporalFields,
    pub raw_text: String,
    pub blob_ref: Option<String>,
    pub mime_type: Option<String>,
    pub content_hash: String,
    pub causal_parent_ids: Vec<MemoryId>,
    pub metadata_json: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub artifact_kind: ArtifactKind,
    pub title: String,
    pub uri: Option<String>,
    pub blob_ref: Option<String>,
    pub mime_type: Option<String>,
    pub content_hash: String,
    pub source_created_at_ms: Option<i64>,
    pub source_modified_at_ms: Option<i64>,
    pub created_at_ms: i64,
    pub ingested_at_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub extracted_text_ref: Option<String>,
    pub metadata_json: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub source_type: SourceType,
    pub source_id: MemoryId,
    pub byte_start: i64,
    pub byte_end: i64,
    pub char_start: i64,
    pub char_end: i64,
    pub token_start: Option<i64>,
    pub token_end: Option<i64>,
    pub span_index: i64,
    pub text: String,
    pub text_hash: String,
    pub chunker_version: String,
    pub embedding_model: Option<String>,
    pub embedding_version: Option<String>,
    pub lexical_text: String,
    pub created_at_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub provenance: Vec<ProvenanceRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorrectionRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub operation: CorrectionOperation,
    pub target_type: String,
    #[serde(default)]
    pub target_match: CorrectionTargetMatch,
    pub target_ids: Vec<MemoryId>,
    pub target_selector: Option<String>,
    pub target_subject_key: Option<String>,
    pub target_predicate_key: Option<String>,
    pub target_subject_entity_id: Option<MemoryId>,
    pub target_slot_id: Option<MemoryId>,
    pub new_value: Option<String>,
    pub reason: Option<String>,
    pub actor: ActorKind,
    pub authority: CorrectionAuthority,
    pub created_at_ms: i64,
    pub effective_at_ms: i64,
    pub applies_valid_from_ms: Option<i64>,
    pub applies_valid_to_ms: Option<i64>,
    pub cascade_policy: Option<String>,
    pub source_span_ids: Vec<MemoryId>,
    pub source_episode_ids: Vec<MemoryId>,
    #[serde(default)]
    pub source_sequence_no: Option<i64>,
    pub metadata_json: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimKind {
    Preference,
    Fact,
    Event,
    Relationship,
    Constraint,
    TaskState,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimPolarity {
    Affirmative,
    Negative,
    Uncertain,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub claim_text: String,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub object_value: Option<String>,
    pub subject_entity_id: Option<MemoryId>,
    /// Ontology type the extractor assigned to the subject. Used to canonicalize predicates for a
    /// subject that has no entity record yet.
    #[serde(default)]
    pub subject_entity_type: Option<String>,
    pub slot_id: Option<MemoryId>,
    /// Surface identity of this claim inside its canonical slot family. `None` means the claim's
    /// own (subject, predicate) surface is the slot's identity (or an evidence-backed alias of it);
    /// `Some(own_slot_id)` means the claim was bound into the family under a different surface, so
    /// it is a co-current facet that does not supersede other facets.
    #[serde(default)]
    pub slot_facet: Option<MemoryId>,
    pub claim_kind: ClaimKind,
    pub polarity: ClaimPolarity,
    pub source_span_ids: Vec<MemoryId>,
    pub source_episode_ids: Vec<MemoryId>,
    #[serde(default)]
    pub source_sequence_no: Option<i64>,
    pub asserted_by: String,
    pub extractor_version: Option<String>,
    pub confidence: Option<f32>,
    pub observed_at_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub correction_ids: Vec<MemoryId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetStateRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub claim_kind: ClaimKind,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub subject_entity_id: Option<MemoryId>,
    pub slot_id: Option<MemoryId>,
    pub members: Vec<String>,
    pub claim_ids: Vec<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
    pub source_episode_ids: Vec<MemoryId>,
    pub observed_at_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotHistoryVersion {
    pub state_id: MemoryId,
    pub state_kind: StateRecordKind,
    pub object_value: Option<String>,
    pub members: Vec<String>,
    pub claim_ids: Vec<MemoryId>,
    pub correction_ids: Vec<MemoryId>,
    pub rule_ids: Vec<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
    pub source_episode_ids: Vec<MemoryId>,
    pub observed_at_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurrentStateSlotRankings {
    pub vector: Vec<MemoryId>,
    pub lexical: Vec<MemoryId>,
    pub fused: Vec<MemoryId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotHistoryRecord {
    pub id: MemoryId,
    pub slot_id: MemoryId,
    pub subject_entity_id: Option<MemoryId>,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub versions: Vec<SlotHistoryVersion>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateReadView {
    #[default]
    Current,
    Timeline,
    Set,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateReadRole {
    #[default]
    AnswerTarget,
    Supporting,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateReadSelection {
    pub slot_id: MemoryId,
    #[serde(default)]
    pub view: StateReadView,
    #[serde(default)]
    pub role: StateReadRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateRecordKind {
    Current,
    Set,
    Tombstone,
    Unsupported,
    Derived,
    Rule,
}

impl StateRecordKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Set => "set",
            Self::Tombstone => "tombstone",
            Self::Unsupported => "unsupported",
            Self::Derived => "derived",
            Self::Rule => "rule",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateRecord {
    pub id: MemoryId,
    pub state_key: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub state_kind: StateRecordKind,
    pub claim_kind: ClaimKind,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub object_value: Option<String>,
    pub subject_entity_id: Option<MemoryId>,
    pub slot_id: Option<MemoryId>,
    #[serde(default)]
    pub slot_facet: Option<MemoryId>,
    pub state_text: String,
    pub members: Vec<String>,
    pub claim_ids: Vec<MemoryId>,
    pub correction_ids: Vec<MemoryId>,
    pub rule_ids: Vec<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
    pub source_episode_ids: Vec<MemoryId>,
    #[serde(default)]
    pub source_sequence_no: Option<i64>,
    pub observed_at_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub projected_at_ms: i64,
    pub recorded_at_ms: i64,
    pub superseded_at_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DependencyTraceRecord {
    pub id: MemoryId,
    pub trace_key: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub rule_id: MemoryId,
    pub trigger_claim_id: MemoryId,
    #[serde(default)]
    pub prior_trigger_claim_id: Option<MemoryId>,
    pub derived_claim_id: MemoryId,
    pub target_subject_key: String,
    pub target_predicate_key: String,
    pub target_subject_entity_id: Option<MemoryId>,
    pub target_slot_id: Option<MemoryId>,
    pub target_subject: Option<String>,
    pub target_predicate: Option<String>,
    pub state_kind: StateRecordKind,
    pub hop: usize,
    pub parent_trace_ids: Vec<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
    pub source_episode_ids: Vec<MemoryId>,
    pub observed_at_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub projected_at_ms: i64,
    pub recorded_at_ms: i64,
    pub superseded_at_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalSlotRecord {
    pub id: MemoryId,
    pub slot_key: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub subject_key: String,
    pub predicate_key: String,
    pub subject_entity_id: Option<MemoryId>,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub source_claim_ids: Vec<MemoryId>,
    pub source_rule_ids: Vec<MemoryId>,
    pub source_entity_ids: Vec<MemoryId>,
    pub observed_at_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub projected_at_ms: i64,
    pub recorded_at_ms: i64,
    pub superseded_at_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotSurfaceAlias {
    pub subject: String,
    pub predicate: String,
}

/// A canonical slot an active `on_change` rule watches, plus the directly asserted state a later
/// transition would supersede.
///
/// `on_change` rules apply to every proven transition, so a slot stays repairable after it has
/// already changed once. The current state is the comparison baseline a proposed transition must
/// differ from, so a slot without directly asserted state is not repairable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairableTriggerSlot {
    pub slot_id: MemoryId,
    pub subject_key: String,
    pub predicate_key: String,
    pub subject_entity_id: Option<MemoryId>,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub current_value: Option<String>,
    pub current_state_text: String,
    pub current_valid_from_ms: Option<i64>,
    pub current_observed_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotTemporalState {
    pub state_kind: StateRecordKind,
    pub state_text: String,
    pub observed_at_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalSlotBindingContext {
    pub slot_id: MemoryId,
    pub subject: String,
    pub predicate: String,
    pub subject_entity_id: Option<MemoryId>,
    pub entity_type: Option<String>,
    pub canonical_entity_name: Option<String>,
    pub entity_aliases: Vec<String>,
    pub slot_aliases: Vec<SlotSurfaceAlias>,
    pub temporal_state: Vec<SlotTemporalState>,
    pub dependency_trigger_slot_ids: Vec<MemoryId>,
    pub dependency_target_slot_ids: Vec<MemoryId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotAliasInput {
    pub id: Option<MemoryId>,
    pub scope: MemoryScope,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub alias_subject: String,
    pub alias_predicate: String,
    pub canonical_slot_id: Option<MemoryId>,
    pub target_claim_id: Option<MemoryId>,
    pub source_claim_ids: Vec<MemoryId>,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotAliasRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub alias_subject_key: String,
    pub alias_predicate_key: String,
    pub alias_subject_entity_id: Option<MemoryId>,
    pub canonical_slot_id: MemoryId,
    pub source_claim_ids: Vec<MemoryId>,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub recorded_at_ms: i64,
    pub superseded_at_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub subject_id: Option<String>,
    pub profile_key: String,
    pub profile_text: String,
    pub value_json: Option<String>,
    pub evidence_claim_ids: Vec<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
    pub generated_at_ms: i64,
    pub generator_version: String,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub correction_watermark: i64,
}

/// Where an entity came from. Directory entities are authoritative; extracted ones start as
/// candidates until a human or a directory sync confirms them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityOrigin {
    Directory,
    #[default]
    Extracted,
    Manual,
}

fn default_entity_confirmed() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub entity_type: String,
    pub canonical_name: String,
    pub aliases: Vec<String>,
    pub source_claim_ids: Vec<MemoryId>,
    pub merge_parent_ids: Vec<MemoryId>,
    pub split_from_id: Option<MemoryId>,
    pub confidence: Option<f32>,
    #[serde(default)]
    pub origin: EntityOrigin,
    #[serde(default = "default_entity_confirmed")]
    pub confirmed: bool,
    #[serde(default)]
    pub external_source: Option<String>,
    #[serde(default)]
    pub external_id: Option<String>,
    #[serde(default)]
    pub merged_into_id: Option<MemoryId>,
}

/// One row of a directory export (HR, GitHub, CRM). Seeding is keyed on
/// `(external_source, external_id)`, so a re-export updates rather than duplicates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryEntityInput {
    pub external_source: String,
    pub external_id: String,
    pub entity_type: String,
    pub canonical_name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub policy_tags: Vec<String>,
}

/// A surface an alias key of a seeded entity already claimed for a different confirmed entity.
/// Both alias records stay active, so the surface reads as ambiguous instead of being stolen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityAliasCollision {
    pub alias_key: String,
    pub entity_id: MemoryId,
    pub existing_entity_id: MemoryId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedReport {
    pub entities: Vec<EntityRecord>,
    pub alias_collisions: Vec<EntityAliasCollision>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "resolution", content = "value", rename_all = "snake_case")]
pub enum EntityResolution {
    Confirmed(EntityRecord),
    Candidate(EntityRecord),
    Ambiguous(Vec<MemoryId>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeReport {
    pub from: MemoryId,
    pub into: MemoryId,
    pub claims_rebound: usize,
    pub rules_rebound: usize,
    pub slots_touched: Vec<MemoryId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityAliasRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub alias_key: String,
    pub entity_id: MemoryId,
    pub entity_type: String,
    pub source_claim_ids: Vec<MemoryId>,
    pub recorded_at_ms: i64,
    pub superseded_at_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub src_entity_id: MemoryId,
    pub dst_entity_id: MemoryId,
    pub relation_type: String,
    pub claim_id: Option<MemoryId>,
    pub source_span_ids: Vec<MemoryId>,
    pub valid_from_ms: Option<i64>,
    pub valid_to_ms: Option<i64>,
    pub confidence: Option<f32>,
}

pub fn active_at(status: MemoryStatus, temporal: &TemporalFields, at_ms: i64) -> bool {
    status.is_active_for_default_retrieval() && temporal.valid_at(at_ms)
}

pub fn canonical_slot_part(value: &str) -> String {
    let mut out = String::new();
    let mut needs_space = false;
    for ch in value.trim().chars().flat_map(char::to_lowercase) {
        if ch.is_alphanumeric() {
            if needs_space && !out.is_empty() {
                out.push(' ');
            }
            out.push(ch);
            needs_space = false;
        } else {
            needs_space = !out.is_empty();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_retrieval_only_accepts_active_status() {
        assert!(MemoryStatus::Active.is_active_for_default_retrieval());
        assert!(!MemoryStatus::Superseded.is_active_for_default_retrieval());
        assert!(!MemoryStatus::Tombstoned.is_active_for_default_retrieval());
        assert!(!MemoryStatus::Redacted.is_active_for_default_retrieval());
    }

    #[test]
    fn temporal_validity_is_inclusive_exclusive() {
        let temporal = TemporalFields {
            created_at_ms: 0,
            ingested_at_ms: 0,
            event_time_ms: None,
            valid_from_ms: Some(10),
            valid_to_ms: Some(20),
        };
        assert!(!temporal.valid_at(9));
        assert!(temporal.valid_at(10));
        assert!(temporal.valid_at(19));
        assert!(!temporal.valid_at(20));
    }

    #[test]
    fn active_filter_combines_status_and_time() {
        let temporal = TemporalFields {
            created_at_ms: 0,
            ingested_at_ms: 0,
            event_time_ms: None,
            valid_from_ms: Some(10),
            valid_to_ms: None,
        };
        assert!(active_at(MemoryStatus::Active, &temporal, 10));
        assert!(!active_at(MemoryStatus::Superseded, &temporal, 10));
        assert!(!active_at(MemoryStatus::Active, &temporal, 9));
    }

    #[test]
    fn scope_filter_matches_only_specified_dimensions() {
        let mut scope = MemoryScope::new("space");
        scope.user_id = Some("user_1".to_string());
        scope.project_id = Some("project_1".to_string());

        assert!(scope.matches_filter(&MemoryScope::new("space")));

        let mut matching = MemoryScope::new("space");
        matching.user_id = Some("user_1".to_string());
        assert!(scope.matches_filter(&matching));

        let mut other_user = MemoryScope::new("space");
        other_user.user_id = Some("user_2".to_string());
        assert!(!scope.matches_filter(&other_user));
        assert!(!scope.matches_filter(&MemoryScope::new("other")));
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OntologyValueType {
    #[default]
    Scalar,
    Set,
    Money,
    Date,
    Enum,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredicateDef {
    pub name: String,
    #[serde(default)]
    pub value_type: OntologyValueType,
    #[serde(default)]
    pub aliases: Vec<String>,
}

impl PredicateDef {
    pub fn new(name: &str, value_type: OntologyValueType, aliases: &[&str]) -> Self {
        Self {
            name: name.to_string(),
            value_type,
            aliases: aliases.iter().map(|alias| (*alias).to_string()).collect(),
        }
    }

    /// True when `surface` names this predicate after slot-part normalization.
    pub fn matches_surface(&self, surface_key: &str) -> bool {
        canonical_slot_part(&self.name) == surface_key
            || self
                .aliases
                .iter()
                .any(|alias| canonical_slot_part(alias) == surface_key)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityTypeDef {
    pub name: String,
    #[serde(default)]
    pub predicates: Vec<PredicateDef>,
}

/// A dependency that holds for every instance of a type, so it fires without ever being stated:
/// when `(E of trigger_type).trigger_predicate` changes, every `(X of target_type).target_predicate`
/// whose `X.via_predicate` currently names `E` gets `action` applied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuralRuleDef {
    pub trigger_type: String,
    pub trigger_predicate: String,
    pub target_type: String,
    pub target_predicate: String,
    pub via_predicate: String,
    pub action: RuleAction,
    #[serde(default)]
    pub value_template: Option<String>,
}

fn default_promote_open_after() -> u32 {
    3
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ontology {
    #[serde(default)]
    pub entity_types: Vec<EntityTypeDef>,
    #[serde(default)]
    pub structural_rules: Vec<StructuralRuleDef>,
    #[serde(default = "default_promote_open_after")]
    pub promote_open_after: u32,
}

impl Default for Ontology {
    fn default() -> Self {
        Self {
            entity_types: Vec::new(),
            structural_rules: Vec::new(),
            promote_open_after: default_promote_open_after(),
        }
    }
}

impl Ontology {
    /// The general schema every deployment starts from. Never installed automatically.
    pub fn core() -> Self {
        use OntologyValueType::{Date, Enum, Money, Scalar, Set};
        Self {
            entity_types: vec![
                EntityTypeDef {
                    name: "person".to_string(),
                    predicates: vec![
                        PredicateDef::new("role", Scalar, &["title", "position"]),
                        PredicateDef::new("manager", Scalar, &["reports_to", "boss"]),
                        PredicateDef::new("team", Scalar, &[]),
                        PredicateDef::new("location", Scalar, &["office", "based_in"]),
                    ],
                },
                EntityTypeDef {
                    name: "project".to_string(),
                    predicates: vec![
                        PredicateDef::new("owner", Scalar, &["lead", "dri"]),
                        PredicateDef::new("status", Enum, &[]),
                        PredicateDef::new("deadline", Date, &["due", "ship_date"]),
                        PredicateDef::new("members", Set, &["team_members"]),
                    ],
                },
                EntityTypeDef {
                    name: "vendor".to_string(),
                    predicates: vec![
                        PredicateDef::new("price", Money, &["cost", "rate"]),
                        PredicateDef::new("contract_end", Date, &[]),
                        PredicateDef::new("contact", Scalar, &["account_manager"]),
                    ],
                },
                EntityTypeDef {
                    name: "quote".to_string(),
                    predicates: vec![
                        PredicateDef::new("vendor", Scalar, &[]),
                        PredicateDef::new("amount", Money, &["total"]),
                    ],
                },
                EntityTypeDef {
                    name: "policy".to_string(),
                    predicates: vec![
                        PredicateDef::new("value", Scalar, &[]),
                        PredicateDef::new("effective", Date, &[]),
                    ],
                },
            ],
            structural_rules: vec![
                StructuralRuleDef {
                    trigger_type: "vendor".to_string(),
                    trigger_predicate: "price".to_string(),
                    target_type: "quote".to_string(),
                    target_predicate: "amount".to_string(),
                    via_predicate: "vendor".to_string(),
                    action: RuleAction::MarkUnsupported,
                    value_template: None,
                },
                StructuralRuleDef {
                    trigger_type: "person".to_string(),
                    trigger_predicate: "team".to_string(),
                    target_type: "project".to_string(),
                    target_predicate: "members".to_string(),
                    via_predicate: "members".to_string(),
                    action: RuleAction::MarkUnsupported,
                    value_template: None,
                },
            ],
            promote_open_after: default_promote_open_after(),
        }
    }

    pub fn entity_type(&self, name: &str) -> Option<&EntityTypeDef> {
        let key = canonical_slot_part(name);
        self.entity_types
            .iter()
            .find(|entity_type| canonical_slot_part(&entity_type.name) == key)
    }

    /// Maps a surface form to `(canonical predicate, value type)`. `None` = not in the schema.
    pub fn resolve_predicate(
        &self,
        entity_type: &str,
        surface: &str,
    ) -> Option<(String, OntologyValueType)> {
        let key = canonical_slot_part(surface);
        if key.is_empty() {
            return None;
        }
        self.entity_type(entity_type)?
            .predicates
            .iter()
            .find(|predicate| predicate.matches_surface(&key))
            .map(|predicate| (predicate.name.clone(), predicate.value_type))
    }

    pub fn structural_rules_triggered_by(
        &self,
        entity_type: &str,
        predicate: &str,
    ) -> Vec<StructuralRuleDef> {
        let type_key = canonical_slot_part(entity_type);
        let predicate_key = canonical_slot_part(predicate);
        self.structural_rules
            .iter()
            .filter(|rule| {
                canonical_slot_part(&rule.trigger_type) == type_key
                    && canonical_slot_part(&rule.trigger_predicate) == predicate_key
            })
            .cloned()
            .collect()
    }

    /// Merge by name: new predicates append to an existing type, new types are added, rules are
    /// appended once.
    pub fn merge(&mut self, entity_types: Vec<EntityTypeDef>, rules: Vec<StructuralRuleDef>) {
        for incoming in entity_types {
            let key = canonical_slot_part(&incoming.name);
            match self
                .entity_types
                .iter_mut()
                .find(|existing| canonical_slot_part(&existing.name) == key)
            {
                Some(existing) => {
                    for predicate in incoming.predicates {
                        let predicate_key = canonical_slot_part(&predicate.name);
                        if !existing
                            .predicates
                            .iter()
                            .any(|known| canonical_slot_part(&known.name) == predicate_key)
                        {
                            existing.predicates.push(predicate);
                        }
                    }
                }
                None => self.entity_types.push(incoming),
            }
        }
        for rule in rules {
            if !self.structural_rules.contains(&rule) {
                self.structural_rules.push(rule);
            }
        }
    }
}

/// One persisted schema registry per scope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OntologyRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub kind: String,
    pub ontology: Ontology,
    pub recorded_at_ms: i64,
}

/// A predicate seen on a typed entity but absent from the schema, counted until it is promoted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenPredicateRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub status: MemoryStatus,
    pub visibility: Visibility,
    pub policy_tags: Vec<String>,
    pub kind: String,
    pub entity_type: String,
    pub predicate_key: String,
    pub count: u32,
    pub recorded_at_ms: i64,
}

pub const ONTOLOGY_RECORD_KIND: &str = "ontology";
pub const OPEN_PREDICATE_RECORD_KIND: &str = "open_predicate";
/// Policy tag on a claim whose predicate is not (yet) in the installed schema.
pub const ONTOLOGY_OPEN_POLICY_TAG: &str = "ontology:open";
/// Policy tag on a rule materialized from an ontology structural dependency.
pub const ONTOLOGY_STRUCTURAL_POLICY_TAG: &str = "ontology:structural";
/// Policy tag on a rule whose endpoint predicate the installed schema does not know, so the
/// endpoint stays `Invalid` and the rule can never fire.
pub const ONTOLOGY_UNBOUND_POLICY_TAG: &str = "ontology:unbound";
