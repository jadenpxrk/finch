use crate::types::{
    ActorKind, ArtifactKind, ArtifactRecord, ClaimKind, ClaimPolarity, ClaimRecord,
    CorrectionAuthority, CorrectionOperation, CorrectionRecord, EdgeRecord, EntityRecord,
    EpisodeRecord, MemoryScope, MemoryStatus, ProfileRecord, ProvenanceRef,
    ResolvedRuleApplication, RuleAction, RuleRecord, RuleTargetMatch, SourceType, SpanRecord,
    Visibility,
};
use finch_types::{Doc, Status, Value, ZResult};
use serde::Serialize;

fn enum_name<T: Serialize>(value: T) -> Result<String, serde_json::Error> {
    let value = serde_json::to_value(value)?;
    Ok(value.as_str().unwrap_or_default().to_string())
}

fn json_string<T: Serialize>(value: &T) -> Result<Value, serde_json::Error> {
    Ok(Value::String(serde_json::to_string(value)?))
}

fn opt_string(value: &Option<String>) -> Value {
    value
        .as_ref()
        .map(|v| Value::String(v.clone()))
        .unwrap_or(Value::Null)
}

fn opt_i64(value: Option<i64>) -> Value {
    value.map(Value::I64).unwrap_or(Value::Null)
}

fn opt_f32(value: Option<f32>) -> Value {
    value.map(Value::F32).unwrap_or(Value::Null)
}

fn row_error(message: impl Into<String>) -> Status {
    Status::invalid_argument(format!("memory row decode failed: {}", message.into()))
}

fn required<'a>(doc: &'a Doc, field: &str) -> ZResult<&'a Value> {
    doc.fields
        .get(field)
        .ok_or_else(|| row_error(format!("missing `{field}`")))
}

fn required_string(doc: &Doc, field: &str) -> ZResult<String> {
    required(doc, field)?
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| row_error(format!("`{field}` is not a string")))
}

fn optional_string(doc: &Doc, field: &str) -> ZResult<Option<String>> {
    match doc.fields.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|v| Some(v.to_string()))
            .ok_or_else(|| row_error(format!("`{field}` is not a string or null"))),
    }
}

fn required_i64(doc: &Doc, field: &str) -> ZResult<i64> {
    required(doc, field)?
        .as_i64()
        .ok_or_else(|| row_error(format!("`{field}` is not an integer")))
}

fn optional_i64(doc: &Doc, field: &str) -> ZResult<Option<i64>> {
    match doc.fields.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_i64()
            .map(Some)
            .ok_or_else(|| row_error(format!("`{field}` is not an integer or null"))),
    }
}

fn optional_f32(doc: &Doc, field: &str) -> ZResult<Option<f32>> {
    match doc.fields.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f32()
            .map(Some)
            .ok_or_else(|| row_error(format!("`{field}` is not a float or null"))),
    }
}

fn json_vec<T: serde::de::DeserializeOwned>(doc: &Doc, field: &str) -> ZResult<Vec<T>> {
    let text = required_string(doc, field)?;
    serde_json::from_str(&text).map_err(|err| row_error(format!("`{field}` JSON: {err}")))
}

fn parse_status(value: &str) -> ZResult<MemoryStatus> {
    match value {
        "active" => Ok(MemoryStatus::Active),
        "superseded" => Ok(MemoryStatus::Superseded),
        "retracted" => Ok(MemoryStatus::Retracted),
        "tombstoned" => Ok(MemoryStatus::Tombstoned),
        "expired" => Ok(MemoryStatus::Expired),
        "redacted" => Ok(MemoryStatus::Redacted),
        other => Err(row_error(format!("unknown status `{other}`"))),
    }
}

fn parse_rule_action(value: &str) -> ZResult<RuleAction> {
    match value {
        "derive_value" => Ok(RuleAction::DeriveValue),
        "mark_unsupported" => Ok(RuleAction::MarkUnsupported),
        other => Err(row_error(format!("unknown rule action `{other}`"))),
    }
}

fn parse_rule_target_match(value: Option<String>) -> ZResult<RuleTargetMatch> {
    match value.as_deref().unwrap_or("exact_slot") {
        "exact_slot" => Ok(RuleTargetMatch::ExactSlot),
        "any_active_slot_for_subject" => Ok(RuleTargetMatch::AnyActiveSlotForSubject),
        other => Err(row_error(format!("unknown rule target_match `{other}`"))),
    }
}

fn parse_visibility(value: &str) -> ZResult<Visibility> {
    match value {
        "private" => Ok(Visibility::Private),
        "shared" => Ok(Visibility::Shared),
        "system" => Ok(Visibility::System),
        "tool" => Ok(Visibility::Tool),
        other => Err(row_error(format!("unknown visibility `{other}`"))),
    }
}

fn parse_source_type(value: &str) -> ZResult<SourceType> {
    match value {
        "episode" => Ok(SourceType::Episode),
        "artifact" => Ok(SourceType::Artifact),
        other => Err(row_error(format!("unknown source_type `{other}`"))),
    }
}

fn parse_enum<T: serde::de::DeserializeOwned>(field: &str, value: &str) -> ZResult<T> {
    serde_json::from_value(serde_json::Value::String(value.to_string()))
        .map_err(|err| row_error(format!("`{field}` enum: {err}")))
}

fn set_scope(
    doc: Doc,
    scope: &MemoryScope,
    visibility: Visibility,
    policy_tags: &[String],
) -> Result<Doc, serde_json::Error> {
    Ok(doc
        .set("space_id", Value::String(scope.space_id.clone()))
        .set("tenant_id", opt_string(&scope.tenant_id))
        .set("user_id", opt_string(&scope.user_id))
        .set("agent_id", opt_string(&scope.agent_id))
        .set("project_id", opt_string(&scope.project_id))
        .set("thread_id", opt_string(&scope.thread_id))
        .set("visibility", Value::String(visibility.as_str().to_string()))
        .set("policy_tags_json", json_string(&policy_tags)?))
}

fn set_status(doc: Doc, status: MemoryStatus) -> Doc {
    doc.set("status", Value::String(status.as_str().to_string()))
}

pub fn episode_doc(record: &EpisodeRecord) -> Result<Doc, serde_json::Error> {
    let doc = set_scope(
        Doc::new(record.id.clone()).set("id", Value::String(record.id.clone())),
        &record.scope,
        record.visibility,
        &record.policy_tags,
    )?;
    Ok(set_status(doc, record.status)
        .set("source_kind", Value::String(enum_name(record.source_kind)?))
        .set("actor_kind", Value::String(enum_name(record.actor)?))
        .set("sequence_no", Value::I64(record.sequence_no))
        .set("created_at_ms", Value::I64(record.temporal.created_at_ms))
        .set("ingested_at_ms", Value::I64(record.temporal.ingested_at_ms))
        .set("event_time_ms", opt_i64(record.temporal.event_time_ms))
        .set("valid_from_ms", opt_i64(record.temporal.valid_from_ms))
        .set("valid_to_ms", opt_i64(record.temporal.valid_to_ms))
        .set("raw_text", Value::String(record.raw_text.clone()))
        .set("blob_ref", opt_string(&record.blob_ref))
        .set("mime_type", opt_string(&record.mime_type))
        .set("content_hash", Value::String(record.content_hash.clone()))
        .set("parent_ids_json", json_string(&record.causal_parent_ids)?)
        .set("metadata_json", opt_string(&record.metadata_json)))
}

pub fn artifact_doc(record: &ArtifactRecord) -> Result<Doc, serde_json::Error> {
    let doc = set_scope(
        Doc::new(record.id.clone()).set("id", Value::String(record.id.clone())),
        &record.scope,
        record.visibility,
        &record.policy_tags,
    )?;
    Ok(set_status(doc, record.status)
        .set(
            "artifact_kind",
            Value::String(enum_name(record.artifact_kind)?),
        )
        .set("title", Value::String(record.title.clone()))
        .set("uri", opt_string(&record.uri))
        .set("blob_ref", opt_string(&record.blob_ref))
        .set("mime_type", opt_string(&record.mime_type))
        .set("content_hash", Value::String(record.content_hash.clone()))
        .set("source_created_ms", opt_i64(record.source_created_at_ms))
        .set("source_modified_ms", opt_i64(record.source_modified_at_ms))
        .set("created_at_ms", Value::I64(record.created_at_ms))
        .set("ingested_at_ms", Value::I64(record.ingested_at_ms))
        .set("valid_from_ms", opt_i64(record.valid_from_ms))
        .set("valid_to_ms", opt_i64(record.valid_to_ms))
        .set("extracted_text_ref", opt_string(&record.extracted_text_ref))
        .set("metadata_json", opt_string(&record.metadata_json)))
}

pub fn artifact_from_doc(doc: &Doc) -> ZResult<ArtifactRecord> {
    let scope = MemoryScope {
        space_id: required_string(doc, "space_id")?,
        tenant_id: optional_string(doc, "tenant_id")?,
        user_id: optional_string(doc, "user_id")?,
        agent_id: optional_string(doc, "agent_id")?,
        project_id: optional_string(doc, "project_id")?,
        thread_id: optional_string(doc, "thread_id")?,
    };
    let artifact_kind = required_string(doc, "artifact_kind")?;
    Ok(ArtifactRecord {
        id: required_string(doc, "id")?,
        scope,
        status: parse_status(&required_string(doc, "status")?)?,
        visibility: parse_visibility(&required_string(doc, "visibility")?)?,
        policy_tags: json_vec(doc, "policy_tags_json")?,
        artifact_kind: parse_enum::<ArtifactKind>("artifact_kind", &artifact_kind)?,
        title: required_string(doc, "title")?,
        uri: optional_string(doc, "uri")?,
        blob_ref: optional_string(doc, "blob_ref")?,
        mime_type: optional_string(doc, "mime_type")?,
        content_hash: required_string(doc, "content_hash")?,
        source_created_at_ms: optional_i64(doc, "source_created_ms")?,
        source_modified_at_ms: optional_i64(doc, "source_modified_ms")?,
        created_at_ms: required_i64(doc, "created_at_ms")?,
        ingested_at_ms: required_i64(doc, "ingested_at_ms")?,
        valid_from_ms: optional_i64(doc, "valid_from_ms")?,
        valid_to_ms: optional_i64(doc, "valid_to_ms")?,
        extracted_text_ref: optional_string(doc, "extracted_text_ref")?,
        metadata_json: optional_string(doc, "metadata_json")?,
    })
}

pub fn span_doc(record: &SpanRecord, embedding: Option<&[f32]>) -> Result<Doc, serde_json::Error> {
    let doc = set_scope(
        Doc::new(record.id.clone()).set("id", Value::String(record.id.clone())),
        &record.scope,
        record.visibility,
        &record.policy_tags,
    )?;
    let embedding = embedding
        .map(|items| Value::VecF32(items.to_vec()))
        .unwrap_or(Value::Null);
    Ok(set_status(doc, record.status)
        .set("source_type", Value::String(enum_name(record.source_type)?))
        .set("source_id", Value::String(record.source_id.clone()))
        .set("byte_start", Value::I64(record.byte_start))
        .set("byte_end", Value::I64(record.byte_end))
        .set("char_start", Value::I64(record.char_start))
        .set("char_end", Value::I64(record.char_end))
        .set("token_start", opt_i64(record.token_start))
        .set("token_end", opt_i64(record.token_end))
        .set("span_index", Value::I64(record.span_index))
        .set("text", Value::String(record.text.clone()))
        .set("text_hash", Value::String(record.text_hash.clone()))
        .set(
            "chunker_version",
            Value::String(record.chunker_version.clone()),
        )
        .set("embedding_model", opt_string(&record.embedding_model))
        .set("embedding_version", opt_string(&record.embedding_version))
        .set("lexical_text", Value::String(record.lexical_text.clone()))
        .set("created_at_ms", Value::I64(record.created_at_ms))
        .set("valid_from_ms", opt_i64(record.valid_from_ms))
        .set("valid_to_ms", opt_i64(record.valid_to_ms))
        .set("provenance_json", json_string(&record.provenance)?)
        .set("embedding", embedding))
}

pub fn span_from_doc(doc: &Doc) -> ZResult<SpanRecord> {
    let scope = MemoryScope {
        space_id: required_string(doc, "space_id")?,
        tenant_id: optional_string(doc, "tenant_id")?,
        user_id: optional_string(doc, "user_id")?,
        agent_id: optional_string(doc, "agent_id")?,
        project_id: optional_string(doc, "project_id")?,
        thread_id: optional_string(doc, "thread_id")?,
    };
    Ok(SpanRecord {
        id: required_string(doc, "id")?,
        scope,
        status: parse_status(&required_string(doc, "status")?)?,
        visibility: parse_visibility(&required_string(doc, "visibility")?)?,
        policy_tags: json_vec(doc, "policy_tags_json")?,
        source_type: parse_source_type(&required_string(doc, "source_type")?)?,
        source_id: required_string(doc, "source_id")?,
        byte_start: required_i64(doc, "byte_start")?,
        byte_end: required_i64(doc, "byte_end")?,
        char_start: required_i64(doc, "char_start")?,
        char_end: required_i64(doc, "char_end")?,
        token_start: optional_i64(doc, "token_start")?,
        token_end: optional_i64(doc, "token_end")?,
        span_index: required_i64(doc, "span_index")?,
        text: required_string(doc, "text")?,
        text_hash: required_string(doc, "text_hash")?,
        chunker_version: required_string(doc, "chunker_version")?,
        embedding_model: optional_string(doc, "embedding_model")?,
        embedding_version: optional_string(doc, "embedding_version")?,
        lexical_text: required_string(doc, "lexical_text")?,
        created_at_ms: required_i64(doc, "created_at_ms")?,
        valid_from_ms: optional_i64(doc, "valid_from_ms")?,
        valid_to_ms: optional_i64(doc, "valid_to_ms")?,
        provenance: json_vec::<ProvenanceRef>(doc, "provenance_json")?,
    })
}

pub fn correction_doc(record: &CorrectionRecord) -> Result<Doc, serde_json::Error> {
    let doc = set_scope(
        Doc::new(record.id.clone()).set("id", Value::String(record.id.clone())),
        &record.scope,
        record.visibility,
        &record.policy_tags,
    )?;
    Ok(set_status(doc, record.status)
        .set("operation", Value::String(enum_name(record.operation)?))
        .set("target_type", Value::String(record.target_type.clone()))
        .set("target_ids", Value::ArrayString(record.target_ids.clone()))
        .set("target_ids_json", json_string(&record.target_ids)?)
        .set("target_selector", opt_string(&record.target_selector))
        .set("new_value", opt_string(&record.new_value))
        .set("reason", opt_string(&record.reason))
        .set("actor_kind", Value::String(enum_name(record.actor)?))
        .set("authority", Value::String(enum_name(record.authority)?))
        .set("created_at_ms", Value::I64(record.created_at_ms))
        .set("effective_at_ms", Value::I64(record.effective_at_ms))
        .set("applies_from_ms", opt_i64(record.applies_valid_from_ms))
        .set("applies_to_ms", opt_i64(record.applies_valid_to_ms))
        .set("cascade_policy", opt_string(&record.cascade_policy))
        .set("metadata_json", opt_string(&record.metadata_json)))
}

pub fn claim_doc(
    record: &ClaimRecord,
    embedding: Option<&[f32]>,
) -> Result<Doc, serde_json::Error> {
    let doc = set_scope(
        Doc::new(record.id.clone()).set("id", Value::String(record.id.clone())),
        &record.scope,
        record.visibility,
        &record.policy_tags,
    )?;
    let embedding = embedding
        .map(|items| Value::VecF32(items.to_vec()))
        .unwrap_or(Value::Null);
    Ok(set_status(doc, record.status)
        .set("claim_text", Value::String(record.claim_text.clone()))
        .set("subject", opt_string(&record.subject))
        .set("predicate", opt_string(&record.predicate))
        .set("object_value", opt_string(&record.object_value))
        .set("claim_kind", Value::String(enum_name(record.claim_kind)?))
        .set("polarity", Value::String(enum_name(record.polarity)?))
        .set("source_spans_json", json_string(&record.source_span_ids)?)
        .set("source_eps_json", json_string(&record.source_episode_ids)?)
        .set("asserted_by", Value::String(record.asserted_by.clone()))
        .set("extractor_version", opt_string(&record.extractor_version))
        .set("confidence", opt_f32(record.confidence))
        .set("observed_at_ms", Value::I64(record.observed_at_ms))
        .set("valid_from_ms", opt_i64(record.valid_from_ms))
        .set("valid_to_ms", opt_i64(record.valid_to_ms))
        .set("correction_ids_json", json_string(&record.correction_ids)?)
        .set("embedding", embedding))
}

pub fn claim_from_doc(doc: &Doc) -> ZResult<ClaimRecord> {
    let scope = MemoryScope {
        space_id: required_string(doc, "space_id")?,
        tenant_id: optional_string(doc, "tenant_id")?,
        user_id: optional_string(doc, "user_id")?,
        agent_id: optional_string(doc, "agent_id")?,
        project_id: optional_string(doc, "project_id")?,
        thread_id: optional_string(doc, "thread_id")?,
    };
    let claim_kind = required_string(doc, "claim_kind")?;
    let polarity = required_string(doc, "polarity")?;
    Ok(ClaimRecord {
        id: required_string(doc, "id")?,
        scope,
        status: parse_status(&required_string(doc, "status")?)?,
        visibility: parse_visibility(&required_string(doc, "visibility")?)?,
        policy_tags: json_vec(doc, "policy_tags_json")?,
        claim_text: required_string(doc, "claim_text")?,
        subject: optional_string(doc, "subject")?,
        predicate: optional_string(doc, "predicate")?,
        object_value: optional_string(doc, "object_value")?,
        claim_kind: parse_enum::<ClaimKind>("claim_kind", &claim_kind)?,
        polarity: parse_enum::<ClaimPolarity>("polarity", &polarity)?,
        source_span_ids: json_vec(doc, "source_spans_json")?,
        source_episode_ids: json_vec(doc, "source_eps_json")?,
        asserted_by: required_string(doc, "asserted_by")?,
        extractor_version: optional_string(doc, "extractor_version")?,
        confidence: optional_f32(doc, "confidence")?,
        observed_at_ms: required_i64(doc, "observed_at_ms")?,
        valid_from_ms: optional_i64(doc, "valid_from_ms")?,
        valid_to_ms: optional_i64(doc, "valid_to_ms")?,
        correction_ids: json_vec(doc, "correction_ids_json")?,
    })
}

pub fn rule_doc(record: &RuleRecord) -> Result<Doc, serde_json::Error> {
    let doc = set_scope(
        Doc::new(record.id.clone()).set("id", Value::String(record.id.clone())),
        &record.scope,
        record.visibility,
        &record.policy_tags,
    )?;
    Ok(set_status(doc, record.status)
        .set(
            "trigger_subject_key",
            Value::String(record.trigger_subject_key.clone()),
        )
        .set(
            "trigger_predicate_key",
            Value::String(record.trigger_predicate_key.clone()),
        )
        .set(
            "target_subject_key",
            Value::String(record.target_subject_key.clone()),
        )
        .set(
            "target_predicate_key",
            Value::String(record.target_predicate_key.clone()),
        )
        .set("trigger_subject", opt_string(&record.trigger_subject))
        .set("trigger_predicate", opt_string(&record.trigger_predicate))
        .set("target_subject", opt_string(&record.target_subject))
        .set("target_predicate", opt_string(&record.target_predicate))
        .set(
            "target_match",
            Value::String(record.target_match.as_str().to_string()),
        )
        .set("action", Value::String(record.action.as_str().to_string()))
        .set("value_template", opt_string(&record.value_template))
        .set("value", opt_string(&record.value))
        .set(
            "source_span_ids_json",
            json_string(&record.source_span_ids)?,
        )
        .set("source_eps_json", json_string(&record.source_episode_ids)?)
        .set("valid_from_ms", opt_i64(record.valid_from_ms))
        .set("valid_to_ms", opt_i64(record.valid_to_ms))
        .set("confidence", opt_f32(record.confidence)))
}

pub fn rule_from_doc(doc: &Doc) -> ZResult<RuleRecord> {
    let scope = MemoryScope {
        space_id: required_string(doc, "space_id")?,
        tenant_id: optional_string(doc, "tenant_id")?,
        user_id: optional_string(doc, "user_id")?,
        agent_id: optional_string(doc, "agent_id")?,
        project_id: optional_string(doc, "project_id")?,
        thread_id: optional_string(doc, "thread_id")?,
    };
    Ok(RuleRecord {
        id: required_string(doc, "id")?,
        scope,
        status: parse_status(&required_string(doc, "status")?)?,
        visibility: parse_visibility(&required_string(doc, "visibility")?)?,
        policy_tags: json_vec(doc, "policy_tags_json")?,
        trigger_subject_key: required_string(doc, "trigger_subject_key")?,
        trigger_predicate_key: required_string(doc, "trigger_predicate_key")?,
        target_subject_key: required_string(doc, "target_subject_key")?,
        target_predicate_key: required_string(doc, "target_predicate_key")?,
        trigger_subject: optional_string(doc, "trigger_subject")?,
        trigger_predicate: optional_string(doc, "trigger_predicate")?,
        target_subject: optional_string(doc, "target_subject")?,
        target_predicate: optional_string(doc, "target_predicate")?,
        target_match: parse_rule_target_match(optional_string(doc, "target_match")?)?,
        action: parse_rule_action(&required_string(doc, "action")?)?,
        value_template: optional_string(doc, "value_template")?,
        value: optional_string(doc, "value")?,
        source_span_ids: json_vec(doc, "source_span_ids_json")?,
        source_episode_ids: json_vec(doc, "source_eps_json")?,
        valid_from_ms: optional_i64(doc, "valid_from_ms")?,
        valid_to_ms: optional_i64(doc, "valid_to_ms")?,
        confidence: optional_f32(doc, "confidence")?,
    })
}

pub fn profile_doc(record: &ProfileRecord) -> Result<Doc, serde_json::Error> {
    let doc = set_scope(
        Doc::new(record.id.clone()).set("id", Value::String(record.id.clone())),
        &record.scope,
        record.visibility,
        &record.policy_tags,
    )?;
    Ok(set_status(doc, record.status)
        .set("subject_id", opt_string(&record.subject_id))
        .set("profile_key", Value::String(record.profile_key.clone()))
        .set("profile_text", Value::String(record.profile_text.clone()))
        .set("value_json", opt_string(&record.value_json))
        .set(
            "evidence_claims_json",
            json_string(&record.evidence_claim_ids)?,
        )
        .set("source_spans_json", json_string(&record.source_span_ids)?)
        .set("generated_at_ms", Value::I64(record.generated_at_ms))
        .set(
            "generator_version",
            Value::String(record.generator_version.clone()),
        )
        .set("valid_from_ms", opt_i64(record.valid_from_ms))
        .set("valid_to_ms", opt_i64(record.valid_to_ms))
        .set(
            "correction_watermark",
            Value::I64(record.correction_watermark),
        ))
}

pub fn profile_from_doc(doc: &Doc) -> ZResult<ProfileRecord> {
    let scope = MemoryScope {
        space_id: required_string(doc, "space_id")?,
        tenant_id: optional_string(doc, "tenant_id")?,
        user_id: optional_string(doc, "user_id")?,
        agent_id: optional_string(doc, "agent_id")?,
        project_id: optional_string(doc, "project_id")?,
        thread_id: optional_string(doc, "thread_id")?,
    };
    Ok(ProfileRecord {
        id: required_string(doc, "id")?,
        scope,
        status: parse_status(&required_string(doc, "status")?)?,
        visibility: parse_visibility(&required_string(doc, "visibility")?)?,
        policy_tags: json_vec(doc, "policy_tags_json")?,
        subject_id: optional_string(doc, "subject_id")?,
        profile_key: required_string(doc, "profile_key")?,
        profile_text: required_string(doc, "profile_text")?,
        value_json: optional_string(doc, "value_json")?,
        evidence_claim_ids: json_vec(doc, "evidence_claims_json")?,
        source_span_ids: json_vec(doc, "source_spans_json")?,
        generated_at_ms: required_i64(doc, "generated_at_ms")?,
        generator_version: required_string(doc, "generator_version")?,
        valid_from_ms: optional_i64(doc, "valid_from_ms")?,
        valid_to_ms: optional_i64(doc, "valid_to_ms")?,
        correction_watermark: required_i64(doc, "correction_watermark")?,
    })
}

pub fn entity_doc(
    record: &EntityRecord,
    embedding: Option<&[f32]>,
) -> Result<Doc, serde_json::Error> {
    let doc = set_scope(
        Doc::new(record.id.clone()).set("id", Value::String(record.id.clone())),
        &record.scope,
        record.visibility,
        &record.policy_tags,
    )?;
    let embedding = embedding
        .map(|items| Value::VecF32(items.to_vec()))
        .unwrap_or(Value::Null);
    Ok(set_status(doc, record.status)
        .set("entity_type", Value::String(record.entity_type.clone()))
        .set(
            "canonical_name",
            Value::String(record.canonical_name.clone()),
        )
        .set("aliases_json", json_string(&record.aliases)?)
        .set("source_claims_json", json_string(&record.source_claim_ids)?)
        .set("merge_parents_json", json_string(&record.merge_parent_ids)?)
        .set("split_from_id", opt_string(&record.split_from_id))
        .set("confidence", opt_f32(record.confidence))
        .set("embedding", embedding))
}

pub fn entity_from_doc(doc: &Doc) -> ZResult<EntityRecord> {
    let scope = MemoryScope {
        space_id: required_string(doc, "space_id")?,
        tenant_id: optional_string(doc, "tenant_id")?,
        user_id: optional_string(doc, "user_id")?,
        agent_id: optional_string(doc, "agent_id")?,
        project_id: optional_string(doc, "project_id")?,
        thread_id: optional_string(doc, "thread_id")?,
    };
    Ok(EntityRecord {
        id: required_string(doc, "id")?,
        scope,
        status: parse_status(&required_string(doc, "status")?)?,
        visibility: parse_visibility(&required_string(doc, "visibility")?)?,
        policy_tags: json_vec(doc, "policy_tags_json")?,
        entity_type: required_string(doc, "entity_type")?,
        canonical_name: required_string(doc, "canonical_name")?,
        aliases: json_vec(doc, "aliases_json")?,
        source_claim_ids: json_vec(doc, "source_claims_json")?,
        merge_parent_ids: json_vec(doc, "merge_parents_json")?,
        split_from_id: optional_string(doc, "split_from_id")?,
        confidence: optional_f32(doc, "confidence")?,
    })
}

pub fn edge_doc(record: &EdgeRecord) -> Result<Doc, serde_json::Error> {
    let doc = set_scope(
        Doc::new(record.id.clone()).set("id", Value::String(record.id.clone())),
        &record.scope,
        record.visibility,
        &record.policy_tags,
    )?;
    Ok(set_status(doc, record.status)
        .set("src_entity_id", Value::String(record.src_entity_id.clone()))
        .set("dst_entity_id", Value::String(record.dst_entity_id.clone()))
        .set("relation_type", Value::String(record.relation_type.clone()))
        .set("claim_id", opt_string(&record.claim_id))
        .set("source_spans_json", json_string(&record.source_span_ids)?)
        .set("valid_from_ms", opt_i64(record.valid_from_ms))
        .set("valid_to_ms", opt_i64(record.valid_to_ms))
        .set("confidence", opt_f32(record.confidence)))
}

pub fn edge_from_doc(doc: &Doc) -> ZResult<EdgeRecord> {
    let scope = MemoryScope {
        space_id: required_string(doc, "space_id")?,
        tenant_id: optional_string(doc, "tenant_id")?,
        user_id: optional_string(doc, "user_id")?,
        agent_id: optional_string(doc, "agent_id")?,
        project_id: optional_string(doc, "project_id")?,
        thread_id: optional_string(doc, "thread_id")?,
    };
    Ok(EdgeRecord {
        id: required_string(doc, "id")?,
        scope,
        status: parse_status(&required_string(doc, "status")?)?,
        visibility: parse_visibility(&required_string(doc, "visibility")?)?,
        policy_tags: json_vec(doc, "policy_tags_json")?,
        src_entity_id: required_string(doc, "src_entity_id")?,
        dst_entity_id: required_string(doc, "dst_entity_id")?,
        relation_type: required_string(doc, "relation_type")?,
        claim_id: optional_string(doc, "claim_id")?,
        source_span_ids: json_vec(doc, "source_spans_json")?,
        valid_from_ms: optional_i64(doc, "valid_from_ms")?,
        valid_to_ms: optional_i64(doc, "valid_to_ms")?,
        confidence: optional_f32(doc, "confidence")?,
    })
}

pub fn correction_from_doc(doc: &Doc) -> ZResult<CorrectionRecord> {
    let scope = MemoryScope {
        space_id: required_string(doc, "space_id")?,
        tenant_id: optional_string(doc, "tenant_id")?,
        user_id: optional_string(doc, "user_id")?,
        agent_id: optional_string(doc, "agent_id")?,
        project_id: optional_string(doc, "project_id")?,
        thread_id: optional_string(doc, "thread_id")?,
    };
    let operation = required_string(doc, "operation")?;
    let actor = required_string(doc, "actor_kind")?;
    let authority = required_string(doc, "authority")?;
    Ok(CorrectionRecord {
        id: required_string(doc, "id")?,
        scope,
        status: parse_status(&required_string(doc, "status")?)?,
        visibility: parse_visibility(&required_string(doc, "visibility")?)?,
        policy_tags: json_vec(doc, "policy_tags_json")?,
        operation: parse_enum::<CorrectionOperation>("operation", &operation)?,
        target_type: required_string(doc, "target_type")?,
        target_ids: json_vec(doc, "target_ids_json")?,
        target_selector: optional_string(doc, "target_selector")?,
        new_value: optional_string(doc, "new_value")?,
        reason: optional_string(doc, "reason")?,
        actor: parse_enum::<ActorKind>("actor_kind", &actor)?,
        authority: parse_enum::<CorrectionAuthority>("authority", &authority)?,
        created_at_ms: required_i64(doc, "created_at_ms")?,
        effective_at_ms: required_i64(doc, "effective_at_ms")?,
        applies_valid_from_ms: optional_i64(doc, "applies_from_ms")?,
        applies_valid_to_ms: optional_i64(doc, "applies_to_ms")?,
        cascade_policy: optional_string(doc, "cascade_policy")?,
        metadata_json: optional_string(doc, "metadata_json")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{
        artifact_schema, claim_schema, correction_schema, edge_schema, entity_schema,
        episode_schema, profile_schema, span_schema,
    };
    use crate::types::{
        ActorKind, ArtifactKind, ClaimKind, ClaimPolarity, CorrectionAuthority,
        CorrectionOperation, MemoryStatus, SourceKind, SourceType, TemporalFields,
    };

    fn scope() -> MemoryScope {
        let mut scope = MemoryScope::new("default");
        scope.user_id = Some("user_1".to_string());
        scope.thread_id = Some("thread_1".to_string());
        scope
    }

    fn temporal() -> TemporalFields {
        TemporalFields {
            created_at_ms: 1,
            ingested_at_ms: 2,
            event_time_ms: Some(1),
            valid_from_ms: Some(1),
            valid_to_ms: None,
        }
    }

    #[test]
    fn episode_doc_validates_against_schema() {
        let record = EpisodeRecord {
            id: "ep_1".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: vec!["local".to_string()],
            source_kind: SourceKind::UserMessage,
            actor: ActorKind::User,
            sequence_no: 1,
            temporal: temporal(),
            raw_text: "Remember that the repo uses Rust.".to_string(),
            blob_ref: None,
            mime_type: Some("text/plain".to_string()),
            content_hash: "hash_1".to_string(),
            causal_parent_ids: Vec::new(),
            metadata_json: None,
        };
        let doc = episode_doc(&record).unwrap();
        doc.validate(&episode_schema(), false).unwrap();
    }

    #[test]
    fn span_doc_validates_with_embedding() {
        let record = SpanRecord {
            id: "span_1".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            source_type: SourceType::Episode,
            source_id: "ep_1".to_string(),
            byte_start: 0,
            byte_end: 12,
            char_start: 0,
            char_end: 12,
            token_start: None,
            token_end: None,
            span_index: 0,
            text: "Rust repo".to_string(),
            text_hash: "hash_2".to_string(),
            chunker_version: "v1".to_string(),
            embedding_model: Some("test".to_string()),
            embedding_version: Some("1".to_string()),
            lexical_text: "rust repo".to_string(),
            created_at_ms: 3,
            valid_from_ms: Some(3),
            valid_to_ms: None,
            provenance: Vec::new(),
        };
        let doc = span_doc(&record, Some(&[0.0, 1.0, 0.0])).unwrap();
        doc.validate(&span_schema(3), false).unwrap();
    }

    #[test]
    fn span_from_doc_round_trips_scalar_fields() {
        let record = SpanRecord {
            id: "span_1".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: vec!["local".to_string()],
            source_type: SourceType::Episode,
            source_id: "ep_1".to_string(),
            byte_start: 0,
            byte_end: 12,
            char_start: 0,
            char_end: 12,
            token_start: Some(0),
            token_end: Some(3),
            span_index: 0,
            text: "Rust repo".to_string(),
            text_hash: "hash_2".to_string(),
            chunker_version: "v1".to_string(),
            embedding_model: Some("test".to_string()),
            embedding_version: Some("1".to_string()),
            lexical_text: "rust repo".to_string(),
            created_at_ms: 3,
            valid_from_ms: Some(3),
            valid_to_ms: None,
            provenance: Vec::new(),
        };
        let doc = span_doc(&record, Some(&[0.0, 1.0, 0.0])).unwrap();
        assert_eq!(span_from_doc(&doc).unwrap(), record);
    }

    #[test]
    fn artifact_doc_validates_against_schema() {
        let record = ArtifactRecord {
            id: "art_1".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Tool,
            policy_tags: vec!["repo".to_string()],
            artifact_kind: ArtifactKind::File,
            title: "README.md".to_string(),
            uri: Some("file:///repo/README.md".to_string()),
            blob_ref: None,
            mime_type: Some("text/markdown".to_string()),
            content_hash: "hash_3".to_string(),
            source_created_at_ms: None,
            source_modified_at_ms: Some(4),
            created_at_ms: 5,
            ingested_at_ms: 5,
            valid_from_ms: Some(5),
            valid_to_ms: None,
            extracted_text_ref: None,
            metadata_json: None,
        };
        let doc = artifact_doc(&record).unwrap();
        doc.validate(&artifact_schema(), false).unwrap();
        assert_eq!(artifact_from_doc(&doc).unwrap(), record);
    }

    #[test]
    fn correction_doc_validates_against_schema() {
        let record = CorrectionRecord {
            id: "corr_1".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Tombstone,
            target_type: "span".to_string(),
            target_ids: vec!["span_1".to_string()],
            target_selector: None,
            new_value: None,
            reason: Some("user requested forgetting".to_string()),
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            created_at_ms: 10,
            effective_at_ms: 10,
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        };
        let doc = correction_doc(&record).unwrap();
        doc.validate(&correction_schema(), false).unwrap();
        assert_eq!(correction_from_doc(&doc).unwrap(), record);
    }

    #[test]
    fn claim_doc_validates_and_round_trips() {
        let record = ClaimRecord {
            id: "claim_1".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: vec!["manual".to_string()],
            claim_text: "User prefers concise Rust explanations.".to_string(),
            subject: Some("user".to_string()),
            predicate: Some("prefers".to_string()),
            object_value: Some("concise Rust explanations".to_string()),
            claim_kind: ClaimKind::Preference,
            polarity: ClaimPolarity::Affirmative,
            source_span_ids: vec!["span_1".to_string()],
            source_episode_ids: vec!["ep_1".to_string()],
            asserted_by: "user".to_string(),
            extractor_version: None,
            confidence: Some(1.0),
            observed_at_ms: 10,
            valid_from_ms: Some(10),
            valid_to_ms: None,
            correction_ids: Vec::new(),
        };
        let doc = claim_doc(&record, Some(&[1.0, 0.0, 0.0])).unwrap();
        doc.validate(&claim_schema(3), false).unwrap();
        assert_eq!(claim_from_doc(&doc).unwrap(), record);
    }

    #[test]
    fn profile_doc_validates_and_round_trips() {
        let record = ProfileRecord {
            id: "profile_1".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            subject_id: Some("user_1".to_string()),
            profile_key: "style".to_string(),
            profile_text: "Prefers compact Rust examples.".to_string(),
            value_json: Some(r#""compact""#.to_string()),
            evidence_claim_ids: vec!["claim_1".to_string()],
            source_span_ids: vec!["span_1".to_string()],
            generated_at_ms: 20,
            generator_version: "manual".to_string(),
            valid_from_ms: Some(20),
            valid_to_ms: None,
            correction_watermark: 20,
        };
        let doc = profile_doc(&record).unwrap();
        doc.validate(&profile_schema(), false).unwrap();
        assert_eq!(profile_from_doc(&doc).unwrap(), record);
    }

    #[test]
    fn entity_and_edge_docs_validate_and_round_trip() {
        let entity = EntityRecord {
            id: "entity_1".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            entity_type: "project".to_string(),
            canonical_name: "Finch".to_string(),
            aliases: vec!["finch-db".to_string()],
            source_claim_ids: vec!["claim_1".to_string()],
            merge_parent_ids: Vec::new(),
            split_from_id: None,
            confidence: Some(0.9),
        };
        let doc = entity_doc(&entity, Some(&[1.0, 0.0, 0.0])).unwrap();
        doc.validate(&entity_schema(3), false).unwrap();
        assert_eq!(entity_from_doc(&doc).unwrap(), entity);

        let edge = EdgeRecord {
            id: "edge_1".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            src_entity_id: "entity_1".to_string(),
            dst_entity_id: "entity_2".to_string(),
            relation_type: "mentions".to_string(),
            claim_id: Some("claim_1".to_string()),
            source_span_ids: vec!["span_1".to_string()],
            valid_from_ms: Some(10),
            valid_to_ms: None,
            confidence: Some(0.8),
        };
        let doc = edge_doc(&edge).unwrap();
        doc.validate(&edge_schema(), false).unwrap();
        assert_eq!(edge_from_doc(&doc).unwrap(), edge);
    }
}
