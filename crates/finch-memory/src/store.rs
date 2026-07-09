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
    correction_from_doc, edge_doc, edge_from_doc, entity_doc, entity_from_doc, episode_doc,
    profile_doc, profile_from_doc, rule_doc, rule_from_doc, span_doc, span_from_doc,
};
use crate::schema::{
    artifact_schema, claim_schema, correction_schema, edge_schema, entity_schema, episode_schema,
    profile_schema, span_schema, term_schema, ARTIFACTS_COLLECTION, CLAIMS_COLLECTION,
    CORRECTIONS_COLLECTION, EDGES_COLLECTION, ENTITIES_COLLECTION, EPISODES_COLLECTION,
    PROFILES_COLLECTION, RULES_COLLECTION, SPANS_COLLECTION, TERMS_COLLECTION,
};
use crate::types::{
    canonical_slot_part, ArtifactRecord, CanonicalSlot, ClaimKind, ClaimPolarity, ClaimRecord,
    CorrectionOperation, CorrectionRecord, EdgeRecord, EntityRecord, EpisodeRecord, MemoryId,
    MemoryScope, MemoryStatus, ProfileRecord, ResolvedRuleApplication, RuleAction, RuleInput,
    RuleRecord, RuleTargetMatch, SpanRecord,
};
use finch_db::Collection;
use finch_types::{CollectionOptions, Doc, Status, Value, VectorQuery, ZResult};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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
    pub edges: Arc<Collection>,
    pub rules: Arc<Collection>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnswerReadyStateProjection {
    pub claims: Vec<ClaimRecord>,
    pub corrections: Vec<CorrectionRecord>,
    pub entities: Vec<EntityRecord>,
    pub proof_span_ids: Vec<MemoryId>,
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
    "trigger_subject",
    "trigger_predicate",
    "target_subject",
    "target_predicate",
    "target_match",
    "action",
    "value_template",
    "value",
    "source_span_ids_json",
    "source_eps_json",
    "valid_from_ms",
    "valid_to_ms",
    "confidence",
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
    "target_ids_json",
    "target_selector",
    "new_value",
    "reason",
    "actor_kind",
    "authority",
    "created_at_ms",
    "effective_at_ms",
    "applies_from_ms",
    "applies_to_ms",
    "cascade_policy",
    "metadata_json",
];

const DEFAULT_CORRECTION_SCAN_LIMIT: usize = 1024;
const MAX_VECTOR_QUERY_TOPK: usize = 1024;
const MAX_CONTAINS_FILTER_VALUES: usize = 31;
const SPAN_VECTOR_FETCH_MULTIPLIER: usize = 8;

const TERM_OUTPUT_FIELDS: &[&str] = &["term", "span_id", "tf", "doc_len"];

fn expanded_span_vector_fetch_k(k: usize) -> usize {
    k.saturating_mul(SPAN_VECTOR_FETCH_MULTIPLIER)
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
    "claim_kind",
    "polarity",
    "source_spans_json",
    "source_eps_json",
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

impl MemoryStore {
    pub fn create(path: &Path, embedding_dim: usize, options: CollectionOptions) -> ZResult<Self> {
        fs::create_dir_all(path).map_err(|e| Status::io_error(e.to_string()))?;
        Ok(Self {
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
            edges: Collection::create_and_open(
                &path.join(EDGES_COLLECTION),
                edge_schema(),
                options.clone(),
            )?,
            rules: Collection::create_and_open(
                &path.join(RULES_COLLECTION),
                crate::schema::rule_schema(),
                options,
            )?,
        })
    }

    pub fn open(path: &Path, options: CollectionOptions) -> ZResult<Self> {
        Ok(Self {
            path: path.to_path_buf(),
            episodes: Collection::open(&path.join(EPISODES_COLLECTION), options.clone())?,
            spans: Collection::open(&path.join(SPANS_COLLECTION), options.clone())?,
            artifacts: Collection::open(&path.join(ARTIFACTS_COLLECTION), options.clone())?,
            corrections: Collection::open(&path.join(CORRECTIONS_COLLECTION), options.clone())?,
            terms: Collection::open(&path.join(TERMS_COLLECTION), options.clone())?,
            claims: Collection::open(&path.join(CLAIMS_COLLECTION), options.clone())?,
            profiles: Collection::open(&path.join(PROFILES_COLLECTION), options.clone())?,
            entities: Collection::open(&path.join(ENTITIES_COLLECTION), options.clone())?,
            edges: Collection::open(&path.join(EDGES_COLLECTION), options.clone())?,
            rules: Collection::open(&path.join(RULES_COLLECTION), options.clone())?,
        })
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
        insert_one(
            &self.corrections,
            correction_doc(record).map_err(json_error)?,
        )
    }

    pub fn append_rule(&self, record: &RuleRecord) -> ZResult<()> {
        insert_one(&self.rules, rule_doc(record).map_err(json_error)?)
    }

    pub fn add_rule(&self, input: RuleInput) -> ZResult<RuleRecord> {
        if input.source_span_ids.is_empty() || input.source_episode_ids.is_empty() {
            return Err(Status::invalid_argument(
                "explicit rule record requires source evidence ids",
            ));
        }
        let trigger_subject_key = canonical_slot_part(&input.trigger_subject_key);
        let trigger_predicate_key = canonical_slot_part(&input.trigger_predicate_key);
        let target_subject_key = canonical_slot_part(&input.target_subject_key);
        let target_predicate_key = canonical_slot_part(&input.target_predicate_key);
        let mut provenance_keys = input.source_span_ids.clone();
        provenance_keys.extend_from_slice(&input.source_episode_ids);
        provenance_keys.sort_unstable();
        provenance_keys.dedup();
        let id = input.id.unwrap_or_else(|| {
            let rule_hash = stable_hash_hex(&[
                &input.scope.space_id,
                &trigger_subject_key,
                &trigger_predicate_key,
                &target_subject_key,
                &target_predicate_key,
                input.target_match.as_str(),
                &input.action.as_str(),
                &provenance_keys.join(","),
            ]);
            format!("rule_{rule_hash}")
        });
        let record = RuleRecord {
            id,
            scope: input.scope,
            status: input.status,
            visibility: input.visibility,
            policy_tags: input.policy_tags,
            trigger_subject_key,
            trigger_predicate_key,
            target_subject_key,
            target_predicate_key,
            trigger_subject: input.trigger_subject,
            trigger_predicate: input.trigger_predicate,
            target_subject: input.target_subject,
            target_predicate: input.target_predicate,
            target_match: input.target_match,
            action: input.action,
            value_template: input.value_template,
            value: input.value,
            source_span_ids: input.source_span_ids,
            source_episode_ids: input.source_episode_ids,
            valid_from_ms: input.valid_from_ms,
            valid_to_ms: input.valid_to_ms,
            confidence: input.confidence,
        };
        self.append_rule(&record)?;
        Ok(record)
    }

    pub fn scan_rules(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<RuleRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), MAX_VECTOR_QUERY_TOPK)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                RULE_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut rules = self
            .rules
            .query(query)?
            .into_iter()
            .map(|doc| rule_from_doc(&doc))
            .filter_map(|rule| match rule {
                Ok(rule) => Some(rule),
                Err(_) => None,
            })
            .filter(|rule| rule.scope.matches_filter(scope))
            .filter(|rule| matches!(rule.status, MemoryStatus::Active))
            .filter(|rule| {
                at_ms.map_or(true, |at| {
                    rule.valid_from_ms.unwrap_or(i64::MIN) <= at
                        && rule.valid_to_ms.map_or(true, |to| at < to)
                })
            })
            .collect::<Vec<_>>();
        rules.sort_by(|a, b| {
            a.id.cmp(&b.id)
                .then_with(|| a.trigger_subject_key.cmp(&b.trigger_subject_key))
        });
        rules.truncate(limit);
        Ok(rules)
    }

    pub fn rules_for_trigger_slot(
        &self,
        scope: &MemoryScope,
        trigger_subject: &str,
        trigger_predicate: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<RuleRecord>> {
        let trigger_subject_key = canonical_slot_part(trigger_subject);
        let trigger_predicate_key = canonical_slot_part(trigger_predicate);

        Ok(self
            .scan_rules(scope, limit, at_ms)?
            .into_iter()
            .filter(|rule| {
                rule.trigger_subject_key == trigger_subject_key
                    && rule.trigger_predicate_key == trigger_predicate_key
            })
            .collect())
    }

    pub fn resolve_rules_for_changed_claims(
        &self,
        case_id: &str,
        changed_claims: &[ClaimRecord],
        existing_ids: &HashSet<String>,
        max_hops: usize,
    ) -> ZResult<Vec<ResolvedRuleApplication>> {
        if changed_claims.is_empty() || max_hops == 0 {
            return Ok(Vec::new());
        }

        let mut out = Vec::new();
        let mut known_ids = existing_ids.clone();
        let Some(scope) = changed_claims.first().map(|claim| &claim.scope) else {
            return Ok(Vec::new());
        };
        let rules = self.scan_rules(scope, 10_000, None)?;

        if rules.is_empty() {
            return Ok(Vec::new());
        }

        let mut by_trigger = std::collections::HashMap::new();
        for rule in rules {
            by_trigger
                .entry((
                    rule.trigger_subject_key.clone(),
                    rule.trigger_predicate_key.clone(),
                ))
                .or_insert_with(Vec::new)
                .push(rule);
        }

        let mut queue = changed_claims
            .iter()
            .filter_map(|claim| claim_slot(claim).map(|slot| (claim.clone(), 0usize, vec![slot])))
            .collect::<VecDeque<_>>();
        let mut visited = HashSet::new();

        let at_ms = changed_claims
            .iter()
            .map(|claim| claim.observed_at_ms)
            .max();
        let mut all_claims = self.scan_current_claims(scope, 10_000, at_ms)?;
        let mut all_claim_ids = all_claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        known_ids.extend(all_claim_ids.iter().cloned());
        for claim in changed_claims {
            if all_claim_ids.insert(claim.id.clone()) {
                all_claims.push(claim.clone());
            }
        }

        while let Some((trigger, hop, path)) = queue.pop_front() {
            if hop >= max_hops {
                continue;
            }
            if !matches!(trigger.status, MemoryStatus::Active) {
                continue;
            }
            if !matches!(trigger.polarity, crate::types::ClaimPolarity::Affirmative) {
                continue;
            }
            let Some(trigger_slot) = claim_slot(&trigger) else {
                continue;
            };
            let Some(rules) = by_trigger.get(&(
                trigger_slot.subject_key.clone(),
                trigger_slot.predicate_key.clone(),
            )) else {
                continue;
            };
            let mut specific_target_slots = HashSet::<CanonicalSlot>::new();
            for rule in rules {
                if matches!(rule.target_match, RuleTargetMatch::ExactSlot) {
                    specific_target_slots.insert(CanonicalSlot {
                        subject_key: rule.target_subject_key.clone(),
                        predicate_key: rule.target_predicate_key.clone(),
                    });
                }
            }

            let mut by_target = std::collections::HashMap::<CanonicalSlot, Vec<&RuleRecord>>::new();
            for rule in rules {
                by_target
                    .entry(CanonicalSlot {
                        subject_key: rule.target_subject_key.clone(),
                        predicate_key: rule.target_predicate_key.clone(),
                    })
                    .or_default()
                    .push(rule);
            }

            for (target_slot, target_rules) in by_target {
                if path.contains(&target_slot) {
                    continue;
                }
                let visit_key = format!(
                    "{}\u{0}{}\u{0}{}\u{0}{}\u{0}{}\u{0}{}",
                    trigger.id,
                    trigger_slot.subject_key,
                    trigger_slot.predicate_key,
                    target_slot.subject_key,
                    target_slot.predicate_key,
                    hop
                );
                if !visited.insert(visit_key) {
                    continue;
                }

                let mut derived_target = false;
                for rule in target_rules
                    .iter()
                    .filter(|rule| matches!(rule.action, RuleAction::DeriveValue))
                {
                    if let Some(record) =
                        materialize_rule_application(case_id, &trigger, rule, false, &known_ids)?
                    {
                        if known_ids.insert(record.id.clone()) {
                            let mut next_path = path.clone();
                            next_path.push(target_slot.clone());
                            queue.push_back((record.clone(), hop + 1, next_path));
                            all_claims.push(record.clone());
                            out.push(ResolvedRuleApplication {
                                rule_id: rule.id.clone(),
                                claim: record,
                                hop: hop + 1,
                            });
                            derived_target = true;
                        }
                    }
                }

                if derived_target {
                    continue;
                }

                let target_is_generic = target_rules
                    .iter()
                    .any(|rule| matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject));
                if target_is_generic
                    && all_claims.iter().any(|claim| {
                        claim_slot(claim).is_some_and(|slot| slot == target_slot)
                            && matches!(claim.status, MemoryStatus::Active)
                            && matches!(claim.polarity, ClaimPolarity::Affirmative)
                    })
                {
                    continue;
                }

                let mut target_slots_for_unsupported = HashSet::new();

                for claim in all_claims.iter() {
                    let slot = match claim_slot(claim) {
                        Some(slot) => slot,
                        None => continue,
                    };
                    if slot == trigger_slot {
                        continue;
                    }
                    if slot.subject_key != target_slot.subject_key {
                        continue;
                    }
                    if !matches!(claim.status, MemoryStatus::Active)
                        || !matches!(claim.polarity, ClaimPolarity::Affirmative)
                    {
                        continue;
                    }
                    if target_is_generic && specific_target_slots.contains(&slot) {
                        continue;
                    }
                    if !target_is_generic && slot != target_slot {
                        continue;
                    }
                    target_slots_for_unsupported.insert(slot);
                }

                if target_slots_for_unsupported.is_empty() {
                    continue;
                }

                if let Some(rule) = target_rules
                    .iter()
                    .find(|rule| matches!(rule.action, RuleAction::MarkUnsupported))
                {
                    for target_slot in target_slots_for_unsupported {
                        let mut concrete_rule = (*rule).clone();
                        if target_is_generic {
                            let subject = all_claims
                                .iter()
                                .find_map(|claim| {
                                    claim_slot(claim).and_then(|slot| {
                                        (slot == target_slot).then(|| {
                                            (
                                                claim
                                                    .subject
                                                    .as_deref()
                                                    .unwrap_or_default()
                                                    .to_string(),
                                                claim
                                                    .predicate
                                                    .as_deref()
                                                    .unwrap_or_default()
                                                    .to_string(),
                                            )
                                        })
                                    })
                                })
                                .unwrap_or_else(|| {
                                    (
                                        target_slot.subject_key.clone(),
                                        target_slot.predicate_key.clone(),
                                    )
                                });
                            concrete_rule.target_subject = Some(subject.0);
                            concrete_rule.target_predicate = Some(subject.1);
                        }
                        if let Some(record) = materialize_rule_application(
                            case_id,
                            &trigger,
                            &concrete_rule,
                            true,
                            &known_ids,
                        )? {
                            if known_ids.insert(record.id.clone()) {
                                let mut next_path = path.clone();
                                next_path.push(target_slot.clone());
                                queue.push_back((record.clone(), hop + 1, next_path));
                                all_claims.push(record.clone());
                                out.push(ResolvedRuleApplication {
                                    rule_id: concrete_rule.id.clone(),
                                    claim: record,
                                    hop: hop + 1,
                                });
                            }
                        }
                    }
                }
            }
        }

        Ok(out)
    }

    pub fn project_missing_read_time_rule_state(
        &self,
        projection_seed: &str,
        scope: &MemoryScope,
        broad_claims: &[ClaimRecord],
        selected_claims: &[ClaimRecord],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        if broad_claims.is_empty() || selected_claims.is_empty() {
            return Ok(Vec::new());
        }
        let rules = self.scan_rules(scope, 10_000, at_ms)?;
        if rules.is_empty() {
            return Ok(Vec::new());
        }

        let mut projected = Vec::new();
        let mut known_ids = selected_claims
            .iter()
            .map(|claim| claim.id.clone())
            .collect::<HashSet<_>>();
        for trigger in selected_claims {
            if !matches!(trigger.status, MemoryStatus::Active)
                || !matches!(trigger.polarity, ClaimPolarity::Affirmative)
            {
                continue;
            }
            let Some(trigger_slot) = claim_slot(trigger) else {
                continue;
            };
            for rule in &rules {
                if !matches!(rule.action, RuleAction::DeriveValue) {
                    continue;
                }
                if rule.trigger_subject_key != trigger_slot.subject_key
                    || rule.trigger_predicate_key != trigger_slot.predicate_key
                {
                    continue;
                }
                if target_slot_exists(selected_claims, rule)
                    || target_slot_exists(broad_claims, rule)
                {
                    continue;
                }
                let Some(record) = materialize_rule_application(
                    projection_seed,
                    trigger,
                    rule,
                    false,
                    &known_ids,
                )?
                else {
                    continue;
                };
                known_ids.insert(record.id.clone());
                projected.push(record);
            }
        }
        Ok(projected)
    }

    pub fn project_answer_ready_state(
        &self,
        projection_seed: &str,
        scope: &MemoryScope,
        query_text: &str,
        evidence_hits: &[SpanSearchHit],
        claim_limit: usize,
        entity_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<AnswerReadyStateProjection> {
        if claim_limit == 0 {
            return Ok(AnswerReadyStateProjection {
                claims: Vec::new(),
                corrections: Vec::new(),
                entities: Vec::new(),
                proof_span_ids: Vec::new(),
            });
        }

        let broad_claims =
            self.scan_current_claims(scope, expanded_state_limit(claim_limit), at_ms)?;
        let mut claims = filter_claims_for_state_query(broad_claims.clone(), query_text, claim_limit);
        claims.extend(self.project_missing_read_time_rule_state(
            projection_seed,
            scope,
            &broad_claims,
            &claims,
            at_ms,
        )?);
        dedupe_claims_by_id(&mut claims);
        claims.truncate(claim_limit);

        let corrections = self.scan_context_corrections(scope, &claims, evidence_hits, at_ms)?;
        let entities = if entity_limit == 0 {
            Vec::new()
        } else {
            self.scan_entities(scope, entity_limit)?
        };
        let proof_span_ids = proof_span_ids_for_claims(&claims);

        Ok(AnswerReadyStateProjection {
            claims,
            corrections,
            entities,
            proof_span_ids,
        })
    }

    pub fn append_claim(&self, record: &ClaimRecord, embedding: Option<&[f32]>) -> ZResult<()> {
        insert_one(
            &self.claims,
            claim_doc(record, embedding).map_err(json_error)?,
        )
    }

    pub fn add_manual_claim(
        &self,
        input: ManualClaimInput,
        embedding: Option<&[f32]>,
    ) -> ZResult<ClaimRecord> {
        let claim = create_manual_claim(input);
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
        insert_one(
            &self.entities,
            entity_doc(record, embedding).map_err(json_error)?,
        )
    }

    pub fn add_entity(
        &self,
        input: EntityInput,
        embedding: Option<&[f32]>,
    ) -> ZResult<EntityRecord> {
        let entity = create_entity(input);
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

    fn index_span_terms(&self, span: &SpanRecord) -> ZResult<()> {
        insert_many(&self.terms, term_docs_for_span(span))
    }

    pub fn ingest_episode(
        &self,
        input: EpisodeInput,
        ingested_at_ms: i64,
        chunk_options: &ChunkOptions,
    ) -> ZResult<IngestedEpisode> {
        let ingested = ingest_episode(input, ingested_at_ms, chunk_options);
        self.append_episode(&ingested.episode)?;
        for span in &ingested.spans {
            self.append_span(span, None)?;
        }
        Ok(ingested)
    }

    pub fn query_spans(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        k: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        let fetch_k = expanded_span_vector_fetch_k(k);
        let mut hits = self.query_span_candidates_with_corrections(
            scope,
            query_embedding,
            fetch_k,
            fetch_k,
            at_ms,
            &[],
        )?;
        let corrections = self.scan_span_corrections_for_hits(scope, &hits, at_ms)?;
        hits = apply_corrections_to_span_hits_at(&hits, &corrections, at_ms);
        hits.truncate(k);
        Ok(hits)
    }

    pub fn query_spans_with_corrections(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        k: usize,
        at_ms: Option<i64>,
        corrections: &[CorrectionRecord],
    ) -> ZResult<Vec<SpanSearchHit>> {
        let fetch_k = expanded_span_vector_fetch_k(k);
        self.query_span_candidates_with_corrections(
            scope,
            query_embedding,
            fetch_k,
            k,
            at_ms,
            corrections,
        )
    }

    fn query_span_candidates_with_corrections(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        fetch_k: usize,
        output_k: usize,
        at_ms: Option<i64>,
        corrections: &[CorrectionRecord],
    ) -> ZResult<Vec<SpanSearchHit>> {
        if query_embedding.is_empty() || fetch_k == 0 || output_k == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("embedding", query_embedding, fetch_k)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                SPAN_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut hits = self
            .spans
            .query(query)?
            .into_iter()
            .map(|doc| {
                let span = span_from_doc(&doc)?;
                Ok(SpanSearchHit {
                    span,
                    score: doc.score,
                })
            })
            .collect::<ZResult<Vec<_>>>()?;
        hits.retain(|hit| hit.span.scope.matches_filter(scope) && span_active_at(&hit.span, at_ms));
        hits = apply_corrections_to_span_hits_at(&hits, corrections, at_ms);
        hits.truncate(output_k);
        Ok(hits)
    }

    pub fn scan_spans(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("embedding", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                SPAN_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut spans = self
            .spans
            .query(query)?
            .into_iter()
            .map(|doc| span_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        spans.retain(|span| span.scope.matches_filter(scope) && span_active_at(span, at_ms));
        Ok(spans)
    }

    pub fn complete_span_evidence(
        &self,
        scope: &MemoryScope,
        hits: &[SpanSearchHit],
        before: usize,
        after: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        if hits.is_empty() || (before == 0 && after == 0) {
            return Ok(hits.to_vec());
        }
        let mut spans_by_source = HashMap::<String, Vec<SpanRecord>>::new();
        for span in self.scan_spans(scope, scan_limit, at_ms)? {
            spans_by_source
                .entry(span.source_id.clone())
                .or_default()
                .push(span);
        }
        for hit in hits {
            spans_by_source
                .entry(hit.span.source_id.clone())
                .or_default()
                .push(hit.span.clone());
        }
        for spans in spans_by_source.values_mut() {
            spans.sort_by(|a, b| {
                a.span_index
                    .cmp(&b.span_index)
                    .then_with(|| a.id.cmp(&b.id))
            });
            spans.dedup_by(|a, b| a.id == b.id);
        }

        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for hit in hits {
            let start = hit.span.span_index.saturating_sub(before as i64);
            let end = hit.span.span_index.saturating_add(after as i64);
            if let Some(spans) = spans_by_source.get(&hit.span.source_id) {
                for span in spans {
                    if span.span_index < start || span.span_index > end {
                        continue;
                    }
                    if !seen.insert(span.id.clone()) {
                        continue;
                    }
                    let distance = (span.span_index - hit.span.span_index).abs() as f32;
                    let score = if span.id == hit.span.id {
                        hit.score
                    } else {
                        hit.score / (1.0 + distance)
                    };
                    out.push(SpanSearchHit {
                        span: span.clone(),
                        score,
                    });
                }
            }
        }
        Ok(out)
    }

    pub fn scan_corrections(
        &self,
        scope: &MemoryScope,
        limit: usize,
    ) -> ZResult<Vec<CorrectionRecord>> {
        self.scan_corrections_with_filter(scope, limit, None)
    }

    pub fn scan_active_corrections(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        let extra_filter = at_ms
            .map(|at| format!("status = 'active' AND effective_at_ms <= {at}"))
            .unwrap_or_else(|| "status = 'active'".to_string());
        self.scan_corrections_with_filter(scope, limit, Some(extra_filter))
    }

    fn scan_claim_corrections_for_claims(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        let mut ids = claims
            .iter()
            .map(|claim| claim.id.as_str())
            .collect::<Vec<_>>();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut corrections = HashMap::<String, CorrectionRecord>::new();
        for chunk in ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let active_filter = at_ms
                .map(|at| format!("status = 'active' AND effective_at_ms <= {at}"))
                .unwrap_or_else(|| "status = 'active'".to_string());
            let filter = format!(
                "{} AND {active_filter} AND target_type = 'claim' AND target_ids contain_any ({})",
                scope_filter(scope),
                sql_string_list(chunk.iter().copied())
            );
            let query = VectorQuery::new("", Vec::new(), DEFAULT_CORRECTION_SCAN_LIMIT)
                .with_filter(filter)
                .with_output_fields(
                    CORRECTION_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .corrections
                .query(query)?
                .into_iter()
                .map(|doc| correction_from_doc(&doc))
                .filter(|record| {
                    record
                        .as_ref()
                        .map_or(true, |correction| correction.scope.matches_filter(scope))
                })
            {
                let record = record?;
                corrections.insert(record.id.clone(), record);
            }
        }
        let selector_filter = at_ms
            .map(|at| {
                format!(
                    "status = 'active' AND effective_at_ms <= {at} AND target_type = 'claim' AND target_selector IS NOT NULL"
                )
            })
            .unwrap_or_else(|| {
                "status = 'active' AND target_type = 'claim' AND target_selector IS NOT NULL"
                    .to_string()
            });
        for correction in self.scan_corrections_with_filter(
            scope,
            DEFAULT_CORRECTION_SCAN_LIMIT,
            Some(selector_filter),
        )? {
            if correction.target_type == "claim" && correction.target_selector.is_some() {
                corrections.insert(correction.id.clone(), correction);
            }
        }
        Ok(corrections.into_values().collect())
    }

    pub fn scan_context_corrections(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        hits: &[SpanSearchHit],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        let mut corrections = HashMap::<String, CorrectionRecord>::new();
        for correction in self.scan_claim_corrections_for_claims(scope, claims, at_ms)? {
            corrections.insert(correction.id.clone(), correction);
        }
        for correction in self.scan_span_corrections_for_hits(scope, hits, at_ms)? {
            corrections.insert(correction.id.clone(), correction);
        }
        let mut corrections = corrections.into_values().collect::<Vec<_>>();
        corrections.sort_by(|a, b| {
            a.effective_at_ms
                .cmp(&b.effective_at_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        corrections.truncate(DEFAULT_CORRECTION_SCAN_LIMIT);
        Ok(corrections)
    }

    fn scan_corrections_with_filter(
        &self,
        scope: &MemoryScope,
        limit: usize,
        extra_filter: Option<String>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let filter = extra_filter
            .map(|extra| format!("{} AND {extra}", scope_filter(scope)))
            .unwrap_or_else(|| scope_filter(scope));
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(filter)
            .with_output_fields(
                CORRECTION_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        self.corrections
            .query(query)?
            .into_iter()
            .map(|doc| correction_from_doc(&doc))
            .filter(|record| {
                record
                    .as_ref()
                    .map_or(true, |correction| correction.scope.matches_filter(scope))
            })
            .collect()
    }

    pub fn scan_artifacts(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ArtifactRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                ARTIFACT_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut artifacts = self
            .artifacts
            .query(query)?
            .into_iter()
            .map(|doc| artifact_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        artifacts.retain(|artifact| {
            matches!(artifact.status, MemoryStatus::Active)
                && artifact.scope.matches_filter(scope)
                && at_ms.map_or(true, |at| {
                    artifact.valid_from_ms.map_or(true, |from| from <= at)
                        && artifact.valid_to_ms.map_or(true, |to| at < to)
                })
        });
        Ok(artifacts)
    }

    pub fn scan_claims(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("embedding", Vec::new(), MAX_VECTOR_QUERY_TOPK)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                CLAIM_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut claims = self
            .claims
            .query(query)?
            .into_iter()
            .map(|doc| claim_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        claims.retain(|claim| {
            matches!(claim.status, MemoryStatus::Active)
                && claim.scope.matches_filter(scope)
                && at_ms.map_or(true, |at| {
                    claim.valid_from_ms.map_or(true, |from| from <= at)
                        && claim.valid_to_ms.map_or(true, |to| at < to)
                })
        });
        claims.truncate(limit);
        Ok(claims)
    }

    pub fn scan_current_claims(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let claims = self.scan_claims(scope, limit.saturating_mul(4).max(limit), at_ms)?;
        let corrections = self.scan_claim_corrections_for_claims(scope, &claims, at_ms)?;
        let claims = apply_corrections_to_claims(claims, &corrections, at_ms);
        Ok(resolve_current_claims(claims, limit))
    }

    pub fn scan_profiles(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ProfileRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                PROFILE_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut profiles = self
            .profiles
            .query(query)?
            .into_iter()
            .map(|doc| profile_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        profiles.retain(|profile| {
            matches!(profile.status, MemoryStatus::Active)
                && profile.scope.matches_filter(scope)
                && at_ms.map_or(true, |at| {
                    profile.valid_from_ms.map_or(true, |from| from <= at)
                        && profile.valid_to_ms.map_or(true, |to| at < to)
                })
        });
        Ok(profiles)
    }

    pub fn scan_entities(&self, scope: &MemoryScope, limit: usize) -> ZResult<Vec<EntityRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("embedding", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                ENTITY_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut entities = self
            .entities
            .query(query)?
            .into_iter()
            .map(|doc| entity_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        entities.retain(|entity| {
            matches!(entity.status, MemoryStatus::Active) && entity.scope.matches_filter(scope)
        });
        Ok(entities)
    }

    pub fn expand_edges_one_hop(
        &self,
        scope: &MemoryScope,
        seed_entity_ids: &[String],
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<EdgeRecord>> {
        if limit == 0 || seed_entity_ids.is_empty() {
            return Ok(Vec::new());
        }
        let id_list = seed_entity_ids
            .iter()
            .map(|id| format!("'{}'", id.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(", ");
        let filter = format!(
            "{} AND (src_entity_id IN ({id_list}) OR dst_entity_id IN ({id_list}))",
            scope_filter(scope)
        );
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(filter)
            .with_output_fields(
                EDGE_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut edges = self
            .edges
            .query(query)?
            .into_iter()
            .map(|doc| edge_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        edges.retain(|edge| {
            matches!(edge.status, MemoryStatus::Active)
                && edge.scope.matches_filter(scope)
                && at_ms.map_or(true, |at| {
                    edge.valid_from_ms.map_or(true, |from| from <= at)
                        && edge.valid_to_ms.map_or(true, |to| at < to)
                })
        });
        Ok(edges)
    }

    pub fn expand_edges_ranked(
        &self,
        scope: &MemoryScope,
        seed_entity_ids: &[String],
        max_depth: usize,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<GraphExpansionHit>> {
        if max_depth == 0 || limit == 0 || seed_entity_ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut frontier = seed_entity_ids.iter().cloned().collect::<Vec<_>>();
        let mut seen_entities = frontier.iter().cloned().collect::<HashSet<_>>();
        let mut seen_edges = HashSet::<String>::new();
        let mut hits = Vec::new();

        for depth in 1..=max_depth {
            let edges = self.expand_edges_one_hop(scope, &frontier, limit, at_ms)?;
            frontier.clear();
            for edge in edges {
                if !seen_edges.insert(edge.id.clone()) {
                    continue;
                }
                for entity_id in [&edge.src_entity_id, &edge.dst_entity_id] {
                    if seen_entities.insert(entity_id.clone()) {
                        frontier.push(entity_id.clone());
                    }
                }
                let score = edge.confidence.unwrap_or(1.0).max(0.0) / depth as f32;
                hits.push(GraphExpansionHit { edge, depth, score });
                if hits.len() >= limit {
                    break;
                }
            }
            if frontier.is_empty() || hits.len() >= limit {
                break;
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.depth.cmp(&b.depth))
                .then_with(|| a.edge.id.cmp(&b.edge.id))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    pub fn keyword_search_spans(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        let mut hits = self.keyword_search_spans_with_corrections(
            scope,
            query_text,
            k.saturating_mul(8).max(k),
            scan_limit,
            at_ms,
            &[],
        )?;
        let corrections = self.scan_span_corrections_for_hits(scope, &hits, at_ms)?;
        hits = apply_corrections_to_span_hits_at(&hits, &corrections, at_ms);
        hits.truncate(k);
        Ok(hits)
    }

    pub fn keyword_search_spans_with_corrections(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
        corrections: &[CorrectionRecord],
    ) -> ZResult<Vec<SpanSearchHit>> {
        if query_text.trim().is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let hits = self.keyword_candidates_from_terms(scope, query_text, k, scan_limit, at_ms)?;
        Ok(apply_corrections_to_span_hits_at(&hits, corrections, at_ms))
    }

    fn keyword_candidates_from_terms(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        let query_terms = unique_strings(lexical_terms(query_text));
        if query_terms.is_empty() {
            return Ok(Vec::new());
        }
        let postings = self.term_postings(scope, &query_terms, scan_limit.max(k))?;
        if postings.is_empty() {
            return Ok(Vec::new());
        }
        let scores = bm25_posting_scores(&query_terms, &postings);
        let mut span_ids = scores.keys().cloned().collect::<Vec<_>>();
        span_ids.sort();
        let spans = self.fetch_spans_by_ids(scope, &span_ids, at_ms)?;
        let by_id = spans
            .into_iter()
            .map(|span| (span.id.clone(), span))
            .collect::<HashMap<_, _>>();
        let mut hits = scores
            .into_iter()
            .filter_map(|(span_id, score)| {
                by_id
                    .get(&span_id)
                    .cloned()
                    .map(|span| SpanSearchHit { span, score })
            })
            .collect::<Vec<_>>();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.span.id.cmp(&b.span.id))
        });
        hits.truncate(k);
        Ok(hits)
    }

    fn term_postings(
        &self,
        scope: &MemoryScope,
        terms: &[String],
        limit: usize,
    ) -> ZResult<Vec<TermPosting>> {
        if limit == 0 || terms.is_empty() {
            return Ok(Vec::new());
        }
        let mut postings = Vec::new();
        for chunk in terms.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let filter = format!(
                "{} AND ({})",
                scope_filter(scope),
                sql_or_eq_list("term", chunk.iter().map(String::as_str))
            );
            let query = VectorQuery::new("", Vec::new(), limit)
                .with_filter(filter)
                .with_output_fields(
                    TERM_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            postings.extend(
                self.terms
                    .query(query)?
                    .into_iter()
                    .map(|doc| {
                        Ok(TermPosting {
                            term: required_doc_string(&doc, "term")?,
                            span_id: required_doc_string(&doc, "span_id")?,
                            tf: required_doc_i64(&doc, "tf")? as f32,
                            doc_len: required_doc_i64(&doc, "doc_len")? as f32,
                        })
                    })
                    .collect::<ZResult<Vec<_>>>()?,
            );
        }
        Ok(postings)
    }

    pub fn fetch_spans_by_ids(
        &self,
        scope: &MemoryScope,
        span_ids: &[String],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanRecord>> {
        if span_ids.is_empty() {
            return Ok(Vec::new());
        }
        let ids = span_ids.iter().take(1024).cloned().collect::<Vec<_>>();
        let mut spans = self
            .spans
            .fetch(ids)?
            .values()
            .map(|doc| span_from_doc(doc))
            .collect::<ZResult<Vec<_>>>()?;
        spans.retain(|span| span.scope.matches_filter(scope) && span_active_at(span, at_ms));
        Ok(spans)
    }

    pub fn hybrid_search_spans(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let vector_hits = self.query_spans(scope, query_embedding, k, at_ms)?;
        let keyword_hits = self.keyword_search_spans(scope, query_text, k, scan_limit, at_ms)?;
        Ok(hybrid_fuse_rrf(&vector_hits, &keyword_hits, k))
    }

    pub fn hybrid_search_spans_debug(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<HybridSearchDebug> {
        if k == 0 {
            return Ok(HybridSearchDebug {
                vector_hits: Vec::new(),
                keyword_hits: Vec::new(),
                fused_hits: Vec::new(),
            });
        }
        let vector_hits = self.query_spans(scope, query_embedding, k, at_ms)?;
        let keyword_hits = self.keyword_search_spans(scope, query_text, k, scan_limit, at_ms)?;
        let fused_hits = hybrid_fuse_rrf(&vector_hits, &keyword_hits, k);
        Ok(HybridSearchDebug {
            vector_hits,
            keyword_hits,
            fused_hits,
        })
    }

    pub fn hybrid_search_spans_with_corrections(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
        corrections: &[CorrectionRecord],
    ) -> ZResult<Vec<SpanSearchHit>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let vector_hits =
            self.query_spans_with_corrections(scope, query_embedding, k, at_ms, corrections)?;
        let keyword_hits = self.keyword_search_spans_with_corrections(
            scope,
            query_text,
            k,
            scan_limit,
            at_ms,
            corrections,
        )?;
        Ok(hybrid_fuse_rrf(&vector_hits, &keyword_hits, k))
    }

    fn scan_span_corrections_for_hits(
        &self,
        scope: &MemoryScope,
        hits: &[SpanSearchHit],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        let mut ids = hits
            .iter()
            .map(|hit| hit.span.id.as_str())
            .collect::<Vec<_>>();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut corrections = HashMap::<String, CorrectionRecord>::new();
        for chunk in ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let active_filter = at_ms
                .map(|at| format!("status = 'active' AND effective_at_ms <= {at}"))
                .unwrap_or_else(|| "status = 'active'".to_string());
            let filter = format!(
                "{} AND {active_filter} AND target_type = 'span' AND target_ids contain_any ({})",
                scope_filter(scope),
                sql_string_list(chunk.iter().copied())
            );
            let query = VectorQuery::new("", Vec::new(), DEFAULT_CORRECTION_SCAN_LIMIT)
                .with_filter(filter)
                .with_output_fields(
                    CORRECTION_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .corrections
                .query(query)?
                .into_iter()
                .map(|doc| correction_from_doc(&doc))
                .filter(|record| {
                    record
                        .as_ref()
                        .map_or(true, |correction| correction.scope.matches_filter(scope))
                })
            {
                let record = record?;
                corrections.insert(record.id.clone(), record);
            }
        }
        let selector_filter = at_ms
            .map(|at| {
                format!(
                    "status = 'active' AND effective_at_ms <= {at} AND target_type = 'span' AND target_selector IS NOT NULL"
                )
            })
            .unwrap_or_else(|| {
                "status = 'active' AND target_type = 'span' AND target_selector IS NOT NULL"
                    .to_string()
            });
        for correction in self.scan_corrections_with_filter(
            scope,
            DEFAULT_CORRECTION_SCAN_LIMIT,
            Some(selector_filter),
        )? {
            if correction.target_type == "span" && correction.target_selector.is_some() {
                corrections.insert(correction.id.clone(), correction);
            }
        }
        Ok(corrections.into_values().collect())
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

fn insert_many(collection: &Collection, docs: Vec<Doc>) -> ZResult<()> {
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

fn expanded_state_limit(limit: usize) -> usize {
    limit.saturating_mul(8).max(limit)
}

fn filter_claims_for_state_query(
    claims: Vec<ClaimRecord>,
    query_text: &str,
    limit: usize,
) -> Vec<ClaimRecord> {
    if limit == 0 {
        return Vec::new();
    }
    let terms = unique_strings(lexical_terms(query_text));
    if terms.is_empty() {
        return claims.into_iter().take(limit).collect();
    }
    let mut scored = claims
        .into_iter()
        .map(|claim| {
            let text = format!(
                "{} {} {} {}",
                claim.claim_text,
                claim.subject.as_deref().unwrap_or(""),
                claim.predicate.as_deref().unwrap_or(""),
                claim.object_value.as_deref().unwrap_or("")
            )
            .to_lowercase();
            let score = terms.iter().filter(|term| text.contains(term.as_str())).count();
            (score, claim)
        })
        .collect::<Vec<_>>();
    scored.sort_by(|(a_score, a), (b_score, b)| {
        b_score
            .cmp(a_score)
            .then_with(|| a.id.cmp(&b.id))
    });
    scored
        .into_iter()
        .filter(|(score, _)| *score > 0)
        .map(|(_, claim)| claim)
        .take(limit)
        .collect()
}

fn dedupe_claims_by_id(claims: &mut Vec<ClaimRecord>) {
    let mut seen = HashSet::new();
    claims.retain(|claim| seen.insert(claim.id.clone()));
}

fn proof_span_ids_for_claims(claims: &[ClaimRecord]) -> Vec<MemoryId> {
    let mut ids = claims
        .iter()
        .flat_map(|claim| claim.source_span_ids.iter().cloned())
        .collect::<Vec<_>>();
    ids.sort();
    ids.dedup();
    ids
}

fn apply_corrections_to_claims(
    mut claims: Vec<ClaimRecord>,
    corrections: &[CorrectionRecord],
    at_ms: Option<i64>,
) -> Vec<ClaimRecord> {
    let mut ordered = corrections
        .iter()
        .filter(|correction| matches!(correction.status, MemoryStatus::Active))
        .filter(|correction| correction.target_type == "claim")
        .filter(|correction| at_ms.map_or(true, |at| correction.effective_at_ms <= at))
        .collect::<Vec<_>>();
    ordered.sort_by(|a, b| {
        a.effective_at_ms
            .cmp(&b.effective_at_ms)
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut states = HashMap::<String, MemoryStatus>::new();
    for correction in ordered {
        match correction.operation {
            CorrectionOperation::Restore => {
                for claim in &claims {
                    if correction_targets_claim(correction, claim) {
                        states.insert(claim.id.clone(), MemoryStatus::Active);
                    }
                }
            }
            CorrectionOperation::Replace => {
                let original_len = claims.len();
                let mut replacements = Vec::new();
                for claim in claims.iter().take(original_len) {
                    if correction_targets_claim(correction, claim) {
                        states.insert(claim.id.clone(), correction_claim_status(correction));
                        if let Some(replacement) = replacement_claim_from_correction(correction, claim)
                        {
                            replacements.push(replacement);
                        }
                    }
                }
                claims.extend(replacements);
            }
            CorrectionOperation::Retract
            | CorrectionOperation::Tombstone
            | CorrectionOperation::Forget
            | CorrectionOperation::MarkStale => {
                for claim in &claims {
                    if correction_targets_claim(correction, claim) {
                        states.insert(claim.id.clone(), correction_claim_status(correction));
                    }
                }
            }
            CorrectionOperation::Assert
            | CorrectionOperation::Merge
            | CorrectionOperation::Split => {}
        }
    }

    claims
        .into_iter()
        .map(|mut claim| {
            if let Some(status) = states.get(&claim.id) {
                claim.status = *status;
            }
            claim
        })
        .collect()
}

fn replacement_claim_from_correction(
    correction: &CorrectionRecord,
    target: &ClaimRecord,
) -> Option<ClaimRecord> {
    let new_value = correction.new_value.as_ref()?;
    let subject = target.subject.clone();
    let predicate = target.predicate.clone();
    let id = format!(
        "claim_replace_{}",
        stable_hash_hex(&[&correction.id, &target.id, new_value])
    );
    Some(ClaimRecord {
        id,
        scope: target.scope.clone(),
        status: MemoryStatus::Active,
        visibility: target.visibility,
        policy_tags: target.policy_tags.clone(),
        claim_text: format!(
            "{} {} is {}.",
            subject.as_deref().unwrap_or("memory"),
            predicate.as_deref().unwrap_or("value"),
            new_value
        ),
        subject,
        predicate,
        object_value: Some(new_value.clone()),
        claim_kind: target.claim_kind,
        polarity: ClaimPolarity::Affirmative,
        source_span_ids: Vec::new(),
        source_episode_ids: Vec::new(),
        asserted_by: "correction_replace".to_string(),
        extractor_version: None,
        confidence: target.confidence,
        observed_at_ms: correction.effective_at_ms,
        valid_from_ms: Some(correction.effective_at_ms),
        valid_to_ms: target.valid_to_ms,
        correction_ids: vec![correction.id.clone()],
    })
}

fn materialize_rule_application(
    case_id: &str,
    trigger: &ClaimRecord,
    rule: &RuleRecord,
    force_unsupported: bool,
    known_ids: &HashSet<String>,
) -> ZResult<Option<ClaimRecord>> {
    let Some(observed_at_ms) = rule_trigger_time(rule, trigger) else {
        return Ok(None);
    };
    let Some((object_value, polarity, claim_text)) =
        materialized_rule_value(rule, trigger, force_unsupported)?
    else {
        return Ok(None);
    };
    let target_subject = rule.target_subject.clone().unwrap_or_default();
    let target_predicate = rule.target_predicate.clone().unwrap_or_default();
    let trigger_subject = trigger.subject.clone().unwrap_or_default();
    let id = format!(
        "derived_{}",
        stable_hash_hex(&[
            case_id,
            &rule.id,
            &trigger.id,
            &trigger_subject,
            &trigger.observed_at_ms.to_string(),
            &target_subject,
            &target_predicate,
            object_value.as_deref().unwrap_or("")
        ])
    );
    if known_ids.contains(&id) {
        return Ok(None);
    }
    let mut source_span_ids = trigger.source_span_ids.clone();
    source_span_ids.extend(rule.source_span_ids.iter().cloned());
    source_span_ids.sort();
    source_span_ids.dedup();
    let mut source_episode_ids = trigger.source_episode_ids.clone();
    source_episode_ids.extend(rule.source_episode_ids.iter().cloned());
    source_episode_ids.sort();
    source_episode_ids.dedup();
    Ok(Some(ClaimRecord {
        id: id,
        scope: trigger.scope.clone(),
        status: MemoryStatus::Active,
        visibility: trigger.visibility,
        policy_tags: trigger.policy_tags.clone(),
        claim_text,
        subject: Some(target_subject),
        predicate: Some(target_predicate),
        object_value,
        claim_kind: ClaimKind::Fact,
        polarity,
        source_span_ids,
        source_episode_ids,
        asserted_by: "extractor_derived".to_string(),
        extractor_version: None,
        confidence: rule.confidence.or(trigger.confidence),
        observed_at_ms,
        valid_from_ms: Some(observed_at_ms),
        valid_to_ms: None,
        correction_ids: Vec::new(),
    }))
}

fn claim_slot(claim: &ClaimRecord) -> Option<CanonicalSlot> {
    claim
        .subject
        .as_deref()
        .zip(claim.predicate.as_deref())
        .map(|(subject, predicate)| CanonicalSlot {
            subject_key: canonical_slot_part(subject),
            predicate_key: canonical_slot_part(predicate),
        })
}

fn claim_slot_matches(claim: &ClaimRecord, slot: &CanonicalSlot) -> bool {
    matches!(claim.status, MemoryStatus::Active)
        && matches!(claim.polarity, ClaimPolarity::Affirmative)
        && claim_slot(claim).is_some_and(|claim_slot| claim_slot == *slot)
}

fn target_slot_exists(claims: &[ClaimRecord], rule: &RuleRecord) -> bool {
    claims.iter().any(|claim| {
        matches!(claim.status, MemoryStatus::Active)
            && claim_slot(claim).is_some_and(|slot| {
                slot.subject_key == rule.target_subject_key
                    && slot.predicate_key == rule.target_predicate_key
            })
    })
}

fn rule_trigger_time(rule: &RuleRecord, trigger: &ClaimRecord) -> Option<i64> {
    let trigger_time = trigger.valid_from_ms.unwrap_or(trigger.observed_at_ms);
    let rule_from = rule.valid_from_ms.unwrap_or(i64::MIN);
    let rule_to = rule.valid_to_ms.unwrap_or(i64::MAX);
    (trigger_time >= rule_from && trigger_time < rule_to).then_some(trigger_time)
}

fn materialized_rule_value(
    rule: &RuleRecord,
    trigger: &ClaimRecord,
    force_unsupported: bool,
) -> ZResult<Option<(Option<String>, ClaimPolarity, String)>> {
    if force_unsupported || matches!(rule.action, RuleAction::MarkUnsupported) {
        return Ok(Some((
            None,
            ClaimPolarity::Uncertain,
            format!(
                "{} {} has no current supported value after {} {} changed.",
                rule.target_subject.clone().unwrap_or_default(),
                rule.target_predicate.clone().unwrap_or_default(),
                rule.trigger_subject.clone().unwrap_or_default(),
                rule.trigger_predicate.clone().unwrap_or_default()
            ),
        )));
    }
    let trigger_value = match trigger.object_value.as_deref() {
        Some(value) => value,
        None => return Ok(None),
    };
    let target_subject = rule.target_subject.clone().unwrap_or_default();
    let target_predicate = rule.target_predicate.clone().unwrap_or_default();
    if target_subject.trim().is_empty() {
        return Ok(None);
    }
    if target_predicate.trim().is_empty() {
        return Ok(None);
    }
    let value = rule
        .value_template
        .as_deref()
        .map(|template| {
            template
                .replace("{value}", trigger_value)
                .replace("{object_value}", trigger_value)
                .replace("{subject}", trigger.subject.as_deref().unwrap_or(""))
                .replace("{predicate}", trigger.predicate.as_deref().unwrap_or(""))
        })
        .or_else(|| rule.value.clone())
        .unwrap_or_else(|| trigger_value.to_string());
    Ok(Some((
        Some(value.clone()),
        ClaimPolarity::Affirmative,
        format!("{} {} is {}.", target_subject, target_predicate, value),
    )))
}

fn correction_claim_status(correction: &CorrectionRecord) -> MemoryStatus {
    match correction.operation {
        CorrectionOperation::Retract => MemoryStatus::Retracted,
        CorrectionOperation::Replace | CorrectionOperation::MarkStale => MemoryStatus::Superseded,
        CorrectionOperation::Tombstone | CorrectionOperation::Forget => MemoryStatus::Tombstoned,
        _ => MemoryStatus::Active,
    }
}

fn correction_targets_claim(correction: &CorrectionRecord, claim: &ClaimRecord) -> bool {
    correction_applies_to_claim_time(correction, claim)
        && (correction.target_ids.iter().any(|id| id == &claim.id)
            || correction
                .target_selector
                .as_deref()
                .map_or(false, |selector| claim_matches_selector(claim, selector)))
}

fn correction_applies_to_claim_time(correction: &CorrectionRecord, claim: &ClaimRecord) -> bool {
    let claim_from = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
    if correction.applies_valid_from_ms.is_none() && correction.applies_valid_to_ms.is_none() {
        return claim_from <= correction.effective_at_ms;
    }
    correction
        .applies_valid_from_ms
        .map_or(true, |from| claim_from >= from)
        && correction
            .applies_valid_to_ms
            .map_or(true, |to| claim_from < to)
}

fn claim_matches_selector(claim: &ClaimRecord, selector: &str) -> bool {
    let selector = selector.trim().to_lowercase();
    if selector.is_empty() {
        return false;
    }
    claim.claim_text.to_lowercase().contains(&selector)
        || claim
            .subject
            .as_deref()
            .map_or(false, |value| value.to_lowercase().contains(&selector))
        || claim
            .predicate
            .as_deref()
            .map_or(false, |value| value.to_lowercase().contains(&selector))
        || claim
            .object_value
            .as_deref()
            .map_or(false, |value| value.to_lowercase().contains(&selector))
}

fn resolve_current_claims(claims: Vec<ClaimRecord>, limit: usize) -> Vec<ClaimRecord> {
    let mut by_key = HashMap::<String, ClaimRecord>::new();
    for claim in claims {
        let key = claim_projection_key(&claim);
        by_key
            .entry(key)
            .and_modify(|current| {
                if claim_is_newer(&claim, current) {
                    *current = claim.clone();
                }
            })
            .or_insert(claim);
    }
    let mut out = by_key.into_values().collect::<Vec<_>>();
    out.sort_by(|a, b| {
        claim_projection_key(a)
            .cmp(&claim_projection_key(b))
            .then_with(|| a.id.cmp(&b.id))
    });
    out.truncate(limit);
    out
}

fn claim_projection_key(claim: &ClaimRecord) -> String {
    if matches!(claim.claim_kind, ClaimKind::Relationship | ClaimKind::Event) {
        return format!(
            "{}\u{0}{}\u{0}{}\u{0}{}",
            format!("{:?}", claim.claim_kind),
            canonical_slot_part(claim.subject.as_deref().unwrap_or("")),
            canonical_slot_part(claim.predicate.as_deref().unwrap_or("")),
            canonical_slot_part(claim.object_value.as_deref().unwrap_or(""))
        );
    }
    if claim.subject.is_some() || claim.predicate.is_some() {
        format!(
            "{}\u{0}{}",
            canonical_slot_part(claim.subject.as_deref().unwrap_or("")),
            canonical_slot_part(claim.predicate.as_deref().unwrap_or(""))
        )
    } else {
        claim.claim_text.clone()
    }
}

fn claim_is_newer(candidate: &ClaimRecord, current: &ClaimRecord) -> bool {
    let candidate_time = candidate.valid_from_ms.unwrap_or(candidate.observed_at_ms);
    let current_time = current.valid_from_ms.unwrap_or(current.observed_at_ms);
    candidate_time > current_time
        || (candidate_time == current_time && candidate.observed_at_ms > current.observed_at_ms)
        || (candidate_time == current_time
            && candidate.observed_at_ms == current.observed_at_ms
            && candidate.confidence.unwrap_or(0.0) > current.confidence.unwrap_or(0.0))
        || (candidate_time == current_time
            && candidate.observed_at_ms == current.observed_at_ms
            && candidate.confidence.unwrap_or(0.0) == current.confidence.unwrap_or(0.0)
            && candidate.id > current.id)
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

fn json_error(err: serde_json::Error) -> Status {
    Status::invalid_argument(format!("memory record JSON encoding failed: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{build_query_state_context, ContextOptions};
    use crate::ingest::{create_manual_claim, CorrectionInput, ManualClaimInput};
    use crate::types::{
        ActorKind, ArtifactKind, ClaimKind, ClaimPolarity, CorrectionAuthority,
        CorrectionOperation, MemoryScope, MemoryStatus, SourceKind, SourceType, Visibility,
    };
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir(name: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "finch_memory_test_{}_{}_{}",
            name,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn scope() -> MemoryScope {
        MemoryScope::new("default")
    }

    fn span_record(id: &str, status: MemoryStatus, valid_from_ms: Option<i64>) -> SpanRecord {
        SpanRecord {
            id: id.to_string(),
            scope: scope(),
            status,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            source_type: SourceType::Episode,
            source_id: "ep_1".to_string(),
            byte_start: 0,
            byte_end: id.len() as i64,
            char_start: 0,
            char_end: id.len() as i64,
            token_start: None,
            token_end: None,
            span_index: 0,
            text: id.to_string(),
            text_hash: id.to_string(),
            chunker_version: "test".to_string(),
            embedding_model: Some("test".to_string()),
            embedding_version: Some("1".to_string()),
            lexical_text: id.to_string(),
            created_at_ms: 1,
            valid_from_ms,
            valid_to_ms: None,
            provenance: Vec::new(),
        }
    }

    fn make_derived_rule_inputs() -> RuleInput {
        RuleInput {
            id: Some("rule_owner_reviewer".to_string()),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            trigger_subject_key: "project".to_string(),
            trigger_predicate_key: "owner".to_string(),
            target_subject_key: "project".to_string(),
            target_predicate_key: "reviewer".to_string(),
            trigger_subject: Some("project".to_string()),
            trigger_predicate: Some("owner".to_string()),
            target_subject: Some("project".to_string()),
            target_predicate: Some("reviewer".to_string()),
            target_match: RuleTargetMatch::ExactSlot,
            action: RuleAction::DeriveValue,
            value_template: Some("{value}".to_string()),
            value: None,
            source_span_ids: vec!["rule_span_owner".to_string()],
            source_episode_ids: vec!["ep_owner".to_string()],
            valid_from_ms: Some(0),
            valid_to_ms: None,
            confidence: Some(1.0),
        }
    }

    fn make_claim(
        scope: &MemoryScope,
        id: &str,
        subject: &str,
        predicate: &str,
        object_value: Option<&str>,
        observed_at_ms: i64,
        claim_kind: ClaimKind,
        polarity: ClaimPolarity,
    ) -> ClaimRecord {
        create_manual_claim(ManualClaimInput {
            id: Some(id.to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: format!("{subject} {predicate} is {}", object_value.unwrap_or("")),
            subject: Some(subject.to_string()),
            predicate: Some(predicate.to_string()),
            object_value: object_value.map(std::string::ToString::to_string),
            claim_kind,
            polarity,
            source_span_ids: vec![format!("span_{id}")],
            source_episode_ids: vec![format!("ep_{id}")],
            asserted_by: "user".to_string(),
            confidence: Some(1.0),
            observed_at_ms,
            valid_from_ms: Some(observed_at_ms),
            valid_to_ms: None,
        })
    }

    #[test]
    fn memory_store_rejects_rules_without_source_evidence() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_source_evidence");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        let mut input = make_derived_rule_inputs();
        input.source_span_ids = Vec::new();
        assert!(store.add_rule(input).is_err());

        let mut second = make_derived_rule_inputs();
        second.id = Some("rule_no_episode".to_string());
        second.source_episode_ids = Vec::new();
        assert!(store.add_rule(second).is_err());

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_stores_explicit_rules_with_provenance() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_with_provenance");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        let input = make_derived_rule_inputs();
        let rule = store.add_rule(input.clone()).unwrap();
        let rules = store.scan_rules(&scope(), 10, None).unwrap();

        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].id, rule.id);
        assert_eq!(
            rules[0].source_span_ids,
            vec!["rule_span_owner".to_string()]
        );
        assert_eq!(rules[0].source_episode_ids, vec!["ep_owner".to_string()]);

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_resolver_applies_derive_rule_on_changed_trigger() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_derive");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        store.add_rule(make_derived_rule_inputs()).unwrap();
        let scope = scope();
        let claim = make_claim(
            &scope,
            "claim_owner",
            "project",
            "owner",
            Some("dana"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );

        let applications = store
            .resolve_rules_for_changed_claims(
                "case-derive",
                &[claim],
                &HashSet::from(["claim_owner".to_string()]),
                3,
            )
            .unwrap();
        assert_eq!(applications.len(), 1);
        let derived = &applications[0].claim;
        assert_eq!(derived.subject.as_deref(), Some("project"));
        assert_eq!(derived.predicate.as_deref(), Some("reviewer"));
        assert_eq!(derived.object_value.as_deref(), Some("dana"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_resolver_marks_dependent_target_unsupported() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_unsupported");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        let mut unsupported_rule = make_derived_rule_inputs();
        let scope = scope();
        unsupported_rule.id = Some("rule_unsupported".to_string());
        unsupported_rule.trigger_subject_key = "account".to_string();
        unsupported_rule.trigger_predicate_key = "payment_vendor".to_string();
        unsupported_rule.target_subject_key = "account".to_string();
        unsupported_rule.target_predicate_key = "billing_contact".to_string();
        unsupported_rule.target_subject = Some("account".to_string());
        unsupported_rule.target_predicate = Some("billing_contact".to_string());
        unsupported_rule.action = RuleAction::MarkUnsupported;
        unsupported_rule.value_template = None;
        unsupported_rule.value = None;
        store.add_rule(unsupported_rule).unwrap();

        let target = make_claim(
            &scope,
            "claim_billing",
            "account",
            "billing_contact",
            Some("morgan"),
            5,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let trigger = make_claim(
            &scope,
            "claim_vendor",
            "account",
            "payment_vendor",
            Some("northstar"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let applications = store
            .resolve_rules_for_changed_claims(
                "case-unsupported",
                &[target, trigger],
                &HashSet::from(["claim_billing".to_string(), "claim_vendor".to_string()]),
                3,
            )
            .unwrap();

        assert_eq!(applications.len(), 1);
        let unsupported = &applications[0].claim;
        assert_eq!(unsupported.subject.as_deref(), Some("account"));
        assert_eq!(unsupported.predicate.as_deref(), Some("billing_contact"));
        assert_eq!(unsupported.object_value, None);
        assert!(unsupported
            .claim_text
            .contains("no current supported value"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_resolver_marks_persisted_current_target_unsupported() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_unsupported_persisted_target");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        let mut unsupported_rule = make_derived_rule_inputs();
        let scope = scope();
        unsupported_rule.id = Some("rule_unsupported_persisted".to_string());
        unsupported_rule.trigger_subject_key = "account".to_string();
        unsupported_rule.trigger_predicate_key = "payment_vendor".to_string();
        unsupported_rule.target_subject_key = "account".to_string();
        unsupported_rule.target_predicate_key = "billing_contact".to_string();
        unsupported_rule.target_subject = Some("account".to_string());
        unsupported_rule.target_predicate = Some("billing_contact".to_string());
        unsupported_rule.action = RuleAction::MarkUnsupported;
        unsupported_rule.value_template = None;
        unsupported_rule.value = None;
        store.add_rule(unsupported_rule).unwrap();

        let target = make_claim(
            &scope,
            "claim_billing_persisted",
            "account",
            "billing_contact",
            Some("morgan"),
            5,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        store.append_claim(&target, None).unwrap();

        let trigger = make_claim(
            &scope,
            "claim_vendor_changed",
            "account",
            "payment_vendor",
            Some("northstar"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        store.append_claim(&trigger, None).unwrap();

        let applications = store
            .resolve_rules_for_changed_claims(
                "case-unsupported-persisted",
                std::slice::from_ref(&trigger),
                &HashSet::from(["claim_vendor_changed".to_string()]),
                3,
            )
            .unwrap();

        assert_eq!(applications.len(), 1);
        let unsupported = &applications[0].claim;
        assert_eq!(unsupported.subject.as_deref(), Some("account"));
        assert_eq!(unsupported.predicate.as_deref(), Some("billing_contact"));
        assert_eq!(unsupported.object_value, None);
        assert!(unsupported
            .claim_text
            .contains("no current supported value"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_resolver_matches_structured_generic_target_for_mark_unsupported() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_structured_generic_target");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        let mut unsupported_rule = make_derived_rule_inputs();
        let scope = scope();
        unsupported_rule.id = Some("rule_vendor_billing_generic".to_string());
        unsupported_rule.trigger_subject_key = "account".to_string();
        unsupported_rule.trigger_predicate_key = "payment_vendor".to_string();
        unsupported_rule.target_subject_key = "billing contact".to_string();
        unsupported_rule.target_predicate_key = "vendor_dependent_slot".to_string();
        unsupported_rule.target_subject = Some("billing contact".to_string());
        unsupported_rule.target_predicate = Some("vendor_dependent_slot".to_string());
        unsupported_rule.target_match = RuleTargetMatch::AnyActiveSlotForSubject;
        unsupported_rule.action = RuleAction::MarkUnsupported;
        unsupported_rule.value_template = None;
        unsupported_rule.value = None;
        store.add_rule(unsupported_rule).unwrap();

        let target = make_claim(
            &scope,
            "claim_billing_contact_old",
            "billing_contact",
            "current_vendor_handler",
            Some("Morgan"),
            5,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let trigger = make_claim(
            &scope,
            "claim_payment_vendor_new",
            "account",
            "payment_vendor",
            Some("Northstar Pay"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let applications = store
            .resolve_rules_for_changed_claims(
                "case-unsupported-generic",
                &[target, trigger],
                &HashSet::from([
                    "claim_billing_contact_old".to_string(),
                    "claim_payment_vendor_new".to_string(),
                ]),
                3,
            )
            .unwrap();

        assert_eq!(applications.len(), 1);
        let unsupported = &applications[0].claim;
        assert_eq!(unsupported.subject.as_deref(), Some("billing_contact"));
        assert_eq!(
            unsupported.predicate.as_deref(),
            Some("current_vendor_handler")
        );
        assert_eq!(unsupported.object_value, None);
        assert!(unsupported
            .claim_text
            .contains("no current supported value"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_resolver_generic_fallback_does_not_invalidate_exact_signal_target() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_generic_target_with_specific_signal");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let scope = scope();

        let mut generic_rule = make_derived_rule_inputs();
        generic_rule.id = Some("rule_vendor_generic_unsupported".to_string());
        generic_rule.trigger_subject_key = "account".to_string();
        generic_rule.trigger_predicate_key = "payment_vendor".to_string();
        generic_rule.target_subject_key = "account".to_string();
        generic_rule.target_predicate_key = "vendor_dependent_slot".to_string();
        generic_rule.target_subject = Some("account".to_string());
        generic_rule.target_predicate = Some("vendor_dependent_slot".to_string());
        generic_rule.target_match = RuleTargetMatch::AnyActiveSlotForSubject;
        generic_rule.action = RuleAction::MarkUnsupported;
        generic_rule.value_template = None;
        generic_rule.value = None;

        let mut specific_rule = make_derived_rule_inputs();
        specific_rule.id = Some("rule_owner_is_vendor".to_string());
        specific_rule.trigger_subject_key = "account".to_string();
        specific_rule.trigger_predicate_key = "payment_vendor".to_string();
        specific_rule.target_subject_key = "account".to_string();
        specific_rule.target_predicate_key = "owner".to_string();
        specific_rule.target_subject = Some("account".to_string());
        specific_rule.target_predicate = Some("owner".to_string());
        specific_rule.action = RuleAction::DeriveValue;
        specific_rule.value_template = Some("owner-from-{value}".to_string());
        specific_rule.value = None;

        store.add_rule(generic_rule).unwrap();
        store.add_rule(specific_rule).unwrap();

        let billing_contact = make_claim(
            &scope,
            "claim_billing_contact_old",
            "account",
            "billing_contact",
            Some("Morgan"),
            5,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let owner = make_claim(
            &scope,
            "claim_owner",
            "account",
            "owner",
            Some("Eli"),
            8,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let trigger = make_claim(
            &scope,
            "claim_vendor_new",
            "account",
            "payment_vendor",
            Some("Northstar Pay"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let applications = store
            .resolve_rules_for_changed_claims(
                "case-unsupported-generic-specific-signal",
                &[billing_contact, owner, trigger],
                &HashSet::from([
                    "claim_billing_contact_old".to_string(),
                    "claim_owner".to_string(),
                    "claim_vendor_new".to_string(),
                ]),
                3,
            )
            .unwrap();

        assert_eq!(applications.len(), 2);
        let unsupported_billing = applications
            .iter()
            .find(|application| {
                application.claim.subject.as_deref() == Some("account")
                    && application.claim.predicate.as_deref() == Some("billing_contact")
                    && application.claim.object_value.is_none()
            })
            .expect("billing contact should be unsupported");
        assert!(unsupported_billing
            .claim
            .claim_text
            .contains("no current supported value"));
        assert!(!applications.iter().any(|application| {
            application.claim.predicate.as_deref() == Some("owner")
                && application.claim.object_value.is_none()
        }));
        assert!(applications
            .iter()
            .any(
                |application| application.claim.subject.as_deref() == Some("account")
                    && application.claim.predicate.as_deref() == Some("owner")
                    && application.claim.object_value.as_deref()
                        == Some("owner-from-Northstar Pay")
            ));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_resolver_derive_value_uses_exact_target_slot() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_exact_target_derive_value");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let scope = scope();

        let mut derive_rule = make_derived_rule_inputs();
        derive_rule.id = Some("rule_owner_from_vendor".to_string());
        derive_rule.trigger_subject_key = "account".to_string();
        derive_rule.trigger_predicate_key = "payment_vendor".to_string();
        derive_rule.target_subject_key = "account".to_string();
        derive_rule.target_predicate_key = "owner".to_string();
        derive_rule.target_subject = Some("account".to_string());
        derive_rule.target_predicate = Some("owner".to_string());
        derive_rule.action = RuleAction::DeriveValue;
        derive_rule.value_template = Some("{value}".to_string());
        derive_rule.value = None;

        store.add_rule(derive_rule).unwrap();

        let owner_slot = make_claim(
            &scope,
            "claim_owner_old",
            "account",
            "owner",
            Some("Eli"),
            5,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let trigger = make_claim(
            &scope,
            "claim_vendor_new",
            "account",
            "payment_vendor",
            Some("Northstar Pay"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let applications = store
            .resolve_rules_for_changed_claims(
                "case-derive-generic-target",
                &[owner_slot, trigger],
                &HashSet::from([
                    "claim_owner_old".to_string(),
                    "claim_vendor_new".to_string(),
                ]),
                3,
            )
            .unwrap();

        assert_eq!(applications.len(), 1);
        assert_eq!(applications[0].claim.predicate.as_deref(), Some("owner"));
        assert_eq!(
            applications[0].claim.object_value.as_deref(),
            Some("Northstar Pay")
        );

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_resolver_supports_two_hop_derivation() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_two_hop");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        store
            .add_rule(RuleInput {
                id: Some("rule_status_mirror".to_string()),
                scope: scope(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                trigger_subject_key: "source".to_string(),
                trigger_predicate_key: "status".to_string(),
                target_subject_key: "mirror".to_string(),
                target_predicate_key: "status".to_string(),
                trigger_subject: Some("source".to_string()),
                trigger_predicate: Some("status".to_string()),
                target_subject: Some("mirror".to_string()),
                target_predicate: Some("status".to_string()),
                target_match: RuleTargetMatch::ExactSlot,
                action: RuleAction::DeriveValue,
                value_template: Some("{value}".to_string()),
                value: None,
                source_span_ids: vec!["rule_span".to_string()],
                source_episode_ids: vec!["ep_rule".to_string()],
                valid_from_ms: Some(0),
                valid_to_ms: None,
                confidence: Some(1.0),
            })
            .unwrap();

        store
            .add_rule(RuleInput {
                id: Some("rule_mirror_downstream".to_string()),
                scope: scope(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                trigger_subject_key: "mirror".to_string(),
                trigger_predicate_key: "status".to_string(),
                target_predicate_key: "status".to_string(),
                target_subject_key: "downstream".to_string(),
                trigger_subject: Some("mirror".to_string()),
                trigger_predicate: Some("status".to_string()),
                target_subject: Some("downstream".to_string()),
                target_predicate: Some("status".to_string()),
                target_match: RuleTargetMatch::ExactSlot,
                action: RuleAction::DeriveValue,
                value_template: Some("{value}".to_string()),
                value: None,
                source_span_ids: vec!["rule_span".to_string()],
                source_episode_ids: vec!["ep_rule".to_string()],
                valid_from_ms: Some(0),
                valid_to_ms: None,
                confidence: Some(1.0),
            })
            .unwrap();

        let scope = scope();
        let changed = make_claim(
            &scope,
            "claim_source_status",
            "source",
            "status",
            Some("green"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let applications = store
            .resolve_rules_for_changed_claims(
                "case-two-hop",
                &[changed],
                &HashSet::from(["claim_source_status".to_string()]),
                3,
            )
            .unwrap();

        assert_eq!(applications.len(), 2);
        let target_subjects = applications
            .iter()
            .map(|application| {
                application
                    .claim
                    .subject
                    .as_deref()
                    .unwrap_or_default()
                    .to_string()
            })
            .collect::<Vec<_>>();
        assert!(target_subjects.iter().any(|value| value == "mirror"));
        assert!(target_subjects.iter().any(|value| value == "downstream"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_rules_for_trigger_slot_and_scope_time_filtering() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_trigger_slot_scope_time");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut base_scope = scope();
        base_scope.tenant_id = Some("tenant-A".to_string());

        let mut by_trigger = make_derived_rule_inputs();
        by_trigger.id = Some("rule_trigger_exact".to_string());
        by_trigger.trigger_subject_key = "Project Alpha".to_string();
        by_trigger.trigger_predicate_key = "owner".to_string();
        by_trigger.valid_from_ms = Some(10);
        by_trigger.valid_to_ms = None;
        by_trigger.scope = base_scope.clone();

        let mut off_scope = scope();
        off_scope.tenant_id = Some("tenant-B".to_string());

        let mut off_scope_rule = make_derived_rule_inputs();
        off_scope_rule.id = Some("rule_off_scope".to_string());
        off_scope_rule.scope = off_scope.clone();
        off_scope_rule.trigger_subject_key = "project alpha".to_string();
        off_scope_rule.trigger_predicate_key = "owner".to_string();
        off_scope_rule.valid_from_ms = Some(5);

        let mut stale_rule = make_derived_rule_inputs();
        stale_rule.id = Some("rule_inactive_or_expired".to_string());
        stale_rule.trigger_subject_key = "project alpha".to_string();
        stale_rule.trigger_predicate_key = "status".to_string();
        stale_rule.valid_from_ms = Some(1);
        stale_rule.valid_to_ms = Some(5);
        stale_rule.scope = base_scope.clone();

        let mut future_rule = make_derived_rule_inputs();
        future_rule.id = Some("rule_future".to_string());
        future_rule.target_predicate_key = "reviewer".to_string();
        future_rule.trigger_subject_key = "project alpha".to_string();
        future_rule.trigger_predicate_key = "owner".to_string();
        future_rule.valid_from_ms = Some(100);
        future_rule.scope = base_scope.clone();

        store.add_rule(by_trigger).unwrap();
        store.add_rule(off_scope_rule).unwrap();
        store.add_rule(stale_rule).unwrap();
        store.add_rule(future_rule).unwrap();

        let filtered = store
            .rules_for_trigger_slot(&base_scope, " Project Alpha ", "owner", 10, Some(50))
            .unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, "rule_trigger_exact".to_string());

        let scoped_all = store.scan_rules(&base_scope, 10, Some(200)).unwrap();
        assert_eq!(scoped_all.len(), 2);
        assert!(scoped_all
            .iter()
            .any(|rule| rule.id == "rule_trigger_exact"));
        assert!(scoped_all.iter().any(|rule| rule.id == "rule_future"));
        assert!(!scoped_all
            .iter()
            .any(|rule| rule.id == "rule_inactive_or_expired"));

        let full = store.scan_rules(&base_scope, 10, None).unwrap();
        assert_eq!(full.len(), 3);

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_rule_limit_applies_after_filtering() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_limit_after_filtering");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut base_scope = scope();
        base_scope.tenant_id = Some("tenant-A".to_string());
        let mut other_scope = scope();
        other_scope.tenant_id = Some("tenant-B".to_string());

        for i in 0..MAX_VECTOR_QUERY_TOPK {
            let mut rule = make_derived_rule_inputs();
            rule.id = Some(format!("rule_off_scope_{i}"));
            rule.scope = other_scope.clone();
            store.add_rule(rule).unwrap();
        }

        let mut valid = make_derived_rule_inputs();
        valid.id = Some("rule_valid_owner".to_string());
        valid.scope = base_scope.clone();
        valid.trigger_subject_key = "project alpha".to_string();
        valid.trigger_predicate_key = "owner".to_string();
        store.add_rule(valid).unwrap();

        let rules = store
            .rules_for_trigger_slot(&base_scope, "project alpha", "owner", 1, None)
            .unwrap();
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].id, "rule_valid_owner");

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_resolver_does_not_loop_on_cycle() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_cycle");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        store
            .add_rule(RuleInput {
                id: Some("rule_a_to_b".to_string()),
                scope: scope(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                trigger_subject_key: "a".to_string(),
                trigger_predicate_key: "status".to_string(),
                target_subject_key: "b".to_string(),
                target_predicate_key: "status".to_string(),
                trigger_subject: Some("a".to_string()),
                trigger_predicate: Some("status".to_string()),
                target_subject: Some("b".to_string()),
                target_predicate: Some("status".to_string()),
                target_match: RuleTargetMatch::ExactSlot,
                action: RuleAction::DeriveValue,
                value_template: Some("{value}".to_string()),
                value: None,
                source_span_ids: vec!["rule_span".to_string()],
                source_episode_ids: vec!["ep_rule".to_string()],
                valid_from_ms: Some(0),
                valid_to_ms: None,
                confidence: Some(1.0),
            })
            .unwrap();
        store
            .add_rule(RuleInput {
                id: Some("rule_b_to_a".to_string()),
                scope: scope(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                trigger_subject_key: "b".to_string(),
                trigger_predicate_key: "status".to_string(),
                target_subject_key: "a".to_string(),
                target_predicate_key: "status".to_string(),
                trigger_subject: Some("b".to_string()),
                trigger_predicate: Some("status".to_string()),
                target_subject: Some("a".to_string()),
                target_predicate: Some("status".to_string()),
                target_match: RuleTargetMatch::ExactSlot,
                action: RuleAction::DeriveValue,
                value_template: Some("{value}".to_string()),
                value: None,
                source_span_ids: vec!["rule_span".to_string()],
                source_episode_ids: vec!["ep_rule".to_string()],
                valid_from_ms: Some(0),
                valid_to_ms: None,
                confidence: Some(1.0),
            })
            .unwrap();

        let scope = scope();
        let changed = make_claim(
            &scope,
            "claim_a",
            "a",
            "status",
            Some("green"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let applications = store
            .resolve_rules_for_changed_claims(
                "case-cycle",
                &[changed],
                &HashSet::from(["claim_a".to_string()]),
                3,
            )
            .unwrap();

        assert_eq!(applications.len(), 1);
        assert_eq!(applications[0].claim.subject.as_deref(), Some("b"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_context_packs_resolved_state_without_runner_plumbing() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("rule_context_pack");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        let mut unsupported_rule = make_derived_rule_inputs();
        unsupported_rule.id = Some("rule_owner_reviewer".to_string());
        unsupported_rule.target_predicate_key = "reviewer".to_string();
        unsupported_rule.target_predicate = Some("reviewer".to_string());
        unsupported_rule.action = RuleAction::DeriveValue;
        store.add_rule(unsupported_rule).unwrap();

        let scope = scope();
        let owner = make_claim(
            &scope,
            "claim_owner_pack",
            "project",
            "owner",
            Some("dana"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        store.append_claim(&owner, None).unwrap();

        let reviewer = make_claim(
            &scope,
            "claim_reviewer_pack",
            "project",
            "reviewer",
            Some("morgan"),
            5,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        store.append_claim(&reviewer, None).unwrap();

        let applications = store
            .resolve_rules_for_changed_claims(
                "case-pack",
                &[owner.clone()],
                &HashSet::from(["claim_owner_pack".to_string()]),
                3,
            )
            .unwrap();
        assert!(!applications.is_empty());

        for application in applications {
            store.append_claim(&application.claim, None).unwrap();
        }

        let claims = store
            .scan_current_claims(&scope, 10, Some(owner.observed_at_ms))
            .unwrap();
        let context =
            build_query_state_context(&[], &claims, &[], &[], &[], ContextOptions::default());
        assert!(context.body.contains("### DerivedState"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_projects_missing_read_time_rule_state() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("read_time_rule_projection");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        let mut rule = make_derived_rule_inputs();
        rule.id = Some("rule_owner_reviewer_read_time".to_string());
        rule.target_predicate_key = "reviewer".to_string();
        rule.target_predicate = Some("reviewer".to_string());
        rule.action = RuleAction::DeriveValue;
        store.add_rule(rule).unwrap();

        let scope = scope();
        let owner = make_claim(
            &scope,
            "claim_owner_read_time",
            "project",
            "owner",
            Some("Dana"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let projected = store
            .project_missing_read_time_rule_state(
                "case-read-time",
                &scope,
                std::slice::from_ref(&owner),
                std::slice::from_ref(&owner),
                Some(10),
            )
            .unwrap();
        assert_eq!(projected.len(), 1);
        assert_eq!(projected[0].subject.as_deref(), Some("project"));
        assert_eq!(projected[0].predicate.as_deref(), Some("reviewer"));
        assert_eq!(projected[0].object_value.as_deref(), Some("Dana"));

        let existing_reviewer = make_claim(
            &scope,
            "claim_reviewer_read_time",
            "project",
            "reviewer",
            Some("Morgan"),
            9,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let suppressed = store
            .project_missing_read_time_rule_state(
                "case-read-time",
                &scope,
                &[owner.clone(), existing_reviewer],
                std::slice::from_ref(&owner),
                Some(10),
            )
            .unwrap();
        assert!(suppressed.is_empty());

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_projects_answer_ready_state_from_core() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("answer_ready_state_projection");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let scope = scope();

        let mut rule = make_derived_rule_inputs();
        rule.id = Some("rule_owner_reviewer_answer_ready".to_string());
        rule.target_predicate_key = "reviewer".to_string();
        rule.target_predicate = Some("reviewer".to_string());
        rule.action = RuleAction::DeriveValue;
        store.add_rule(rule).unwrap();

        let owner = make_claim(
            &scope,
            "claim_project_owner_answer_ready",
            "project",
            "owner",
            Some("Dana"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        store.append_claim(&owner, None).unwrap();

        let unsupported = make_claim(
            &scope,
            "claim_billing_contact_unsupported_answer_ready",
            "account",
            "billing_contact",
            None,
            11,
            ClaimKind::Fact,
            ClaimPolarity::Uncertain,
        );
        store.append_claim(&unsupported, None).unwrap();

        let deleted = make_claim(
            &scope,
            "claim_project_approver_deleted_answer_ready",
            "project",
            "approver",
            Some("Eli"),
            8,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        store.append_claim(&deleted, None).unwrap();
        let tombstone = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_project_approver_deleted_answer_ready".to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "claim".to_string(),
                target_ids: vec![deleted.id.clone()],
                target_selector: None,
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(12),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            12,
        );
        store.add_correction(&tombstone).unwrap();

        let mut member = make_claim(
            &scope,
            "claim_project_member_answer_ready",
            "project",
            "member",
            Some("Morgan"),
            9,
            ClaimKind::Relationship,
            ClaimPolarity::Affirmative,
        );
        member.claim_kind = ClaimKind::Relationship;
        store.append_claim(&member, None).unwrap();

        store
            .add_entity(
                EntityInput {
                    id: Some("entity_project_answer_ready".to_string()),
                    scope: scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    entity_type: "project".to_string(),
                    canonical_name: "Project".to_string(),
                    aliases: vec!["project".to_string()],
                    source_claim_ids: vec![owner.id.clone()],
                    merge_parent_ids: Vec::new(),
                    split_from_id: None,
                    confidence: Some(1.0),
                },
                None,
            )
            .unwrap();

        let hits = vec![
            SpanSearchHit {
                span: span_record("span_claim_project_owner_answer_ready", MemoryStatus::Active, Some(10)),
                score: 1.0,
            },
            SpanSearchHit {
                span: span_record("span_claim_project_member_answer_ready", MemoryStatus::Active, Some(9)),
                score: 0.9,
            },
        ];

        let projection = store
            .project_answer_ready_state(
                "case-answer-ready",
                &scope,
                "project owner reviewer approver member billing contact",
                &hits,
                20,
                20,
                Some(13),
            )
            .unwrap();

        assert!(projection
            .claims
            .iter()
            .any(|claim| claim.id == "claim_project_owner_answer_ready"));
        assert!(projection
            .claims
            .iter()
            .any(|claim| claim.asserted_by == "extractor_derived"
                && claim.predicate.as_deref() == Some("reviewer")));
        assert!(projection
            .claims
            .iter()
            .any(|claim| claim.id == "claim_billing_contact_unsupported_answer_ready"
                && matches!(claim.polarity, ClaimPolarity::Uncertain)));
        assert!(projection
            .claims
            .iter()
            .any(|claim| claim.id == "claim_project_approver_deleted_answer_ready"
                && claim.status == MemoryStatus::Tombstoned));
        assert!(projection
            .claims
            .iter()
            .any(|claim| claim.id == "claim_project_member_answer_ready"
                && matches!(claim.claim_kind, ClaimKind::Relationship)));
        assert!(projection
            .corrections
            .iter()
            .any(|correction| correction.id == "corr_project_approver_deleted_answer_ready"));
        assert!(projection
            .entities
            .iter()
            .any(|entity| entity.id == "entity_project_answer_ready"));
        assert!(projection
            .proof_span_ids
            .iter()
            .any(|id| id == "span_claim_project_owner_answer_ready"));

        let context = build_query_state_context(
            &[],
            &projection.claims,
            &projection.corrections,
            &[],
            &hits,
            ContextOptions::default(),
        );
        assert!(context.body.contains("### TombstoneState"));
        assert!(context.body.contains("### UnsupportedState"));
        assert!(context.body.contains("### DerivedState"));
        assert!(context.body.contains("### CurrentState"));
        assert!(context.body.contains("### SetState"));
        assert!(!context.body.contains("EntityStateCard entity_state:project"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_persists_active_records() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("persist");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let ingested = store
            .ingest_episode(
                EpisodeInput {
                    id: Some("ep_store".to_string()),
                    scope: scope(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    source_kind: SourceKind::UserMessage,
                    actor: ActorKind::User,
                    sequence_no: 1,
                    event_time_ms: Some(10),
                    valid_from_ms: None,
                    valid_to_ms: None,
                    raw_text: "alpha beta gamma".to_string(),
                    blob_ref: None,
                    mime_type: Some("text/plain".to_string()),
                    causal_parent_ids: Vec::new(),
                    metadata_json: None,
                },
                11,
                &ChunkOptions {
                    max_chars: 8,
                    overlap_chars: 0,
                    chunker_version: "test".to_string(),
                },
            )
            .unwrap();
        assert_eq!(ingested.spans.len(), 2);

        let correction = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_store".to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "span".to_string(),
                target_ids: vec![ingested.spans[0].id.clone()],
                target_selector: None,
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: None,
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            12,
        );
        store.add_correction(&correction).unwrap();
        drop(store);

        let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
        assert_eq!(reopened.path, dir);
        let _ = std::fs::remove_dir_all(&reopened.path);
    }

    #[test]
    fn memory_store_ingests_artifact_text_as_keyword_searchable_spans() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("artifact_text");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let artifact = ArtifactRecord {
            id: "artifact_text".to_string(),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            artifact_kind: ArtifactKind::File,
            title: "notes.md".to_string(),
            uri: Some("file:///notes.md".to_string()),
            blob_ref: None,
            mime_type: Some("text/markdown".to_string()),
            content_hash: "artifact_hash".to_string(),
            source_created_at_ms: None,
            source_modified_at_ms: None,
            created_at_ms: 20,
            ingested_at_ms: 20,
            valid_from_ms: Some(20),
            valid_to_ms: None,
            extracted_text_ref: None,
            metadata_json: None,
        };
        let ingested = store
            .ingest_artifact_text(
                artifact,
                "Artifact text contains RARE-ARTIFACT-KEY.",
                &ChunkOptions {
                    max_chars: 200,
                    overlap_chars: 0,
                    chunker_version: "test".to_string(),
                },
            )
            .unwrap();
        assert_eq!(ingested.spans.len(), 1);
        assert_eq!(ingested.spans[0].source_id, "artifact_text");
        let hits = store
            .keyword_search_spans(&scope(), "RARE-ARTIFACT-KEY", 10, 100, Some(20))
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].span.source_id, "artifact_text");
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_artifact_limit_applies_after_scope_filtering() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("artifact_limit_after_filtering");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());
        let mut other_scope = scope();
        other_scope.user_id = Some("other_user".to_string());

        for i in 0..MAX_VECTOR_QUERY_TOPK {
            store
                .append_artifact(&ArtifactRecord {
                    id: format!("artifact_other_{i}"),
                    scope: other_scope.clone(),
                    status: MemoryStatus::Active,
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    artifact_kind: ArtifactKind::File,
                    title: format!("other-{i}.md"),
                    uri: None,
                    blob_ref: None,
                    mime_type: Some("text/markdown".to_string()),
                    content_hash: format!("artifact_other_hash_{i}"),
                    source_created_at_ms: None,
                    source_modified_at_ms: None,
                    created_at_ms: 10,
                    ingested_at_ms: 10,
                    valid_from_ms: Some(10),
                    valid_to_ms: None,
                    extracted_text_ref: None,
                    metadata_json: None,
                })
                .unwrap();
        }
        store
            .append_artifact(&ArtifactRecord {
                id: "artifact_target_runbook".to_string(),
                scope: target_scope.clone(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                artifact_kind: ArtifactKind::File,
                title: "target-runbook.md".to_string(),
                uri: None,
                blob_ref: None,
                mime_type: Some("text/markdown".to_string()),
                content_hash: "artifact_target_hash".to_string(),
                source_created_at_ms: None,
                source_modified_at_ms: None,
                created_at_ms: 20,
                ingested_at_ms: 20,
                valid_from_ms: Some(20),
                valid_to_ms: None,
                extracted_text_ref: None,
                metadata_json: None,
            })
            .unwrap();

        let artifacts = store.scan_artifacts(&target_scope, 1, Some(30)).unwrap();
        assert_eq!(artifacts.len(), 1);
        assert_eq!(artifacts[0].id, "artifact_target_runbook");
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_keyword_search_chunks_large_term_queries() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("keyword_many_terms");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        let mut span = span_record("many_terms_span", MemoryStatus::Active, Some(1));
        span.text = "term39 should be found".to_string();
        span.lexical_text = span.text.clone();
        store.append_span(&span, Some(&[1.0, 0.0, 0.0])).unwrap();

        let query = (0..40)
            .map(|i| format!("term{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let hits = store
            .keyword_search_spans(&scope(), &query, 10, 100, Some(1))
            .unwrap();

        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].span.id, "many_terms_span");
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_keyword_search_chunks_large_span_id_fetches() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("keyword_many_ids");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        for i in 0..40 {
            let mut span = span_record(
                &format!("many_ids_span_{i:02}"),
                MemoryStatus::Active,
                Some(1),
            );
            span.text = format!("alpha shared memory {i}");
            span.lexical_text = span.text.clone();
            store.append_span(&span, Some(&[1.0, 0.0, 0.0])).unwrap();
        }

        let hits = store
            .keyword_search_spans(&scope(), "alpha", 40, 100, Some(1))
            .unwrap();

        assert_eq!(hits.len(), 40);
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_completes_span_evidence_with_neighbors() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("span_neighbors");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

        let mut before = span_record("span_before", MemoryStatus::Active, Some(1));
        before.span_index = 0;
        let mut middle = span_record("span_middle", MemoryStatus::Active, Some(1));
        middle.span_index = 1;
        let mut after = span_record("span_after", MemoryStatus::Active, Some(1));
        after.span_index = 2;
        for span in [&before, &middle, &after] {
            store.append_span(span, Some(&[1.0, 0.0, 0.0])).unwrap();
        }

        let completed = store
            .complete_span_evidence(
                &scope(),
                &[SpanSearchHit {
                    span: middle,
                    score: 1.0,
                }],
                1,
                1,
                100,
                Some(2),
            )
            .unwrap();
        let ids = completed
            .iter()
            .map(|hit| hit.span.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["span_before", "span_middle", "span_after"]);
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_scan_span_limit_applies_after_scope_filtering() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("span_scan_limit_after_filtering");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());
        let mut other_scope = scope();
        other_scope.user_id = Some("other_user".to_string());

        for i in 0..MAX_VECTOR_QUERY_TOPK {
            let mut span = span_record(&format!("span_other_{i}"), MemoryStatus::Active, Some(1));
            span.scope = other_scope.clone();
            store.append_span(&span, Some(&[1.0, 0.0, 0.0])).unwrap();
        }
        let mut target = span_record("span_target_proof", MemoryStatus::Active, Some(1));
        target.scope = target_scope.clone();
        store.append_span(&target, Some(&[1.0, 0.0, 0.0])).unwrap();

        let spans = store.scan_spans(&target_scope, 1, Some(2)).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].id, "span_target_proof");
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_queries_persisted_spans_and_applies_corrections() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("query_spans");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut query_scope = scope();
        query_scope.user_id = Some("user_1".to_string());
        let mut other_scope = scope();
        other_scope.user_id = Some("user_2".to_string());
        let mut active = span_record("active", MemoryStatus::Active, Some(1));
        active.scope = query_scope.clone();
        let mut future = span_record("future", MemoryStatus::Active, Some(100));
        future.scope = query_scope.clone();
        let mut tombstoned = span_record("gone", MemoryStatus::Tombstoned, Some(1));
        tombstoned.scope = query_scope.clone();
        let mut other_user = span_record("other", MemoryStatus::Active, Some(1));
        other_user.scope = other_scope.clone();
        store.append_span(&active, Some(&[1.0, 0.0, 0.0])).unwrap();
        store.append_span(&future, Some(&[1.0, 0.0, 0.0])).unwrap();
        store
            .append_span(&tombstoned, Some(&[1.0, 0.0, 0.0]))
            .unwrap();
        store
            .append_span(&other_user, Some(&[1.0, 0.0, 0.0]))
            .unwrap();
        drop(store);

        let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
        let hits = reopened
            .query_spans(&query_scope, vec![1.0, 0.0, 0.0], 10, Some(10))
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].span.id, "active");

        let keyword_hits = reopened
            .keyword_search_spans(&query_scope, "active", 10, 100, Some(10))
            .unwrap();
        assert_eq!(keyword_hits.len(), 1);
        assert_eq!(keyword_hits[0].span.id, "active");

        let hybrid_hits = reopened
            .hybrid_search_spans(
                &query_scope,
                vec![1.0, 0.0, 0.0],
                "active",
                10,
                100,
                Some(10),
            )
            .unwrap();
        assert_eq!(hybrid_hits.len(), 1);
        assert_eq!(hybrid_hits[0].span.id, "active");

        let recall_20_hits = reopened
            .query_spans(&query_scope, vec![1.0, 0.0, 0.0], 20, Some(10))
            .unwrap();
        assert_eq!(recall_20_hits.len(), 1);
        assert_eq!(recall_20_hits[0].span.id, "active");

        let correction = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_query".to_string()),
                scope: query_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "span".to_string(),
                target_ids: vec!["active".to_string()],
                target_selector: None,
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: None,
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            12,
        );
        for i in 0..DEFAULT_CORRECTION_SCAN_LIMIT {
            let irrelevant = crate::ingest::add_correction(
                CorrectionInput {
                    id: Some(format!("corr_irrelevant_{i}")),
                    scope: other_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    operation: CorrectionOperation::Tombstone,
                    target_type: "span".to_string(),
                    target_ids: vec!["active".to_string()],
                    target_selector: None,
                    new_value: None,
                    reason: None,
                    actor: ActorKind::User,
                    authority: CorrectionAuthority::User,
                    effective_at_ms: None,
                    applies_valid_from_ms: None,
                    applies_valid_to_ms: None,
                    cascade_policy: None,
                    metadata_json: None,
                },
                12,
            );
            reopened.add_correction(&irrelevant).unwrap();
        }
        reopened.add_correction(&correction).unwrap();
        let historical_hits = reopened
            .query_spans(&query_scope, vec![1.0, 0.0, 0.0], 10, Some(10))
            .unwrap();
        assert_eq!(historical_hits.len(), 1);

        let hits = reopened
            .query_spans(&query_scope, vec![1.0, 0.0, 0.0], 10, Some(12))
            .unwrap();
        assert!(hits.is_empty());

        let hits = reopened
            .query_spans_with_corrections(
                &query_scope,
                vec![1.0, 0.0, 0.0],
                10,
                Some(12),
                &[correction],
            )
            .unwrap();
        assert!(hits.is_empty());
        let _ = std::fs::remove_dir_all(&reopened.path);
    }

    #[test]
    fn memory_store_vector_span_limit_applies_after_scope_filtering() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("span_vector_limit_after_filtering");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());
        let mut other_scope = scope();
        other_scope.user_id = Some("other_user".to_string());

        for i in 0..MAX_VECTOR_QUERY_TOPK {
            let mut span = span_record(&format!("span_other_{i}"), MemoryStatus::Active, Some(1));
            span.scope = other_scope.clone();
            store.append_span(&span, Some(&[1.0, 0.0, 0.0])).unwrap();
        }
        let mut target = span_record("span_target_vector", MemoryStatus::Active, Some(1));
        target.scope = target_scope.clone();
        store.append_span(&target, Some(&[1.0, 0.0, 0.0])).unwrap();

        let hits = store
            .query_spans(&target_scope, vec![1.0, 0.0, 0.0], 1, Some(2))
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].span.id, "span_target_vector");
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_span_selector_tombstone_survives_future_correction_saturation() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("span_selector_future_saturation");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());
        let mut target = span_record("span_target_selector", MemoryStatus::Active, Some(1));
        target.scope = target_scope.clone();
        target.text = "Runbook token SELECTOR-TOMBSTONE.".to_string();
        target.lexical_text = target.text.clone();
        store.append_span(&target, Some(&[1.0, 0.0, 0.0])).unwrap();

        for i in 0..DEFAULT_CORRECTION_SCAN_LIMIT {
            let correction = crate::ingest::add_correction(
                CorrectionInput {
                    id: Some(format!("corr_future_selector_{i}")),
                    scope: target_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    operation: CorrectionOperation::Tombstone,
                    target_type: "span".to_string(),
                    target_ids: Vec::new(),
                    target_selector: Some("SELECTOR-TOMBSTONE".to_string()),
                    new_value: None,
                    reason: None,
                    actor: ActorKind::User,
                    authority: CorrectionAuthority::User,
                    effective_at_ms: Some(100),
                    applies_valid_from_ms: None,
                    applies_valid_to_ms: None,
                    cascade_policy: None,
                    metadata_json: None,
                },
                100,
            );
            store.add_correction(&correction).unwrap();
        }
        let tombstone = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_target_selector_deleted".to_string()),
                scope: target_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "span".to_string(),
                target_ids: Vec::new(),
                target_selector: Some("SELECTOR-TOMBSTONE".to_string()),
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(12),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            12,
        );
        store.add_correction(&tombstone).unwrap();

        let historical = store
            .query_spans(&target_scope, vec![1.0, 0.0, 0.0], 10, Some(10))
            .unwrap();
        assert_eq!(historical.len(), 1);
        let current = store
            .query_spans(&target_scope, vec![1.0, 0.0, 0.0], 10, Some(12))
            .unwrap();
        assert!(current.is_empty());
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_persists_manual_claims_by_scope_and_time() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("claims");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut user_1 = scope();
        user_1.user_id = Some("user_1".to_string());
        store
            .add_manual_claim(
                ManualClaimInput {
                    id: Some("claim_user_1".to_string()),
                    scope: user_1.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    claim_text: "User prefers compact Rust examples.".to_string(),
                    subject: Some("user".to_string()),
                    predicate: Some("prefers".to_string()),
                    object_value: Some("compact Rust examples".to_string()),
                    claim_kind: ClaimKind::Preference,
                    polarity: ClaimPolarity::Affirmative,
                    source_span_ids: Vec::new(),
                    source_episode_ids: Vec::new(),
                    asserted_by: "user".to_string(),
                    confidence: Some(1.0),
                    observed_at_ms: 10,
                    valid_from_ms: Some(10),
                    valid_to_ms: None,
                },
                Some(&[1.0, 0.0, 0.0]),
            )
            .unwrap();
        store
            .add_manual_claim(
                ManualClaimInput {
                    id: Some("claim_user_2".to_string()),
                    scope: {
                        let mut scope = scope();
                        scope.user_id = Some("user_2".to_string());
                        scope
                    },
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    claim_text: "Other user prefers verbose examples.".to_string(),
                    subject: Some("user".to_string()),
                    predicate: Some("prefers".to_string()),
                    object_value: Some("verbose examples".to_string()),
                    claim_kind: ClaimKind::Preference,
                    polarity: ClaimPolarity::Affirmative,
                    source_span_ids: Vec::new(),
                    source_episode_ids: Vec::new(),
                    asserted_by: "user".to_string(),
                    confidence: Some(1.0),
                    observed_at_ms: 10,
                    valid_from_ms: Some(10),
                    valid_to_ms: Some(20),
                },
                Some(&[0.0, 1.0, 0.0]),
            )
            .unwrap();
        drop(store);

        let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
        let current = reopened.scan_claims(&user_1, 100, Some(30)).unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].id, "claim_user_1");
        assert!(current[0].claim_text.contains("compact"));
        let _ = std::fs::remove_dir_all(&reopened.path);
    }

    #[test]
    fn memory_store_resolves_current_claims_with_latest_and_corrections() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("current_claims");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut user = scope();
        user.user_id = Some("user_claim_current".to_string());

        for (id, city, at) in [
            ("claim_city_old", "Toronto", 10),
            ("claim_city_new", "Vancouver", 20),
        ] {
            store
                .add_manual_claim(
                    ManualClaimInput {
                        id: Some(id.to_string()),
                        scope: user.clone(),
                        visibility: Visibility::Private,
                        policy_tags: Vec::new(),
                        claim_text: format!("User lives in {city}."),
                        subject: Some("user".to_string()),
                        predicate: Some("lives_in".to_string()),
                        object_value: Some(city.to_string()),
                        claim_kind: ClaimKind::Fact,
                        polarity: ClaimPolarity::Affirmative,
                        source_span_ids: Vec::new(),
                        source_episode_ids: Vec::new(),
                        asserted_by: "user".to_string(),
                        confidence: Some(1.0),
                        observed_at_ms: at,
                        valid_from_ms: Some(at),
                        valid_to_ms: None,
                    },
                    None,
                )
                .unwrap();
        }

        let historical = store.scan_current_claims(&user, 10, Some(15)).unwrap();
        assert_eq!(historical.len(), 1);
        assert_eq!(historical[0].object_value.as_deref(), Some("Toronto"));

        let current = store.scan_current_claims(&user, 10, Some(21)).unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].object_value.as_deref(), Some("Vancouver"));

        let correction = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_claim_city_new".to_string()),
                scope: user.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "claim".to_string(),
                target_ids: Vec::new(),
                target_selector: Some("Vancouver".to_string()),
                new_value: None,
                reason: Some("outdated".to_string()),
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(25),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            25,
        );
        store.add_correction(&correction).unwrap();

        let after_correction = store.scan_current_claims(&user, 10, Some(30)).unwrap();
        assert_eq!(after_correction.len(), 1);
        assert_eq!(after_correction[0].status, MemoryStatus::Tombstoned);
        assert_eq!(
            after_correction[0].object_value.as_deref(),
            Some("Vancouver")
        );

        let mut replace_scope = scope();
        replace_scope.user_id = Some("user_claim_replace".to_string());
        let mut old_owner = make_claim(
            &replace_scope,
            "claim_project_owner_morgan",
            "project",
            "owner",
            Some("Morgan"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        old_owner.valid_to_ms = Some(30);
        store
            .append_claim(&old_owner, None)
            .unwrap();
        let before_replace = store
            .scan_current_claims(&replace_scope, 10, Some(15))
            .unwrap();
        assert_eq!(before_replace.len(), 1);
        assert_eq!(before_replace[0].object_value.as_deref(), Some("Morgan"));

        let replacement = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_project_owner_replace".to_string()),
                scope: replace_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Replace,
                target_type: "claim".to_string(),
                target_ids: vec!["claim_project_owner_morgan".to_string()],
                target_selector: None,
                new_value: Some("Dana".to_string()),
                reason: Some("owner changed".to_string()),
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(20),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            20,
        );
        store.add_correction(&replacement).unwrap();

        let replaced = store
            .scan_current_claims(&replace_scope, 10, Some(25))
            .unwrap();
        assert_eq!(replaced.len(), 1);
        assert_eq!(replaced[0].status, MemoryStatus::Active);
        assert_eq!(replaced[0].object_value.as_deref(), Some("Dana"));
        assert_eq!(replaced[0].asserted_by, "correction_replace");
        assert!(replaced[0].source_span_ids.is_empty());
        assert!(replaced[0].source_episode_ids.is_empty());
        assert_eq!(replaced[0].valid_from_ms, Some(20));
        assert_eq!(replaced[0].valid_to_ms, Some(30));
        assert_eq!(
            replaced[0].correction_ids,
            vec!["corr_project_owner_replace".to_string()]
        );
        assert!(store
            .scan_current_claims(&replace_scope, 10, Some(31))
            .unwrap()
            .is_empty());

        for (id, owner, predicate, at) in [
            ("claim_owner_old", "Eli", "Owner", 40),
            ("claim_owner_new", "Dana", " owner ", 50),
        ] {
            store
                .add_manual_claim(
                    ManualClaimInput {
                        id: Some(id.to_string()),
                        scope: user.clone(),
                        visibility: Visibility::Private,
                        policy_tags: Vec::new(),
                        claim_text: format!("Project owner is {owner}."),
                        subject: Some("project".to_string()),
                        predicate: Some(predicate.to_string()),
                        object_value: Some(owner.to_string()),
                        claim_kind: ClaimKind::Fact,
                        polarity: ClaimPolarity::Affirmative,
                        source_span_ids: Vec::new(),
                        source_episode_ids: Vec::new(),
                        asserted_by: "user".to_string(),
                        confidence: Some(1.0),
                        observed_at_ms: at,
                        valid_from_ms: Some(at),
                        valid_to_ms: None,
                    },
                    None,
                )
                .unwrap();
        }
        let owner = store.scan_current_claims(&user, 10, Some(60)).unwrap();
        let owner_values = owner
            .iter()
            .filter(|claim| {
                claim.subject.as_deref() == Some("project")
                    && claim.predicate.as_deref().map(str::trim) == Some("owner")
            })
            .map(|claim| claim.object_value.as_deref())
            .collect::<Vec<_>>();
        assert_eq!(owner_values, vec![Some("Dana")]);
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_current_claim_limit_applies_after_filtering() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("current_claim_limit_after_filtering");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());
        let mut other_scope = scope();
        other_scope.user_id = Some("other_user".to_string());

        for i in 0..MAX_VECTOR_QUERY_TOPK {
            let id = format!("claim_other_{i}");
            store
                .append_claim(
                    &make_claim(
                        &other_scope,
                        &id,
                        "user",
                        "timezone",
                        Some("UTC"),
                        10,
                        ClaimKind::Fact,
                        ClaimPolarity::Affirmative,
                    ),
                    None,
                )
                .unwrap();
        }
        store
            .append_claim(
                &make_claim(
                    &target_scope,
                    "claim_target_timezone",
                    "user",
                    "timezone",
                    Some("America/Toronto"),
                    20,
                    ClaimKind::Fact,
                    ClaimPolarity::Affirmative,
                ),
                None,
            )
            .unwrap();

        let current = store
            .scan_current_claims(&target_scope, 1, Some(30))
            .unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].object_value.as_deref(), Some("America/Toronto"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_claim_tombstone_survives_off_scope_correction_saturation() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("claim_tombstone_scope_saturation");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());
        let mut other_scope = scope();
        other_scope.user_id = Some("other_user".to_string());

        store
            .append_claim(
                &make_claim(
                    &target_scope,
                    "claim_target_owner",
                    "project",
                    "owner",
                    Some("Morgan"),
                    10,
                    ClaimKind::Fact,
                    ClaimPolarity::Affirmative,
                ),
                None,
            )
            .unwrap();

        for i in 0..DEFAULT_CORRECTION_SCAN_LIMIT {
            let correction = crate::ingest::add_correction(
                CorrectionInput {
                    id: Some(format!("corr_other_{i}")),
                    scope: other_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    operation: CorrectionOperation::Tombstone,
                    target_type: "claim".to_string(),
                    target_ids: vec![format!("other_claim_{i}")],
                    target_selector: None,
                    new_value: None,
                    reason: None,
                    actor: ActorKind::User,
                    authority: CorrectionAuthority::User,
                    effective_at_ms: None,
                    applies_valid_from_ms: None,
                    applies_valid_to_ms: None,
                    cascade_policy: None,
                    metadata_json: None,
                },
                20,
            );
            store.add_correction(&correction).unwrap();
        }

        let tombstone = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_target_owner_deleted".to_string()),
                scope: target_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "claim".to_string(),
                target_ids: vec!["claim_target_owner".to_string()],
                target_selector: None,
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: None,
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            21,
        );
        store.add_correction(&tombstone).unwrap();

        let current = store
            .scan_current_claims(&target_scope, 10, Some(22))
            .unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].id, "claim_target_owner");
        assert_eq!(current[0].status, MemoryStatus::Tombstoned);

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_claim_tombstone_survives_future_correction_saturation() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("claim_tombstone_future_saturation");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());

        store
            .append_claim(
                &make_claim(
                    &target_scope,
                    "claim_target_owner",
                    "project",
                    "owner",
                    Some("Morgan"),
                    10,
                    ClaimKind::Fact,
                    ClaimPolarity::Affirmative,
                ),
                None,
            )
            .unwrap();

        for i in 0..DEFAULT_CORRECTION_SCAN_LIMIT {
            let correction = crate::ingest::add_correction(
                CorrectionInput {
                    id: Some(format!("corr_future_{i}")),
                    scope: target_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    operation: CorrectionOperation::Tombstone,
                    target_type: "claim".to_string(),
                    target_ids: vec!["claim_target_owner".to_string()],
                    target_selector: None,
                    new_value: None,
                    reason: None,
                    actor: ActorKind::User,
                    authority: CorrectionAuthority::User,
                    effective_at_ms: Some(100),
                    applies_valid_from_ms: None,
                    applies_valid_to_ms: None,
                    cascade_policy: None,
                    metadata_json: None,
                },
                100,
            );
            store.add_correction(&correction).unwrap();
        }

        let tombstone = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_target_owner_deleted".to_string()),
                scope: target_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "claim".to_string(),
                target_ids: vec!["claim_target_owner".to_string()],
                target_selector: None,
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(21),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            21,
        );
        store.add_correction(&tombstone).unwrap();

        let current = store
            .scan_current_claims(&target_scope, 10, Some(22))
            .unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].id, "claim_target_owner");
        assert_eq!(current[0].status, MemoryStatus::Tombstoned);

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_claim_tombstone_survives_same_scope_unrelated_correction_saturation() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("claim_tombstone_unrelated_saturation");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());

        store
            .append_claim(
                &make_claim(
                    &target_scope,
                    "claim_target_owner",
                    "project",
                    "owner",
                    Some("Morgan"),
                    10,
                    ClaimKind::Fact,
                    ClaimPolarity::Affirmative,
                ),
                None,
            )
            .unwrap();

        for i in 0..DEFAULT_CORRECTION_SCAN_LIMIT {
            let correction = crate::ingest::add_correction(
                CorrectionInput {
                    id: Some(format!("corr_unrelated_{i}")),
                    scope: target_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    operation: CorrectionOperation::Tombstone,
                    target_type: "claim".to_string(),
                    target_ids: vec![format!("claim_unrelated_{i}")],
                    target_selector: None,
                    new_value: None,
                    reason: None,
                    actor: ActorKind::User,
                    authority: CorrectionAuthority::User,
                    effective_at_ms: Some(20),
                    applies_valid_from_ms: None,
                    applies_valid_to_ms: None,
                    cascade_policy: None,
                    metadata_json: None,
                },
                20,
            );
            store.add_correction(&correction).unwrap();
        }

        let tombstone = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_target_owner_deleted".to_string()),
                scope: target_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "claim".to_string(),
                target_ids: vec!["claim_target_owner".to_string()],
                target_selector: None,
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(21),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            21,
        );
        store.add_correction(&tombstone).unwrap();

        let current = store
            .scan_current_claims(&target_scope, 10, Some(22))
            .unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].id, "claim_target_owner");
        assert_eq!(current[0].status, MemoryStatus::Tombstoned);

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_claim_selector_tombstone_survives_unrelated_correction_saturation() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("claim_selector_tombstone_saturation");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());

        store
            .append_claim(
                &make_claim(
                    &target_scope,
                    "claim_target_owner",
                    "project",
                    "owner",
                    Some("Morgan"),
                    10,
                    ClaimKind::Fact,
                    ClaimPolarity::Affirmative,
                ),
                None,
            )
            .unwrap();

        for i in 0..DEFAULT_CORRECTION_SCAN_LIMIT {
            let correction = crate::ingest::add_correction(
                CorrectionInput {
                    id: Some(format!("corr_unrelated_selector_blocker_{i}")),
                    scope: target_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    operation: CorrectionOperation::Tombstone,
                    target_type: "claim".to_string(),
                    target_ids: vec![format!("claim_unrelated_{i}")],
                    target_selector: None,
                    new_value: None,
                    reason: None,
                    actor: ActorKind::User,
                    authority: CorrectionAuthority::User,
                    effective_at_ms: Some(20),
                    applies_valid_from_ms: None,
                    applies_valid_to_ms: None,
                    cascade_policy: None,
                    metadata_json: None,
                },
                20,
            );
            store.add_correction(&correction).unwrap();
        }

        let tombstone = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_target_owner_selector_deleted".to_string()),
                scope: target_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "claim".to_string(),
                target_ids: Vec::new(),
                target_selector: Some("Morgan".to_string()),
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(21),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            21,
        );
        store.add_correction(&tombstone).unwrap();

        let current = store
            .scan_current_claims(&target_scope, 10, Some(22))
            .unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].id, "claim_target_owner");
        assert_eq!(current[0].status, MemoryStatus::Tombstoned);

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_context_corrections_are_targeted_to_claims_and_spans() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("context_corrections_targeted");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());

        let claim = make_claim(
            &target_scope,
            "claim_target_owner",
            "project",
            "owner",
            Some("Morgan"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let mut span = span_record("span_target_owner", MemoryStatus::Active, Some(10));
        span.scope = target_scope.clone();
        store.append_span(&span, Some(&[1.0, 0.0, 0.0])).unwrap();

        for i in 0..DEFAULT_CORRECTION_SCAN_LIMIT {
            let correction = crate::ingest::add_correction(
                CorrectionInput {
                    id: Some(format!("corr_unrelated_context_{i}")),
                    scope: target_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    operation: CorrectionOperation::Tombstone,
                    target_type: if i % 2 == 0 {
                        "claim".to_string()
                    } else {
                        "span".to_string()
                    },
                    target_ids: vec![format!("unrelated_target_{i}")],
                    target_selector: None,
                    new_value: None,
                    reason: None,
                    actor: ActorKind::User,
                    authority: CorrectionAuthority::User,
                    effective_at_ms: Some(20),
                    applies_valid_from_ms: None,
                    applies_valid_to_ms: None,
                    cascade_policy: None,
                    metadata_json: None,
                },
                20,
            );
            store.add_correction(&correction).unwrap();
        }

        for (id, target_type, target_id) in [
            ("corr_claim_target_deleted", "claim", "claim_target_owner"),
            ("corr_span_target_deleted", "span", "span_target_owner"),
        ] {
            let correction = crate::ingest::add_correction(
                CorrectionInput {
                    id: Some(id.to_string()),
                    scope: target_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    operation: CorrectionOperation::Tombstone,
                    target_type: target_type.to_string(),
                    target_ids: vec![target_id.to_string()],
                    target_selector: None,
                    new_value: None,
                    reason: None,
                    actor: ActorKind::User,
                    authority: CorrectionAuthority::User,
                    effective_at_ms: Some(21),
                    applies_valid_from_ms: None,
                    applies_valid_to_ms: None,
                    cascade_policy: None,
                    metadata_json: None,
                },
                21,
            );
            store.add_correction(&correction).unwrap();
        }

        let corrections = store
            .scan_context_corrections(
                &target_scope,
                std::slice::from_ref(&claim),
                &[SpanSearchHit {
                    span: span.clone(),
                    score: 1.0,
                }],
                Some(22),
            )
            .unwrap();
        let ids = corrections
            .iter()
            .map(|correction| correction.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            vec!["corr_claim_target_deleted", "corr_span_target_deleted"]
        );

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_keeps_relationship_claims_as_set_members() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("relationship_set_claims");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut user = scope();
        user.user_id = Some("user_claim_set".to_string());

        for (id, club, at) in [
            ("claim_club_salsa", "salsa club", 10),
            ("claim_club_chess", "chess club", 20),
        ] {
            store
                .add_manual_claim(
                    ManualClaimInput {
                        id: Some(id.to_string()),
                        scope: user.clone(),
                        visibility: Visibility::Private,
                        policy_tags: Vec::new(),
                        claim_text: format!("User joined the {club}."),
                        subject: Some("user".to_string()),
                        predicate: Some("joined_club".to_string()),
                        object_value: Some(club.to_string()),
                        claim_kind: ClaimKind::Relationship,
                        polarity: ClaimPolarity::Affirmative,
                        source_span_ids: Vec::new(),
                        source_episode_ids: Vec::new(),
                        asserted_by: "user".to_string(),
                        confidence: Some(1.0),
                        observed_at_ms: at,
                        valid_from_ms: Some(at),
                        valid_to_ms: None,
                    },
                    None,
                )
                .unwrap();
        }

        let current = store.scan_current_claims(&user, 10, Some(25)).unwrap();
        assert_eq!(current.len(), 2);
        assert!(current
            .iter()
            .any(|claim| claim.object_value.as_deref() == Some("salsa club")));
        assert!(current
            .iter()
            .any(|claim| claim.object_value.as_deref() == Some("chess club")));

        let correction = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_salsa_removed".to_string()),
                scope: user.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "claim".to_string(),
                target_ids: Vec::new(),
                target_selector: Some("salsa".to_string()),
                new_value: None,
                reason: Some("removed".to_string()),
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(30),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            30,
        );
        store.add_correction(&correction).unwrap();

        let after_correction = store.scan_current_claims(&user, 10, Some(31)).unwrap();
        assert_eq!(after_correction.len(), 2);
        assert!(after_correction.iter().any(|claim| {
            claim.object_value.as_deref() == Some("salsa club")
                && claim.status == MemoryStatus::Tombstoned
        }));
        assert!(after_correction.iter().any(|claim| {
            claim.object_value.as_deref() == Some("chess club")
                && claim.status == MemoryStatus::Active
        }));

        store
            .add_manual_claim(
                ManualClaimInput {
                    id: Some("claim_club_salsa_readded".to_string()),
                    scope: user.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    claim_text: "User rejoined the salsa club.".to_string(),
                    subject: Some("user".to_string()),
                    predicate: Some("joined_club".to_string()),
                    object_value: Some("salsa club".to_string()),
                    claim_kind: ClaimKind::Relationship,
                    polarity: ClaimPolarity::Affirmative,
                    source_span_ids: Vec::new(),
                    source_episode_ids: Vec::new(),
                    asserted_by: "user".to_string(),
                    confidence: Some(1.0),
                    observed_at_ms: 35,
                    valid_from_ms: Some(35),
                    valid_to_ms: None,
                },
                None,
            )
            .unwrap();
        let after_readd = store.scan_current_claims(&user, 10, Some(40)).unwrap();
        assert!(after_readd.iter().any(|claim| {
            claim.object_value.as_deref() == Some("salsa club")
                && claim.status == MemoryStatus::Active
        }));
        assert!(after_readd.iter().any(|claim| {
            claim.object_value.as_deref() == Some("chess club")
                && claim.status == MemoryStatus::Active
        }));

        let future_range_correction = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("corr_salsa_future_removed".to_string()),
                scope: user.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "claim".to_string(),
                target_ids: Vec::new(),
                target_selector: Some("salsa".to_string()),
                new_value: None,
                reason: Some("removed again".to_string()),
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(30),
                applies_valid_from_ms: Some(35),
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            45,
        );
        store.add_correction(&future_range_correction).unwrap();
        let after_future_range_correction = store.scan_current_claims(&user, 10, Some(46)).unwrap();
        assert!(after_future_range_correction.iter().any(|claim| {
            claim.object_value.as_deref() == Some("salsa club")
                && claim.status == MemoryStatus::Tombstoned
        }));
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_keeps_relationship_and_event_claims_separate_in_projection() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("relationship_event_projection");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut user = scope();
        user.user_id = Some("user_relation_event".to_string());

        store
            .add_manual_claim(
                ManualClaimInput {
                    id: Some("claim_relationship_member".to_string()),
                    scope: user.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    claim_text: "Project has member Dana.".to_string(),
                    subject: Some("project".to_string()),
                    predicate: Some("member".to_string()),
                    object_value: Some("Dana".to_string()),
                    claim_kind: ClaimKind::Relationship,
                    polarity: ClaimPolarity::Affirmative,
                    source_span_ids: Vec::new(),
                    source_episode_ids: Vec::new(),
                    asserted_by: "user".to_string(),
                    confidence: Some(1.0),
                    observed_at_ms: 10,
                    valid_from_ms: Some(10),
                    valid_to_ms: None,
                },
                None,
            )
            .unwrap();

        store
            .add_manual_claim(
                ManualClaimInput {
                    id: Some("claim_event_member".to_string()),
                    scope: user.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    claim_text: "Project kickoff event included Dana.".to_string(),
                    subject: Some("project".to_string()),
                    predicate: Some("member".to_string()),
                    object_value: Some("Dana".to_string()),
                    claim_kind: ClaimKind::Event,
                    polarity: ClaimPolarity::Affirmative,
                    source_span_ids: Vec::new(),
                    source_episode_ids: Vec::new(),
                    asserted_by: "user".to_string(),
                    confidence: Some(1.0),
                    observed_at_ms: 20,
                    valid_from_ms: Some(20),
                    valid_to_ms: None,
                },
                None,
            )
            .unwrap();

        let current = store.scan_current_claims(&user, 10, Some(25)).unwrap();
        let kinds = current
            .iter()
            .filter(|claim| claim.subject.as_deref() == Some("project"))
            .map(|claim| claim.claim_kind)
            .collect::<Vec<_>>();
        assert_eq!(kinds.len(), 2);
        assert!(kinds.contains(&ClaimKind::Event));
        assert!(kinds.contains(&ClaimKind::Relationship));
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_persists_profile_views_by_scope_and_time() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("profiles");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut user_1 = scope();
        user_1.user_id = Some("user_1".to_string());
        store
            .add_profile(ProfileInput {
                id: Some("profile_user_1".to_string()),
                scope: user_1.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                subject_id: Some("user_1".to_string()),
                profile_key: "style".to_string(),
                profile_text: "Prefers compact Rust examples.".to_string(),
                value_json: Some(r#""compact""#.to_string()),
                evidence_claim_ids: vec!["claim_user_1".to_string()],
                source_span_ids: Vec::new(),
                generated_at_ms: 20,
                generator_version: "manual".to_string(),
                valid_from_ms: Some(20),
                valid_to_ms: None,
                correction_watermark: 20,
            })
            .unwrap();
        store
            .add_profile(ProfileInput {
                id: Some("profile_user_2".to_string()),
                scope: {
                    let mut scope = scope();
                    scope.user_id = Some("user_2".to_string());
                    scope
                },
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                subject_id: Some("user_2".to_string()),
                profile_key: "style".to_string(),
                profile_text: "Prefers verbose examples.".to_string(),
                value_json: Some(r#""verbose""#.to_string()),
                evidence_claim_ids: Vec::new(),
                source_span_ids: Vec::new(),
                generated_at_ms: 20,
                generator_version: "manual".to_string(),
                valid_from_ms: Some(20),
                valid_to_ms: Some(30),
                correction_watermark: 20,
            })
            .unwrap();
        drop(store);

        let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
        let profiles = reopened.scan_profiles(&user_1, 100, Some(40)).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].id, "profile_user_1");
        assert!(profiles[0].profile_text.contains("compact"));
        let _ = std::fs::remove_dir_all(&reopened.path);
    }

    #[test]
    fn memory_store_profile_limit_applies_after_scope_filtering() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("profile_scope_limit");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());
        let mut other_scope = scope();
        other_scope.user_id = Some("other_user".to_string());

        for id in ["profile_other_a", "profile_other_b"] {
            store
                .add_profile(ProfileInput {
                    id: Some(id.to_string()),
                    scope: other_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    subject_id: Some("other_user".to_string()),
                    profile_key: "style".to_string(),
                    profile_text: "Prefers verbose examples.".to_string(),
                    value_json: Some(r#""verbose""#.to_string()),
                    evidence_claim_ids: Vec::new(),
                    source_span_ids: Vec::new(),
                    generated_at_ms: 10,
                    generator_version: "manual".to_string(),
                    valid_from_ms: Some(10),
                    valid_to_ms: None,
                    correction_watermark: 10,
                })
                .unwrap();
        }

        store
            .add_profile(ProfileInput {
                id: Some("profile_target_style".to_string()),
                scope: target_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                subject_id: Some("target_user".to_string()),
                profile_key: "style".to_string(),
                profile_text: "Prefers concise state summaries.".to_string(),
                value_json: Some(r#""concise""#.to_string()),
                evidence_claim_ids: vec!["claim_target_style".to_string()],
                source_span_ids: Vec::new(),
                generated_at_ms: 20,
                generator_version: "manual".to_string(),
                valid_from_ms: Some(20),
                valid_to_ms: None,
                correction_watermark: 20,
            })
            .unwrap();

        let profiles = store.scan_profiles(&target_scope, 1, Some(30)).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].id, "profile_target_style");
        assert!(profiles[0].profile_text.contains("concise"));

        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_persists_entities_and_expands_edges_one_hop() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("graph");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut user_1 = scope();
        user_1.user_id = Some("user_1".to_string());
        store
            .add_entity(
                EntityInput {
                    id: Some("entity_finch".to_string()),
                    scope: user_1.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    entity_type: "project".to_string(),
                    canonical_name: "Finch".to_string(),
                    aliases: vec!["finch-db".to_string()],
                    source_claim_ids: Vec::new(),
                    merge_parent_ids: Vec::new(),
                    split_from_id: None,
                    confidence: Some(1.0),
                },
                Some(&[1.0, 0.0, 0.0]),
            )
            .unwrap();
        store
            .add_entity(
                EntityInput {
                    id: Some("entity_memory".to_string()),
                    scope: user_1.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    entity_type: "feature".to_string(),
                    canonical_name: "finch-memory".to_string(),
                    aliases: Vec::new(),
                    source_claim_ids: Vec::new(),
                    merge_parent_ids: Vec::new(),
                    split_from_id: None,
                    confidence: Some(1.0),
                },
                Some(&[0.0, 1.0, 0.0]),
            )
            .unwrap();
        store
            .add_entity(
                EntityInput {
                    id: Some("entity_context".to_string()),
                    scope: user_1.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    entity_type: "concept".to_string(),
                    canonical_name: "context packing".to_string(),
                    aliases: Vec::new(),
                    source_claim_ids: Vec::new(),
                    merge_parent_ids: Vec::new(),
                    split_from_id: None,
                    confidence: Some(1.0),
                },
                Some(&[0.0, 0.0, 1.0]),
            )
            .unwrap();
        store
            .add_edge(EdgeInput {
                id: Some("edge_project_feature".to_string()),
                scope: user_1.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                src_entity_id: "entity_finch".to_string(),
                dst_entity_id: "entity_memory".to_string(),
                relation_type: "has_feature".to_string(),
                claim_id: None,
                source_span_ids: Vec::new(),
                valid_from_ms: Some(10),
                valid_to_ms: None,
                confidence: Some(0.9),
            })
            .unwrap();
        store
            .add_edge(EdgeInput {
                id: Some("edge_feature_concept".to_string()),
                scope: user_1.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                src_entity_id: "entity_memory".to_string(),
                dst_entity_id: "entity_context".to_string(),
                relation_type: "uses".to_string(),
                claim_id: None,
                source_span_ids: Vec::new(),
                valid_from_ms: Some(10),
                valid_to_ms: None,
                confidence: Some(0.8),
            })
            .unwrap();
        drop(store);

        let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
        let entities = reopened.scan_entities(&user_1, 100).unwrap();
        assert_eq!(entities.len(), 3);
        let edges = reopened
            .expand_edges_one_hop(&user_1, &["entity_finch".to_string()], 100, Some(20))
            .unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].dst_entity_id, "entity_memory");
        let ranked = reopened
            .expand_edges_ranked(&user_1, &["entity_finch".to_string()], 2, 100, Some(20))
            .unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].edge.id, "edge_project_feature");
        assert_eq!(ranked[0].depth, 1);
        assert_eq!(ranked[1].edge.id, "edge_feature_concept");
        assert_eq!(ranked[1].depth, 2);
        let _ = std::fs::remove_dir_all(&reopened.path);
    }

    #[test]
    fn memory_store_edge_limit_applies_after_scope_filtering() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("edge_scope_limit");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());
        let mut other_scope = scope();
        other_scope.user_id = Some("other_user".to_string());

        for i in 0..MAX_VECTOR_QUERY_TOPK {
            store
                .add_edge(EdgeInput {
                    id: Some(format!("edge_other_{i}")),
                    scope: other_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    src_entity_id: "entity_seed".to_string(),
                    dst_entity_id: format!("entity_other_{i}"),
                    relation_type: "mentions".to_string(),
                    claim_id: None,
                    source_span_ids: Vec::new(),
                    valid_from_ms: Some(10),
                    valid_to_ms: None,
                    confidence: Some(0.5),
                })
                .unwrap();
        }
        store
            .add_edge(EdgeInput {
                id: Some("edge_target_relation".to_string()),
                scope: target_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                src_entity_id: "entity_seed".to_string(),
                dst_entity_id: "entity_target".to_string(),
                relation_type: "owns".to_string(),
                claim_id: None,
                source_span_ids: Vec::new(),
                valid_from_ms: Some(20),
                valid_to_ms: None,
                confidence: Some(1.0),
            })
            .unwrap();

        let edges = store
            .expand_edges_one_hop(&target_scope, &["entity_seed".to_string()], 1, Some(30))
            .unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].id, "edge_target_relation");
        let _ = std::fs::remove_dir_all(&store.path);
    }

    #[test]
    fn memory_store_entity_limit_applies_after_scope_filtering() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir("entity_scope_limit");
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        let mut target_scope = scope();
        target_scope.user_id = Some("target_user".to_string());
        let mut other_scope = scope();
        other_scope.user_id = Some("other_user".to_string());

        for id in ["entity_other_a", "entity_other_b"] {
            store
                .add_entity(
                    EntityInput {
                        id: Some(id.to_string()),
                        scope: other_scope.clone(),
                        visibility: Visibility::Private,
                        policy_tags: Vec::new(),
                        entity_type: "project".to_string(),
                        canonical_name: id.to_string(),
                        aliases: Vec::new(),
                        source_claim_ids: vec![format!("claim_{id}")],
                        merge_parent_ids: Vec::new(),
                        split_from_id: None,
                        confidence: Some(1.0),
                    },
                    None,
                )
                .unwrap();
        }

        store
            .add_entity(
                EntityInput {
                    id: Some("entity_finch_memory".to_string()),
                    scope: target_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    entity_type: "project".to_string(),
                    canonical_name: "Finch Memory".to_string(),
                    aliases: vec!["memory substrate".to_string()],
                    source_claim_ids: vec!["claim_memory_alias".to_string()],
                    merge_parent_ids: Vec::new(),
                    split_from_id: None,
                    confidence: Some(1.0),
                },
                None,
            )
            .unwrap();

        let entities = store.scan_entities(&target_scope, 1).unwrap();
        assert_eq!(entities.len(), 1);
        assert_eq!(entities[0].id, "entity_finch_memory");
        assert_eq!(entities[0].aliases, vec!["memory substrate".to_string()]);

        let _ = std::fs::remove_dir_all(&store.path);
    }
}
