use super::*;

impl MemoryStore {
    pub fn add_slot_alias(
        &self,
        input: SlotAliasInput,
        recorded_at_ms: i64,
    ) -> ZResult<SlotAliasRecord> {
        let _mutation_guard = self.lock_state_mutation()?;
        let record = self.build_slot_alias_record(input, recorded_at_ms, &HashSet::new())?;
        upsert_many(
            &self.slot_aliases,
            vec![slot_alias_doc(&record).map_err(json_error)?],
        )?;
        self.rebind_rules_for_scope(&record.scope, record.valid_from_ms)?;
        self.refresh_state_projection(&record.scope, record.valid_from_ms)?;
        Ok(record)
    }

    pub(crate) fn build_slot_alias_record(
        &self,
        input: SlotAliasInput,
        recorded_at_ms: i64,
        additional_target_slot_ids: &HashSet<MemoryId>,
    ) -> ZResult<SlotAliasRecord> {
        if input.source_claim_ids.is_empty() {
            return Err(Status::invalid_argument(
                "slot aliases require source claim evidence",
            ));
        }
        let source_claims = self.claims_by_ids(&input.scope, &input.source_claim_ids)?;
        if source_claims.len() != input.source_claim_ids.iter().collect::<HashSet<_>>().len() {
            return Err(Status::invalid_argument(
                "slot alias source claims must exist in the alias scope",
            ));
        }
        let target_from_claim = match input.target_claim_id.as_ref() {
            Some(claim_id) => self
                .claims_by_ids(&input.scope, std::slice::from_ref(claim_id))?
                .into_iter()
                .next()
                .and_then(|claim| claim.slot_id),
            None => None,
        };
        let canonical_slot_id = match (input.canonical_slot_id, target_from_claim) {
            (Some(explicit), Some(from_claim)) if explicit != from_claim => {
                return Err(Status::invalid_argument(
                    "slot alias target claim and canonical slot disagree",
                ));
            }
            (Some(explicit), _) => explicit,
            (None, Some(from_claim)) => from_claim,
            (None, None) => {
                return Err(Status::invalid_argument(
                    "slot alias requires a target claim or canonical slot",
                ));
            }
        };
        if !additional_target_slot_ids.contains(&canonical_slot_id)
            && !self
                .scan_slots(&input.scope, usize::MAX, None)?
                .iter()
                .any(|slot| slot.slot_key == canonical_slot_id)
        {
            return Err(Status::invalid_argument(
                "slot alias target must be an existing canonical slot",
            ));
        }
        let registry = self.canonical_registry_for_names_at(
            &input.scope,
            std::iter::once(input.alias_subject.as_str()),
            input.valid_from_ms,
        )?;
        let alias_subject_key = canonical_slot_part(&input.alias_subject);
        let alias_predicate_key = canonical_slot_part(&input.alias_predicate);
        if alias_subject_key.is_empty() || alias_predicate_key.is_empty() {
            return Err(Status::invalid_argument(
                "slot alias subject and predicate must be non-empty",
            ));
        }
        let alias_subject_entity_id = registry.subject_entity_id(Some(&input.alias_subject));
        let subject_identity = alias_subject_entity_id
            .as_deref()
            .unwrap_or(&alias_subject_key);
        let id = input.id.unwrap_or_else(|| {
            format!(
                "slot_alias_{}",
                stable_hash_hex(&[
                    &scope_filter(&input.scope),
                    subject_identity,
                    &alias_predicate_key,
                    &canonical_slot_id,
                    &input.source_claim_ids.join("\0"),
                ])
            )
        });
        Ok(SlotAliasRecord {
            id,
            scope: input.scope,
            status: MemoryStatus::Active,
            visibility: input.visibility,
            policy_tags: input.policy_tags,
            alias_subject_key,
            alias_predicate_key,
            alias_subject_entity_id,
            canonical_slot_id,
            source_claim_ids: input.source_claim_ids,
            valid_from_ms: input.valid_from_ms,
            valid_to_ms: input.valid_to_ms,
            recorded_at_ms,
            superseded_at_ms: None,
        })
    }

    pub fn scan_slot_aliases(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SlotAliasRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                SLOT_ALIAS_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut aliases = self
            .slot_aliases
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| slot_alias_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        aliases.retain(|alias| {
            matches!(alias.status, MemoryStatus::Active)
                && alias.superseded_at_ms.is_none()
                && at_ms.map_or(true, |at| {
                    alias.valid_from_ms.map_or(true, |from| from <= at)
                        && alias.valid_to_ms.map_or(true, |to| at < to)
                })
        });
        aliases.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(aliases)
    }

    pub fn scan_entities(&self, scope: &MemoryScope, limit: usize) -> ZResult<Vec<EntityRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                ENTITY_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut entities = self
            .entities
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| entity_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        entities.retain(|entity| {
            matches!(entity.status, MemoryStatus::Active) && entity.scope.matches_filter(scope)
        });
        entities.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(entities)
    }

    pub(crate) fn upsert_entity_aliases(
        &self,
        entities: &[EntityRecord],
        transaction_time_ms: i64,
    ) -> ZResult<Vec<EntityAliasRecord>> {
        let mut aliases = Vec::new();
        for entity in entities {
            let mut alias_keys = std::iter::once(entity.canonical_name.as_str())
                .chain(entity.aliases.iter().map(String::as_str))
                .map(canonical_slot_part)
                .filter(|alias| !alias.is_empty())
                .collect::<Vec<_>>();
            alias_keys.sort();
            alias_keys.dedup();
            for alias_key in alias_keys {
                let id = format!(
                    "entity_alias_{}",
                    stable_hash_hex(&[&scope_filter(&entity.scope), &alias_key, &entity.id])
                );
                aliases.push(EntityAliasRecord {
                    id,
                    scope: entity.scope.clone(),
                    status: entity.status,
                    visibility: entity.visibility,
                    policy_tags: entity.policy_tags.clone(),
                    alias_key,
                    entity_id: entity.id.clone(),
                    entity_type: entity.entity_type.clone(),
                    source_claim_ids: entity.source_claim_ids.clone(),
                    recorded_at_ms: transaction_time_ms,
                    superseded_at_ms: None,
                });
            }
        }
        let docs = aliases
            .iter()
            .map(entity_alias_doc)
            .collect::<Result<Vec<_>, _>>()
            .map_err(json_error)?;
        self.capture_state_mutation_docs(ENTITY_ALIASES_COLLECTION, &self.entity_aliases, &docs)?;
        upsert_many(&self.entity_aliases, docs)?;
        Ok(aliases)
    }

    pub fn entity_aliases_for_keys(
        &self,
        scope: &MemoryScope,
        alias_keys: &[String],
    ) -> ZResult<Vec<EntityAliasRecord>> {
        let mut alias_keys = alias_keys
            .iter()
            .map(|alias| canonical_slot_part(alias))
            .filter(|alias| !alias.is_empty())
            .collect::<Vec<_>>();
        alias_keys.sort();
        alias_keys.dedup();
        if alias_keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut by_id = HashMap::new();
        for chunk in alias_keys.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let query = VectorQuery::new("", Vec::new(), MAX_VECTOR_QUERY_TOPK)
                .with_filter(format!(
                    "{} AND status = 'active' AND ({})",
                    scope_filter(scope),
                    sql_or_eq_list("alias_key", chunk.iter().map(String::as_str)),
                ))
                .with_output_fields(
                    ENTITY_ALIAS_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .entity_aliases
                .query(query)?
                .into_iter()
                .map(|doc| entity_alias_from_doc(&doc))
                .collect::<ZResult<Vec<_>>>()?
            {
                by_id.insert(record.id.clone(), record);
            }
        }
        let mut records = by_id.into_values().collect::<Vec<_>>();
        records.retain(|record| record.superseded_at_ms.is_none());
        records.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(records)
    }

    pub(crate) fn entities_by_ids(
        &self,
        scope: &MemoryScope,
        entity_ids: &[String],
    ) -> ZResult<Vec<EntityRecord>> {
        let mut entity_ids = entity_ids.to_vec();
        entity_ids.sort();
        entity_ids.dedup();
        if entity_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut by_id = HashMap::new();
        for chunk in entity_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let query = VectorQuery::new("", Vec::new(), MAX_VECTOR_QUERY_TOPK)
                .with_filter(format!(
                    "{} AND status = 'active' AND ({})",
                    scope_filter(scope),
                    sql_or_eq_list("id", chunk.iter().map(String::as_str)),
                ))
                .with_output_fields(
                    ENTITY_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for entity in self
                .entities
                .query(query)?
                .into_iter()
                .map(|doc| entity_from_doc(&doc))
                .collect::<ZResult<Vec<_>>>()?
            {
                by_id.insert(entity.id.clone(), entity);
            }
        }
        let mut entities = by_id.into_values().collect::<Vec<_>>();
        entities.sort_by(|a, b| a.id.cmp(&b.id));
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
}
