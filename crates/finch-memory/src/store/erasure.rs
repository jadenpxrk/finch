use super::lifecycle::{
    claim_correction_order, claim_facet_lifecycle_key, correction_targets_claim,
    lifecycle_corrections, order_id, MARKER_FORGET_SUFFIX,
};
use super::*;
use finch_types::Value;
use std::borrow::Borrow;

pub(super) const SCOPE_FIELDS: &[&str] = &[
    "id",
    "space_id",
    "tenant_id",
    "user_id",
    "agent_id",
    "project_id",
    "thread_id",
];

/// Rows that one erase deleted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasureReport {
    /// Number of deleted rows by table name. A table with no deleted rows is absent.
    pub deleted_rows: BTreeMap<String, usize>,
}

/// What `purge_forgotten` deleted and redacted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PurgeReport {
    /// Number of deleted rows by table name. A table with no deleted rows is absent.
    pub deleted_rows: BTreeMap<String, usize>,
    /// Spans whose text lost a forgotten value. Their vectors are cleared, so embed them again.
    pub redacted_span_ids: Vec<MemoryId>,
}

/// The claims that forget corrections target, and the markers that replace them.
#[derive(Debug, Default)]
pub(crate) struct ForgetPlan {
    claim_ids: BTreeSet<MemoryId>,
    /// Corrections that the purge deleted or renamed. The states that cite them go too.
    correction_ids: BTreeSet<MemoryId>,
    /// Each marker, and whether the writer of the claim it replaces named the subject entity.
    markers: Vec<(ClaimRecord, bool)>,
}

/// Ids of the rows to delete, by table name.
#[derive(Debug, Default)]
pub(crate) struct ErasedIds(BTreeMap<&'static str, BTreeSet<MemoryId>>);

impl ErasedIds {
    fn of(&self, table: &str) -> &BTreeSet<MemoryId> {
        static EMPTY: BTreeSet<MemoryId> = BTreeSet::new();
        self.0.get(table).unwrap_or(&EMPTY)
    }

    fn insert(&mut self, table: &'static str, id: MemoryId) -> bool {
        self.0.entry(table).or_default().insert(id)
    }

    fn is_empty(&self) -> bool {
        self.0.values().all(BTreeSet::is_empty)
    }

    fn report(&self) -> ErasureReport {
        ErasureReport {
            deleted_rows: self
                .0
                .iter()
                .filter(|(_, ids)| !ids.is_empty())
                .map(|(table, ids)| (table.to_string(), ids.len()))
                .collect(),
        }
    }
}

impl MemoryStore {
    /// Deletes every row of `scope` and of each scope inside it, in every table, as one write.
    /// Rows of broader and sibling scopes stay unchanged.
    ///
    /// Deletes rows with SQL `DELETE`. Postgres keeps the old row data in its files until
    /// `VACUUM` reuses that space.
    pub fn erase_scope(&self, scope: &MemoryScope) -> ZResult<ErasureReport> {
        self.with_state_mutation(scope, true, || {
            let filter = scope_filter(scope);
            let mut report = ErasureReport::default();
            for (table, rows) in self.tables() {
                let deleted = rows.delete(&filter)?;
                if deleted > 0 {
                    report.deleted_rows.insert(table.to_string(), deleted);
                }
            }
            Ok(report)
        })
    }

    /// Deletes the episodes of `scope` or a scope inside it, their spans, the claims, rules, and
    /// corrections that cite them, and every record derived from those. Then projects the state
    /// of each affected scope again. The spans of an episode go also when the store holds only
    /// its spans.
    ///
    /// Deletes rows with SQL `DELETE`. Postgres keeps the old row data in its files until
    /// `VACUUM` reuses that space.
    pub fn erase_episodes(
        &self,
        scope: &MemoryScope,
        episode_ids: &[MemoryId],
    ) -> ZResult<ErasureReport> {
        self.with_state_mutation(scope, true, || {
            let ids = episode_ids.iter().map(String::as_str).collect::<Vec<_>>();
            let episodes =
                scan_in_chunks(&self.episodes, &ids, usize::MAX, SCOPE_FIELDS, |chunk| {
                    scoped_field_in(scope, "id", chunk)
                })?;
            let mut erased = ErasedIds::default();
            let mut scopes = BTreeSet::new();
            for doc in &episodes {
                erased.insert(EPISODES_COLLECTION, doc.pk.clone());
                scopes.insert(doc_scope(doc));
            }
            // A document written as spans alone has no episode row, so the ids find its spans.
            let spans = scan_in_chunks(&self.spans, &ids, usize::MAX, SCOPE_FIELDS, |chunk| {
                format!(
                    "{} AND source_type = 'episode'",
                    scoped_field_in(scope, "source_id", chunk)
                )
            })?;
            for doc in &spans {
                erased.insert(SPANS_COLLECTION, doc.pk.clone());
                scopes.insert(doc_scope(doc));
            }
            let jobs = scan_in_chunks(
                &self.extraction_jobs,
                &ids,
                usize::MAX,
                &["episode_id"],
                |chunk| scoped_field_in(scope, "episode_id", chunk),
            )?;
            for doc in jobs {
                erased.insert(EXTRACTION_JOBS_COLLECTION, doc.pk.clone());
            }
            if erased.is_empty() {
                return Ok(ErasureReport::default());
            }
            let erased = self.erase_with_dependents(scope, erased)?;
            for scope in &scopes {
                self.rebuild_state_projection(scope, None, system_time_ms())?;
            }
            Ok(erased.report())
        })
    }

    /// Physically deletes what the forget corrections of `scope` hide, for each that took effect
    /// before `before_ms`: the forgotten claims, every record derived from them, and the
    /// forgotten values in the text of every span and episode of the scope of the forget. Every
    /// forget that names a deleted claim, a later one too, loses the text of its value. A second
    /// purge finds nothing more to delete.
    ///
    /// Deletes rows with SQL `DELETE`. Postgres keeps the old row data in its files until
    /// `VACUUM` reuses that space.
    pub fn purge_forgotten(&self, scope: &MemoryScope, before_ms: i64) -> ZResult<PurgeReport> {
        self.with_state_mutation(scope, true, || {
            // Every target is read before the first delete, so each forget sees all of its claims.
            let snapshot = self.forget_snapshot(scope)?;
            let purged = self.purged_claim_ids(&snapshot, before_ms)?;
            if purged.is_empty() {
                return Ok(PurgeReport::default());
            }
            let renamed = renamed_ids(&snapshot, &purged);
            let deleted_restores = self.strip_restores(&snapshot, &purged, &renamed)?;
            let (mut plans, values) =
                self.strip_forgets(&snapshot, &purged, &renamed, before_ms)?;
            for (restore_scope, ids) in deleted_restores {
                plans
                    .entry(restore_scope)
                    .or_default()
                    .correction_ids
                    .extend(ids);
            }
            let mut report = PurgeReport::default();
            for (forget_scope, plan) in plans {
                let erased = self.apply_forget(&forget_scope, plan)?;
                for (table, count) in erased.report().deleted_rows {
                    *report.deleted_rows.entry(table).or_default() += count;
                }
            }
            // A forget of one user must not change the text of another user of `scope`.
            let mut redacted = BTreeSet::new();
            for (forget_scope, values) in &values {
                redacted.extend(self.redact_spans(forget_scope, values)?);
                self.redact_episodes(forget_scope, values)?;
            }
            report.redacted_span_ids = redacted.into_iter().collect();
            Ok(report)
        })
    }

    /// The active claim corrections and the claims of `scope`, as a purge reads them.
    fn forget_snapshot(&self, scope: &MemoryScope) -> ZResult<ForgetSnapshot> {
        let mut corrections = self.scan_corrections_with_filter(
            scope,
            usize::MAX,
            Some("status = 'active' AND target_type = 'claim'".to_string()),
        )?;
        corrections.sort_by(claim_correction_order);
        let rows = self.scope_rows(&self.claims, scope)?;
        let claims = rows
            .iter()
            .map(|doc| claim_from_doc(doc))
            .collect::<ZResult<Vec<_>>>()?;
        let marker_ids = corrections
            .iter()
            .filter(|correction| correction.operation == CorrectionOperation::Forget)
            .flat_map(|forget| forget.target_ids.iter().cloned())
            .collect();
        let stored_markers = claims
            .iter()
            .filter(|claim| is_forget_marker(claim, &marker_ids))
            .map(|claim| claim.id.clone())
            .collect();
        let multi_slots = multi_valued_slot_keys(&apply_corrections_to_claims(
            claims.clone(),
            &[],
            &corrections,
            None,
        ));
        Ok(ForgetSnapshot {
            restores: corrections
                .iter()
                .filter(|correction| correction.operation == CorrectionOperation::Restore)
                .cloned()
                .collect(),
            lifecycle: lifecycle_corrections(&claims, &corrections),
            explicit_subject_entities: rows
                .iter()
                .filter(|doc| has_explicit_subject_entity(doc))
                .map(|doc| doc.pk.clone())
                .collect(),
            corrections,
            claims,
            multi_slots,
            marker_ids,
            stored_markers,
            traces: self.scope_rows(&self.dependency_traces, scope)?,
        })
    }

    /// The claims that a forget of `snapshot` hides and that took effect before `before_ms`, with
    /// every claim that a rule derived from them.
    fn purged_claim_ids(
        &self,
        snapshot: &ForgetSnapshot,
        before_ms: i64,
    ) -> ZResult<BTreeSet<MemoryId>> {
        let mut purged = ErasedIds::default();
        for forget in snapshot.forgets() {
            if forget.effective_at_ms >= before_ms {
                continue;
            }
            for claim in snapshot.hidden_by(forget) {
                if !restored_after(forget, claim, &snapshot.restores) {
                    purged.insert(CLAIMS_COLLECTION, claim.id.clone());
                }
            }
        }
        if purged.is_empty() {
            return Ok(BTreeSet::new());
        }
        self.add_derived_claims(&snapshot.traces, &mut purged)?;
        Ok(purged.of(CLAIMS_COLLECTION).clone())
    }

    /// Writes each forget that names a `purged` claim without the text of the purged values.
    /// Returns the plan that deletes the purged claims and the values to redact, by scope. Only a
    /// forget that took effect before `before_ms` writes markers.
    fn strip_forgets(
        &self,
        snapshot: &ForgetSnapshot,
        purged: &BTreeSet<MemoryId>,
        renamed: &BTreeMap<MemoryId, MemoryId>,
        before_ms: i64,
    ) -> ZResult<(
        BTreeMap<MemoryScope, ForgetPlan>,
        BTreeMap<MemoryScope, ForgottenValues>,
    )> {
        let (mut plans, mut values) = (BTreeMap::new(), BTreeMap::<_, ForgottenValues>::new());
        for forget in snapshot.forgets() {
            // The forget that a marker forget comes from writes it again or deletes it.
            if snapshot.is_marker_forget(forget) {
                continue;
            }
            let (mut targets, kept): (Vec<&ClaimRecord>, Vec<&ClaimRecord>) = snapshot
                .targets_of(forget)
                .into_iter()
                .partition(|claim| purged.contains(&claim.id));
            let deleted_values = snapshot.deleted_values(&forget.scope, purged);
            let text = [
                forget.reason.as_deref(),
                forget.metadata_json.as_deref(),
                forget.target_selector.as_deref(),
                forget.new_value.as_deref(),
            ];
            if targets.is_empty()
                && !text
                    .into_iter()
                    .flatten()
                    .chain([forget.id.as_str()])
                    .any(|text| names_any(&deleted_values, text))
            {
                continue;
            }
            let hides_others = snapshot.hidden_by(forget).into_iter().any(|claim| {
                !purged.contains(&claim.id) && !restored_after(forget, claim, &snapshot.restores)
            });
            // A restore or a newer value undid this forget, or a later value can still replace
            // the claim before it, so a marker would show a tombstone that the slot did not hold.
            let forget_names_none = targets.is_empty();
            let tombstoned =
                self.collect_tombstoned_targets(snapshot, forget, purged, before_ms, &mut targets)?;
            let explicit_subject_entities = targets
                .iter()
                .filter(|claim| snapshot.explicit_subject_entities.contains(&claim.id))
                .map(|claim| claim.id.clone())
                .collect();
            let targets = snapshot.owned_targets(targets);
            values
                .entry(forget.scope.clone())
                .or_default()
                .add(&forget.scope, &targets);
            let forgotten = ForgottenTargets {
                claims: targets,
                tombstoned,
                explicit_subject_entities,
                earlier_markers: forget
                    .target_ids
                    .iter()
                    .filter(|id| snapshot.stored_markers.contains(*id))
                    .cloned()
                    .collect(),
                // A forget that names no deleted claim keeps its reach and loses only text.
                reaches_others: forget_names_none || !kept.is_empty(),
                hides_others,
                deleted_values,
            };
            let id = renamed.get(&forget.id).unwrap_or(&forget.id).clone();
            let (marker_id, stored) = self.resolve_marker_forget_id(snapshot, forget, &id)?;
            let plan = plans.entry(forget.scope.clone()).or_default();
            let (stripped, mut marker_forget) =
                plan_forget(forget.clone(), (id, marker_id.clone()), forgotten, plan);
            self.merge_stored_marker_forgets(
                &stored,
                &marker_id,
                stripped.id != forget.id,
                &mut marker_forget,
                plan,
            )?;
            if stripped.id != forget.id {
                self.corrections
                    .delete(&format!("id = '{}'", sql_escape(&forget.id)))?;
                plan.correction_ids.insert(forget.id.clone());
            }
            let docs = std::iter::once(stripped)
                .chain(marker_forget)
                .map(|correction| correction_doc(&correction).map_err(json_error))
                .collect::<ZResult<Vec<_>>>()?;
            upsert_many(&self.corrections, docs)?;
        }
        Ok((plans, values))
    }

    fn collect_tombstoned_targets<'a>(
        &self,
        snapshot: &'a ForgetSnapshot,
        forget: &CorrectionRecord,
        purged: &BTreeSet<MemoryId>,
        before_ms: i64,
        targets: &mut Vec<&'a ClaimRecord>,
    ) -> ZResult<BTreeSet<MemoryId>> {
        let mut tombstoned = targets
            .iter()
            .filter(|claim| {
                let key = (claim.id.clone(), forget.id.clone());
                forget.effective_at_ms < before_ms
                    && snapshot.lifecycle.contains(&key)
                    && !restored_after(forget, claim, &snapshot.restores)
            })
            .map(|claim| claim.id.clone())
            .collect::<BTreeSet<_>>();
        // A claim that a rule derived from a tombstoned claim goes with it, so its slot keeps
        // a tombstone too and an older derived value does not become current.
        let mut derived = ErasedIds::default();
        for id in &tombstoned {
            derived.insert(CLAIMS_COLLECTION, id.clone());
        }
        self.add_derived_claims(&snapshot.traces, &mut derived)?;
        for claim in &snapshot.claims {
            if derived.of(CLAIMS_COLLECTION).contains(&claim.id)
                && purged.contains(&claim.id)
                && claim.scope == forget.scope
                && tombstoned.insert(claim.id.clone())
            {
                targets.push(claim);
            }
        }
        Ok(tombstoned)
    }

    fn resolve_marker_forget_id(
        &self,
        snapshot: &ForgetSnapshot,
        forget: &CorrectionRecord,
        id: &str,
    ) -> ZResult<(MemoryId, Vec<CorrectionRecord>)> {
        let (stored_id, stored) = self.marker_forget_of(snapshot, forget)?;
        let marker_id = if id == forget.id {
            stored_id
        } else {
            self.marker_forget_of(
                snapshot,
                &CorrectionRecord {
                    id: id.to_string(),
                    ..forget.clone()
                },
            )?
            .0
        };
        Ok((marker_id, stored))
    }

    fn merge_stored_marker_forgets(
        &self,
        stored: &[CorrectionRecord],
        marker_id: &str,
        forget_renamed: bool,
        marker_forget: &mut Option<CorrectionRecord>,
        plan: &mut ForgetPlan,
    ) -> ZResult<()> {
        // Earlier purges of this forget wrote markers that its marker forgets still hold.
        let Some(first) = stored.first() else {
            return Ok(());
        };
        let mut held = Vec::new();
        for record in stored {
            extend_unique(&mut held, record.target_ids.clone());
        }
        match marker_forget.as_mut() {
            Some(new) => {
                let ids = std::mem::replace(&mut new.target_ids, held);
                extend_unique(&mut new.target_ids, ids);
            }
            None if forget_renamed => {
                *marker_forget = Some(CorrectionRecord {
                    id: marker_id.to_string(),
                    target_ids: held,
                    ..first.clone()
                });
            }
            None => {}
        }
        // An old id holds the old id of the forget, which can name a purged value.
        if let Some(new) = marker_forget.as_ref() {
            for old in stored.iter().filter(|old| old.id != new.id) {
                self.corrections
                    .delete(&format!("id = '{}'", sql_escape(&old.id)))?;
                plan.correction_ids.insert(old.id.clone());
            }
        }
        Ok(())
    }

    /// Writes each restore that names a value of a `purged` claim without the text of that value.
    /// A restore that then reaches only deleted claims changes nothing, so the purge deletes it.
    /// Returns the ids of the restores it deleted or renamed, by scope.
    fn strip_restores(
        &self,
        snapshot: &ForgetSnapshot,
        purged: &BTreeSet<MemoryId>,
        renamed: &BTreeMap<MemoryId, MemoryId>,
    ) -> ZResult<BTreeMap<MemoryScope, BTreeSet<MemoryId>>> {
        let mut deleted = BTreeMap::<MemoryScope, BTreeSet<MemoryId>>::new();
        for restore in &snapshot.restores {
            let values = snapshot.deleted_values(&restore.scope, purged);
            let names_value = |text: &str| names_any(&values, text);
            let text = [
                restore.reason.as_deref(),
                restore.metadata_json.as_deref(),
                restore.target_selector.as_deref(),
                restore.new_value.as_deref(),
            ];
            if !text
                .into_iter()
                .flatten()
                .chain(restore.target_ids.iter().map(String::as_str))
                .chain([restore.id.as_str()])
                .any(names_value)
                && !restore.target_ids.iter().any(|id| purged.contains(id))
            {
                continue;
            }
            let mut stripped = restore.clone();
            stripped.id = renamed.get(&restore.id).unwrap_or(&restore.id).clone();
            stripped.reason = stripped.reason.filter(|text| !names_value(text));
            stripped.metadata_json = stripped.metadata_json.filter(|text| !names_value(text));
            stripped.new_value = None;
            stripped.target_ids.retain(|id| !purged.contains(id));
            // Ids or a selector choose the claims of a restore of claim versions.
            let chooses = restore.target_match == CorrectionTargetMatch::ClaimVersions
                && (!restore.target_ids.is_empty() || restore.target_selector.is_some());
            if stripped.target_selector.as_deref().is_some_and(names_value) {
                stripped.target_selector = None;
                // The selector chose the claims, so the claims that stay take its place.
                if chooses && restore.target_ids.is_empty() {
                    stripped.target_ids = snapshot
                        .claims
                        .iter()
                        .filter(|claim| !purged.contains(&claim.id))
                        .filter(|claim| correction_targets_claim(restore, claim))
                        .map(|claim| claim.id.clone())
                        .collect();
                }
            }
            // Ids choose the claims before a selector, so a selector must not take over from them.
            if chooses && !restore.target_ids.is_empty() && stripped.target_ids.is_empty() {
                stripped.target_selector = None;
            }
            let reaches_nothing =
                chooses && stripped.target_ids.is_empty() && stripped.target_selector.is_none();
            if stripped.id != restore.id || reaches_nothing {
                self.corrections
                    .delete(&format!("id = '{}'", sql_escape(&restore.id)))?;
                deleted
                    .entry(restore.scope.clone())
                    .or_default()
                    .insert(restore.id.clone());
            }
            if !reaches_nothing {
                upsert_many(
                    &self.corrections,
                    vec![correction_doc(&stripped).map_err(json_error)?],
                )?;
            }
        }
        Ok(deleted)
    }

    /// The id of the forget that holds the markers of `forget`, and the marker forgets of
    /// `forget` that earlier purges wrote, first the one with that id. A record of a caller can
    /// hold an id, so the purge then takes the next one.
    fn marker_forget_of(
        &self,
        snapshot: &ForgetSnapshot,
        forget: &CorrectionRecord,
    ) -> ZResult<(MemoryId, Vec<CorrectionRecord>)> {
        let mut stored = snapshot
            .forgets()
            .filter(|record| {
                record
                    .id
                    .strip_prefix(forget.id.as_str())
                    .is_some_and(|rest| {
                        !rest.is_empty() && rest.trim_start_matches(MARKER_FORGET_SUFFIX).is_empty()
                    })
                    && record.scope == forget.scope
                    && record.effective_at_ms == forget.effective_at_ms
                    && record.source_sequence_no == forget.source_sequence_no
                    && snapshot.is_marker_forget(record)
            })
            .cloned()
            .collect::<Vec<_>>();
        stored.sort_by_key(|record| record.id.len());
        if let Some(first) = stored.first() {
            return Ok((first.id.clone(), stored));
        }
        let mut id = marker_forget_id(&forget.id);
        while self.corrections.fetch(vec![id.clone()])?.contains_key(&id) {
            id = marker_forget_id(&id);
        }
        Ok((id, stored))
    }

    /// Search hits with every value that an active forget correction hides replaced by
    /// `[forgotten]`, so a reader never sees a forgotten fact in the raw text that stated it.
    pub(crate) fn mask_forgotten(
        &self,
        scope: &MemoryScope,
        hits: Vec<SpanSearchHit>,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        if hits.is_empty() {
            return Ok(hits);
        }
        let values = self.forgotten_text_values(scope, at_ms)?;
        if values.is_empty() {
            return Ok(hits);
        }
        let source_ends = self.source_ends(hits.iter().map(|hit| &hit.span))?;
        Ok(hits
            .into_iter()
            .map(|mut hit| {
                let sources = [hit.span.id.as_str(), hit.span.source_id.as_str()];
                let source_end = source_ends
                    .get(&(hit.span.scope.clone(), hit.span.source_id.clone()))
                    .copied();
                let (scope, cut) = (&hit.span.scope, CutEdges::of(&hit.span, source_end));
                hit.span.text = values.mask(scope, &sources, &hit.span.text, cut);
                hit.span.lexical_text = values.mask(scope, &sources, &hit.span.lexical_text, cut);
                hit
            })
            .collect())
    }

    /// The end of the last span of the source of each of `spans`, by span scope and source id.
    pub(crate) fn source_ends<'s>(
        &self,
        spans: impl Iterator<Item = &'s SpanRecord>,
    ) -> ZResult<BTreeMap<(MemoryScope, MemoryId), i64>> {
        let mut sources = BTreeMap::<&MemoryScope, BTreeSet<&str>>::new();
        for span in spans {
            sources
                .entry(&span.scope)
                .or_default()
                .insert(span.source_id.as_str());
        }
        let mut fields = SCOPE_FIELDS.to_vec();
        fields.extend(["source_id", "char_end"]);
        let mut ends = BTreeMap::new();
        for (scope, source_ids) in sources {
            let source_ids = source_ids.into_iter().collect::<Vec<_>>();
            let docs = scan_in_chunks(
                self.spans.as_ref(),
                &source_ids,
                usize::MAX,
                &fields,
                |chunk| {
                    format!(
                        "{} AND {}",
                        scope_filter(scope),
                        sql_or_eq_list("source_id", chunk.iter().copied())
                    )
                },
            )?;
            for doc in &docs {
                let (Some(source_id), Some(Value::I64(end))) = (
                    doc.fields.get("source_id").and_then(Value::as_str),
                    doc.fields.get("char_end"),
                ) else {
                    continue;
                };
                let end_of_source = ends
                    .entry((doc_scope(doc), source_id.to_string()))
                    .or_insert(*end);
                *end_of_source = (*end_of_source).max(*end);
            }
        }
        Ok(ends)
    }

    /// The values that the active forget corrections of `scope` hide in raw text at `at_ms`.
    pub(crate) fn forgotten_text_values(
        &self,
        scope: &MemoryScope,
        at_ms: Option<i64>,
    ) -> ZResult<ForgottenValues> {
        let mut values = ForgottenValues::default();
        // A forget of a broader scope also hides its value in the text of `scope`.
        let reaching = |operation: &str| {
            let broader = [
                ("tenant_id", &scope.tenant_id),
                ("user_id", &scope.user_id),
                ("agent_id", &scope.agent_id),
                ("project_id", &scope.project_id),
                ("thread_id", &scope.thread_id),
            ]
            .into_iter()
            .filter_map(|(field, value)| {
                let value = sql_escape(value.as_deref()?);
                Some(format!(" AND ({field} IS NULL OR {field} = '{value}')"))
            })
            .collect::<String>();
            self.scan_corrections_with_filter(
                &MemoryScope::new(scope.space_id.clone()),
                usize::MAX,
                Some(format!(
                    "{} AND operation = '{operation}' AND target_type = 'claim'{broader}",
                    active_correction_filter(at_ms)
                )),
            )
        };
        let restores = reaching("restore")?;
        for correction in &reaching("forget")? {
            values.add(
                &correction.scope,
                &self.hidden_claims(correction, &restores)?,
            );
        }
        Ok(values)
    }

    /// The claims whose values a forget hides from a reader: the claims it names by id. Without
    /// ids, the claims that its selector names, or every claim it targets when it names none. A
    /// claim that one of `restores` brought back after the forget is not hidden.
    fn hidden_claims(
        &self,
        correction: &CorrectionRecord,
        restores: &[CorrectionRecord],
    ) -> ZResult<Vec<ClaimRecord>> {
        let claims = if correction.target_ids.is_empty() {
            named_slot_targets(correction, self.forget_targets(correction)?)
        } else {
            let mut claims = self.claims_by_ids(&correction.scope, &correction.target_ids)?;
            // As a purge reads it: a named claim outside the forget's slot or window stays shown.
            claims.retain(|claim| correction_targets_claim(correction, claim));
            claims
        };
        Ok(without_restored(correction, claims, restores))
    }

    /// `records` without the values that an active forget correction hides at `at_ms`: a version
    /// that holds the value of a hidden claim goes, and a set loses the members that its hidden
    /// claims state.
    pub(crate) fn without_forgotten_states(
        &self,
        scope: &MemoryScope,
        mut records: Vec<StateRecord>,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<StateRecord>> {
        if records.is_empty() {
            return Ok(records);
        }
        // The value of each forgotten claim by claim id, so a forget reaches only the versions
        // that hold its own claims.
        let mut forgotten = BTreeMap::<MemoryId, String>::new();
        let restores = self.active_claim_corrections(scope, "restore", at_ms)?;
        for correction in &self.active_claim_corrections(scope, "forget", at_ms)? {
            for claim in self.hidden_claims(correction, &restores)? {
                let value = claim.object_value.as_deref().unwrap_or_default();
                forgotten.insert(claim.id, canonical_slot_part(value));
            }
        }
        records.retain_mut(|record| {
            let hidden = record
                .claim_ids
                .iter()
                .filter_map(|id| forgotten.get(id))
                .collect::<BTreeSet<_>>();
            if hidden.is_empty() {
                return true;
            }
            if record.members.is_empty() {
                return record.object_value.is_none();
            }
            record
                .members
                .retain(|member| !hidden.contains(&canonical_slot_part(member)));
            !record.members.is_empty()
        });
        Ok(records)
    }

    /// The claim corrections of `scope` with `operation` that are in effect at `at_ms`.
    fn active_claim_corrections(
        &self,
        scope: &MemoryScope,
        operation: &'static str,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        self.scan_corrections_with_filter(
            scope,
            usize::MAX,
            Some(format!(
                "{} AND operation = '{operation}' AND target_type = 'claim'",
                active_correction_filter(at_ms)
            )),
        )
    }

    /// Masks `values` in the text of every span of `scope`, clears the vectors of the spans it
    /// changed, and returns their ids in order.
    fn redact_spans(
        &self,
        scope: &MemoryScope,
        values: &ForgottenValues,
    ) -> ZResult<Vec<MemoryId>> {
        if values.is_empty() {
            return Ok(Vec::new());
        }
        let rows = self.scope_rows(&self.spans, scope)?;
        let spans = rows
            .iter()
            .map(|doc| span_from_doc(doc))
            .collect::<ZResult<Vec<_>>>()?;
        let source_ends = source_ends_of(&spans);
        let mut docs = BTreeMap::new();
        for (doc, mut span) in rows.iter().zip(spans) {
            let sources = [span.id.as_str(), span.source_id.as_str()];
            let source_end = source_ends
                .get(&(span.scope.clone(), span.source_id.clone()))
                .copied();
            let cut = CutEdges::of(&span, source_end);
            let text = values.mask(&span.scope, &sources, &span.text, cut);
            let lexical_text = values.mask(&span.scope, &sources, &span.lexical_text, cut);
            if text == span.text && lexical_text == span.lexical_text {
                continue;
            }
            let keyword_indexed = matches!(
                doc.fields.get("lexical_terms"),
                Some(Value::ArrayString(terms)) if !terms.is_empty()
            );
            span.text = text;
            span.lexical_text = lexical_text;
            let doc = span_doc(&span, None, keyword_indexed).map_err(json_error)?;
            docs.insert(span.id, doc);
        }
        let changed = docs.keys().cloned().collect();
        upsert_many(&self.spans, docs.into_values().collect())?;
        Ok(changed)
    }

    /// Masks `values` in the raw text of every episode of `scope`. Every other column stays.
    fn redact_episodes(&self, scope: &MemoryScope, values: &ForgottenValues) -> ZResult<()> {
        if values.is_empty() {
            return Ok(());
        }
        let mut docs = BTreeMap::new();
        for doc in self.scope_rows(&self.episodes, scope)?.iter() {
            let Some(text) = doc.fields.get("raw_text").and_then(Value::as_str) else {
                continue;
            };
            let masked = values.mask(&doc_scope(doc), &[doc.pk.as_str()], text, CutEdges::NONE);
            if masked != text {
                docs.insert(doc.pk.clone(), (**doc).clone().set("raw_text", masked));
            }
        }
        upsert_many(&self.episodes, docs.into_values().collect())
    }

    /// Deletes the planned claims with every record derived from them, writes the forget markers
    /// that keep each single-valued slot a tombstone, and projects the scope's state again.
    pub(crate) fn apply_forget(&self, scope: &MemoryScope, plan: ForgetPlan) -> ZResult<ErasedIds> {
        let mut seed = ErasedIds::default();
        for id in plan.claim_ids {
            seed.insert(CLAIMS_COLLECTION, id);
        }
        for id in plan.correction_ids {
            seed.insert(CORRECTIONS_COLLECTION, id);
        }
        if seed.is_empty() {
            return Ok(seed);
        }
        let erased = self.erase_with_dependents(scope, seed)?;
        let marker_docs = plan
            .markers
            .iter()
            .map(|(claim, explicit)| claim_doc(claim, None, *explicit).map_err(json_error))
            .collect::<ZResult<Vec<_>>>()?;
        upsert_many(&self.claims, marker_docs)?;
        self.rebuild_state_projection(scope, None, system_time_ms())?;
        Ok(erased)
    }

    /// Every stored claim version the correction targets, whatever its status or validity.
    fn forget_targets(&self, correction: &CorrectionRecord) -> ZResult<Vec<ClaimRecord>> {
        // A slot forget targets the claims of its slot only, so only that slot is read.
        let claims = match (correction.target_match, &correction.target_slot_id) {
            (CorrectionTargetMatch::CanonicalSlot, Some(slot_id)) => self
                .scan_claim_versions_for_slot_ids(
                    &correction.scope,
                    &BTreeSet::from([slot_id.clone()]),
                    usize::MAX,
                    None,
                )?,
            _ => self
                .scope_rows(&self.claims, &correction.scope)?
                .iter()
                .map(|doc| claim_from_doc(doc))
                .collect::<ZResult<Vec<_>>>()?,
        };
        Ok(claims
            .into_iter()
            .filter(|claim| correction_targets_claim(correction, claim))
            .collect())
    }

    /// Adds to `erased` every row that cites an erased row, and deletes them all. Entities,
    /// aliases, and slots that keep other evidence stay, without the erased ids.
    #[allow(
        clippy::too_many_lines,
        reason = "walks one ordered erasure dependency cascade across all tables in a single pass"
    )]
    fn erase_with_dependents(
        &self,
        scope: &MemoryScope,
        mut erased: ErasedIds,
    ) -> ZResult<ErasedIds> {
        let evidence = erased
            .of(SPANS_COLLECTION)
            .union(erased.of(EPISODES_COLLECTION))
            .cloned()
            .collect::<BTreeSet<_>>();
        let cites_evidence = |doc: &Doc, fields: &[&str]| cites_any(doc, fields, &evidence);
        for (table, rows, fields) in [
            (
                CLAIMS_COLLECTION,
                &self.claims,
                &["source_spans_json", "source_eps_json"][..],
            ),
            (
                RULES_COLLECTION,
                &self.rules,
                &["source_span_ids_json", "source_eps_json"][..],
            ),
            (
                CORRECTIONS_COLLECTION,
                &self.corrections,
                &["source_spans_json", "source_eps_json"][..],
            ),
        ] {
            if evidence.is_empty() {
                break;
            }
            for doc in self.scope_rows(rows, scope)?.iter() {
                if cites_evidence(doc, fields)? {
                    erased.insert(table, doc.pk.clone());
                }
            }
        }

        let traces = self.scope_rows(&self.dependency_traces, scope)?;
        self.add_derived_claims(&traces, &mut erased)?;
        for doc in traces.iter() {
            let cites_claim = [
                "trigger_claim_id",
                "prior_trigger_claim_id",
                "derived_claim_id",
            ]
            .iter()
            .any(|field| string_in(doc, field, erased.of(CLAIMS_COLLECTION)));
            if cites_claim
                || string_in(doc, "rule_id", erased.of(RULES_COLLECTION))
                || cites_evidence(doc, &["source_spans_json", "source_eps_json"])?
            {
                erased.insert(DEPENDENCY_TRACES_COLLECTION, doc.pk.clone());
            }
        }
        for doc in self.scope_rows(&self.state_records, scope)?.iter() {
            if cites_any(doc, &["claim_ids_json"], erased.of(CLAIMS_COLLECTION))?
                || cites_any(
                    doc,
                    &["correction_ids_json"],
                    erased.of(CORRECTIONS_COLLECTION),
                )?
                || cites_any(doc, &["rule_ids_json"], erased.of(RULES_COLLECTION))?
                || cites_evidence(doc, &["source_spans_json", "source_eps_json"])?
            {
                erased.insert(STATE_RECORDS_COLLECTION, doc.pk.clone());
            }
        }
        for doc in self.scope_rows(&self.profiles, scope)?.iter() {
            if cites_any(doc, &["evidence_claims_json"], erased.of(CLAIMS_COLLECTION))?
                || cites_evidence(doc, &["source_spans_json"])?
            {
                erased.insert(PROFILES_COLLECTION, doc.pk.clone());
            }
        }

        let claims = erased.of(CLAIMS_COLLECTION).clone();
        let mut rewrites = Vec::new();
        for (table, rows, field) in [
            (ENTITIES_COLLECTION, &self.entities, "source_claims_json"),
            (
                SLOT_ALIASES_COLLECTION,
                &self.slot_aliases,
                "source_claims_json",
            ),
        ] {
            let kept = self.strip_ids(table, rows, scope, &[(field, &claims)], &mut erased)?;
            rewrites.push((rows, kept));
        }
        let entities = erased.of(ENTITIES_COLLECTION).clone();
        for doc in self.scope_rows(&self.entity_aliases, scope)?.iter() {
            if string_in(doc, "entity_id", &entities) {
                erased.insert(ENTITY_ALIASES_COLLECTION, doc.pk.clone());
            }
        }
        let kept = self.strip_ids(
            ENTITY_ALIASES_COLLECTION,
            &self.entity_aliases,
            scope,
            &[("source_claims_json", &claims)],
            &mut erased,
        )?;
        rewrites.push((&self.entity_aliases, kept));
        for doc in self.scope_rows(&self.edges, scope)?.iter() {
            if string_in(doc, "claim_id", &claims)
                || string_in(doc, "src_entity_id", &entities)
                || string_in(doc, "dst_entity_id", &entities)
                || cites_evidence(doc, &["source_spans_json"])?
            {
                erased.insert(EDGES_COLLECTION, doc.pk.clone());
            }
        }
        let rules = erased.of(RULES_COLLECTION).clone();
        let kept = self.strip_ids(
            SLOTS_COLLECTION,
            &self.slots,
            scope,
            &[
                ("source_claim_ids_json", &claims),
                ("source_rule_ids_json", &rules),
                ("source_entity_ids_json", &entities),
            ],
            &mut erased,
        )?;
        rewrites.push((&self.slots, kept));

        for (table, rows) in self.tables() {
            let ids = erased
                .of(table)
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>();
            for chunk in ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
                rows.delete(&scoped_field_in(scope, "id", chunk))?;
            }
        }
        for (rows, docs) in rewrites {
            upsert_many(rows.as_ref(), docs)?;
        }
        Ok(erased)
    }

    /// Adds each claim that a rule derived from an erased claim or an erased rule, transitively.
    fn add_derived_claims(&self, traces: &[Arc<Doc>], erased: &mut ErasedIds) -> ZResult<()> {
        loop {
            let mut grew = false;
            for doc in traces {
                let from_erased = string_in(doc, "trigger_claim_id", erased.of(CLAIMS_COLLECTION))
                    || string_in(doc, "rule_id", erased.of(RULES_COLLECTION));
                if let Some(derived) = from_erased
                    .then(|| doc.fields.get("derived_claim_id").and_then(Value::as_str))
                    .flatten()
                {
                    grew |= erased.insert(CLAIMS_COLLECTION, derived.to_string());
                }
            }
            if !grew {
                return Ok(());
            }
        }
    }

    /// Removes the erased ids from the id lists of each row of `rows` that cites one. A row left
    /// with no ids in any of the lists goes into `erased`; the others return rewritten.
    fn strip_ids(
        &self,
        table: &'static str,
        rows: &Arc<dyn MemoryTable>,
        scope: &MemoryScope,
        lists: &[(&str, &BTreeSet<MemoryId>)],
        erased: &mut ErasedIds,
    ) -> ZResult<Vec<Doc>> {
        let mut citing = Vec::new();
        for doc in self.scope_rows(rows, scope)?.iter() {
            let mut cites = false;
            for (field, ids) in lists {
                cites |= cites_any(doc, &[field], ids)?;
            }
            if cites && !erased.of(table).contains(&doc.pk) {
                citing.push(doc.pk.clone());
            }
        }
        // A fetch returns the vector fields too, so the rewrite keeps them.
        let full = rows.fetch(citing.clone())?;
        let mut kept = Vec::new();
        for pk in citing {
            let Some(doc) = full.get(&pk) else {
                continue;
            };
            let mut doc = Doc::clone(doc);
            let mut any_left = false;
            for (field, ids) in lists {
                let left = id_list(&doc, field)?
                    .into_iter()
                    .filter(|id| !ids.contains(id))
                    .collect::<Vec<_>>();
                any_left |= !left.is_empty();
                let json = serde_json::to_string(&left).map_err(json_error)?;
                doc.fields.insert(field.to_string(), Value::String(json));
            }
            if any_left {
                kept.push(doc);
            } else {
                erased.insert(table, pk);
            }
        }
        Ok(kept)
    }

    /// Every row of `scope` and the scopes inside it, without vector fields.
    fn scope_rows(
        &self,
        rows: &Arc<dyn MemoryTable>,
        scope: &MemoryScope,
    ) -> ZResult<Vec<Arc<Doc>>> {
        rows.scan_filter_only(
            VectorQuery::new("", Vec::new(), usize::MAX).with_filter(scope_filter(scope)),
        )
    }

    fn tables(&self) -> [(&'static str, &Arc<dyn MemoryTable>); 15] {
        [
            (EPISODES_COLLECTION, &self.episodes),
            (SPANS_COLLECTION, &self.spans),
            (ARTIFACTS_COLLECTION, &self.artifacts),
            (CORRECTIONS_COLLECTION, &self.corrections),
            (CLAIMS_COLLECTION, &self.claims),
            (PROFILES_COLLECTION, &self.profiles),
            (ENTITIES_COLLECTION, &self.entities),
            (ENTITY_ALIASES_COLLECTION, &self.entity_aliases),
            (EDGES_COLLECTION, &self.edges),
            (RULES_COLLECTION, &self.rules),
            (STATE_RECORDS_COLLECTION, &self.state_records),
            (DEPENDENCY_TRACES_COLLECTION, &self.dependency_traces),
            (SLOTS_COLLECTION, &self.slots),
            (SLOT_ALIASES_COLLECTION, &self.slot_aliases),
            (EXTRACTION_JOBS_COLLECTION, &self.extraction_jobs),
        ]
    }
}

/// What a purge reads before it deletes anything.
struct ForgetSnapshot {
    /// The active claim corrections, in the order they take effect.
    corrections: Vec<CorrectionRecord>,
    restores: Vec<CorrectionRecord>,
    claims: Vec<ClaimRecord>,
    multi_slots: MultiValuedSlotKeys,
    /// The ids that forgets target, which name the markers of earlier purges.
    marker_ids: BTreeSet<MemoryId>,
    /// The markers that earlier purges wrote.
    stored_markers: BTreeSet<MemoryId>,
    /// Each claim id with each correction that set the claim's effective time.
    lifecycle: BTreeSet<(MemoryId, MemoryId)>,
    /// The claims whose writer named the subject entity.
    explicit_subject_entities: BTreeSet<MemoryId>,
    traces: Vec<Arc<Doc>>,
}

impl ForgetSnapshot {
    fn owned_targets(&self, targets: Vec<&ClaimRecord>) -> Vec<ClaimRecord> {
        let mut owned = targets.into_iter().cloned().collect::<Vec<_>>();
        apply_slot_cardinality(&mut owned, &self.multi_slots);
        owned
    }

    fn forgets(&self) -> impl Iterator<Item = &CorrectionRecord> {
        self.corrections
            .iter()
            .filter(|correction| correction.operation == CorrectionOperation::Forget)
    }

    /// The claims that `forget` targets. A marker holds no value, so no purge deletes it.
    fn targets_of(&self, forget: &CorrectionRecord) -> Vec<&ClaimRecord> {
        self.claims
            .iter()
            .filter(|claim| correction_targets_claim(forget, claim))
            .filter(|claim| !is_forget_marker(claim, &self.marker_ids))
            .collect()
    }

    /// The lowercase values of the `purged` claims of `scope` and the scopes inside it. As in span
    /// text, a value deleted in one scope stays in the records of other scopes.
    fn deleted_values(&self, scope: &MemoryScope, purged: &BTreeSet<MemoryId>) -> BTreeSet<String> {
        self.claims
            .iter()
            .filter(|claim| purged.contains(&claim.id) && scope.matches_filter(&claim.scope))
            .filter_map(|claim| claim.object_value.as_deref())
            .map(str::to_lowercase)
            .filter(|value| !value.is_empty())
            .collect()
    }

    /// Whether `correction` has the form of a forget that a purge wrote to hold markers, and its
    /// id extends the id of a forget of its scope, time and sequence. A caller forget can take
    /// that form after a purge.
    fn is_marker_forget(&self, correction: &CorrectionRecord) -> bool {
        correction.operation == CorrectionOperation::Forget
            && correction.target_match == CorrectionTargetMatch::ClaimVersions
            && correction.target_selector.is_none()
            && correction.applies_valid_from_ms.is_none()
            && correction.applies_valid_to_ms.is_none()
            && correction.reason.is_none()
            && correction.metadata_json.is_none()
            && correction.new_value.is_none()
            && !correction.target_ids.is_empty()
            && correction
                .target_ids
                .iter()
                .all(|id| self.stored_markers.contains(id))
            && std::iter::successors(correction.id.strip_suffix(MARKER_FORGET_SUFFIX), |id| {
                id.strip_suffix(MARKER_FORGET_SUFFIX)
            })
            .any(|parent| {
                self.forgets().any(|forget| {
                    forget.id == parent
                        && forget.scope == correction.scope
                        && forget.effective_at_ms == correction.effective_at_ms
                        && forget.source_sequence_no == correction.source_sequence_no
                })
            })
    }

    /// The targets whose values `forget` hides, as `hidden_claims` reads them: the ones it names
    /// by id, or without ids the ones that its selector names.
    fn hidden_by(&self, forget: &CorrectionRecord) -> Vec<&ClaimRecord> {
        let targets = self.targets_of(forget);
        if forget.target_ids.is_empty() {
            return named_slot_targets(forget, targets);
        }
        targets
            .into_iter()
            .filter(|claim| forget.target_ids.contains(&claim.id))
            .collect()
    }
}

/// The purged claims that one forget names.
struct ForgottenTargets {
    claims: Vec<ClaimRecord>,
    /// The claims whose slot the forget keeps a tombstone after the purge.
    tombstoned: BTreeSet<MemoryId>,
    /// The claims whose writer named the subject entity, so their markers keep the link.
    explicit_subject_entities: BTreeSet<MemoryId>,
    /// The markers that an earlier purge of the forget wrote.
    earlier_markers: Vec<MemoryId>,
    /// Whether the forget also reaches a claim that the purge keeps.
    reaches_others: bool,
    /// Whether the forget also hides a claim that the purge keeps.
    hides_others: bool,
    /// The lowercase values that the purge deletes in the scope of the forget.
    deleted_values: BTreeSet<String>,
}

/// The forget correction without any text of the values that the purge deletes, and the plan
/// that deletes the purged claims it names. The record drops its new value, any reason or
/// metadata that names a deleted value, and a selector that names one when the selector chooses
/// neither the claims that the forget reaches nor the claims that it hides. It takes the id `id`,
/// and its marker forget the id `marker_id`. A slot forget without ids that hides no kept
/// claim gets the ids of its markers, so it hides only them. When the forget reaches no other claim,
/// it also drops its selector and its validity window, and its target ids then name only forget
/// markers, so the record reaches no other claim. The second record is a forget of the markers
/// that the first one does not name and reach.
fn plan_forget(
    mut correction: CorrectionRecord,
    (id, marker_id): (MemoryId, MemoryId),
    targets: ForgottenTargets,
    plan: &mut ForgetPlan,
) -> (CorrectionRecord, Option<CorrectionRecord>) {
    let names_value = |text: &str| names_any(&targets.deleted_values, text);
    if correction.reason.as_deref().is_some_and(names_value) {
        correction.reason = None;
    }
    if correction.metadata_json.as_deref().is_some_and(names_value) {
        correction.metadata_json = None;
    }
    correction.id = id;
    let (marker_ids, markers) = forget_markers(&correction, &targets);
    // Ids do not change the reach of a slot forget, so they make it hide only its markers.
    if correction.target_match == CorrectionTargetMatch::CanonicalSlot
        && correction.target_ids.is_empty()
        && !targets.hides_others
    {
        correction.target_ids = marker_ids.clone();
    }
    // A selector chooses the claims that a forget without ids hides, and with no claim ids or
    // slot also the claims that it reaches.
    let selector_used = correction.target_ids.is_empty()
        || match correction.target_match {
            CorrectionTargetMatch::ClaimVersions => false,
            CorrectionTargetMatch::CanonicalSlot => correction.target_slot_id.is_none(),
        };
    if targets.reaches_others
        && !selector_used
        && correction
            .target_selector
            .as_deref()
            .is_some_and(names_value)
    {
        correction.target_selector = None;
    }
    // A forget never reads its new value, which can name the forgotten value.
    correction.new_value = None;
    let purged = targets
        .claims
        .into_iter()
        .map(|claim| claim.id)
        .collect::<BTreeSet<_>>();
    if !targets.reaches_others {
        correction.target_ids = targets.earlier_markers;
        correction.target_match = CorrectionTargetMatch::ClaimVersions;
        correction.target_selector = None;
        // The record reaches only its markers, which hold from its own time.
        correction.applies_valid_from_ms = None;
        correction.applies_valid_to_ms = None;
        extend_unique(&mut correction.target_ids, marker_ids);
    } else if !correction.target_ids.is_empty() {
        correction.target_ids.retain(|id| !purged.contains(id));
        extend_unique(&mut correction.target_ids, marker_ids);
    }
    // A selector, a slot, or a window that excludes the forget's own time can miss a marker, and
    // a wider reach would change what the forget hides, so a second forget holds that marker.
    let unreached = markers
        .iter()
        .filter(|(marker, _)| {
            !correction.target_ids.contains(&marker.id)
                || !correction_targets_claim(&correction, marker)
        })
        .map(|(marker, _)| marker.id.clone())
        .collect::<Vec<_>>();
    let marker_forget = (!unreached.is_empty()).then(|| CorrectionRecord {
        id: marker_id,
        target_match: CorrectionTargetMatch::ClaimVersions,
        target_ids: unreached,
        target_selector: None,
        applies_valid_from_ms: None,
        applies_valid_to_ms: None,
        reason: None,
        metadata_json: None,
        ..correction.clone()
    });
    plan.markers.extend(markers);
    plan.claim_ids.extend(purged);
    (correction, marker_forget)
}

/// Whether `text` names one of the lowercase `values`, in any case.
fn names_any(values: &BTreeSet<String>, text: &str) -> bool {
    let text = text.to_lowercase();
    values.iter().any(|value| text.contains(value.as_str()))
}

/// The new id of each forget and restore whose id names a value of a `purged` claim of its scope.
/// The new id names no value and keeps the place of the record among the records that take effect
/// at the same time and sequence, which take effect in id order.
fn renamed_ids(
    snapshot: &ForgetSnapshot,
    purged: &BTreeSet<MemoryId>,
) -> BTreeMap<MemoryId, MemoryId> {
    let mut renamed = BTreeMap::<MemoryId, MemoryId>::new();
    for (index, correction) in snapshot.corrections.iter().enumerate() {
        let values = snapshot.deleted_values(&correction.scope, purged);
        let operation = match correction.operation {
            // The forget that a marker forget comes from renames it.
            CorrectionOperation::Forget if !snapshot.is_marker_forget(correction) => "forget",
            CorrectionOperation::Restore => "restore",
            _ => continue,
        };
        if !names_any(&values, &correction.id) {
            continue;
        }
        let base = order_id(correction).0;
        let tied = |other: &&CorrectionRecord| {
            other.effective_at_ms == correction.effective_at_ms
                && other.source_sequence_no == correction.source_sequence_no
                && order_id(other).0 != base
        };
        let before = snapshot.corrections[..index]
            .iter()
            .rev()
            .find(tied)
            .map(|other| order_id(other).0)
            .map(|id| renamed.get(id).map_or(id, String::as_str));
        let after = snapshot.corrections[index + 1..]
            .iter()
            .find(tied)
            .map(|other| order_id(other).0);
        // A short deleted value can be a piece of the prefix or the hash, so a value-free id
        // is searched for.
        let plain = (0..64u32)
            .flat_map(|attempt| {
                let hash = crate::ingest::stable_hash_hex(&[
                    &format!("{:?}", correction.scope),
                    &correction.id,
                    &correction.effective_at_ms.to_string(),
                    &attempt.to_string(),
                ]);
                [format!("{operation}_{hash}"), hash]
            })
            .find(|id| !names_any(&values, id))
            .unwrap_or_else(|| {
                crate::ingest::stable_hash_hex(&[
                    &format!("{:?}", correction.scope),
                    &correction.id,
                ])
            });
        let id = id_between(before, after, &plain, |id| !names_any(&values, id)).unwrap_or(plain);
        renamed.insert(correction.id.clone(), id);
    }
    renamed
}

/// `plain`, or else an id that ends in `plain`, sorts after `low` and before `high`, and that
/// `allowed` accepts.
fn id_between(
    low: Option<&str>,
    high: Option<&str>,
    plain: &str,
    allowed: impl Fn(&str) -> bool,
) -> Option<String> {
    let fits = |id: &str| {
        low.is_none_or(|low| low < id) && high.is_none_or(|high| id < high) && allowed(id)
    };
    if fits(plain) {
        return Some(plain.to_string());
    }
    let low = low.unwrap_or_default();
    // An id that extends `low` sorts after it. It sorts before `high` when it differs from
    // `high` at a smaller char.
    let extended = match high.and_then(|high| high.strip_prefix(low)) {
        Some(rest) => rest
            .as_bytes()
            .first()
            .and_then(|first| first.checked_sub(1))
            .map(char::from)
            .filter(char::is_ascii_graphic)
            .map(|below| format!("{low}{below}{plain}")),
        None => Some(format!("{low}_{plain}")),
    };
    // A prefix of `low` with its next char raised also sorts after `low`, and drops the rest of
    // `low`, which can name a value.
    let raised = (0..low.len())
        .filter(|&index| low.is_char_boundary(index))
        .filter_map(|index| {
            let next = char::from(low.as_bytes()[index].checked_add(1)?);
            next.is_ascii_graphic()
                .then(|| format!("{}{next}{plain}", &low[..index]))
        });
    extended.into_iter().chain(raised).find(|id| fits(id))
}

/// The id of the forget that holds the markers of the forget `forget_id`.
fn marker_forget_id(forget_id: &str) -> MemoryId {
    format!("{forget_id}{MARKER_FORGET_SUFFIX}")
}

/// Appends each of `ids` that `list` does not hold yet.
fn extend_unique(list: &mut Vec<MemoryId>, ids: Vec<MemoryId>) {
    for id in ids {
        if !list.contains(&id) {
            list.push(id);
        }
    }
}

/// The `targets` of `forget` that no restore in `restores` brought back after the forget.
fn without_restored(
    forget: &CorrectionRecord,
    targets: Vec<ClaimRecord>,
    restores: &[CorrectionRecord],
) -> Vec<ClaimRecord> {
    targets
        .into_iter()
        .filter(|claim| !restored_after(forget, claim, restores))
        .collect()
}

/// Whether one of `restores` brings `claim` back after `forget` took effect.
fn restored_after(
    forget: &CorrectionRecord,
    claim: &ClaimRecord,
    restores: &[CorrectionRecord],
) -> bool {
    restores.iter().any(|restore| {
        claim_correction_order(forget, restore).is_lt() && correction_targets_claim(restore, claim)
    })
}

/// A claim that a purge wrote in place of the claims it deleted: a forget names it in
/// `marker_ids`.
fn is_forget_marker(claim: &ClaimRecord, marker_ids: &BTreeSet<MemoryId>) -> bool {
    marker_ids.contains(&claim.id) && claim.claim_text.is_empty() && claim.object_value.is_none()
}

/// One forget id per slot facet of the forgotten claims, and a marker claim with that id for each
/// single-valued slot facet with a tombstoned claim. A marker has no value and holds from the time
/// of the newest tombstoned claim of its facet, and the forget targets it, so the facet projects a
/// tombstone and an older claim does not become current. A set member is forgotten alone, so a
/// set-valued slot gets no marker.
fn forget_markers(
    correction: &CorrectionRecord,
    targets: &ForgottenTargets,
) -> (Vec<MemoryId>, Vec<(ClaimRecord, bool)>) {
    let mut newest = BTreeMap::<String, Option<&ClaimRecord>>::new();
    for claim in &targets.claims {
        let key = match claim.slot_id {
            Some(_) => claim_facet_lifecycle_key(claim),
            None => claim.id.clone(),
        };
        let entry = newest.entry(key).or_default();
        if !claim.is_set_valued()
            && targets.tombstoned.contains(&claim.id)
            && entry.is_none_or(|current| claim_is_newer(claim, current))
        {
            *entry = Some(claim);
        }
    }
    let mut ids = Vec::new();
    let mut markers = Vec::new();
    for (key, claim) in newest {
        let id = format!(
            "forget_{}",
            crate::ingest::stable_hash_hex(&[&correction.id, &key])
        );
        if let Some(claim) = claim {
            let explicit = targets.explicit_subject_entities.contains(&claim.id);
            let marker = ClaimRecord {
                id: id.clone(),
                status: MemoryStatus::Active,
                claim_text: String::new(),
                object_value: None,
                source_span_ids: Vec::new(),
                source_episode_ids: Vec::new(),
                source_sequence_no: None,
                confidence: None,
                correction_ids: Vec::new(),
                ..claim.clone()
            };
            markers.push((marker, explicit));
        }
        ids.push(id);
    }
    (ids, markers)
}

/// The claims that a forget without claim ids hides: the targets its selector names, or every
/// target when it names none of them.
pub(super) fn named_slot_targets<C: Borrow<ClaimRecord>>(
    correction: &CorrectionRecord,
    targets: Vec<C>,
) -> Vec<C> {
    let named = |claim: &C| {
        correction
            .target_selector
            .as_deref()
            .is_some_and(|selector| claim_matches_selector(claim.borrow(), selector))
    };
    if targets.iter().any(named) {
        return targets.into_iter().filter(named).collect();
    }
    targets
}

/// A value this short can also be a common word, so it is hidden only in the text that states it.
const MIN_CHARS_HIDDEN_ANYWHERE: usize = 3;

/// The lowercase values that forget corrections hide in raw text.
#[derive(Debug, Default)]
pub(crate) struct ForgottenValues {
    /// Values hidden wherever they occur in the text of a scope, by the scope of the forget.
    anywhere: BTreeMap<MemoryScope, BTreeSet<String>>,
    /// Short values with the scope of their forget, by the id of each span and episode that a
    /// forgotten claim cites. Two scopes can hold a source with the same id.
    in_source: BTreeMap<MemoryId, BTreeSet<(MemoryScope, String)>>,
}

impl ForgottenValues {
    /// Adds the values of `claims`, which a forget of `scope` hides.
    fn add(&mut self, scope: &MemoryScope, claims: &[ClaimRecord]) {
        for claim in claims {
            let Some(value) = claim.object_value.as_deref().map(str::trim) else {
                continue;
            };
            let value = value.to_lowercase();
            if value.chars().count() >= MIN_CHARS_HIDDEN_ANYWHERE {
                self.anywhere
                    .entry(scope.clone())
                    .or_default()
                    .insert(value);
            } else if !value.is_empty() {
                for id in claim
                    .source_span_ids
                    .iter()
                    .chain(&claim.source_episode_ids)
                {
                    self.in_source
                        .entry(id.clone())
                        .or_default()
                        .insert((scope.clone(), value.clone()));
                }
            }
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.anywhere.is_empty() && self.in_source.is_empty()
    }

    /// `text` of the record of `scope` with ids `sources`, with every value masked that a forget
    /// of `scope` or of a scope around it hides.
    pub(crate) fn mask(
        &self,
        scope: &MemoryScope,
        sources: &[&str],
        text: &str,
        cut: CutEdges,
    ) -> String {
        let values = self
            .anywhere
            .iter()
            .flat_map(|(forget_scope, values)| values.iter().map(move |v| (forget_scope, v)))
            .chain(
                sources
                    .iter()
                    .filter_map(|id| self.in_source.get(*id))
                    .flatten()
                    .map(|(forget_scope, value)| (forget_scope, value)),
            )
            .filter(|(forget_scope, _)| scope.matches_filter(forget_scope))
            .map(|(_, value)| value.clone())
            .collect();
        mask_values(text, &values, cut)
    }
}

/// The ends of a text where the chunker can have cut its source, so a value can lie across them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CutEdges {
    pub(crate) start: bool,
    pub(crate) end: bool,
}

impl CutEdges {
    /// A whole source text.
    pub(crate) const NONE: Self = Self {
        start: false,
        end: false,
    };

    /// A span starts at a cut unless it starts its source, and ends at a cut when it ends before
    /// `source_end`, the end of the last span of its source.
    pub(crate) fn of(span: &SpanRecord, source_end: Option<i64>) -> Self {
        Self {
            start: span.char_start > 0,
            end: source_end.is_some_and(|end| span.char_end < end),
        }
    }
}

/// The end of the last span of each source of `spans`, by span scope and source id.
fn source_ends_of(spans: &[SpanRecord]) -> BTreeMap<(MemoryScope, MemoryId), i64> {
    let mut ends = BTreeMap::new();
    for span in spans {
        let end = ends
            .entry((span.scope.clone(), span.source_id.clone()))
            .or_insert(span.char_end);
        *end = (*end).max(span.char_end);
    }
    ends
}

/// `text` with each whole-word, case-insensitive occurrence of a value replaced by
/// `[forgotten]`. At a `cut` edge, the longest piece of a value that the cut split is replaced
/// too: it touches the edge, ends or starts at a word boundary, and has at least
/// `MIN_CHARS_HIDDEN_ANYWHERE` letters or digits.
pub(crate) fn mask_values(text: &str, values: &BTreeSet<String>, cut: CutEdges) -> String {
    if values.is_empty() {
        return text.to_string();
    }
    let chars = text.chars().collect::<Vec<_>>();
    // One char can lowercase to more than one ("İ"), so `start[i]` is where char `i` begins.
    let mut lower = Vec::new();
    let mut start = vec![0];
    for c in &chars {
        lower.extend(fold_case(*c));
        start.push(lower.len());
    }
    let values = values
        .iter()
        .map(|value| value.chars().flat_map(fold_case).collect::<Vec<_>>())
        .filter(|value| !value.is_empty())
        .collect::<Vec<_>>();
    let boundary = |i: Option<usize>| {
        i.and_then(|i| chars.get(i))
            .is_none_or(|c| !c.is_alphanumeric())
    };
    // Chars `from..to` are a piece of a value that `split` accepts, and long enough to name it.
    let piece_of = |from: usize, to: usize, split: fn(&[char], &[char]) -> bool| {
        let piece = &lower[start[from]..start[to]];
        chars[from..to]
            .iter()
            .filter(|c| c.is_alphanumeric())
            .count()
            >= MIN_CHARS_HIDDEN_ANYWHERE
            && values
                .iter()
                .any(|value| piece.len() < value.len() && split(value.as_slice(), piece))
    };
    // Each char folds to at least one char, so a piece holds fewer chars than the longest value.
    let longest = values.iter().map(Vec::len).max().unwrap_or_default();
    let head_end = (1..=chars.len().min(longest))
        .rev()
        .find(|&to| cut.start && boundary(Some(to)) && piece_of(0, to, <[char]>::ends_with))
        .unwrap_or(0);
    let tail_start = (chars.len().saturating_sub(longest)..chars.len())
        .find(|&from| {
            cut.end
                && boundary(from.checked_sub(1))
                && piece_of(from, chars.len(), <[char]>::starts_with)
        })
        .unwrap_or(chars.len());
    // Char ranges to hide: the pieces at cut edges and every whole value. Overlapping ranges
    // join, so a value that runs into a piece is hidden whole.
    let mut hidden = Vec::new();
    if head_end > 0 {
        hidden.push((0, head_end));
    }
    if tail_start < chars.len() {
        hidden.push((tail_start, chars.len()));
    }
    for i in 0..chars.len() {
        for value in &values {
            let from = start[i];
            let Ok(end) = start.binary_search(&(from + value.len())) else {
                continue;
            };
            if lower.get(from..from + value.len()) == Some(value.as_slice())
                && boundary(i.checked_sub(1))
                && boundary(Some(end))
            {
                hidden.push((i, end));
            }
        }
    }
    hidden.sort_unstable();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    for (from, to) in hidden {
        if to <= i {
            continue;
        }
        if from >= i {
            out.extend(&chars[i..from]);
            out.push_str("[forgotten]");
        }
        i = to;
    }
    out.extend(&chars[i..]);
    out
}

/// `c` in lowercase. A final sigma becomes a plain one, since the chars after it choose the form.
fn fold_case(c: char) -> impl Iterator<Item = char> {
    c.to_lowercase().map(|c| if c == 'ς' { 'σ' } else { c })
}

pub(super) fn doc_scope(doc: &Doc) -> MemoryScope {
    let field = |name: &str| {
        doc.fields
            .get(name)
            .and_then(Value::as_str)
            .map(str::to_string)
    };
    MemoryScope {
        space_id: field("space_id").unwrap_or_default(),
        tenant_id: field("tenant_id"),
        user_id: field("user_id"),
        agent_id: field("agent_id"),
        project_id: field("project_id"),
        thread_id: field("thread_id"),
    }
}

fn string_in(doc: &Doc, field: &str, ids: &BTreeSet<MemoryId>) -> bool {
    doc.fields
        .get(field)
        .and_then(Value::as_str)
        .is_some_and(|id| ids.contains(id))
}

/// The ids in the JSON list `field`; an absent or null field holds none.
fn id_list(doc: &Doc, field: &str) -> ZResult<Vec<MemoryId>> {
    match doc.fields.get(field).and_then(Value::as_str) {
        Some(json) => serde_json::from_str(json).map_err(|error| {
            Status::internal(format!(
                "{field} of row {} is not an id list: {error}",
                doc.pk
            ))
        }),
        None => Ok(Vec::new()),
    }
}

fn cites_any(doc: &Doc, fields: &[&str], ids: &BTreeSet<MemoryId>) -> ZResult<bool> {
    if ids.is_empty() {
        return Ok(false);
    }
    for field in fields {
        if id_list(doc, field)?.iter().any(|id| ids.contains(id)) {
            return Ok(true);
        }
    }
    Ok(false)
}
