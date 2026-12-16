use super::*;

impl MemoryStore {
    /// Returns up to `limit` projected state records visible at the scan times.
    pub fn scan_state_records(
        &self,
        scope: &MemoryScope,
        scan: StateRecordScan,
    ) -> ZResult<Vec<StateRecord>> {
        self.scan_state_records_as_given(
            scope,
            StateRecordScan {
                temporal: at_read_time(scan.temporal),
                ..scan
            },
        )
    }

    /// The scan with its times as given: without a valid time it returns the records that have
    /// no end time, so a projection write that calls it does not depend on the clock.
    pub(super) fn scan_state_records_as_given(
        &self,
        scope: &MemoryScope,
        scan: StateRecordScan,
    ) -> ZResult<Vec<StateRecord>> {
        let _state_guard = self.lock_state_read(scope)?;
        let StateRecordScan { limit, temporal } = scan;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(output_fields(STATE_RECORD_OUTPUT_FIELDS));
        let mut records = self
            .state_records
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| state_record_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .filter(|record| state_record_visible_at(record, scope, temporal))
            .collect::<Vec<_>>();
        sort_by_state_priority(&mut records);
        records.truncate(limit);
        Ok(records)
    }

    /// Every version of `scope`'s own state that is not superseded, whether or not it has ended.
    pub(super) fn scan_unsuperseded_state_records(
        &self,
        scope: &MemoryScope,
    ) -> ZResult<Vec<StateRecord>> {
        let _state_guard = self.lock_state_read(scope)?;
        let query = VectorQuery::new("", Vec::new(), usize::MAX)
            .with_filter(scope_filter(scope))
            .with_output_fields(output_fields(STATE_RECORD_OUTPUT_FIELDS));
        Ok(self
            .state_records
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| state_record_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .filter(|record| {
                record.scope == *scope
                    && transaction_visible_at(record.recorded_at_ms, record.superseded_at_ms, None)
            })
            .collect())
    }

    /// The state records visible at `temporal` that share one of `terms`, and the terms they were
    /// read for. A term in more than `COMMON_STATE_TERM_ROWS` stored records is left out: it
    /// reads too many rows and tells too few slots apart.
    pub(crate) fn scan_state_records_sharing_rare_terms(
        &self,
        scope: &MemoryScope,
        terms: &BTreeSet<String>,
        temporal: BiTemporalQuery,
    ) -> ZResult<(BTreeSet<String>, Vec<StateRecord>)> {
        if terms.is_empty() {
            return Ok((BTreeSet::new(), Vec::new()));
        }
        let temporal = at_read_time(temporal);
        let term_list = terms.iter().cloned().collect::<Vec<_>>();
        let query = VectorQuery::new("", Vec::new(), usize::MAX)
            .with_filter(scope_filter(scope))
            .with_output_fields(output_fields(STATE_RECORD_OUTPUT_FIELDS));
        let (rare_vec, docs) =
            self.state_records
                .scan_rare_terms(query, &term_list, COMMON_STATE_TERM_ROWS)?;
        let rare = rare_vec.into_iter().collect::<BTreeSet<_>>();
        let mut seen = BTreeSet::new();
        let mut records = Vec::new();
        for doc in docs.iter().filter(|doc| seen.insert(doc.pk.clone())) {
            let record = state_record_from_doc(doc)?;
            if state_record_visible_at(&record, scope, temporal) {
                records.push(record);
            }
        }
        Ok((rare, records))
    }

    pub(crate) fn scan_state_records_bitemporal_for_slot_ids(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<StateRecord>> {
        self.scan_visible_state_records_where_in(scope, "slot_id", slot_ids, limit, temporal)
    }

    pub(super) fn scan_state_records_bitemporal_for_subject_entity_ids(
        &self,
        scope: &MemoryScope,
        subject_entity_ids: &BTreeSet<MemoryId>,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<StateRecord>> {
        self.scan_visible_state_records_where_in(
            scope,
            "subject_entity_id",
            subject_entity_ids,
            limit,
            temporal,
        )
    }

    /// Visible states whose `field` is one of `values`, highest priority first.
    fn scan_visible_state_records_where_in(
        &self,
        scope: &MemoryScope,
        field: &str,
        values: &BTreeSet<MemoryId>,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<StateRecord>> {
        if values.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let temporal = at_read_time(temporal);
        let values = values.iter().map(String::as_str).collect::<Vec<_>>();
        let docs = scan_in_chunks(
            &self.state_records,
            &values,
            limit,
            STATE_RECORD_OUTPUT_FIELDS,
            |chunk| scoped_field_in(scope, field, chunk),
        )?;
        let by_id = docs
            .iter()
            .map(|doc| state_record_from_doc(doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .filter(|record| state_record_visible_at(record, scope, temporal))
            .map(|record| (record.id.clone(), record))
            .collect::<BTreeMap<_, _>>();
        let mut records = by_id.into_values().collect::<Vec<_>>();
        sort_by_state_priority(&mut records);
        records.truncate(limit);
        Ok(records)
    }

    /// Number of state versions a slot has ever held (all kinds). A slot with more than one
    /// version has a real read-view choice (current vs history), so callers gating a
    /// selection fast path must see the full history, not just currently visible state.
    pub fn slot_state_version_count(
        &self,
        scope: &MemoryScope,
        slot_id: &MemoryId,
        at_ms: Option<i64>,
    ) -> ZResult<usize> {
        let _state_guard = self.lock_state_read(scope)?;
        let ids = BTreeSet::from([slot_id.clone()]);
        let temporal = BiTemporalQuery {
            valid_at_ms: at_ms,
            transaction_at_ms: None,
        };
        Ok(self
            .scan_state_record_history_for_slot_ids(scope, &ids, temporal)?
            .len())
    }

    /// Returns every non-forgotten state record version for `slot_ids` visible at `temporal`.
    pub fn scan_slot_state_history(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<StateRecord>> {
        let _state_guard = self.lock_state_read(scope)?;
        self.scan_state_record_history_for_slot_ids(scope, slot_ids, temporal)
    }

    /// Every version of the slots' states recorded by `temporal.transaction_at_ms` that began by
    /// `temporal.valid_at_ms`, oldest first.
    pub(super) fn scan_state_record_history_for_slot_ids(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<StateRecord>> {
        if slot_ids.is_empty() {
            return Ok(Vec::new());
        }
        let slot_ids = slot_ids.iter().map(String::as_str).collect::<Vec<_>>();
        let docs = scan_in_chunks(
            &self.state_records,
            &slot_ids,
            usize::MAX,
            STATE_RECORD_OUTPUT_FIELDS,
            |chunk| scoped_field_in(scope, "slot_id", chunk),
        )?;
        let by_id = docs
            .iter()
            .map(|doc| state_record_from_doc(doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .filter(|record| state_record_in_history_at(record, scope, temporal))
            .map(|record| (record.id.clone(), record))
            .collect::<BTreeMap<_, _>>();
        let records = by_id.into_values().collect::<Vec<_>>();
        let mut records = self.without_forgotten_states(scope, records, temporal.valid_at_ms)?;
        records.sort_by(|a, b| {
            a.observed_at_ms
                .cmp(&b.observed_at_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(records)
    }

    pub(crate) fn current_state_records_for_slot_ids(
        &self,
        scope: &MemoryScope,
        slot_ids: &BTreeSet<MemoryId>,
    ) -> ZResult<Vec<StateRecord>> {
        if slot_ids.is_empty() {
            return Ok(Vec::new());
        }
        let values = slot_ids.iter().map(String::as_str).collect::<Vec<_>>();
        let docs = scan_in_chunks(
            &self.state_records,
            &values,
            usize::MAX,
            STATE_RECORD_OUTPUT_FIELDS,
            |chunk| scoped_field_in(scope, "slot_id", chunk),
        )?;
        let by_id = docs
            .iter()
            .map(|doc| state_record_from_doc(doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .filter(|record| current_state_on_slots(record, scope, slot_ids))
            .map(|record| (record.id.clone(), record))
            .collect::<BTreeMap<_, _>>();
        Ok(by_id.into_values().collect())
    }

    pub(crate) fn scan_dependency_traces(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<DependencyTraceRecord>> {
        let _state_guard = self.lock_state_read(scope)?;
        self.scan_dependency_traces_bitemporal(
            scope,
            limit,
            BiTemporalQuery {
                valid_at_ms: at_ms,
                transaction_at_ms: None,
            },
        )
    }

    pub(crate) fn scan_dependency_traces_bitemporal(
        &self,
        scope: &MemoryScope,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<DependencyTraceRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(output_fields(DEPENDENCY_TRACE_OUTPUT_FIELDS));
        let mut records = self
            .dependency_traces
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| dependency_trace_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .filter(|record| dependency_trace_visible_at(record, scope, temporal))
            .collect::<Vec<_>>();
        records.sort_by(|a, b| {
            a.hop
                .cmp(&b.hop)
                .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        records.truncate(limit);
        Ok(records)
    }

    /// The active traces of `scope` whose `link` is one of `ids`.
    pub(crate) fn current_dependency_traces(
        &self,
        scope: &MemoryScope,
        link: TraceLink,
        ids: &BTreeSet<MemoryId>,
    ) -> ZResult<Vec<DependencyTraceRecord>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let values = ids.iter().map(String::as_str).collect::<Vec<_>>();
        let docs = scan_in_chunks(
            &self.dependency_traces,
            &values,
            usize::MAX,
            DEPENDENCY_TRACE_OUTPUT_FIELDS,
            |chunk| scoped_field_in(scope, link.field(), chunk),
        )?;
        let by_id = docs
            .iter()
            .map(|doc| dependency_trace_from_doc(doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .filter(|record| current_trace_linked_to(record, scope, link, ids))
            .map(|record| (record.id.clone(), record))
            .collect::<BTreeMap<_, _>>();
        let mut records = by_id.into_values().collect::<Vec<_>>();
        records.sort_by(|a, b| {
            a.hop
                .cmp(&b.hop)
                .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(records)
    }

    /// Returns up to `limit` canonical slots valid at `at_ms`.
    pub fn scan_slots(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CanonicalSlotRecord>> {
        let _state_guard = self.lock_state_read(scope)?;
        self.scan_slots_bitemporal(
            scope,
            limit,
            BiTemporalQuery {
                valid_at_ms: at_ms,
                transaction_at_ms: None,
            },
        )
    }

    pub(crate) fn scan_slots_bitemporal(
        &self,
        scope: &MemoryScope,
        limit: usize,
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<CanonicalSlotRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), usize::MAX)
            .with_filter(scope_filter(scope))
            .with_output_fields(output_fields(SLOT_OUTPUT_FIELDS));
        let docs = self.slots.scan_filter_only(query)?;
        merge_visible_slot_docs(docs, scope, temporal, limit)
    }

    pub(in crate::store) fn scan_slots_bitemporal_where_in(
        &self,
        scope: &MemoryScope,
        field: &str,
        values: &[&str],
        temporal: BiTemporalQuery,
    ) -> ZResult<Vec<CanonicalSlotRecord>> {
        if values.is_empty() {
            return Ok(Vec::new());
        }
        let docs = scan_in_chunks(
            &self.slots,
            values,
            usize::MAX,
            SLOT_OUTPUT_FIELDS,
            |chunk| scoped_field_in(scope, field, chunk),
        )?;
        merge_visible_slot_docs(docs, scope, temporal, usize::MAX)
    }

    pub(in crate::store) fn current_slots_for_slot_keys(
        &self,
        scope: &MemoryScope,
        slot_keys: &BTreeSet<MemoryId>,
    ) -> ZResult<Vec<CanonicalSlotRecord>> {
        if slot_keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut records = Vec::new();
        let slot_keys = slot_keys.iter().cloned().collect::<Vec<_>>();
        for chunk in slot_keys.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let filter = format!(
                "{} AND ({})",
                scope_filter(scope),
                sql_or_eq_list("slot_key", chunk.iter().map(String::as_str)),
            );
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(filter)
                .with_output_fields(output_fields(SLOT_OUTPUT_FIELDS));
            for record in self
                .slots
                .scan_filter_only(query)?
                .into_iter()
                .map(|doc| slot_from_doc(&doc))
                .collect::<ZResult<Vec<_>>>()?
            {
                // Writes merge and bind these identities, so a narrower scope's must not reach them.
                if record.scope == *scope && slot_keys.contains(&record.slot_key) {
                    records.push(record);
                }
            }
        }
        let mut identities = Vec::new();
        merge_slot_identity_records(&mut identities, records);
        Ok(identities)
    }

    pub(crate) fn canonical_registry_for_names<I, S>(
        &self,
        scope: &MemoryScope,
        names: I,
    ) -> ZResult<CanonicalRegistry>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.canonical_registry_for_names_at(scope, names, None)
    }

    pub(crate) fn canonical_registry_for_names_at<I, S>(
        &self,
        scope: &MemoryScope,
        names: I,
        at_ms: Option<i64>,
    ) -> ZResult<CanonicalRegistry>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let alias_keys = names
            .into_iter()
            .map(|name| canonical_slot_part(name.as_ref()))
            .filter(|name| !name.is_empty())
            .collect::<Vec<_>>();
        // Canonicalisation feeds writes: a narrower scope's alias must not rename this scope's
        // subjects or slots.
        let mut entity_aliases = self.entity_aliases_for_keys(scope, &alias_keys)?;
        entity_aliases.retain(|alias| alias.scope == *scope);
        let mut slot_aliases = self.scan_slot_aliases(scope, usize::MAX, at_ms)?;
        slot_aliases.retain(|alias| alias.scope == *scope);
        Ok(CanonicalRegistry::from_alias_records(
            &entity_aliases,
            &slot_aliases,
        ))
    }
}

fn merge_visible_slot_docs(
    docs: Vec<Arc<Doc>>,
    scope: &MemoryScope,
    temporal: BiTemporalQuery,
    limit: usize,
) -> ZResult<Vec<CanonicalSlotRecord>> {
    let mut stored_by_scope = BTreeMap::<MemoryScope, Vec<CanonicalSlotRecord>>::new();
    for record in docs
        .into_iter()
        .map(|doc| slot_from_doc(&doc))
        .collect::<ZResult<Vec<_>>>()?
        .into_iter()
        .filter(|record| record.scope.matches_filter(scope))
        .filter(|record| {
            interval_holds_at(
                record.valid_from_ms,
                record.valid_to_ms,
                temporal.valid_at_ms,
            )
        })
        .filter(|record| {
            temporal
                .transaction_at_ms
                .is_none_or(|at| record.recorded_at_ms <= at)
        })
    {
        stored_by_scope
            .entry(record.scope.clone())
            .or_default()
            .push(record);
    }
    // Versions merge within a scope; two scopes on one slot key stay two identities.
    let mut records = Vec::new();
    for stored_records in stored_by_scope.into_values() {
        let mut identities = Vec::new();
        merge_slot_identity_records(&mut identities, stored_records);
        records.extend(identities);
    }
    records.sort_by(|a, b| {
        a.slot_key
            .cmp(&b.slot_key)
            .then_with(|| a.scope.cmp(&b.scope))
    });
    records.truncate(limit);
    Ok(records)
}

fn sort_by_state_priority(records: &mut [StateRecord]) {
    records.sort_by(|a, b| {
        state_record_priority(a.state_kind)
            .cmp(&state_record_priority(b.state_kind))
            .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
            .then_with(|| a.id.cmp(&b.id))
    });
}

/// A state version recorded by `temporal.transaction_at_ms` that began by `temporal.valid_at_ms`,
/// whether or not it has ended since.
/// `temporal` with the clock time as its valid time when it has none. A read without a time
/// then takes the state that holds now: a state with a later end time, and no state that starts
/// later.
fn at_read_time(temporal: BiTemporalQuery) -> BiTemporalQuery {
    BiTemporalQuery {
        valid_at_ms: temporal.valid_at_ms.or_else(|| Some(system_time_ms())),
        ..temporal
    }
}

fn state_record_in_history_at(
    record: &StateRecord,
    scope: &MemoryScope,
    temporal: BiTemporalQuery,
) -> bool {
    state_record_recorded_at(record, scope, temporal)
        && temporal
            .valid_at_ms
            .is_none_or(|at| record.valid_from_ms.unwrap_or(record.observed_at_ms) <= at)
}

/// Exact scope, not the read filter: a projection must not supersede a narrower scope's state.
fn current_state_on_slots(
    record: &StateRecord,
    scope: &MemoryScope,
    slot_ids: &BTreeSet<MemoryId>,
) -> bool {
    record.scope == *scope
        && record
            .slot_id
            .as_ref()
            .is_some_and(|slot_id| slot_ids.contains(slot_id))
        && transaction_visible_at(record.recorded_at_ms, record.superseded_at_ms, None)
}

/// The link of a dependency trace that a scan matches.
#[derive(Clone, Copy)]
pub(crate) enum TraceLink {
    TargetSlot,
    DerivedClaim,
}

impl TraceLink {
    fn field(self) -> &'static str {
        match self {
            Self::TargetSlot => "target_slot_id",
            Self::DerivedClaim => "derived_claim_id",
        }
    }

    fn id(self, record: &DependencyTraceRecord) -> Option<&MemoryId> {
        match self {
            Self::TargetSlot => record.target_slot_id.as_ref(),
            Self::DerivedClaim => Some(&record.derived_claim_id),
        }
    }
}

fn current_trace_linked_to(
    record: &DependencyTraceRecord,
    scope: &MemoryScope,
    link: TraceLink,
    ids: &BTreeSet<MemoryId>,
) -> bool {
    record.scope == *scope
        && link.id(record).is_some_and(|id| ids.contains(id))
        && transaction_visible_at(record.recorded_at_ms, record.superseded_at_ms, None)
}

fn dependency_trace_visible_at(
    record: &DependencyTraceRecord,
    scope: &MemoryScope,
    temporal: BiTemporalQuery,
) -> bool {
    record.scope.matches_filter(scope)
        && transaction_visible_at(
            record.recorded_at_ms,
            record.superseded_at_ms,
            temporal.transaction_at_ms,
        )
        && temporal.valid_at_ms.is_none_or(|at| {
            record.valid_from_ms.is_none_or(|from| from <= at)
                && record.valid_to_ms.is_none_or(|to| at < to)
        })
}

const COMMON_STATE_TERM_ROWS: usize = 50;
