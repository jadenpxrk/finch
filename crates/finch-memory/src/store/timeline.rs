use super::state_records::set_claim_kind_key;
use super::*;

impl MemoryStore {
    /// `incoming` holds the valid time of the write and the versions that it projects there.
    pub(super) fn project_future_set_snapshots(
        &self,
        scope: &MemoryScope,
        affected_slot_ids: &BTreeSet<MemoryId>,
        active_records: &[StateRecord],
        (rule_ids_by_claim, multi_slots): (
            &BTreeMap<MemoryId, Vec<MemoryId>>,
            &MultiValuedSlotKeys,
        ),
        (incoming_boundary, incoming_records): (Option<i64>, &[StateRecord]),
        write: ProjectionWrite<'_>,
    ) -> ZResult<FutureSetStates> {
        let Some(incoming_boundary) = incoming_boundary else {
            return Ok(FutureSetStates::default());
        };
        // A set changes where a member starts or ends, so both ends of a version are boundaries.
        let mut boundaries = active_records
            .iter()
            .filter(|record| matches!(record.state_kind, StateRecordKind::Set))
            .flat_map(|record| {
                [
                    Some(record.valid_from_ms.unwrap_or(record.observed_at_ms)),
                    record.valid_to_ms,
                ]
            })
            .flatten()
            .filter(|boundary| *boundary > incoming_boundary)
            .collect::<Vec<_>>();
        boundaries.sort_unstable();
        boundaries.dedup();

        let mut future = FutureSetStates::default();
        for boundary in boundaries {
            let mut claims = self.scan_current_claims_for_slot_ids(
                scope,
                affected_slot_ids,
                usize::MAX,
                Some(boundary),
            )?;
            claims.retain(|claim| claim.scope == *scope);
            apply_slot_cardinality(&mut claims, multi_slots);
            let projected =
                state_records_from_claims(scope, &claims, rule_ids_by_claim, write.time_ms);
            let set_states = projected
                .iter()
                .filter(|record| matches!(record.state_kind, StateRecordKind::Set))
                .cloned()
                .collect::<Vec<_>>();
            let mut emptied_at_boundary = Vec::new();
            for emptied in active_records
                .iter()
                .chain(incoming_records)
                .filter(|record| {
                    matches!(record.state_kind, StateRecordKind::Set)
                        && record.scope == *scope
                        && state_record_valid_at(record, Some(boundary))
                        && !set_states
                            .iter()
                            .any(|state| state.state_key == record.state_key)
                })
            {
                future.emptied.entry(emptied.id.clone()).or_insert(boundary);
                emptied_at_boundary.push(emptied);
            }
            let demoted_scalars = projected.into_iter().filter(|record| {
                matches!(record.state_kind, StateRecordKind::Current)
                    && emptied_at_boundary
                        .iter()
                        .any(|emptied| cardinality_transition_replaces(record, emptied))
            });
            future
                .snapshots
                .extend(
                    set_states
                        .into_iter()
                        .chain(demoted_scalars)
                        .filter_map(|snapshot| {
                            future_set_snapshot(
                                snapshot,
                                boundary,
                                active_records,
                                incoming_records,
                                write,
                            )
                        }),
                );
        }
        Ok(future)
    }
}

/// Set states after the incoming boundary: new snapshots, and the active and incoming set
/// versions whose members are all gone at a boundary, with the earliest such boundary.
#[derive(Default)]
pub(super) struct FutureSetStates {
    pub(super) snapshots: Vec<StateRecord>,
    pub(super) emptied: BTreeMap<MemoryId, i64>,
}

/// The set state as it stands from `boundary`, unless the version that holds then after the
/// write already says the same; it holds until that version would have ended or a member ends,
/// whichever comes first.
fn future_set_snapshot(
    mut snapshot: StateRecord,
    boundary: i64,
    active_records: &[StateRecord],
    incoming_records: &[StateRecord],
    write: ProjectionWrite<'_>,
) -> Option<StateRecord> {
    // The write ends an active version where a later incoming one starts, so the latest wins.
    // An incoming version also ends where a later active version starts.
    let closed_before = |record: &StateRecord| {
        active_records.iter().any(|active| {
            let active_from = state_record_start_ms(active);
            compete_for_validity(active, record)
                && active_from > state_record_start_ms(record)
                && active_from <= boundary
        })
    };
    let existing = active_records
        .iter()
        .chain(
            incoming_records
                .iter()
                .filter(|record| !closed_before(record)),
        )
        .filter(|record| {
            record.state_key == snapshot.state_key && state_record_valid_at(record, Some(boundary))
        })
        .max_by_key(|record| state_record_start_ms(record));
    if existing.is_some_and(|record| state_records_semantically_equal(&snapshot, record)) {
        return None;
    }
    snapshot.valid_from_ms = Some(boundary);
    snapshot.valid_to_ms = match (snapshot.valid_to_ms, existing.and_then(|r| r.valid_to_ms)) {
        (Some(member_end), Some(existing_end)) => Some(member_end.min(existing_end)),
        (member_end, existing_end) => member_end.or(existing_end),
    };
    snapshot.projected_at_ms = write.time_ms;
    snapshot.recorded_at_ms = write.time_ms;
    snapshot.superseded_at_ms = None;
    snapshot.id = versioned_projection_id(
        &snapshot.state_key,
        write.key,
        &[
            snapshot.state_kind.as_str(),
            &snapshot.members.join("\u{0}"),
            &snapshot.claim_ids.join("\u{0}"),
            &boundary.to_string(),
        ],
    );
    Some(snapshot)
}

pub(super) fn reconcile_state_record_intervals(
    records: &mut Vec<StateRecord>,
    active_records: Vec<StateRecord>,
    write: ProjectionWrite<'_>,
    incoming_boundary: Option<i64>,
    emptied_sets: &BTreeMap<MemoryId, i64>,
) -> (Vec<StateRecord>, Vec<StateRecord>) {
    // A rival that holds at the write's valid time is replaced from its start by a new version
    // that already holds there.
    let replaced_ids = active_records
        .iter()
        .filter(|active| {
            state_record_valid_at(active, incoming_boundary)
                && records.iter().any(|record| {
                    (exclusive_versions(record, active)
                        || cardinality_transition_replaces(record, active))
                        && !state_records_semantically_equal(record, active)
                        && state_record_valid_at(record, Some(state_record_start_ms(active)))
                })
        })
        .map(|active| active.id.clone())
        .collect::<BTreeSet<_>>();
    let successors = active_records
        .iter()
        .filter(|active| !replaced_ids.contains(&active.id))
        .cloned()
        .collect::<Vec<_>>();
    // A new version is compared with the active ones after it is closed, as it is stored.
    for record in records.iter_mut() {
        close_before_next_active(record, &successors, emptied_sets);
    }
    let unchanged_record_ids = active_records
        .iter()
        .filter(|active| {
            records
                .iter()
                .any(|record| state_records_semantically_equal(record, active))
        })
        .map(|record| record.id.clone())
        .collect::<BTreeSet<_>>();
    // A new set version equal to an active one is dropped below, but it still says the set holds.
    let set_keys = records
        .iter()
        .filter(|record| record.state_kind == StateRecordKind::Set)
        .map(|record| record.state_key.clone())
        .collect::<BTreeSet<_>>();
    records.retain(|record| {
        !active_records
            .iter()
            .any(|active| state_records_semantically_equal(record, active))
    });
    let mut historical_revisions = Vec::new();
    let mut superseded_records = Vec::new();
    for stale in active_records {
        // A new version with the id of an active one replaces that row, so the id keeps one row.
        if unchanged_record_ids.contains(&stale.id)
            || records.iter().any(|record| record.id == stale.id)
        {
            continue;
        }
        let stale_from = state_record_start_ms(&stale);
        let set_holds = set_keys.contains(&stale.state_key);
        // The version stops at the earliest of a new version inside it, the point it empties, and
        // its start when it is replaced. A projection without a valid time that writes no version
        // in its place also replaces it.
        let whole_timeline_drops_it = incoming_boundary.is_none() && stale.valid_to_ms.is_none();
        let Some(boundary) = stale_boundary(&stale, records, incoming_boundary, set_holds)
            .into_iter()
            .chain(emptied_sets.get(&stale.id).copied())
            .chain(replaced_ids.contains(&stale.id).then_some(stale_from))
            .min()
            .or(whole_timeline_drops_it.then_some(stale_from))
        else {
            continue;
        };
        if stale_from < boundary {
            historical_revisions.push(historical_revision(&stale, boundary, write));
        }
        let mut superseded = stale;
        superseded.status = MemoryStatus::Superseded;
        superseded.projected_at_ms = write.time_ms;
        superseded.superseded_at_ms = Some(write.time_ms);
        superseded_records.push(superseded);
    }
    (historical_revisions, superseded_records)
}

pub(super) fn state_record_start_ms(record: &StateRecord) -> i64 {
    record.valid_from_ms.unwrap_or(record.observed_at_ms)
}

/// Ends a new version where the next later active version that competes with it begins, or where
/// the new version empties. A set version emptied from its own start never holds, so it bounds
/// nothing.
fn close_before_next_active(
    record: &mut StateRecord,
    active_records: &[StateRecord],
    emptied_sets: &BTreeMap<MemoryId, i64>,
) {
    let record_from = state_record_start_ms(record);
    let next_boundary = active_records
        .iter()
        .filter(|active| compete_for_validity(active, record))
        .filter(|active| {
            emptied_sets
                .get(&active.id)
                .is_none_or(|emptied_at| *emptied_at > state_record_start_ms(active))
        })
        .map(state_record_start_ms)
        .filter(|active_from| *active_from > record_from)
        .chain(emptied_sets.get(&record.id).copied())
        .min();
    if let Some(next_boundary) = next_boundary {
        record.valid_to_ms = Some(
            record
                .valid_to_ms
                .map_or(next_boundary, |to| to.min(next_boundary)),
        );
    }
}

/// Where a stale active version stops holding: the earliest competing new version inside its
/// interval, else the incoming boundary when that falls inside it. `set_holds` says that the new
/// versions keep the stale version's set.
fn stale_boundary(
    stale: &StateRecord,
    records: &[StateRecord],
    incoming_boundary: Option<i64>,
    set_holds: bool,
) -> Option<i64> {
    let stale_from = state_record_start_ms(stale);
    let inside = |boundary: &i64| {
        *boundary >= stale_from && stale.valid_to_ms.is_none_or(|to| *boundary < to)
    };
    // A set version starts where a member leaves, and that member's tombstone holds beside it
    // while the set holds after that start.
    let set_holds = set_holds || incoming_boundary.is_some_and(|at| at > stale_from);
    let tombstone_of_leaving_member = |record: &StateRecord| {
        set_holds
            && stale.state_kind == StateRecordKind::Set
            && record.state_kind == StateRecordKind::Tombstone
            && state_record_start_ms(record) == stale_from
    };
    records
        .iter()
        .filter(|record| {
            compete_for_validity(record, stale) && !tombstone_of_leaving_member(record)
        })
        .map(state_record_start_ms)
        .filter(inside)
        .min()
        .or_else(|| incoming_boundary.filter(inside))
}

/// The stale version's part before `boundary`, kept as an active historical version.
pub(super) fn historical_revision(
    stale: &StateRecord,
    boundary: i64,
    write: ProjectionWrite<'_>,
) -> StateRecord {
    let mut revision = stale.clone();
    revision.status = MemoryStatus::Active;
    revision.valid_to_ms = Some(boundary);
    revision.projected_at_ms = write.time_ms;
    revision.recorded_at_ms = write.time_ms;
    revision.superseded_at_ms = None;
    revision.id = versioned_projection_id(
        &revision.state_key,
        write.key,
        &[
            revision.state_kind.as_str(),
            revision.object_value.as_deref().unwrap_or_default(),
            &boundary.to_string(),
            &revision.claim_ids.join("\u{0}"),
        ],
    );
    revision
}

fn cardinality_transition_replaces(record: &StateRecord, active: &StateRecord) -> bool {
    if active.slot_id != record.slot_id || active.slot_facet != record.slot_facet {
        return false;
    }
    let promoted_to_set = active.state_kind == StateRecordKind::Current
        && record.state_kind == StateRecordKind::Set
        && !active.claim_ids.is_empty()
        && active
            .claim_ids
            .iter()
            .all(|id| record.claim_ids.contains(id));
    let demoted_from_set = active.state_kind == StateRecordKind::Set
        && record.state_kind == StateRecordKind::Current
        && !record.claim_ids.is_empty()
        && record
            .claim_ids
            .iter()
            .all(|id| active.claim_ids.contains(id));
    promoted_to_set || demoted_from_set
}

/// Two versions that never hold at one time: versions of one state, or two values of one surface
/// facet of a slot family. As in projection, a set holds beside the other states of its facet.
fn exclusive_versions(left: &StateRecord, right: &StateRecord) -> bool {
    left.slot_id == right.slot_id
        && left.slot_facet == right.slot_facet
        && (left.state_key == right.state_key
            || (left.state_kind != StateRecordKind::Set
                && right.state_kind != StateRecordKind::Set))
}

/// A later version ends an earlier one when the two are exclusive, and a tombstone or an
/// unsupported state also ends a set of its facet, unless it ends a member of another set kind.
fn compete_for_validity(left: &StateRecord, right: &StateRecord) -> bool {
    let ends_set = |set: &StateRecord, other: &StateRecord| {
        set.state_kind == StateRecordKind::Set
            && matches!(
                other.state_kind,
                StateRecordKind::Tombstone
                    | StateRecordKind::Unsupported
                    | StateRecordKind::Derived
            )
            && set.slot_id == other.slot_id
            && set.slot_facet == other.slot_facet
            && (!other.is_set_valued()
                || set_claim_kind_key(other.claim_kind) == set_claim_kind_key(set.claim_kind)
                || (matches!(
                    other.state_kind,
                    StateRecordKind::Tombstone | StateRecordKind::Unsupported
                ) && state_record_start_ms(set) > state_record_start_ms(other)))
    };
    exclusive_versions(left, right) || ends_set(left, right) || ends_set(right, left)
}

pub(super) fn reconcile_dependency_trace_intervals(
    records: &mut [DependencyTraceRecord],
    active_records: Vec<DependencyTraceRecord>,
    active_claim_ids: &BTreeSet<MemoryId>,
    write: ProjectionWrite<'_>,
    incoming_boundary: Option<i64>,
) -> (Vec<DependencyTraceRecord>, Vec<DependencyTraceRecord>) {
    for record in records.iter_mut() {
        let record_from = record.valid_from_ms.unwrap_or(record.observed_at_ms);
        if let Some(next_boundary) = active_records
            .iter()
            .filter(|active| active.target_slot_id == record.target_slot_id)
            .map(|active| active.valid_from_ms.unwrap_or(active.observed_at_ms))
            .filter(|active_from| *active_from > record_from)
            .min()
        {
            record.valid_to_ms = Some(
                record
                    .valid_to_ms
                    .map_or(next_boundary, |to| to.min(next_boundary)),
            );
        }
    }

    let mut historical_revisions = Vec::new();
    let mut superseded_records = Vec::new();
    for stale in active_records {
        if active_claim_ids.contains(&stale.derived_claim_id)
            && !records
                .iter()
                .any(|record| record.trace_key == stale.trace_key)
        {
            continue;
        }
        let stale_from = stale.valid_from_ms.unwrap_or(stale.observed_at_ms);
        let boundary = records
            .iter()
            .filter(|record| record.target_slot_id == stale.target_slot_id)
            .map(|record| record.valid_from_ms.unwrap_or(record.observed_at_ms))
            .filter(|boundary| {
                *boundary >= stale_from && stale.valid_to_ms.is_none_or(|to| *boundary < to)
            })
            .min()
            .or_else(|| {
                incoming_boundary.filter(|boundary| {
                    *boundary >= stale_from && stale.valid_to_ms.is_none_or(|to| *boundary < to)
                })
            });
        let Some(boundary) = boundary else {
            continue;
        };
        if stale_from < boundary {
            historical_revisions.push(historical_trace_revision(&stale, boundary, write));
        }
        let mut superseded = stale;
        superseded.status = MemoryStatus::Superseded;
        superseded.projected_at_ms = write.time_ms;
        superseded.superseded_at_ms = Some(write.time_ms);
        superseded_records.push(superseded);
    }
    (historical_revisions, superseded_records)
}

/// The stale trace's part before `boundary`, kept as an active historical version.
pub(super) fn historical_trace_revision(
    stale: &DependencyTraceRecord,
    boundary: i64,
    write: ProjectionWrite<'_>,
) -> DependencyTraceRecord {
    let mut revision = stale.clone();
    revision.status = MemoryStatus::Active;
    revision.valid_to_ms = Some(boundary);
    revision.projected_at_ms = write.time_ms;
    revision.recorded_at_ms = write.time_ms;
    revision.superseded_at_ms = None;
    revision.id = versioned_projection_id(
        &revision.trace_key,
        write.key,
        &[
            &revision.rule_id,
            &revision.derived_claim_id,
            &boundary.to_string(),
        ],
    );
    revision
}
