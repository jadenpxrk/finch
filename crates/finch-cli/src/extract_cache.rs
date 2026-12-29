use finch_memory::{
    canonical_slot_part, lexical_terms, ClaimRecord, MemoryId, MemoryScope, MemoryStore,
    SlotCardinality, StateMutationResult, StateRecord, StateRecordKind,
};
use finch_types::ZResult;
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

const MAX_CONTEXT_SLOTS: usize = 50;

fn state_rank_key(state: &StateRecord) -> (bool, i64, Reverse<&str>, Reverse<&str>) {
    (
        state.valid_to_ms.is_none(),
        state.observed_at_ms,
        Reverse(state.state_kind.as_str()),
        Reverse(state.state_text.as_str()),
    )
}

struct CachedSlot {
    subject: String,
    predicate: String,
    terms: BTreeSet<String>,
    state_kind: StateRecordKind,
    state_text: String,
    cardinality: Option<SlotCardinality>,
}

#[derive(Default)]
pub(crate) struct ExtractSlotCache {
    slot_episodes: BTreeMap<MemoryId, BTreeSet<Option<String>>>,
    doc_slots: BTreeMap<String, BTreeSet<MemoryId>>,
    key_times: BTreeMap<(String, String), BTreeMap<Option<String>, i64>>,
    doc_keys: BTreeMap<String, BTreeSet<(String, String)>>,
    slots: BTreeMap<MemoryId, CachedSlot>,
    term_slots: BTreeMap<String, BTreeSet<MemoryId>>,
}

impl ExtractSlotCache {
    pub(crate) fn load(store: Option<&MemoryStore>, scope: &MemoryScope) -> ZResult<Self> {
        let Some(store) = store else {
            return Ok(Self::default());
        };
        let mut cache = Self::default();
        for claim in store.scan_claims(scope, usize::MAX, None)? {
            if claim.scope == *scope {
                cache.record_claim(&claim);
            }
        }
        for ctx in store.canonical_slot_binding_contexts(scope, usize::MAX, None)? {
            let Some(latest) = ctx.temporal_state.first() else {
                continue;
            };
            let terms: BTreeSet<String> =
                lexical_terms(&format!("{} {}", ctx.subject, ctx.predicate))
                    .into_iter()
                    .collect();
            cache.upsert_slot(
                ctx.slot_id,
                CachedSlot {
                    subject: ctx.subject,
                    predicate: ctx.predicate,
                    terms,
                    state_kind: latest.state_kind,
                    state_text: latest.state_text.clone(),
                    cardinality: ctx.cardinality,
                },
            );
        }
        Ok(cache)
    }

    fn upsert_slot(&mut self, slot_id: MemoryId, slot: CachedSlot) {
        if let Some(old) = self.slots.get(&slot_id) {
            for term in &old.terms {
                if let Some(ids) = self.term_slots.get_mut(term) {
                    ids.remove(&slot_id);
                    if ids.is_empty() {
                        self.term_slots.remove(term);
                    }
                }
            }
        }
        for term in &slot.terms {
            self.term_slots
                .entry(term.clone())
                .or_default()
                .insert(slot_id.clone());
        }
        self.slots.insert(slot_id, slot);
    }

    fn remove_slot(&mut self, slot_id: &str) {
        if let Some(old) = self.slots.remove(slot_id) {
            for term in &old.terms {
                if let Some(ids) = self.term_slots.get_mut(term) {
                    ids.remove(slot_id);
                    if ids.is_empty() {
                        self.term_slots.remove(term);
                    }
                }
            }
        }
    }

    fn record_claim(&mut self, claim: &ClaimRecord) {
        let ep = (claim.source_episode_ids.len() == 1).then(|| claim.source_episode_ids[0].clone());
        if let Some(slot_id) = claim.slot_id.as_ref() {
            self.slot_episodes
                .entry(slot_id.clone())
                .or_default()
                .insert(ep.clone());
            if let Some(doc_id) = ep.as_ref() {
                self.doc_slots
                    .entry(doc_id.clone())
                    .or_default()
                    .insert(slot_id.clone());
            }
        }
        if let (Some(s), Some(p)) = (claim.subject.as_deref(), claim.predicate.as_deref()) {
            let key = (canonical_slot_part(s), canonical_slot_part(p));
            let ts = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
            if let Some(doc_id) = ep.as_ref() {
                self.doc_keys
                    .entry(doc_id.clone())
                    .or_default()
                    .insert(key.clone());
            }
            self.key_times
                .entry(key)
                .or_default()
                .entry(ep)
                .and_modify(|prev| *prev = (*prev).min(ts))
                .or_insert(ts);
        }
    }

    pub(crate) fn earliest_for_key_excluding(
        &self,
        key: &(String, String),
        doc_id: &str,
    ) -> Option<i64> {
        self.key_times
            .get(key)?
            .iter()
            .filter_map(|(ep, &ts)| (ep.as_deref() != Some(doc_id)).then_some(ts))
            .min()
    }

    fn is_candidate_slot(&self, slot_id: &str, slot: &CachedSlot, doc_id: &str) -> bool {
        !matches!(slot.state_kind, StateRecordKind::Tombstone)
            && self
                .slot_episodes
                .get(slot_id)
                .is_some_and(|eps| eps.iter().any(|ep| ep.as_deref() != Some(doc_id)))
    }

    pub(crate) fn relevant_slots(&self, doc_text: &str, doc_id: &str) -> Vec<Value> {
        if self.slots.is_empty() {
            return Vec::new();
        }
        let doc_terms: BTreeSet<String> = lexical_terms(doc_text).into_iter().collect();
        let mut hit_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for term in &doc_terms {
            if let Some(slot_ids) = self.term_slots.get(term) {
                for slot_id in slot_ids {
                    *hit_counts.entry(slot_id.as_str()).or_insert(0) += 1;
                }
            }
        }
        let mut ranked: Vec<(usize, &str, &CachedSlot)> = Vec::new();
        if self.slots.len() <= MAX_CONTEXT_SLOTS {
            for (slot_id, slot) in &self.slots {
                if self.is_candidate_slot(slot_id, slot, doc_id) {
                    let hits = hit_counts.get(slot_id.as_str()).copied().unwrap_or(0);
                    ranked.push((hits, slot_id.as_str(), slot));
                }
            }
        } else {
            for (slot_id, hits) in hit_counts {
                if let Some(slot) = self.slots.get(slot_id) {
                    if self.is_candidate_slot(slot_id, slot, doc_id) {
                        ranked.push((hits, slot_id, slot));
                    }
                }
            }
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        ranked
            .into_iter()
            .take(MAX_CONTEXT_SLOTS)
            .map(|(_, slot_id, slot)| {
                let current = if matches!(slot.state_kind, StateRecordKind::Unsupported) {
                    "[stale]"
                } else {
                    slot.state_text.as_str()
                };
                json!({
                    "slot_id": slot_id,
                    "subject": slot.subject,
                    "predicate": slot.predicate,
                    "current": current,
                    "multi": matches!(slot.cardinality, Some(SlotCardinality::Multi)),
                })
            })
            .collect()
    }

    pub(crate) fn apply_doc_result(
        &mut self,
        scope: &MemoryScope,
        doc_id: &str,
        result: Option<&StateMutationResult>,
    ) {
        let doc_key = Some(doc_id.to_string());
        if let Some(old_slots) = self.doc_slots.remove(doc_id) {
            for slot_id in old_slots {
                let empty = self.slot_episodes.get_mut(&slot_id).is_some_and(|eps| {
                    eps.remove(&doc_key);
                    eps.is_empty()
                });
                if empty {
                    self.slot_episodes.remove(&slot_id);
                    self.remove_slot(&slot_id);
                }
            }
        }
        if let Some(old_keys) = self.doc_keys.remove(doc_id) {
            for key in old_keys {
                let empty = self.key_times.get_mut(&key).is_some_and(|by_ep| {
                    by_ep.remove(&doc_key);
                    by_ep.is_empty()
                });
                if empty {
                    self.key_times.remove(&key);
                }
            }
        }
        let Some(result) = result else {
            return;
        };
        for claim in result.claims.iter().chain(&result.derived_claims) {
            if claim.scope == *scope {
                self.record_claim(claim);
            }
        }
        let mut latest_by_slot: BTreeMap<&str, &StateRecord> = BTreeMap::new();
        for state in &result.state_records {
            if state.scope != *scope {
                continue;
            }
            let Some(slot_id) = state.slot_id.as_deref() else {
                continue;
            };
            latest_by_slot
                .entry(slot_id)
                .and_modify(|cur| {
                    if state_rank_key(state) > state_rank_key(cur) {
                        *cur = state;
                    }
                })
                .or_insert(state);
        }
        for (slot_id, state) in latest_by_slot {
            let prev = self.slots.get(slot_id);
            let subject = state
                .subject
                .clone()
                .or_else(|| prev.map(|p| p.subject.clone()))
                .unwrap_or_default();
            let predicate = state
                .predicate
                .clone()
                .or_else(|| prev.map(|p| p.predicate.clone()))
                .unwrap_or_default();
            let terms = lexical_terms(&format!("{subject} {predicate}"))
                .into_iter()
                .collect();
            let cardinality = state.cardinality.or_else(|| {
                matches!(state.state_kind, StateRecordKind::Set).then_some(SlotCardinality::Multi)
            });
            self.upsert_slot(
                slot_id.to_string(),
                CachedSlot {
                    subject,
                    predicate,
                    terms,
                    state_kind: state.state_kind,
                    state_text: state.state_text.clone(),
                    cardinality,
                },
            );
        }
    }
}
