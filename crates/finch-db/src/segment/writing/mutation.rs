use super::*;

impl WritingSegment {
    pub fn insert(&mut self, doc_id: u64, mut doc: Doc) -> ZResult<()> {
        doc.doc_id = doc_id;

        // WAL idempotency: if the same doc_id is replayed, make
        // the insert effectively idempotent by removing prior index entries.
        let old_doc: Option<Doc> = {
            let pos_guard = self.doc_positions.read();
            match pos_guard.get(&doc_id).copied() {
                None => None,
                Some(pos) => {
                    let docs_guard = self.docs.read();
                    docs_guard.get(pos).map(|(_, d)| d.clone())
                }
            }
        };

        if let Some(old) = &old_doc {
            for (field_name, idx) in &self.invert_indexes {
                match old.fields.get(field_name) {
                    Some(v) if !v.is_null() => {
                        let _ = idx.delete(old.doc_id, v);
                        let _ = idx.delete_nonnull_marker(old.doc_id);
                    }
                    _ => {
                        let _ = idx.delete_null_marker(old.doc_id);
                    }
                }
            }
        }

        self.forward_store.insert(doc_id, &doc)?;

        // Update invert indexes
        for (field_name, idx) in &self.invert_indexes {
            match doc.fields.get(field_name) {
                Some(val) if !val.is_null() => {
                    idx.insert_nonnull_marker(doc_id)?;
                    idx.insert(doc_id, val)?;
                }
                _ => {
                    idx.insert_null_marker(doc_id)?;
                }
            };
        }

        // Update in-memory vector indexes (writing segment uses flat vector stores).
        for (field, idx) in self.dense_indexes.iter_mut() {
            if let Some(v) = doc.get_vec_f32(field) {
                let _ = idx.add(doc_id, v);
            }
        }
        for (field, idx) in self.binary32_indexes.iter_mut() {
            if let Some(v) = doc.get_vec_u32(field) {
                let _ = idx.add(doc_id, v);
            }
        }
        for (field, idx) in self.binary64_indexes.iter_mut() {
            if let Some(v) = doc.get_vec_u64(field) {
                let _ = idx.add(doc_id, v);
            }
        }
        for (field, idx) in self.sparse_indexes.iter_mut() {
            if let Some((indices, values)) = doc.get_sparse_f32(field) {
                let sv = SparseVector::new(indices.to_vec(), values.to_vec());
                let _ = idx.add(doc_id, &sv);
            }
        }

        // Track range
        self.min_doc_id.fetch_min(doc_id, Ordering::Relaxed);
        self.max_doc_id.fetch_max(doc_id, Ordering::Relaxed);

        // Replace existing entry (upsert/update) rather than appending a duplicate
        let mut docs = self.docs.write();
        let mut pos_map = self.doc_positions.write();
        if let Some(pos) = pos_map.get(&doc_id).copied() {
            if let Some(slot) = docs.get_mut(pos) {
                *slot = (doc_id, doc);
            } else {
                // Map out of sync (shouldn't happen); fallback to append.
                pos_map.insert(doc_id, docs.len());
                docs.push((doc_id, doc));
            }
            // doc_count unchanged — same doc replaced
        } else {
            self.doc_count.fetch_add(1, Ordering::Relaxed);
            pos_map.insert(doc_id, docs.len());
            docs.push((doc_id, doc));
        }
        Ok(())
    }

    pub fn upsert(&mut self, doc_id: u64, doc: Doc, old_doc: Option<Doc>) -> ZResult<()> {
        // Remove old invert index entries
        if let Some(old) = old_doc {
            for (field_name, idx) in &self.invert_indexes {
                match old.fields.get(field_name) {
                    Some(val) if !val.is_null() => {
                        let _ = idx.delete(old.doc_id, val);
                        let _ = idx.delete_nonnull_marker(old.doc_id);
                    }
                    _ => {
                        let _ = idx.delete_null_marker(old.doc_id);
                    }
                }
            }

            // Remove old vector entries (writing segment keeps flat vector stores in memory).
            for idx in self.dense_indexes.values_mut() {
                idx.remove(doc_id);
            }
            for idx in self.binary32_indexes.values_mut() {
                idx.remove(doc_id);
            }
            for idx in self.binary64_indexes.values_mut() {
                idx.remove(doc_id);
            }
            for idx in self.sparse_indexes.values_mut() {
                idx.remove(doc_id);
            }
        }
        self.insert(doc_id, doc)
    }

    pub fn update(&mut self, doc_id: u64, old_doc: Doc, new_doc: Doc) -> ZResult<()> {
        self.upsert(doc_id, new_doc, Some(old_doc))
    }

    pub fn doc_count(&self) -> u64 {
        self.doc_count.load(Ordering::Relaxed)
    }

    /// Scan docs in writing segment that match filter
    pub fn scan_filter(
        &self,
        filter: &FilterExpr,
        deleted: &roaring::RoaringTreemap,
    ) -> Vec<(u64, Arc<Doc>)> {
        let row_id_base = self.min_doc_id.load(Ordering::Relaxed);
        self.docs
            .read()
            .iter()
            .filter_map(|(doc_id, doc)| {
                if deleted.contains(*doc_id) {
                    return None;
                }
                let row_id = Some(doc_id.saturating_sub(row_id_base));
                if DocFilterEvaluator::passes(filter, doc, Some(deleted), row_id) {
                    Some((*doc_id, Arc::new(doc.clone())))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Scan doc_ids in the writing segment that match `filter` (or all docs if `filter` is None),
    /// returning at most `limit` doc_ids in doc_id order.
    pub fn scan_filter_ids_limit(
        &self,
        filter: Option<&FilterExpr>,
        deleted: &roaring::RoaringTreemap,
        limit: usize,
    ) -> Vec<u64> {
        if limit == 0 {
            return Vec::new();
        }

        let Some(expr) = filter else {
            let mut out: Vec<u64> = Vec::new();
            let docs = self.docs.read();
            for (doc_id, _) in docs.iter() {
                if deleted.contains(*doc_id) {
                    continue;
                }
                out.push(*doc_id);
                if out.len() >= limit {
                    break;
                }
            }
            return out;
        };

        let plan = self
            .invert_prefilter_plan(expr)
            .unwrap_or_else(|_| InvertPrefilterPlan::none());
        let allowlist = plan.allowlist;
        let exact = plan.exact;
        let needs_eval = !exact;
        let row_id_base = self.min_doc_id.load(Ordering::Relaxed);

        let docs_guard = self.docs.read();
        let pos_guard = self.doc_positions.read();

        let mut out: Vec<u64> = Vec::new();

        if let Some(al) = allowlist.as_ref() {
            for doc_id in al.iter() {
                if deleted.contains(doc_id) {
                    continue;
                }
                if !needs_eval {
                    out.push(doc_id);
                    if out.len() >= limit {
                        break;
                    }
                    continue;
                }
                let Some(pos) = pos_guard.get(&doc_id).copied() else {
                    continue;
                };
                let Some((_, doc)) = docs_guard.get(pos) else {
                    continue;
                };
                let row_id = Some(doc_id.saturating_sub(row_id_base));
                if DocFilterEvaluator::passes(expr, doc, Some(deleted), row_id) {
                    out.push(doc_id);
                    if out.len() >= limit {
                        break;
                    }
                }
            }
            return out;
        }

        // No allowlist — fall back to full scan.
        for (doc_id, doc) in docs_guard.iter() {
            if deleted.contains(*doc_id) {
                continue;
            }
            let row_id = Some(doc_id.saturating_sub(row_id_base));
            if DocFilterEvaluator::passes(expr, doc, Some(deleted), row_id) {
                out.push(*doc_id);
                if out.len() >= limit {
                    break;
                }
            }
        }

        out
    }

    /// Get a doc by doc_id
    pub fn get_doc(&self, doc_id: u64) -> Option<Doc> {
        let pos = self.doc_positions.read().get(&doc_id).copied()?;
        self.docs.read().get(pos).map(|(_, doc)| doc.clone())
    }

    /// All (doc_id, doc) pairs for vector index building
    pub fn all_docs(&self) -> Vec<(u64, Doc)> {
        self.docs.read().clone()
    }

    /// Direct access to flat dense vectors for a field, avoiding the all_docs() clone.
    /// Returns (keys, flat_vectors, dim) or None if the field has no dense index.
    pub fn dense_vectors(&self, field: &str) -> Option<(&[u64], &[f32], usize)> {
        let idx = self.dense_indexes.get(field)?;
        if idx.keys.is_empty() {
            return None;
        }
        Some((&idx.keys, &idx.vectors, idx.dim))
    }
}
