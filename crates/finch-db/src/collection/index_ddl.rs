use std::path::PathBuf;
use std::sync::Arc;

use finch_types::{CreateIndexOptions, IndexParams, Status, ZResult};
use rayon::prelude::*;

use crate::collection_files::effective_index_enable_mmap;
use crate::index::IndexBuilder;
use crate::segment::persisted::PersistedSegment;

use super::Collection;

impl Collection {
    /// Internal index-build helper; caller must already hold `write_lock`.
    pub(super) fn create_index_locked(
        &self,
        field: &str,
        params: IndexParams,
        concurrency: Option<usize>,
    ) -> ZResult<()> {
        let is_invert = matches!(params, IndexParams::Invert(_));
        let index_enable_mmap = effective_index_enable_mmap(&self.options)?;
        self.flush_writing_segment_locked()?;

        let segs = self.persisted_segments.read().clone();
        let maybe_pool = Self::build_thread_pool(concurrency)?;
        let pool = maybe_pool
            .as_ref()
            .unwrap_or_else(|| crate::config::optimize_pool());

        match &params {
            IndexParams::Invert(inv_params) => {
                let version = self.cur_version();
                let field_schema = version
                    .schema
                    .get_field(field)
                    .ok_or_else(|| Status::not_found(format!("column {} not found", field)))?;

                let jobs: Vec<(Arc<PersistedSegment>, PathBuf)> = segs
                    .iter()
                    .map(|seg| {
                        let seg_path = self.path.join(format!("seg_{}", seg.id));
                        let idx_path = seg_path.join(format!("{}_invert", field));
                        (seg.clone(), idx_path)
                    })
                    .collect();

                let built: Vec<ZResult<()>> = pool.install(|| {
                    jobs.par_iter()
                        .map(|(seg, idx_path)| {
                            // Rebuild from scratch (create_index is only called when needed
                            // or when rebuild=true).
                            seg.invert_indexes.write().remove(field);
                            let _ = std::fs::remove_dir_all(idx_path);
                            let idx = crate::invert::InvertIndex::open(
                                idx_path,
                                field.to_string(),
                                field_schema.data_type,
                                inv_params.clone(),
                            )?;

                            let doc_ids = seg.forward_store.read().all_doc_ids();
                            let docs = seg.fetch_docs(&doc_ids)?;
                            for (doc_id, maybe_doc) in doc_ids.into_iter().zip(docs.into_iter()) {
                                let Some(doc) = maybe_doc else {
                                    continue;
                                };
                                match doc.fields.get(field) {
                                    Some(val) if !val.is_null() => {
                                        idx.insert_nonnull_marker(doc_id)?;
                                        idx.insert(doc_id, val)?;
                                    }
                                    _ => {
                                        idx.insert_null_marker(doc_id)?;
                                    }
                                }
                            }

                            // Flush Durability::None writes before reopening read-only.
                            idx.sync()?;
                            // Ensure the writer handle is dropped before reopening
                            // (redb file lock is per-Database instance).
                            drop(idx);

                            // Swap a read-only handle into the segment.
                            let ro = crate::invert::InvertIndex::open_read_only(
                                idx_path,
                                field.to_string(),
                                field_schema.data_type,
                                inv_params.clone(),
                            )?;
                            seg.invert_indexes
                                .write()
                                .insert(field.to_string(), Arc::new(ro));
                            Ok(())
                        })
                        .collect()
                });
                for r in built {
                    r?;
                }
            }
            _ => {
                let build_results: Vec<ZResult<Option<crate::segment::persisted::VectorIndex>>> =
                    pool.install(|| {
                        segs.par_iter()
                            .map(|seg| {
                                let index_path =
                                    self.path.join(format!("seg_{}/idx_{}", seg.id, field));
                                IndexBuilder::build_from_persisted(
                                    seg,
                                    field,
                                    &params,
                                    &index_path,
                                )?;
                                Ok(IndexBuilder::load_index(
                                    field,
                                    &params,
                                    &index_path,
                                    index_enable_mmap,
                                )
                                .ok())
                            })
                            .collect()
                    });
                for (seg, built) in segs.iter().zip(build_results.into_iter()) {
                    if let Some(idx) = built? {
                        seg.add_vector_index(field.to_string(), idx);
                    }
                }
            }
        }
        drop(segs);

        let version = self.cur_version();
        let mut new_schema = version.schema.clone();
        if let Some(f) = new_schema.get_field_mut(field) {
            f.index_params = Some(params);
        }
        let mut new_version = (*version).clone();
        new_version.schema = new_schema;
        if !is_invert {
            for seg in &mut new_version.persisted_segments {
                if !seg.indexed_vector_fields.contains(&field.to_string()) {
                    seg.indexed_vector_fields.push(field.to_string());
                }
            }
        }
        self.version_manager.flush(&new_version)?;

        // Ensure the active writing segment uses the updated schema.
        // For vector index-param changes, avoid re-opening redb-backed invert
        // indexes (can conflict with existing handles) and only refresh the
        // in-memory vector stores.
        if is_invert {
            self.refresh_writing_segment_schema_locked(&new_version.schema)?;
        } else {
            self.writing_segment
                .write()
                .apply_schema_update(new_version.schema.clone())?;
        }
        Ok(())
    }

    /// Build a vector index for an existing field (across all persisted segments)
    pub fn create_index(
        &self,
        field: &str,
        params: IndexParams,
        options: CreateIndexOptions,
    ) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        let existing_field = version
            .schema
            .get_field(field)
            .ok_or_else(|| Status::not_found(format!("column {} not found in schema", field)))?;

        // Skip rebuild if already indexed and caller did not request it.
        if !options.rebuild && existing_field.index_params.is_some() {
            return Ok(());
        }

        self.create_index_locked(field, params, options.concurrency)
    }

    /// Remove the vector index for a field.
    pub fn drop_index(&self, field: &str) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        let existing_field = version
            .schema
            .get_field(field)
            .ok_or_else(|| Status::not_found(format!("column {} not found in schema", field)))?;

        if existing_field.index_params.is_none() {
            return Ok(());
        }

        let is_invert = matches!(
            existing_field.index_params.as_ref(),
            Some(IndexParams::Invert(_))
        );

        // Flush writing segment so all data is in persisted segments.
        self.flush_writing_segment_locked()?;
        // IMPORTANT: refresh version after flush so we don't overwrite the
        // manifest with stale persisted-segment metadata.
        let version = self.cur_version();

        // Remove index files from each segment directory and from in-memory state.
        {
            let segs = self.persisted_segments.read();
            for seg in segs.iter() {
                if is_invert {
                    let idx_path = self.path.join(format!("seg_{}/{}_invert", seg.id, field));
                    seg.invert_indexes.write().remove(field);
                    let _ = std::fs::remove_dir_all(&idx_path);
                } else {
                    let idx_path = self.path.join(format!("seg_{}/idx_{}", seg.id, field));
                    let _ = std::fs::remove_dir_all(&idx_path);
                    seg.vector_indexes.write().remove(field);
                }
            }
        }

        // Clear index_params from schema and remove field from indexed lists.
        let mut new_schema = version.schema.clone();
        if let Some(f) = new_schema.get_field_mut(field) {
            f.index_params = None;
        }
        let mut new_version = (*version).clone();
        new_version.schema = new_schema;
        if !is_invert {
            for seg in &mut new_version.persisted_segments {
                seg.indexed_vector_fields.retain(|f| f != field);
            }
        }
        self.version_manager.flush(&new_version)?;

        // Ensure the active writing segment uses the updated schema.
        if is_invert {
            self.refresh_writing_segment_schema_locked(&new_version.schema)?;
        } else {
            self.writing_segment
                .write()
                .apply_schema_update(new_version.schema.clone())?;
        }

        // For invert, also remove the old redb directory after handles are closed.
        if is_invert {
            let writing_id = self.writing_segment.read().id;
            let writing_idx_path = self
                .path
                .join(format!("seg_{}/{}_invert", writing_id, field));
            let _ = std::fs::remove_dir_all(&writing_idx_path);
        }

        Ok(())
    }
}
