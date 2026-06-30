use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use finch_types::{IndexParams, OptimizeOptions, Status, ZResult, MAX_DOC_COUNT_PER_SEGMENT};
use rayon::prelude::*;

use super::{
    approx_doc_bytes, count_deleted_docs_in_segment, ensure_orphan_segment_dir_removed,
    make_writing_segment, Collection, COMPACT_DELETE_RATIO_THRESHOLD,
    HNSW_AUTO_MAX_DOCS_PER_SEGMENT,
};
use crate::collection_files::{
    effective_forward_file_format, effective_forward_store_open_options,
    effective_index_enable_mmap,
};
use crate::index::IndexBuilder;
use crate::segment::persisted::{PersistedSegment, VectorIndex};
use crate::segment::writing::WritingSegment;
use crate::segment::WrittenSegmentMeta;
use crate::version::PersistedSegmentVersion;

impl Collection {
    /// Compact persisted segments, removing deleted docs and rebuilding indexes.
    ///
    /// This is a streaming implementation: it does not materialize all docs in memory.
    pub fn optimize(&self, options: OptimizeOptions) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();

        // First flush writing segment
        self.flush_writing_segment_locked()?;

        let mut segs = self.persisted_segments.read().clone();
        if segs.is_empty() {
            return Ok(()); // Nothing to optimize
        }
        segs.sort_unstable_by_key(|s| s.id);

        let version = self.cur_version();
        let schema = version.schema.clone();
        let forward_opts = effective_forward_store_open_options(&self.options);
        let index_enable_mmap = effective_index_enable_mmap(&self.options)?;
        let delete_bitmap = self.delete_store.read().bitmap();
        let wants_target_split = options.target_segment_size.is_some_and(|v| v > 0);

        let indexed_field_params: Vec<(String, IndexParams)> = version
            .schema
            .indexed_vector_fields()
            .filter_map(|f| f.index_params.clone().map(|p| (f.name.clone(), p)))
            .collect();
        let has_dense_hnsw_index = indexed_field_params
            .iter()
            .any(|(_, params)| matches!(params, IndexParams::Hnsw(_)));
        let indexed_fields: Vec<String> = indexed_field_params
            .iter()
            .map(|(name, _)| name.clone())
            .collect();

        let needs_index_build = if indexed_fields.is_empty() {
            false
        } else {
            version.persisted_segments.iter().any(|segment| {
                indexed_fields
                    .iter()
                    .any(|field| !segment.indexed_vector_fields.iter().any(|x| x == field))
            })
        };

        let mut meta_by_id: HashMap<u32, PersistedSegmentVersion> = HashMap::new();
        for meta in &version.persisted_segments {
            meta_by_id.insert(meta.segment_id, meta.clone());
        }

        // Compute the delete ratio against the docs currently present in segments.
        // Tombstones for doc_ids that no longer exist (e.g. after rebuild compaction) must not
        // force optimize to rebuild again.
        let mut live_by_id: HashMap<u32, u64> = HashMap::new();
        let mut total_doc_count: u64 = 0;
        let mut total_live_count: u64 = 0;
        for seg in &segs {
            let meta = meta_by_id.get(&seg.id).ok_or_else(|| {
                Status::internal("optimize: missing segment meta for persisted segment")
            })?;
            total_doc_count = total_doc_count.saturating_add(meta.doc_count);
            let deleted = count_deleted_docs_in_segment(meta, seg, delete_bitmap.as_ref())?;
            let live = meta.doc_count.saturating_sub(deleted);
            total_live_count = total_live_count.saturating_add(live);
            live_by_id.insert(seg.id, live);
        }
        let deleted_in_segments = total_doc_count.saturating_sub(total_live_count);
        let has_deletes_in_segments = deleted_in_segments > 0;

        let rebuild = total_doc_count > 0
            && (total_live_count as f64)
                < (total_doc_count as f64) * (1.0 - COMPACT_DELETE_RATIO_THRESHOLD);
        let auto_hnsw_split = has_dense_hnsw_index
            && !wants_target_split
            && options.max_segments.is_none()
            && schema.max_doc_count_per_segment >= MAX_DOC_COUNT_PER_SEGMENT
            && total_live_count > HNSW_AUTO_MAX_DOCS_PER_SEGMENT;
        let wants_split = wants_target_split || auto_hnsw_split;

        // If the caller set a max_segments budget, skip if we're already within it and there is no work.
        if let Some(max) = options.max_segments {
            if segs.len() <= max && !has_deletes_in_segments && !wants_split && !needs_index_build {
                return Ok(());
            }
        }

        // Fast path: one segment and only missing indexes (no deletes/target split).
        if segs.len() == 1
            && !has_deletes_in_segments
            && !wants_split
            && needs_index_build
            && !rebuild
        {
            let seg = &segs[0];
            let seg_id = seg.id;
            let Some(seg_meta) = version
                .persisted_segments
                .iter()
                .find(|s| s.segment_id == seg_id)
            else {
                return Err(Status::internal(
                    "optimize: missing segment meta for persisted segment",
                ));
            };

            let mut built_fields: Vec<String> = seg_meta.indexed_vector_fields.clone();
            let mut prepared_indexes: Vec<(String, VectorIndex)> = Vec::new();
            for (field_name, params) in &indexed_field_params {
                if built_fields.iter().any(|x| x == field_name) {
                    continue;
                }
                let index_path = self.path.join(format!("seg_{}/idx_{}", seg_id, field_name));
                IndexBuilder::build_from_persisted(seg, field_name, params, &index_path)?;
                let idx =
                    IndexBuilder::load_index(field_name, params, &index_path, index_enable_mmap)?;
                prepared_indexes.push((field_name.clone(), idx));
                built_fields.push(field_name.clone());
            }
            built_fields.sort();
            built_fields.dedup();

            let mut new_version = (*version).clone();
            if let Some(meta) = new_version
                .persisted_segments
                .iter_mut()
                .find(|s| s.segment_id == seg_id)
            {
                meta.indexed_vector_fields = built_fields;
            }
            return self.commit_manifest_with_prepared(
                &new_version,
                prepared_indexes,
                |prepared_indexes| {
                    for (field_name, idx) in prepared_indexes {
                        seg.add_vector_index(field_name, idx);
                    }
                    Ok(())
                },
                |_| {},
            );
        }

        // If there's nothing to do, return.
        if segs.len() == 1 && !has_deletes_in_segments && !wants_split && !needs_index_build {
            return Ok(());
        }

        let maybe_pool = Self::build_thread_pool(options.concurrency)?;
        let pool = maybe_pool
            .as_ref()
            .unwrap_or_else(|| crate::config::optimize_pool());

        // Avoid reusing the currently-open writing segment id. Reusing it causes
        // redb invert-index lock conflicts during optimize.
        let active_writing_seg_id = self.writing_segment.read().id;
        let reserved_segment_ids: HashSet<u32> = version
            .persisted_segments
            .iter()
            .map(|s| s.segment_id)
            .chain(std::iter::once(active_writing_seg_id))
            .collect();
        let mut next_out_seg_id = version
            .next_segment_id
            .max(active_writing_seg_id.saturating_add(1));

        let max_docs_per_segment = if auto_hnsw_split {
            HNSW_AUTO_MAX_DOCS_PER_SEGMENT
        } else {
            schema.max_doc_count_per_segment.max(1)
        };
        let target_segment_size = options.target_segment_size.filter(|v| *v > 0);

        #[derive(Debug)]
        enum OptimizeTask {
            BuildIndexes {
                seg_id: u32,
            },
            Compact {
                input_ids: Vec<u32>,
                drop_deleted: bool,
            },
        }

        fn push_task_for_group(
            group: &[u32],
            rebuild: bool,
            wants_split: bool,
            indexed_fields: &[String],
            meta_by_id: &HashMap<u32, PersistedSegmentVersion>,
            tasks: &mut Vec<OptimizeTask>,
        ) -> ZResult<()> {
            if group.is_empty() {
                return Ok(());
            }

            if group.len() == 1 && !rebuild && !wants_split {
                let seg_id = group[0];
                if indexed_fields.is_empty() {
                    return Ok(());
                }
                let meta = meta_by_id.get(&seg_id).ok_or_else(|| {
                    Status::internal("optimize: missing segment meta for persisted segment")
                })?;
                let all_ready = indexed_fields
                    .iter()
                    .all(|field| meta.indexed_vector_fields.iter().any(|x| x == field));
                if !all_ready {
                    tasks.push(OptimizeTask::BuildIndexes { seg_id });
                }
                return Ok(());
            }

            tasks.push(OptimizeTask::Compact {
                input_ids: group.to_vec(),
                drop_deleted: rebuild,
            });
            Ok(())
        }

        // decide whether optimize should rebuild (drop deleted docs) based on delete ratio,
        // and otherwise only merge segments / build missing indexes.
        let mut tasks: Vec<OptimizeTask> = Vec::new();
        let mut cur_group: Vec<u32> = Vec::new();
        let mut cur_doc_count: u64 = 0;
        let mut cur_live_count: u64 = 0;

        for seg in &segs {
            let meta = meta_by_id.get(&seg.id).ok_or_else(|| {
                Status::internal("optimize: missing segment meta for persisted segment")
            })?;
            let seg_doc_count = meta.doc_count;
            let seg_live_count = *live_by_id.get(&seg.id).unwrap_or(&seg_doc_count);

            if !cur_group.is_empty() {
                let would_exceed = if rebuild {
                    cur_live_count.saturating_add(seg_live_count) > max_docs_per_segment
                } else {
                    cur_doc_count.saturating_add(seg_doc_count) > max_docs_per_segment
                };
                if would_exceed {
                    push_task_for_group(
                        &cur_group,
                        rebuild,
                        wants_split,
                        &indexed_fields,
                        &meta_by_id,
                        &mut tasks,
                    )?;
                    cur_group.clear();
                    cur_doc_count = 0;
                    cur_live_count = 0;
                }
            }

            cur_group.push(seg.id);
            cur_doc_count = cur_doc_count.saturating_add(seg_doc_count);
            cur_live_count = cur_live_count.saturating_add(seg_live_count);
        }

        push_task_for_group(
            &cur_group,
            rebuild,
            wants_split,
            &indexed_fields,
            &meta_by_id,
            &mut tasks,
        )?;

        if tasks.is_empty() {
            return Ok(());
        }

        // Helper: compact a group of input segments into one-or-more output segments, optionally dropping deletes.
        let compact_group = |start_seg_id: u32,
                             input_segs: &[Arc<PersistedSegment>],
                             drop_deleted: bool|
         -> ZResult<(
            Vec<Arc<PersistedSegment>>,
            Vec<PersistedSegmentVersion>,
            u32,
        )> {
            // Phase 1: stream through input segments and write new forward stores.
            let mut written: Vec<WrittenSegmentMeta> = Vec::new();
            let mut next_seg_id: u32 = start_seg_id;
            let mut writing: Option<WritingSegment> = None;

            let flush_writing = |writing: &mut WritingSegment,
                                 written: &mut Vec<WrittenSegmentMeta>|
             -> ZResult<()> {
                if writing.doc_count.load(Ordering::Relaxed) == 0 {
                    return Ok(());
                }
                let meta =
                    writing.dump(&self.path, effective_forward_file_format(&self.options))?;

                // Build vector indexes directly from the in-memory writing segment before we
                // drop it. This avoids a second full scan over the persisted forward store
                // during compaction.
                if !indexed_field_params.is_empty() {
                    let seg_dir = self.path.join(format!("seg_{}", meta.segment_id));
                    for (field_name, params) in &indexed_field_params {
                        let index_path = seg_dir.join(format!("idx_{}", field_name));
                        if !index_path.exists() {
                            let _ = IndexBuilder::build_from_writing(
                                writing,
                                field_name,
                                params,
                                &index_path,
                            );
                        }
                    }
                }

                written.push(meta);
                Ok(())
            };

            for seg in input_segs {
                let forward = seg.forward_store.read();
                forward.scan_rows(|doc_id, batch, row| {
                    if drop_deleted && delete_bitmap.contains(doc_id) {
                        return Ok(());
                    }

                    if writing.is_none() {
                        ensure_orphan_segment_dir_removed(
                            &self.path,
                            next_seg_id,
                            &reserved_segment_ids,
                        )?;
                        writing = Some(make_writing_segment(
                            next_seg_id,
                            &schema,
                            &self.path,
                            false,
                        )?);
                    }

                    let doc =
                        finch_storage::MmapForwardStore::extract_doc_from_batch(batch, row, doc_id);
                    let doc_bytes = approx_doc_bytes(&doc).max(1);

                    if let Some(cur) = writing.as_ref() {
                        let cur_docs = cur.doc_count.load(Ordering::Relaxed);
                        let cur_bytes = cur.forward_store.approx_bytes() as u64;
                        let would_exceed_docs = cur_docs >= max_docs_per_segment;
                        let would_exceed_bytes = target_segment_size.is_some_and(|target| {
                            cur_docs > 0 && cur_bytes.saturating_add(doc_bytes) > target
                        });
                        if would_exceed_docs || would_exceed_bytes {
                            let cur = writing.as_mut().unwrap();
                            flush_writing(cur, &mut written)?;
                            next_seg_id = next_seg_id.saturating_add(1);
                            ensure_orphan_segment_dir_removed(
                                &self.path,
                                next_seg_id,
                                &reserved_segment_ids,
                            )?;
                            writing = Some(make_writing_segment(
                                next_seg_id,
                                &schema,
                                &self.path,
                                false,
                            )?);
                        }
                    }

                    writing.as_mut().unwrap().insert(doc_id, doc)?;
                    Ok(())
                })?;
            }

            if let Some(mut cur) = writing.take() {
                flush_writing(&mut cur, &mut written)?;
                if cur.doc_count.load(Ordering::Relaxed) > 0 {
                    next_seg_id = next_seg_id.saturating_add(1);
                }
            }

            // Phase 2: open new persisted segments and build vector indexes.
            let build_one =
                |meta: WrittenSegmentMeta| -> ZResult<(Arc<PersistedSegment>, PersistedSegmentVersion)> {
                    let seg_id = meta.segment_id;
                    let seg = PersistedSegment::open_with_forward_store_options(&meta, forward_opts)?;

                    let mut built_fields: Vec<String> = Vec::new();
                    for (field_name, params) in &indexed_field_params {
                        let index_path = self
                            .path
                            .join(format!("seg_{}/idx_{}", seg_id, field_name));

                        // Prefer loading an index if it already exists (e.g. built from the
                        // in-memory writing segment during compaction). Fall back to building from
                        // persisted forward-store data for backward compatibility.
                        let idx = if index_path.exists() {
                            IndexBuilder::load_index(
                                field_name,
                                params,
                                &index_path,
                                index_enable_mmap,
                            )?
                        } else {
                            IndexBuilder::build_from_persisted(
                                &seg,
                                field_name,
                                params,
                                &index_path,
                            )?;
                            IndexBuilder::load_index(
                                field_name,
                                params,
                                &index_path,
                                index_enable_mmap,
                            )?
                        };
                        seg.add_vector_index(field_name.clone(), idx);
                        built_fields.push(field_name.clone());
                    }
                    built_fields.sort();
                    built_fields.dedup();

                    Ok((
                        Arc::new(seg),
                        PersistedSegmentVersion {
                            segment_id: seg_id,
                            min_doc_id: meta.min_doc_id,
                            max_doc_id: meta.max_doc_id,
                            doc_count: meta.doc_count,
                            indexed_vector_fields: built_fields,
                        },
                    ))
                };

            let built: Vec<ZResult<(Arc<PersistedSegment>, PersistedSegmentVersion)>> =
                if written.is_empty() {
                    Vec::new()
                } else {
                    pool.install(|| written.into_par_iter().map(build_one).collect())
                };

            let mut out_segs: Vec<Arc<PersistedSegment>> = Vec::new();
            let mut out_versions: Vec<PersistedSegmentVersion> = Vec::new();
            for item in built {
                let (seg, ver) = item?;
                out_segs.push(seg);
                out_versions.push(ver);
            }

            out_segs.sort_unstable_by_key(|s| s.id);
            out_versions.sort_unstable_by_key(|s| s.segment_id);
            Ok((out_segs, out_versions, next_seg_id))
        };

        let mut new_version = (*version).clone();
        new_version.writing_segment_id = Some(active_writing_seg_id);

        let mut seg_map: HashMap<u32, Arc<PersistedSegment>> =
            segs.iter().map(|s| (s.id, s.clone())).collect();
        let mut removed_seg_ids: Vec<u32> = Vec::new();
        let mut did_compact = false;

        for task in tasks {
            match task {
                OptimizeTask::BuildIndexes { seg_id } => {
                    let seg = seg_map.get(&seg_id).cloned().ok_or_else(|| {
                        Status::internal("optimize: missing persisted segment for index build")
                    })?;
                    let Some(seg_meta) = new_version
                        .persisted_segments
                        .iter()
                        .find(|s| s.segment_id == seg_id)
                    else {
                        return Err(Status::internal(
                            "optimize: missing segment meta for persisted segment",
                        ));
                    };

                    let mut built_fields: Vec<String> = seg_meta.indexed_vector_fields.clone();
                    for (field_name, params) in &indexed_field_params {
                        if built_fields.iter().any(|x| x == field_name) {
                            continue;
                        }
                        let index_path =
                            self.path.join(format!("seg_{}/idx_{}", seg_id, field_name));
                        IndexBuilder::build_from_persisted(&seg, field_name, params, &index_path)?;
                        let idx = IndexBuilder::load_index(
                            field_name,
                            params,
                            &index_path,
                            index_enable_mmap,
                        )?;
                        seg.add_vector_index(field_name.clone(), idx);
                        built_fields.push(field_name.clone());
                    }
                    built_fields.sort();
                    built_fields.dedup();

                    if let Some(meta) = new_version
                        .persisted_segments
                        .iter_mut()
                        .find(|s| s.segment_id == seg_id)
                    {
                        meta.indexed_vector_fields = built_fields;
                    }
                }
                OptimizeTask::Compact {
                    input_ids,
                    drop_deleted,
                } => {
                    let mut input_segs: Vec<Arc<PersistedSegment>> =
                        Vec::with_capacity(input_ids.len());
                    for id in &input_ids {
                        let seg = seg_map.get(id).cloned().ok_or_else(|| {
                            Status::internal("optimize: missing persisted segment for compaction")
                        })?;
                        input_segs.push(seg);
                    }
                    input_segs.sort_unstable_by_key(|s| s.id);

                    let (out_segs, out_versions, next_id) =
                        compact_group(next_out_seg_id, &input_segs, drop_deleted)?;
                    next_out_seg_id = next_id;
                    did_compact = true;

                    for id in &input_ids {
                        removed_seg_ids.push(*id);
                        seg_map.remove(id);
                    }
                    for seg in out_segs {
                        seg_map.insert(seg.id, seg);
                    }

                    new_version
                        .persisted_segments
                        .retain(|s| !input_ids.contains(&s.segment_id));
                    new_version.persisted_segments.extend(out_versions);
                }
            }
        }

        if did_compact {
            new_version.next_segment_id = next_out_seg_id;
        }
        new_version
            .persisted_segments
            .sort_unstable_by_key(|s| s.segment_id);

        self.commit_manifest_with_prepared(
            &new_version,
            (seg_map, did_compact, removed_seg_ids),
            |(seg_map, did_compact, mut removed_seg_ids)| {
                // Publish updated segment set to query paths.
                let mut new_segs: Vec<Arc<PersistedSegment>> = seg_map.into_values().collect();
                new_segs.sort_unstable_by_key(|s| s.id);
                *self.persisted_segments.write() = new_segs;

                // Remove old segment directories (best-effort) only after the manifest is committed.
                if did_compact {
                    removed_seg_ids.sort_unstable();
                    removed_seg_ids.dedup();
                    for seg_id in removed_seg_ids {
                        let _ = fs::remove_dir_all(self.path.join(format!("seg_{}", seg_id)));
                    }
                    let _ = fs::File::open(&self.path).and_then(|dir| dir.sync_all());
                }

                Ok(())
            },
            |_| {},
        )
    }
}
