//! Persisted (read-only, memory-mapped) segment

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use finch_types::{Doc, MetricType, Status, Value, ZResult, SYS_LOCAL_ROW_ID};
use parking_lot::Mutex;
use finch_storage::{ForwardStoreOpenOptions, MmapForwardStore};
use finch_core::algorithm::flat::{
    FlatBinary32Searcher, FlatBinary64Searcher, FlatSearcher, SegmentBytes,
    StorageReader as CoreStorageReader,
};
use finch_core::algorithm::flat_sparse::{FlatSparseSearcher, SparseVector};
use finch_core::algorithm::hnsw::HnswSearcher;
use finch_core::algorithm::hnsw_sparse::HnswSparseSearcher;
use finch_core::algorithm::ivf::IvfSearcher;
use finch_core::algorithm::DocFilter;
use crate::invert::InvertIndex;
use crate::sqlengine::parser::FilterExpr;
use crate::sqlengine::executor::DocFilterEvaluator;
use super::writing::WrittenSegmentMeta;

type RowIdFn = Arc<dyn Fn(u64) -> Option<u64> + Send + Sync>;

fn filter_expr_uses_local_row_id(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::AlwaysTrue | FilterExpr::AlwaysFalse => false,
        FilterExpr::And(a, b) | FilterExpr::Or(a, b) => {
            filter_expr_uses_local_row_id(a) || filter_expr_uses_local_row_id(b)
        }
        FilterExpr::Not(inner) => filter_expr_uses_local_row_id(inner),
        FilterExpr::Compare { field, .. }
        | FilterExpr::IsNull(field)
        | FilterExpr::IsNotNull(field)
        | FilterExpr::ArrayLengthCompare { field, .. }
        | FilterExpr::InList { field, .. }
        | FilterExpr::HasPrefix { field, .. }
        | FilterExpr::HasSuffix { field, .. }
        | FilterExpr::LikePattern { field, .. }
        | FilterExpr::ContainAll { field, .. }
        | FilterExpr::ContainAny { field, .. } => field == SYS_LOCAL_ROW_ID,
    }
}

/// A concrete vector index loaded from disk
pub enum VectorIndex {
    Flat(FlatSearcher),
    FlatBinary32(FlatBinary32Searcher),
    FlatBinary64(FlatBinary64Searcher),
    FlatSparse(FlatSparseSearcher),
    Hnsw(HnswSearcher),
    HnswSparse(HnswSparseSearcher),
    Ivf(IvfSearcher),
}

impl VectorIndex {
    pub fn search(
        &self,
        query: &[f32],
        topk: usize,
        ef_or_nprobe: Option<u32>,
        filter: Option<&dyn DocFilter>,
    ) -> ZResult<Vec<(u64, f32)>> {
        match self {
            VectorIndex::Flat(s) => s.search(query, topk, filter),
            VectorIndex::FlatBinary32(_) | VectorIndex::FlatBinary64(_) => {
                Err(Status::invalid_argument("use search_binary for binary flat indexes"))
            }
            VectorIndex::Hnsw(s) => {
                let ef = ef_or_nprobe.unwrap_or(s.default_ef as u32) as usize;
                s.search(query, topk, ef, filter)
            }
            VectorIndex::Ivf(s) => {
                // default nprobe is 10.
                let n_probe = ef_or_nprobe.unwrap_or(10) as usize;
                s.search(query, topk, n_probe, filter)
            }
            VectorIndex::FlatSparse(_) | VectorIndex::HnswSparse(_) => {
                Err(Status::invalid_argument("use search_sparse for sparse indexes"))
            }
        }
    }

    pub fn search_sparse(
        &self,
        query: &SparseVector,
        topk: usize,
        ef_or_nprobe: Option<u32>,
        filter: Option<&dyn DocFilter>,
    ) -> ZResult<Vec<(u64, f32)>> {
        match self {
            VectorIndex::FlatSparse(s) => s.search(query, topk, filter),
            VectorIndex::HnswSparse(s) => {
                // default ef_search is 300.
                let ef = ef_or_nprobe.unwrap_or(300) as usize;
                s.search(query, topk, ef, filter)
            }
            _ => Err(Status::invalid_argument("use search for dense indexes")),
        }
    }
}

/// File-backed StorageReader wrapping a directory of segment files
pub struct FileStorageReader {
    base_path: PathBuf,
    enable_mmap: bool,
    cache: Mutex<HashMap<String, SegmentBytes>>,
}

impl FileStorageReader {
    pub fn new(path: impl Into<PathBuf>, enable_mmap: bool) -> Self {
        FileStorageReader {
            base_path: path.into(),
            enable_mmap,
            cache: Mutex::new(HashMap::new()),
        }
    }
}

impl CoreStorageReader for FileStorageReader {
    fn read_segment(&self, name: &str) -> ZResult<SegmentBytes> {
        let path = self.base_path.join(name);
        if let Some(b) = self.cache.lock().get(name).cloned() {
            return Ok(b);
        }

        let bytes = if self.enable_mmap {
            let file = std::fs::File::open(&path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    Status::not_found(format!("segment file '{}' not found", name))
                } else {
                    Status::io_error(e.to_string())
                }
            })?;
            let mmap = unsafe { memmap2::Mmap::map(&file) }
                .map_err(|e| Status::io_error(e.to_string()))?;
            SegmentBytes::Mmap(Arc::new(mmap))
        } else {
            let data = std::fs::read(&path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    Status::not_found(format!("segment file '{}' not found", name))
                } else {
                    Status::io_error(e.to_string())
                }
            })?;
            SegmentBytes::Shared(Arc::new(data))
        };
        self.cache.lock().insert(name.to_string(), bytes.clone());
        Ok(bytes)
    }

    fn exists(&self, name: &str) -> bool {
        self.base_path.join(name).exists()
    }
}

/// Filter that rejects deleted doc IDs
pub struct DeletedDocFilter {
    bitmap: Arc<roaring::RoaringTreemap>,
    inner: Option<Arc<dyn DocFilter>>,
}

impl DeletedDocFilter {
    pub fn new(bitmap: Arc<roaring::RoaringTreemap>, inner: Option<Arc<dyn DocFilter>>) -> Self {
        DeletedDocFilter { bitmap, inner }
    }
}

impl DocFilter for DeletedDocFilter {
    fn is_valid(&self, doc_id: u64) -> ZResult<bool> {
        if self.bitmap.contains(doc_id) {
            return Ok(false);
        }
        if let Some(inner) = &self.inner {
            inner.is_valid(doc_id)
        } else {
            Ok(true)
        }
    }
}

/// Filter that uses a forward-scan predicate expression
pub struct ExprDocFilter {
    expr: FilterExpr,
    doc_fetch: Arc<dyn Fn(u64) -> ZResult<Option<Doc>> + Send + Sync>,
    delete_bitmap: Arc<roaring::RoaringTreemap>,
    row_id_for_doc_id: Option<RowIdFn>,
}

impl ExprDocFilter {
    pub fn new(
        expr: FilterExpr,
        doc_fetch: Arc<dyn Fn(u64) -> ZResult<Option<Doc>> + Send + Sync>,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        row_id_for_doc_id: Option<RowIdFn>,
    ) -> Self {
        ExprDocFilter { expr, doc_fetch, delete_bitmap, row_id_for_doc_id }
    }
}

impl DocFilter for ExprDocFilter {
    fn is_valid(&self, doc_id: u64) -> ZResult<bool> {
        if self.delete_bitmap.contains(doc_id) {
            return Ok(false);
        }
        if let Some(doc) = (self.doc_fetch)(doc_id)? {
            let row_id = self.row_id_for_doc_id.as_ref().and_then(|f| f(doc_id));
            Ok(DocFilterEvaluator::passes(&self.expr, &doc, None, row_id))
        } else {
            Ok(false)
        }
    }
}

/// Filter that restricts candidates to an allowlist bitmap (and rejects deletes).
pub struct BitmapDocFilter {
    allowlist: Arc<roaring::RoaringTreemap>,
    delete_bitmap: Arc<roaring::RoaringTreemap>,
}

impl BitmapDocFilter {
    pub fn new(
        allowlist: Arc<roaring::RoaringTreemap>,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
    ) -> Self {
        BitmapDocFilter { allowlist, delete_bitmap }
    }
}

impl DocFilter for BitmapDocFilter {
    fn is_valid(&self, doc_id: u64) -> ZResult<bool> {
        if self.delete_bitmap.contains(doc_id) {
            return Ok(false);
        }
        Ok(self.allowlist.contains(doc_id))
    }
}

/// Allowlist + expression evaluation. The allowlist must be a superset of the
/// expression's matches; it's used only to short-circuit obvious non-matches.
pub struct BitmapExprDocFilter {
    allowlist: Arc<roaring::RoaringTreemap>,
    expr: FilterExpr,
    doc_fetch: Arc<dyn Fn(u64) -> ZResult<Option<Doc>> + Send + Sync>,
    delete_bitmap: Arc<roaring::RoaringTreemap>,
    row_id_for_doc_id: Option<RowIdFn>,
}

impl BitmapExprDocFilter {
    pub fn new(
        allowlist: Arc<roaring::RoaringTreemap>,
        expr: FilterExpr,
        doc_fetch: Arc<dyn Fn(u64) -> ZResult<Option<Doc>> + Send + Sync>,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        row_id_for_doc_id: Option<RowIdFn>,
    ) -> Self {
        BitmapExprDocFilter { allowlist, expr, doc_fetch, delete_bitmap, row_id_for_doc_id }
    }
}

impl DocFilter for BitmapExprDocFilter {
    fn is_valid(&self, doc_id: u64) -> ZResult<bool> {
        if self.delete_bitmap.contains(doc_id) {
            return Ok(false);
        }
        if !self.allowlist.contains(doc_id) {
            return Ok(false);
        }
        if let Some(doc) = (self.doc_fetch)(doc_id)? {
            let row_id = self.row_id_for_doc_id.as_ref().and_then(|f| f(doc_id));
            Ok(DocFilterEvaluator::passes(&self.expr, &doc, None, row_id))
        } else {
            Ok(false)
        }
    }
}

#[derive(Debug, Clone)]
struct InvertPrefilterPlan {
    /// Doc IDs that satisfy a subset of the predicate (AND case) or the full
    /// predicate (when `exact=true`).
    allowlist: Option<roaring::RoaringTreemap>,
    /// True only when the entire expression was translated to invert lookups.
    exact: bool,
}

impl InvertPrefilterPlan {
    fn none() -> Self {
        InvertPrefilterPlan { allowlist: None, exact: false }
    }
}

/// A persisted segment (immutable, memory-mapped or file-backed)
pub struct PersistedSegment {
    pub id: u32,
    pub min_doc_id: u64,
    pub max_doc_id: u64,
    pub doc_count: u64,
    pub forward_store: parking_lot::RwLock<Arc<MmapForwardStore>>,
    pub(crate) invert_indexes: parking_lot::RwLock<HashMap<String, Arc<InvertIndex>>>,
    /// Interior-mutable so create_index can load indexes after initial open
    pub vector_indexes: parking_lot::RwLock<HashMap<String, Arc<VectorIndex>>>,
}

impl PersistedSegment {
    pub fn open(meta: &WrittenSegmentMeta) -> ZResult<Self> {
        Self::open_with_mmap(meta, true)
    }

    pub fn open_with_mmap(meta: &WrittenSegmentMeta, enable_mmap: bool) -> ZResult<Self> {
        Self::open_with_forward_store_options(
            meta,
            ForwardStoreOpenOptions { enable_mmap, ..ForwardStoreOpenOptions::default() },
        )
    }

    pub fn open_with_forward_store_options(
        meta: &WrittenSegmentMeta,
        forward_opts: ForwardStoreOpenOptions,
    ) -> ZResult<Self> {
        let forward_store =
            Arc::new(MmapForwardStore::open_with_options(&meta.forward_path, forward_opts)?);

        // Persisted segments are immutable: open invert indexes read-only.
        let mut invert_indexes: HashMap<String, Arc<InvertIndex>> = HashMap::new();
        for (field_name, inv) in &meta.invert_paths {
            if !inv.path.exists() { continue; }
            let idx = InvertIndex::open_read_only(
                &inv.path,
                field_name.clone(),
                inv.data_type,
                inv.params.clone(),
            )?;
            invert_indexes.insert(field_name.clone(), Arc::new(idx));
        }

        Ok(PersistedSegment {
            id: meta.segment_id,
            min_doc_id: meta.min_doc_id,
            max_doc_id: meta.max_doc_id,
            doc_count: meta.doc_count,
            forward_store: parking_lot::RwLock::new(forward_store),
            invert_indexes: parking_lot::RwLock::new(invert_indexes),
            vector_indexes: parking_lot::RwLock::new(HashMap::new()),
        })
    }

    /// Open a persisted segment without opening any invert indexes.
    ///
    /// This is used during flush/index-build paths to avoid attempting to open
    /// redb-backed invert indexes while the same segment is still the active
    /// writing segment (redb file locks would conflict).
    pub fn open_forward_only(meta: &WrittenSegmentMeta) -> ZResult<Self> {
        Self::open_forward_only_with_mmap(meta, true)
    }

    pub fn open_forward_only_with_mmap(meta: &WrittenSegmentMeta, enable_mmap: bool) -> ZResult<Self> {
        Self::open_forward_only_with_forward_store_options(
            meta,
            ForwardStoreOpenOptions { enable_mmap, ..ForwardStoreOpenOptions::default() },
        )
    }

    pub fn open_forward_only_with_forward_store_options(
        meta: &WrittenSegmentMeta,
        forward_opts: ForwardStoreOpenOptions,
    ) -> ZResult<Self> {
        let forward_store =
            Arc::new(MmapForwardStore::open_with_options(&meta.forward_path, forward_opts)?);
        Ok(PersistedSegment {
            id: meta.segment_id,
            min_doc_id: meta.min_doc_id,
            max_doc_id: meta.max_doc_id,
            doc_count: meta.doc_count,
            forward_store: parking_lot::RwLock::new(forward_store),
            invert_indexes: parking_lot::RwLock::new(HashMap::new()),
            vector_indexes: parking_lot::RwLock::new(HashMap::new()),
        })
    }

    /// Populate invert indexes from `meta` (read-only).
    pub fn load_invert_indexes(&self, meta: &WrittenSegmentMeta) -> ZResult<()> {
        let mut invert_indexes: HashMap<String, Arc<InvertIndex>> = HashMap::new();
        for (field_name, inv) in &meta.invert_paths {
            if !inv.path.exists() {
                continue;
            }
            let idx = InvertIndex::open_read_only(
                &inv.path,
                field_name.clone(),
                inv.data_type,
                inv.params.clone(),
            )?;
            invert_indexes.insert(field_name.clone(), Arc::new(idx));
        }
        *self.invert_indexes.write() = invert_indexes;
        Ok(())
    }

    pub fn add_vector_index(&self, field_name: String, index: VectorIndex) {
        self.vector_indexes.write().insert(field_name, Arc::new(index));
    }

    /// Return up to `limit` doc_ids (ascending) that match `filter` (or all docs if `filter` is None).
    ///
    /// This uses the inverted-index prefilter allowlist when available to avoid full forward scans.
    pub fn scan_filter_ids_limit(
        &self,
        filter: Option<&FilterExpr>,
        deleted: &roaring::RoaringTreemap,
        limit: usize,
    ) -> ZResult<Vec<u64>> {
        const FETCH_BATCH: usize = 512;

        if limit == 0 {
            return Ok(Vec::new());
        }

        let (allowlist, exact) = match filter {
            None => (None, true),
            Some(expr) => {
                let plan = self.invert_prefilter_plan(expr)?;
                (plan.allowlist, plan.exact)
            }
        };

        let mut out: Vec<u64> = Vec::new();

        // Exact allowlist: no forward fetch needed.
        if exact {
            if let Some(al) = allowlist.as_ref() {
                for doc_id in al.iter() {
                    if deleted.contains(doc_id) {
                        continue;
                    }
                    out.push(doc_id);
                    if out.len() >= limit {
                        break;
                    }
                }
                return Ok(out);
            }

            // No allowlist: walk forward store doc_ids (do not assume contiguous ranges).
            for doc_id in self.forward_store.read().all_doc_ids() {
                if deleted.contains(doc_id) {
                    continue;
                }
                out.push(doc_id);
                if out.len() >= limit {
                    break;
                }
            }
            return Ok(out);
        }

        // Non-exact allowlist: fetch + evaluate only those candidates.
        let mut batch_ids: Vec<u64> = Vec::with_capacity(FETCH_BATCH);
        let needs_row_id = filter.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = if needs_row_id {
            Some(self.forward_store.read().clone())
        } else {
            None
        };

        let flush_batch = |ids: &mut Vec<u64>, out: &mut Vec<u64>| -> ZResult<()> {
            if ids.is_empty() || out.len() >= limit {
                ids.clear();
                return Ok(());
            }
            let docs = self.fetch_docs(ids)?;
            for (doc_id, maybe_doc) in ids.iter().zip(docs.iter()) {
                if out.len() >= limit {
                    break;
                }
                if deleted.contains(*doc_id) {
                    continue;
                }
                let Some(doc) = maybe_doc else { continue; };
                if let Some(expr) = filter {
                    let row_id = forward_for_row_id
                        .as_ref()
                        .and_then(|f| f.row_index_of_doc_id(*doc_id));
                    if !DocFilterEvaluator::passes(expr, doc, Some(deleted), row_id) {
                        continue;
                    }
                }
                out.push(*doc_id);
            }
            ids.clear();
            Ok(())
        };

        if let Some(al) = allowlist.as_ref() {
            for doc_id in al.iter() {
                if deleted.contains(doc_id) {
                    continue;
                }
                batch_ids.push(doc_id);
                if batch_ids.len() >= FETCH_BATCH {
                    flush_batch(&mut batch_ids, &mut out)?;
                    if out.len() >= limit {
                        break;
                    }
                }
            }
            flush_batch(&mut batch_ids, &mut out)?;
            return Ok(out);
        }

        // No allowlist: scan forward store doc_ids in batches (do not assume contiguous ranges).
        for doc_id in self.forward_store.read().all_doc_ids() {
            if deleted.contains(doc_id) {
                continue;
            }
            batch_ids.push(doc_id);
            if batch_ids.len() >= FETCH_BATCH {
                flush_batch(&mut batch_ids, &mut out)?;
                if out.len() >= limit {
                    break;
                }
            }
        }
        flush_batch(&mut batch_ids, &mut out)?;

        Ok(out)
    }

    fn invert_prefilter_plan(&self, expr: &FilterExpr) -> ZResult<InvertPrefilterPlan> {
        // Build a conservative prefilter allowlist:
        // - For AND: intersect whatever child allowlists we can compute.
        // - For OR: only safe if we can compute BOTH child allowlists (union).
        // - Leaf: supports `=` and `IN` on inverted-index fields.
        fn plan_for(
            expr: &FilterExpr,
            lookup_eq: &dyn Fn(&str, &Value) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_lt: &dyn Fn(&str, &Value, bool) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_gt: &dyn Fn(&str, &Value, bool) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_prefix: &dyn Fn(&str, &str) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_suffix: &dyn Fn(&str, &str) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_array_len: &dyn Fn(&str, finch_types::CompareOp, u32) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_is_null: &dyn Fn(&str) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_is_not_null: &dyn Fn(&str) -> ZResult<Option<roaring::RoaringTreemap>>,
        ) -> ZResult<InvertPrefilterPlan> {
            match expr {
                FilterExpr::AlwaysTrue => Ok(InvertPrefilterPlan { allowlist: None, exact: true }),
                FilterExpr::AlwaysFalse => Ok(InvertPrefilterPlan { allowlist: Some(roaring::RoaringTreemap::new()), exact: true }),
                FilterExpr::IsNull(field) => {
                    let Some(bm) = lookup_is_null(field)? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::IsNotNull(field) => {
                    let Some(bm) = lookup_is_not_null(field)? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::Compare { field, op, value } => {
                    match op {
                        finch_types::CompareOp::Equal => {
                            let Some(bm) = lookup_eq(field, value)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::LessThan => {
                            let Some(bm) = lookup_lt(field, value, false)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::LessEqual => {
                            let Some(bm) = lookup_lt(field, value, true)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::GreaterThan => {
                            let Some(bm) = lookup_gt(field, value, false)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::GreaterEqual => {
                            let Some(bm) = lookup_gt(field, value, true)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::NotEqual => Ok(InvertPrefilterPlan::none()),
                    }
                }
                FilterExpr::ArrayLengthCompare { field, op, len } => {
                    let Some(bm) = lookup_array_len(field, *op, *len)? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::HasPrefix { field, prefix } => {
                    let Some(bm) = lookup_prefix(field, prefix.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::HasSuffix { field, suffix } => {
                    let Some(bm) = lookup_suffix(field, suffix.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::InList { field, values, negated } => {
                    if *negated {
                        return Ok(InvertPrefilterPlan::none());
                    }
                    let mut out: Option<roaring::RoaringTreemap> = None;
                    for v in values {
                        let Some(bm) = lookup_eq(field, v)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        match &mut out {
                            None => out = Some(bm),
                            Some(acc) => {
                                *acc |= bm;
                            }
                        }
                    }
                    let Some(bm) = out else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::ContainAny { field, values } => {
                    let mut out: Option<roaring::RoaringTreemap> = None;
                    for v in values {
                        let Some(bm) = lookup_eq(field, v)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        match &mut out {
                            None => out = Some(bm),
                            Some(acc) => *acc |= bm,
                        }
                    }
                    let Some(bm) = out else { return Ok(InvertPrefilterPlan::none()); };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::ContainAll { field, values } => {
                    let mut out: Option<roaring::RoaringTreemap> = None;
                    for v in values {
                        let Some(bm) = lookup_eq(field, v)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        match &mut out {
                            None => out = Some(bm),
                            Some(acc) => *acc &= bm,
                        }
                    }
                    let Some(bm) = out else { return Ok(InvertPrefilterPlan::none()); };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::And(a, b) => {
                    let pa = plan_for(
                        a,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;
                    let pb = plan_for(
                        b,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;

                    let allowlist = match (pa.allowlist, pb.allowlist) {
                        (None, None) => None,
                        (Some(x), None) => Some(x),
                        (None, Some(y)) => Some(y),
                        (Some(mut x), Some(y)) => {
                            x &= y;
                            Some(x)
                        }
                    };
                    Ok(InvertPrefilterPlan { allowlist, exact: pa.exact && pb.exact })
                }
                FilterExpr::Or(a, b) => {
                    let pa = plan_for(
                        a,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;
                    let pb = plan_for(
                        b,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;
                    match (pa.allowlist, pb.allowlist) {
                        (Some(mut x), Some(y)) => {
                            x |= y;
                            Ok(InvertPrefilterPlan { allowlist: Some(x), exact: pa.exact && pb.exact })
                        }
                        _ => Ok(InvertPrefilterPlan::none()),
                    }
                }
                FilterExpr::LikePattern { field, pattern } => {
                    // invert supports at most one '%' and no '_' for pushdown.
                    // Without extended wildcard, '%' must be at the end (prefix match).
                    fn scan_like(pat: &str) -> (usize, usize, Option<usize>) {
                        let mut percent_count = 0usize;
                        let mut underscore_count = 0usize;
                        let mut percent_loc: Option<usize> = None;
                        let bytes = pat.as_bytes();
                        let mut i = 0usize;
                        while i < bytes.len() {
                            let c = bytes[i];
                            if c == b'\\' {
                                i += 2;
                                continue;
                            }
                            if c == b'%' {
                                percent_count += 1;
                                percent_loc = Some(i);
                            } else if c == b'_' {
                                underscore_count += 1;
                            }
                            i += 1;
                        }
                        (percent_count, underscore_count, percent_loc)
                    }

                    fn unescape(pat: &str) -> String {
                        let bytes = pat.as_bytes();
                        let mut out = Vec::with_capacity(bytes.len());
                        let mut i = 0usize;
                        while i < bytes.len() {
                            if bytes[i] == b'\\' {
                                if i + 1 < bytes.len() {
                                    out.push(bytes[i + 1]);
                                    i += 2;
                                } else {
                                    i += 1;
                                }
                            } else {
                                out.push(bytes[i]);
                                i += 1;
                            }
                        }
                        String::from_utf8_lossy(&out).to_string()
                    }

                    let (pc, uc, ploc) = scan_like(pattern);
                    if pc > 1 || uc > 0 {
                        return Ok(InvertPrefilterPlan::none());
                    }

                    if pc == 0 {
                        // No wildcard => equality.
                        let unescaped = unescape(pattern);
                        let Some(bm) = lookup_eq(field, &Value::String(unescaped))? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true });
                    }

                    let Some(loc) = ploc else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    let (lhs, rhs) = pattern.split_at(loc);
                    let rhs = &rhs[1..]; // skip '%'
                    let lhs = unescape(lhs);
                    let rhs = unescape(rhs);

                    // Suffix-only: %xyz
                    if loc == 0 {
                        let Some(bm) = lookup_suffix(field, rhs.as_str())? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true });
                    }

                    // Prefix-only: xyz%
                    if loc == pattern.len() - 1 {
                        let Some(bm) = lookup_prefix(field, lhs.as_str())? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true });
                    }

                    // Infix: abc%xyz => prefix AND suffix (requires extended wildcard).
                    let Some(bm_prefix) = lookup_prefix(field, lhs.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    let Some(bm_suffix) = lookup_suffix(field, rhs.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    let mut bm = bm_prefix;
                    bm &= bm_suffix;
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                _ => Ok(InvertPrefilterPlan::none()),
            }
        }

        let lookup_eq = |field: &str, value: &Value| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else {
                return Ok(None);
            };
            let Some(norm) = idx.normalize_value(value) else {
                return Ok(None);
            };
            idx.lookup_eq(&norm).map(Some)
        };

        // if a range prefilter would match a very large portion of
        // the segment, skip building the allowlist and fall back to forward
        // filtering instead.
        let cfg = crate::config::global_config();
        // use the segment's logical row count, not the doc_id span
        // (doc_ids may be sparse after deletes / compaction).
        let total_docs = self.doc_count;
        let threshold_hits =
            ((total_docs as f64) * (cfg.invert_to_forward_scan_ratio as f64)).ceil() as u64;
        let max_range_hits = Some(threshold_hits.saturating_sub(1));

        let lookup_lt = |field: &str, value: &Value, include_eq: bool| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else { return Ok(None); };
            let Some(norm) = idx.normalize_value(value) else { return Ok(None); };
            idx.lookup_lt_bounded(&norm, include_eq, max_range_hits)
                .or(Ok(None))
        };

        let lookup_gt = |field: &str, value: &Value, include_eq: bool| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else { return Ok(None); };
            let Some(norm) = idx.normalize_value(value) else { return Ok(None); };
            idx.lookup_gt_bounded(&norm, include_eq, max_range_hits)
                .or(Ok(None))
        };

        let lookup_prefix = |field: &str, prefix: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else { return Ok(None); };
            match idx.lookup_prefix(prefix) {
                Ok(bm) => Ok(Some(bm)),
                Err(_) => Ok(None),
            }
        };

        let lookup_suffix = |field: &str, suffix: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else { return Ok(None); };
            match idx.lookup_suffix(suffix) {
                Ok(bm) => Ok(Some(bm)),
                Err(_) => Ok(None),
            }
        };

        let lookup_array_len = |field: &str, op: finch_types::CompareOp, len: u32| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else { return Ok(None); };
            match op {
                finch_types::CompareOp::Equal => idx.lookup_array_len_eq(len).map(Some),
                // ratio_rule does not apply to function-call LHS like
                // `array_length(field) <op> N`; keep the inverted lookup unbounded.
                finch_types::CompareOp::LessThan => idx.lookup_array_len_lt_bounded(len, false, None).or(Ok(None)),
                finch_types::CompareOp::LessEqual => idx.lookup_array_len_lt_bounded(len, true, None).or(Ok(None)),
                finch_types::CompareOp::GreaterThan => idx.lookup_array_len_gt_bounded(len, false, None).or(Ok(None)),
                finch_types::CompareOp::GreaterEqual => idx.lookup_array_len_gt_bounded(len, true, None).or(Ok(None)),
                finch_types::CompareOp::NotEqual => Ok(None),
            }
        };

        let lookup_is_null = |field: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else { return Ok(None); };
            idx.lookup_is_null().map(Some)
        };

        let lookup_is_not_null = |field: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else { return Ok(None); };
            idx.lookup_is_not_null().map(Some)
        };

        plan_for(
            expr,
            &lookup_eq,
            &lookup_lt,
            &lookup_gt,
            &lookup_prefix,
            &lookup_suffix,
            &lookup_array_len,
            &lookup_is_null,
            &lookup_is_not_null,
        )
    }

    pub fn compute_dense_distances_by_doc_ids(
        &self,
        field: &str,
        query: &[f32],
        metric: MetricType,
        doc_ids: &[u64],
    ) -> ZResult<Vec<Option<f32>>> {
        self.forward_store
            .read()
            .compute_dense_distance_by_doc_ids(field, query, metric, doc_ids)
    }

    /// Search dense vector field with optional delete + expr filter.
    /// Falls back to brute-force scan when no vector index exists.
    pub fn search_vectors(
        &self,
        field: &str,
        query: &[f32],
        topk: usize,
        ef_or_nprobe: Option<u32>,
        force_linear: bool,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
        metric: MetricType,
    ) -> ZResult<Vec<(u64, f32)>> {
        let index = self.vector_indexes.read().get(field).cloned();

        match index {
            Some(index) if !force_linear => {
                if let Some(expr) = filter_expr {
                    let plan = self.invert_prefilter_plan(expr)?;

                    // if the inverted allowlist is very small, bypass the
                    // ANN index and brute-force only over those doc IDs.
                    let cfg = crate::config::global_config();
                    // use logical row count (doc_count), not doc_id span.
                    let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
                    if plan.exact {
                        if let Some(al) = plan.allowlist.as_ref() {
                            if al.len() <= bf_threshold {
                                let ids: Vec<u64> = al
                                    .iter()
                                    .filter(|id| !delete_bitmap.contains(*id))
                                    .collect();
                                if !ids.is_empty() {
                                    let dists = self.compute_dense_distances_by_doc_ids(
                                        field, query, metric, &ids,
                                    )?;
                                    let mut out: Vec<(u64, f32)> = Vec::new();
                                    for (id, d) in ids.into_iter().zip(dists.into_iter()) {
                                        if let Some(d) = d {
                                            out.push((id, d));
                                        }
                                    }
                                    out.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                                    out.truncate(topk);
                                    return Ok(out);
                                }
                            }
                        }
                    }

                    let forward = self.forward_store.read().clone();
                    let delete_clone = delete_bitmap.clone();
                    let expr_clone = expr.clone();
                    let needs_row_id = filter_expr_uses_local_row_id(expr);
                    let forward_for_row_id = forward.clone();
                    let row_id_for_doc_id: Option<RowIdFn> = if needs_row_id {
                        Some(Arc::new(move |id: u64| forward_for_row_id.row_index_of_doc_id(id)))
                    } else {
                        None
                    };
                    let doc_fetch = Arc::new(move |id: u64| {
                        Ok(forward
                            .get_by_doc_ids(&[id])?
                            .into_iter()
                            .next()
                            .flatten())
                    });
                    if let Some(bm) = plan.allowlist {
                        let bm = Arc::new(bm);
                        if plan.exact {
                            let filter = BitmapDocFilter::new(bm, delete_clone);
                            index.search(query, topk, ef_or_nprobe, Some(&filter))
                        } else {
                            let filter = BitmapExprDocFilter::new(
                                bm,
                                expr_clone,
                                doc_fetch,
                                delete_clone,
                                row_id_for_doc_id.clone(),
                            );
                            index.search(query, topk, ef_or_nprobe, Some(&filter))
                        }
                    } else {
                        let filter = ExprDocFilter::new(expr_clone, doc_fetch, delete_clone, row_id_for_doc_id);
                        index.search(query, topk, ef_or_nprobe, Some(&filter))
                    }
                } else {
                    if delete_bitmap.is_empty() {
                        index.search(query, topk, ef_or_nprobe, None)
                    } else {
                        let filter = DeletedDocFilter::new(delete_bitmap, None);
                        index.search(query, topk, ef_or_nprobe, Some(&filter))
                    }
                }
            }
            None => {
                self.search_brute_force(field, query, topk, delete_bitmap, filter_expr, metric)
            }
            Some(_) => {
                self.search_brute_force(field, query, topk, delete_bitmap, filter_expr, metric)
            }
        }
    }

    /// Search binary vector field (u32 words) using Hamming distance.
    pub fn search_binary_vectors_u32(
        &self,
        field: &str,
        query: &[u32],
        topk: usize,
        force_linear: bool,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let index = self.vector_indexes.read().get(field).cloned();
        match index {
            Some(index) if !force_linear => {
                let VectorIndex::FlatBinary32(index) = index.as_ref() else {
                    return Err(Status::invalid_argument("binary32 field indexed with non-binary index"));
                };
                if let Some(expr) = filter_expr {
                    let plan = self.invert_prefilter_plan(expr)?;

                    let cfg = crate::config::global_config();
                    // use logical row count (doc_count), not doc_id span.
                    let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
                    if plan.exact {
                        if let Some(al) = plan.allowlist.as_ref() {
                            if al.len() <= bf_threshold {
                                let ids: Vec<u64> = al
                                    .iter()
                                    .filter(|id| !delete_bitmap.contains(*id))
                                    .collect();
                                if !ids.is_empty() {
                                    let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
                                    let mut candidates: Vec<(u64, f32)> = Vec::new();
                                    for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
                                        let Some(doc) = maybe_doc else { continue; };
                                        if let Some(vec) = doc.get_vec_u32(field) {
                                            let dist = compute_hamming_u32(vec, query);
                                            candidates.push((*id, dist));
                                        }
                                    }
                                    candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                                    candidates.truncate(topk);
                                    return Ok(candidates);
                                }
                            }
                        }
                    }

                    let forward = self.forward_store.read().clone();
                    let delete_clone = delete_bitmap.clone();
                    let expr_clone = expr.clone();
                    let needs_row_id = filter_expr_uses_local_row_id(expr);
                    let forward_for_row_id = forward.clone();
                    let row_id_for_doc_id: Option<RowIdFn> = if needs_row_id {
                        Some(Arc::new(move |id: u64| forward_for_row_id.row_index_of_doc_id(id)))
                    } else {
                        None
                    };
                    let doc_fetch = Arc::new(move |id: u64| {
                        Ok(forward
                            .get_by_doc_ids(&[id])?
                            .into_iter()
                            .next()
                            .flatten())
                    });
                    if let Some(bm) = plan.allowlist {
                        let bm = Arc::new(bm);
                        if plan.exact {
                            let filter = BitmapDocFilter::new(bm, delete_clone);
                            index.search(query, topk, Some(&filter))
                        } else {
                            let filter = BitmapExprDocFilter::new(
                                bm,
                                expr_clone,
                                doc_fetch,
                                delete_clone,
                                row_id_for_doc_id.clone(),
                            );
                            index.search(query, topk, Some(&filter))
                        }
                    } else {
                        let filter = ExprDocFilter::new(expr_clone, doc_fetch, delete_clone, row_id_for_doc_id);
                        index.search(query, topk, Some(&filter))
                    }
                } else {
                    if delete_bitmap.is_empty() {
                        index.search(query, topk, None)
                    } else {
                        let filter = DeletedDocFilter::new(delete_bitmap, None);
                        index.search(query, topk, Some(&filter))
                    }
                }
            }
            _ => self.search_binary_u32_brute_force(field, query, topk, delete_bitmap, filter_expr),
        }
    }

    /// Search binary vector field (u64 words) using Hamming distance.
    pub fn search_binary_vectors_u64(
        &self,
        field: &str,
        query: &[u64],
        topk: usize,
        force_linear: bool,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let index = self.vector_indexes.read().get(field).cloned();
        match index {
            Some(index) if !force_linear => {
                let VectorIndex::FlatBinary64(index) = index.as_ref() else {
                    return Err(Status::invalid_argument("binary64 field indexed with non-binary index"));
                };
                if let Some(expr) = filter_expr {
                    let plan = self.invert_prefilter_plan(expr)?;

                    let cfg = crate::config::global_config();
                    // use logical row count (doc_count), not doc_id span.
                    let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
                    if plan.exact {
                        if let Some(al) = plan.allowlist.as_ref() {
                            if al.len() <= bf_threshold {
                                let ids: Vec<u64> = al
                                    .iter()
                                    .filter(|id| !delete_bitmap.contains(*id))
                                    .collect();
                                if !ids.is_empty() {
                                    let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
                                    let mut candidates: Vec<(u64, f32)> = Vec::new();
                                    for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
                                        let Some(doc) = maybe_doc else { continue; };
                                        if let Some(vec) = doc.get_vec_u64(field) {
                                            let dist = compute_hamming_u64(vec, query);
                                            candidates.push((*id, dist));
                                        }
                                    }
                                    candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                                    candidates.truncate(topk);
                                    return Ok(candidates);
                                }
                            }
                        }
                    }

                    let forward = self.forward_store.read().clone();
                    let delete_clone = delete_bitmap.clone();
                    let expr_clone = expr.clone();
                    let needs_row_id = filter_expr_uses_local_row_id(expr);
                    let forward_for_row_id = forward.clone();
                    let row_id_for_doc_id: Option<RowIdFn> = if needs_row_id {
                        Some(Arc::new(move |id: u64| forward_for_row_id.row_index_of_doc_id(id)))
                    } else {
                        None
                    };
                    let doc_fetch = Arc::new(move |id: u64| {
                        Ok(forward
                            .get_by_doc_ids(&[id])?
                            .into_iter()
                            .next()
                            .flatten())
                    });
                    if let Some(bm) = plan.allowlist {
                        let bm = Arc::new(bm);
                        if plan.exact {
                            let filter = BitmapDocFilter::new(bm, delete_clone);
                            index.search(query, topk, Some(&filter))
                        } else {
                            let filter = BitmapExprDocFilter::new(
                                bm,
                                expr_clone,
                                doc_fetch,
                                delete_clone,
                                row_id_for_doc_id.clone(),
                            );
                            index.search(query, topk, Some(&filter))
                        }
                    } else {
                        let filter = ExprDocFilter::new(expr_clone, doc_fetch, delete_clone, row_id_for_doc_id);
                        index.search(query, topk, Some(&filter))
                    }
                } else {
                    if delete_bitmap.is_empty() {
                        index.search(query, topk, None)
                    } else {
                        let filter = DeletedDocFilter::new(delete_bitmap, None);
                        index.search(query, topk, Some(&filter))
                    }
                }
            }
            _ => self.search_binary_u64_brute_force(field, query, topk, delete_bitmap, filter_expr),
        }
    }

    fn search_binary_u32_brute_force(
        &self,
        field: &str,
        query: &[u32],
        topk: usize,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let all_doc_ids = self.forward_store.read().all_doc_ids();

        let (ids, skip_expr_eval) = if let Some(expr) = filter_expr {
            let plan = self.invert_prefilter_plan(expr)?;
            if plan.exact {
                if let Some(al) = plan.allowlist {
                    if al.len() <= bf_threshold {
                        (al.iter().collect::<Vec<u64>>(), true)
                    } else {
                        (all_doc_ids, false)
                    }
                } else {
                    (all_doc_ids, false)
                }
            } else {
                (all_doc_ids, false)
            }
        } else {
            (all_doc_ids, false)
        };

        let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
        let needs_row_id = filter_expr.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = self.forward_store.read().clone();

        let mut candidates: Vec<(u64, f32)> = Vec::new();
        for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
            if delete_bitmap.contains(*id) { continue; }
            if let Some(doc) = maybe_doc {
                if !skip_expr_eval {
                    if let Some(expr) = filter_expr {
                        let row_id = if needs_row_id {
                            forward_for_row_id.row_index_of_doc_id(*id)
                        } else {
                            None
                        };
                        if !DocFilterEvaluator::passes(expr, doc, None, row_id) { continue; }
                    }
                }
                if let Some(vec) = doc.get_vec_u32(field) {
                    let dist = compute_hamming_u32(vec, query);
                    candidates.push((*id, dist));
                }
            }
        }

        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(topk);
        Ok(candidates)
    }

    fn search_binary_u64_brute_force(
        &self,
        field: &str,
        query: &[u64],
        topk: usize,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let all_doc_ids = self.forward_store.read().all_doc_ids();

        let (ids, skip_expr_eval) = if let Some(expr) = filter_expr {
            let plan = self.invert_prefilter_plan(expr)?;
            if plan.exact {
                if let Some(al) = plan.allowlist {
                    if al.len() <= bf_threshold {
                        (al.iter().collect::<Vec<u64>>(), true)
                    } else {
                        (all_doc_ids, false)
                    }
                } else {
                    (all_doc_ids, false)
                }
            } else {
                (all_doc_ids, false)
            }
        } else {
            (all_doc_ids, false)
        };

        let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
        let needs_row_id = filter_expr.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = self.forward_store.read().clone();

        let mut candidates: Vec<(u64, f32)> = Vec::new();
        for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
            if delete_bitmap.contains(*id) { continue; }
            if let Some(doc) = maybe_doc {
                if !skip_expr_eval {
                    if let Some(expr) = filter_expr {
                        let row_id = if needs_row_id {
                            forward_for_row_id.row_index_of_doc_id(*id)
                        } else {
                            None
                        };
                        if !DocFilterEvaluator::passes(expr, doc, None, row_id) { continue; }
                    }
                }
                if let Some(vec) = doc.get_vec_u64(field) {
                    let dist = compute_hamming_u64(vec, query);
                    candidates.push((*id, dist));
                }
            }
        }

        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(topk);
        Ok(candidates)
    }

    /// Search sparse vector field; falls back to brute-force scan when no index.
    pub fn search_sparse_vectors(
        &self,
        field: &str,
        query: &SparseVector,
        topk: usize,
        ef_or_nprobe: Option<u32>,
        force_linear: bool,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let index = self.vector_indexes.read().get(field).cloned();

        match index {
            Some(index) if !force_linear => {
                if let Some(expr) = filter_expr {
                    let plan = self.invert_prefilter_plan(expr)?;

                    let cfg = crate::config::global_config();
                    let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
                    if plan.exact {
                        if let Some(al) = plan.allowlist.as_ref() {
                            if al.len() <= bf_threshold {
                                let ids: Vec<u64> = al
                                    .iter()
                                    .filter(|id| !delete_bitmap.contains(*id))
                                    .collect();
                                if !ids.is_empty() {
                                    let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
                                    let mut candidates: Vec<(u64, f32)> = Vec::new();
                                    for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
                                        let Some(doc) = maybe_doc else { continue; };
                                        if let Some((indices, values)) = doc.get_sparse_f32(field) {
                                            let sv = SparseVector::new(indices.to_vec(), values.to_vec());
                                            let score = -query.dot(&sv);
                                            candidates.push((*id, score));
                                        }
                                    }
                                    candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                                    candidates.truncate(topk);
                                    return Ok(candidates);
                                }
                            }
                        }
                    }

                    let forward = self.forward_store.read().clone();
                    let delete_clone = delete_bitmap.clone();
                    let expr_clone = expr.clone();
                    let needs_row_id = filter_expr_uses_local_row_id(expr);
                    let forward_for_row_id = forward.clone();
                    let row_id_for_doc_id: Option<RowIdFn> = if needs_row_id {
                        Some(Arc::new(move |id: u64| forward_for_row_id.row_index_of_doc_id(id)))
                    } else {
                        None
                    };
                    let doc_fetch = Arc::new(move |id: u64| {
                        Ok(forward
                            .get_by_doc_ids(&[id])?
                            .into_iter()
                            .next()
                            .flatten())
                    });
                    if let Some(bm) = plan.allowlist {
                        let bm = Arc::new(bm);
                        if plan.exact {
                            let filter = BitmapDocFilter::new(bm, delete_clone);
                            index.search_sparse(query, topk, ef_or_nprobe, Some(&filter))
                        } else {
                            let filter = BitmapExprDocFilter::new(
                                bm,
                                expr_clone,
                                doc_fetch,
                                delete_clone,
                                row_id_for_doc_id.clone(),
                            );
                            index.search_sparse(query, topk, ef_or_nprobe, Some(&filter))
                        }
                    } else {
                        let filter = ExprDocFilter::new(expr_clone, doc_fetch, delete_clone, row_id_for_doc_id);
                        index.search_sparse(query, topk, ef_or_nprobe, Some(&filter))
                    }
                } else {
                    if delete_bitmap.is_empty() {
                        index.search_sparse(query, topk, ef_or_nprobe, None)
                    } else {
                        let filter = DeletedDocFilter::new(delete_bitmap, None);
                        index.search_sparse(query, topk, ef_or_nprobe, Some(&filter))
                    }
                }
            }
            None => {
                self.search_sparse_brute_force(field, query, topk, delete_bitmap, filter_expr)
            }
            Some(_) => {
                self.search_sparse_brute_force(field, query, topk, delete_bitmap, filter_expr)
            }
        }
    }

    /// Brute-force dense scan over the forward store using the field's metric.
    fn search_brute_force(
        &self,
        field: &str,
        query: &[f32],
        topk: usize,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
        metric: MetricType,
    ) -> ZResult<Vec<(u64, f32)>> {
        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let all_doc_ids = self.forward_store.read().all_doc_ids();

        let (ids, skip_expr_eval) = if let Some(expr) = filter_expr {
            let plan = self.invert_prefilter_plan(expr)?;
            if plan.exact {
                if let Some(al) = plan.allowlist {
                    if al.len() <= bf_threshold {
                        (al.iter().collect::<Vec<u64>>(), true)
                    } else {
                        (all_doc_ids, false)
                    }
                } else {
                    (all_doc_ids, false)
                }
            } else {
                (all_doc_ids, false)
            }
        } else {
            (all_doc_ids, false)
        };

        let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
        let needs_row_id = filter_expr.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = self.forward_store.read().clone();

        let mut candidates: Vec<(u64, f32)> = Vec::new();
        for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
            if delete_bitmap.contains(*id) { continue; }
            if let Some(doc) = maybe_doc {
                if !skip_expr_eval {
                    if let Some(expr) = filter_expr {
                        let row_id = if needs_row_id {
                            forward_for_row_id.row_index_of_doc_id(*id)
                        } else {
                            None
                        };
                        if !DocFilterEvaluator::passes(expr, doc, None, row_id) { continue; }
                    }
                }
                if let Some(vec) = doc.get_vec_f32(field) {
                    let dist = compute_distance(vec, query, metric);
                    candidates.push((*id, dist));
                }
            }
        }

        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(topk);
        Ok(candidates)
    }

    /// Brute-force sparse scan over the forward store (neg inner product).
    fn search_sparse_brute_force(
        &self,
        field: &str,
        query: &SparseVector,
        topk: usize,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let all_doc_ids = self.forward_store.read().all_doc_ids();

        let (ids, skip_expr_eval) = if let Some(expr) = filter_expr {
            let plan = self.invert_prefilter_plan(expr)?;
            if plan.exact {
                if let Some(al) = plan.allowlist {
                    if al.len() <= bf_threshold {
                        (al.iter().collect::<Vec<u64>>(), true)
                    } else {
                        (all_doc_ids, false)
                    }
                } else {
                    (all_doc_ids, false)
                }
            } else {
                (all_doc_ids, false)
            }
        } else {
            (all_doc_ids, false)
        };

        let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
        let needs_row_id = filter_expr.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = self.forward_store.read().clone();

        let mut candidates: Vec<(u64, f32)> = Vec::new();
        for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
            if delete_bitmap.contains(*id) { continue; }
            if let Some(doc) = maybe_doc {
                if !skip_expr_eval {
                    if let Some(expr) = filter_expr {
                        let row_id = if needs_row_id {
                            forward_for_row_id.row_index_of_doc_id(*id)
                        } else {
                            None
                        };
                        if !DocFilterEvaluator::passes(expr, doc, None, row_id) { continue; }
                    }
                }
                if let Some((indices, values)) = doc.get_sparse_f32(field) {
                    let sv = SparseVector::new(indices.to_vec(), values.to_vec());
                    // Neg inner product: smaller = more similar
                    let score = -query.dot(&sv);
                    candidates.push((*id, score));
                }
            }
        }

        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(topk);
        Ok(candidates)
    }

    /// Fetch docs by doc_ids
    pub fn fetch_docs(&self, doc_ids: &[u64]) -> ZResult<Vec<Option<Doc>>> {
        self.forward_store.read().get_by_doc_ids(doc_ids)
    }
}

/// Compute distance between two dense vectors according to the given metric.
/// Lower is better (more similar) in all cases.
pub fn compute_distance(a: &[f32], b: &[f32], metric: MetricType) -> f32 {
    match metric {
        MetricType::InnerProduct => {
            // Neg inner product so smaller = more similar
            -a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f32>()
        }
        MetricType::MipsL2 => {
            // localized spherical injection (e2=0.0)
            //   dist = 2 - 2 * ip(a,b) / max(||a||^2, ||b||^2)
            let mut ip = 0.0f32;
            let mut u2 = 0.0f32;
            let mut v2 = 0.0f32;
            for (x, y) in a.iter().zip(b.iter()) {
                ip += x * y;
                u2 += x * x;
                v2 += y * y;
            }
            let denom = u2.max(v2);
            2.0 - 2.0 * ip / denom
        }
        MetricType::Cosine => {
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            let denom = na * nb;
            if denom == 0.0 { 0.0 } else { 1.0 - dot / denom }
        }
        MetricType::Hamming => {
            // Interpret the f32 payloads as raw bytes (finch-core metric parity).
            let a_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4)
            };
            let b_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * 4)
            };
            let n = a_bytes.len().min(b_bytes.len());
            let mut acc: u32 = 0;
            for i in 0..n {
                acc = acc.wrapping_add((a_bytes[i] ^ b_bytes[i]).count_ones());
            }
            acc as f32
        }
        // L2 (default) and Undefined fall back to squared Euclidean.
        _ => a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum(),
    }
}

/// Hamming distance between two u32-word binary vectors (smaller is more similar).
pub fn compute_hamming_u32(a: &[u32], b: &[u32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc: u32 = 0;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones());
    }
    acc as f32
}

/// Hamming distance between two u64-word binary vectors (smaller is more similar).
pub fn compute_hamming_u64(a: &[u64], b: &[u64]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc: u32 = 0;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones());
    }
    acc as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::WritingSegment;
    use finch_core::algorithm::flat::{FlatBuilder, MemoryStorage};
    use finch_types::{
        CollectionSchema, CompareOp, DataType, Doc, FieldSchema, FlatIndexParams, IndexParams,
        InvertIndexParams,
    };
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_base_dir(name: &str) -> std::path::PathBuf {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let mut p = std::env::temp_dir();
        p.push(format!("finch_persisted_{name}_{}_{}", std::process::id(), ts));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp dir");
        p
    }

    #[test]
    fn test_expr_doc_filter_propagates_doc_fetch_errors() {
        let filter = ExprDocFilter::new(
            FilterExpr::AlwaysTrue,
            Arc::new(|_| Err(Status::io_error("forward fetch failed"))),
            Arc::new(roaring::RoaringTreemap::new()),
            None,
        );

        let err = filter.is_valid(1).unwrap_err();
        assert!(
            err.message.contains("forward fetch failed"),
            "expected fetch error to propagate, got {err:?}"
        );
    }

    #[test]
    fn test_invert_prefilter_plan_and_or_semantics() {
        // Fake lookup: field "a" has doc IDs {1,2}; field "b" has {2,3}.
        let lookup_eq = |field: &str, _value: &Value| -> ZResult<Option<roaring::RoaringTreemap>> {
            let mut bm = roaring::RoaringTreemap::new();
            match field {
                "a" => { bm.insert(1); bm.insert(2); Ok(Some(bm)) }
                "b" => { bm.insert(2); bm.insert(3); Ok(Some(bm)) }
                _ => Ok(None),
            }
        };

        // Pull the planner out via the inner function by reconstructing it
        // (kept here as a regression check for correctness of subset/superset rules).
        fn plan_for(
            expr: &FilterExpr,
            lookup_eq: &dyn Fn(&str, &Value) -> ZResult<Option<roaring::RoaringTreemap>>,
        ) -> ZResult<(Option<roaring::RoaringTreemap>, bool)> {
            // Mirror PersistedSegment::invert_prefilter_plan semantics.
            fn inner(
                expr: &FilterExpr,
                lookup_eq: &dyn Fn(&str, &Value) -> ZResult<Option<roaring::RoaringTreemap>>,
            ) -> ZResult<InvertPrefilterPlan> {
                match expr {
                    FilterExpr::Compare { field, op, value } => {
                        if *op != CompareOp::Equal { return Ok(InvertPrefilterPlan::none()); }
                        let Some(bm) = lookup_eq(field, value)? else { return Ok(InvertPrefilterPlan::none()); };
                        Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                    }
                    FilterExpr::And(a, b) => {
                        let pa = inner(a, lookup_eq)?;
                        let pb = inner(b, lookup_eq)?;
                        let allowlist = match (pa.allowlist, pb.allowlist) {
                            (None, None) => None,
                            (Some(x), None) => Some(x),
                            (None, Some(y)) => Some(y),
                            (Some(mut x), Some(y)) => { x &= y; Some(x) }
                        };
                        Ok(InvertPrefilterPlan { allowlist, exact: pa.exact && pb.exact })
                    }
                    FilterExpr::Or(a, b) => {
                        let pa = inner(a, lookup_eq)?;
                        let pb = inner(b, lookup_eq)?;
                        match (pa.allowlist, pb.allowlist) {
                            (Some(mut x), Some(y)) => { x |= y; Ok(InvertPrefilterPlan { allowlist: Some(x), exact: pa.exact && pb.exact }) }
                            _ => Ok(InvertPrefilterPlan::none()),
                        }
                    }
                    _ => Ok(InvertPrefilterPlan::none()),
                }
            }
            let p = inner(expr, lookup_eq)?;
            Ok((p.allowlist, p.exact))
        }

        let expr_and = FilterExpr::And(
            Box::new(FilterExpr::Compare { field: "a".to_string(), op: CompareOp::Equal, value: Value::I32(1) }),
            Box::new(FilterExpr::Compare { field: "b".to_string(), op: CompareOp::Equal, value: Value::I32(1) }),
        );
        let (bm_and, exact_and) = plan_for(&expr_and, &lookup_eq).unwrap();
        assert!(exact_and);
        let bm_and = bm_and.unwrap();
        assert!(bm_and.contains(2));
        assert!(!bm_and.contains(1));
        assert!(!bm_and.contains(3));

        let expr_or = FilterExpr::Or(
            Box::new(FilterExpr::Compare { field: "a".to_string(), op: CompareOp::Equal, value: Value::I32(1) }),
            Box::new(FilterExpr::Compare { field: "b".to_string(), op: CompareOp::Equal, value: Value::I32(1) }),
        );
        let (bm_or, exact_or) = plan_for(&expr_or, &lookup_eq).unwrap();
        assert!(exact_or);
        let bm_or = bm_or.unwrap();
        assert!(bm_or.contains(1));
        assert!(bm_or.contains(2));
        assert!(bm_or.contains(3));
    }

    #[test]
    fn test_invert_prefilter_plan_ratio_uses_doc_count_and_array_length_is_unbounded() {
        let cfg = crate::config::global_config();
        if cfg.invert_to_forward_scan_ratio == 0.0 {
            // Ratio=0 degenerates into "always forward"; this test asserts the
            // doc_count-vs-span boundary behavior and is meaningless under 0.
            return;
        }

        let base = temp_base_dir("ratio_doc_count");

        let inv = InvertIndexParams { enable_range_optimization: true, enable_extended_wildcard: false };
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("x", DataType::Int64).with_index(IndexParams::Invert(inv.clone())))
            .with_field(FieldSchema::new("arr", DataType::ArrayInt32).with_index(IndexParams::Invert(inv)));

        // Insert a small number of docs with a deliberately sparse doc_id span.
        // We choose the max doc_id span so that (span * ratio) comfortably exceeds
        // the number of matching docs, ensuring the span-based heuristic would
        // keep the inverted allowlist.
        let doc_count: u64 = 10;
        let hits: u64 = doc_count;
        let ratio = cfg.invert_to_forward_scan_ratio as f64;
        let span_docs = (((hits + 1) as f64) / ratio).ceil() as u64 + 100;
        let sparse_max_doc_id = span_docs.saturating_sub(1);

        let mut seg = WritingSegment::new_with_invert(1, schema, &base).unwrap();
        for i in 0..(doc_count - 1) {
            seg.insert(
                i,
                Doc::new(format!("pk{i}"))
                    .set("x", i as i64)
                    .set("arr", Value::ArrayI32(vec![0i32; (i as usize) % 3])),
            )
            .unwrap();
        }
        seg.insert(
            sparse_max_doc_id,
            Doc::new("pk_last")
                .set("x", (doc_count - 1) as i64)
                .set("arr", Value::ArrayI32(vec![1i32, 2, 3])),
        )
        .unwrap();

        let meta = seg
            .dump(&base, finch_types::FileFormat::ArrowIpc)
            .unwrap();
        drop(seg); // close redb handles before opening persisted indexes

        assert_eq!(meta.doc_count, doc_count);
        assert_eq!(meta.min_doc_id, 0);
        assert_eq!(meta.max_doc_id, sparse_max_doc_id);

        let persisted = PersistedSegment::open(&meta).unwrap();

        // Scalar range: doc_count-based ratio rule should skip building an allowlist
        // for a large hit set (falls back to forward scan).
        let plan_x = persisted
            .invert_prefilter_plan(&FilterExpr::Compare {
                field: "x".to_string(),
                op: CompareOp::GreaterEqual,
                value: Value::I64(0),
            })
            .unwrap();
        assert!(plan_x.allowlist.is_none(), "expected forward-scan fallback for range prefilter");
        assert!(!plan_x.exact);

        // array_length(...) comparisons should not be subject to the ratio bound.
        let plan_arr = persisted
            .invert_prefilter_plan(&FilterExpr::ArrayLengthCompare {
                field: "arr".to_string(),
                op: CompareOp::GreaterEqual,
                len: 0,
            })
            .unwrap();
        assert!(plan_arr.exact);
        let al = plan_arr.allowlist.expect("expected unbounded allowlist for array_length");
        assert_eq!(al.len(), doc_count);

        drop(persisted);
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn test_brute_force_by_keys_threshold_uses_doc_count_not_doc_id_span() {
        let cfg = crate::config::global_config();
        if cfg.brute_force_by_keys_ratio == 0.0 {
            // Ratio=0 disables bf-by-keys, so doc_count vs span can't be observed.
            return;
        }

        let base = temp_base_dir("bf_by_keys_doc_count");

        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("x", DataType::Int64).with_index(IndexParams::Invert(
                InvertIndexParams::default(),
            )))
            .with_field(FieldSchema::new("v", DataType::VectorFp32).with_dimension(1));

        // Sparse span to make (doc_id span * ratio) much larger than (doc_count * ratio).
        let doc_count: u64 = 10;
        let sparse_max_doc_id: u64 = 1000;

        let mut seg = WritingSegment::new_with_invert(1, schema, &base).unwrap();
        for i in 0..(doc_count - 1) {
            seg.insert(
                i,
                Doc::new(format!("pk{i}"))
                    .set("x", i as i64)
                    .set("v", vec![i as f32]),
            )
            .unwrap();
        }
        seg.insert(
            sparse_max_doc_id,
            Doc::new("pk_last")
                .set("x", (doc_count - 1) as i64)
                .set("v", vec![(doc_count - 1) as f32]),
        )
        .unwrap();

        let meta = seg
            .dump(&base, finch_types::FileFormat::ArrowIpc)
            .unwrap();
        drop(seg);

        let persisted = PersistedSegment::open(&meta).unwrap();

        // Attach a FLAT index with dim=1, then issue a query with dim=2.
        // If bf-by-keys triggers, we return `Ok([])` (forward distance returns None on dim mismatch).
        // If bf-by-keys does NOT trigger, the index search path is taken and returns an error.
        let params = FlatIndexParams::new(MetricType::L2);
        let builder = FlatBuilder::new(1, params.clone());
        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();
        let searcher = FlatSearcher::load(&storage, &params).unwrap();
        persisted.add_vector_index("v".to_string(), VectorIndex::Flat(searcher));

        // Allowlist size=5 is:
        // - <= (doc_id span * ratio) for any reasonable span (old, buggy behavior => bf-by-keys triggers)
        // - > (doc_count * ratio) with doc_count=10 and default ratio=0.1 (new behavior => no bf-by-keys)
        let filter = FilterExpr::InList {
            field: "x".to_string(),
            values: vec![
                Value::I64(0),
                Value::I64(1),
                Value::I64(2),
                Value::I64(3),
                Value::I64(4),
            ],
            negated: false,
        };

        let res = persisted.search_vectors(
            "v",
            &[0.0, 1.0], // dim mismatch vs index dim=1
            3,
            None,
            false,
            Arc::new(roaring::RoaringTreemap::new()),
            Some(&filter),
            MetricType::L2,
        );
        assert!(res.is_err(), "expected index-search path (no bf-by-keys) when threshold uses doc_count");

        drop(persisted);
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn test_file_storage_reader_honors_enable_mmap_flag() {
        use finch_core::algorithm::flat::StorageReader as _;

        let dir = std::env::temp_dir().join(format!(
            "finch_test_file_storage_reader_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("META"), b"abc").unwrap();

        let r = FileStorageReader::new(&dir, false);
        let seg = r.read_segment("META").unwrap();
        assert!(
            !matches!(seg, SegmentBytes::Mmap(_)),
            "expected non-mmap segment bytes when enable_mmap=false"
        );
    }
}
