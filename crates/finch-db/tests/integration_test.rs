//! Integration tests for finch vector database

use std::sync::Arc;
use finch_types::{
    AddColumnOptions, AlterColumnOptions, CollectionOptions, CollectionSchema,
    CreateIndexOptions, DataType, FieldSchema, FlatIndexParams, GroupByVectorQuery,
    HnswIndexParams, InvertIndexParams, IvfIndexParams, IndexParams, MetricType,
    OptimizeOptions, QuantizeType, QueryParams, StatusCode, VectorQuery, MAX_DOC_COUNT_PER_SEGMENT,
    MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD, Doc, Value,
    SYS_GLOBAL_DOC_ID, SYS_LOCAL_ROW_ID, SYS_SCORE, SYS_USER_ID, FINCH_IPC_DOC_ID,
};
use finch_db::Collection;
use finch_db::invert::InvertIndex;
use half::f16;
use std::sync::atomic::{AtomicU64, Ordering};

fn temp_dir(name: &str) -> std::path::PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("finch_test_{}_{}_{}", name, std::process::id(), n));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn basic_schema(dim: usize) -> CollectionSchema {
    CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(dim))
        .with_field(FieldSchema::new("label", DataType::String))
}

fn make_doc(pk: &str, vec: Vec<f32>, label: &str) -> Doc {
    Doc::new(pk).set("emb", vec).set("label", label)
}

// ── Lifecycle ─────────────────────────────────────────────────────────────────

#[test]
fn test_collection_lifecycle() {
    let path = temp_dir("lifecycle");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default())
        .expect("create_and_open");

    let stats = col.stats().expect("stats");
    assert_eq!(stats.doc_count, 0);
    assert_eq!(stats.segment_count, 1);

    // Double-create should fail
    let schema2 = basic_schema(4);
    assert!(Collection::create_and_open(&path, schema2, CollectionOptions::default()).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_destroy_removes_collection_dir() {
    let path = temp_dir("destroy");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default())
        .expect("create_and_open");
    assert!(path.exists());

    let col = match Arc::try_unwrap(col) {
        Ok(col) => col,
        Err(_) => panic!("collection should have a single Arc owner in this test"),
    };
    col.destroy().expect("destroy should succeed");
    assert!(!path.exists());
}

#[test]
fn test_open_missing() {
    let path = temp_dir("missing");
    assert!(Collection::open(&path, CollectionOptions::default()).is_err());
}

#[test]
fn test_open_empty_dir_fails() {
    let path = temp_dir("empty_dir");
    std::fs::create_dir_all(&path).unwrap();
    assert!(Collection::open(&path, CollectionOptions::default()).is_err());
}

#[test]
fn test_open_fails_when_segment_forward_store_is_missing() {
    fn find_forward_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return; };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.is_dir() {
                find_forward_files(&path, out);
            } else if path.file_name().and_then(|s| s.to_str()) == Some("forward.arrow") {
                out.push(path);
            }
        }
    }

    let path = temp_dir("open_corrupt_forward");
    let schema = CollectionSchema::new("corruption")
        .with_field(
            FieldSchema::new("id", DataType::Int64).with_index(IndexParams::Invert(InvertIndexParams {
                enable_range_optimization: true,
                enable_extended_wildcard: false,
            })),
        )
        .with_field(FieldSchema::new("name", DataType::String).with_index(IndexParams::Invert(
            InvertIndexParams {
                enable_range_optimization: false,
                enable_extended_wildcard: false,
            },
        )))
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(8)
                .with_index(IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let docs = vec![Doc::new("d1")
        .set("id", 1i64)
        .set("name", "test")
        .set("emb", vec![0.1f32, 0.2, 0.0, 0.3, 0.0, 0.0, 0.4, 0.0])];
    let st = col.insert(docs).unwrap();
    assert!(
        st.iter().all(|s| s.is_ok()),
        "expected insert to succeed, got statuses: {st:?}"
    );
    col.flush().unwrap();
    drop(col);

    let mut forwards = Vec::new();
    find_forward_files(&path, &mut forwards);
    assert!(!forwards.is_empty(), "expected at least one forward.arrow file");

    std::fs::remove_file(&forwards[0]).unwrap();

    assert!(Collection::open(&path, CollectionOptions::default()).is_err());
}

#[test]
fn test_open_fails_when_segment_invert_index_is_missing() {
    let path = temp_dir("open_corrupt_invert");
    let schema = CollectionSchema::new("corruption")
        .with_field(
            FieldSchema::new("id", DataType::Int64).with_index(IndexParams::Invert(InvertIndexParams {
                enable_range_optimization: true,
                enable_extended_wildcard: false,
            })),
        )
        .with_field(FieldSchema::new("name", DataType::String).with_index(IndexParams::Invert(
            InvertIndexParams {
                enable_range_optimization: false,
                enable_extended_wildcard: false,
            },
        )))
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(8)
                .with_index(IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let docs = vec![Doc::new("d1")
        .set("id", 1i64)
        .set("name", "test")
        .set("emb", vec![0.1f32, 0.2, 0.0, 0.3, 0.0, 0.0, 0.4, 0.0])];
    let st = col.insert(docs).unwrap();
    assert!(st.iter().all(|s| s.is_ok()));
    col.flush().unwrap();
    drop(col);

    // Persisted segment layout is deterministic: seg_{id}/{field}_invert
    let invert_dir = path.join("seg_0").join("name_invert");
    assert!(invert_dir.exists(), "expected invert dir at {invert_dir:?}");
    std::fs::remove_dir_all(&invert_dir).unwrap();

    assert!(Collection::open(&path, CollectionOptions::default()).is_err());
}

#[test]
fn test_open_fails_when_segment_vector_index_is_missing() {
    let path = temp_dir("open_corrupt_vector_index");
    let schema = CollectionSchema::new("corruption")
        .with_field(FieldSchema::new("id", DataType::Int64))
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(8)
                .with_index(IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let docs = vec![Doc::new("d1")
        .set("id", 1i64)
        .set("emb", vec![0.1f32, 0.2, 0.0, 0.3, 0.0, 0.0, 0.4, 0.0])];
    let st = col.insert(docs).unwrap();
    assert!(st.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // Build persisted vector indexes (reference parity: optimize builds declared schema indexes).
    col.optimize(OptimizeOptions::default()).unwrap();
    drop(col);

    let idx_dir = path.join("seg_0").join("idx_emb");
    assert!(idx_dir.exists(), "expected vector index dir at {idx_dir:?}");
    std::fs::remove_dir_all(&idx_dir).unwrap();

    assert!(Collection::open(&path, CollectionOptions::default()).is_err());
}

#[test]
fn test_scalar_only_collection_lifecycle_fetch_and_sql() {
    let path = temp_dir("scalar_only");
    let schema = CollectionSchema::new("state")
        .with_field(FieldSchema::new("kind", DataType::String))
        .with_field(FieldSchema::new("counter", DataType::Int64))
        .with_field(FieldSchema::new("active", DataType::Bool));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let docs = vec![
        Doc::new("s1")
            .set("kind", "session")
            .set("counter", 1i64)
            .set("active", true),
        Doc::new("s2")
            .set("kind", "session")
            .set("counter", 2i64)
            .set("active", false),
    ];
    let st = col.insert(docs).unwrap();
    assert!(st.iter().all(|s| s.is_ok()), "expected insert to succeed, got {st:?}");

    let fetched = col.fetch(vec!["s1".to_string(), "s2".to_string()]).unwrap();
    assert_eq!(fetched.len(), 2);
    assert_eq!(
        fetched.get("s1").and_then(|d| d.get("kind")),
        Some(&Value::String("session".to_string()))
    );
    assert_eq!(fetched.get("s2").and_then(|d| d.get("counter")), Some(&Value::I64(2)));

    let sql = col
        .query_sql("SELECT kind, counter FROM state WHERE counter = 2 LIMIT 10")
        .unwrap();
    assert_eq!(sql.len(), 1);
    assert_eq!(sql[0].pk, "s2");
    assert_eq!(sql[0].get("kind"), Some(&Value::String("session".to_string())));
    assert_eq!(sql[0].get("counter"), Some(&Value::I64(2)));

    col.flush().unwrap();
    drop(col);

    let reopened = Collection::open(&path, CollectionOptions::default()).unwrap();
    let fetched = reopened.fetch(vec!["s2".to_string()]).unwrap();
    assert_eq!(fetched.len(), 1);
    assert_eq!(fetched.get("s2").and_then(|d| d.get("active")), Some(&Value::Bool(false)));
}

#[test]
fn test_open_fails_when_delete_bitmap_missing_for_manifest_suffix() {
    let path = temp_dir("open_missing_delete_bitmap");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0")])
        .unwrap();

    // Advance delete suffix to 1 and remove suffix 0 (reference parity: delete() snapshots).
    let st = col.delete(vec!["d0".to_string()]).unwrap();
    assert!(st.iter().all(|s| s.is_ok()), "expected delete to succeed, got {st:?}");
    drop(col);

    let delete_1 = path.join("delete_1.bitmap");
    assert!(delete_1.exists(), "expected delete snapshot at {delete_1:?}");
    std::fs::remove_file(&delete_1).unwrap();

    assert!(Collection::open(&path, CollectionOptions::default()).is_err());
}

#[test]
fn test_open_fails_when_latest_manifest_is_corrupt_even_if_previous_exists() {
    // VersionManager recovery loads only the max-id manifest. If it's corrupt,
    // open fails even if an older manifest exists.
    let path = temp_dir("open_corrupt_manifest_fallback");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let st = col
        .insert(vec![make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0")])
        .unwrap();
    assert!(st.iter().all(|s| s.is_ok()));
    col.flush().unwrap();
    drop(col);

    let manifest_1 = path.join("manifest.1");
    assert!(manifest_1.exists(), "expected manifest.1 to exist");

    // Recreate an older manifest on disk to simulate the crash window where both remain.
    let bytes = std::fs::read(&manifest_1).unwrap();
    let manifest_0 = path.join("manifest.0");
    std::fs::write(&manifest_0, &bytes).unwrap();
    assert!(manifest_0.exists());

    // Corrupt the newest manifest.
    std::fs::write(&manifest_1, b"\x00").unwrap();

    assert!(Collection::open(&path, CollectionOptions::default()).is_err());

    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_open_ignores_leftover_manifest_tmp_file() {
    // Crash window: `manifest.tmp` may exist if the process died between writing tmp and renaming.
    // Open should ignore it and load the latest valid rolling manifest.
    let path = temp_dir("open_manifest_tmp_leftover");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let st = col
        .insert(vec![make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0")])
        .unwrap();
    assert!(st.iter().all(|s| s.is_ok()));
    col.flush().unwrap();
    drop(col);

    // Leave a junk tmp file behind.
    std::fs::write(path.join("manifest.tmp"), b"junk").unwrap();

    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_open_ignores_orphan_segment_dirs_not_in_manifest() {
    let path = temp_dir("open_orphan_seg_dir");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0")])
        .unwrap();
    col.flush().unwrap();
    drop(col);

    // Create an orphan segment directory that is not referenced by the manifest.
    let orphan = path.join("seg_9999");
    std::fs::create_dir_all(&orphan).unwrap();
    // A junk forward store should not affect open because open enumerates from manifest.
    std::fs::write(orphan.join("forward.arrow"), b"junk").unwrap();

    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_collection_path_validation_matches_reference() {
    let base = temp_dir("path_val");
    std::fs::create_dir_all(&base).unwrap();

    let good = base.join("ok_subdir");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));
    let col = Collection::create_and_open(&good, schema, CollectionOptions::default()).unwrap();
    drop(col);

    #[cfg(windows)]
    {
        let good_backslash = std::path::PathBuf::from(format!("{}\\ok_backslash", base.display()));
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));
        let col = Collection::create_and_open(
            &good_backslash,
            schema,
            CollectionOptions::default(),
        )
        .unwrap();
        drop(col);
    }

    let bad = base.join("bad dir"); // contains space
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));
    let err = match Collection::create_and_open(&bad, schema, CollectionOptions::default()) {
        Ok(_) => panic!("expected create_and_open to reject invalid path"),
        Err(e) => e,
    };
    assert!(err.message.contains("collection path"), "err={err:?}");

    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn test_schema_rejects_reserved_system_and_internal_names() {
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new(SYS_USER_ID, DataType::Int32));
    let err = schema.validate().unwrap_err();
    assert!(err.message.contains("reserved"), "err={err:?}");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new(FINCH_IPC_DOC_ID, DataType::Int32));
    let err = schema.validate().unwrap_err();
    assert!(err.message.contains("reserved"), "err={err:?}");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new(SYS_SCORE, DataType::Float32));
    let err = schema.validate().unwrap_err();
    assert!(err.message.contains("reserved"), "err={err:?}");

    // reference SQL engine internal/planner columns must also be reserved.
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("_finch_vector", DataType::Bytes));
    let err = schema.validate().unwrap_err();
    assert!(err.message.contains("reserved"), "err={err:?}");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("_finch_group_id", DataType::String));
    let err = schema.validate().unwrap_err();
    assert!(err.message.contains("reserved"), "err={err:?}");
}

// ── Insert / Query ─────────────────────────────────────────────────────────────

#[test]
fn test_insert_and_query_writing_segment() {
    let path = temp_dir("insert_query");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs = vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "alpha"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "beta"),
        make_doc("d3", vec![0.0, 0.0, 1.0, 0.0], "gamma"),
    ];
    let statuses = col.insert(docs).unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()), "all inserts should succeed");

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 3);

    // Nearest to [1,0,0,0] should be d1
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_system_columns_work_in_filters_and_sql_queries() {
    let path = temp_dir("system_cols_sql");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Force two persisted segments: [0,1] then [2,3].
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
    ]).unwrap();
    col.flush().unwrap();
    col.insert(vec![
        make_doc("d2", vec![0.0, 0.0, 1.0, 0.0], "d2"),
        make_doc("d3", vec![0.0, 0.0, 0.0, 1.0], "d3"),
    ]).unwrap();
    col.flush().unwrap();

    // Filter on _finch_uid_ (primary key).
	    let q = VectorQuery {
	        topk: 10,
	        field_name: String::new(),
	        id: None,
	        query_vector: Vec::new(),
	        query_vector_u32: Vec::new(),
	        query_vector_u64: Vec::new(),
	        sparse_indices: Vec::new(),
	        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_USER_ID} = 'd2'")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(Vec::new()),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d2");
    assert_eq!(res[0].doc_id, 2);

    // Filter on _finch_g_doc_id_.
	    let q = VectorQuery {
	        topk: 10,
	        field_name: String::new(),
	        id: None,
	        query_vector: Vec::new(),
	        query_vector_u32: Vec::new(),
	        query_vector_u64: Vec::new(),
	        sparse_indices: Vec::new(),
	        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_GLOBAL_DOC_ID} >= 3")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(Vec::new()),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d3");
    assert_eq!(res[0].doc_id, 3);

    // Filter on _finch_row_id_ should match row 0 in each segment => doc_id 0 and 2.
	    let q = VectorQuery {
	        topk: 10,
	        field_name: String::new(),
	        id: None,
	        query_vector: Vec::new(),
	        query_vector_u32: Vec::new(),
	        query_vector_u64: Vec::new(),
	        sparse_indices: Vec::new(),
	        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_LOCAL_ROW_ID} = 0")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(Vec::new()),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    let ids: Vec<u64> = res.iter().map(|d| d.doc_id).collect();
    assert_eq!(ids, vec![0, 2]);

    // SQL surface: project system columns into fields, and support vector condition.
    let res = col.query_sql(&format!(
        "SELECT {SYS_USER_ID}, {SYS_LOCAL_ROW_ID}, {SYS_GLOBAL_DOC_ID} FROM test WHERE {SYS_LOCAL_ROW_ID} = 0 LIMIT 10"
    )).unwrap();
    assert_eq!(res.len(), 2);
    for d in &res {
        assert_eq!(d.fields.get(SYS_USER_ID).and_then(|v| v.as_str()), Some(d.pk.as_str()));
        assert!(matches!(d.fields.get(SYS_LOCAL_ROW_ID), Some(Value::U64(0))));
        assert!(matches!(d.fields.get(SYS_GLOBAL_DOC_ID), Some(Value::U64(x)) if *x == d.doc_id));
    }

    let res = col.query_sql("SELECT _finch_uid_ FROM test WHERE emb = [1,0,0,0] LIMIT 1").unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d0");
    assert_eq!(res[0].fields.get(SYS_USER_ID).and_then(|v| v.as_str()), Some("d0"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_row_id_semantics_match_reference_after_optimize_rebuild_compaction() {
    // reference `_finch_row_id_` is a segment-local row index (0..doc_count-1).
    // When optimize runs in "rebuild" mode (drop deletes), global doc_ids can
    // become sparse within the output segment; `_finch_row_id_` must remain
    // dense and reflect the row order within the rebuilt segment.
    let path = temp_dir("row_id_rebuild_compaction");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col
        .insert(vec![
            make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
            make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
            make_doc("d2", vec![0.0, 0.0, 1.0, 0.0], "d2"),
            make_doc("d3", vec![0.0, 0.0, 0.0, 1.0], "d3"),
            make_doc("d4", vec![1.0, 1.0, 0.0, 0.0], "d4"),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // Delete 2/5 docs => delete ratio 40% (> 30%), so optimize should rebuild.
    let dels = col.delete(vec!["d1".to_string(), "d3".to_string()]).unwrap();
    assert!(dels.iter().all(|s| s.is_ok()));

    col.optimize(OptimizeOptions::default()).unwrap();

    // Filter-only scan: ensure `_finch_row_id_` is dense and matches doc-id order rank.
	    let q = VectorQuery {
	        topk: 10,
	        field_name: String::new(),
	        id: None,
	        query_vector: Vec::new(),
	        query_vector_u32: Vec::new(),
	        query_vector_u64: Vec::new(),
	        sparse_indices: Vec::new(),
	        sparse_values: Vec::new(),
        filter: None,
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(vec![
            SYS_GLOBAL_DOC_ID.to_string(),
            SYS_LOCAL_ROW_ID.to_string(),
        ]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    let mut pairs: Vec<(u64, u64)> = res
        .iter()
        .map(|d| {
            let row_id = match d.fields.get(SYS_LOCAL_ROW_ID) {
                Some(Value::U64(v)) => *v,
                other => panic!("expected _finch_row_id_ to be U64, got {other:?}"),
            };
            (d.doc_id, row_id)
        })
        .collect();
    pairs.sort_by_key(|(doc_id, _)| *doc_id);
    assert_eq!(pairs, vec![(0, 0), (2, 1), (4, 2)]);

    // Filter by row_id should use the rebuilt segment-local row index.
	    let q = VectorQuery {
	        topk: 10,
	        field_name: String::new(),
	        id: None,
	        query_vector: Vec::new(),
	        query_vector_u32: Vec::new(),
	        query_vector_u64: Vec::new(),
	        sparse_indices: Vec::new(),
	        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_LOCAL_ROW_ID} = 1")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(vec![
            SYS_GLOBAL_DOC_ID.to_string(),
            SYS_LOCAL_ROW_ID.to_string(),
        ]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].doc_id, 2);
    assert!(matches!(res[0].fields.get(SYS_LOCAL_ROW_ID), Some(Value::U64(1))));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_rebuild_creates_new_segment_and_removes_old_segment_dirs() {
    use finch_db::version::VersionManager;

    let path = temp_dir("optimize_rebuild_segment_ids");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let st = col
        .insert(vec![
            make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
            make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
            make_doc("d2", vec![0.0, 0.0, 1.0, 0.0], "d2"),
            make_doc("d3", vec![0.0, 0.0, 0.0, 1.0], "d3"),
            make_doc("d4", vec![1.0, 1.0, 0.0, 0.0], "d4"),
        ])
        .unwrap();
    assert!(st.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    assert!(path.join("seg_0").exists(), "expected persisted seg_0 after flush");

    // Trigger rebuild mode by exceeding the delete ratio threshold.
    let dels = col.delete(vec!["d1".to_string(), "d3".to_string()]).unwrap();
    assert!(dels.iter().all(|s| s.is_ok()));
    col.optimize(OptimizeOptions::default()).unwrap();
    drop(col);

    // rebuild compaction writes new segment ids and removes old persisted segment dirs.
    assert!(!path.join("seg_0").exists(), "expected old seg_0 to be removed");

    let vm = VersionManager::load(&path).unwrap();
    let v = vm.current();
    assert_eq!(v.persisted_segments.len(), 1, "expected single rebuilt output segment");
    let out_id = v.persisted_segments[0].segment_id;
    assert!(out_id >= 2, "expected rebuilt segment id to be >= 2, got {out_id}");
    assert!(path.join(format!("seg_{out_id}")).exists());

    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_row_id_semantics_preserve_holes_when_optimize_does_not_rebuild() {
    // When delete ratio is below the rebuild threshold, optimize should not drop deleted docs.
    // `_finch_row_id_` should remain the segment-local row index and therefore preserve holes for
    // deleted rows (reference behavior).
    let path = temp_dir("row_id_no_rebuild_holes");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col
        .insert(vec![
            make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
            make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
            make_doc("d2", vec![0.0, 0.0, 1.0, 0.0], "d2"),
            make_doc("d3", vec![0.0, 0.0, 0.0, 1.0], "d3"),
            make_doc("d4", vec![1.0, 1.0, 0.0, 0.0], "d4"),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // Delete 1/5 docs => delete ratio 20% (<= 30%), so optimize should not rebuild.
    let dels = col.delete(vec!["d1".to_string()]).unwrap();
    assert!(dels.iter().all(|s| s.is_ok()));

    col.optimize(OptimizeOptions::default()).unwrap();

	    let q = VectorQuery {
	        topk: 10,
	        field_name: String::new(),
	        id: None,
	        query_vector: Vec::new(),
	        query_vector_u32: Vec::new(),
	        query_vector_u64: Vec::new(),
	        sparse_indices: Vec::new(),
	        sparse_values: Vec::new(),
        filter: None,
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(vec![
            SYS_GLOBAL_DOC_ID.to_string(),
            SYS_LOCAL_ROW_ID.to_string(),
        ]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    let mut pairs: Vec<(u64, u64)> = res
        .iter()
        .map(|d| {
            let row_id = match d.fields.get(SYS_LOCAL_ROW_ID) {
                Some(Value::U64(v)) => *v,
                other => panic!("expected _finch_row_id_ to be U64, got {other:?}"),
            };
            (d.doc_id, row_id)
        })
        .collect();
    pairs.sort_by_key(|(doc_id, _)| *doc_id);
    assert_eq!(pairs, vec![(0, 0), (2, 2), (3, 3), (4, 4)]);

    // Deleted row_id should return no docs.
	    let q = VectorQuery {
	        topk: 10,
	        field_name: String::new(),
	        id: None,
	        query_vector: Vec::new(),
	        query_vector_u32: Vec::new(),
	        query_vector_u64: Vec::new(),
	        sparse_indices: Vec::new(),
	        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_LOCAL_ROW_ID} = 1")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(vec![SYS_LOCAL_ROW_ID.to_string()]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert!(res.is_empty());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vectorquery_output_fields_support_system_columns() {
    let path = temp_dir("system_cols_output_fields");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
    ])
    .unwrap();
    col.flush().unwrap();

	    let q = VectorQuery {
	        topk: 10,
	        field_name: String::new(),
	        id: None,
	        query_vector: Vec::new(),
	        query_vector_u32: Vec::new(),
	        query_vector_u64: Vec::new(),
	        sparse_indices: Vec::new(),
	        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_GLOBAL_DOC_ID} >= 0")),
        include_vector: false,
        include_doc_id: false, // should be upgraded internally due to system columns
        output_fields: Some(vec![
            SYS_USER_ID.to_string(),
            SYS_LOCAL_ROW_ID.to_string(),
            SYS_GLOBAL_DOC_ID.to_string(),
            SYS_SCORE.to_string(),
        ]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 2);
    for d in &res {
        assert_eq!(d.fields.get(SYS_USER_ID).and_then(|v| v.as_str()), Some(d.pk.as_str()));
        assert!(matches!(d.fields.get(SYS_GLOBAL_DOC_ID), Some(Value::U64(x)) if *x == d.doc_id));
        // With a single persisted segment, row_id == doc_id.
        assert!(matches!(d.fields.get(SYS_LOCAL_ROW_ID), Some(Value::U64(x)) if *x == d.doc_id));
        assert!(matches!(d.fields.get(SYS_SCORE), Some(Value::F32(x)) if *x == 0.0));
    }

    let mut q = VectorQuery::new("emb", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    q.output_fields = Some(vec![SYS_SCORE.to_string()]);
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 2);
    for d in &res {
        let Some(Value::F32(s)) = d.fields.get(SYS_SCORE) else {
            panic!("expected {SYS_SCORE} in fields: {d:?}");
        };
        assert!((*s - d.score).abs() <= 1e-6, "score mismatch: field={s} member={} doc={d:?}", d.score);
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_keyword_identifiers_and_aliases_are_handled_like_reference_dialect() {
    let path = temp_dir("sql_keyword_ident_alias");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("or", DataType::Int64))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col.insert(vec![
        Doc::new("d0")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("or", 1i64)
            .set("label", "d0"),
        Doc::new("d1")
            .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
            .set("or", 2i64)
            .set("label", "d1"),
    ])
    .unwrap();
    assert!(
        statuses.iter().all(|s| s.is_ok()),
        "expected insert to succeed, got statuses: {statuses:?}"
    );
    col.flush().unwrap();

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    let d1 = fetched.get("d1").expect("d1 should exist");
    assert!(matches!(d1.fields.get("or"), Some(Value::I64(2))), "d1={d1:?}");

    // Sanity-check persisted-segment filtering for keyword field names.
    let direct = col
        .query(VectorQuery::new("", Vec::<f32>::new(), 10).with_filter("or = 2").with_output_fields(vec!["or".to_string()]))
        .unwrap();
    assert_eq!(direct.len(), 1);
    assert!(matches!(direct[0].fields.get("or"), Some(Value::I64(2))));

    // Keyword identifier ("or") should be usable as a field name.
    let res = col
        .query_sql("SELECT or FROM test WHERE or = 2 LIMIT 10")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert!(matches!(res[0].fields.get("or"), Some(Value::I64(2))));

    // Scalar alias should rename the output field when not selecting '*'.
    let res = col
        .query_sql("SELECT label AS l FROM test WHERE or = 1 LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].fields.get("l").and_then(|v| v.as_str()), Some("d0"));
    assert!(!res[0].fields.contains_key("label"));

    // Asterisk + alias should keep the original column and add the alias.
    let res = col
        .query_sql("SELECT *, label AS l FROM test WHERE or = 1 LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].fields.get("label").and_then(|v| v.as_str()), Some("d0"));
    assert_eq!(res[0].fields.get("l").and_then(|v| v.as_str()), Some("d0"));

    // Vector alias should rename the vector output field.
    let res = col
        .query_sql("SELECT emb AS e FROM test WHERE _finch_uid_ = 'd0' LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert!(!res[0].fields.contains_key("emb"));
    assert!(matches!(res[0].fields.get("e"), Some(Value::VecF32(v)) if v.len() == 4));

    // System column alias.
    let res = col
        .query_sql("SELECT _finch_uid_ AS u FROM test WHERE _finch_uid_ = 'd1' LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].fields.get("u").and_then(|v| v.as_str()), Some("d1"));
    assert!(!res[0].fields.contains_key(SYS_USER_ID));

    // Table name mismatch should be rejected.
    let err = col
        .query_sql("SELECT * FROM other WHERE or = 1 LIMIT 1")
        .unwrap_err();
    assert!(err.code == StatusCode::InvalidArgument);
    assert!(err.message.contains("table not found"), "err={err:?}");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_and_filter_accept_leading_digit_and_dash_identifiers_like_reference() {
    // REGULAR_ID allows identifiers starting with digits and containing '-'.
    // This test mirrors `reference/tests/db/sqlengine/query_info_test.cc` which uses
    // `1collection` and `1-dash_score_field` in filters.
    let path = temp_dir("sql_leading_digit_dash_ident");
    let schema = CollectionSchema::new("1collection")
        .with_field(FieldSchema::new("name", DataType::Uint32))
        .with_field(FieldSchema::new("1-dash_score_field", DataType::String))
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(2));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            Doc::new("d0")
                .set("name", 1u32)
                .set("1-dash_score_field", "nope")
                .set("emb", vec![0.0f32, 0.0]),
            Doc::new("d1")
                .set("name", 4u32)
                .set("1-dash_score_field", "test")
                .set("emb", vec![0.0f32, 0.0]),
            Doc::new("d2")
                .set("name", 10u32)
                .set("1-dash_score_field", "nope")
                .set("emb", vec![0.0f32, 0.0]),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // Filter parsing: ensure the dash identifier is treated as a field, not arithmetic.
    let docs = col
        .query(
            VectorQuery::new("", Vec::<f32>::new(), 10).with_filter(
                "name < 3 OR name = 4 OR 1-dash_score_field = 'test'",
            ),
        )
        .unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].pk, "d0");
    assert_eq!(docs[1].pk, "d1");

    // SQL parsing: unquoted leading-digit/dash field name in SELECT/WHERE.
    let res = col
        .query_sql("SELECT 1-dash_score_field FROM 1collection WHERE 1-dash_score_field = \"test\" LIMIT 10")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(
        res[0]
            .fields
            .get("1-dash_score_field")
            .and_then(|v| v.as_str()),
        Some("test")
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_order_by_sorts_and_does_not_leak_hidden_fetch_fields() {
    let path = temp_dir("sql_order_by");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("n", DataType::Int64))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            Doc::new("d0")
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("n", 2i64)
                .set("label", "b"),
            Doc::new("d1")
                .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("n", 1i64)
                .set("label", "a"),
            // Missing `n` should sort as NULL (last).
            Doc::new("d2")
                .set("emb", vec![0.0f32, 0.0, 1.0, 0.0])
                .set("label", "c"),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    let res = col
        .query_sql("SELECT label FROM test ORDER BY n ASC LIMIT 10")
        .unwrap();
    assert_eq!(res.iter().map(|d| d.pk.as_str()).collect::<Vec<_>>(), vec!["d1", "d0", "d2"]);
    // Hidden ORDER BY field should not appear in output when not selected.
    for d in &res {
        assert!(!d.fields.contains_key("n"), "unexpected n leaked: {d:?}");
    }

    let res = col
        .query_sql("SELECT label FROM test ORDER BY n DESC LIMIT 10")
        .unwrap();
    assert_eq!(res.iter().map(|d| d.pk.as_str()).collect::<Vec<_>>(), vec!["d0", "d1", "d2"]);

    let res = col
        .query_sql("SELECT _finch_uid_ FROM test ORDER BY _finch_g_doc_id_ DESC LIMIT 10")
        .unwrap();
    assert_eq!(res.iter().map(|d| d.pk.as_str()).collect::<Vec<_>>(), vec!["d2", "d1", "d0"]);

    // ORDER BY vector fields should be rejected.
    let err = col
        .query_sql("SELECT * FROM test ORDER BY emb ASC LIMIT 10")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_score_virtual_column_and_limit_signed_int_parity() {
    let path = temp_dir("sql_score_and_limit");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        )
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            Doc::new("d0")
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("label", "d0"),
            Doc::new("d1")
                .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("label", "d1"),
            Doc::new("d2")
                .set("emb", vec![10.0f32, 0.0, 0.0, 0.0])
                .set("label", "d2"),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // LIMIT accepts signed integers; <=0 behaves like "unset" and uses the default topN.
    let res = col.query_sql("SELECT label FROM test LIMIT 0").unwrap();
    assert_eq!(res.len(), 3);
    let res = col.query_sql("SELECT label FROM test LIMIT -1").unwrap();
    assert_eq!(res.len(), 3);

    // `_finch_score` is a virtual output column (backed by Doc.score).
    let res = col
        .query_sql("SELECT _finch_uid_, _finch_score AS s FROM test WHERE emb = [1,0,0,0] ORDER BY _finch_score ASC LIMIT 3")
        .unwrap();
    assert_eq!(res.len(), 3);
    assert_eq!(res[0].pk, "d0"); // exact match should rank first
    let scores: Vec<f32> = res
        .iter()
        .map(|d| match d.fields.get("s") {
            Some(Value::F32(x)) => *x,
            other => panic!("expected s to be F32, got {other:?}"),
        })
        .collect();
    assert!(scores[0] <= scores[1] && scores[1] <= scores[2], "scores={scores:?}");

    let res = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [1,0,0,0] ORDER BY _finch_score DESC LIMIT 3")
        .unwrap();
    assert_eq!(res.len(), 3);
    assert_eq!(res[0].pk, "d2"); // farthest should rank first with DESC

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_matrix_vector_literal_is_flattened_into_a_single_query_vector() {
    let path = temp_dir("sql_matrix_vec_flatten");
    let schema = basic_schema(8);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], "d1"),
    ])
    .unwrap();
    col.flush().unwrap();

    // Single-row matrix is accepted (equivalent to a plain vector literal).
    let res = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [[1,0,0,0,0,1,0,0]] LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d0");

    // Multi-row matrix literals are flattened by concatenation.
    let res = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [[1,0,0,0],[0,1,0,0]] LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d0");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_vector_condition_validation_and_vector_literal_lexing_match_reference() {
    let path = temp_dir("sql_vec_validation");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
    ])
    .unwrap();
    col.flush().unwrap();

    // Vector fields only support '=' in the SQL WHERE clause.
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb != [1,0,0,0] LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(
        err.message.contains("vector field only support EQ"),
        "err={err:?}"
    );

    // Vector fields must compare against a VECTOR/MATRIX literal (not a scalar).
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = 1 LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(
        err.message.contains("invalid vector value node"),
        "err={err:?}"
    );

    // Non-vector fields cannot be compared to vector literals.
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE label = [1,0,0,0] LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(
        err.message.contains("field type and value type not match"),
        "err={err:?}"
    );

    // Schema-free fields cannot be compared against vectors (reference semantic error).
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE unknown = [1,0,0,0] LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(
        err.message.contains("vector vector not supported for schema free field"),
        "err={err:?}"
    );

    // reference VECTOR token does not allow `1.` (digits required after '.').
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [1.,0,0,0] LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("vector format error"), "err={err:?}");

    // reference VECTOR token allows leading-dot floats like `.1`.
    let res = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [.1,0,0,0] LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d0");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_function_call_is_not_allowed_in_like_in_is_null_or_contain_positions_like_reference_grammar() {
    let path = temp_dir("sql_func_left_restrictions");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
    ])
    .unwrap();
    col.flush().unwrap();

    // reference grammar only allows function_call rel_oper value_expr.
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE array_length(label) IS NULL LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("syntax error"), "err={err:?}");

    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE array_length(label) LIKE 'a%' LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("syntax error"), "err={err:?}");

    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE array_length(label) IN (1, 2) LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("syntax error"), "err={err:?}");

    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE array_length(label) CONTAIN_ANY ('a') LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("syntax error"), "err={err:?}");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_insert_vector_fp16_and_int8_are_accepted_and_searchable() {
    let path = temp_dir("insert_vec_fp16_int8");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb16", DataType::VectorFp16).with_dimension(4))
        .with_field(FieldSchema::new("emb8", DataType::VectorInt8).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb16", vec![f16::from_f32(1.0), f16::from_f32(0.0), f16::from_f32(0.0), f16::from_f32(0.0)])
            .set("emb8", vec![1i8, 0, 0, 0]),
        Doc::new("b")
            .set("emb16", vec![f16::from_f32(0.0), f16::from_f32(1.0), f16::from_f32(0.0), f16::from_f32(0.0)])
            .set("emb8", vec![0i8, 1, 0, 0]),
    ]).unwrap();

    // Query against both fields (writing segment).
    let q16 = VectorQuery::new("emb16", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r16 = col.query(q16).unwrap();
    assert_eq!(r16[0].pk, "a");

    let q8 = VectorQuery::new("emb8", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r8 = col.query(q8).unwrap();
    assert_eq!(r8[0].pk, "a");

    // Persist and query again.
    col.flush().unwrap();
    let q16 = VectorQuery::new("emb16", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r16 = col.query(q16).unwrap();
    assert_eq!(r16[0].pk, "a");

    let q8 = VectorQuery::new("emb8", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r8 = col.query(q8).unwrap();
    assert_eq!(r8[0].pk, "a");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_fp16_fields_round_f32_payloads_on_write_like_reference() {
    let path = temp_dir("fp16_rounding_on_write");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb16", DataType::VectorFp16).with_dimension(4))
        .with_field(FieldSchema::new("sparse16", DataType::SparseFp16).with_dimension(8));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let emb_in = vec![0.1f32, 0.2, 0.3, 0.4];
    let emb_expected: Vec<f32> = emb_in
        .iter()
        .map(|&x| f16::from_f32(x).to_f32())
        .collect();

    let sparse_indices = vec![1u32, 3u32, 7u32];
    let sparse_values_in = vec![0.3333f32, 0.12345, -0.9876];
    let sparse_values_expected: Vec<f32> = sparse_values_in
        .iter()
        .map(|&x| f16::from_f32(x).to_f32())
        .collect();

    col.insert(vec![Doc::new("d1")
        .set("emb16", emb_in.clone())
        .set(
            "sparse16",
            Value::SparseF32 {
                indices: sparse_indices.clone(),
                values: sparse_values_in.clone(),
            },
        )])
        .unwrap();

    // Validate in-memory write normalization via fetch().
    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    let d1 = fetched.get("d1").unwrap();
    match d1.fields.get("emb16") {
        Some(Value::VecF32(v)) => assert_eq!(v, &emb_expected),
        other => panic!("expected emb16 VecF32, got {other:?}"),
    }
    match d1.fields.get("sparse16") {
        Some(Value::SparseF32 { indices, values }) => {
            assert_eq!(indices, &sparse_indices);
            assert_eq!(values, &sparse_values_expected);
        }
        other => panic!("expected sparse16 SparseF32, got {other:?}"),
    }

    // Validate persisted round-trip.
    col.flush().unwrap();
    drop(col);

    let reopened = Collection::open(&path, CollectionOptions::default()).unwrap();
    let fetched = reopened.fetch(vec!["d1".to_string()]).unwrap();
    let d1 = fetched.get("d1").unwrap();
    match d1.fields.get("emb16") {
        Some(Value::VecF32(v)) => assert_eq!(v, &emb_expected),
        other => panic!("expected emb16 VecF32, got {other:?}"),
    }
    match d1.fields.get("sparse16") {
        Some(Value::SparseF32 { indices, values }) => {
            assert_eq!(indices, &sparse_indices);
            assert_eq!(values, &sparse_values_expected);
        }
        other => panic!("expected sparse16 SparseF32, got {other:?}"),
    }

    drop(reopened);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_integer_vector_fields_normalize_f32_payloads_on_write() {
    let path = temp_dir("int_vec_normalize_on_write");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("i8v", DataType::VectorInt8).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col
        .insert(vec![Doc::new("d1")
        .set("i8v", vec![1.9f32, -1.9, 9999.0, f32::NAN])])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()), "statuses={statuses:?}");

    fn assert_doc(doc: &Doc) {
        match doc.fields.get("i8v") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, -1.0, i8::MAX as f32, 0.0]),
            other => panic!("expected i8v VecF32, got {other:?}"),
        }
    }

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    assert_doc(fetched.get("d1").unwrap());

    col.flush().unwrap();
    drop(col);

    let reopened = Collection::open(&path, CollectionOptions::default()).unwrap();
    let fetched = reopened.fetch(vec!["d1".to_string()]).unwrap();
    assert_doc(fetched.get("d1").unwrap());

    drop(reopened);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_schema_rejects_unsupported_dense_vector_dtypes_like_reference() {
    let path = temp_dir("insert_vec_fp64_int16_int4");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb64", DataType::VectorFp64).with_dimension(4))
        .with_field(FieldSchema::new("emb16", DataType::VectorInt16).with_dimension(4))
        .with_field(FieldSchema::new("emb4", DataType::VectorInt4).with_dimension(4));

    let err = match Collection::create_and_open(&path, schema, CollectionOptions::default()) {
        Ok(_) => panic!("expected schema validation error"),
        Err(err) => err,
    };
    assert!(err.message.contains("dense_vector's data type"), "err={err}");
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_schema_rejects_binary_dense_vectors_like_reference() {
    let path = temp_dir("insert_vec_binary");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("b32", DataType::VectorBinary32).with_dimension(2))
        .with_field(FieldSchema::new("b64", DataType::VectorBinary64).with_dimension(1));

    let err = match Collection::create_and_open(&path, schema, CollectionOptions::default()) {
        Ok(_) => panic!("expected schema validation error"),
        Err(err) => err,
    };
    assert!(err.message.contains("dense_vector's data type"), "err={err}");
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_invert_prefilter_normalizes_numeric_literals() {
    let path = temp_dir("invert_numeric_norm");

    // Add a numeric scalar field with an inverted index, plus a vector index so
    // persisted-segment search takes the index+prefilter path.
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2))),
        )
        .with_field(
            FieldSchema::new("age", DataType::Int32)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col
        .insert(vec![
            Doc::new("d1")
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("age", 10i32),
            Doc::new("d2")
                .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("age", 30i32),
            Doc::new("d3")
                .set("emb", vec![0.0f32, 0.0, 1.0, 0.0])
                .set("age", 50i32),
        ])
        .unwrap();
    for s in &statuses {
        assert!(s.is_ok(), "insert status should be ok, got: {}", s);
    }

    col.flush().unwrap();

    // SQL parser produces integer literals as I64; prefilter must normalize to
    // the schema's Int32 so invert-index equality lookup works.
    let q = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 10)
        .with_filter("age = 30");
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "d2");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_doc_validation_rejects_bad_pk_and_missing_required_fields() {
    let path = temp_dir("doc_validate");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("label", DataType::String).not_null());
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Bad PK (illegal char '/')
    let statuses = col.insert(vec![
        Doc::new("bad/pk").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("label", "x"),
    ]).unwrap();
    assert!(statuses[0].is_err());

    // Missing required (not-null) field
    let statuses = col.insert(vec![
        Doc::new("ok").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
    ]).unwrap();
    assert!(statuses[0].is_err());

    // Unknown field
    let statuses = col.insert(vec![
        Doc::new("ok2")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("label", "x")
            .set("unknown", 1i64),
    ]).unwrap();
    assert!(statuses[0].is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_insert_duplicate_pk() {
    let path = temp_dir("dup_pk");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")]).unwrap();
    let results = col.insert(vec![make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "b")]).unwrap();
    assert!(results[0].is_err(), "duplicate pk should fail");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_write_batch_size_limit_is_enforced() {
    let path = temp_dir("write_batch_limit");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs: Vec<Doc> = (0..1025)
        .map(|i| {
            Doc::new(format!("d{}", i))
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("label", "x")
        })
        .collect();
    assert!(col.insert(docs).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_output_semantics_match_compat_suite() {
    let path = temp_dir("query_output_semantics");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("label", DataType::String))
        .with_field(FieldSchema::new("category", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("label", "alpha")
            .set("category", "science"),
        Doc::new("d2")
            .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
            .set("label", "beta")
            .set("category", "math"),
    ]).unwrap();

    // Default behavior: all scalar fields returned, vectors/doc_id excluded.
    let q_default = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1);
    let default_results = col.query(q_default).unwrap();
    assert_eq!(default_results.len(), 1);
    let default_doc = &default_results[0];
    assert_eq!(default_doc.doc_id, 0);
    assert!(default_doc.fields.contains_key("label"));
    assert!(default_doc.fields.contains_key("category"));
    assert!(!default_doc.fields.contains_key("emb"));

    // output_fields may include "*" (asterisk) to mean "all scalar fields".
    let q_star = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["*".to_string()]);
    let star_results = col.query(q_star).unwrap();
    assert_eq!(star_results.len(), 1);
    let star_doc = &star_results[0];
    assert!(star_doc.fields.contains_key("label"));
    assert!(star_doc.fields.contains_key("category"));
    assert!(!star_doc.fields.contains_key("emb"));

    // Mixed "*" and explicit fields still acts like "*".
    let q_star_mixed = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["label".to_string(), "*".to_string()]);
    let star_mixed_results = col.query(q_star_mixed).unwrap();
    assert_eq!(star_mixed_results.len(), 1);
    let star_mixed_doc = &star_mixed_results[0];
    assert!(star_mixed_doc.fields.contains_key("label"));
    assert!(star_mixed_doc.fields.contains_key("category"));
    assert!(!star_mixed_doc.fields.contains_key("emb"));

    // Explicit include flags should expose vector and internal doc_id.
    let mut q_with_includes = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1);
    q_with_includes.include_vector = true;
    q_with_includes.include_doc_id = true;
    let include_results = col.query(q_with_includes).unwrap();
    assert_eq!(include_results.len(), 1);
    let include_doc = &include_results[0];
    assert_eq!(include_doc.pk, "d2");
    let fetched = col.fetch(vec!["d2".to_string()]).unwrap();
    assert_eq!(include_doc.doc_id, fetched.get("d2").unwrap().doc_id);
    assert!(include_doc.fields.contains_key("emb"));

    // Compatibility tri-state semantics:
    // Some([]) => return no fields.
    let q_no_fields = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec![]);
    let no_field_results = col.query(q_no_fields).unwrap();
    assert_eq!(no_field_results.len(), 1);
    assert!(no_field_results[0].fields.is_empty());

    // include_vector is independent of output_fields. When
    // output_fields=[] (select nothing) and include_vector=true, reference still
    // returns vector fields.
    let mut q_vec_only = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec![]);
    q_vec_only.include_vector = true;
    let vec_only_results = col.query(q_vec_only).unwrap();
    assert_eq!(vec_only_results.len(), 1);
    assert!(vec_only_results[0].fields.contains_key("emb"));
    assert!(!vec_only_results[0].fields.contains_key("label"));
    assert!(!vec_only_results[0].fields.contains_key("category"));

    // Some([...]) => return selected fields only.
    let q_selected = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["label".to_string()]);
    let selected_results = col.query(q_selected).unwrap();
    assert_eq!(selected_results.len(), 1);
    let selected_doc = &selected_results[0];
    assert_eq!(selected_doc.fields.len(), 1);
    assert!(selected_doc.fields.contains_key("label"));

    // Filter-only query: "*" should behave like default-all.
    let q_filter_star = VectorQuery::new("", Vec::new(), 10)
        .with_filter("label = 'alpha'")
        .with_output_fields(vec!["*".to_string()]);
    let filter_star_results = col.query(q_filter_star).unwrap();
    assert_eq!(filter_star_results.len(), 1);
    assert_eq!(filter_star_results[0].pk, "d1");
    assert!(filter_star_results[0].fields.contains_key("label"));
    assert!(filter_star_results[0].fields.contains_key("category"));

    // selecting a non-existent output field is an error.
    let q_bad_out = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["label".to_string(), "not_exist_field".to_string()]);
    let err = col.query(q_bad_out).unwrap_err();
    assert!(err.message.contains("not defined in schema"));

    // Even when "*" is present, explicit non-existent fields still error.
    let q_bad_out_star = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["*".to_string(), "not_exist_field".to_string()]);
    let err = col.query(q_bad_out_star).unwrap_err();
    assert!(err.message.contains("not defined in schema"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Upsert / Update ───────────────────────────────────────────────────────────

#[test]
fn test_upsert() {
    let path = temp_dir("upsert");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Insert then upsert (should replace)
    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "original")]).unwrap();
    col.upsert(vec![make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "updated")]).unwrap();

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 1); // Still 1 after upsert

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    assert!(fetched.contains_key("d1"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_update_existing() {
    let path = temp_dir("update");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "old")]).unwrap();
    let upd = col.update(vec![make_doc("d1", vec![0.5, 0.5, 0.0, 0.0], "new")]).unwrap();
    assert!(upd[0].is_ok());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_update_merges_patch_and_tombstones_old_version() {
    let path = temp_dir("update_merge_tombstone");

    // Force persisted-segment indexed search for the old version.
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2))),
        )
        .with_field(
            FieldSchema::new("label", DataType::String)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "old")]).unwrap();
    col.flush().unwrap(); // old version now persisted + indexed

    // Patch update should merge, keeping emb, and should tombstone the old doc_id.
    let statuses = col
        .update(vec![Doc::new("d1").set("label", "new")])
        .unwrap();
    assert!(statuses[0].is_ok());

    // Query for the new label must return the updated doc (writing segment brute-force).
    let mut q_new = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 5).with_filter("label = 'new'");
    q_new.include_vector = true;
    let got_new = col.query(q_new).unwrap();
    assert_eq!(got_new.len(), 1);
    assert_eq!(got_new[0].pk, "d1");
    assert_eq!(got_new[0].get_str("label"), Some("new"));
    assert!(got_new[0].get_vec_f32("emb").is_some(), "update must keep original vector via merge");

    // Query for the old label must not return the tombstoned persisted version.
    let q_old = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 5).with_filter("label = 'old'");
    let got_old = col.query(q_old).unwrap();
    assert!(got_old.is_empty(), "tombstoned old version must not appear");

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 1);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_update_nonexistent() {
    let path = temp_dir("update_ne");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let results = col.update(vec![make_doc("ghost", vec![1.0, 0.0, 0.0, 0.0], "x")]).unwrap();
    assert!(results[0].is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Delete ────────────────────────────────────────────────────────────────────

#[test]
fn test_delete_by_pk() {
    let path = temp_dir("delete");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
    ]).unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()), "all inserts should succeed");

    let del = col.delete(vec!["d1".to_string()]).unwrap();
    assert!(del[0].is_ok());

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 1);

    // d1 should no longer appear in query results
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 5);
    let results = col.query(q).unwrap();
    assert!(results.iter().all(|d| d.pk != "d1"), "deleted doc should not appear in results");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_delete_nonexistent() {
    let path = temp_dir("delete_ne");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let results = col.delete(vec!["ghost".to_string()]).unwrap();
    assert!(results[0].is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_delete_by_filter() {
    let path = temp_dir("delete_filter");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("score", 10.0f32),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]).set("score", 2.0f32),
        Doc::new("d3").set("emb", vec![0.0f32, 0.0, 1.0, 0.0]).set("score", 8.0f32),
    ]).unwrap();

    let status = col.delete_by_filter("score < 5.0").unwrap();
    assert!(status.is_ok());

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 2); // d2 deleted

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Fetch ─────────────────────────────────────────────────────────────────────

#[test]
fn test_fetch_by_pk() {
    let path = temp_dir("fetch");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("pk1", vec![1.0, 0.0, 0.0, 0.0], "alice")]).unwrap();

    let fetched = col.fetch(vec!["pk1".to_string(), "missing".to_string()]).unwrap();
    assert!(fetched.contains_key("pk1"));
    assert!(!fetched.contains_key("missing"));
    assert_eq!(fetched["pk1"].pk, "pk1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Filter queries ────────────────────────────────────────────────────────────

#[test]
fn test_query_with_eq_filter() {
    let path = temp_dir("filter_eq");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "cat"),
        make_doc("d2", vec![0.9, 0.1, 0.0, 0.0], "dog"),
        make_doc("d3", vec![0.8, 0.2, 0.0, 0.0], "cat"),
    ]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("label = 'cat'");
    let results = col.query(q).unwrap();

    assert!(!results.is_empty());
    for doc in &results {
        assert_eq!(doc.get_str("label").unwrap(), "cat");
    }
    // Should not include "dog"
    assert!(results.iter().all(|d| d.pk != "d2"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_gt_filter() {
    let path = temp_dir("filter_gt");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("score", 10.0f32),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("score", 5.0f32),
        Doc::new("c").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("score", 2.0f32),
    ]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("score > 4.0");
    let results = col.query(q).unwrap();

    assert!(results.len() <= 2);
    for doc in &results {
        let score = doc.get_f32("score").unwrap().unwrap();
        assert!(score > 4.0, "score {} should be > 4.0", score);
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_radius_filters_results_like_reference() {
    let path = temp_dir("query_radius");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(1)
                .with_index(IndexParams::Flat(FlatIndexParams {
                    metric: MetricType::L2,
                    quantize: QuantizeType::Undefined,
                    column_major: false,
                })),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("a").set("emb", vec![0.0f32]),
        Doc::new("b").set("emb", vec![0.4f32]), // dist=0.16 from query [0]
        Doc::new("c").set("emb", vec![0.6f32]), // dist=0.36
        Doc::new("d").set("emb", vec![1.0f32]), // dist=1.0
    ])
    .unwrap();

    let mut qp = QueryParams::default();
    qp.radius = Some(0.25); // include only dist <= 0.25 => {a,b}

    let q = VectorQuery::new("emb", vec![0.0f32], 10).with_params(qp);
    let mut pks: Vec<String> = col.query(q).unwrap().iter().map(|d| d.pk.clone()).collect();
    pks.sort();
    assert_eq!(pks, vec!["a".to_string(), "b".to_string()]);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_and_filter() {
    let path = temp_dir("filter_and");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float32))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("score", 10.0f32).set("label", "good"),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("score", 10.0f32).set("label", "bad"),
        Doc::new("c").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("score", 2.0f32).set("label", "good"),
    ]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("score > 5.0 AND label = 'good'");
    let results = col.query(q).unwrap();

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "a");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_in_and_not_in_filter() {
    let path = temp_dir("filter_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("rank", DataType::Int32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("rank", 1i32),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("rank", 2i32),
        Doc::new("c").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("rank", 3i32),
        Doc::new("d").set("emb", vec![0.7f32, 0.3, 0.0, 0.0]).set("rank", 4i32),
    ]).unwrap();

    let q_in = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("rank IN (1, 3)");
    let in_results = col.query(q_in).unwrap();
    assert_eq!(in_results.len(), 2);
    for doc in &in_results {
        let rank = doc.get_f32("rank").unwrap().unwrap() as i32;
        assert!(rank == 1 || rank == 3, "rank {} must match IN list", rank);
    }

    let q_not_in = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("rank NOT IN (1, 3)");
    let not_in_results = col.query(q_not_in).unwrap();
    assert_eq!(not_in_results.len(), 2);
    for doc in &not_in_results {
        let rank = doc.get_f32("rank").unwrap().unwrap() as i32;
        assert!(rank == 2 || rank == 4, "rank {} must be excluded from IN list", rank);
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_unknown_field_errors() {
    let path = temp_dir("filter_unknown_field");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "x")]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("nonexistent_field = 5");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("unknown field"),
        "expected unknown-field error, got: {}",
        err.message
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_parse_errors_are_wrapped_like_reference() {
    let path = temp_dir("filter_parse_error_wrapped");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("age", DataType::Int32));
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("age", 1i32)])
        .unwrap();

    // invalid filter strings fail parsing with `Invalid filter: ...`.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("age =");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("Invalid filter:"), "got: {}", err.message);
    assert!(err.message.contains("syntax error"), "got: {}", err.message);

    // delete_by_filter uses the same wrapper.
    let err = col.delete_by_filter("age =").unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("Invalid filter:"), "got: {}", err.message);
    assert!(err.message.contains("syntax error"), "got: {}", err.message);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_sql_standard_quote_doubling_is_rejected_like_reference() {
    let path = temp_dir("filter_quote_doubling_rejected");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("name", DataType::String));
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32])
        .set("name", "it's")])
        .unwrap();

    // reference lexer parity: 'it''s' is not a valid string literal (only backslash escaping).
    let q = VectorQuery::new("emb", vec![1.0], 10)
        .with_filter("name = 'it''s'");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("Invalid filter:"), "got: {}", err.message);
    assert!(err.message.contains("syntax error"), "got: {}", err.message);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_filter_comments_are_ignored_like_reference() {
    let path = temp_dir("filter_comments_ignored");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("age", DataType::Int32))
        .with_field(FieldSchema::new("name", DataType::String));
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32]).set("age", 1i32).set("name", "x"),
        Doc::new("d2").set("emb", vec![1.0f32]).set("age", 2i32).set("name", "y"),
    ])
    .unwrap();

    // reference lexer parity: comments are ignored; unsupported tokens inside comments must not
    // trigger filter parse failures.
    let q = VectorQuery::new("emb", vec![1.0], 10)
        .with_filter("age = 1 -- comment includes == and `backticks`\nAND name = 'x'");
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].pk, "d1");

    let q = VectorQuery::new("emb", vec![1.0], 10)
        .with_filter("age = 2 /* comment includes == and `backticks` */ AND name = 'y'");
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].pk, "d2");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_type_mismatch_errors() {
    let path = temp_dir("filter_type_mismatch");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("score", 10.0f32)]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("score = 'high'");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("type mismatch"),
        "expected type-mismatch error, got: {}",
        err.message
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_integer_fields_reject_float_literals_like_reference() {
    let path = temp_dir("filter_int_reject_float");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("age", DataType::Uint32))
        .with_field(FieldSchema::new("nums", DataType::ArrayInt32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("age", 1u32)
        .set("nums", vec![1i32, 2, 3])])
        .unwrap();

    // reference rejects float literals for integer fields.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("age = 1.1");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("type mismatch"),
        "expected type-mismatch error, got: {}",
        err.message
    );

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("age IN (1.1, 2, 3)");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("type mismatch"),
        "expected type-mismatch error, got: {}",
        err.message
    );

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("nums contain_any (1.1)");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("incompatible") || err.message.contains("type mismatch"),
        "expected type-mismatch error, got: {}",
        err.message
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_bool_op_errors() {
    let path = temp_dir("filter_bool_op");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("flag", DataType::Bool));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("flag", true)])
        .unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("flag > true");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("bool type") || err.message.contains("bool"),
        "expected bool-op error, got: {}",
        err.message
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_bool_in_list_is_supported_like_reference() {
    let path = temp_dir("filter_bool_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("flag", DataType::Bool));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("t").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("flag", true),
        Doc::new("f").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("flag", false),
        Doc::new("n").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]), // missing flag => NULL
    ])
    .unwrap();

    // SQL-ish parity: `x IN (true,false)` behaves like `x IS NOT NULL`.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("flag IN (true, false)");
    let results = col.query(q).unwrap();
    let pks: std::collections::HashSet<_> = results.into_iter().map(|d| d.pk.clone()).collect();
    assert!(pks.contains("t"));
    assert!(pks.contains("f"));
    assert!(!pks.contains("n"));

    // NULL does not match NOT IN.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("flag NOT IN (true, false)");
    let results = col.query(q).unwrap();
    assert!(results.is_empty());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_binary_and_array_binary_filters_accept_string_literals_like_reference() {
    let path = temp_dir("filter_binary_literals");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("blob", DataType::Binary))
        .with_field(FieldSchema::new("blobs", DataType::ArrayBinary));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("blob", Value::Bytes(b"abc".to_vec()))
            .set("blobs", Value::ArrayBinary(vec![b"red".to_vec(), b"blue".to_vec()])),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("blob", Value::Bytes(b"xyz".to_vec()))
            .set("blobs", Value::ArrayBinary(vec![b"green".to_vec()])),
    ])
    .unwrap();

    // BINARY/ARRAY_BINARY use string literals in filters (treated as raw bytes).
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("blob = 'abc'");
    let r = col.query(q).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].pk, "a");

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("blobs contain_any ('blue')");
    let r = col.query(q).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].pk, "a");

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("blobs contain_all ('red', 'blue')");
    let r = col.query(q).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].pk, "a");

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("blobs contain_any ('missing')");
    let r = col.query(q).unwrap();
    assert!(r.is_empty());

    // `IN (...)` list-values are only supported for string/numeric/bool,
    // not for BINARY.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("blob IN ('abc')");
    assert!(col.query(q).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_binary_fields_accept_string_values_on_write_and_round_trip() {
    let path = temp_dir("binary_write_round_trip");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("blob", DataType::Binary))
        .with_field(FieldSchema::new("blobs", DataType::ArrayBinary));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // BINARY/ARRAY_BINARY setters accept string payloads.
    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("blob", "abc")
        .set("blobs", Value::ArrayString(vec!["red".into(), "blue".into()]))])
        .unwrap();

    fn assert_round_trip(col: &Collection) {
        let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_output_fields(vec!["blob".into(), "blobs".into()]);
        let r = col.query(q).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].pk, "a");
        match r[0].fields.get("blob") {
            Some(Value::Bytes(b)) => assert_eq!(b.as_slice(), b"abc"),
            other => panic!("expected blob bytes, got: {:?}", other),
        }
        match r[0].fields.get("blobs") {
            Some(Value::ArrayBinary(items)) => {
                let as_slices: Vec<&[u8]> = items.iter().map(|v| v.as_slice()).collect();
                assert_eq!(as_slices, vec![b"red".as_slice(), b"blue".as_slice()]);
            }
            other => panic!("expected blobs array_binary, got: {:?}", other),
        }
    }

    assert_round_trip(&col);
    col.flush().unwrap();
    assert_round_trip(&col);

    drop(col);
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_round_trip(&col);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_like_semantics_match_reference() {
    use finch_types::{IndexParams, InvertIndexParams};

    let path = temp_dir("filter_only_like");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("name", DataType::String).not_null())
        .with_field(
            FieldSchema::new("invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams {
                    enable_range_optimization: false,
                    enable_extended_wildcard: false,
                })),
        )
        .with_field(
            FieldSchema::new("extended_invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams {
                    enable_range_optimization: false,
                    enable_extended_wildcard: true,
                })),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let mut name = String::from("user-");
        if (5000..8000).contains(&i) {
            name.push('%');
        } else if i >= 8000 {
            name.push('_');
        }
        name.push_str(&(i % 100).to_string());

        Doc::new(format!("pk_{i}"))
            .set("name", name.clone())
            .set("invert_name", name.clone())
            .set("extended_invert_name", name)
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }

    // Force persisted path (reference tests run against persisted segments).
    col.flush().unwrap();

    // LIKE '%' matches all.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE '%'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        assert_eq!(docs[i as usize].pk, format!("pk_{i}"));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name LIKE '%'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        assert_eq!(docs[i as usize].pk, format!("pk_{i}"));
    }

    // Prefix: user-22% matches only docs with name "user-22..." (i < 5000).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE 'user-22%'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Invert prefix like: should behave identically (and can be pushed down).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name LIKE 'user-22%'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Suffix: '%ser-22'
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE '%ser-22'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Not-extended invert suffix like: should still behave correctly (but may run as forward).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name LIKE '%ser-22'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Extended invert suffix like: can be pushed down.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("extended_invert_name LIKE '%ser-22'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Middle: 'user%2' => last digit 2 (topk=200).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE 'user%2'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = i * 10 + 2;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("extended_invert_name LIKE 'user%2'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = i * 10 + 2;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // UnderScore: 'user-_2' => i < 5000, 2-digit suffix, last digit 2.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE 'user-_2'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected_id = 0u64;
    for doc in docs.iter() {
        while expected_id < 5000 && (expected_id % 100 % 10 != 2 || expected_id % 100 < 10) {
            expected_id += 1;
        }
        assert!(expected_id < 5000, "expected more matches before doc_id 5000");
        assert_eq!(doc.pk, format!("pk_{expected_id}"));
        expected_id += 1;
    }

    // Invert UnderScore: should still behave correctly (but may run as forward).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name LIKE 'user-_2'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected_id = 0u64;
    for doc in docs.iter() {
        while expected_id < 5000 && (expected_id % 100 % 10 != 2 || expected_id % 100 < 10) {
            expected_id += 1;
        }
        assert!(expected_id < 5000, "expected more matches before doc_id 5000");
        assert_eq!(doc.pk, format!("pk_{expected_id}"));
        expected_id += 1;
    }

    // Escape percent: user-\%% matches doc_ids [5000..5200).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"name LIKE 'user-\%%'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = 5000 + i;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name LIKE 'user-\%%'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = 5000 + i;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Escape underscore: user-\_% matches doc_ids [8000..8200).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"name LIKE 'user-\_%'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = 8000 + i;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name LIKE 'user-\_%'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = 8000 + i;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // No wildcard: runs as equality (invert_name like 'user-22').
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name LIKE 'user-22'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // upstream SQL grammar does not support `NOT LIKE`.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name NOT LIKE '%'")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_filter_unsupported_sql_constructs_are_syntax_errors_like_reference() {
    let path = temp_dir("filter_unsupported_sql_constructs");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("name", DataType::String))
        .with_field(FieldSchema::new("age", DataType::Int32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // BETWEEN is not part of the filter grammar.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("age BETWEEN 1 AND 2")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    // string concatenation operator `||` is not part of the filter grammar.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("name = 'a' || 'b'")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    // compound identifiers (with dot) are rejected.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("t.name = 'x'")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    // identifier quoting is not supported.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("`name` = 'x'")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    // `==` is not a valid equality operator.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("age == 1")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_contain_all_semantics_match_reference() {
    let path = temp_dir("filter_only_contain_all");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("str_array", DataType::ArrayString))
        .with_field(FieldSchema::new("i32_array", DataType::ArrayInt32))
        .with_field(FieldSchema::new("i64_array", DataType::ArrayInt64))
        .with_field(FieldSchema::new("u32_array", DataType::ArrayUint32))
        .with_field(FieldSchema::new("u64_array", DataType::ArrayUint64))
        .with_field(FieldSchema::new("fp32_array", DataType::ArrayFp32))
        .with_field(FieldSchema::new("fp64_array", DataType::ArrayFp64));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let size = (i % 100) as u32;
        let mut doc = Doc::new(format!("pk_{i}"));
        if size > 0 {
            let i32_arr: Vec<i32> = (1..=size).map(|x| x as i32).collect();
            let i64_arr: Vec<i64> = (1..=size).map(|x| x as i64).collect();
            let u32_arr: Vec<u32> = (1..=size).collect();
            let u64_arr: Vec<u64> = (1..=size).map(|x| x as u64).collect();
            let f32_arr: Vec<f32> = (1..=size).map(|x| x as f32).collect();
            let f64_arr: Vec<f64> = (1..=size).map(|x| x as f64).collect();
            let str_arr: Vec<String> = (1..=size).map(|x| format!("name{x}")).collect();

            doc = doc
                .set("str_array", Value::ArrayString(str_arr))
                .set("i32_array", Value::ArrayI32(i32_arr))
                .set("i64_array", Value::ArrayI64(i64_arr))
                .set("u32_array", Value::ArrayU32(u32_arr))
                .set("u64_array", Value::ArrayU64(u64_arr))
                .set("fp32_array", Value::ArrayF32(f32_arr))
                .set("fp64_array", Value::ArrayF64(f64_arr));
        }
        doc
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    fn assert_threshold_filter(col: &Collection, filter: String, start: u64, threshold: u64) {
        let q = VectorQuery::new("", vec![], 200)
            .with_filter(filter)
            .with_output_fields(vec![]);
        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 200);

        let mut i = start;
        for doc in docs.iter() {
            assert_eq!(doc.pk, format!("pk_{i}"));
            i += 1;
            while i % 100 < threshold {
                i += 1;
            }
        }
    }

    // contain_all (1..32): first 200 doc_ids in order where `doc_id % 100 >= 32`.
    let mut list_1_32 = String::new();
    for i in 1..=32 {
        if i > 1 {
            list_1_32.push_str(", ");
        }
        list_1_32.push_str(&i.to_string());
    }
    assert_threshold_filter(&col, format!("i32_array contain_all ({list_1_32})"), 32, 32);
    assert_threshold_filter(&col, format!("i64_array contain_all ({list_1_32})"), 32, 32);
    assert_threshold_filter(&col, format!("u32_array contain_all ({list_1_32})"), 32, 32);
    assert_threshold_filter(&col, format!("u64_array contain_all ({list_1_32})"), 32, 32);
    assert_threshold_filter(&col, format!("fp32_array contain_all ({list_1_32})"), 32, 32);
    assert_threshold_filter(&col, format!("fp64_array contain_all ({list_1_32})"), 32, 32);
    {
        let mut list = String::new();
        for i in 1..=32 {
            if i > 1 {
                list.push_str(", ");
            }
            list.push_str(&format!("'name{i}'"));
        }
        assert_threshold_filter(&col, format!("str_array contain_all ({list})"), 32, 32);
    }

    // contain_any (98,99,100): first 200 doc_ids where `doc_id % 100 >= 98`.
    assert_threshold_filter(&col, "i32_array contain_any (98,99,100)".to_string(), 98, 98);
    assert_threshold_filter(&col, "i64_array contain_any (98,99,100)".to_string(), 98, 98);
    assert_threshold_filter(&col, "u32_array contain_any (98,99,100)".to_string(), 98, 98);
    assert_threshold_filter(&col, "u64_array contain_any (98,99,100)".to_string(), 98, 98);
    assert_threshold_filter(&col, "fp32_array contain_any (98,99,100)".to_string(), 98, 98);
    assert_threshold_filter(&col, "fp64_array contain_any (98,99,100)".to_string(), 98, 98);
    assert_threshold_filter(
        &col,
        "str_array contain_any ('name98','name99','name100')".to_string(),
        98,
        98,
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_numeric_literals_are_normalized_no_f64_rounding() {
    let path = temp_dir("filter_normalize_u64");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("x", DataType::Uint64));
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Values around 2^53 to catch precision loss when comparing via f64.
    let a = 9_007_199_254_740_992u64; // 2^53
    let b = 9_007_199_254_740_993u64; // 2^53 + 1 (not exactly representable in f64)
    let c = 9_007_199_254_740_994u64;

    let statuses = col
        .insert(vec![
            Doc::new("a").set("x", a),
            Doc::new("b").set("x", b),
            Doc::new("c").set("x", c),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));

    fn pks(col: &Collection, filter: &str) -> Vec<String> {
        let q = VectorQuery::new("", vec![], 10).with_filter(filter).with_output_fields(vec![]);
        let mut out: Vec<String> = col.query(q).unwrap().iter().map(|d| d.pk.clone()).collect();
        out.sort();
        out
    }

    assert_eq!(pks(&col, "x = 9007199254740993"), vec!["b".to_string()]);

    col.flush().unwrap();
    assert_eq!(pks(&col, "x = 9007199254740993"), vec!["b".to_string()]);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_is_null_semantics_match_reference() {
    use finch_types::{IndexParams, InvertIndexParams};

    let path = temp_dir("filter_only_is_null");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("age", DataType::Int32).not_null())
        .with_field(
            FieldSchema::new("optional_age", DataType::Int32)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let mut doc = Doc::new(format!("pk_{i}")).set("age", (i % 100) as i32);
        if i % 100 != 0 {
            doc = doc.set("optional_age", (i % 100) as i32);
        }
        doc
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // `optional_age IS NULL` matches doc_ids 0, 100, 200, ...
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("optional_age IS NULL")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 100;
        assert_eq!(doc.pk, format!("pk_{id}"));
    }

    // `optional_age IS NOT NULL` skips multiples of 100.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("optional_age IS NOT NULL")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected_id = 0u64;
    for doc in docs.iter() {
        expected_id += 1;
        if expected_id % 100 == 0 {
            expected_id += 1;
        }
        assert_eq!(doc.pk, format!("pk_{expected_id}"));
    }

    // Non-nullable `age` should never be null.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("age IS NULL")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert!(docs.is_empty());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_str_in_and_not_in_semantics_match_reference() {
    let path = temp_dir("filter_only_str_in_not_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(FieldSchema::new("name", DataType::String).not_null());

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("name", format!("user_{}", i % 100))
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // reference ForwardRecallTest.StrIn
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 1 {
            expected += 1;
        } else if expected % 100 == 2 {
            expected += 99;
        } else {
            panic!("unexpected expected id state: {expected}");
        }
    }

    // reference ForwardRecallTest.StrNotIn
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name NOT IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 0 {
            expected += 3;
        } else {
            expected += 1;
        }
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_invert_str_in_and_not_in_semantics_match_reference() {
    let path = temp_dir("filter_only_invert_str_in_not_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams {
                    enable_range_optimization: false,
                    enable_extended_wildcard: false,
                })),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("invert_name", format!("user_{}", i % 100))
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // reference InvertRecallTest.StrIn / StrNotIn (behavior mirrors forward path).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 1 {
            expected += 1;
        } else if expected % 100 == 2 {
            expected += 99;
        } else {
            panic!("unexpected expected id state: {expected}");
        }
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name NOT IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 0 {
            expected += 3;
        } else {
            expected += 1;
        }
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_double_quoted_strings_work() {
    let path = temp_dir("filter_only_double_quote");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("name", DataType::String).not_null());

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("pk_0").set("name", "user_0"),
        Doc::new("pk_1").set("name", "user_1"),
        Doc::new("pk_2").set("name", "user_2"),
        Doc::new("pk_3").set("name", "user_3"),
    ])
    .unwrap();
    col.flush().unwrap();

    let q = VectorQuery::new("", vec![], 10)
        .with_filter(r#"name IN ("user_1", "user_3")"#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    let got: std::collections::HashSet<_> = docs.iter().map(|d| d.pk.as_str()).collect();
    assert_eq!(got.len(), 2);
    assert!(got.contains("pk_1"));
    assert!(got.contains("pk_3"));

    let q = VectorQuery::new("", vec![], 10)
        .with_filter(r#"name = "user_2""#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].pk, "pk_2");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_recall_base_scalar_semantics_match_reference() {
    let path = temp_dir("filter_only_recall_base");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("invert_id", DataType::Int64)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("bool", DataType::Bool).not_null())
        .with_field(
            FieldSchema::new("invert_bool", DataType::Bool)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("bool_array", DataType::ArrayBool).not_null())
        .with_field(
            FieldSchema::new("invert_bool_array", DataType::ArrayBool)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("name", DataType::String).not_null())
        .with_field(
            FieldSchema::new("invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("optional_age", DataType::Uint32))
        .with_field(
            FieldSchema::new("invert_optional_age", DataType::Uint32).with_index(IndexParams::Invert(
                InvertIndexParams::default(),
            )),
        )
        .with_field(FieldSchema::new("category_set", DataType::ArrayInt32))
        .with_field(
            FieldSchema::new("invert_category_set", DataType::ArrayInt32).with_index(IndexParams::Invert(
                InvertIndexParams::default(),
            )),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let mut doc = Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("invert_id", i as i64)
            .set("bool", i % 100 == 0)
            .set("invert_bool", i % 100 == 0)
            .set("name", format!("user_{}", i % 100))
            .set("invert_name", format!("user_{}", i % 100));

        if (i % 100) != 0 {
            doc = doc.set("optional_age", (i % 100) as u32);
            doc = doc.set("invert_optional_age", (i % 100) as u32);
        }

        let category_size = i % 100;
        if category_size > 0 {
            let category: Vec<i32> = (1..=category_size as i32).collect();
            doc = doc
                .set("category_set", Value::ArrayI32(category.clone()))
                .set("invert_category_set", Value::ArrayI32(category));
        }

        let bool_array = if i % 3 == 0 {
            vec![true, false, true]
        } else if i % 3 == 1 {
            vec![true, true, true]
        } else {
            vec![false, false, false]
        };
        doc = doc
            .set("bool_array", Value::ArrayBool(bool_array.clone()))
            .set("invert_bool_array", Value::ArrayBool(bool_array));

        doc
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // ForwardRecallTest.BoolContainAll: ids 0,3,6,...
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("bool_array contain_all (true, false)")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 3;
        assert_eq!(doc.pk, format!("pk_{id}"));
    }

    // ForwardRecallTest.BoolContainAny: skip i%3==2.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("bool_array contain_any (true)")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        if expected % 3 == 2 {
            expected += 1;
        }
    }

    // ForwardRecallTest.BoolEqTrue: 0,100,200,... (100 matches total).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("bool = TRuE")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 100;
        assert_eq!(doc.pk, format!("pk_{id}"));
    }

    // ForwardRecallTest.BoolEqFalse: start at 1, skip i%100==0.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("bool = false")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        if expected % 100 == 0 {
            expected += 1;
        }
    }

    // ForwardRecallTest.ArrayLengthEq
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("array_length(category_set) = 32")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = 32u64 + (j as u64) * 100;
        assert_eq!(doc.pk, format!("pk_{id}"));
    }

    // ForwardRecallTest.ArrayLengthGe
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("array_length(category_set) >= 32")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 32u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        while expected % 100 < 32 {
            expected += 1;
        }
    }

    // ForwardRecallTest.NotContainAny: excludes null category_set rows (i%100==0).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("category_set not contain_any (98,99,100)")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        while expected % 100 >= 98 || expected % 100 == 0 {
            expected += 1;
        }
    }

    // ForwardRecallTest.StrGe (forward): skip i%100==0
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name >= 'user_1'")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        if expected % 100 == 0 {
            expected += 1;
        }
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
    }

    // ForwardRecallTest.StrIn but with double quotes (reference query_info_test.cc style).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"name IN ("user_1", "user_2")"#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 1 {
            expected += 1;
        } else if expected % 100 == 2 {
            expected += 99;
        } else {
            panic!("unexpected expected id state: {expected}");
        }
    }

    // InvertRecallTest.StrGe
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name >= 'user_1'")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        if expected % 100 == 0 {
            expected += 1;
        }
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
    }

    // InvertRecallTest.NotContainAny: excludes null invert_category_set rows (i%100==0).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_category_set not contain_any (98,99,100)")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        while expected % 100 >= 98 || expected % 100 == 0 {
            expected += 1;
        }
    }

    // InvertRecallTest.StrLike: escaped '_' is treated as literal underscore.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name like 'user\_9%'"#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 9u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 9 {
            expected += 81;
        } else if expected % 100 == 99 {
            expected += 10;
        } else {
            expected += 1;
        }
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_recall_base_dense_semantics_match_reference() {
    let path = temp_dir("vector_recall_base_dense");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("invert_id", DataType::Int64)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(
            FieldSchema::new("dense", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let v = vec![i as f32; 4];
        Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("invert_id", i as i64)
            .set("dense", v)
    }

    // Keep this smaller than reference's 10k doc recall_base to avoid ballooning test runtime,
    // while still validating ordering + score semantics.
    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..2_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // VectorRecallTest.Basic (dense, L2 squared distance).
    let q = VectorQuery::new("dense", vec![0.0f32; 4], 200)
        .with_output_fields(vec!["id".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (i, doc) in docs.iter().enumerate() {
        let id = i as u64;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!(
            (doc.score - expected).abs() < 1e-5,
            "score mismatch for {id}: got={}, expected={}",
            doc.score,
            expected
        );
    }

    // VectorRecallTest.HybridInvertFilter: invert_id >= 1.
    let q = VectorQuery::new("dense", vec![0.0f32; 4], 200)
        .with_filter("invert_id >= 1")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) + 1;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!((doc.score - expected).abs() < 1e-5);
    }

    // VectorRecallTest.HybridInvertFilterBfByKeys: invert_id < 199, topk=199.
    let q = VectorQuery::new("dense", vec![0.0f32; 4], 199)
        .with_filter("invert_id < 199")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 199);
    for (j, doc) in docs.iter().enumerate() {
        let id = j as u64;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!((doc.score - expected).abs() < 1e-5);
    }

    // VectorRecallTest.HybridForwardFilter: id >= 1.
    let q = VectorQuery::new("dense", vec![0.0f32; 4], 200)
        .with_filter("id >= 1")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) + 1;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!((doc.score - expected).abs() < 1e-5);
    }

    // VectorRecallTest.HybridInvertForwardFilter: invert_id >= 1 AND id <= 100.
    let q = VectorQuery::new("dense", vec![0.0f32; 4], 200)
        .with_filter("invert_id >= 1 and id <= 100")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) + 1;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!((doc.score - expected).abs() < 1e-5);
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_recall_base_sparse_semantics_match_reference() {
    let path = temp_dir("vector_recall_base_sparse");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("sparse", DataType::SparseFp32)
                .with_dimension(100)
                .with_index(IndexParams::FlatSparse(FlatIndexParams::new(MetricType::InnerProduct))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let nnz = (i % 100) as usize;
        let mut indices = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        for j in 0..nnz {
            indices.push(j as u32);
            values.push(i as f32);
        }

        Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            // docs where i%100==0 set an "empty sparse vector" (treated as NULL)
            .set("sparse", Value::SparseF32 { indices, values })
    }

    // Keep this smaller than reference's 10k recall_base to avoid ballooning test runtime.
    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..2_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // reference forward recall expects empty sparse vectors to behave like NULL / not present.
    let fetched = col.fetch(vec!["pk_0".to_string()]).unwrap();
    let d0 = fetched.get("pk_0").expect("pk_0 exists");
    assert!(
        !d0.fields.contains_key("sparse"),
        "empty sparse vector should not round-trip as a present value"
    );

    // VectorRecallTest.Sparse: query sparse [0,1,2,3] values [1,1,1,1] with IP.
    let mut q = VectorQuery::new("sparse", Vec::new(), 200).with_output_fields(vec![]);
    q.sparse_indices = vec![0, 1, 2, 3];
    q.sparse_values = vec![1.0, 1.0, 1.0, 1.0];

    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);

    let mut expected = 1_999u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        let expected_score = (expected as f32) * 4.0;
        assert!((doc.score - expected_score).abs() < 1e-4);

        expected = expected.saturating_sub(1);
        while expected % 100 <= 3 {
            expected = expected.saturating_sub(1);
        }
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_dense_inner_product_score_semantics_match_reference() {
    let path = temp_dir("vector_dense_ip_score");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(2)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::InnerProduct))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0]),   // dot=1.0
        Doc::new("d2").set("emb", vec![0.5f32, 0.0]),   // dot=0.5
        Doc::new("d3").set("emb", vec![0.1f32, 0.0]),   // dot=0.1
    ]).unwrap();
    col.flush().unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0], 3).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0].pk, "d1");
    assert!((docs[0].score - 1.0).abs() < 1e-6);
    assert_eq!(docs[1].pk, "d2");
    assert!((docs[1].score - 0.5).abs() < 1e-6);
    assert_eq!(docs[2].pk, "d3");
    assert!((docs[2].score - 0.1).abs() < 1e-6);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_dense_mips_l2_distance_semantics_match_reference() {
    fn run_case(case_name: &str, quantize: QuantizeType) {
        let path = temp_dir(&format!("vector_dense_mips_l2_{case_name}"));
        let schema = CollectionSchema::new("test")
            .with_field(
                FieldSchema::new("emb", DataType::VectorFp32)
                    .with_dimension(2)
                    .with_index(IndexParams::Flat(
                        FlatIndexParams::new(MetricType::MipsL2).with_quantize(quantize),
                    )),
            );

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![
            Doc::new("d0").set("emb", vec![2.0f32, 4.0]),
            Doc::new("d1").set("emb", vec![3.0f32, 4.0]),
            Doc::new("d2").set("emb", vec![1.0f32, 0.0]),
        ])
        .unwrap();
        col.flush().unwrap();

        let qv = vec![1.0f32, 2.0];
        let q = VectorQuery::new("emb", qv.clone(), 3).with_output_fields(vec![]);
        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 3);

        fn expected(v: &[f32], q: &[f32]) -> f32 {
            let mut ip = 0.0f32;
            let mut u2 = 0.0f32;
            let mut v2 = 0.0f32;
            for (x, y) in v.iter().zip(q.iter()) {
                ip += x * y;
                u2 += x * x;
                v2 += y * y;
            }
            let denom = u2.max(v2);
            2.0 - 2.0 * ip / denom
        }

        let d0 = expected(&[2.0, 4.0], &qv);
        let d1 = expected(&[3.0, 4.0], &qv);
        let d2 = expected(&[1.0, 0.0], &qv);

        assert_eq!(docs[0].pk, "d0");
        assert!((docs[0].score - d0).abs() < 1e-4, "got={} expected={}", docs[0].score, d0);
        assert_eq!(docs[1].pk, "d1");
        assert!((docs[1].score - d1).abs() < 1e-4, "got={} expected={}", docs[1].score, d1);
        assert_eq!(docs[2].pk, "d2");
        assert!((docs[2].score - d2).abs() < 1e-4, "got={} expected={}", docs[2].score, d2);

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    run_case("f32", QuantizeType::Undefined);
    run_case("fp16", QuantizeType::Fp16);
}

#[test]
fn test_vector_column_indexer_style_scores_and_include_vector_across_indexes_like_reference() {
    // Port of reference's `vector_column_indexer_test.cc` at the observable boundary:
    // - inner-product scores returned as similarity (dot, larger is better),
    // - duplicate PK upsert replaces prior vector (tombstone semantics),
    // - `include_vector` round-trips the stored vector values.
    fn run_case(case_name: &str, index_params: IndexParams) {
        let path = temp_dir(&format!("vector_column_indexer_{case_name}"));
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        col.insert(vec![
            Doc::new("d1").set("emb", vec![1.0f32, 2.0, 3.0, 0.0]),
            Doc::new("d2").set("emb", vec![1.0f32, 2000.0, 3.0, 0.0]),
        ])
        .unwrap();

        let d2_old_id = col
            .fetch(vec!["d2".to_string()])
            .unwrap()
            .get("d2")
            .unwrap()
            .doc_id;

        // reference's column indexer overwrites by doc_id; Finch overwrites by PK via upsert, producing
        // a new doc_id and tombstoning the previous version.
        col.upsert(vec![Doc::new("d2").set("emb", vec![1.0f32, 0.0, 3.0, 0.0])])
            .unwrap();

        let fetched = col
            .fetch(vec!["d1".to_string(), "d2".to_string()])
            .unwrap();
        let d1_id = fetched.get("d1").unwrap().doc_id;
        let d2_id = fetched.get("d2").unwrap().doc_id;
        assert_ne!(d2_old_id, d2_id, "upsert must allocate a new doc_id");

        col.create_index(
            "emb",
            index_params.clone(),
            CreateIndexOptions {
                rebuild: true,
                concurrency: None,
            },
        )
        .unwrap();
        col.flush().unwrap();

        let wants_refiner = index_params.quantize().is_some_and(|q| q != QuantizeType::Undefined);

        let mut qp = QueryParams::default();
        qp.use_refiner = wants_refiner;

        let mut q = VectorQuery::new("emb", vec![1.0, 2.0, 3.0, 0.0], 10).with_params(qp);
        q.include_vector = true;
        q.include_doc_id = true;
        q.output_fields = None;

        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 2);

        assert_eq!(docs[0].pk, "d1");
        assert!((docs[0].score - 14.0).abs() < 1e-4, "score={}", docs[0].score);
        assert_eq!(docs[0].doc_id, d1_id);
        match docs[0].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 2.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }

        assert_eq!(docs[1].pk, "d2");
        assert!((docs[1].score - 10.0).abs() < 1e-4, "score={}", docs[1].score);
        assert_eq!(docs[1].doc_id, d2_id);
        assert_ne!(docs[0].doc_id, docs[1].doc_id);
        match docs[1].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 0.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    let metric = MetricType::InnerProduct;
    let quantizes = [
        QuantizeType::Undefined,
        QuantizeType::Fp16,
        QuantizeType::Int8,
        QuantizeType::Int4,
    ];

    for q in quantizes {
        run_case(
            &format!("flat_{q:?}"),
            IndexParams::Flat(FlatIndexParams::new(metric).with_quantize(q)),
        );
        run_case(
            &format!("hnsw_{q:?}"),
            IndexParams::Hnsw(
                HnswIndexParams::new(metric)
                    .with_m(10)
                    .with_ef_construction(100)
                    .with_quantize(q),
            ),
        );
        run_case(
            &format!("ivf_{q:?}"),
            IndexParams::Ivf(
                IvfIndexParams::new(metric)
                    .with_n_list(2)
                    .with_quantize(q),
            ),
        );
    }
}

#[test]
fn test_vector_column_indexer_style_fp16_include_vector_like_reference() {
    // Mirrors reference's `DenseDataTypeFP16` behavior (fp16 storage + fetch/search).
    fn run_case(case_name: &str, index_params: IndexParams) {
        let path = temp_dir(&format!("vector_column_indexer_fp16_{case_name}"));
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("emb", DataType::VectorFp16).with_dimension(4));

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        // Insert fp32 payloads into an fp16 field (reference python-style behavior: cast to fp16).
        col.insert(vec![
            Doc::new("d1").set("emb", vec![1.0f32, 2.0, 3.0, 0.0]),
            Doc::new("d2").set("emb", vec![1.0f32, 2000.0, 3.0, 0.0]),
        ])
        .unwrap();

        col.upsert(vec![Doc::new("d2").set("emb", vec![1.0f32, 0.0, 3.0, 0.0])])
            .unwrap();

        col.create_index(
            "emb",
            index_params,
            CreateIndexOptions {
                rebuild: true,
                concurrency: None,
            },
        )
        .unwrap();
        col.flush().unwrap();

        let mut q = VectorQuery::new("emb", vec![1.0, 2.0, 3.0, 0.0], 10);
        q.include_vector = true;
        q.include_doc_id = true;

        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].pk, "d1");
        assert_eq!(docs[1].pk, "d2");
        assert!((docs[0].score - 14.0).abs() < 1e-4, "score={}", docs[0].score);
        assert!((docs[1].score - 10.0).abs() < 1e-4, "score={}", docs[1].score);

        match docs[0].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 2.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }
        match docs[1].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 0.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    let metric = MetricType::InnerProduct;
    run_case("flat", IndexParams::Flat(FlatIndexParams::new(metric)));
    run_case(
        "hnsw",
        IndexParams::Hnsw(HnswIndexParams::new(metric).with_m(10).with_ef_construction(100)),
    );
    run_case("ivf", IndexParams::Ivf(IvfIndexParams::new(metric).with_n_list(2)));
}

#[test]
fn test_vector_column_indexer_style_int8_include_vector_like_reference() {
    // Mirrors reference's `DenseDataTypeINT8` behavior at Finch's API boundary.
    fn run_case(case_name: &str, index_params: IndexParams) {
        let path = temp_dir(&format!("vector_column_indexer_int8_{case_name}"));
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("emb", DataType::VectorInt8).with_dimension(4));

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        col.insert(vec![
            Doc::new("d1").set("emb", vec![1i8, 2, 3, 0]),
            Doc::new("d2").set("emb", vec![1i8, 100, 3, 0]),
        ])
        .unwrap();

        col.upsert(vec![Doc::new("d2").set("emb", vec![1i8, 0, 3, 0])])
            .unwrap();

        col.create_index(
            "emb",
            index_params,
            CreateIndexOptions {
                rebuild: true,
                concurrency: None,
            },
        )
        .unwrap();
        col.flush().unwrap();

        let mut q = VectorQuery::new("emb", vec![1.0, 2.0, 3.0, 0.0], 10);
        q.include_vector = true;
        q.include_doc_id = true;

        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].pk, "d1");
        assert_eq!(docs[1].pk, "d2");
        assert!((docs[0].score - 14.0).abs() < 1e-4, "score={}", docs[0].score);
        assert!((docs[1].score - 10.0).abs() < 1e-4, "score={}", docs[1].score);

        match docs[0].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 2.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }
        match docs[1].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 0.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    let metric = MetricType::InnerProduct;
    run_case("flat", IndexParams::Flat(FlatIndexParams::new(metric)));
    run_case(
        "hnsw",
        IndexParams::Hnsw(HnswIndexParams::new(metric).with_m(10).with_ef_construction(100)),
    );
}

#[test]
fn test_sparse_vector_column_indexer_style_include_vector_like_reference() {
    fn run_case(case_name: &str, index_params: IndexParams) {
        let path = temp_dir(&format!("vector_column_indexer_sparse_{case_name}"));
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("s", DataType::SparseFp32).with_dimension(8));

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        let q_idx = vec![0u32, 1u32, 2u32];
        let q_vals = vec![1.0f32, 2.0, 3.0];

        col.insert(vec![
            Doc::new("d1").set(
                "s",
                Value::SparseF32 {
                    indices: q_idx.clone(),
                    values: q_vals.clone(),
                },
            ),
            Doc::new("d2").set(
                "s",
                Value::SparseF32 {
                    indices: vec![0u32, 2u32],
                    values: vec![1.0f32, 3.0],
                },
            ),
        ])
        .unwrap();

        col.create_index(
            "s",
            index_params,
            CreateIndexOptions {
                rebuild: true,
                concurrency: None,
            },
        )
        .unwrap();
        col.flush().unwrap();

        let mut q = VectorQuery::new("s", Vec::new(), 10);
        q.sparse_indices = q_idx.clone();
        q.sparse_values = q_vals.clone();
        q.include_vector = true;
        q.include_doc_id = true;

        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].pk, "d1");
        assert_eq!(docs[1].pk, "d2");
        assert!((docs[0].score - 14.0).abs() < 1e-4, "score={}", docs[0].score);
        assert!((docs[1].score - 10.0).abs() < 1e-4, "score={}", docs[1].score);

        match docs[0].fields.get("s") {
            Some(Value::SparseF32 { indices, values }) => {
                assert_eq!(indices, &q_idx);
                assert_eq!(values, &q_vals);
            }
            other => panic!("expected s SparseF32, got {other:?}"),
        }

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    let metric = MetricType::InnerProduct;
    run_case("flat_sparse", IndexParams::FlatSparse(FlatIndexParams::new(metric)));
    run_case(
        "hnsw_sparse",
        IndexParams::HnswSparse(HnswIndexParams::new(metric).with_m(10).with_ef_construction(100)),
    );
}

#[test]
fn test_int8_query_vector_f32_inputs_are_cast_to_int8_like_reference() {
    let path = temp_dir("int8_query_cast");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorInt8)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::InnerProduct))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1i8, 2, 3, 0]),
        Doc::new("d2").set("emb", vec![1i8, 0, 3, 0]),
    ])
    .unwrap();
    col.flush().unwrap();

    let mut q = VectorQuery::new("emb", vec![1.9f32, 2.1, 3.0, 0.0], 2);
    q.include_doc_id = true;

    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].pk, "d1");
    // If query floats were not cast to int8, the dot would be 15.1; reference-style
    // int8 query semantics require truncation to (1,2,3,0) => dot 14.0.
    assert!((docs[0].score - 14.0).abs() < 1e-4, "score={}", docs[0].score);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_dense_cosine_distance_semantics_match_reference() {
    let path = temp_dir("vector_dense_cosine_score");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(2)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::Cosine))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0]),    // cosine dist = 0
        Doc::new("d2").set("emb", vec![0.0f32, 1.0]),    // cosine dist = 1
        Doc::new("d3").set("emb", vec![-1.0f32, 0.0]),   // cosine dist = 2
    ]).unwrap();
    col.flush().unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0], 3).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 3);

    assert_eq!(docs[0].pk, "d1");
    assert!((docs[0].score - 0.0).abs() < 1e-6);
    assert_eq!(docs[1].pk, "d2");
    assert!((docs[1].score - 1.0).abs() < 1e-6);
    assert_eq!(docs[2].pk, "d3");
    assert!((docs[2].score - 2.0).abs() < 1e-6);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_forward_and_invert_recall_semantics_match_reference() {
    let path = temp_dir("filter_only_forward_invert_recall");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("invert_id", DataType::Int64)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("age", DataType::Int32).not_null())
        .with_field(
            FieldSchema::new("invert_age", DataType::Int32)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("name", DataType::String).not_null())
        .with_field(
            FieldSchema::new("invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("optional_age", DataType::Uint32))
        .with_field(
            FieldSchema::new("invert_optional_age", DataType::Uint32).with_index(IndexParams::Invert(
                InvertIndexParams::default(),
            )),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let mut doc = Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("invert_id", i as i64)
            .set("age", (i % 100) as i32)
            .set("invert_age", (i % 100) as i32)
            .set("name", format!("user_{}", i % 100))
            .set("invert_name", format!("user_{}", i % 100));

        if (i % 100) != 0 {
            doc = doc.set("optional_age", (i % 100) as u32);
            doc = doc.set("invert_optional_age", (i % 100) as u32);
        }

        doc
    }

    // Smaller than reference's 10k, but exercises all modulo-100 patterns + >1000 cutoffs.
    const N: u64 = 2_000;
    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..N {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    fn pk(i: u64) -> String {
        format!("pk_{i}")
    }

    // ── Forward numeric recall suite (reference forward_recall_test.cc patterns) ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("age = 1")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 20);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1u64 + (j as u64) * 100;
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id > 1000")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1001u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id >= 1000")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1000u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id < 100")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = j as u64;
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id <= 100")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 101);
    for (j, doc) in docs.iter().enumerate() {
        let id = j as u64;
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id <= 100 and id > 50")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for (j, doc) in docs.iter().enumerate() {
        let id = 51u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id < 100 or id > 200")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = if j < 100 { j as u64 } else { (j as u64) + 101 };
        assert_eq!(doc.pk, pk(id));
    }

    // ── Forward string recall suite ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name = 'user_1'")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 20);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1u64 + (j as u64) * 100;
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 40);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 1 {
            expected += 1;
        } else if expected % 100 == 2 {
            expected += 99;
        } else {
            panic!("unexpected expected id state: {expected}");
        }
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name NOT IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 0 {
            expected += 3;
        } else {
            expected += 1;
        }
    }

    // reference forward_recall_test.cc: name like 'user_9%'
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name like 'user_9%'")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 9u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 9 {
            expected += 81;
        } else if expected % 100 == 99 {
            expected += 10;
        } else {
            expected += 1;
        }
    }

    // ── NULL semantics (forward) ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("optional_age is null")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 20);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 100;
        assert_eq!(doc.pk, pk(id));
    }

    // ── Invert numeric recall suite (invert_* fields) ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_id > 1000")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1001u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_id <= 100 and invert_id > 50")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for (j, doc) in docs.iter().enumerate() {
        let id = 51u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name NOT IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 0 {
            expected += 3;
        } else {
            expected += 1;
        }
    }

    // reference invert_recall_test.cc: invert_name like 'user\\_9%'
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name like 'user\_9%'"#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 9u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 9 {
            expected += 81;
        } else if expected % 100 == 99 {
            expected += 10;
        } else {
            expected += 1;
        }
    }

    // ── NULL semantics (invert) ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_optional_age is null")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 20);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 100;
        assert_eq!(doc.pk, pk(id));
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_removes_deleted_docs_and_old_segments() {
    let path = temp_dir("optimize_deletes_cleanup");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        );

    let mut opts = CollectionOptions::default();
    opts.max_buffer_size = 1024; // force multiple flush/rotate during insert
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    let mut docs = Vec::new();
    for i in 0..200u64 {
        docs.push(
            Doc::new(format!("d{i}"))
                .set("id", i as i64)
                .set("emb", vec![i as f32; 4]),
        );
        if docs.len() == 128 {
            col.insert(std::mem::take(&mut docs)).unwrap();
        }
    }
    if !docs.is_empty() {
        col.insert(docs).unwrap();
    }

    // Ensure we actually created more than one persisted segment directory.
    col.flush().unwrap();
    let seg_dirs_before: Vec<_> = std::fs::read_dir(&path)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter(|e| e.file_name().to_string_lossy().starts_with("seg_"))
        .collect();
    assert!(seg_dirs_before.len() >= 2, "expected multiple persisted segments before optimize");

    // Delete a prefix of docs.
    let to_delete: Vec<String> = (0..10u64).map(|i| format!("d{i}")).collect();
    let statuses = col.delete(to_delete).unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));

    // Optimize into a single segment and verify tombstones are applied.
    col.optimize(OptimizeOptions {
        target_segment_size: Some(u64::MAX),
        ..Default::default()
    }).unwrap();

    let seg_dirs_after: Vec<_> = std::fs::read_dir(&path)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter(|e| e.file_name().to_string_lossy().starts_with("seg_"))
        .collect();
    assert_eq!(seg_dirs_after.len(), 1, "optimize should remove old segment directories");

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 190, "deleted docs should not count as live after optimize");

    // Query should skip deleted docs (d0..d9) and return d10.. first.
    let q = VectorQuery::new("emb", vec![0.0f32; 4], 5).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 5);
    assert_eq!(docs[0].pk, "d10");
    assert_eq!(docs[1].pk, "d11");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_resets_delete_bitmap_and_stats_for_middle_deletes() {
    let path = temp_dir("optimize_delete_reset_middle");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        );

    let mut opts = CollectionOptions::default();
    opts.max_buffer_size = 1024; // force multiple persisted segments
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    let mut docs = Vec::new();
    for i in 0..200u64 {
        docs.push(
            Doc::new(format!("d{i}"))
                .set("id", i as i64)
                .set("emb", vec![i as f32; 4]),
        );
        if docs.len() == 128 {
            col.insert(std::mem::take(&mut docs)).unwrap();
        }
    }
    if !docs.is_empty() {
        col.insert(docs).unwrap();
    }

    col.flush().unwrap();

    fn current_delete_suffix(dir: &std::path::Path) -> u32 {
        let mut suffixes: Vec<u32> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                let n = name.strip_prefix("delete_")?.strip_suffix(".bitmap")?;
                n.parse::<u32>().ok()
            })
            .collect();
        suffixes.sort_unstable();
        assert!(
            !suffixes.is_empty(),
            "expected at least one delete_*.bitmap in collection dir"
        );
        *suffixes.last().unwrap()
    }

    let suffix_before_delete = current_delete_suffix(&path);

    // Delete a doc in the middle of the doc_id range (not prefix/suffix).
    let statuses = col.delete(vec!["d50".to_string()]).unwrap();
    assert_eq!(statuses.len(), 1);
    assert!(statuses[0].is_ok());
    let suffix_after_delete = current_delete_suffix(&path);
    assert_eq!(
        suffix_after_delete,
        suffix_before_delete + 1,
        "delete() should rotate the delete bitmap suffix"
    );
    assert!(
        !path.join(format!("delete_{}.bitmap", suffix_before_delete)).exists(),
        "expected previous delete bitmap to be removed after delete() rotation"
    );

    col.optimize(OptimizeOptions {
        target_segment_size: Some(u64::MAX),
        ..Default::default()
    })
    .unwrap();

    let suffix_after_optimize = current_delete_suffix(&path);
    assert_eq!(
        suffix_after_optimize, suffix_after_delete,
        "reference parity: optimize() should not rotate/reset delete tombstones"
    );
    assert!(
        path.join(format!("delete_{}.bitmap", suffix_after_optimize)).exists(),
        "expected current delete bitmap to exist after optimize()"
    );

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 199, "stats should not undercount after optimize()");

    // Query near the deleted point should not return d50.
    let q = VectorQuery::new("emb", vec![50.0f32; 4], 5).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert!(docs.iter().all(|d| d.pk != "d50"));
    assert!(
        docs.iter().any(|d| d.pk == "d49") || docs.iter().any(|d| d.pk == "d51"),
        "expected nearest neighbors around the deleted point"
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_rebuild_drops_deleted_docs_when_delete_ratio_is_high() {
    use finch_db::version::VersionManager;

    let path = temp_dir("optimize_rebuild_threshold");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        );

    let mut opts = CollectionOptions::default();
    opts.max_buffer_size = 1024;
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    // Insert 100 docs and flush.
    let docs: Vec<Doc> = (0..100u64)
        .map(|i| Doc::new(format!("d{i}")).set("id", i as i64).set("emb", vec![i as f32; 4]))
        .collect();
    for chunk in docs.chunks(128) {
        col.insert(chunk.to_vec()).unwrap();
    }
    col.flush().unwrap();

    // Delete 50% of docs -> should cross rebuild threshold (0.3) and physically drop deleted docs.
    let to_delete: Vec<String> = (0..50u64).map(|i| format!("d{i}")).collect();
    let statuses = col.delete(to_delete).unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));

    let suffix_after_delete = VersionManager::load(&path).unwrap().current().delete_suffix;

    col.optimize(OptimizeOptions {
        target_segment_size: Some(u64::MAX),
        ..Default::default()
    })
    .unwrap();

    let vm = VersionManager::load(&path).unwrap();
    let v = vm.current();
    assert_eq!(
        v.delete_suffix, suffix_after_delete,
        "reference parity: optimize should not rotate/reset delete tombstones"
    );

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 50, "rebuild optimize should drop deleted docs");

    let persisted_count: u64 = v.persisted_segments.iter().map(|s| s.doc_count).sum();
    assert_eq!(persisted_count, 50, "persisted forward stores should only contain live docs");

    // Query near the deleted region should not return d0..d49; nearest should be d50.
    let q = VectorQuery::new("emb", vec![0.0f32; 4], 1).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].pk, "d50");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_rebuild_threshold_is_strictly_greater_than_0_3_like_reference() {
    use finch_db::version::VersionManager;

    // Case 1: exactly 30% deleted -> should NOT rebuild (no physical drop).
    {
        let path = temp_dir("optimize_rebuild_threshold_boundary_no_rebuild");
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("id", DataType::Int64).not_null())
            .with_field(
                FieldSchema::new("emb", DataType::VectorFp32)
                    .with_dimension(4)
                    .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
            );
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        let docs: Vec<Doc> = (0..10u64)
            .map(|i| Doc::new(format!("d{i}")).set("id", i as i64).set("emb", vec![i as f32; 4]))
            .collect();
        col.insert(docs).unwrap();
        col.flush().unwrap();

        let statuses = col
            .delete(vec!["d0".to_string(), "d1".to_string(), "d2".to_string()])
            .unwrap();
        assert!(statuses.iter().all(|s| s.is_ok()));

        col.optimize(OptimizeOptions::default()).unwrap();

        let vm = VersionManager::load(&path).unwrap();
        let v = vm.current();
        let persisted_count: u64 = v.persisted_segments.iter().map(|s| s.doc_count).sum();
        assert_eq!(
            persisted_count, 10,
            "at exactly 0.3 delete ratio, optimize must not rebuild and should retain tombstoned docs in forward stores"
        );
        assert_eq!(v.persisted_segments.len(), 1);
        assert_eq!(v.persisted_segments[0].segment_id, 0);

        let stats = col.stats().unwrap();
        assert_eq!(stats.doc_count, 7, "stats should still reflect live docs only");

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    // Case 2: 40% deleted -> must rebuild (physical drop).
    {
        let path = temp_dir("optimize_rebuild_threshold_boundary_rebuild");
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("id", DataType::Int64).not_null())
            .with_field(
                FieldSchema::new("emb", DataType::VectorFp32)
                    .with_dimension(4)
                    .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
            );
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        let docs: Vec<Doc> = (0..10u64)
            .map(|i| Doc::new(format!("d{i}")).set("id", i as i64).set("emb", vec![i as f32; 4]))
            .collect();
        col.insert(docs).unwrap();
        col.flush().unwrap();

        let statuses = col
            .delete(vec![
                "d0".to_string(),
                "d1".to_string(),
                "d2".to_string(),
                "d3".to_string(),
            ])
            .unwrap();
        assert!(statuses.iter().all(|s| s.is_ok()));

        col.optimize(OptimizeOptions::default()).unwrap();

        let vm = VersionManager::load(&path).unwrap();
        let v = vm.current();
        let persisted_count: u64 = v.persisted_segments.iter().map(|s| s.doc_count).sum();
        assert_eq!(
            persisted_count, 6,
            "when delete ratio is > 0.3, optimize must rebuild and physically drop deleted docs"
        );
        assert_eq!(v.persisted_segments.len(), 1);
        assert_ne!(v.persisted_segments[0].segment_id, 0, "rebuild should create a new segment id");
        assert!(!path.join("seg_0").exists(), "old segment dir should be removed after rebuild");

        let stats = col.stats().unwrap();
        assert_eq!(stats.doc_count, 6);

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }
}

#[test]
fn test_optimize_removes_orphan_output_segment_dir_before_writing() {
    use finch_db::version::VersionManager;

    let path = temp_dir("optimize_orphan_output_dir");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null());

    let mut opts = CollectionOptions::default();
    opts.max_buffer_size = 1024; // force multiple persisted segments
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    let docs: Vec<Doc> = (0..200u64)
        .map(|i| Doc::new(format!("d{i}")).set("id", i as i64).set("emb", vec![i as f32; 4]))
        .collect();
    for chunk in docs.chunks(128) {
        col.insert(chunk.to_vec()).unwrap();
    }
    col.flush().unwrap();

    let vm = VersionManager::load(&path).unwrap();
    let v = vm.current();
    let active_writing = v.writing_segment_id.unwrap_or(0);
    let base_out = v.next_segment_id.max(active_writing.saturating_add(1));

    // Simulate a previous crashed optimize that left behind an orphan output directory.
    let orphan = path.join(format!("seg_{}", base_out));
    std::fs::create_dir_all(&orphan).unwrap();
    std::fs::write(orphan.join("ORPHAN"), b"stale").unwrap();
    assert!(orphan.join("ORPHAN").exists());

    col.optimize(OptimizeOptions {
        target_segment_size: Some(u64::MAX),
        ..Default::default()
    })
    .unwrap();

    // Optimize should have removed the orphan and written a valid segment directory in its place.
    assert!(path.join(format!("seg_{}", base_out)).exists());
    assert!(!path.join(format!("seg_{}/ORPHAN", base_out)).exists());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_contain_any_and_contain_all_filters() {
    let path = temp_dir("filter_contain");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("tags", DataType::ArrayString));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["red".into(), "small".into()])),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["blue".into(), "small".into()])),
        Doc::new("c")
            .set("emb", vec![0.8f32, 0.2, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["green".into()])),
    ]).unwrap();

    fn assert_contain_filters(col: &Collection) {
        let q_any = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("tags contain_any ('red', 'blue')");
        let any_results = col.query(q_any).unwrap();
        let any_pks: std::collections::HashSet<_> =
            any_results.iter().map(|d| d.pk.as_str()).collect();
        assert_eq!(any_pks.len(), 2);
        assert!(any_pks.contains("a"));
        assert!(any_pks.contains("b"));

        let q_all = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("tags contain_all ('blue', 'small')");
        let all_results = col.query(q_all).unwrap();
        assert_eq!(all_results.len(), 1);
        assert_eq!(all_results[0].pk, "b");

        let q_not_any = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("tags not contain_any ('red')");
        let not_any_results = col.query(q_not_any).unwrap();
        let not_any_pks: std::collections::HashSet<_> =
            not_any_results.iter().map(|d| d.pk.as_str()).collect();
        assert_eq!(not_any_pks.len(), 2);
        assert!(not_any_pks.contains("b"));
        assert!(not_any_pks.contains("c"));
    }

    // Validate behavior in both writing segment and persisted segments.
    assert_contain_filters(&col);
    col.flush().unwrap();
    assert_contain_filters(&col);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_array_invert_index_supports_contain_and_array_length_filters() {
    let path = temp_dir("filter_array_invert");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("tags", DataType::ArrayString).with_index(IndexParams::Invert(
                InvertIndexParams::default(),
            )),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["red".into(), "small".into()])),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["blue".into(), "small".into()])),
        Doc::new("c")
            .set("emb", vec![0.8f32, 0.2, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["green".into()])),
    ])
    .unwrap();

    fn assert_filters(col: &Collection) {
        let q_any = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("tags contain_any ('red', 'blue')");
        let any_results = col.query(q_any).unwrap();
        let any_pks: std::collections::HashSet<_> =
            any_results.iter().map(|d| d.pk.as_str()).collect();
        assert_eq!(any_pks.len(), 2);
        assert!(any_pks.contains("a"));
        assert!(any_pks.contains("b"));

        let q_len = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("array_length(tags) = 2");
        let len_results = col.query(q_len).unwrap();
        let len_pks: std::collections::HashSet<_> =
            len_results.iter().map(|d| d.pk.as_str()).collect();
        assert_eq!(len_pks.len(), 2);
        assert!(len_pks.contains("a"));
        assert!(len_pks.contains("b"));

        let q_len_gt = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("array_length(tags) > 1");
        let gt_results = col.query(q_len_gt).unwrap();
        assert_eq!(gt_results.len(), 2);
    }

    assert_filters(&col);
    col.flush().unwrap();
    assert_filters(&col);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_contain_filters_on_uint_array_accepts_i64_input_and_persists() {
    let path = temp_dir("filter_contain_uint_array");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("nums", DataType::ArrayUint32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            // Python/JS bindings naturally encode integer lists as i64; accept and persist as u32.
            .set("nums", Value::ArrayI64(vec![1, 2])),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("nums", Value::ArrayI64(vec![3, 4])),
    ])
    .unwrap();

    fn assert_uint_array_filters(col: &Collection) {
        let q_any = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("nums contain_any (2)");
        let any_results = col.query(q_any).unwrap();
        assert_eq!(any_results.len(), 1);
        assert_eq!(any_results[0].pk, "a");

        let q_all = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("nums contain_all (3, 4)");
        let all_results = col.query(q_all).unwrap();
        assert_eq!(all_results.len(), 1);
        assert_eq!(all_results[0].pk, "b");
    }

    assert_uint_array_filters(&col);
    col.flush().unwrap();
    assert_uint_array_filters(&col);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_contain_filter_list_size_bound_and_array_op_restrictions() {
    let path = temp_dir("filter_contain_bounds");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("tags", DataType::ArrayString));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["red".into(), "small".into()])),
    ]).unwrap();

    // contain list length must be <= 32.
    let mut many = Vec::new();
    for i in 0..33 {
        many.push(format!("'t{}'", i));
    }
    let filter = format!("tags contain_any ({})", many.join(", "));
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(&filter);
    assert!(col.query(q).is_err());

    // array fields only support contain_* ops.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("tags = 'red'");
    assert!(col.query(q).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_array_length_validation_error_messages_match_reference() {
    // Mirrors reference `QueryInfoTest` array_length analyzer cases:
    // - ArrayLengthNonExistField
    // - ArrayLengthOnNonArrayField
    // - ArrayLengthInvalidArgument
    // - ArrayLengthInvalidOp
    let path = temp_dir("filter_array_length_validation");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("name", DataType::String))
        .with_field(FieldSchema::new("tags", DataType::ArrayString));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("name", "alice")
        .set("tags", Value::ArrayString(vec!["red".into(), "small".into()]))])
    .unwrap();

    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(
            "array_length(not_exist_field) > 1",
        ))
        .unwrap_err();
    assert!(err.message().contains("array_length argument not found in schema"));

    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(
            "array_length(name) > 1",
        ))
        .unwrap_err();
    assert!(err.message().contains("array_length only support array"));

    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(
            "array_length(tags) > '1'",
        ))
        .unwrap_err();
    assert!(err
        .message()
        .contains("array_length right side only support integer"));

    // array_length only accepts integer literals (not integer-valued floats).
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(
            "array_length(tags) = 1.0",
        ))
        .unwrap_err();
    assert!(err
        .message()
        .contains("array_length right side only support integer"));

    // array_length compares are u32-like; negatives are rejected.
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(
            "array_length(tags) = -1",
        ))
        .unwrap_err();
    assert!(err
        .message()
        .contains("array_length right side only support integer"));

    // array_length RHS must be an integer literal token (functions are rejected).
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(
            "array_length(tags) > array_length(tags)",
        ))
        .unwrap_err();
    assert!(err
        .message()
        .contains("array_length right side only support integer"));

    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("array_length(tags) like '%'"),
        )
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_relation_expr_shape_validation_matches_reference() {
    let path = temp_dir("filter_relation_expr_shape_validation");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("rank", DataType::Int32))
        .with_field(FieldSchema::new("name", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("rank", 1i32)
        .set("name", "alice")])
    .unwrap();

    // relation expr requires identifier on LHS (no `value = field`).
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("1 = rank"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // RHS cannot be another field identifier (value_expr is CONST or FUNC).
    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("rank = name"),
        )
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // arithmetic operators are not supported in the filter grammar.
    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("rank = rank + 1"),
        )
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // `+` is not part of numeric tokens in the filter grammar.
    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = +1"),
        )
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // `- 1` is a syntax error (negative numbers must be a single token: `-1`).
    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = - 1"),
        )
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // parentheses are not allowed around values/identifiers in relation exprs.
    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = (1)"),
        )
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("(rank) = 1"),
        )
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // `-1` is accepted as an integer literal token (even if it doesn't match any rows).
    let results = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = -1"))
        .unwrap();
    assert!(results.is_empty());

    // only array_length(...) is supported as a function in relation exprs.
    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("abs(rank) = 1"),
        )
        .unwrap_err();
    assert!(err.message().contains("Function is not supported. abs"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_filter_scientific_notation_float_literals_are_supported_like_reference() {
    let path = temp_dir("filter_scientific_notation_floats");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float64));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("score", 1000.0f64)])
        .unwrap();

    for filter in ["score = 1e3", "score = 1e+3", "score = 1E3", "score = 1E+3"] {
        let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(filter);
        let out = col.query(q).unwrap();
        assert_eq!(out.len(), 1, "filter={filter}");
        assert_eq!(out[0].pk, "a");
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_filter_null_literal_and_empty_in_list_are_syntax_errors_like_reference() {
    let path = temp_dir("filter_null_and_empty_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("rank", DataType::Int32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("rank", 1i32)])
        .unwrap();

    // reference grammar parity: NULL is not a valid constant in relation expressions.
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = NULL"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("rank IN (NULL)"),
        )
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // reference grammar parity: `IN ()` is a syntax error.
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank IN ()"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_like_wildcards() {
    let path = temp_dir("filter_like");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("name", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("name", "alice"),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("name", "alix"),
        Doc::new("c").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("name", "ali1"),
        Doc::new("d").set("emb", vec![0.7f32, 0.3, 0.0, 0.0]).set("name", "bob"),
    ]).unwrap();

    let q_prefix = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("name LIKE 'ali%'");
    let prefix_results = col.query(q_prefix).unwrap();
    assert_eq!(prefix_results.len(), 3);

    let q_suffix = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("name LIKE '%ix'");
    let suffix_results = col.query(q_suffix).unwrap();
    assert_eq!(suffix_results.len(), 1);
    assert_eq!(suffix_results[0].pk, "b");

    let q_single_char = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("name LIKE 'ali_'");
    let single_char_results = col.query(q_single_char).unwrap();
    let single_char_pks: std::collections::HashSet<_> =
        single_char_results.iter().map(|d| d.pk.as_str()).collect();
    assert_eq!(single_char_pks.len(), 2);
    assert!(single_char_pks.contains("b"));
    assert!(single_char_pks.contains("c"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Flush and persisted segment search ────────────────────────────────────────

#[test]
fn test_flush_creates_persisted_segment() {
    let path = temp_dir("flush");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "alpha")]).unwrap();

    let stats_before = col.stats().unwrap();
    assert_eq!(stats_before.segment_count, 1); // Only writing segment

    col.flush().unwrap();

    let stats_after = col.stats().unwrap();
    assert_eq!(stats_after.segment_count, 2); // Writing + persisted

    // Doc should still be queryable from persisted segment
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Create Index ──────────────────────────────────────────────────────────────

#[test]
fn test_create_flat_index_and_search() {
    let path = temp_dir("flat_index");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
        make_doc("d3", vec![0.0, 0.0, 1.0, 0.0], "c"),
    ]).unwrap();

    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
        CreateIndexOptions::default(),
    ).unwrap();

    // After create_index, the writing segment is flushed and index is built
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── DDL: add / drop / alter column ───────────────────────────────────────────

#[test]
fn test_add_column() {
    let path = temp_dir("add_col");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
    ]).unwrap();

    // add_column supports basic numeric scalar types (nullable by default).
    col.add_column(FieldSchema::new("num", DataType::Int32), AddColumnOptions::default())
        .unwrap();

    let info = col.schema_info();
    assert!(info.has_field("num"), "num field should exist after add_column");

    // Backfilled column is NULL for existing docs.
    let fetched = col.fetch(vec!["d1".to_string(), "d2".to_string()]).unwrap();
    assert!(fetched["d1"].is_null("num"));
    assert!(fetched["d2"].is_null("num"));

    // Adding the same field again should fail
    let err = col.add_column(FieldSchema::new("num", DataType::Int32), AddColumnOptions::default());
    assert!(err.is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_add_column_with_expression_backfills_values_and_persists() {
    let path = temp_dir("add_col_expr");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("a", DataType::Int32))
        .with_field(FieldSchema::new("b", DataType::Int32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col.insert(vec![
        Doc::new("d1")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("a", 2i32)
            .set("b", 3i32),
        Doc::new("d2")
            .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
            .set("a", 10i32)
            .set("b", -4i32),
    ]).unwrap();
    assert!(
        statuses.iter().all(|s| s.is_ok()),
        "all inserts should succeed (got: {:?})",
        statuses
    );

    col.add_column_with_expression(
        FieldSchema::new("c", DataType::Int32),
        Some("a + b * 2"),
        AddColumnOptions::default(),
    ).unwrap();

    let fetched = col.fetch(vec!["d1".to_string(), "d2".to_string()]).unwrap();
    assert_eq!(fetched["d1"].get("c"), Some(&Value::I32(8)));
    assert_eq!(fetched["d2"].get("c"), Some(&Value::I32(2)));

    drop(col);
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    let fetched = col.fetch(vec!["d1".to_string(), "d2".to_string()]).unwrap();
    assert_eq!(fetched["d1"].get("c"), Some(&Value::I32(8)));
    assert_eq!(fetched["d2"].get("c"), Some(&Value::I32(2)));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_add_column_not_null_requires_expression() {
    let path = temp_dir("add_col_not_null_requires_expr");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let result = col.add_column_with_expression(
        FieldSchema::new("x", DataType::Int32).not_null(),
        None,
        AddColumnOptions::default(),
    );
    assert!(result.is_err(), "non-null add_column must provide expression");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_drop_column() {
    let path = temp_dir("drop_col");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.add_column(FieldSchema::new("x", DataType::Int32), AddColumnOptions::default())
        .unwrap();
    col.drop_column("x").unwrap();
    let info = col.schema_info();
    assert!(!info.has_field("x"), "x field should be gone after drop_column");

    // Dropping non-existent field should fail
    assert!(col.drop_column("nonexistent").is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_alter_column_rename() {
    let path = temp_dir("alter_col");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.add_column(FieldSchema::new("x", DataType::Int32), AddColumnOptions::default())
        .unwrap();
    col.alter_column("x", Some("category"), None, AlterColumnOptions::default())
        .unwrap();
    let info = col.schema_info();
    assert!(!info.has_field("x"), "old name should be gone");
    assert!(info.has_field("category"), "new name should exist");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Optimize (segment merging) ────────────────────────────────────────────────

#[test]
fn test_optimize_merges_segments() {
    let path = temp_dir("optimize");
    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 50) as usize;
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Insert enough docs to create multiple segments.
    for i in 0..doc_count {
        let pk = format!("d{}", i);
        let vec = vec![i as f32, 0.0, 0.0, 0.0];
        col.insert(vec![Doc::new(&pk).set("emb", vec)]).unwrap();
    }

    // Flush to push to persisted segments
    col.flush().unwrap();
    let stats_before = col.stats().unwrap();
    let segs_before = stats_before.segment_count;

    col.optimize(OptimizeOptions::default()).unwrap();

    let stats_after = col.stats().unwrap();
    // After merging, there should be fewer segments
    assert!(
        stats_after.segment_count <= segs_before,
        "optimize should not increase segment count"
    );
    // All docs should still be queryable
    assert_eq!(stats_after.doc_count, doc_count as u64);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_with_invert_index_does_not_reuse_writing_segment_id() {
    let path = temp_dir("optimize_invert_lock");
    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 100) as usize;
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("id", DataType::Int64)
                .with_index(IndexParams::Invert(InvertIndexParams::default()))
        )
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs: Vec<Doc> = (0..doc_count)
        .map(|i| {
            let mut v = vec![0.0f32; 4];
            v[i % 4] = 1.0;
            Doc::new(format!("d{}", i)).set("emb", v).set("id", i as i64)
        })
        .collect();
    for chunk in docs.chunks(1024) {
        col.insert(chunk.to_vec()).unwrap();
    }

    // Regression check: optimize should not conflict with the active writing segment's
    // invert-index RocksDB lock.
    col.optimize(OptimizeOptions::default()).unwrap();

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, doc_count as u64);

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 3);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── GroupBy query ─────────────────────────────────────────────────────────────

#[test]
fn test_group_by_query() {
    let path = temp_dir("group_by");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("category", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("category", "A"),
        Doc::new("d2").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("category", "A"),
        Doc::new("d3").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]).set("category", "B"),
        Doc::new("d4").set("emb", vec![0.0f32, 0.9, 0.1, 0.0]).set("category", "B"),
        // NULL group-by keys are ignored (no NULL group).
        Doc::new("d5").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]),
    ]).unwrap();

    let base = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10);
    let group_query = GroupByVectorQuery {
        base,
        group_by_field: "category".to_string(),
        // group_topk = groups, group_count = docs per group
        group_count: 2,
        group_topk: 1,
    };

    let results = col.group_by_query(group_query).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].group_value, Value::String("A".to_string()));
    assert_eq!(results[0].docs.len(), 2);
    assert_eq!(results[0].docs[0].pk, "d1");
    assert_eq!(results[0].docs[1].pk, "d2");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_group_by_system_column_does_not_leak_doc_id_by_default() {
    let path = temp_dir("group_by_system_uid");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("category", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("category", "A"),
        Doc::new("d2").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("category", "A"),
        Doc::new("d3").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]).set("category", "B"),
    ])
    .unwrap();

    let mut base = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10);
    base.include_doc_id = false;

    let group_query = GroupByVectorQuery {
        base,
        group_by_field: SYS_GLOBAL_DOC_ID.to_string(),
        group_count: 1,
        group_topk: 2,
    };
    let results = col.group_by_query(group_query).unwrap();
    assert_eq!(results.len(), 2);
    assert!(matches!(results[0].group_value, Value::U64(_)));
    assert_eq!(results[0].docs.len(), 1);
    assert_eq!(results[0].docs[0].doc_id, 0);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_group_by_validation_matches_reference() {
    let path = temp_dir("group_by_validation");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("category", DataType::String))
        .with_field(FieldSchema::new("tags", DataType::ArrayString));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("category", "A")
        .set("tags", vec!["x".to_string()])])
        .unwrap();

    // Missing vector query.
    let group_query = GroupByVectorQuery {
        base: VectorQuery::new("", Vec::new(), 10).with_filter("category = 'A'"),
        group_by_field: "category".to_string(),
        group_count: 1,
        group_topk: 1,
    };
    let err = col.group_by_query(group_query).unwrap_err();
    assert!(err.message.contains("group by should has vector query"));

    // Missing vector payload (field_name present but query_vector empty) is also rejected.
    let group_query = GroupByVectorQuery {
        base: VectorQuery::new("emb", Vec::new(), 10).with_filter("category = 'A'"),
        group_by_field: "category".to_string(),
        group_count: 1,
        group_topk: 1,
    };
    let err = col.group_by_query(group_query).unwrap_err();
    assert!(err.message.contains("group by should has vector query"));

    // Missing group-by field.
    let group_query = GroupByVectorQuery {
        base: VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10),
        group_by_field: "missing".to_string(),
        group_count: 1,
        group_topk: 1,
    };
    let err = col.group_by_query(group_query).unwrap_err();
    assert!(err.message.contains("not defined in schema"));

    // Array group-by field is rejected.
    let group_query = GroupByVectorQuery {
        base: VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10),
        group_by_field: "tags".to_string(),
        group_count: 1,
        group_topk: 1,
    };
    let err = col.group_by_query(group_query).unwrap_err();
    assert!(err.message.contains("group by fields should not be array data type"));

    // Vector group-by field is treated as "not defined in schema" (reference analyzer behavior).
    let group_query = GroupByVectorQuery {
        base: VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10),
        group_by_field: "emb".to_string(),
        group_count: 1,
        group_topk: 1,
    };
    let err = col.group_by_query(group_query).unwrap_err();
    assert!(err.message.contains("not defined in schema"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Persistence / reopen ──────────────────────────────────────────────────────

#[test]
fn test_reopen_collection() {
    let path = temp_dir("reopen");
    let schema = basic_schema(4);

    // Create and populate
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "alpha")]).unwrap();
        col.flush().unwrap();
        // col dropped here, lock released
    }

    // Reopen and verify
    {
        let col = Collection::open(&path, CollectionOptions::default()).unwrap();
        let stats = col.stats().unwrap();
        assert_eq!(stats.doc_count, 1);

        let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
        assert!(fetched.contains_key("d1"));

        let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1);
        let results = col.query(q).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].pk, "d1");
    }

    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_reopen_preserves_schema() {
    let path = temp_dir("reopen_schema");
    let schema = CollectionSchema::new("my_col")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(8))
        .with_field(FieldSchema::new("title", DataType::String))
        .with_field(FieldSchema::new("score", DataType::Float32));

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        drop(col);
    }

    {
        let col = Collection::open(&path, CollectionOptions::default()).unwrap();
        let info = col.schema_info();
        assert_eq!(info.name, "my_col");
        assert!(info.has_field("emb"));
        assert!(info.has_field("title"));
        assert!(info.has_field("score"));
    }

    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_reopen_preserves_invert_extended_wildcard_param() {
    let path = temp_dir("reopen_invert_ext_wc");
    let inv = InvertIndexParams {
        enable_range_optimization: false,
        enable_extended_wildcard: true,
    };

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("label", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(inv.clone())),
        );

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.flush().unwrap();
        drop(col);
    }

    {
        let col = Collection::open(&path, CollectionOptions::default()).unwrap();
        let info = col.schema_info();
        let params = info
            .get_field("label")
            .and_then(|f| f.index_params.clone())
            .expect("label should have an index");
        let IndexParams::Invert(loaded) = params else {
            panic!("expected invert index params");
        };
        assert_eq!(loaded.enable_range_optimization, inv.enable_range_optimization);
        assert_eq!(loaded.enable_extended_wildcard, inv.enable_extended_wildcard);
    }

    std::fs::remove_dir_all(&path).ok();
}

// ── Schema validation ─────────────────────────────────────────────────────────

#[test]
fn test_schema_validation_empty_name() {
    let path = temp_dir("schema_val");
    let schema = CollectionSchema::new("")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));
    assert!(Collection::create_and_open(&path, schema, CollectionOptions::default()).is_err());
}

#[test]
fn test_schema_validation_vector_no_dim() {
    let path = temp_dir("schema_dim");
    // Vector field without dimension should fail validation
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32)); // no dimension
    assert!(Collection::create_and_open(&path, schema, CollectionOptions::default()).is_err());
}

#[test]
fn test_query_contain_empty_list_semantics_match_reference() {
    let path = temp_dir("contain_empty_list_semantics");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("tags", DataType::ArrayString));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col.insert(vec![
        // Missing tags => NULL
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        // Explicit null tags => NULL
        Doc::new("d2")
            .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
            .set("tags", Value::Null),
        // Non-null tags
        Doc::new("d3")
            .set("emb", vec![0.0f32, 0.0, 1.0, 0.0])
            .set("tags", Value::ArrayString(vec!["a".to_string()])),
        // Empty-but-non-null tags
        Doc::new("d4")
            .set("emb", vec![0.0f32, 0.0, 0.0, 1.0])
            .set("tags", Value::ArrayString(Vec::<String>::new())),
    ])
    .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));

    fn pks(col: &Collection, filter: &str) -> Vec<String> {
        let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(filter);
        let mut out: Vec<String> = col.query(q).unwrap().iter().map(|d| d.pk.clone()).collect();
        out.sort();
        out
    }

    // `contain_any()` => false.
    assert!(pks(&col, "tags contain_any ()").is_empty());
    // `contain_all()` => `is not null`.
    assert_eq!(pks(&col, "tags contain_all ()"), vec!["d3".to_string(), "d4".to_string()]);
    // `not contain_all()` => false.
    assert!(pks(&col, "tags NOT CONTAIN_ALL ()").is_empty());
    // `not contain_any()` => `is not null`.
    assert_eq!(pks(&col, "tags NOT CONTAIN_ANY ()"), vec!["d3".to_string(), "d4".to_string()]);

    // Persist and re-check.
    col.flush().unwrap();
    assert!(pks(&col, "tags contain_any ()").is_empty());
    assert_eq!(pks(&col, "tags contain_all ()"), vec!["d3".to_string(), "d4".to_string()]);
    assert!(pks(&col, "tags NOT CONTAIN_ALL ()").is_empty());
    assert_eq!(pks(&col, "tags NOT CONTAIN_ANY ()"), vec!["d3".to_string(), "d4".to_string()]);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_invert_index_tracks_null_and_nonnull_for_is_null_filters() {
    let path = temp_dir("invert_null_nonnull_markers");

    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2))),
        )
        .with_field(
            FieldSchema::new("tag", DataType::String)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![
            // Missing tag => IS NULL
            Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
            // Explicit null => IS NULL
            Doc::new("d2")
                .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("tag", Value::Null),
            // Non-null => IS NOT NULL
            Doc::new("d3")
                .set("emb", vec![0.0f32, 0.0, 1.0, 0.0])
                .set("tag", "x"),
        ])
        .unwrap();
        col.flush().unwrap();
    }

    let ro_opts = CollectionOptions {
        read_only: true,
        enable_mmap: false,
        index_storage: None,
        forward_storage: None,
        max_buffer_size: CollectionOptions::DEFAULT_MAX_BUFFER_SIZE,
        forward_file_format: None,
    };

    let (d1_id, d2_id, d3_id) = {
        let col = Collection::open(&path, ro_opts).unwrap();
        let fetched = col
            .fetch(vec!["d1".to_string(), "d2".to_string(), "d3".to_string()])
            .unwrap();
        (
            fetched.get("d1").unwrap().doc_id,
            fetched.get("d2").unwrap().doc_id,
            fetched.get("d3").unwrap().doc_id,
        )
    };

    // Find the segment's invert index that contains our entries (post-flush,
    // the new writing segment may exist but should be empty).
    let mut idx: Option<InvertIndex> = None;
    for entry in std::fs::read_dir(&path).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("seg_") {
            continue;
        }
        let inv_path = entry.path().join("tag_invert");
        if !inv_path.exists() {
            continue;
        }
        let ro = InvertIndex::open_read_only(
            &inv_path,
            "tag".to_string(),
            DataType::String,
            InvertIndexParams::default(),
        )
        .unwrap();
        if ro.lookup_is_null().unwrap().len() > 0 || ro.lookup_is_not_null().unwrap().len() > 0 {
            idx = Some(ro);
            break;
        }
    }
    let idx = idx.expect("expected to find a tag_invert RocksDB with entries");

    let nulls = idx.lookup_is_null().unwrap();
    assert!(nulls.contains(d1_id));
    assert!(nulls.contains(d2_id));
    assert!(!nulls.contains(d3_id));

    let nonnulls = idx.lookup_is_not_null().unwrap();
    assert!(!nonnulls.contains(d1_id));
    assert!(!nonnulls.contains(d2_id));
    assert!(nonnulls.contains(d3_id));

    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_eq_or_rewrites_to_in_and_ne_or_rewrites_to_not_in_like_reference() {
    let path = temp_dir("rewrite_eq_or_ne_or");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("age", DataType::Int64));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            Doc::new("d10")
                .set("emb", vec![10.0f32, 0.0, 0.0, 0.0])
                .set("age", 10_i64),
            Doc::new("d20")
                .set("emb", vec![20.0f32, 0.0, 0.0, 0.0])
                .set("age", 20_i64),
            Doc::new("d30")
                .set("emb", vec![30.0f32, 0.0, 0.0, 0.0])
                .set("age", 30_i64),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));

    fn pks(col: &Collection, filter: &str) -> Vec<String> {
        let q = VectorQuery::new("emb", vec![0.0, 0.0, 0.0, 0.0], 10).with_filter(filter);
        let mut out: Vec<String> = col.query(q).unwrap().iter().map(|d| d.pk.clone()).collect();
        out.sort();
        out
    }

    // `a = 10 OR a = 20` becomes `a IN (10,20)` (same results).
    assert_eq!(pks(&col, "age = 10 OR age = 20"), vec!["d10".to_string(), "d20".to_string()]);

    // `a != 10 OR a != 20` becomes `a NOT IN (10,20)` (non-standard,
    // but matches reference simple_rewriter_test expectations).
    assert_eq!(pks(&col, "age != 10 OR age != 20"), vec!["d30".to_string()]);

    col.flush().unwrap();
    assert_eq!(pks(&col, "age = 10 OR age = 20"), vec!["d10".to_string(), "d20".to_string()]);
    assert_eq!(pks(&col, "age != 10 OR age != 20"), vec!["d30".to_string()]);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_create_invert_index_builds_null_markers_for_is_null_pushdown() {
    let path = temp_dir("create_invert_null_markers");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("tag", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            // Missing tag => NULL
            Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
            // Explicit null => NULL
            Doc::new("d2")
                .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("tag", Value::Null),
            // Non-null => IS NOT NULL
            Doc::new("d3")
                .set("emb", vec![0.0f32, 0.0, 1.0, 0.0])
                .set("tag", "x"),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // Build invert index after the fact (DDL). This must include NULL/nonnull
    // markers so `IS NULL` pushdown stays correct.
    col.create_index(
        "tag",
        IndexParams::Invert(InvertIndexParams::default()),
        CreateIndexOptions::default(),
    )
    .unwrap();

    fn pks(col: &Collection, filter: &str) -> Vec<String> {
        let q = VectorQuery::new("emb", vec![0.0, 0.0, 0.0, 0.0], 10).with_filter(filter);
        let mut out: Vec<String> = col.query(q).unwrap().iter().map(|d| d.pk.clone()).collect();
        out.sort();
        out
    }

    assert_eq!(pks(&col, "tag IS NULL"), vec!["d1".to_string(), "d2".to_string()]);
    assert_eq!(pks(&col, "tag IS NOT NULL"), vec!["d3".to_string()]);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_schema_default_max_docs_matches_compat_default() {
    let schema = CollectionSchema::new("test");
    assert_eq!(schema.max_doc_count_per_segment, MAX_DOC_COUNT_PER_SEGMENT);
}

#[test]
fn test_schema_validation_rejects_too_small_segment_limit() {
    let path = temp_dir("schema_small_seg");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD - 1);
    assert!(Collection::create_and_open(&path, schema, CollectionOptions::default()).is_err());
}

#[test]
fn test_sql_filter_allows_keyword_field_names_like_reference() {
    let path = temp_dir("keyword_fields_filter");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("and", DataType::Int64))
        .with_field(FieldSchema::new("or", DataType::String))
        .with_field(FieldSchema::new("select", DataType::Int64));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            Doc::new("d1")
                .set("and", 1_i64)
                .set("or", "x")
                .set("select", 9_i64),
            Doc::new("d2")
                .set("and", 2_i64)
                .set("or", "y")
                .set("select", 10_i64),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));

    // Filter-only query: empty field_name means "no vector query".
    fn pks(col: &Collection, filter: &str) -> Vec<String> {
        let q = VectorQuery::new("", Vec::<f32>::new(), 10).with_filter(filter);
        let mut out: Vec<String> = col.query(q).unwrap().iter().map(|d| d.pk.clone()).collect();
        out.sort();
        out
    }

    assert_eq!(pks(&col, "and = 1"), vec!["d1".to_string()]);
    assert_eq!(pks(&col, "or = 'y'"), vec!["d2".to_string()]);
    assert_eq!(pks(&col, "select != 10"), vec!["d1".to_string()]);

    // Ensure keyword operators still work: `OR` here is the boolean operator.
    assert_eq!(
        pks(&col, "or = 'x' OR and = 2"),
        vec!["d1".to_string(), "d2".to_string()]
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── HNSW index ───────────────────────────────────────────────────────────────

#[test]
fn test_hnsw_index_search() {
    let path = temp_dir("hnsw");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(8));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Insert 20 docs to give HNSW something to work with
    let docs: Vec<Doc> = (0..20).map(|i| {
        let mut v = vec![0.0f32; 8];
        v[i % 8] = 1.0;
        Doc::new(format!("d{}", i)).set("emb", v)
    }).collect();
    col.insert(docs).unwrap();

    col.create_index(
        "emb",
        IndexParams::Hnsw(HnswIndexParams {
            m: 8,
            ef_construction: 100,
            scaling_factor: 50,
            metric: MetricType::L2,
            quantize: Default::default(),
            build_concurrency: None,
        }),
        CreateIndexOptions::default(),
    ).unwrap();

    let q = VectorQuery::new("emb", {
        let mut v = vec![0.0f32; 8];
        v[0] = 1.0;
        v
    }, 3).with_params(QueryParams { ef: Some(50), n_probe: None, ..Default::default() });

    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    // Top result should be any of d0, d8, d16 — all have vector [1,0,0,0,0,0,0,0]
    let top_idx: usize = results[0].pk[1..].parse().unwrap();
    assert_eq!(
        top_idx % 8, 0,
        "Expected a doc from the [1,0,...] cluster as top result, got {}",
        results[0].pk
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Concurrent reads ──────────────────────────────────────────────────────────

#[test]
fn test_concurrent_reads() {
    let path = temp_dir("concurrent");
    let schema = basic_schema(4);
    let col = Arc::new(
        Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap()
    );

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
    ]).unwrap();

    // Spawn 4 concurrent query threads
    let handles: Vec<_> = (0..4).map(|_| {
        let col_clone = col.clone();
        std::thread::spawn(move || {
            let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
            let results = col_clone.query(q).unwrap();
            assert!(!results.is_empty());
        })
    }).collect();

    for h in handles {
        h.join().unwrap();
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_high_concurrency_queries_do_not_deadlock() {
    let path = temp_dir("concurrent_high");
    let schema = basic_schema(16);
    let col = Arc::new(Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap());

    // Create one persisted segment and leave some docs in the writing segment so
    // each query touches both paths.
    let docs: Vec<Doc> = (0..200)
        .map(|i| {
            let mut v = vec![0.0f32; 16];
            v[i % 16] = 1.0;
            make_doc(&format!("p{}", i), v, if i % 2 == 0 { "a" } else { "b" })
        })
        .collect();
    col.insert(docs).unwrap();
    col.flush().unwrap();

    let docs2: Vec<Doc> = (200..260)
        .map(|i| {
            let mut v = vec![0.0f32; 16];
            v[i % 16] = 1.0;
            make_doc(&format!("w{}", i), v, if i % 2 == 0 { "a" } else { "b" })
        })
        .collect();
    col.insert(docs2).unwrap();

    let threads = 16usize;
    let iters = 25usize;
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let col_clone = col.clone();
            std::thread::spawn(move || {
                for i in 0..iters {
                    let mut q = vec![0.0f32; 16];
                    q[(t + i) % 16] = 1.0;
                    let query = VectorQuery::new("emb", q, 10).with_filter("label = 'a'");
                    let results = col_clone.query(query).unwrap();
                    assert!(!results.is_empty());
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Schema info ───────────────────────────────────────────────────────────────

#[test]
fn test_stats_with_deletes() {
    let path = temp_dir("stats_del");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
        make_doc("d3", vec![0.0, 0.0, 1.0, 0.0], "c"),
    ]).unwrap();

    assert_eq!(col.stats().unwrap().doc_count, 3);

    col.delete(vec!["d1".to_string(), "d3".to_string()]).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── IVF index ─────────────────────────────────────────────────────────────────

#[test]
fn test_ivf_index_search() {
    let path = temp_dir("ivf");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // IVF needs at least n_list docs; use n_list=4 with 20 docs
    let docs: Vec<Doc> = (0..20).map(|i| {
        let mut v = vec![0.0f32; 4];
        v[i % 4] = 1.0;
        Doc::new(format!("d{}", i)).set("emb", v)
    }).collect();
    col.insert(docs).unwrap();

    col.create_index(
        "emb",
        IndexParams::Ivf(IvfIndexParams { n_list: 4, n_iters: 5, use_soar: false, l1_index: None, metric: MetricType::L2, quantize: Default::default() }),
        CreateIndexOptions::default(),
    ).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3)
        .with_params(QueryParams { ef: None, n_probe: Some(4), ..Default::default() });
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    // d0 and d4/d8/d12/d16 all have [1,0,0,0] — top result must be one of them
    let top_idx: usize = results[0].pk[1..].parse().unwrap();
    assert_eq!(top_idx % 4, 0, "top result should be in the [1,0,0,0] cluster");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_ivf_index_auto_n_list_zero_does_not_panic() {
    let path = temp_dir("ivf_auto_nlist");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs: Vec<Doc> = (0..12).map(|i| {
        let mut v = vec![0.0f32; 4];
        v[i % 4] = 1.0;
        Doc::new(format!("d{}", i)).set("emb", v)
    }).collect();
    col.insert(docs).unwrap();

    col.create_index(
        "emb",
        IndexParams::Ivf(IvfIndexParams {
            n_list: 0, // auto
            n_iters: 2,
            use_soar: false,
            l1_index: None,
            metric: MetricType::L2,
            quantize: Default::default(),
        }),
        CreateIndexOptions::default(),
    ).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3)
        .with_params(QueryParams { n_probe: Some(4), ..Default::default() });
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── bf_pks query restriction ─────────────────────────────────────────────────

#[test]
fn test_query_bf_pks_restricts_results() {
    let path = temp_dir("bf_pks");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("2").set("emb", vec![0.9f32, 0.0, 0.0, 0.0]),
        Doc::new("3").set("emb", vec![0.8f32, 0.0, 0.0, 0.0]),
    ]).unwrap();

    // Without bf_pks, pk "1" should be the nearest neighbor.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert_eq!(results[0].pk, "1");

    // With bf_pks, "1" must not appear even though it is the nearest.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3)
        .with_params(QueryParams {
            bf_pks: Some(vec!["2".to_string(), "3".to_string(), "999".to_string()]),
            ..Default::default()
        });
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    assert!(results.iter().all(|d| d.pk == "2" || d.pk == "3"));
    assert_ne!(results[0].pk, "1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_validation_rejects_bad_inputs() {
    let path = temp_dir("query_validate");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("sparse_emb", DataType::SparseFp32).with_dimension(1000));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // topk too large
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2000);
    assert!(col.query(q).is_err());

    // output_fields too large
    let many_fields: Vec<String> = (0..2000).map(|i| format!("f{}", i)).collect();
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1).with_output_fields(many_fields);
    assert!(col.query(q).is_err());

    // dense dimension mismatch
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0], 1);
    assert!(col.query(q).is_err());

    // sparse indices too large
    let mut q = VectorQuery::new("sparse_emb", Vec::new(), 1);
    q.sparse_indices = (0..5000u32).collect();
    q.sparse_values = vec![1.0f32; 5000];
    assert!(col.query(q).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_empty_query_vector_is_treated_as_filter_only_like_reference() {
    let path = temp_dir("empty_query_vector_filter_only");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
        make_doc("d2", vec![0.0, 0.0, 1.0, 0.0], "d2"),
    ])
    .unwrap();
    col.flush().unwrap();

    // Field name is set, but query_vector is empty -> treat as filter-only.
    let mut q = VectorQuery::new("emb", Vec::new(), 10).with_filter("label = 'd1'");
    q.output_fields = Some(vec!["label".to_string()]);
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d1");

    // If a vector payload exists but field_name is empty, reject it.
    let err = col.query(VectorQuery::new("", vec![1.0f32, 0.0, 0.0, 0.0], 10)).unwrap_err();
    assert!(err.message.contains("vector_field"), "err={err:?}");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Sparse vector query ───────────────────────────────────────────────────────

#[test]
fn test_sparse_vector_query() {
    let path = temp_dir("sparse");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("sparse_emb", DataType::SparseFp32).with_dimension(1000));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("sparse_emb", Value::SparseF32 {
            indices: vec![0, 5, 10],
            values: vec![1.0, 0.5, 0.3],
        }),
        Doc::new("d2").set("sparse_emb", Value::SparseF32 {
            indices: vec![1, 6, 100],
            values: vec![1.0, 0.5, 0.3],
        }),
        Doc::new("d3").set("sparse_emb", Value::SparseF32 {
            indices: vec![0, 5, 10],
            values: vec![0.8, 0.4, 0.2],
        }),
    ]).unwrap();

    // Sparse query matching d1 and d3 (indices 0, 5, 10)
    let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
    q.sparse_indices = vec![0, 5, 10];
    q.sparse_values = vec![1.0, 0.5, 0.3];

    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    // d1 has the highest inner product with the query
    assert_eq!(results[0].pk, "d1");
    assert!(results.iter().all(|d| d.pk != "d2"), "d2 has no shared indices");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sparse_vectors_are_canonicalized_sort_and_dedup_on_write_and_query() {
    let path = temp_dir("sparse_normalize");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("sparse_emb", DataType::SparseFp32).with_dimension(10_000));

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        // Unsorted indices with duplicates.
        col.insert(vec![Doc::new("d1").set(
            "sparse_emb",
            Value::SparseF32 {
                indices: vec![10, 5, 10, 0],
                values: vec![1.0, 2.0, 3.0, 4.0],
            },
        )])
        .unwrap();

        let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
        let d1 = fetched.get("d1").expect("d1 fetch");
        match d1.get("sparse_emb") {
            Some(Value::SparseF32 { indices, values }) => {
                assert_eq!(indices, &vec![0, 5, 10]);
                assert_eq!(values, &vec![4.0, 2.0, 4.0]); // 10 merged: 1.0 + 3.0
            }
            other => panic!("expected SparseF32, got {other:?}"),
        }

        // Query with unsorted indices and duplicates should behave identically.
        let mut q = VectorQuery::new("sparse_emb", Vec::new(), 1);
        q.sparse_indices = vec![10, 0, 10, 5];
        q.sparse_values = vec![1.0, 4.0, 3.0, 2.0];
        let got = col.query(q).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].pk, "d1");

        col.flush().unwrap();
    }

    // Reopen: canonicalization persists through forward-store roundtrips.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    let d1 = fetched.get("d1").expect("d1 fetch after reopen");
    match d1.get("sparse_emb") {
        Some(Value::SparseF32 { indices, values }) => {
            assert_eq!(indices, &vec![0, 5, 10]);
            assert_eq!(values, &vec![4.0, 2.0, 4.0]);
        }
        other => panic!("expected SparseF32 after reopen, got {other:?}"),
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_insert_sparse_f16_is_accepted_and_queryable() {
    let path = temp_dir("sparse_f16_insert");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("sparse_emb", DataType::SparseFp16)
                .with_index(IndexParams::FlatSparse(FlatIndexParams {
                    metric: MetricType::InnerProduct,
                    quantize: QuantizeType::Undefined,
                    column_major: false,
                })),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("sparse_emb", Value::SparseF16 {
            indices: vec![0, 5, 10],
            values: vec![
                f16::from_f32(1.0),
                f16::from_f32(0.5),
                f16::from_f32(0.3),
            ],
        }),
        Doc::new("d2").set("sparse_emb", Value::SparseF16 {
            indices: vec![1, 6, 100],
            values: vec![
                f16::from_f32(1.0),
                f16::from_f32(0.5),
                f16::from_f32(0.3),
            ],
        }),
    ])
    .unwrap();

    col.flush().unwrap();

    let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
    q.sparse_indices = vec![0, 5, 10];
    q.sparse_values = vec![1.0, 0.5, 0.3];
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sparse_index_persisted_flat_fp16() {
    let path = temp_dir("sparse_idx_flat_fp16");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("sparse_emb", DataType::SparseFp32)
                .with_dimension(1000)
                .with_index(IndexParams::FlatSparse(FlatIndexParams {
                    metric: MetricType::InnerProduct,
                    quantize: QuantizeType::Fp16,
                    column_major: false,
                })),
        );

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        col.insert(vec![
            Doc::new("d1").set("sparse_emb", Value::SparseF32 {
                indices: vec![0, 5, 10],
                values: vec![1.0, 0.5, 0.3],
            }),
            Doc::new("d2").set("sparse_emb", Value::SparseF32 {
                indices: vec![1, 6, 100],
                values: vec![1.0, 0.5, 0.3],
            }),
            Doc::new("d3").set("sparse_emb", Value::SparseF32 {
                indices: vec![0, 5, 10],
                values: vec![0.8, 0.4, 0.2],
            }),
        ]).unwrap();

        // Flush to persisted segments; sparse vectors must remain queryable and
        // the sparse index must build/load successfully.
        col.flush().unwrap();

        let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
        q.sparse_indices = vec![0, 5, 10];
        q.sparse_values = vec![1.0, 0.5, 0.3];

        let results = col.query(q).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].pk, "d1");
        assert!(results.iter().all(|d| d.pk != "d2"));
    }

    // Reopen: index must reload and queries must still work.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
    q.sparse_indices = vec![0, 5, 10];
    q.sparse_values = vec![1.0, 0.5, 0.3];
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Invert index ──────────────────────────────────────────────────────────────

#[test]
fn test_invert_index_filter() {
    let path = temp_dir("invert");
    // Invert index is declared in schema (built inline during insert), not via create_index
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("category", DataType::String)
                .with_index(IndexParams::Invert(InvertIndexParams::default()))
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("category", "science"),
        Doc::new("d2").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("category", "art"),
        Doc::new("d3").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("category", "science"),
    ]).unwrap();

    // Filter-based query should work correctly with invert index
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("category = 'science'");
    let results = col.query(q).unwrap();

    assert!(!results.is_empty());
    for doc in &results {
        assert_eq!(doc.get_str("category").unwrap(), "science");
    }
    assert!(results.iter().all(|d| d.pk != "d2"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Read-only mode ────────────────────────────────────────────────────────────

#[test]
fn test_read_only_rejects_mutations() {
    let path = temp_dir("readonly");
    let schema = basic_schema(4);

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")]).unwrap();
        col.flush().unwrap();
    }

    let opts = CollectionOptions {
        read_only: true,
        enable_mmap: false,
        index_storage: None,
        forward_storage: None,
        max_buffer_size: CollectionOptions::DEFAULT_MAX_BUFFER_SIZE,
        forward_file_format: None,
    };
    let col = Collection::open(&path, opts).unwrap();

    // All mutating operations should fail
    assert!(col.insert(vec![make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b")]).is_err());
    assert!(col.delete(vec!["d1".to_string()]).is_err());
    assert!(col.flush().is_err());

    // Reads should work fine
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1);
    let results = col.query(q).unwrap();
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_read_only_allows_multiple_open() {
    let path = temp_dir("readonly_multi_open");
    let schema = basic_schema(4);

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")]).unwrap();
        col.flush().unwrap();
    }

    let opts = CollectionOptions {
        read_only: true,
        enable_mmap: false,
        index_storage: None,
        forward_storage: None,
        max_buffer_size: CollectionOptions::DEFAULT_MAX_BUFFER_SIZE,
        forward_file_format: None,
    };
    let col1 = Collection::open(&path, opts.clone()).unwrap();
    let col2 = Collection::open(&path, opts).unwrap();

    let s1 = col1.stats().unwrap();
    let s2 = col2.stats().unwrap();
    assert_eq!(s1.doc_count, 1);
    assert_eq!(s2.doc_count, 1);

    drop(col2);
    drop(col1);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_read_only_allows_multiple_open_with_invert_index() {
    let path = temp_dir("readonly_multi_open_invert");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("id", DataType::Int64)
                .with_index(IndexParams::Invert(InvertIndexParams::default()))
        );

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![
            Doc::new("d1").set("id", 1_i64).set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
            Doc::new("d2").set("id", 2_i64).set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
        ]).unwrap();
        col.flush().unwrap();
    }

    let opts = CollectionOptions {
        read_only: true,
        enable_mmap: false,
        index_storage: None,
        forward_storage: None,
        max_buffer_size: CollectionOptions::DEFAULT_MAX_BUFFER_SIZE,
        forward_file_format: None,
    };

    let col1 = Collection::open(&path, opts.clone()).unwrap();
    let col2 = Collection::open(&path, opts).unwrap();

    let s1 = col1.stats().unwrap();
    let s2 = col2.stats().unwrap();
    assert_eq!(s1.doc_count, 2);
    assert_eq!(s2.doc_count, 2);

    drop(col2);
    drop(col1);
    std::fs::remove_dir_all(&path).ok();
}

// ── WAL crash recovery ────────────────────────────────────────────────────────

#[test]
fn test_wal_crash_recovery() {
    let path = temp_dir("wal_recovery");
    let schema = basic_schema(4);

    // Insert without flushing — data lives only in the WAL
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![
            make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
            make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
        ]).unwrap();
        // Drop without flush — simulates a crash
    }

    // Reopen — WAL should be replayed
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 2, "WAL replay should restore all docs");

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2, "both WAL-recovered docs should be queryable");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_legacy_wal_log_is_migrated_and_replayed() {
    let path = temp_dir("legacy_wal_migrate");
    let schema = basic_schema(4);

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")])
            .unwrap();
        // Drop without flush — simulates a crash.
    }

    // Simulate older Finch which used a single `wal.log`.
    let wal0 = path.join("wal_0.log");
    let legacy = path.join("wal.log");
    std::fs::rename(&wal0, &legacy).unwrap();

    // Reopen — should migrate wal.log -> wal_0.log and replay it.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);
    assert!(col.fetch(vec!["d1".to_string()]).unwrap().contains_key("d1"));

    // Ensure the migrated filename exists (migration happened).
    assert!(path.join("wal_0.log").exists());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_wal_versioning_ignores_old_wal_files() {
    use serde::Serialize;

    #[derive(Serialize)]
    enum TestWalOp {
        Insert,
    }

    #[derive(Serialize)]
    struct TestWalEntry {
        op: TestWalOp,
        doc_id: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        prev_doc_id: Option<u64>,
        pk: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        doc: Option<Doc>,
    }

    let path = temp_dir("wal_versioned_ignore");
    let schema = basic_schema(4);

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")])
            .unwrap();
        col.flush().unwrap();
    }

    // After flush, the active writing-segment id advances and Finch will replay
    // only that WAL file. A stale `wal_0.log` should not be replayed.
    let stale = TestWalEntry {
        op: TestWalOp::Insert,
        doc_id: 1,
        prev_doc_id: None,
        pk: "d2".to_string(),
        doc: Some(make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b")),
    };
    let stale_json = serde_json::to_string(&stale).unwrap();
    std::fs::write(path.join("wal_0.log"), format!("{}\n", stale_json)).unwrap();

    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);
    assert!(!col.fetch(vec!["d2".to_string()]).unwrap().contains_key("d2"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_wal_replay_rebuilds_id_map_if_missing() {
    let path = temp_dir("wal_rebuild_idmap");
    let schema = basic_schema(4);

    // Insert without flushing — data lives only in the WAL.
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")])
            .unwrap();
        // Drop without flush — simulates a crash.
    }

    // Simulate missing/corrupted id_map state on disk.
    let _ = std::fs::remove_dir_all(path.join("id_map"));

    // Reopen — WAL replay should restore both docs and PK->doc_id mapping.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    assert!(fetched.contains_key("d1"), "fetch must succeed after WAL replay rebuilds id_map");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_wal_replay_applies_update_tombstone_and_pk_remap() {
    let path = temp_dir("wal_update_tombstone");
    let schema = basic_schema(4);

    // Insert then update without flushing — both ops live only in the WAL.
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "old")])
            .unwrap();
        col.update(vec![Doc::new("d1").set("label", "new")]).unwrap();
        // Drop without flush — simulates a crash.
    }

    // Reopen — WAL should replay insert + update, remap PK to the new doc_id,
    // and tombstone the old doc_id so it never surfaces in queries.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    assert_eq!(fetched.get("d1").and_then(|d| d.get_str("label")), Some("new"));

    let q_old = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 5).with_filter("label = 'old'");
    let got_old = col.query(q_old).unwrap();
    assert!(got_old.is_empty());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Query correctness after optimize + index ──────────────────────────────────

#[test]
fn test_query_after_optimize_with_index() {
    let path = temp_dir("opt_index");
    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 200) as usize;
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs: Vec<Doc> = (0..doc_count).map(|i| {
        let mut v = vec![0.0f32; 4];
        v[i % 4] = 1.0;
        Doc::new(format!("d{}", i)).set("emb", v)
    }).collect();
    for chunk in docs.chunks(1024) {
        col.insert(chunk.to_vec()).unwrap();
    }

    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
        CreateIndexOptions::default(),
    ).unwrap();

    col.optimize(OptimizeOptions::default()).unwrap();

    // All docs should still be present and correct after merge
    assert_eq!(col.stats().unwrap().doc_count, doc_count as u64);

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 3);
    let top_idx: usize = results[0].pk[1..].parse().unwrap();
    assert_eq!(top_idx % 4, 0, "top result should be in the [1,0,0,0] cluster");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── create_and_open rejects read_only ─────────────────────────────────────────

#[test]
fn test_create_and_open_rejects_read_only() {
    let path = temp_dir("create_readonly");
    let schema = basic_schema(4);
    let opts = CollectionOptions {
        read_only: true,
        enable_mmap: false,
        index_storage: None,
        forward_storage: None,
        max_buffer_size: CollectionOptions::DEFAULT_MAX_BUFFER_SIZE,
        forward_file_format: None,
    };
    assert!(
        Collection::create_and_open(&path, schema, opts).is_err(),
        "create_and_open with read_only=true must be rejected"
    );
}

// ── drop_index ────────────────────────────────────────────────────────────────

#[test]
fn test_drop_index() {
    let path = temp_dir("drop_idx");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
    ]).unwrap();

    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
        CreateIndexOptions::default(),
    ).unwrap();

    // Drop the index
    col.drop_index("emb").unwrap();

    // Schema should have no index_params for emb
    let info = col.schema_info();
    assert!(
        info.get_field("emb").map(|f| f.index_params.is_none()).unwrap_or(false),
        "index_params should be cleared after drop_index"
    );

    // Query should still work (brute-force fallback)
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].pk, "d1");

    // Dropping a non-indexed field is a no-op
    assert!(col.drop_index("emb").is_ok());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_drop_invert_index_keeps_filter_correctness() {
    let path = temp_dir("drop_invert_idx");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("id", DataType::Int64)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("id", 1i64),
        Doc::new("d2")
            .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
            .set("id", 2i64),
        Doc::new("d3")
            .set("emb", vec![0.0f32, 0.0, 1.0, 0.0])
            .set("id", 3i64),
    ])
    .unwrap();

    // Make sure docs are persisted so we exercise persisted-segment filter paths.
    col.flush().unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("id >= 2");
    let results = col.query(q).unwrap();
    let pks: std::collections::HashSet<_> = results.iter().map(|d| d.pk.as_str()).collect();
    assert_eq!(pks.len(), 2);
    assert!(pks.contains("d2"));
    assert!(pks.contains("d3"));

    // Drop invert index and ensure correctness is preserved (scan fallback).
    col.drop_index("id").unwrap();
    let info = col.schema_info();
    assert!(
        info.get_field("id").map(|f| f.index_params.is_none()).unwrap_or(false),
        "invert index_params should be cleared after drop_index"
    );

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("id >= 2");
    let results = col.query(q).unwrap();
    let pks: std::collections::HashSet<_> = results.iter().map(|d| d.pk.as_str()).collect();
    assert_eq!(pks.len(), 2);
    assert!(pks.contains("d2"));
    assert!(pks.contains("d3"));

    // Ensure on-disk invert dirs are removed.
    for ent in std::fs::read_dir(&path).unwrap() {
        let ent = ent.unwrap();
        let name = ent.file_name().to_string_lossy().to_string();
        if !name.starts_with("seg_") {
            continue;
        }
        assert!(
            !ent.path().join("id_invert").exists(),
            "drop_index should remove seg_*/id_invert"
        );
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_drop_index_persists_across_reopen() {
    let path = temp_dir("drop_idx_reopen");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        col.insert(vec![
            Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
            Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
        ]).unwrap();

        col.create_index(
            "emb",
            IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
            CreateIndexOptions::default(),
        ).unwrap();

        col.drop_index("emb").unwrap();
    }

    // Reopen: index must remain dropped.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    let info = col.schema_info();
    assert!(
        info.get_field("emb").map(|f| f.index_params.is_none()).unwrap_or(false),
        "index_params should remain cleared after reopen"
    );

    // On-disk index dirs should be gone too.
    for ent in std::fs::read_dir(&path).unwrap() {
        let ent = ent.unwrap();
        let name = ent.file_name().to_string_lossy().to_string();
        if !name.starts_with("seg_") { continue; }
        let idx_dir = ent.path().join("idx_emb");
        assert!(!idx_dir.exists(), "idx_emb must not exist after drop_index");
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_drop_sparse_index_persists_across_reopen() {
    let path = temp_dir("drop_sparse_idx_reopen");
    let schema = CollectionSchema::new("test").with_field(
        FieldSchema::new("sparse_emb", DataType::SparseFp32)
            .with_dimension(1000)
            .with_index(IndexParams::FlatSparse(FlatIndexParams {
                metric: MetricType::InnerProduct,
                quantize: QuantizeType::Undefined,
                column_major: false,
            })),
    );

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        col.insert(vec![
            Doc::new("d1").set("sparse_emb", Value::SparseF32 {
                indices: vec![0, 5, 10],
                values: vec![1.0, 0.5, 0.3],
            }),
            Doc::new("d2").set("sparse_emb", Value::SparseF32 {
                indices: vec![1, 6, 100],
                values: vec![1.0, 0.5, 0.3],
            }),
            Doc::new("d3").set("sparse_emb", Value::SparseF32 {
                indices: vec![0, 5, 10],
                values: vec![0.8, 0.4, 0.2],
            }),
        ])
        .unwrap();

        col.flush().unwrap();

        let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
        q.sparse_indices = vec![0, 5, 10];
        q.sparse_values = vec![1.0, 0.5, 0.3];
        let results = col.query(q).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].pk, "d1");

        // Drop the index and ensure brute-force fallback remains correct.
        col.drop_index("sparse_emb").unwrap();
        assert!(
            col.schema_info()
                .get_field("sparse_emb")
                .map(|f| f.index_params.is_none())
                .unwrap_or(false),
            "index_params should be cleared after drop_index"
        );

        let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
        q.sparse_indices = vec![0, 5, 10];
        q.sparse_values = vec![1.0, 0.5, 0.3];
        let results = col.query(q).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].pk, "d1");
    }

    // Reopen: index must remain dropped and on-disk index dirs removed.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    let info = col.schema_info();
    assert!(
        info.get_field("sparse_emb")
            .map(|f| f.index_params.is_none())
            .unwrap_or(false),
        "index_params should remain cleared after reopen"
    );
    for ent in std::fs::read_dir(&path).unwrap() {
        let ent = ent.unwrap();
        let name = ent.file_name().to_string_lossy().to_string();
        if !name.starts_with("seg_") {
            continue;
        }
        let idx_dir = ent.path().join("idx_sparse_emb");
        assert!(
            !idx_dir.exists(),
            "idx_sparse_emb must not exist after drop_index"
        );
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_create_index_rebuild_semantics() {
    let path = temp_dir("create_idx_rebuild");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
        Doc::new("d3").set("emb", vec![0.0f32, 0.0, 1.0, 0.0]),
    ]).unwrap();

    // Initial index: FLAT.
    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
        CreateIndexOptions::default(),
    ).unwrap();
    assert!(matches!(
        col.schema_info().get_field("emb").and_then(|f| f.index_params.clone()),
        Some(IndexParams::Flat(_))
    ));

    // Attempt to change index type without rebuild: should be a no-op.
    col.create_index(
        "emb",
        IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2)),
        CreateIndexOptions::default(),
    ).unwrap();
    assert!(matches!(
        col.schema_info().get_field("emb").and_then(|f| f.index_params.clone()),
        Some(IndexParams::Flat(_))
    ));

    // Now rebuild with HNSW.
    col.create_index(
        "emb",
        IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2)),
        CreateIndexOptions { rebuild: true, concurrency: None },
    ).unwrap();
    assert!(matches!(
        col.schema_info().get_field("emb").and_then(|f| f.index_params.clone()),
        Some(IndexParams::Hnsw(_))
    ));

    // Query still works post-rebuild.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "d1");

    drop(col);

    // Reopen preserves index params.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert!(matches!(
        col.schema_info().get_field("emb").and_then(|f| f.index_params.clone()),
        Some(IndexParams::Hnsw(_))
    ));

    // is_linear should still allow brute-force fallback even if index exists.
    let mut qp = QueryParams::default();
    qp.is_linear = Some(true);
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1).with_params(qp);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_create_index_rebuild_updates_writing_segment_metric_even_with_invert_index() {
    let path = temp_dir("create_idx_rebuild_invert_writing_metric");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null().with_index(IndexParams::Invert(
            InvertIndexParams { enable_range_optimization: true, enable_extended_wildcard: false },
        )))
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Switch vector index params to L2 HNSW. This should update the active writing segment's
    // in-memory vector store metric without re-opening invert RocksDB handles.
    col.create_index(
        "emb",
        IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2)),
        CreateIndexOptions { rebuild: true, concurrency: None },
    )
    .unwrap();

    // Insert into the active writing segment (no flush). Query must use L2, not IP.
    col.insert(vec![
        Doc::new("low").set("id", 1i64).set("emb", vec![1.0f32]),
        Doc::new("high").set("id", 2i64).set("emb", vec![100.0f32]),
    ])
    .unwrap();

    let q = VectorQuery::new("emb", vec![1.1f32], 1);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "low");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── WAL delete replay syncs version ──────────────────────────────────────────

#[test]
fn test_wal_delete_replay_syncs_version() {
    let path = temp_dir("wal_del_replay");
    let schema = basic_schema(4);

    // Insert, flush to persisted, then delete without flushing — delete lives only in WAL
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![
            make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
            make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
            make_doc("d3", vec![0.0, 0.0, 1.0, 0.0], "c"),
        ]).unwrap();
        col.flush().unwrap();
        col.delete(vec!["d2".to_string()]).unwrap();
        // Drop without flushing — d2's delete is in the WAL
    }

    // Reopen — WAL replay must restore the delete
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 2, "deleted doc should not count");

    let q = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert!(results.iter().all(|d| d.pk != "d2"), "d2 must not appear after WAL delete replay");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Index auto-built on flush (no explicit create_index) ─────────────────────

#[test]
fn test_index_auto_built_on_flush() {
    let path = temp_dir("auto_idx");
    // Schema has no explicit index params — assign_default_index_params adds Flat
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
    ]).unwrap();

    // Flush — should auto-build Flat index from default schema params
    col.flush().unwrap();

    // Schema should record the default index params
    let info = col.schema_info();
    assert!(
        info.get_field("emb").map(|f| f.index_params.is_some()).unwrap_or(false),
        "default index params should be present after create"
    );

    // Query should work correctly from the persisted segment
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Default index params assigned at create time ──────────────────────────────

#[test]
fn test_default_index_params_assigned() {
    let path = temp_dir("default_params");
    // No explicit index params in schema
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let info = col.schema_info();

    // Vector field should have default Flat params assigned
    let emb = info.get_field("emb").expect("emb field missing");
    assert!(emb.index_params.is_some(), "vector field should get default index params");
    match emb.index_params.as_ref().unwrap() {
        IndexParams::Flat(p) => {
            assert_eq!(
                p.metric,
                MetricType::InnerProduct,
                "default dense Flat metric should be InnerProduct"
            );
        }
        _ => panic!("default index for dense vector should be Flat"),
    }

    // Scalar field should have no index params
    let label = info.get_field("label").expect("label field missing");
    assert!(label.index_params.is_none(), "scalar field should not get default index params");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── alter_column rejects duplicate field name ─────────────────────────────────

#[test]
fn test_alter_column_rejects_duplicate_name() {
    let path = temp_dir("alter_dup");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.add_column(FieldSchema::new("x", DataType::Int32), AddColumnOptions::default())
        .unwrap();

    // Renaming "x" to "label" should fail since "label" already exists
    let result = col.alter_column("x", Some("label"), None, AlterColumnOptions::default());
    assert!(result.is_err(), "renaming to an existing field name should fail");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Initial delete snapshot parity ────────────────────────────────────────────

#[test]
fn test_create_writes_initial_delete_0_bitmap() {
    let path = temp_dir("delete0_init");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    assert!(
        path.join("delete_0.bitmap").exists(),
        "create_and_open should persist initial delete_0.bitmap"
    );
    assert!(
        !path.join("delete_1.bitmap").exists(),
        "create_and_open should not advance delete suffix to 1"
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_delete_bitmap_rotation_removes_old_snapshot_like_reference() {
    let path = temp_dir("delete_bitmap_rotation");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0])])
        .unwrap();

    assert!(path.join("delete_0.bitmap").exists());
    assert!(!path.join("delete_1.bitmap").exists());

    let res = col.delete(vec!["d1".to_string()]).unwrap();
    assert!(res[0].is_ok());

    assert!(path.join("delete_1.bitmap").exists(), "expected delete_1.bitmap after delete()");
    assert!(
        !path.join("delete_0.bitmap").exists(),
        "expected delete_0.bitmap to be removed after delete snapshot advances"
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_id_map_snapshot_rotation_removes_old_snapshots() {
    let path = temp_dir("id_map_rotation");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // 1st flush: create id_map_1 snapshot (suffix advances from 0 -> 1).
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
    ])
    .unwrap();
    col.flush().unwrap();

    assert!(path.join("id_map").exists(), "base id_map should exist");
    assert!(path.join("id_map_1").exists(), "expected id_map_1 snapshot after first flush");

    // 2nd flush: create id_map_2 snapshot and remove id_map_1.
    col.insert(vec![
        Doc::new("d3").set("emb", vec![0.0f32, 0.0, 1.0, 0.0]),
        Doc::new("d4").set("emb", vec![0.0f32, 0.0, 0.0, 1.0]),
    ])
    .unwrap();
    col.flush().unwrap();

    assert!(path.join("id_map_2").exists(), "expected id_map_2 snapshot after second flush");
    assert!(
        !path.join("id_map_1").exists(),
        "expected id_map_1 to be removed after snapshot rotation"
    );

    // Ensure reopen can still resolve PKs.
    drop(col);
    let reopen = Collection::open(&path, CollectionOptions::default()).unwrap();
    let fetched = reopen.fetch(vec!["d1".to_string(), "d4".to_string()]).unwrap();
    assert!(fetched.get("d1").is_some());
    assert!(fetched.get("d4").is_some());

    drop(reopen);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_id_map_snapshot_rotation_does_not_remove_active_checkpoint_on_reopen() {
    let path = temp_dir("id_map_rotation_reopen");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0])])
        .unwrap();
    col.flush().unwrap();
    assert!(path.join("id_map_1").exists(), "expected id_map_1 after flush");
    drop(col);

    // Reopen: the live id_map is now `id_map_1` (manifest suffix=1). Snapshot rotation must
    // not delete the active RocksDB directory.
    let reopen = Collection::open(&path, CollectionOptions::default()).unwrap();
    reopen
        .insert(vec![Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0])])
        .unwrap();
    reopen.flush().unwrap();

    assert!(path.join("id_map_1").exists(), "active id_map_1 should still exist after flush");
    assert!(path.join("id_map_2").exists(), "expected id_map_2 checkpoint after flush");

    drop(reopen);
    std::fs::remove_dir_all(&path).ok();
}

// ── max_buffer_size rotation parity ───────────────────────────────────────────

#[test]
fn test_max_buffer_size_triggers_rotation() {
    let path = temp_dir("max_buffer_rotate");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(1_000_000);

    let opts = CollectionOptions {
        read_only: false,
        enable_mmap: false,
        index_storage: None,
        forward_storage: None,
        max_buffer_size: 1,
        forward_file_format: None,
    };
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
    ]).unwrap();

    let stats = col.stats().unwrap();
    assert!(
        stats.segment_count >= 2,
        "small max_buffer_size should force writing segment rotation"
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_target_segment_size_and_concurrency() {
    let path = temp_dir("opt_target_and_concurrency");
    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 200) as usize;
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs: Vec<Doc> = (0..doc_count)
        .map(|i| {
            let mut v = vec![0.0f32; 4];
            v[i % 4] = 1.0;
            Doc::new(format!("d{}", i)).set("emb", v)
        })
        .collect();
    for chunk in docs.chunks(1024) {
        col.insert(chunk.to_vec()).unwrap();
    }

    // Very small target forces optimize to emit multiple output segments.
    col.optimize(OptimizeOptions {
        target_segment_size: Some(1),
        concurrency: Some(2),
        ..Default::default()
    }).unwrap();

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, doc_count as u64);
    assert!(
        stats.segment_count > 2,
        "target_segment_size should split optimized output into multiple segments"
    );

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 3);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_concurrency_zero_does_not_assume_contiguous_doc_ids() {
    let path = temp_dir("opt_concurrency_zero");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Insert a small set, flush to create persisted segments.
    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 100) as usize;
    let docs: Vec<Doc> = (0..doc_count)
        .map(|i| {
            let mut v = vec![0.0f32; 4];
            v[i % 4] = 1.0;
            Doc::new(format!("d{i}")).set("emb", v)
        })
        .collect();
    for chunk in docs.chunks(1024) {
        col.insert(chunk.to_vec()).unwrap();
    }
    col.flush().unwrap();

    // Create holes by deleting a subset before optimize.
    col.delete(vec!["d3".to_string()]).unwrap();
    col.delete(vec!["d7".to_string()]).unwrap();
    col.delete(vec!["d12".to_string()]).unwrap();
    col.delete(vec![format!("d{}", MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 5)])
        .unwrap();

    // Force the non-parallel optimize path.
    col.optimize(OptimizeOptions {
        concurrency: Some(0),
        ..Default::default()
    })
    .unwrap();

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, (doc_count - 4) as u64);

    // Query should still work after optimize.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 100);
    let results = col.query(q).unwrap();
    let mut pks: Vec<String> = results.iter().map(|d| d.pk.clone()).collect();
    pks.sort();
    assert!(!pks.contains(&"d3".to_string()));
    assert!(!pks.contains(&"d7".to_string()));
    assert!(!pks.contains(&"d12".to_string()));
    assert!(!pks.contains(&format!(
        "d{}",
        MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 5
    )));
    assert_eq!(pks.len(), (doc_count - 4).min(100));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_manifest_and_segment_metadata_after_flush_and_optimize() {
    use finch_db::version::VersionManager;

    let path = temp_dir("manifest_segment_meta");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD as usize * 2) + 500;
    let docs: Vec<Doc> = (0..doc_count)
        .map(|i| {
            let mut v = vec![0.0f32; 4];
            v[i % 4] = 1.0;
            Doc::new(format!("d{i}")).set("emb", v)
        })
        .collect();
    for chunk in docs.chunks(1024) {
        col.insert(chunk.to_vec()).unwrap();
    }

    // Flush the final writing segment to persisted.
    col.flush().unwrap();

    let vm = VersionManager::load(&path).unwrap();
    let v = vm.current();
    assert_eq!(v.persisted_segments.len(), 3, "expected 2 full + 1 partial segment");
    let mut seg_ids: Vec<u32> = v.persisted_segments.iter().map(|s| s.segment_id).collect();
    seg_ids.sort_unstable();
    assert_eq!(seg_ids, vec![0, 1, 2]);

    let mut segs = v.persisted_segments.clone();
    segs.sort_unstable_by_key(|s| s.segment_id);
    assert_eq!(segs[0].min_doc_id, 0);
    assert_eq!(segs[0].max_doc_id, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD - 1);
    assert_eq!(segs[0].doc_count, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);
    assert_eq!(segs[1].min_doc_id, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);
    assert_eq!(segs[1].max_doc_id, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD * 2 - 1);
    assert_eq!(segs[1].doc_count, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);
    assert_eq!(segs[2].min_doc_id, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD * 2);
    assert_eq!(segs[2].max_doc_id, (doc_count - 1) as u64);
    assert_eq!(segs[2].doc_count, 500);

    // Manifest files are rolling: only the newest `manifest.N` should remain.
    let manifest_files: Vec<_> = std::fs::read_dir(&path)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("manifest."))
        .collect();
    assert_eq!(manifest_files.len(), 1);

    // Optimize merges into a new segment id and removes old segment dirs.
    col.optimize(OptimizeOptions::default()).unwrap();

    let vm = VersionManager::load(&path).unwrap();
    let v = vm.current();
    // when each segment is already at the schema max-docs limit, optimize should not
    // merge segments (it would exceed the cap). With no index declared in the schema, optimize is a no-op.
    assert_eq!(v.persisted_segments.len(), 3);
    let mut segs = v.persisted_segments.clone();
    segs.sort_unstable_by_key(|s| s.segment_id);
    assert_eq!(segs.iter().map(|s| s.segment_id).collect::<Vec<_>>(), vec![0, 1, 2]);
    assert_eq!(segs[0].min_doc_id, 0);
    assert_eq!(segs[0].max_doc_id, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD - 1);
    assert_eq!(segs[0].doc_count, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);
    assert_eq!(segs[1].min_doc_id, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);
    assert_eq!(segs[1].max_doc_id, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD * 2 - 1);
    assert_eq!(segs[1].doc_count, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);
    assert_eq!(segs[2].min_doc_id, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD * 2);
    assert_eq!(segs[2].max_doc_id, (doc_count - 1) as u64);
    assert_eq!(segs[2].doc_count, 500);

    assert!(path.join("seg_0").exists());
    assert!(path.join("seg_1").exists());
    assert!(path.join("seg_2").exists());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_create_index_with_concurrency_option() {
    let path = temp_dir("create_index_concurrency");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
        Doc::new("d3").set("emb", vec![0.0f32, 0.0, 1.0, 0.0]),
        Doc::new("d4").set("emb", vec![0.0f32, 0.0, 0.0, 1.0]),
    ]).unwrap();

    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams {
            metric: MetricType::InnerProduct,
            quantize: QuantizeType::Undefined,
            column_major: false,
        }),
        CreateIndexOptions {
            rebuild: true,
            concurrency: Some(2),
        },
    ).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}
